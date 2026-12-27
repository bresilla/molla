//! In-solve soft contact pairs: vertex-triangle and edge-edge pairs of four particles, their
//! division-plane rooms, the per-particle travel bound between detections and the ramped
//! stiffness of each pair.

use crate::geometry::SoftBvh;
use crate::math::{Real, Vec3};
use crate::sim::Model;
use crate::vbd::bodies::ContactLaw;
use crate::vbd_soft_contact::closest_point_on_triangle_bary;
use std::collections::HashMap;

/// Share of its distance to a pair's division plane a particle may cover between detections.
const TRUNCATION: Real = 0.85;
/// Smallest share of a pair's gap either side keeps up to its division plane.
const PLANE_FLOOR: Real = 0.05;
/// Distance from its division plane that neither side of a pair may come within (m).
const SEPARATION: Real = 1.0e-6;
/// Share of its clearance to the nearest unpaired primitive a particle may travel past its reach.
const SLACK: Real = 0.25;
/// Clearance, in margins, below which two primitives form a pair.
const PAIR_CLEARANCE: Real = 2.0;
/// Clearance, in margins, up to which unpaired primitives bound the travel of their particles.
const QUERY_CLEARANCE: Real = 4.0;
/// Stiffness a penetrating pair gains per iteration per metre of penetration (N/m²).
const RAMP: Real = 1.0e4;
/// Share of a pair's stiffness carried to the next substep.
const CARRY: Real = 0.99;

/// Normal force and stiffness of a pair in contact at the end of a substep.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PairMemory {
    pub load: Real,
    pub stiffness: Real,
}

/// Stiffness of a pair with stored stiffness `stored` and inverse effective mass `inv_weight`,
/// the sum over its particles of inverse mass times weight squared: at least that mass over
/// dt², at most `cap`.
pub(crate) fn pair_stiffness(stored: Real, inv_weight: Real, dt: Real, cap: Real) -> Real {
    let floor = if inv_weight > 0.0 {
        1.0 / (inv_weight * dt * dt)
    } else {
        cap
    };
    stored.max(floor).min(cap)
}

/// Normal force and its derivative of a pair at penetration `depth` into `margin` with
/// stiffness `stiffness`: the stiffness times the depth, and past half the margin the excess of
/// `law`'s barrier over its linear part.
pub(crate) fn pair_force(
    law: &ContactLaw,
    depth: Real,
    margin: Real,
    stiffness: Real,
) -> (Real, Real) {
    if depth <= 0.0 {
        return (0.0, 0.0);
    }
    let (mut force, mut slope) = (stiffness * depth, stiffness);
    if depth > 0.5 * margin {
        let (barrier, curvature) = law.barrier(depth, margin);
        force += barrier - law.stiffness * depth;
        slope += curvature - law.stiffness;
    }
    (force, slope)
}

/// Stiffness of a pair after an iteration at penetration `depth`: raised by [`RAMP`] times a
/// positive depth.
pub(crate) fn pair_ramp(depth: Real, stiffness: Real) -> Real {
    if depth > 0.0 {
        stiffness + RAMP * depth
    } else {
        stiffness
    }
}

/// Identity of a pair across substeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PairKey {
    Vt { vertex: u32, tri: u32 },
    Ee { a: u32, b: u32 },
}

/// Soft contact pair. It pushes its four particles apart, weighted by the closest points, with
/// the force of [`pair_force`] at its ramped stiffness, and adds IPC friction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SoftPair {
    pub key: PairKey,
    /// Vertex-triangle: the three corners, then the vertex. Edge-edge: both edges in turn.
    pub ids: [u32; 4],
    /// Unit direction at detection toward the vertex, or toward the first edge.
    pub normal: Vec3,
    /// Distance each particle may move toward the division plane between the closest points
    /// at detection, placed by [`ahead_share`].
    pub room: [Real; 4],
    /// The closest points were within the contact margin at detection.
    pub contact: bool,
    pub friction: Real,
    pub restitution: Real,
    /// Normal force of the pair at the end of the previous substep.
    pub load: Option<Real>,
    /// Stiffness (N/m), raised to the pair's mass over dt² where used and by [`pair_ramp`]
    /// after each iteration.
    pub stiffness: Real,
}

impl SoftPair {
    /// Whether particle `role` lies on the side the normal points to.
    pub(crate) fn ahead(&self, role: usize) -> bool {
        match self.key {
            PairKey::Vt { .. } => role == 3,
            PairKey::Ee { .. } => role < 2,
        }
    }

    /// Offset between the closest points at `x` and the weights with which it sums the four
    /// particles.
    pub(crate) fn closest(&self, x: &[Vec3]) -> (Vec3, [Real; 4]) {
        let p = self.ids.map(|i| x[i as usize]);
        match self.key {
            PairKey::Vt { .. } => {
                let (q, bary) = closest_point_on_triangle_bary(p[3], p[0], p[1], p[2]);
                (p[3] - q, [-bary.x, -bary.y, -bary.z, 1.0])
            }
            PairKey::Ee { .. } => {
                let (s, t) = segment_closest(p[0], p[1], p[2], p[3]);
                let diff = p[0] + (p[1] - p[0]) * s - (p[2] + (p[3] - p[2]) * t);
                (diff, [1.0 - s, s, t - 1.0, -t])
            }
        }
    }
}

/// Share of the `gap` between a pair's closest points left to the side the normal points to,
/// given the largest distance `ahead` and `behind` that either side's predicted step closes
/// toward the other: in proportion to them, at least [`PLANE_FLOOR`] of the gap and
/// [`SEPARATION`] for either side, and half when neither side closes or the gap is narrower
/// than twice [`SEPARATION`].
pub(crate) fn ahead_share(ahead: Real, behind: Real, gap: Real) -> Real {
    let total = ahead + behind;
    if total <= 0.0 || gap < 2.0 * SEPARATION {
        return 0.5;
    }
    let floor = PLANE_FLOOR.max(SEPARATION / gap);
    (ahead / total).clamp(floor, 1.0 - floor)
}

/// Which limits shortened a truncated displacement; `contact` when the plane that did belongs
/// to a pair within the contact margin at detection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Cut {
    pub plane: bool,
    pub bound: bool,
    pub contact: bool,
}

impl Cut {
    /// The cut displacement is carried on after a new detection: cut by the bound, or by the
    /// plane of a pair outside the contact margin.
    pub(crate) fn carried(self) -> bool {
        self.bound || (self.plane && !self.contact)
    }
}

/// Detections and cut displacements of one substep's soft-contact truncation.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CutTally {
    pub detections: u32,
    pub plane: u32,
    pub bound: u32,
    pub contact: u32,
    /// A displacement cut since the last detection waits to be carried on.
    pub pending: bool,
}

impl CutTally {
    pub(crate) fn record(&mut self, cut: Cut) {
        self.plane += u32::from(cut.plane);
        self.bound += u32::from(cut.bound);
        self.contact += u32::from(cut.contact);
        self.pending |= cut.carried();
    }
}

/// Penetration, normal, relative slip and particle weights of a [`SoftPair`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairGap {
    pub depth: Real,
    pub normal: Vec3,
    pub slip: Vec3,
    pub weights: [Real; 4],
}

/// A pushing [`SoftPair`]: its gap and its normal force and stiffness.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairPush {
    pub gap: PairGap,
    pub force: Real,
    pub stiffness: Real,
}

/// Pairs of one detection. `entries[offsets[p]..offsets[p + 1]]` lists the pairs particle `p`
/// takes part in with its role. Each particle moves at most `bound[p]` from `reference[p]`.
#[derive(Debug, Default)]
pub(crate) struct SoftPairs {
    pub pairs: Vec<SoftPair>,
    pub offsets: Vec<u32>,
    pub entries: Vec<(u32, u8)>,
    pub margin: Real,
    pub reference: Vec<Vec3>,
    pub bound: Vec<Real>,
}

impl SoftPairs {
    pub(crate) fn of(&self, p: usize) -> &[(u32, u8)] {
        match (self.offsets.get(p), self.offsets.get(p + 1)) {
            (Some(&lo), Some(&hi)) => &self.entries[lo as usize..hi as usize],
            _ => &[],
        }
    }

    /// Gap of `pair` at positions `x`, the slip measured from the substep start `x0`; `None`
    /// while the pair is outside the margin.
    pub(crate) fn gap(&self, pair: &SoftPair, x: &[Vec3], x0: &[Vec3]) -> Option<PairGap> {
        let (diff, weights) = pair.closest(x);
        let dist = diff.length();
        if dist <= 1.0e-12 || dist >= self.margin {
            return None;
        }
        let slip = pair
            .ids
            .iter()
            .zip(weights)
            .map(|(&i, w)| (x[i as usize] - x0[i as usize]) * w)
            .sum();
        Some(PairGap {
            depth: self.margin - dist,
            normal: diff / dist,
            slip,
            weights,
        })
    }

    /// Penetration of `pair` into the margin at `x`, negative outside it, with the unit offset
    /// and the weights of its closest points; `None` when they meet.
    fn depth(&self, pair: &SoftPair, x: &[Vec3]) -> Option<(Real, Vec3, [Real; 4])> {
        let (diff, weights) = pair.closest(x);
        let dist = diff.length();
        (dist > 1.0e-12).then(|| (self.margin - dist, diff / dist, weights))
    }

    /// Stiffness of `pair` with closest-point weights `weights`.
    fn stiffness(
        pair: &SoftPair,
        weights: [Real; 4],
        inv_mass: &[Real],
        dt: Real,
        cap: Real,
    ) -> Real {
        let inv_weight = pair
            .ids
            .iter()
            .zip(weights)
            .map(|(&i, w)| inv_mass[i as usize] * w * w)
            .sum();
        pair_stiffness(pair.stiffness, inv_weight, dt, cap)
    }

    /// Force of `pair` at `x` with `x0` the step start, while it penetrates the margin.
    pub(crate) fn push(
        &self,
        pair: &SoftPair,
        x: &[Vec3],
        x0: &[Vec3],
        inv_mass: &[Real],
        dt: Real,
        law: &ContactLaw,
    ) -> Option<PairPush> {
        let (depth, normal, weights) = self.depth(pair, x)?;
        if depth <= 0.0 {
            return None;
        }
        let k = Self::stiffness(pair, weights, inv_mass, dt, law.stiffness);
        let (force, stiffness) = pair_force(law, depth, self.margin, k);
        let slip = pair
            .ids
            .iter()
            .zip(weights)
            .map(|(&i, w)| (x[i as usize] - x0[i as usize]) * w)
            .sum();
        Some(PairPush {
            gap: PairGap {
                depth,
                normal,
                slip,
                weights,
            },
            force,
            stiffness,
        })
    }

    /// Ramps the stiffness of every pair at `x` with [`pair_ramp`], from its stiffness between
    /// its mass over dt² and `cap`.
    pub(crate) fn ramp(&mut self, x: &[Vec3], inv_mass: &[Real], dt: Real, cap: Real) {
        for k in 0..self.pairs.len() {
            let pair = self.pairs[k];
            let Some((depth, _, weights)) = self.depth(&pair, x) else {
                continue;
            };
            let stiffness = Self::stiffness(&pair, weights, inv_mass, dt, cap);
            self.pairs[k].stiffness = pair_ramp(depth, stiffness);
        }
    }

    /// Normal force at its capped stiffness, and ramped stiffness, of every pair penetrating the
    /// margin at `x`.
    pub(crate) fn memory(
        &self,
        x: &[Vec3],
        inv_mass: &[Real],
        dt: Real,
        law: &ContactLaw,
    ) -> HashMap<PairKey, PairMemory> {
        self.pairs
            .iter()
            .filter_map(|pair| {
                let (depth, _, weights) = self.depth(pair, x)?;
                let stiffness = Self::stiffness(pair, weights, inv_mass, dt, law.stiffness);
                let load = pair_force(law, depth, self.margin, stiffness).0;
                (load > 0.0).then_some((
                    pair.key,
                    PairMemory {
                        load,
                        stiffness: pair.stiffness,
                    },
                ))
            })
            .collect()
    }

    /// Largest fraction of the displacement `step` of particle `p` from its reference that
    /// keeps it within its room toward every division plane of its pairs, and whether the pair
    /// that limits it was in contact at detection.
    pub(crate) fn fraction(&self, p: usize, step: Vec3) -> (Real, bool) {
        let (mut t, mut contact): (Real, bool) = (1.0, false);
        for &(k, role) in self.of(p) {
            let pair = &self.pairs[k as usize];
            let toward = pair.normal.dot(step);
            let approach = if pair.ahead(role as usize) {
                -toward
            } else {
                toward
            };
            let room = pair.room[role as usize];
            if approach > room && room < t * approach {
                t = room / approach;
                contact = pair.contact;
            }
        }
        (t, contact)
    }

    /// Moves `at` back along its displacement from the reference of particle `p` into every
    /// division plane's room and into the travel bound; reports which of them shortened it.
    pub(crate) fn truncate(&self, p: usize, at: Vec3) -> (Vec3, Cut) {
        let Some(&origin) = self.reference.get(p) else {
            return (at, Cut::default());
        };
        let step = at - origin;
        let (mut t, contact) = self.fraction(p, step);
        let plane = t < 1.0;
        let length = step.length() * t;
        let bound = length > self.bound[p];
        if bound {
            t *= self.bound[p] / length;
        }
        if t >= 1.0 {
            return (at, Cut::default());
        }
        (
            origin + step * t,
            Cut {
                plane,
                bound,
                contact: plane && contact,
            },
        )
    }

    /// While a displacement waits to be carried on and fewer than `cap` detections ran, detects
    /// the pairs again from `x` toward `wanted` and moves every particle on toward its wanted
    /// position within them.
    pub(crate) fn carry(
        &mut self,
        redetect: &mut dyn FnMut(&[Vec3], &[Vec3]) -> SoftPairs,
        x: &mut [Vec3],
        wanted: &[Vec3],
        tally: &mut CutTally,
        cap: u32,
    ) {
        while tally.pending && tally.detections < cap {
            *self = redetect(x, wanted);
            tally.detections += 1;
            tally.pending = false;
            for (p, at) in x.iter_mut().enumerate() {
                if *at != wanted[p] {
                    let (to, cut) = self.truncate(p, wanted[p]);
                    *at = to;
                    tally.record(cut);
                }
            }
        }
    }

    /// Raises the closing normal velocity of each restitutive pair in contact at `x` to `-e`
    /// times its value at the substep start, sharing the impulse by inverse mass.
    pub(crate) fn restitute(
        &self,
        x: &[Vec3],
        x0: &[Vec3],
        v0: &[Vec3],
        v: &mut [Vec3],
        inv_mass: &[Real],
    ) {
        for pair in self.pairs.iter().filter(|p| p.restitution > 0.0) {
            let Some(gap) = self.gap(pair, x, x0) else {
                continue;
            };
            let ids = pair.ids.map(|i| i as usize);
            let w = gap.weights;
            let closing = |vel: &[Vec3]| {
                let rel: Vec3 = ids.iter().zip(w).map(|(&i, b)| vel[i] * b).sum();
                rel.dot(gap.normal)
            };
            let before = closing(v0);
            if before >= 0.0 {
                continue;
            }
            let deficit = -pair.restitution * before - closing(v);
            let weight: Real = ids.iter().zip(w).map(|(&i, b)| inv_mass[i] * b * b).sum();
            if deficit <= 0.0 || weight <= 0.0 {
                continue;
            }
            for (&i, b) in ids.iter().zip(w) {
                v[i] += gap.normal * (deficit * b * inv_mass[i] / weight);
            }
        }
    }
}

/// Parameters of the closest points of segments `a0 a1` and `b0 b1`.
fn segment_closest(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> (Real, Real) {
    let (d1, d2, r) = (a1 - a0, b1 - b0, a0 - b0);
    let (a, e, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    if a <= 1.0e-24 && e <= 1.0e-24 {
        return (0.0, 0.0);
    }
    if a <= 1.0e-24 {
        return (0.0, (f / e).clamp(0.0, 1.0));
    }
    let c = d1.dot(r);
    if e <= 1.0e-24 {
        return ((-c / a).clamp(0.0, 1.0), 0.0);
    }
    let b = d1.dot(d2);
    let denom = a * e - b * b;
    let mut s = if denom > 1.0e-12 * a * e {
        ((b * f - c * e) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = (-c / a).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((b - c) / a).clamp(0.0, 1.0);
    }
    (s, t)
}

/// Smallest distance at `rest` between a vertex and a triangle, or two edges, of one
/// self-colliding surface that share no particle but that its self-contact rings keep apart;
/// infinite when there are none.
pub(crate) fn ring_clearance(model: &Model, rest: &[Vec3]) -> Real {
    let (tris, edges) = (&model.soft_surface_tris, &model.soft_surface_edges);
    let mut tri_of: Vec<Vec<u32>> = vec![Vec::new(); rest.len()];
    let mut edge_of: Vec<Vec<u32>> = vec![Vec::new(); rest.len()];
    let colliding = || model.soft_surfaces.iter().filter(|s| s.self_collision);
    for s in colliding() {
        for t in s.tri_offset..s.tri_offset + s.tri_count {
            for &p in &tris[t as usize] {
                tri_of[p as usize].push(t);
            }
        }
        for e in s.edge_offset..s.edge_offset + s.edge_count {
            for &p in &edges[e as usize] {
                edge_of[p as usize].push(e);
            }
        }
    }
    let ring = |v: u32| {
        let at = &model.soft_vertex_ring_offsets;
        &model.soft_vertex_ring[at[v as usize] as usize..at[v as usize + 1] as usize]
    };
    let mut least = Real::INFINITY;
    for s in colliding() {
        for v in s.vertex_offset..s.vertex_offset + s.vertex_count {
            let p = rest[v as usize];
            for &c in ring(v) {
                for &t in &tri_of[c as usize] {
                    let corners = tris[t as usize];
                    if corners.contains(&v) {
                        continue;
                    }
                    let [a, b, d] = corners.map(|i| rest[i as usize]);
                    let (q, _) = closest_point_on_triangle_bary(p, a, b, d);
                    least = least.min((p - q).length());
                }
            }
        }
        for e in s.edge_offset..s.edge_offset + s.edge_count {
            let pe = edges[e as usize];
            for &c in pe.iter().flat_map(|&a| ring(a)) {
                for &f in &edge_of[c as usize] {
                    let pf = edges[f as usize];
                    if pe.iter().any(|i| pf.contains(i)) {
                        continue;
                    }
                    let [p0, p1, q0, q1] = [pe[0], pe[1], pf[0], pf[1]].map(|i| rest[i as usize]);
                    let (sa, tb) = segment_closest(p0, p1, q0, q1);
                    least = least.min((p0 + (p1 - p0) * sa - (q0 + (q1 - q0) * tb)).length());
                }
            }
        }
    }
    least
}

/// Pairs every soft-surface vertex with the triangles, and every soft-surface edge with the
/// edges, of the other surfaces (and of its own with self-collision on, incident primitives
/// and, when `rings` holds, those within the self-contact rings excluded) whose clearance at `start`, the distance less the reach of both sides from
/// `start` to `predicted`, is under two margins. Primitives with a clearance under four
/// margins bound the travel of their particles; `memory` holds the loads and stiffnesses of the
/// previous substep's pairs in contact, the stiffnesses carried at [`CARRY`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_pairs(
    model: &Model,
    bvh: &mut SoftBvh,
    start: &[Vec3],
    predicted: &[Vec3],
    inv_mass: &[Real],
    margin: Real,
    rings: bool,
    memory: &HashMap<PairKey, PairMemory>,
) -> SoftPairs {
    let n = start.len();
    let tris: &[[u32; 3]] = &model.soft_surface_tris;
    let edges: &[[u32; 2]] = &model.soft_surface_edges;
    let reach: Vec<Real> = start
        .iter()
        .zip(predicted)
        .map(|(a, b)| (*b - *a).length())
        .collect();
    let (pair_at, query) = (PAIR_CLEARANCE * margin, QUERY_CLEARANCE * margin);
    let mut clearance = vec![Real::INFINITY; n];
    for s in &model.soft_surfaces {
        let lo = s.vertex_offset as usize;
        clearance[lo..lo + s.vertex_count as usize].fill(query);
    }
    let mut pairs = Vec::new();
    if !tris.is_empty() {
        bvh.refit_padded_arrays(start, &reach, tris);
        let pinned = |ids: &[u32]| ids.iter().all(|&i| inv_mass[i as usize] <= 0.0);
        let mut push = |key: PairKey, ids: [u32; 4], s_a: usize, s_b: usize, dist: Real| {
            let (sa, sb) = (&model.soft_surfaces[s_a], &model.soft_surfaces[s_b]);
            let pair = SoftPair {
                key,
                ids,
                normal: Vec3::ZERO,
                room: [0.0; 4],
                contact: dist < margin,
                friction: (sa.friction.max(0.0) * sb.friction.max(0.0)).sqrt(),
                restitution: sa.restitution.min(sb.restitution).clamp(0.0, 1.0),
                load: memory.get(&key).map(|m| m.load),
                stiffness: memory.get(&key).map_or(0.0, |m| CARRY * m.stiffness),
            };
            let (diff, w) = pair.closest(start);
            let normal = if dist > 1.0e-12 {
                diff / dist
            } else {
                let p = ids.map(|i| start[i as usize]);
                let cross = match key {
                    PairKey::Vt { .. } => (p[1] - p[0]).cross(p[2] - p[0]),
                    PairKey::Ee { .. } => (p[1] - p[0]).cross(p[3] - p[2]),
                };
                cross.normalize_or(Vec3::Y)
            };
            let mut pair = SoftPair { normal, ..pair };
            let lead: Vec3 = (0..4)
                .filter(|&role| pair.ahead(role))
                .map(|role| start[ids[role] as usize] * w[role])
                .sum();
            let closing = |ahead: bool| {
                (0..4)
                    .filter(|&role| pair.ahead(role) == ahead)
                    .map(|role| {
                        let i = ids[role] as usize;
                        let toward = normal.dot(predicted[i] - start[i]);
                        if ahead { -toward } else { toward }
                    })
                    .fold(0.0, Real::max)
            };
            let plane = lead - diff * ahead_share(closing(true), closing(false), dist);
            for role in 0..4 {
                let lead = normal.dot(start[ids[role] as usize] - plane);
                let room = if pair.ahead(role) { lead } else { -lead };
                pair.room[role] = TRUNCATION * (room - SEPARATION).max(0.0);
            }
            pairs.push(pair);
        };
        for (s_idx, s) in model.soft_surfaces.iter().enumerate() {
            let lo = s.vertex_offset as usize;
            for v in lo..lo + s.vertex_count as usize {
                for tri in bvh.query_point(start[v], query + reach[v]) {
                    let other = bvh.tri_to_surface[tri as usize] as usize;
                    let corners = tris[tri as usize];
                    if corners.contains(&(v as u32)) {
                        continue;
                    }
                    if other == s_idx
                        && (!s.self_collision
                            || (rings
                                && corners
                                    .iter()
                                    .any(|&c| model.soft_ring_contains(v as u32, c))))
                    {
                        continue;
                    }
                    if inv_mass[v] <= 0.0 && pinned(&corners) {
                        continue;
                    }
                    let [a, b, c] = corners.map(|i| start[i as usize]);
                    let (q, _) = closest_point_on_triangle_bary(start[v], a, b, c);
                    let dist = (start[v] - q).length();
                    if !dist.is_finite() {
                        continue;
                    }
                    let far = corners
                        .iter()
                        .map(|&i| reach[i as usize])
                        .fold(0.0, Real::max);
                    let gap = dist - reach[v] - far;
                    let ids = [corners[0], corners[1], corners[2], v as u32];
                    if gap < pair_at {
                        let key = PairKey::Vt {
                            vertex: v as u32,
                            tri,
                        };
                        push(key, ids, s_idx, other, dist);
                    } else if gap < query {
                        for i in ids {
                            clearance[i as usize] = clearance[i as usize].min(gap);
                        }
                    }
                }
            }
        }
        if !edges.is_empty() {
            let mut lookup: HashMap<(u32, u32), u32> = HashMap::with_capacity(edges.len());
            let mut edge_surface = vec![0usize; edges.len()];
            for (s_idx, s) in model.soft_surfaces.iter().enumerate() {
                let lo = s.edge_offset as usize;
                edge_surface[lo..lo + s.edge_count as usize].fill(s_idx);
            }
            for (i, e) in edges.iter().enumerate() {
                lookup.insert((e[0].min(e[1]), e[0].max(e[1])), i as u32);
            }
            let mut seen: Vec<u32> = Vec::new();
            for (ea, e) in edges.iter().enumerate() {
                let s_a = edge_surface[ea];
                let surf = &model.soft_surfaces[s_a];
                let (p0, p1) = (start[e[0] as usize], start[e[1] as usize]);
                let reach_a = reach[e[0] as usize].max(reach[e[1] as usize]);
                seen.clear();
                for tri in bvh.query_segment(p0, p1, query + reach_a) {
                    let t = tris[tri as usize];
                    for (u, w) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        let Some(&eb) = lookup.get(&(u.min(w), u.max(w))) else {
                            continue;
                        };
                        if eb as usize <= ea || seen.contains(&eb) {
                            continue;
                        }
                        seen.push(eb);
                        let f = edges[eb as usize];
                        if e.iter().any(|i| f.contains(i)) {
                            continue;
                        }
                        let s_b = edge_surface[eb as usize];
                        if s_a == s_b
                            && (!surf.self_collision
                                || (rings
                                    && e.iter().any(|&a| {
                                        f.iter().any(|&b| model.soft_ring_contains(a, b))
                                    })))
                        {
                            continue;
                        }
                        let ids = [e[0], e[1], f[0], f[1]];
                        if pinned(&ids) {
                            continue;
                        }
                        let (q0, q1) = (start[f[0] as usize], start[f[1] as usize]);
                        let (sa, tb) = segment_closest(p0, p1, q0, q1);
                        let dist = (p0 + (p1 - p0) * sa - (q0 + (q1 - q0) * tb)).length();
                        if !dist.is_finite() {
                            continue;
                        }
                        let reach_b = reach[f[0] as usize].max(reach[f[1] as usize]);
                        let gap = dist - reach_a - reach_b;
                        if gap < pair_at {
                            let key = PairKey::Ee {
                                a: ea as u32,
                                b: eb,
                            };
                            push(key, ids, s_a, s_b, dist);
                        } else if gap < query {
                            for i in ids {
                                clearance[i as usize] = clearance[i as usize].min(gap);
                            }
                        }
                    }
                }
            }
        }
    }
    let mut offsets = vec![0u32; n + 1];
    for p in &pairs {
        for &i in &p.ids {
            offsets[i as usize + 1] += 1;
        }
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut cursor = offsets.clone();
    let mut entries = vec![(0u32, 0u8); offsets[n] as usize];
    for (k, p) in pairs.iter().enumerate() {
        for (role, &i) in p.ids.iter().enumerate() {
            let slot = &mut cursor[i as usize];
            entries[*slot as usize] = (k as u32, role as u8);
            *slot += 1;
        }
    }
    let bound = reach
        .iter()
        .zip(&clearance)
        .map(|(r, c)| r + SLACK * c)
        .collect();
    SoftPairs {
        pairs,
        offsets,
        entries,
        margin,
        reference: start.to_vec(),
        bound,
    }
}
