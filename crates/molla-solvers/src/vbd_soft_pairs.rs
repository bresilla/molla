//! In-solve soft contact pairs: vertex-triangle and edge-edge pairs of four particles, their
//! division-plane rooms and the per-particle travel bound between detections.

use crate::geometry::SoftBvh;
use crate::math::{Real, Vec3};
use crate::sim::Model;
use crate::vbd_soft_contact::closest_point_on_triangle_bary;
use std::collections::HashMap;

/// Share of its distance to a pair's division plane a particle may cover between detections.
const TRUNCATION: Real = 0.85;
/// Share of its clearance to the nearest unpaired primitive a particle may travel past its reach.
const SLACK: Real = 0.25;
/// Clearance, in margins, below which two primitives form a pair.
const PAIR_CLEARANCE: Real = 2.0;
/// Clearance, in margins, up to which unpaired primitives bound the travel of their particles.
const QUERY_CLEARANCE: Real = 4.0;

/// Identity of a pair across substeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PairKey {
    Vt { vertex: u32, tri: u32 },
    Ee { a: u32, b: u32 },
}

/// Soft contact pair. It adds the penalty energy `½ k (margin - distance)²` and IPC friction
/// on the four particles, weighted by the closest points.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SoftPair {
    pub key: PairKey,
    /// Vertex-triangle: the three corners, then the vertex. Edge-edge: both edges in turn.
    pub ids: [u32; 4],
    /// Unit direction at detection toward the vertex, or toward the first edge.
    pub normal: Vec3,
    /// Distance each particle may move toward the plane through the midpoint of the closest
    /// points at detection.
    pub room: [Real; 4],
    pub friction: Real,
    pub restitution: Real,
    /// Normal force of the pair at the end of the previous substep.
    pub load: Option<Real>,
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

/// Penetration, normal, relative slip and particle weights of a [`SoftPair`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairGap {
    pub depth: Real,
    pub normal: Vec3,
    pub slip: Vec3,
    pub weights: [Real; 4],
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

    /// Largest fraction of the displacement `step` of particle `p` from its reference that
    /// keeps it within its room toward every division plane of its pairs.
    pub(crate) fn fraction(&self, p: usize, step: Vec3) -> Real {
        let mut t: Real = 1.0;
        for &(k, role) in self.of(p) {
            let pair = &self.pairs[k as usize];
            let toward = pair.normal.dot(step);
            let approach = if pair.ahead(role as usize) {
                -toward
            } else {
                toward
            };
            let room = pair.room[role as usize];
            if approach > room {
                t = t.min(room / approach);
            }
        }
        t
    }

    /// Moves `at` back along its displacement from the reference of particle `p` into every
    /// division plane's room and into the travel bound; reports whether the bound shortened it.
    pub(crate) fn truncate(&self, p: usize, at: Vec3) -> (Vec3, bool) {
        let Some(&origin) = self.reference.get(p) else {
            return (at, false);
        };
        let step = at - origin;
        let mut t = self.fraction(p, step);
        let length = step.length() * t;
        let capped = length > self.bound[p];
        if capped {
            t *= self.bound[p] / length;
        }
        if t >= 1.0 {
            return (at, false);
        }
        (origin + step * t, capped)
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

/// Pairs every soft-surface vertex with the triangles, and every soft-surface edge with the
/// edges, of the other surfaces (and of its own with self-collision on, adjacent primitives
/// excluded) whose clearance at `start`, the distance less the reach of both sides from
/// `start` to `predicted`, is under two margins. Primitives with a clearance under four
/// margins bound the travel of their particles; `loads` holds the normal forces of the
/// previous substep's pairs.
pub(crate) fn gather_pairs(
    model: &Model,
    bvh: &mut SoftBvh,
    start: &[Vec3],
    predicted: &[Vec3],
    inv_mass: &[Real],
    margin: Real,
    loads: &HashMap<PairKey, Real>,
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
                friction: (sa.friction.max(0.0) * sb.friction.max(0.0)).sqrt(),
                restitution: sa.restitution.min(sb.restitution).clamp(0.0, 1.0),
                load: loads.get(&key).copied(),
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
            let mid = lead - diff * 0.5;
            for role in 0..4 {
                let lead = normal.dot(start[ids[role] as usize] - mid);
                let room = if pair.ahead(role) { lead } else { -lead };
                pair.room[role] = TRUNCATION * room.max(0.0);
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
                            || corners
                                .iter()
                                .any(|&c| model.soft_ring_contains(v as u32, c)))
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
                                || e.iter()
                                    .any(|&a| f.iter().any(|&b| model.soft_ring_contains(a, b))))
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
