//! Motion that the division planes of soft-contact pairs fly along with, so how fast a part of
//! the cloth moves as a whole does not cut its particles' steps. A particle's planes follow its
//! own step; where that would close a pair's gap too far, the particles of the pair share their
//! mean step. The sharing reaches [`SMOOTHING`] pairs far.

use crate::math::{Real, Vec3};
use crate::vbd_soft_pairs::{
    PAIR_CLEARANCE, PairKey, QUERY_CLEARANCE, SEPARATION, SLACK, SoftPair, TRUNCATION, ahead_share,
};

/// Times the steps are averaged over the pairs that would lose too much of their gap.
const SMOOTHING: usize = 4;
/// Share of its gap a pair keeps at least while its particles fly along.
const KEPT_GAP: Real = 0.5;

/// Displacement every particle flies along, the distance from it a particle may end at, and the
/// distance from its start.
pub(crate) struct Flight {
    pub drift: Vec<Vec3>,
    pub bound: Vec<Real>,
    pub limit: Vec<Real>,
}

/// Mass-weighted mean of the steps from `start` to `predicted`, zero when a particle is pinned.
pub(crate) fn common_step(start: &[Vec3], predicted: &[Vec3], inv_mass: &[Real]) -> Vec3 {
    if inv_mass.is_empty() || inv_mass.iter().any(|w| *w <= 0.0) {
        return Vec3::ZERO;
    }
    let (mut sum, mut mass) = (Vec3::ZERO, 0.0);
    for ((a, b), w) in start.iter().zip(predicted).zip(inv_mass) {
        sum += (*b - *a) / *w;
        mass += 1.0 / *w;
    }
    sum / mass
}

/// Disjoint sets of particles.
struct Groups(Vec<usize>);

impl Groups {
    fn of(&mut self, mut p: usize) -> usize {
        while self.0[p] != p {
            let up = self.0[p];
            self.0[p] = self.0[up];
            p = self.0[p];
        }
        p
    }

    fn join(&mut self, ids: &[u32; 4]) {
        for &i in &ids[1..] {
            let (a, b) = (self.of(ids[0] as usize), self.of(i as usize));
            self.0[a] = b;
        }
    }
}

/// Lowest particle of `pair` ahead and highest one behind along its normal at `x` moved by
/// `drift`.
fn sides(pair: &SoftPair, x: &[Vec3], drift: &[Vec3]) -> (Real, Real) {
    let (mut low, mut high) = (Real::INFINITY, Real::NEG_INFINITY);
    for (role, &i) in pair.ids.iter().enumerate() {
        let at = pair.normal.dot(x[i as usize]) + pair.normal.dot(drift[i as usize]);
        if pair.ahead(role) {
            low = low.min(at);
        } else {
            high = high.max(at);
        }
    }
    (low, high)
}

/// Largest `value` of the particles of `pair` on the side given by `ahead`, at least zero.
fn most(pair: &SoftPair, ahead: bool, value: impl Fn(usize) -> Real) -> Real {
    (0..4)
        .filter(|&role| pair.ahead(role) == ahead)
        .map(|role| value(pair.ids[role] as usize))
        .fold(0.0, Real::max)
}

/// Clearance of `pair` with gap `gap` once its particles have moved by `drift` and every particle
/// up to `left` from there.
fn clearance(pair: &SoftPair, gap: Real, drift: &[Vec3], left: &[Real]) -> Real {
    let apart = most(pair, true, |a| {
        most(pair, false, |b| (drift[a] - drift[b]).length())
    });
    gap - apart - most(pair, true, |a| left[a]) - most(pair, false, |b| left[b])
}

/// Gap a pair of gap `gap` keeps at least while its particles fly along.
fn kept(gap: Real) -> Real {
    (KEPT_GAP * gap).max(2.0 * SEPARATION).min(gap)
}

/// Gap of `pair` along its normal at `start` moved by `drift`.
fn flown_gap(pair: &SoftPair, start: &[Vec3], drift: &[Vec3]) -> Real {
    let (low, high) = sides(pair, start, drift);
    low - high
}

/// Steps the planes fly along with: `steps`, averaged by mass [`SMOOTHING`] times over those
/// pairs marked in `joined` that the steps so far leave less than their [`kept`] gap, with a
/// pair that holds a pinned particle at rest, and no longer than `limit`.
fn mean_steps(
    pairs: &[SoftPair],
    joined: &[bool],
    gaps: &[Real],
    start: &[Vec3],
    steps: &[Vec3],
    inv_mass: &[Real],
    limit: &[Real],
) -> Vec<Vec3> {
    let n = steps.len();
    let mut mean = steps.to_vec();
    for _ in 0..SMOOTHING {
        let mut sum = vec![Vec3::ZERO; n];
        let mut count = vec![0.0 as Real; n];
        for (k, pair) in pairs.iter().enumerate() {
            if !joined[k] || flown_gap(pair, start, &mean) >= kept(gaps[k]) {
                continue;
            }
            let ids = pair.ids.map(|i| i as usize);
            let mut step = Vec3::ZERO;
            if ids.iter().all(|&i| inv_mass[i] > 0.0) {
                let mut mass = 0.0;
                for i in ids {
                    step += mean[i] / inv_mass[i];
                    mass += 1.0 / inv_mass[i];
                }
                step /= mass;
            }
            for i in ids {
                sum[i] += step;
                count[i] += 1.0;
            }
        }
        if count.iter().all(|c| *c == 0.0) {
            break;
        }
        for p in (0..n).filter(|&p| count[p] > 0.0) {
            mean[p] = sum[p] / count[p];
        }
    }
    for p in 0..n {
        let length = mean[p].length();
        if inv_mass[p] <= 0.0 {
            mean[p] = Vec3::ZERO;
        } else if length > limit[p] {
            mean[p] *= limit[p] / length;
        }
    }
    mean
}

/// Joins the particles of every pair of `pairs` whose clearance is under two margins and drops
/// the other pairs, which bound the travel of their particles instead. Each particle flies along
/// its mean step of [`mean_steps`]. In a group with a pair that this would leave less than its
/// [`kept`] gap, all are drawn toward one step until every pair keeps it: the mass-weighted mean
/// of the group's predicted steps, no longer than the least of its limits and zero with a pinned
/// particle. Then places each pair's division plane between its sides as they have flown, by the
/// steps left over: midway for a pair whose steps end within `margin`, else by [`ahead_share`].
/// `surface` marks the particles of soft surfaces and `reach` is the distance of each particle's
/// step; the pairs are left in the order of their keys.
pub(crate) fn fly_together(
    pairs: &mut Vec<SoftPair>,
    start: &[Vec3],
    predicted: &[Vec3],
    inv_mass: &[Real],
    surface: &[bool],
    reach: &[Real],
    margin: Real,
) -> Flight {
    let n = start.len();
    let query = QUERY_CLEARANCE * margin;
    pairs.sort_unstable_by_key(|p| match p.key {
        PairKey::Vt { vertex, tri } => (0, vertex, tri),
        PairKey::Ee { a, b } => (1, a, b),
    });
    let steps: Vec<Vec3> = (0..n)
        .map(|p| {
            if inv_mass[p] > 0.0 {
                predicted[p] - start[p]
            } else {
                Vec3::ZERO
            }
        })
        .collect();
    let spare = |p: usize| if surface[p] { query } else { Real::INFINITY };
    let limit: Vec<Real> = (0..n).map(|p| reach[p] + SLACK * spare(p)).collect();
    let still = vec![Vec3::ZERO; n];
    let gaps: Vec<Real> = pairs.iter().map(|p| flown_gap(p, start, &still)).collect();
    let mut groups = Groups((0..n).collect());
    let mut joined = vec![false; pairs.len()];
    let mut drift = steps.clone();
    let mut left = vec![0.0 as Real; n];
    loop {
        let mut grew = false;
        for (k, pair) in pairs.iter().enumerate() {
            if !joined[k] && clearance(pair, gaps[k], &drift, &left) < PAIR_CLEARANCE * margin {
                joined[k] = true;
                grew = true;
                groups.join(&pair.ids);
            }
        }
        if !grew {
            break;
        }
        let mut sum = vec![Vec3::ZERO; n];
        let mut mass = vec![0.0 as Real; n];
        let mut pinned = vec![false; n];
        let mut least = vec![Real::INFINITY; n];
        for p in 0..n {
            let g = groups.of(p);
            least[g] = least[g].min(limit[p]);
            if inv_mass[p] > 0.0 {
                sum[g] += steps[p] / inv_mass[p];
                mass[g] += 1.0 / inv_mass[p];
            } else {
                pinned[g] = true;
            }
        }
        for p in 0..n {
            let g = groups.of(p);
            drift[p] = if pinned[g] {
                Vec3::ZERO
            } else {
                let mean = sum[g] / mass[g];
                let length = mean.length();
                if length > least[g] {
                    mean * (least[g] / length)
                } else {
                    mean
                }
            };
        }
        let mean = mean_steps(pairs, &joined, &gaps, start, &steps, inv_mass, &limit);
        let mut share = vec![1.0 as Real; n];
        for (k, pair) in pairs.iter().enumerate().filter(|(k, _)| joined[*k]) {
            let lost = gaps[k] - flown_gap(pair, start, &mean);
            let spare = gaps[k] - kept(gaps[k]);
            if lost > spare {
                let g = groups.of(pair.ids[0] as usize);
                share[g] = share[g].min((spare / lost).max(0.0));
            }
        }
        for p in 0..n {
            let common = drift[p];
            drift[p] = common + (mean[p] - common) * share[groups.of(p)];
            left[p] = (steps[p] - drift[p]).length();
        }
    }
    let mut room: Vec<Real> = (0..n).map(spare).collect();
    for (k, pair) in pairs.iter().enumerate().filter(|(k, _)| !joined[*k]) {
        let gap = clearance(pair, gaps[k], &drift, &left);
        for &i in &pair.ids {
            room[i as usize] = room[i as usize].min(gap);
        }
    }
    let bound = left.iter().zip(&room).map(|(l, r)| l + SLACK * r).collect();
    let moved: Vec<Vec3> = (0..n).map(|p| start[p] + steps[p]).collect();
    for (pair, _) in pairs.iter_mut().zip(&joined).filter(|(_, joined)| **joined) {
        let normal = pair.normal;
        let (low, high) = sides(pair, start, &drift);
        let share = if normal.dot(pair.closest(&moved).0) < margin {
            0.5
        } else {
            let toward = |p: usize| normal.dot(steps[p] - drift[p]);
            let ahead = most(pair, true, |p| -toward(p));
            ahead_share(ahead, most(pair, false, toward), low - high)
        };
        let plane = low - (low - high) * share;
        for role in 0..4 {
            let i = pair.ids[role] as usize;
            let at = normal.dot(start[i]) + normal.dot(drift[i]) - plane;
            let side = if pair.ahead(role) { at } else { -at };
            pair.room[role] = TRUNCATION * (side - SEPARATION).max(0.0);
        }
    }
    let mut keep = joined.into_iter();
    pairs.retain(|_| keep.next().unwrap_or(false));
    Flight {
        drift,
        bound,
        limit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{SoftBvh, vt_ccd};
    use crate::sim::{ClothMaterial, Model, ModelBuilder};
    use crate::vbd_soft_contact::closest_point_on_triangle_bary;
    use crate::vbd_soft_pairs::{Cut, gather_pairs, segment_closest};
    use molla_core::WorldId;
    use std::collections::HashMap;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> Real {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            2.0 * ((self.0 >> 11) as Real / (1u64 << 53) as Real) - 1.0
        }

        fn vector(&mut self, size: Real) -> Vec3 {
            Vec3::new(self.next(), self.next(), self.next()) * size
        }
    }

    /// Three self-colliding sheets of 4 by 4 particles `apart` above each other, each heavier than
    /// the one below, one edge of the lowest pinned when `pin` is set.
    fn sheets(apart: Real, pin: bool) -> Model {
        let mut b = ModelBuilder::new();
        for k in 0..3 {
            let material =
                ClothMaterial::neo_hookean(1.0e6, 0.0, 1.6e-4, [0.06, 0.24, 0.42][k]).unwrap();
            let corner = Vec3::Y * (apart * k as Real);
            let (across, along) = (Vec3::X * 0.06, Vec3::Z * 0.06);
            let grid = b
                .add_cloth_sheet(corner, across, along, 4, 4, material, 0.004, WorldId(0))
                .unwrap();
            b.set_cloth_mesh_self_collision(grid.mesh.index(), true);
            if pin && k == 0 {
                for i in 0..4 {
                    b.pin_particle(grid.particle(i, 0));
                }
            }
        }
        b.build().unwrap()
    }

    /// Whether edges `a` and `b` meet while every particle moves straight from `from` to `to`.
    fn edges_meet(from: &[Vec3], to: &[Vec3], a: &[u32; 2], b: &[u32; 2]) -> bool {
        const SAMPLES: usize = 200;
        let span = |e: &[u32; 2]| {
            let ends = e.map(|i| i as usize);
            let all = [from[ends[0]], from[ends[1]], to[ends[0]], to[ends[1]]];
            let low = all.iter().fold(all[0], |m, p| m.min(*p));
            (low, all.iter().fold(all[0], |m, p| m.max(*p)))
        };
        let ((al, ah), (bl, bh)) = (span(a), span(b));
        if al.cmpgt(bh).any() || bl.cmpgt(ah).any() {
            return false;
        }
        let at = |i: u32, t: Real| from[i as usize].lerp(to[i as usize], t);
        let volume = |t: Real| {
            let (p, q) = (at(a[0], t), at(b[0], t));
            (at(a[1], t) - p).cross(at(b[1], t) - q).dot(q - p)
        };
        (0..SAMPLES).any(|k| {
            let mut lo = k as Real / SAMPLES as Real;
            let mut hi = (k + 1) as Real / SAMPLES as Real;
            let sign = volume(lo);
            if sign == 0.0 || sign * volume(hi) > 0.0 {
                return false;
            }
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if sign * volume(mid) <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let [p0, p1, q0, q1] = [a[0], a[1], b[0], b[1]].map(|i| at(i, hi));
            let (s, t) = segment_closest(p0, p1, q0, q1);
            (p0.lerp(p1, s) - q0.lerp(q1, t)).length() <= 1.0e-7
        })
    }

    /// Lengths in millimetres keep the volume below which [`vt_ccd`] takes a vertex to start on a
    /// triangle far under the separation of the planes.
    const MILLIMETRES: Real = 1000.0;

    /// Primitives outside each other's self-contact rings that meet on the way from `from` to
    /// `to`.
    fn meetings(model: &Model, from: &[Vec3], to: &[Vec3]) -> usize {
        let near = |a: &[u32], b: &[u32]| {
            a.iter()
                .any(|&i| b.iter().any(|&j| i == j || model.soft_ring_contains(i, j)))
        };
        let edges: &[[u32; 2]] = &model.soft_surface_edges;
        let mut met = 0;
        for v in 0..from.len() {
            for tri in model.soft_surface_tris.iter() {
                let ends = |x: &[Vec3]| tri.map(|i| x[i as usize] * MILLIMETRES);
                met += usize::from(
                    !near(&[v as u32], tri)
                        && vt_ccd(
                            from[v] * MILLIMETRES,
                            to[v] * MILLIMETRES,
                            ends(from),
                            ends(to),
                        )
                        .is_some(),
                );
            }
        }
        for (k, a) in edges.iter().enumerate() {
            for b in &edges[k + 1..] {
                met += usize::from(!near(a, b) && edges_meet(from, to, a, b));
            }
        }
        met
    }

    /// A vertex a micrometre to 0.2 mm over a triangle meets it when it moves to the other side,
    /// and not when it stays on its own.
    #[test]
    fn meetings_tell_a_near_miss_from_a_crossing() {
        let model = sheets(0.012, false);
        let rest = model.state().unwrap().particle_q.host().unwrap().to_vec();
        let vertex = 20;
        for height in [2.0e-4, 1.0e-4, 1.0e-5, 1.0e-6] {
            let place = |y: Real| {
                let mut x = rest.clone();
                x[vertex] = Vec3::new(0.025, y, 0.028);
                x
            };
            for (to, crosses) in [
                (-height, true),
                (0.5 * height, false),
                (2.0 * height, false),
            ] {
                let met = meetings(&model, &place(height), &place(to)) > 0;
                assert_eq!(met, crosses, "from {height} to {to} m over the triangle");
            }
        }
    }

    /// A vertex 3 µm over a triangle whose steps would close 0.4 of the gap at every detection
    /// stays 1 µm off it.
    #[test]
    fn steps_that_keep_closing_a_gap_leave_the_separation() {
        let model = sheets(0.012, false);
        let mut bvh = SoftBvh::build(&model, &model.state().unwrap());
        let inv_mass = model.particle_inv_mass.host().unwrap().to_vec();
        let mut x = model.state().unwrap().particle_q.host().unwrap().to_vec();
        let vertex = 20;
        x[vertex] = Vec3::new(0.025, 3.0e-6, 0.028);
        let gap = |x: &[Vec3]| {
            let lowest = model.soft_surface_tris.iter().filter(|t| t[0] < 16);
            lowest
                .map(|t| {
                    let [a, b, c] = t.map(|i| x[i as usize]);
                    let (q, _) = closest_point_on_triangle_bary(x[vertex], a, b, c);
                    (x[vertex] - q).length()
                })
                .fold(Real::INFINITY, Real::min)
        };
        for detection in 0..20 {
            let mut wanted = x.clone();
            wanted[vertex].y -= 0.4 * gap(&x);
            let pairs = gather_pairs(
                &model,
                &mut bvh,
                &x,
                &wanted,
                &inv_mass,
                0.006,
                true,
                &HashMap::new(),
            );
            x = (0..x.len())
                .map(|p| pairs.truncate(p, wanted[p]).0)
                .collect();
            assert!(
                gap(&x) >= SEPARATION,
                "{} m left after detection {detection}",
                gap(&x)
            );
        }
        eprintln!("{:.2e} m left after 20 detections", gap(&x));
    }

    #[test]
    fn particles_cut_from_random_targets_never_meet_on_the_way() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        // The last sheets are too far apart to pair at first, and their targets reach past each
        // other.
        for (apart, pin, speed, size) in [
            (0.012, false, 0.0, 0.02),
            (0.012, false, 0.2, 0.02),
            (0.012, true, 0.02, 0.02),
            (0.012, true, 0.2, 0.02),
            (0.03, false, 0.0, 0.06),
        ] {
            let model = sheets(apart, pin);
            let state = model.state().unwrap();
            let mut bvh = SoftBvh::build(&model, &state);
            let inv_mass = model.particle_inv_mass.host().unwrap().to_vec();
            let rest = state.particle_q.host().unwrap().to_vec();
            let mut cuts = 0;
            for _ in 0..40 {
                let common = random.vector(speed);
                let mut x = rest.clone();
                for _ in 0..6 {
                    let own = [0; 3].map(|_| random.vector(0.03));
                    let mut aim = |size: Real, from: &[Vec3], step: &dyn Fn(usize) -> Vec3| {
                        (0..from.len())
                            .map(|p| {
                                if inv_mass[p] > 0.0 {
                                    from[p] + step(p) + random.vector(size)
                                } else {
                                    from[p]
                                }
                            })
                            .collect::<Vec<_>>()
                    };
                    let predicted = aim(0.004, &x, &|p| common + own[p / 16]);
                    let wanted = aim(size, &predicted, &|_| Vec3::ZERO);
                    let pairs = gather_pairs(
                        &model,
                        &mut bvh,
                        &x,
                        &predicted,
                        &inv_mass,
                        0.006,
                        true,
                        &HashMap::new(),
                    );
                    let end: Vec<Vec3> = (0..x.len())
                        .map(|p| {
                            let (to, cut) = pairs.truncate(p, wanted[p]);
                            cuts += usize::from(cut != Cut::default());
                            to
                        })
                        .collect();
                    assert_eq!(
                        meetings(&model, &x, &end),
                        0,
                        "{apart} m apart, pinned {pin}, {speed} m"
                    );
                    x = end;
                }
            }
            eprintln!(
                "{apart} m apart, pinned {pin}, common step up to {speed} m: {cuts} cuts, \
                 nothing met"
            );
            assert!(cuts > 1000, "only {cuts} cuts");
        }
    }
}
