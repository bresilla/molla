//! Large trees grown from wood strands that each run from the root to the tip of a twig.
use super::big_tree_sim::axis_distance;
use crate::harness::Result;
use molla_math::{Quat, Vec3};
use molla_solvers::strands::{Grain, StrandModel, StrandPoint, WeaveDesc, Yielding};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

/// Green beech wood.
pub const BEECH: Grain = Grain {
    density: 1000.0,
    young: 9.3e9,
    young_across: 0.8e9,
    shear: 0.75e9,
    tension: 86.2e6,
    compression: 24.5e6,
    rupture: 59.0e6,
    splitting: 5.0e6,
    shear_strength: 8.9e6,
    scatter: 0.16,
    damage_rate: 2000.0,
};

/// Bending of green beech: 62.9 MPa in a rod of 20 mm, and thinner rods stronger.
pub const YIELDING: Yielding = Yielding {
    bending: 62.9e6 / BEECH.compression,
    size: 0.02,
    exponent: 0.11,
};

/// Branches thinner than this (m) are of young wood, which is softer: 8 GPa along the grain.
const TWIG: f64 = 0.02;
const YOUNG_WOOD: f64 = 8.0 / 9.3;

/// Pressure across the grain at which green beech is crushed (Pa).
const CRUSHING: f64 = 3.7e6;

/// Speed (m/s) at which crushed wood springs back.
#[allow(dead_code)]
pub fn rebound() -> f64 {
    CRUSHING / (BEECH.young_across * BEECH.density).sqrt()
}

/// Limbs of a larger radius carry no leafy shoots of their own (m).
const THICK: f64 = 0.15;

/// Shape of a grown tree.
#[derive(Clone, Copy)]
pub struct TreeShape {
    pub strands: usize,
    /// Distance between neighbouring strands (m).
    pub pitch: f64,
    /// Longest wood cell (m).
    pub cell: f64,
    /// Height of the first fork (m).
    pub bole: f64,
    /// Extra width of the foot of the stem, and the height over which it fades (m).
    pub flare: [f64; 2],
    /// How much wider the stem is at the ground than at the first fork, besides the flare.
    pub taper: f64,
    /// Length from the first fork to the farthest tip (m).
    pub crown: f64,
    /// Share of the strands that leave with a side branch.
    pub side: [f64; 2],
    /// Angle between a side branch and its parent (rad).
    pub spread: f64,
    /// Extra width of the wood at a fork, as at the collar of a branch.
    pub collar: f64,
    /// Radii that a branch needs to turn into its direction, to become round, and to lose hold of its neighbour.
    pub turn: [f64; 3],
    /// Leafy side shoots for every metre of twig and of limb.
    pub shoots: f64,
    /// Mass of the leaves and of the twigs thinner than a strand (kg).
    pub burden: f64,
    pub seed: u64,
    /// Lean of the stem towards x (rad).
    pub lean: f64,
    pub cut: Option<FellingCut>,
}

/// Notch on the side towards x and saw plane from the other side, with a hinge in between.
#[derive(Clone, Copy)]
pub struct FellingCut {
    /// Height of the floor of the notch, and of the saw plane above it (m).
    pub height: f64,
    pub step: f64,
    /// Edges of the hinge towards the notch and the saw, from the middle of the stem (m).
    pub hinge: [f64; 2],
    /// Opening angle of the notch (rad) and width of the cut along its slope (m).
    pub opening: f64,
    pub kerf: f64,
}

/// Where a cell sits in the stem or branch it belongs to, at rest.
#[derive(Clone, Copy)]
pub struct Seat {
    /// Radius of the stem or branch (m).
    pub radius: f64,
    /// Direction away from the axis, in the frame of the cell; zero for a single strand.
    pub outward: Vec3,
}

/// A leafy side shoot, fixed to a cell.
#[derive(Clone, Copy)]
pub struct Shoot {
    pub cell: usize,
    /// Start and end in the frame of the cell.
    pub ends: [Vec3; 2],
}

pub struct BigTree {
    pub model: StrandModel,
    /// Radius of the foot of the stem (m).
    pub foot: f64,
    pub strands: Vec<Vec<u64>>,
    pub end_bonds: usize,
    pub seats: Vec<Seat>,
    pub shoots: Vec<Shoot>,
}

/// Uniform numbers in 0..1.
pub struct Dice(u64);

impl Dice {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    pub fn roll(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn within(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.roll()
    }
}

/// Station of a strand, with the axis and radius of the branch around it.
#[derive(Clone, Copy)]
pub struct Station {
    pub point: Vec3,
    pub corner: Vec3,
    pub axis: Vec3,
    pub side: Vec3,
    /// Number of strands in the bundle.
    pub count: usize,
    pub bundle: f64,
    pub radius: f64,
    /// Distance along the axes from the root (m).
    pub age: f64,
    pub joint: bool,
}

/// The first `n` sites of a hexagonal packing around its centre, moved so that they balance.
fn packing(n: usize, pitch: f64) -> Vec<[f64; 2]> {
    let radius = pitch / 3.0_f64.sqrt();
    let rings = (n as f64).sqrt().ceil() as i32 + 1;
    let mut sites = Vec::new();
    for q in -rings..=rings {
        for r in -rings..=rings {
            let (q, r) = (f64::from(q), f64::from(r));
            sites.push([1.5 * q * radius, pitch * (r + 0.5 * q)]);
        }
    }
    let from = [0.31 * pitch, 0.17 * pitch];
    let size = |s: &[f64; 2]| (s[0] - from[0]).hypot(s[1] - from[1]);
    sites.sort_by(|a, b| size(a).total_cmp(&size(b)));
    sites.truncate(n);
    centred(&sites)
}

fn mean(sites: &[[f64; 2]]) -> [f64; 2] {
    let n = sites.len() as f64;
    [0, 1].map(|k| sites.iter().map(|s| s[k]).sum::<f64>() / n)
}

fn centred(sites: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let m = mean(sites);
    sites.iter().map(|s| [s[0] - m[0], s[1] - m[1]]).collect()
}

/// New site of every strand: a permutation of `sites` that moves the strands little.
fn assign(from: &[[f64; 2]], mut sites: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    let cost = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
    let n = from.len();
    for i in 0..n {
        let near =
            |a: &usize, b: &usize| cost(from[i], sites[*a]).total_cmp(&cost(from[i], sites[*b]));
        let best = (i..n).min_by(near).unwrap_or(i);
        sites.swap(i, best);
    }
    for _ in 0..12 {
        let mut moved = false;
        for i in 0..n {
            for j in i + 1..n {
                let kept = cost(from[i], sites[i]) + cost(from[j], sites[j]);
                if cost(from[i], sites[j]) + cost(from[j], sites[i]) < kept - 1e-12 {
                    sites.swap(i, j);
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }
    sites
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bundle of strands about to grow on from `at`.
struct Bud {
    strands: Vec<usize>,
    sites: Vec<[f64; 2]>,
    at: Vec3,
    /// Direction and sideways axis.
    heading: Vec3,
    side: Vec3,
    towards: Vec3,
    azimuth: f64,
    age: f64,
}

struct Growth<'a> {
    shape: &'a TreeShape,
    dice: Dice,
    paths: Vec<Vec<Station>>,
}

impl Growth<'_> {
    fn radius(&self, strands: usize) -> f64 {
        self.shape.pitch * (strands as f64 * 3.0_f64.sqrt() / TAU).sqrt()
    }

    /// Widening of the stem at a height above the ground.
    fn foot(&self, height: f64) -> f64 {
        self.shape.widening(height)
    }

    /// Length from a bundle of so many strands to its farthest tip.
    fn reach(&self, strands: usize) -> f64 {
        self.shape.crown * (strands as f64 / self.shape.strands as f64).cbrt()
    }

    fn grow(&mut self, bud: Bud, bole: bool) {
        let n = bud.strands.len();
        let shape = *self.shape;
        let leaving = ((n as f64 * self.dice.within(shape.side[0], shape.side[1])).round()
            as usize)
            .clamp(1, n.max(2) - 1);
        let length = if bole {
            shape.bole
        } else if n == 1 {
            self.reach(1) * self.dice.within(0.8, 1.2)
        } else {
            (self.reach(n) - self.reach(n - leaving)) * self.dice.within(0.8, 1.2) + 0.12
        };
        let radius = self.radius(n);
        let sites = assign(&bud.sites, packing(n, shape.pitch));
        let turn = bud.heading.angle_between(bud.towards);
        let bend = (turn * (shape.turn[0] * radius + 0.15)).max(0.15);
        let settle = (1.3 * bend)
            .max(shape.turn[1] * radius)
            .min(length.max(1.3 * bend));
        let axis = bud.heading.cross(bud.towards).normalize_or_zero();
        let count = (length / 0.08).ceil().max(2.0) as usize;
        let step = length / count as f64;
        let (mut at, mut heading, mut side) = (bud.at, bud.heading, bud.side);
        let bow = Vec3::new(
            self.dice.within(-1.0, 1.0),
            0.0,
            self.dice.within(-1.0, 1.0),
        ) * 0.12;
        for k in 1..=count {
            let s = k as f64 * step;
            let before = heading;
            let mut wanted = if turn > 1e-6 {
                Quat::from_axis_angle(axis, turn * smooth(s / bend)) * bud.heading
            } else {
                bud.heading
            };
            if s > bend && !bole {
                let sag = if n < 4 { -0.10 } else { 0.10 };
                wanted = (heading + (Vec3::Y * sag + bow) * step).normalize();
            }
            heading = wanted;
            side = (Quat::from_rotation_arc(before, heading) * side).normalize();
            side = (side - heading * side.dot(heading)).normalize();
            at += (before + heading).normalize() * step;
            let across = heading.cross(side);
            let blend = smooth(s / settle);
            let taper = match n {
                1 => 1.0 - 0.6 * s / length,
                _ if bole => self.foot(at.y),
                _ => 1.0,
            };
            // The wood swells towards the forks at both ends.
            let near = |away: f64, over: f64| (-(away / (over * radius)).powi(2)).exp();
            let start = if bole { 0.0 } else { near(s, 3.0) };
            let end = if n > 1 { near(length - s, 1.5) } else { 0.0 };
            let collar = 1.0 + shape.collar * start.max(end);
            let wide = if bole { taper * collar } else { collar };
            for (i, &strand) in bud.strands.iter().enumerate() {
                let [x, y] = [0, 1].map(|c| bud.sites[i][c] * (1.0 - blend) + sites[i][c] * blend);
                self.paths[strand].push(Station {
                    point: at + (side * x + across * y) * wide,
                    corner: side,
                    axis: at,
                    side,
                    count: n,
                    bundle: radius * taper * collar,
                    radius: shape.pitch / 3.0_f64.sqrt() * taper * collar,
                    age: bud.age + s,
                    joint: false,
                });
            }
        }
        if n > 1 {
            self.fork(
                &bud.strands,
                &sites,
                leaving,
                [at, heading, side],
                [bud.azimuth, bud.age + length],
            );
        }
    }

    fn fork(
        &mut self,
        strands: &[usize],
        sites: &[[f64; 2]],
        leaving: usize,
        [at, heading, side]: [Vec3; 3],
        [azimuth, age]: [f64; 2],
    ) {
        let across = heading.cross(side);
        let mut azimuth = azimuth + 2.4 + self.dice.within(-0.35, 0.35);
        let mut away = side * azimuth.cos() + across * azimuth.sin();
        if away.y < -0.35 && heading.y < 0.8 {
            azimuth += PI;
            away = -away;
        }
        let direction = [azimuth.cos(), azimuth.sin()];
        let mut order: Vec<usize> = (0..strands.len()).collect();
        let lean = |i: &usize| sites[*i][0] * direction[0] + sites[*i][1] * direction[1];
        order.sort_by(|a, b| lean(b).total_cmp(&lean(a)));
        let share = leaving as f64 / strands.len() as f64;
        let spread = self.shape.spread * self.dice.within(0.85, 1.15) * (1.25 - share);
        let recoil = self.shape.spread * 0.55 * share;
        let children = [
            (order[..leaving].to_vec(), spread),
            (order[leaving..].to_vec(), -recoil),
        ];
        for (members, angle) in children {
            let own: Vec<_> = members.iter().map(|&i| sites[i]).collect();
            let middle = mean(&own);
            let mut towards = heading * angle.cos() + away * angle.sin();
            towards = (towards + Vec3::Y * 0.10).normalize();
            if towards.y < -0.15 {
                towards = towards.with_y(-0.15).normalize();
            }
            let bud = Bud {
                strands: members.iter().map(|&i| strands[i]).collect(),
                sites: centred(&own),
                at: at + (side * middle[0] + across * middle[1]) * (1.0 + self.shape.collar),
                heading,
                side,
                towards,
                azimuth,
                age,
            };
            self.grow(bud, false);
        }
    }
}

impl FellingCut {
    /// Open the slope of the notch, and end cells on its floor and in the plane of the back cut.
    fn apply(&self, paths: &mut Vec<Vec<Station>>) {
        let level = |path: &[Station], y: f64| {
            let i = path.partition_point(|s| s.point.y < y).max(1);
            let ends = [path[i - 1].point.y, path[i].point.y];
            (i, station(&path[i - 1..=i], &ends, y))
        };
        let near = |s: &Station, t: &Station| s.point.distance(t.point) < 0.02;
        let mut tops = Vec::new();
        for path in paths.iter_mut() {
            let (i, mut floor) = level(path, self.height);
            let deep = floor.point.x - self.hinge[0];
            floor.joint = true;
            if deep > 0.0 {
                let gap = (deep * self.opening.tan()).max(0.04);
                let (j, head) = level(path, self.height + gap);
                let (_, foot) = level(path, self.height + gap - self.kerf);
                let mut top = path.split_off(j);
                if near(&top[0], &head) {
                    top.remove(0);
                }
                top.insert(0, head);
                tops.push(top);
                path.truncate(i);
                path.extend([floor, foot]);
            } else if floor.point.x < self.hinge[1] {
                let (i, mut at) = level(path, self.height + self.step);
                at.joint = true;
                path.insert(i, at);
            }
        }
        paths.append(&mut tops);
    }
}

/// Value of a path at the distance `at` from its start.
fn station(path: &[Station], arcs: &[f64], at: f64) -> Station {
    let i = arcs.partition_point(|&a| a < at).clamp(1, path.len() - 1);
    let t = ((at - arcs[i - 1]) / (arcs[i] - arcs[i - 1])).clamp(0.0, 1.0);
    let (a, b) = (path[i - 1], path[i]);
    Station {
        point: a.point.lerp(b.point, t),
        corner: a.corner.lerp(b.corner, t),
        axis: a.axis.lerp(b.axis, t),
        age: a.age + (b.age - a.age) * t,
        side: a.side.lerp(b.side, t),
        ..b
    }
}

impl TreeShape {
    fn widening(&self, height: f64) -> f64 {
        let taper = self.taper * (1.0 - height / self.bole).clamp(0.0, 1.0);
        1.0 + self.flare[0] * (-height / self.flare[1]).exp() + taper
    }

    /// Radius of the stem at a height below the first fork (m).
    pub fn stem_radius(&self, height: f64) -> f64 {
        self.pitch * (self.strands as f64 * 3.0_f64.sqrt() / TAU).sqrt() * self.widening(height)
    }

    pub fn grow(&self, grain: Grain) -> Result<BigTree> {
        let (dice, paths) = self.paths();
        self.weave(grain, dice, &paths)
    }

    pub fn paths(&self) -> (Dice, Vec<Vec<Station>>) {
        let mut growth = Growth {
            shape: self,
            dice: Dice::new(self.seed),
            paths: vec![Vec::new(); self.strands],
        };
        let sites = packing(self.strands, self.pitch);
        let foot = growth.foot(0.0);
        let radius = growth.radius(self.strands) * foot;
        for (path, [x, z]) in growth.paths.iter_mut().zip(&sites) {
            path.push(Station {
                point: Vec3::new(*z, 0.0, *x) * foot,
                corner: Vec3::Z,
                axis: Vec3::ZERO,
                side: Vec3::Z,
                count: self.strands,
                bundle: radius,
                radius: self.pitch / 3.0_f64.sqrt() * foot,
                age: 0.0,
                joint: false,
            });
        }
        let up = Vec3::new(self.lean.sin(), self.lean.cos(), 0.0);
        let bud = Bud {
            strands: (0..self.strands).collect(),
            sites,
            at: Vec3::ZERO,
            heading: up,
            side: Vec3::Z,
            towards: up,
            age: 0.0,
            azimuth: growth.dice.within(0.0, TAU),
        };
        growth.grow(bud, true);
        let Growth {
            dice, mut paths, ..
        } = growth;
        self.prune(&mut paths);
        if let Some(cut) = self.cut {
            cut.apply(&mut paths);
        }
        (dice, paths)
    }

    /// Cut twigs off before they grow through other wood.
    fn prune(&self, paths: &mut [Vec<Station>]) {
        const CLEAR: f64 = 0.03;
        const BOX: f64 = 0.2;
        let slot = |p: Vec3| [p.x, p.y, p.z].map(|x| (x / BOX).floor() as i64);
        let mut wood: HashMap<[i64; 3], Vec<[usize; 2]>> = HashMap::new();
        for (path, stations) in paths.iter().enumerate() {
            for (k, s) in stations.iter().enumerate() {
                wood.entry(slot(s.point)).or_default().push([path, k]);
            }
        }
        // Twigs of up to three strands.
        let thin = |s: &Station| s.count <= 3;
        // Index of the last place that a path shares with another one.
        let shared = |paths: &[Vec<Station>], path: usize, other: usize| {
            let together = |s: &Station| {
                let i = paths[other].partition_point(|t| t.age < s.age - 1e-9);
                let twin = paths[other].get(i);
                twin.is_some_and(|t| t.axis.distance(s.axis) < 1e-9)
            };
            paths[path].partition_point(together).max(1) - 1
        };
        for path in 0..paths.len() {
            let Some(first) = paths[path].iter().position(thin) else {
                continue;
            };
            let blocked = |k: usize| {
                let s = paths[path][k];
                let u = (s.point - paths[path][k - 1].point) / 2.0;
                let [x, y, z] = slot(s.point);
                (0..27).any(|n| {
                    let near = [x + n % 3 - 1, y + n / 3 % 3 - 1, z + n / 9 - 1];
                    wood.get(&near).into_iter().flatten().any(|&[other, j]| {
                        let Some(t) = paths[other].get(j).filter(|_| other != path) else {
                            return false;
                        };
                        if s.point.distance(t.point) > BOX {
                            return false;
                        }
                        let v = (t.point - paths[other][j.max(1) - 1].point) / 2.0;
                        let gap = (t.point - v) - (s.point - u);
                        if axis_distance(gap, u, v) >= s.radius + t.radius + CLEAR {
                            return false;
                        }
                        // Wood that left the same fork lies close until the two have parted.
                        let fork = paths[path][shared(paths, path, other)].age;
                        let parting = s.age.min(t.age) - fork < 0.16;
                        !parting
                    })
                })
            };
            let reach = paths[path].len();
            if let Some(end) = (first + 1..reach).find(|&k| blocked(k)) {
                // All strands of the twig end here, so that none is left to carry it alone.
                let keep = (end - 1).max(first).min(reach);
                let last = paths[path][keep.min(reach - 1)];
                for other in 0..paths.len() {
                    let i = paths[other].partition_point(|t| t.age < last.age - 1e-9);
                    let twin = paths[other].get(i);
                    if twin.is_some_and(|t| t.axis.distance(last.axis) < 1e-9) {
                        paths[other].truncate(i);
                    }
                }
            }
        }
    }

    /// Whether leafy shoots grow on a limb here: not on the stem nor on very thick wood.
    fn leafy(&self, s: &Station) -> bool {
        s.age > self.bole + 2.0 * s.bundle && s.bundle < THICK
    }

    /// Share of a line of shoots that a strand carries here: thinner twigs carry fewer, the strands of
    /// a limb share one line, and the bole is bare.
    pub fn line(&self, s: &Station) -> f64 {
        if s.count == 1 {
            s.radius * 3.0_f64.sqrt() / self.pitch
        } else if self.leafy(s) {
            (self.pitch / s.bundle).powi(2) * 3.0_f64.sqrt() / TAU
        } else {
            0.0
        }
    }

    /// Mass of the leaves and thin twigs on every metre of a full line of shoots (kg/m).
    pub fn burden_per_length(&self, paths: &[Vec<Station>]) -> f64 {
        let lines: f64 = paths
            .iter()
            .flat_map(|path| path.windows(2))
            .map(|p| self.line(&p[1]) * p[0].point.distance(p[1].point))
            .sum();
        self.burden / lines
    }

    fn weave(&self, grain: Grain, mut dice: Dice, paths: &[Vec<Station>]) -> Result<BigTree> {
        let arcs: Vec<Vec<f64>> = paths
            .iter()
            .map(|path| {
                let mut arcs = vec![0.0];
                for pair in path.windows(2) {
                    arcs.push(arcs[arcs.len() - 1] + pair[0].point.distance(pair[1].point));
                }
                arcs
            })
            .collect();
        let burden = self.burden_per_length(paths);
        let desc = WeaveDesc {
            paths: paths
                .iter()
                .map(|path| {
                    path.iter()
                        .map(|s| StrandPoint {
                            position: s.point,
                            corner: s.corner,
                            radius: s.radius,
                            joint: s.joint,
                            carried: burden * self.line(s),
                            stiffness: if 2.0 * s.bundle < TWIG {
                                YOUNG_WOOD
                            } else {
                                1.0
                            },
                        })
                        .collect()
                })
                .collect(),
            cell_length: self.cell,
            grain,
            pin_below: Some(1e-6),
            seed: self.seed,
        };
        // Strands of one branch share its axis; those that part keep together over the crotch.
        let apart = |a: usize, b: usize| {
            let (a, b) = (&paths[a], &paths[b]);
            let mut last = 0;
            for (i, s) in a.iter().enumerate() {
                let j = b.partition_point(|t| t.age < s.age - 1e-9);
                if b.get(j).is_some_and(|t| t.axis.distance(s.axis) < 1e-9) {
                    last = i;
                }
            }
            last
        };
        let mut parting = vec![0.0; paths.len() * paths.len()];
        for a in 0..paths.len() {
            for b in 0..paths.len() {
                let last = apart(a, b);
                let branch = paths[a][last].bundle;
                parting[a * paths.len() + b] = arcs[a][last] + self.turn[2] * branch + 0.1;
            }
        }
        let join = |[a, b]: [usize; 2], at: [f64; 2]| {
            at[0] < parting[a * paths.len() + b] && at[1] < parting[b * paths.len() + a]
        };
        let weave = desc.build_where(&join)?;
        let cells = weave.model.fibers();
        let mut seats = Vec::with_capacity(cells.len());
        let mut shoots = Vec::new();
        for (strand, ids) in weave.strands.iter().enumerate() {
            for &id in ids {
                let (cell, along) = (id as usize, weave.arcs[id as usize]);
                let s = station(&paths[strand], &arcs[strand], along);
                let pose = cells[cell].rest;
                let away = pose.position - s.axis;
                let forward = pose.rotation * Vec3::Z;
                let away = away - forward * away.dot(forward);
                let single = s.count == 1;
                seats.push(Seat {
                    radius: s.bundle,
                    outward: if single {
                        Vec3::ZERO
                    } else {
                        pose.rotation.conjugate() * away.normalize_or_zero()
                    },
                });
                // The bole stays bare. On limbs only the strands at the rim carry shoots.
                let rim = pose.position.distance(s.axis) > s.bundle - 1.1 * self.pitch;
                let around = (TAU * s.bundle / self.pitch).max(1.0);
                // Every twig ends in a leafy tip.
                if single && ids.last() == Some(&id) {
                    let half = cells[cell].shape.vertices()[6].z;
                    let along = (Vec3::Z + pose.rotation.conjugate() * Vec3::Y * 0.2).normalize();
                    shoots.push(Shoot {
                        cell,
                        ends: [
                            Vec3::Z * half,
                            Vec3::Z * half + along * dice.within(0.25, 0.4),
                        ],
                    });
                }
                if single || (rim && self.leafy(&s)) {
                    let share = if single { self.line(&s) } else { 1.0 / around };
                    let outward = if single {
                        Vec3::ZERO
                    } else {
                        away.normalize_or_zero()
                    };
                    let length = 2.0 * cells[cell].shape.vertices()[6].z;
                    let mut count = self.shoots * length * share;
                    while dice.roll() < count {
                        shoots.push(self.sprout(cell, pose.rotation, outward, s, &mut dice));
                        count -= 1.0;
                    }
                }
            }
        }
        Ok(BigTree {
            model: weave.model,
            foot: self.stem_radius(0.0),
            strands: weave.strands,
            end_bonds: weave.end_bonds,
            seats,
            shoots,
        })
    }

    /// A shoot on the cell of a twig, or on the outer side of a limb.
    fn sprout(
        &self,
        cell: usize,
        rotation: Quat,
        outward: Vec3,
        at: Station,
        dice: &mut Dice,
    ) -> Shoot {
        let forward = rotation * Vec3::Z;
        let turn = dice.within(0.0, TAU);
        let flat = forward.any_orthonormal_vector();
        let around = flat * turn.cos() + forward.cross(flat) * turn.sin();
        let radial = (around * if outward == Vec3::ZERO { 1.0 } else { 0.4 } + outward).normalize();
        let along = (radial * 0.8 + forward * 0.55 + Vec3::Y * 0.4).normalize();
        let start = forward * (dice.within(-0.4, 0.4) * self.cell) + radial * (0.8 * at.radius);
        let reach = dice.within(0.25, 0.50);
        let back = rotation.conjugate();
        Shoot {
            cell,
            ends: [back * start, back * (start + along * reach)],
        }
    }
}
