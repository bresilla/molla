//! Explicit time stepping of a [`StrandModel`] for large bundles that tear fiber by fiber.
//!
//! Every bond is a spring in six directions with its own strength, every cell a rigid body, and
//! one step costs one pass over the bonds and one over the cells. The step is set by the
//! stiffest bond, so a second takes tens of thousands of steps, but nothing is iterated and
//! cost grows linearly with the number of fibers. The coupled implicit solve
//! ([`super::CoupledConfig`]) takes long steps and suits trees of up to a few hundred cells.

use super::{Bond, StrandModel, invalid};
use molla_core::Result;
use molla_geometry::convex_cut::RigidCellMotion;
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;

/// Strength of a bond by direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strength {
    /// Unit normal of the joined faces in the first fiber's frame.
    pub normal: Vec3,
    /// Force along the normal at which the bond tears (N).
    pub tension: Real,
    /// Force along the normal at which the bond yields in compression (N).
    pub compression: Real,
    /// Force across the normal at which the bond shears off (N).
    pub shear: Real,
    /// Moment about axes across the normal at which the bond tears (N m).
    pub bending: Real,
    /// Moment about the normal at which the bond shears off (N m).
    pub twist: Real,
}

impl Strength {
    /// Strength of `bond`: its own, or its force and torque limits taken along the grain.
    fn of(bond: &Bond) -> Self {
        let (force, torque) = (bond.material.force_limit, bond.material.torque_limit);
        bond.strength.unwrap_or(Self {
            normal: Vec3::Z,
            tension: force.z,
            compression: Real::INFINITY,
            shear: force.x.min(force.y),
            bending: torque.x.min(torque.y),
            twist: torque.z,
        })
    }

    pub fn validate(self) -> Result<()> {
        let positive = [
            self.tension,
            self.compression,
            self.shear,
            self.bending,
            self.twist,
        ];
        if (self.normal.length_squared() - 1.0).abs() > 1e-9
            || positive.iter().any(|v| v.is_nan() || *v <= 0.0)
        {
            return Err(invalid("invalid bond strength"));
        }
        Ok(())
    }
}

/// Spring and dashpot in series beside every bond (standard linear solid): it damps motion
/// around the relaxation rate and leaves static loads and rigid motion alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Relaxation {
    /// Stiffness of the branch as a fraction of the bond's.
    pub ratio: Real,
    /// Relaxation time (s).
    pub time: Real,
}

impl Relaxation {
    /// Damping ratio of a mode of angular frequency `omega` (rad/s).
    pub fn damping_ratio(self, omega: Real) -> Real {
        let x = omega * self.time;
        0.5 * self.ratio * x / (1.0 + x * x)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ExplicitConfig {
    pub gravity: Vec3,
    pub ground_height: Option<Real>,
    pub friction: Real,
    /// Lever arm of rolling resistance on the ground, as a fraction of the cell radius.
    pub rolling: Real,
    pub relaxation: Relaxation,
    /// Contact between cells that no bond joins.
    pub contacts: bool,
    /// Greatest speed (m/s) at which a contact pushes its two sides apart. A material that is crushed
    /// springs back at about its crushing strength over the root of stiffness times density. `None`
    /// gives back all that the contact has stored.
    pub rebound: Option<Real>,
    /// Time step as a fraction of the stability limit.
    pub safety: Real,
}

impl Default for ExplicitConfig {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            ground_height: Some(0.0),
            friction: 0.5,
            rolling: 0.1,
            relaxation: Relaxation {
                ratio: 0.2,
                time: 0.05,
            },
            contacts: true,
            rebound: None,
            safety: 0.8,
        }
    }
}

impl ExplicitConfig {
    pub fn validate(self) -> Result<()> {
        let bad = |v: Real| !v.is_finite() || v < 0.0;
        if !self.gravity.is_finite()
            || self.ground_height.is_some_and(|h| !h.is_finite())
            || bad(self.friction)
            || bad(self.rolling)
            || self.rebound.is_some_and(|v| !v.is_finite() || v <= 0.0)
            || bad(self.relaxation.ratio)
            || bad(self.relaxation.time)
            || self.relaxation.time == 0.0
            || !(0.01..=0.95).contains(&self.safety)
        {
            return Err(invalid("invalid explicit step parameters"));
        }
        Ok(())
    }

    /// Share of its push that a contact keeps while its sides part at the speed `opening`.
    fn kept(self, opening: Real) -> Real {
        self.rebound
            .map_or(1.0, |most| (1.0 - opening.max(0.0) / most).max(0.0))
    }
}

/// Load on one cell, held over a call of `advance`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellLoad {
    /// Velocity of the air around the cell (m/s).
    pub air: Vec3,
    /// Drag force per squared relative air speed (N s^2/m^2).
    pub drag: Real,
    /// Extra force on the centre of mass (N).
    pub force: Vec3,
}

/// Damping time of the bonds as a fraction of the step.
pub(super) const BOND_DAMPING: Real = 0.2;
/// Squared step times contact frequency, and the contact damping per step.
pub(super) const CONTACT_STIFFNESS: Real = 0.03;
pub(super) const CONTACT_DAMPING: Real = 0.12;
/// Contacts on one cell from which on they share the stiffness of this many.
const CROWD: Real = 2.0;
/// Most neighbours without a bond that one cell keeps contact with.
pub(super) const NEIGHBORS: usize = 48;
/// How far beyond their reach the search sees two cells that move alike, in cell radii.
const MARGIN: Real = 0.15;
/// Way of the fast cells from one search to the next, in radii of a usual cell.
const WAY: Real = 0.5;
/// Share of the cells that may be faster than the speed that sets the time between searches. The
/// search looks farther for them instead.
const STRAYS: Real = 1e-3;

/// Cell quantities the step reads; lengths are measured from the centre of mass.
#[derive(Clone, Debug)]
pub(super) struct Cell {
    pub inverse_mass: Real,
    /// Body-frame inverse inertia, zero for a pinned cell.
    pub inverse: Mat3,
    /// Ball radius and half segment along the body Z axis of the contact capsule.
    pub radius: Real,
    pub half: Real,
    /// Contact radius against cells that no bond joins; no such pair touches at rest.
    pub reach: Real,
    pub local_com: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Link {
    pub cells: [usize; 2],
    pub anchors: [Vec3; 2],
    pub rest_offset: Vec3,
    pub rest_rotation: Quat,
    pub translation: Vec3,
    pub rotation: Vec3,
    pub strength: Strength,
    pub damage_rate: Real,
    /// Axis distance below which the two cells touch once the bond is gone.
    pub touch: Real,
}

impl Link {
    /// Whether the bond joins two cells of one strand end to end.
    fn is_joint(&self) -> bool {
        self.strength.normal.z.abs() > 0.7
    }
}

/// Arrays of one model for explicit stepping, on the CPU or the GPU.
#[derive(Clone, Debug)]
pub(super) struct Lattice {
    pub cells: Vec<Cell>,
    pub links: Vec<Link>,
    /// Links of every cell as `2 * link + side`, and where each cell's part starts.
    pub edges: Vec<u32>,
    pub starts: Vec<u32>,
    /// Longest distance between touching cell centres.
    pub span: Real,
    /// Middle radius of the cells.
    pub usual: Real,
    pub step: Real,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LinkState {
    pub damage: Real,
    /// Permanent shortening along the normal, negative in compression.
    pub plastic: Real,
    /// Strain of the relaxing branch; in a torn bond the first is the sliding spring.
    pub slip: Vec3,
    pub turn: Vec3,
    /// Axis distance at which the parts of a torn bond touch.
    pub width: Real,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CellState {
    pub center: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub momentum: Vec3,
    pub omega: Vec3,
    /// Sliding springs of the two capsule ends on the ground.
    pub slip: [[Real; 2]; 2],
}

/// Closest points of the segments `a +- u` and `b +- v`, as factors of `u` and `v`. Parallel
/// segments meet in the middle of their common stretch.
pub(super) fn closest(gap: Vec3, u: Vec3, v: Vec3) -> (Real, Real) {
    let (uu, vv, uv) = (u.dot(u), v.dot(v), u.dot(v));
    let (gu, gv) = (gap.dot(u), gap.dot(v));
    let unit = |x: Real| x.clamp(-1.0, 1.0);
    if uu <= 1e-12 {
        return (0.0, if vv > 1e-12 { unit(-gv / vv) } else { 0.0 });
    }
    if vv <= 1e-12 {
        return (unit(gu / uu), 0.0);
    }
    let determinant = uu * vv - uv * uv;
    let s = if determinant > 1e-3 * uu * vv {
        unit((gu * vv - gv * uv) / determinant)
    } else {
        let (centre, half) = (gu / uu, uv.abs() / uu);
        let (low, high) = ((centre - half).max(-1.0), (centre + half).min(1.0));
        unit(0.5 * (low + high))
    };
    let t = unit((s * uv - gv) / vv);
    (unit((gu + t * uv) / uu), t)
}

impl Lattice {
    pub fn new(model: &StrandModel, config: ExplicitConfig) -> Result<Self> {
        config.validate()?;
        let mut cells = Vec::with_capacity(model.fibers.len());
        for fiber in &model.fibers {
            let vertices = fiber.shape.vertices();
            let com = fiber.mass.local_com;
            let half_length = vertices
                .iter()
                .map(|v| (v.z - com.z).abs())
                .fold(0.0, Real::max);
            let radius = (fiber.mass.mass
                / (fiber.density * 2.0 * half_length * 2.0 * 3.0_f64.sqrt()))
            .sqrt()
            .min(half_length);
            cells.push(Cell {
                inverse_mass: fiber.inverse_mass(),
                inverse: if fiber.pin.is_some() {
                    Mat3::ZERO
                } else {
                    fiber.mass.inverse_inertia()?
                },
                radius,
                half: half_length - radius,
                reach: radius,
                local_com: com,
            });
        }
        let mut links = Vec::with_capacity(model.bonds.len());
        for bond in &model.bonds {
            let strength = Strength::of(bond);
            strength.validate()?;
            let ids = bond.fibers.map(|id| model.indices[&id]);
            let [a, b] = ids.map(|i| &model.fibers[i]);
            let rest_center = |i: usize| {
                let f = &model.fibers[ids[i]];
                f.rest.transform_point(f.mass.local_com)
            };
            let (u, v) = (
                a.rest.rotation * Vec3::Z * cells[ids[0]].half,
                b.rest.rotation * Vec3::Z * cells[ids[1]].half,
            );
            let gap = rest_center(1) - rest_center(0);
            let (s, t) = closest(gap, u, v);
            links.push(Link {
                cells: ids,
                anchors: [
                    bond.anchors[0] - a.mass.local_com,
                    bond.anchors[1] - b.mass.local_com,
                ],
                rest_offset: bond.rest_offset,
                rest_rotation: bond.rest_rotation,
                translation: bond.material.translation.recip(),
                rotation: bond.material.rotation.recip(),
                strength,
                damage_rate: bond.material.damage_rate,
                touch: (cells[ids[0]].radius + cells[ids[1]].radius)
                    .min((gap + v * t - u * s).length()),
            });
        }
        let mut joined = vec![Vec::new(); cells.len()];
        for (j, link) in links.iter().enumerate() {
            for side in 0..2 {
                joined[link.cells[side]].push((2 * j + side) as u32);
            }
        }
        let mut starts = vec![0];
        let mut edges = Vec::with_capacity(2 * links.len());
        for list in joined {
            edges.extend(list);
            starts.push(edges.len() as u32);
        }
        let span = 2.0 * cells.iter().map(|c| c.half + c.radius).fold(0.0, Real::max);
        let mut radii: Vec<Real> = cells.iter().map(|c| c.radius).collect();
        let middle = radii.len() / 2;
        let usual = *radii.select_nth_unstable_by(middle, Real::total_cmp).1;
        let mut lattice = Self {
            cells,
            links,
            edges,
            starts,
            span,
            usual,
            step: 0.0,
        };
        lattice.clear_rest_overlap(model);
        lattice.step = config.safety * lattice.critical_step(model, config.relaxation.ratio);
        if !lattice.step.is_normal() {
            return Err(invalid("no stable explicit step"));
        }
        Ok(lattice)
    }

    /// Steps from one search to the next and the speed (m/s) that any cell may be given meanwhile,
    /// for cells that now move at these speeds.
    pub fn pace(&self, speeds: impl Iterator<Item = Real>) -> (usize, Real) {
        let mut speeds: Vec<Real> = speeds.collect();
        let strays = (STRAYS * speeds.len() as Real) as usize;
        let (_, &mut fast, _) = speeds.select_nth_unstable_by(strays, |a, b| b.total_cmp(a));
        let steps = (WAY * self.usual / (fast * self.step)) as usize;
        (steps.max(1), fast)
    }

    pub fn joined(&self, a: usize, b: usize) -> bool {
        self.edges[self.starts[a] as usize..self.starts[a + 1] as usize]
            .iter()
            .any(|&e| self.links[e as usize / 2].cells[1 - e as usize % 2] == b)
    }

    /// Shrink the contact radius of cells that lie closer to a cell without a common bond than
    /// their radii allow.
    fn clear_rest_overlap(&mut self, model: &StrandModel) {
        let states: Vec<_> = model
            .fibers
            .iter()
            .map(|f| CellState {
                center: f.rest.transform_point(f.mass.local_com),
                rotation: f.rest.rotation,
                velocity: Vec3::ZERO,
                momentum: Vec3::ZERO,
                omega: Vec3::ZERO,
                slip: [[0.0; 2]; 2],
            })
            .collect();
        let grid = Grid::new(&states, self.span);
        let reach: Vec<Real> = (0..self.cells.len())
            .into_par_iter()
            .map(|i| {
                let mut reach = self.cells[i].radius;
                grid.visit(states[i].center, |j| {
                    if i == j || self.joined(i, j) {
                        return;
                    }
                    let distance = self.axis_gap(&states, i, j).length();
                    let share =
                        self.cells[i].radius / (self.cells[i].radius + self.cells[j].radius);
                    reach = reach.min(0.98 * distance * share);
                });
                reach
            })
            .collect();
        for (cell, reach) in self.cells.iter_mut().zip(reach) {
            cell.reach = reach;
        }
    }

    /// Vector from the axis of cell `a` to that of `b` at their closest points.
    fn axis_gap(&self, states: &[CellState], a: usize, b: usize) -> Vec3 {
        let axis = |i: usize| states[i].rotation * Vec3::Z * self.cells[i].half;
        let (u, v) = (axis(a), axis(b));
        let gap = states[b].center - states[a].center;
        let (s, t) = closest(gap, u, v);
        gap + v * t - u * s
    }

    /// Largest stable step of the undamaged bonds, from the highest frequency of the rest state.
    fn critical_step(&self, model: &StrandModel, ratio: Real) -> Real {
        let rotations: Vec<_> = model
            .fibers
            .iter()
            .map(|f| Mat3::from_quat(f.rest.rotation))
            .collect();
        let inverse: Vec<_> = self
            .cells
            .iter()
            .zip(&rotations)
            .map(|(c, r)| *r * c.inverse * r.transpose())
            .collect();
        let mut x: Vec<[Vec3; 2]> = (0..self.cells.len())
            .map(|i| {
                let wave = |k: usize| ((i * 6 + k) as Real * 2.399_963).sin();
                [
                    Vec3::new(wave(0), wave(1), wave(2)),
                    Vec3::new(wave(3), wave(4), wave(5)) / self.cells[i].radius,
                ]
            })
            .collect();
        let mut top: Real = 0.0;
        for _ in 0..120 {
            let forces: Vec<[Vec3; 3]> = self
                .links
                .par_iter()
                .map(|link| {
                    let [a, b] = link.cells;
                    let (ra, rb) = (
                        rotations[a] * link.anchors[0],
                        rotations[b] * link.anchors[1],
                    );
                    let gap = rotations[a] * link.rest_offset;
                    let shift = x[b][0] + x[b][1].cross(rb) - x[a][0] - x[a][1].cross(ra + gap);
                    let local = rotations[a].transpose();
                    let force = rotations[a] * (link.translation * (local * shift));
                    let moment = rotations[a] * (link.rotation * (local * (x[b][1] - x[a][1])));
                    [
                        force,
                        (ra + gap).cross(force) + moment,
                        -rb.cross(force) - moment,
                    ]
                })
                .collect();
            let next: Vec<[Vec3; 2]> = (0..self.cells.len())
                .into_par_iter()
                .map(|i| {
                    let (mut force, mut torque) = (Vec3::ZERO, Vec3::ZERO);
                    for &edge in &self.edges[self.starts[i] as usize..self.starts[i + 1] as usize] {
                        let load = &forces[edge as usize / 2];
                        if edge % 2 == 0 {
                            force -= load[0];
                            torque -= load[1];
                        } else {
                            force += load[0];
                            torque -= load[2];
                        }
                    }
                    [force * self.cells[i].inverse_mass, inverse[i] * torque]
                })
                .collect();
            let size = |v: &[[Vec3; 2]]| {
                v.iter()
                    .zip(&self.cells)
                    .map(|(v, c)| {
                        v[0].length_squared() + v[1].length_squared() * c.radius * c.radius
                    })
                    .sum::<Real>()
                    .sqrt()
            };
            let grown = size(&next);
            top = grown / size(&x);
            if grown == 0.0 {
                break;
            }
            x = next.into_iter().map(|v| v.map(|v| v / grown)).collect();
        }
        let stiffest = 1.05 * top.max(1.0) * (1.0 + ratio);
        2.0 / (stiffest * (1.0 + 2.0 * BOND_DAMPING)).sqrt()
    }
}

/// Uniform grid over cell centres; any two within one spacing lie in neighbouring boxes.
pub(super) struct Grid {
    spacing: Real,
    boxes: HashMap<[i64; 3], Vec<usize>>,
}

impl Grid {
    pub fn new(states: &[CellState], spacing: Real) -> Self {
        let mut boxes: HashMap<_, Vec<_>> = HashMap::new();
        for (i, state) in states.iter().enumerate() {
            boxes
                .entry(Self::key(state.center, spacing))
                .or_default()
                .push(i);
        }
        Self { spacing, boxes }
    }

    fn key(point: Vec3, spacing: Real) -> [i64; 3] {
        (point / spacing).to_array().map(|v| v.floor() as i64)
    }

    pub fn visit(&self, point: Vec3, mut each: impl FnMut(usize)) {
        let [x, y, z] = Self::key(point, self.spacing);
        for i in x - 1..=x + 1 {
            for j in y - 1..=y + 1 {
                for k in z - 1..=z + 1 {
                    for &cell in self.boxes.get(&[i, j, k]).into_iter().flatten() {
                        each(cell);
                    }
                }
            }
        }
    }
}

/// Contact of two capsules: force on the first and the two arms it acts at.
struct Touch {
    force: Vec3,
    arms: [Vec3; 2],
}

/// Explicit stepping on the CPU in double precision, the reference of the GPU version.
pub struct ExplicitStrands {
    pub(super) lattice: Lattice,
    config: ExplicitConfig,
    states: Vec<CellState>,
    links: Vec<LinkState>,
    loads: Vec<CellLoad>,
    /// Cells near enough to press on each cell at the last search.
    crowd: Vec<usize>,
    /// Strain of the wood along every cell.
    stretch: Vec<Real>,
    time: Real,
    fastest: Real,
    /// Cells that each cell was looked at with after the last search.
    listed: Vec<Vec<usize>>,
    missed: [Real; 2],
    /// Speed that any cell may be given before the next search.
    fast: Real,
}

impl ExplicitStrands {
    pub fn new(model: &StrandModel, config: ExplicitConfig) -> Result<Self> {
        let lattice = Lattice::new(model, config)?;
        Ok(Self {
            states: start_states(model, &lattice),
            links: start_links(model),
            loads: vec![CellLoad::default(); lattice.cells.len()],
            crowd: vec![0; lattice.cells.len()],
            stretch: vec![0.0; lattice.cells.len()],
            lattice,
            config,
            time: 0.0,
            fastest: 0.0,
            listed: Vec::new(),
            missed: [0.0; 2],
            fast: 0.0,
        })
    }

    /// Length of one step (s).
    pub fn step_size(&self) -> Real {
        self.lattice.step
    }

    pub fn time(&self) -> Real {
        self.time
    }

    /// Deepest contact (m) that a search found without the search before having listed the two
    /// cells, and the speed (m/s) between them.
    pub fn missed(&self) -> [Real; 2] {
        self.missed
    }

    /// Greatest speed any cell has had in any step (m/s).
    pub fn fastest(&self) -> Real {
        self.fastest
    }

    pub fn set_loads(&mut self, loads: &[CellLoad]) -> Result<()> {
        check_loads(loads, self.states.len())?;
        self.loads.copy_from_slice(loads);
        Ok(())
    }

    /// Break the bonds with these indices, as a saw does.
    pub fn sever(&mut self, bonds: &[usize]) -> Result<()> {
        if bonds.iter().any(|&i| i >= self.links.len()) {
            return Err(invalid("no such bond"));
        }
        for &i in bonds {
            self.links[i] = LinkState {
                damage: 1.0,
                ..self.links[i]
            };
            self.links[i].slip = Vec3::ZERO;
        }
        Ok(())
    }

    /// Stop every cell where it is.
    pub fn halt(&mut self) {
        for state in &mut self.states {
            (state.velocity, state.omega) = (Vec3::ZERO, Vec3::ZERO);
        }
    }

    /// Pose and velocity of every cell, in the order of the model.
    pub fn motions(&self) -> Vec<RigidCellMotion> {
        self.states
            .iter()
            .zip(&self.lattice.cells)
            .map(|(s, c)| motion(s, c))
            .collect()
    }

    /// Lost fraction of every bond, in the order of the model.
    pub fn damage(&self) -> Vec<Real> {
        self.links.iter().map(|l| l.damage).collect()
    }

    /// Take `steps` steps. Pairs of cells that may touch are searched at the start, and
    /// again before any cell may have gone farther than the search looks.
    pub fn advance(&mut self, steps: usize) -> Result<()> {
        let mut left = steps;
        while left > 0 {
            let mut some = left;
            let mut pairs = vec![Vec::new(); self.states.len()];
            if self.config.contacts {
                let speeds = self.states.iter().map(|s| s.velocity.length());
                let (steps, fast) = self.lattice.pace(speeds);
                (some, self.fast) = (left.min(steps), fast);
                let found = self.neighbors(some as Real * self.lattice.step);
                (pairs, self.crowd) = found.into_iter().unzip();
                self.note_missed(&pairs);
            }
            for _ in 0..some {
                self.step(&pairs);
            }
            left -= some;
            self.listed = pairs;
        }
        self.time += steps as Real * self.lattice.step;
        if self
            .states
            .iter()
            .any(|s| !s.center.is_finite() || !s.rotation.is_finite() || !s.omega.is_finite())
        {
            return Err(invalid("explicit step diverged"));
        }
        Ok(())
    }

    /// Whether two cells are to be looked at until the next search, and whether they press on each
    /// other so soon that they count as a crowd.
    fn near(&self, i: usize, j: usize, touching: Real, horizon: Real) -> [bool; 2] {
        let (a, b) = (&self.lattice.cells[i], &self.lattice.cells[j]);
        let rim = |k: usize, c: &Cell| self.states[k].omega.length() * (c.half + c.radius);
        let slide = self.states[i].velocity.distance(self.states[j].velocity);
        let speed = slide + rim(i, a) + rim(j, b);
        let margin = MARGIN * a.radius.min(b.radius);
        // One cell may be stopped while the other goes on, or be hit and then move like the fast.
        let [a, b] = [i, j].map(|k| self.states[k].velocity.length());
        let alone = (a.max(b).max(self.fast) * horizon - margin).max(0.0);
        let reach = touching + 1.5 * speed * horizon + margin;
        let gap = self.lattice.axis_gap(&self.states, i, j).length();
        [gap < reach + alone, gap < reach]
    }

    /// Cells without a bond near each cell, and how many cells may press on it in all.
    fn note_missed(&mut self, pairs: &[Vec<usize>]) {
        for (i, (now, before)) in pairs.iter().zip(&self.listed).enumerate() {
            for &j in now.iter().filter(|&&j| j > i && !before.contains(&j)) {
                let reach = self.lattice.cells[i].reach + self.lattice.cells[j].reach;
                let depth = reach - self.lattice.axis_gap(&self.states, i, j).length();
                if depth > self.missed[0] {
                    let speed = self.states[i].velocity.distance(self.states[j].velocity);
                    self.missed = [depth, speed];
                }
            }
        }
    }

    fn neighbors(&self, horizon: Real) -> Vec<(Vec<usize>, usize)> {
        let grid = Grid::new(&self.states, self.lattice.span * 1.25);
        (0..self.states.len())
            .into_par_iter()
            .map(|i| {
                let mut found = Vec::new();
                let mut crowd = 0;
                let cell = &self.lattice.cells[i];
                grid.visit(self.states[i].center, |j| {
                    let other = &self.lattice.cells[j];
                    if i == j || cell.inverse_mass + other.inverse_mass == 0.0 {
                        return;
                    }
                    let [listed, close] = self.near(i, j, cell.reach + other.reach, horizon);
                    if listed && !self.lattice.joined(i, j) {
                        found.push(j);
                        crowd += usize::from(close);
                    }
                });
                found.sort_unstable();
                let edges = self.lattice.starts[i] as usize..self.lattice.starts[i + 1] as usize;
                let torn = self.lattice.edges[edges].iter().filter(|&&edge| {
                    let k = edge as usize / 2;
                    let link = &self.lattice.links[k];
                    let other = link.cells[1 - edge as usize % 2];
                    self.links[k].damage >= 1.0 && self.near(i, other, link.touch, horizon)[1]
                });
                crowd += torn.count();
                found.truncate(NEIGHBORS);
                (found, crowd)
            })
            .collect()
    }

    /// Penalty contact of `a` and `b` whose axes come closer than `touch`, with a sliding
    /// spring when `slip` keeps one.
    fn touch(&self, a: usize, b: usize, touch: Real, slip: Option<&mut Vec3>) -> Option<Touch> {
        let (ca, cb) = (&self.lattice.cells[a], &self.lattice.cells[b]);
        let (sa, sb) = (&self.states[a], &self.states[b]);
        let (u, v) = (
            sa.rotation * Vec3::Z * ca.half,
            sb.rotation * Vec3::Z * cb.half,
        );
        let gap = sb.center - sa.center;
        let (s, t) = closest(gap, u, v);
        let between = gap + v * t - u * s;
        let distance = between.length();
        let weight = ca.inverse_mass + cb.inverse_mass;
        if distance >= touch || distance < 1e-9 || weight == 0.0 {
            if let Some(slip) = slip {
                *slip = Vec3::ZERO;
            }
            return None;
        }
        let n = between / distance;
        let half = 0.5 * between;
        let arms = [u * s + half, v * t - half];
        let slide = sb.velocity + sb.omega.cross(arms[1]) - sa.velocity - sa.omega.cross(arms[0]);
        let dt = self.lattice.step;
        let crowd = self.crowd[a].max(self.crowd[b]) as Real;
        let spread = weight * (crowd / CROWD).max(1.0);
        let stiffness = CONTACT_STIFFNESS / (spread * dt * dt);
        let damping = CONTACT_DAMPING / (spread * dt);
        let normal = slide.dot(n);
        let push =
            (stiffness * (touch - distance) - damping * normal).max(0.0) * self.config.kept(normal);
        let across = slide - n * normal;
        let mut drag = across * damping;
        if let Some(slip) = slip {
            let moved = *slip - n * slip.dot(n) + across * dt;
            drag += moved * stiffness;
            *slip = moved;
            let limit = self.config.friction * push;
            if drag.length() > limit {
                *slip *= limit / drag.length();
            }
        }
        let limit = self.config.friction * push;
        if drag.length() > limit {
            drag *= limit / drag.length();
        }
        Some(Touch {
            force: drag - n * push,
            arms,
        })
    }

    /// Strain of the wood along every cell, from the joints at its ends; none in fixed cells.
    fn stretches(&self) -> Vec<Real> {
        let mut sums = vec![(0.0, 0.0); self.states.len()];
        for (link, state) in self.lattice.links.iter().zip(&self.links) {
            if !link.is_joint() {
                continue;
            }
            let [a, b] = link.cells;
            let (sa, sb) = (&self.states[a], &self.states[b]);
            let (ra, rb) = (sa.rotation * link.anchors[0], sb.rotation * link.anchors[1]);
            let gap = sa.rotation.conjugate() * (sb.center - sa.center + rb - ra);
            let length = link.anchors[0].z - link.anchors[1].z;
            let strain = if state.damage < 1.0 {
                (gap - link.rest_offset).dot(link.strength.normal) / length
            } else {
                0.0
            };
            for i in [a, b] {
                sums[i].0 += strain;
                sums[i].1 += 1.0;
            }
        }
        let held = |i: usize| self.lattice.cells[i].inverse_mass == 0.0;
        let share =
            |(i, (s, n)): (usize, &(Real, Real))| if held(i) { 0.0 } else { s / n.max(1.0) };
        sums.iter().enumerate().map(share).collect()
    }

    /// Force on the second cell with its sign turned, and the torques on both cells.
    fn link_load(&self, link: &Link, state: &mut LinkState) -> [Vec3; 3] {
        let [a, b] = link.cells;
        let (sa, sb) = (&self.states[a], &self.states[b]);
        if state.damage >= 1.0 {
            // The parts start without overlap and regain their full width as they come apart.
            let apart = self.lattice.axis_gap(&self.states, a, b).length();
            state.width = state.width.max(apart).min(link.touch);
            return match self.touch(a, b, state.width, Some(&mut state.slip)) {
                Some(t) => [t.force, t.arms[0].cross(t.force), -t.arms[1].cross(t.force)],
                None => [Vec3::ZERO; 3],
            };
        }
        let dt = self.lattice.step;
        let (qa, back) = (sa.rotation, sa.rotation.conjugate());
        let (ra, rb) = (qa * link.anchors[0], sb.rotation * link.anchors[1]);
        let gap = sb.center - sa.center + rb - ra;
        let n = link.strength.normal;
        let mut shift = back * gap - link.rest_offset - n * state.plastic;
        let turn = super::cpu::rotation_vector(back * sb.rotation * link.rest_rotation.conjugate());
        let along = (link.translation * n).dot(n);
        let excess = (link.translation * shift).dot(n) + link.strength.compression;
        if excess < 0.0 {
            state.plastic += excess / along;
            shift -= n * (excess / along);
        }
        let force = link.translation * shift;
        let moment = link.rotation * turn;
        // Stretched strands lie still against each other, though the rigid cells slide.
        let stretch = |i: usize, anchor: Vec3| self.stretch[i] * anchor.z;
        let false_slide = if link.is_joint() {
            0.0
        } else {
            stretch(a, link.anchors[0]) - stretch(b, link.anchors[1])
        };
        let sheared = force - Vec3::Z * (link.translation.z * false_slide);
        let (pull, spin) = (force.dot(n), moment.dot(n));
        let open = pull.max(0.0) / link.strength.tension
            + (moment - n * spin).length() / link.strength.bending;
        let slide =
            (sheared - n * pull).length() / link.strength.shear + spin.abs() / link.strength.twist;
        let used = open.hypot(slide);
        state.damage = (state.damage + dt * link.damage_rate * (used - 1.0).max(0.0)).min(1.0);
        if state.damage >= 1.0 {
            (state.slip, state.width) = (Vec3::ZERO, 0.0);
            return [Vec3::ZERO; 3];
        }
        let (ratio, decay) = (
            self.config.relaxation.ratio,
            1.0 - (-dt / self.config.relaxation.time).exp(),
        );
        let held = [shift - state.slip, turn - state.turn];
        state.slip += held[0] * decay;
        state.turn += held[1] * decay;
        let rate =
            back * (sb.velocity + sb.omega.cross(rb) - sa.velocity - sa.omega.cross(ra + gap));
        let turning = back * (sb.omega - sa.omega);
        let damping = BOND_DAMPING * dt;
        let section = 1.0 - state.damage;
        let force =
            qa * ((force + link.translation * (held[0] * ratio + rate * damping)) * section);
        let moment =
            qa * ((moment + link.rotation * (held[1] * ratio + turning * damping)) * section);
        [
            force,
            (ra + gap).cross(force) + moment,
            -rb.cross(force) - moment,
        ]
    }

    fn step(&mut self, pairs: &[Vec<usize>]) {
        let mut links = std::mem::take(&mut self.links);
        let loads: Vec<[Vec3; 3]> = links
            .par_iter_mut()
            .with_min_len(256)
            .zip(&self.lattice.links)
            .map(|(state, link)| self.link_load(link, state))
            .collect();
        self.links = links;
        self.stretch = self.stretches();
        let next: Vec<_> = (0..self.states.len())
            .into_par_iter()
            .with_min_len(128)
            .map(|i| self.integrate(i, &loads, &pairs[i]))
            .collect();
        self.states = next;
        let speeds = self.states.iter().map(|s| s.velocity.length());
        self.fastest = speeds.fold(self.fastest, Real::max);
    }

    fn integrate(&self, i: usize, links: &[[Vec3; 3]], pairs: &[usize]) -> CellState {
        let (cell, mut state) = (&self.lattice.cells[i], self.states[i]);
        if cell.inverse_mass == 0.0 {
            return state;
        }
        let dt = self.lattice.step;
        let load = &self.loads[i];
        let wind = load.air - state.velocity;
        let mut force = self.config.gravity / cell.inverse_mass
            + load.force
            + wind * (load.drag * wind.length());
        let mut torque = Vec3::ZERO;
        let edges = self.lattice.starts[i] as usize..self.lattice.starts[i + 1] as usize;
        for &edge in &self.lattice.edges[edges] {
            let [f, a, b] = links[edge as usize / 2];
            if edge % 2 == 0 {
                force += f;
                torque += a;
            } else {
                force -= f;
                torque += b;
            }
        }
        for &j in pairs {
            let (a, b) = (i.min(j), i.max(j));
            let reach = cell.reach + self.lattice.cells[j].reach;
            if let Some(t) = self.touch(a, b, reach, None) {
                let (sign, arm) = if a == i {
                    (1.0, t.arms[0])
                } else {
                    (-1.0, t.arms[1])
                };
                force += t.force * sign;
                torque += arm.cross(t.force * sign);
            }
        }
        if let Some(height) = self.config.ground_height {
            let axis = state.rotation * Vec3::Z * cell.half;
            let weight = 2.0 * cell.inverse_mass;
            let stiffness = CONTACT_STIFFNESS / (weight * dt * dt);
            let damping = CONTACT_DAMPING / (weight * dt);
            for (side, slip) in [-1.0, 1.0].into_iter().zip(&mut state.slip) {
                let ball = axis * side;
                let depth = height + cell.radius - state.center.y - ball.y;
                if depth <= 0.0 {
                    *slip = [0.0; 2];
                    continue;
                }
                let arm = ball - Vec3::Y * (cell.radius - 0.5 * depth);
                let velocity = self.states[i].velocity + self.states[i].omega.cross(arm);
                let push = (stiffness * depth - damping * velocity.y).max(0.0)
                    * self.config.kept(velocity.y);
                let across = Vec3::new(velocity.x, 0.0, velocity.z);
                let mut moved = Vec3::new(slip[0], 0.0, slip[1]) + across * dt;
                let mut drag = moved * stiffness + across * damping;
                let limit = self.config.friction * push;
                if drag.length() > limit {
                    moved *= limit / drag.length();
                    drag *= limit / drag.length();
                }
                *slip = [moved.x, moved.z];
                let contact = Vec3::Y * push - drag;
                force += contact;
                torque += arm.cross(contact);
                let turning = self.states[i].omega;
                let brake = turning * (damping * cell.radius * cell.radius);
                let limit = self.config.rolling * cell.radius * push;
                torque -= brake * (limit / brake.length().max(limit).max(1e-30));
            }
        }
        state.velocity += force * (cell.inverse_mass * dt);
        state.center += state.velocity * dt;
        state.momentum += torque * dt;
        let spin = |q: Quat, l: Vec3| q * (cell.inverse * (q.conjugate() * l));
        let omega = spin(state.rotation, state.momentum);
        state.rotation = (Quat::from_scaled_axis(omega * dt) * state.rotation).normalize();
        state.omega = spin(state.rotation, state.momentum);
        state
    }
}

pub(super) fn check_loads(loads: &[CellLoad], cells: usize) -> Result<()> {
    if loads.len() != cells
        || loads.iter().any(|l| {
            !l.air.is_finite() || !l.force.is_finite() || !l.drag.is_finite() || l.drag < 0.0
        })
    {
        return Err(invalid("invalid cell loads"));
    }
    Ok(())
}

pub(super) fn motion(state: &CellState, cell: &Cell) -> RigidCellMotion {
    RigidCellMotion {
        pose: Transform::new(
            state.center - state.rotation * cell.local_com,
            state.rotation,
        ),
        linear_velocity: state.velocity,
        angular_velocity: state.omega,
    }
}

pub(super) fn start_states(model: &StrandModel, lattice: &Lattice) -> Vec<CellState> {
    model
        .fibers
        .iter()
        .zip(&lattice.cells)
        .map(|(f, c)| {
            let q = f.motion.pose.rotation;
            let omega = f.motion.angular_velocity;
            let momentum = if c.inverse_mass == 0.0 {
                Vec3::ZERO
            } else {
                q * (f.mass.inertia * (q.conjugate() * omega))
            };
            CellState {
                center: f.center(),
                rotation: q,
                velocity: f.motion.linear_velocity,
                momentum,
                omega,
                slip: [[0.0; 2]; 2],
            }
        })
        .collect()
}

pub(super) fn start_links(model: &StrandModel) -> Vec<LinkState> {
    model
        .bonds
        .iter()
        .map(|b| LinkState {
            damage: b.damage,
            ..Default::default()
        })
        .collect()
}
