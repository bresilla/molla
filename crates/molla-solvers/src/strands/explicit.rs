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

/// Joints of a strand that are crushed on the pressed side when they bend and keep that bend. A joint
/// tears once its stretched side reaches the stress at which a rod of its thickness breaks in bending.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yielding {
    /// Bending strength of a rod of the thickness `size` over the crushing strength along the grain.
    pub bending: Real,
    pub size: Real,
    /// Rods of the thickness d are stronger by (size / d) to this power, against bending and crushing.
    pub exponent: Real,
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
    /// `None` lets joints bend without loss until they tear.
    pub yielding: Option<Yielding>,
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
            yielding: None,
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
            || self.yielding.is_some_and(|y| {
                !(0.1..4.0).contains(&y.bending)
                    || !y.size.is_normal()
                    || y.size < 0.0
                    || !(0.0..1.0).contains(&y.exponent)
            })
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
    /// Section of a joint that can be crushed.
    pub section: Option<Section>,
}

impl Link {
    /// Whether the bond joins two cells of one strand end to end.
    fn is_joint(&self) -> bool {
        self.strength.normal.z.abs() > 0.7
    }
}

/// Six-sided section of a joint as eighteen points of equal area in three rings: on the way to the
/// corners, on the way to the flat sides, and close to the middle. Stresses count in crushing strengths,
/// strains in those at which crushing begins.
#[derive(Clone, Copy, Debug)]
pub(super) struct Section {
    /// Push along the grain under which the whole joint is crushed (N).
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub crush: Real,
    /// Strain of a joint that is stretched by a metre (1/m), and the corner radius (m).
    pub scale: Real,
    pub corner: Real,
    /// Stress at which the joint tears when pulled evenly, and that of the stretched side in bending.
    pub pull: Real,
    pub edge: Real,
}

/// Distances of the points of each ring in corner radii; their squares add up to six times MOMENT.
const RINGS: [Real; 3] = [0.8, 0.72, 0.302_655];
const POINTS: usize = 18;
/// Share of the area of each point.
const SHARE: Real = 1.0 / 18.0;
/// Second moment of the section over its area and its corner radius squared.
const MOMENT: Real = 5.0 / 24.0;

/// Greatest bending strength in crushing strengths; beyond it a joint bends almost without limit.
const MOST_BENDING: Real = 3.3;

/// Resultants of a section: the even part, the moments about X and Y as elastic tilts, and the stress
/// at the rim where it is stretched most.
struct Squeezed {
    even: Real,
    tilt: [Real; 2],
    edge: Real,
}

impl Section {
    fn new(link: &Link, yielding: Yielding, curve: &[[Real; 2]]) -> Self {
        let s = &link.strength;
        // A hexagon turns under a torque over its shear by this share of the corner radius.
        let corner = s.twist / (2.0 * MOMENT * s.shear);
        let thickness = 2.0 * corner * (1.5 * 3.0_f64.sqrt() / std::f64::consts::PI).sqrt();
        let crush = s.compression * (yielding.size / thickness).powf(yielding.exponent);
        let strength = yielding.bending;
        Self {
            crush,
            scale: link.translation.z / crush,
            corner,
            pull: s.tension / crush,
            edge: curve[curve
                .partition_point(|c| c[0] < strength)
                .min(curve.len() - 1)][1],
        }
    }

    /// Bending without a pull, from none to ever stronger: the stress that an elastic rod would have at
    /// its corners under the same moment, and the stress of the stretched corner.
    fn curve() -> Vec<[Real; 2]> {
        let mut crushed = [0.0; POINTS];
        let (mut even, mut tilt) = (0.0, 0.0);
        let mut curve = vec![[0.0; 2]];
        while curve[curve.len() - 1][0] < MOST_BENDING {
            tilt += 5e-3;
            for _ in 0..60 {
                even -= 0.7 * Self::squeeze(even, [0.0, -tilt], &mut crushed.clone()).even;
            }
            let found = Self::squeeze(even, [0.0, -tilt], &mut crushed);
            curve.push([-found.tilt[1], found.edge]);
        }
        curve
    }

    /// Crush the points under the strain `even` of the middle and the strains `tilt` that turning
    /// about X and Y gives the corners.
    fn squeeze(even: Real, tilt: [Real; 2], crushed: &mut [Real; POINTS]) -> Squeezed {
        let mut sum = Squeezed {
            even: 0.0,
            tilt: [0.0; 2],
            edge: Real::NEG_INFINITY,
        };
        for (k, crushed) in crushed.iter_mut().enumerate() {
            // The second ring lies between the corners.
            let turned = if k / 6 == 1 { 0.5 } else { 0.0 };
            let (sin, cos) = ((k as Real + turned) * std::f64::consts::FRAC_PI_3).sin_cos();
            let out = RINGS[k / 6];
            let slope = tilt[0] * sin - tilt[1] * cos;
            let strain = even + out * slope;
            let mut stress = strain - *crushed;
            if stress < -1.0 {
                *crushed = strain + 1.0;
                stress = -1.0;
            }
            sum.even += SHARE * stress;
            sum.tilt[0] += SHARE * stress * out * sin / MOMENT;
            sum.tilt[1] -= SHARE * stress * out * cos / MOMENT;
            if k < 12 {
                sum.edge = sum.edge.max(even + slope - *crushed);
            }
        }
        sum
    }

    /// Take the crushed part out of the stretch and the turn of a joint, and return how much of its
    /// strength against opening is used.
    fn yield_to(&self, shift: &mut Vec3, turn: &mut Vec3, crushed: &mut [Real; POINTS]) -> Real {
        let arm = self.scale * self.corner;
        let found = Self::squeeze(self.scale * shift.z, [arm * turn.x, arm * turn.y], crushed);
        shift.z = found.even / self.scale;
        (turn.x, turn.y) = (found.tilt[0] / arm, found.tilt[1] / arm);
        let even = found.even.max(0.0);
        even / self.pull + (found.edge - even).max(0.0) / self.edge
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
    /// Lasting strain of the points of a joint that can be crushed.
    pub crushed: [Real; POINTS],
    /// Whether they touched in the last step.
    pub touching: bool,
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
        let curve = config.yielding.map_or(Vec::new(), |_| Section::curve());
        for bond in &model.bonds {
            if bond.fracture_energy.is_some() {
                return Err(invalid(
                    "explicit strands tear by strength and damage rate, not by a fracture energy",
                ));
            }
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
                section: None,
            });
            let last = links.last_mut().unwrap();
            if let Some(yielding) = config.yielding
                && last.is_joint()
                && last.strength.compression.is_finite()
            {
                last.section = Some(Section::new(last, yielding, &curve));
            }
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
    /// Cells that touched each cell in the step before.
    crowd: Vec<usize>,
    /// Strain of the wood along every cell.
    stretch: Vec<Real>,
    time: Real,
    fastest: Real,
    /// Cells that each cell was looked at with after the last search.
    listed: Vec<Vec<usize>>,
    /// Most cells that a search has found for one cell.
    fullest: usize,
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
            fullest: 0,
            fast: 0.0,
        })
    }

    /// Go on from a state that the GPU solver saved of the same model.
    #[cfg(feature = "gpu")]
    pub fn resume(&mut self, saved: &[u8]) {
        self.crowd = super::gpu::decode(saved, &mut self.states, &mut self.links);
    }

    /// Distance of the axes of two cells and the distance from which on they press on each other,
    /// none while a bond holds them.
    pub fn contact(&self, a: usize, b: usize) -> (Real, Option<Real>) {
        let apart = self.lattice.axis_gap(&self.states, a, b).length();
        let cells = &self.lattice.cells;
        let bond = self
            .lattice
            .links
            .iter()
            .position(|l| l.cells == [a, b] || l.cells == [b, a]);
        let width = match bond {
            None => Some(cells[a].reach + cells[b].reach),
            Some(k) if self.links[k].damage >= 1.0 => Some(self.links[k].width),
            Some(_) => None,
        };
        (apart, width)
    }

    /// Steps to the next search and the speed (m/s) that it allows for.
    pub fn interval(&self) -> (usize, Real) {
        self.lattice
            .pace(self.states.iter().map(|s| s.velocity.length()))
    }

    /// Force of the spring and of the damper (N) between two cells that touch, how much of their
    /// length lies side by side (m), and the most cells that touch one of them.
    pub fn press(&self, a: usize, b: usize) -> Option<([Real; 2], Real, usize)> {
        let (apart, width) = self.contact(a, b);
        let touch = self.touch(a, b, width?, None)?;
        let cells = [a, b].map(|i| &self.lattice.cells[i]);
        let weight = cells[0].inverse_mass + cells[1].inverse_mass;
        let crowd = self.crowd[a].max(self.crowd[b]);
        let dt = self.lattice.step;
        let share = weight * (crowd as Real / CROWD).max(1.0);
        let spring = CONTACT_STIFFNESS / (share * dt * dt) * (width? - apart);
        let n = self.lattice.axis_gap(&self.states, a, b) / apart;
        let axes = [a, b].map(|i| self.states[i].rotation * Vec3::Z);
        let along = axes[0].dot(axes[1]);
        let (h, k) = (
            cells[0].half + cells[0].radius,
            cells[1].half + cells[1].radius,
        );
        let middle = (self.states[b].center - self.states[a].center).dot(axes[0]);
        let reach = k * along.abs() + cells[1].radius * (1.0 - along * along).sqrt();
        let side = (h.min(middle + reach) - (-h).max(middle - reach)).max(0.0);
        Some(([spring, -touch.force.dot(n) - spring], side, crowd))
    }

    /// Radii of a cell: that of its shape and that of its contacts.
    pub fn radii(&self, a: usize) -> [Real; 2] {
        [self.lattice.cells[a].radius, self.lattice.cells[a].reach]
    }

    /// Neighbours kept and number found for every cell, as a search now lists them.
    pub fn lists(&mut self) -> Vec<(Vec<usize>, usize)> {
        let speeds = self.states.iter().map(|s| s.velocity.length());
        let (steps, fast) = self.lattice.pace(speeds);
        self.fast = fast;
        self.neighbors(steps as Real * self.lattice.step)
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

    /// Most cells that a search has found for one cell; it keeps the 48 closest of them.
    pub fn fullest(&self) -> usize {
        self.fullest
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
                self.fullest = found.iter().map(|f| f.1).fold(self.fullest, usize::max);
                pairs = found.into_iter().map(|f| f.0).collect();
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

    /// How far two cells lie beyond the distance from which they may touch before the next search.
    fn near(&self, i: usize, j: usize, touching: Real, horizon: Real) -> Real {
        let (a, b) = (&self.lattice.cells[i], &self.lattice.cells[j]);
        // Turning about its own axis moves no side of a cell.
        let rim = |k: usize, c: &Cell| {
            let axis = self.states[k].rotation * Vec3::Z;
            self.states[k].omega.cross(axis).length() * (c.half + c.radius)
        };
        let slide = self.states[i].velocity.distance(self.states[j].velocity);
        let speed = slide + rim(i, a) + rim(j, b);
        let margin = MARGIN * a.radius.min(b.radius);
        // One cell may be stopped while the other goes on, or be hit and then move like the fast.
        let [a, b] = [i, j].map(|k| self.states[k].velocity.length());
        let alone = (a.max(b).max(self.fast) * horizon - margin).max(0.0);
        let reach = touching + 1.5 * speed * horizon + margin + alone;
        self.lattice.axis_gap(&self.states, i, j).length() - reach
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
                let cell = &self.lattice.cells[i];
                grid.visit(self.states[i].center, |j| {
                    let other = &self.lattice.cells[j];
                    if i == j || cell.inverse_mass + other.inverse_mass == 0.0 {
                        return;
                    }
                    let space = self.near(i, j, cell.reach + other.reach, horizon);
                    if space < 0.0 && !self.lattice.joined(i, j) {
                        found.push((space, j));
                    }
                });
                let whole = found.len();
                if whole > NEIGHBORS {
                    found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    found.truncate(NEIGHBORS);
                }
                let mut found: Vec<usize> = found.into_iter().map(|f| f.1).collect();
                found.sort_unstable();
                (found, whole)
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
            let touch = self.touch(a, b, state.width, Some(&mut state.slip));
            state.touching = touch.is_some();
            return match touch {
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
        let mut turn =
            super::cpu::rotation_vector(back * sb.rotation * link.rest_rotation.conjugate());
        let mut opened = None;
        if let Some(section) = &link.section {
            opened = Some(section.yield_to(&mut shift, &mut turn, &mut state.crushed));
        } else {
            let along = (link.translation * n).dot(n);
            let excess = (link.translation * shift).dot(n) + link.strength.compression;
            if excess < 0.0 {
                state.plastic += excess / along;
                shift -= n * (excess / along);
            }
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
        let open = opened.unwrap_or_else(|| {
            pull.max(0.0) / link.strength.tension
                + (moment - n * spin).length() / link.strength.bending
        });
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
        let next: Vec<(CellState, usize)> = (0..self.states.len())
            .into_par_iter()
            .with_min_len(128)
            .map(|i| self.integrate(i, &loads, &pairs[i]))
            .collect();
        (self.states, self.crowd) = next.into_iter().unzip();
        let speeds = self.states.iter().map(|s| s.velocity.length());
        self.fastest = speeds.fold(self.fastest, Real::max);
    }

    fn integrate(&self, i: usize, links: &[[Vec3; 3]], pairs: &[usize]) -> (CellState, usize) {
        let (cell, mut state) = (&self.lattice.cells[i], self.states[i]);
        if cell.inverse_mass == 0.0 {
            return (state, 0);
        }
        let dt = self.lattice.step;
        let load = &self.loads[i];
        let wind = load.air - state.velocity;
        let mut force = self.config.gravity / cell.inverse_mass
            + load.force
            + wind * (load.drag * wind.length());
        let mut torque = Vec3::ZERO;
        let edges = self.lattice.starts[i] as usize..self.lattice.starts[i + 1] as usize;
        let mut touching = 0;
        for &edge in &self.lattice.edges[edges] {
            let [f, a, b] = links[edge as usize / 2];
            touching += usize::from(self.links[edge as usize / 2].touching);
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
                touching += 1;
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
        (state, touching)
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

#[cfg(test)]
mod section_tests {
    use super::*;

    /// Points of a six-sided section in corner radii with their share of the area; the squares of the
    /// distances are scaled to the second moment of the section.
    type Points = Vec<[Real; 3]>;

    fn scaled(mut points: Points) -> Points {
        let sum: Real = points.iter().map(|p| p[2]).sum();
        let grow = [0, 1].map(|i| {
            let square: Real = points.iter().map(|p| p[2] * p[i] * p[i]).sum();
            (MOMENT * sum / square).sqrt()
        });
        for p in &mut points {
            *p = [p[0] * grow[0], p[1] * grow[1], p[2] / sum];
        }
        points
    }

    fn ring(radius: Real, turned: Real, share: Real) -> impl Iterator<Item = [Real; 3]> {
        (0..6).map(move |k| {
            let (sin, cos) = (f64::from(k) * std::f64::consts::FRAC_PI_3 + turned).sin_cos();
            [radius * cos, radius * sin, share]
        })
    }

    fn used() -> Points {
        [0.0, std::f64::consts::FRAC_PI_6, 0.0]
            .into_iter()
            .zip(RINGS)
            .flat_map(|(turned, far)| ring(far, turned, SHARE))
            .collect()
    }

    fn fine() -> Points {
        let n = 120;
        let mut points = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let at = |k: i32| (2.0 * (f64::from(k) + 0.5) / f64::from(n)) - 1.0;
                let (x, y) = (at(i), at(j));
                if x.abs() + y.abs() / 3.0_f64.sqrt() < 1.0 && y.abs() < 0.75_f64.sqrt() {
                    points.push([x, y, 1.0]);
                }
            }
        }
        scaled(points)
    }

    /// A section of any points that is bent without a pull.
    struct Bent {
        points: Points,
        crushed: Vec<Real>,
        even: Real,
        tilt: [Real; 2],
        moment: [Real; 2],
    }

    impl Bent {
        fn new(points: Points) -> Self {
            Self {
                crushed: vec![0.0; points.len()],
                points,
                even: 0.0,
                tilt: [0.0; 2],
                moment: [0.0; 2],
            }
        }

        fn strain(&self, p: &[Real; 3]) -> Real {
            self.even + self.tilt[0] * p[1] - self.tilt[1] * p[0]
        }

        fn to(&mut self, tilt: [Real; 2]) {
            self.tilt = tilt;
            for _ in 0..80 {
                let each = self.points.iter().zip(&self.crushed);
                let force: Real = each
                    .map(|(p, c)| p[2] * (self.strain(p) - c).max(-1.0))
                    .sum();
                self.even -= 0.7 * force;
            }
            self.moment = [0.0; 2];
            for k in 0..self.points.len() {
                let p = self.points[k];
                let strain = self.strain(&p);
                let stress = (strain - self.crushed[k]).max(-1.0);
                self.crushed[k] = strain - stress;
                self.moment[0] += p[2] * stress * p[1] / MOMENT;
                self.moment[1] -= p[2] * stress * p[0] / MOMENT;
            }
        }
    }

    /// Bend about an axis `angle` from X until the moment about it is `goal`; returns the bend.
    fn bend_until(bent: &mut Bent, angle: Real, goal: Real) -> Real {
        let (sin, cos) = angle.sin_cos();
        let along = |b: &Bent| b.moment[0] * cos + b.moment[1] * sin;
        let mut tilt = bent.tilt[0] * cos + bent.tilt[1] * sin;
        let step = 2e-3 * (goal - along(bent)).signum();
        while (goal - along(bent)) * step > 0.0 {
            tilt += step;
            bent.to([tilt * cos, tilt * sin]);
        }
        tilt
    }

    #[test]
    fn few_points_bend_as_the_whole_section_in_every_direction() {
        let mut worst = [0.0_f64; 2];
        let strength = 62.9 / 24.5;
        for degrees in [0.0_f64, 10.0, 20.0, 30.0, 90.0] {
            let angle = degrees.to_radians();
            let mut all = [used(), fine()].map(Bent::new);
            for share in [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0] {
                let found = all
                    .each_mut()
                    .map(|b| bend_until(b, angle, share * strength));
                let off = 100.0 * (found[0] / found[1] - 1.0);
                eprintln!(
                    "{degrees} degrees, load {share}: bend {:.3}, points {:+.1} %",
                    found[1], off
                );
                worst[0] = worst[0].max(if share < 0.96 { off.abs() } else { 0.0 });
            }
            let left = all.each_mut().map(|b| bend_until(b, angle, 0.0));
            eprintln!("{degrees} degrees, let go: bend left {left:.3?}");
            worst[1] = worst[1].max(100.0 * (left[0] / left[1] - 1.0).abs());
        }
        eprintln!(
            "bend off by {:.1} %, bend left by {:.1} %",
            worst[0], worst[1]
        );
        assert!(worst[0] < 5.0 && worst[1] < 10.0);
    }

    /// Joint whose bending is stiffer than its stretch by one over `left`.
    fn joint(left: Real) -> (Section, Vec3, Real) {
        let (corner, scale) = (0.01, 2e4);
        let section = Section {
            crush: 1.0,
            scale,
            corner,
            pull: 86.2 / 24.5,
            edge: 4.0,
        };
        let stiff = scale;
        let bend = stiff * corner * corner * MOMENT / left;
        (section, Vec3::new(0.0, 0.0, stiff), bend)
    }

    /// Ways to go round: turns about X and Y in corner strains, and the stretch.
    fn rounds() -> Vec<(&'static str, Vec<[Real; 3]>)> {
        let mut circle: Vec<[Real; 3]> = (0..24)
            .map(|k| {
                let (sin, cos) = (f64::from(k) * std::f64::consts::PI / 12.0).sin_cos();
                [3.5 * cos, 3.5 * sin, 0.0]
            })
            .collect();
        circle.push([3.5, 0.0, 0.0]);
        vec![
            ("X", vec![[3.5, 0.0, 0.0], [-3.5, 0.0, 0.0]]),
            ("Y", vec![[0.0, 3.5, 0.0], [0.0, -3.5, 0.0]]),
            ("slanting", vec![[2.0, 3.0, 0.0], [-2.0, -3.0, 0.0]]),
            (
                "X then Y",
                vec![
                    [3.5, 0.0, 0.0],
                    [0.0, 3.5, 0.0],
                    [-3.5, 0.0, 0.0],
                    [0.0, -3.5, 0.0],
                ],
            ),
            ("circle", circle),
            (
                "with pull and push",
                vec![
                    [3.0, 0.0, 0.8],
                    [0.0, 3.0, -1.5],
                    [-3.0, 0.0, 1.5],
                    [0.0, -3.0, -0.5],
                ],
            ),
            (
                "pull while bent",
                vec![
                    [1.2, 0.0, 0.0],
                    [1.2, 0.0, 2.0],
                    [-1.2, 0.0, 2.0],
                    [-1.2, 0.0, -2.0],
                ],
            ),
        ]
    }

    #[test]
    fn no_round_of_bending_and_pulling_gives_energy() {
        let mut least = Real::INFINITY;
        for left in [1.0, 0.6, 0.3] {
            for (name, way) in rounds() {
                for free in [true, false] {
                    let (section, stretch, bend) = joint(left);
                    let arm = section.scale * section.corner;
                    let mut crushed = [0.0; POINTS];
                    let (mut at, mut shift_z) = ([0.0; 3], 0.0);
                    let mut old = [[0.0; 3]; 2];
                    let mut works = Vec::new();
                    for _ in 0..10 {
                        let mut work = 0.0;
                        for goal in way.iter().chain([&[0.0; 3]]) {
                            let from = at;
                            for k in 1..=2000 {
                                let t = f64::from(k) / 2000.0;
                                at = [0, 1, 2].map(|i| from[i] + (goal[i] - from[i]) * t);
                                let turn = Vec3::new(at[0] / arm, at[1] / arm, 0.0);
                                let answer = |z: Real, crushed: &mut [Real; POINTS]| {
                                    let (mut s, mut r) = (Vec3::Z * z, turn);
                                    section.yield_to(&mut s, &mut r, crushed);
                                    [r.x * bend, r.y * bend, s.z * stretch.z]
                                };
                                if free {
                                    for _ in 0..40 {
                                        let force = answer(shift_z, &mut crushed.clone())[2];
                                        shift_z -= 0.7 * force / stretch.z;
                                    }
                                } else {
                                    shift_z = at[2] / section.scale;
                                }
                                let now =
                                    [answer(shift_z, &mut crushed), [turn.x, turn.y, shift_z]];
                                for i in 0..3 {
                                    work += 0.5 * (old[0][i] + now[0][i]) * (now[1][i] - old[1][i]);
                                }
                                old = now;
                            }
                        }
                        works.push(work * section.scale);
                    }
                    eprintln!("left {left}, {name}, free {free}: {works:.4?}");
                    least = least.min(works.iter().copied().fold(Real::INFINITY, Real::min));
                }
            }
        }
        eprintln!("least work of a round: {least:.1e}");
        assert!(least > -1e-12);
    }
}

#[cfg(test)]
mod energy_tests {
    use super::*;
    use crate::strands::{Grain, StrandPoint, Weave, WeaveDesc};

    const RATIO: Real = 0.12;
    const TIME: Real = 0.05;
    /// Corner radius of a strand as thick as a rod of 7 mm (m).
    const CORNER: Real = 0.00385;

    /// Where the work of a pull has gone (J).
    #[derive(Clone, Copy, Debug, Default)]
    struct Account {
        put_in: Real,
        moving: Real,
        stored: Real,
        torn: Real,
        crushed: Real,
        damped: Real,
        relaxed: Real,
        touching: Real,
        /// Taken by contacts between cells that no bond joined, and all that went into and out of them.
        free: Real,
        passed: Real,
        /// How far their cells went into each other (m).
        deepest: Real,
        /// Most of these contacts at a time.
        pairs: usize,
        /// Torn bonds.
        bonds: usize,
    }

    impl Account {
        /// What the parts leave open of the work put in.
        fn open(&self) -> Real {
            let spent =
                self.torn + self.crushed + self.damped + self.relaxed + self.touching + self.free;
            self.put_in - self.moving - self.stored - spent
        }
    }

    /// Stretch and turn of a bond as the cells lie, before anything yields.
    fn raw(link: &Link, states: &[CellState]) -> [Vec3; 2] {
        let [sa, sb] = link.cells.map(|i| &states[i]);
        let back = sa.rotation.conjugate();
        let ends = sb.rotation * link.anchors[1] - sa.rotation * link.anchors[0];
        let turn = back * sb.rotation * link.rest_rotation.conjugate();
        [
            back * (sb.center - sa.center + ends) - link.rest_offset,
            super::super::cpu::rotation_vector(turn),
        ]
    }

    fn spring(link: &Link, by: [Vec3; 2]) -> Real {
        0.5 * ((link.translation * by[0]).dot(by[0]) + (link.rotation * by[1]).dot(by[1]))
    }

    /// Energy in the springs of a whole bond, the part of its stretch and turn that has not yielded,
    /// and what the crushing since `old` has taken.
    fn springs(
        link: &Link,
        [mut shift, mut turn]: [Vec3; 2],
        state: &LinkState,
        old: &LinkState,
    ) -> (Real, [Vec3; 2], Real) {
        let Some(s) = &link.section else {
            shift -= link.strength.normal * state.plastic;
            let yielded = old.plastic - state.plastic;
            let taken = if yielded > 0.0 {
                link.strength.compression * yielded
            } else {
                0.0
            };
            return (spring(link, [shift, turn]), [shift, turn], taken);
        };
        let arm = s.scale * s.corner;
        let (even, tilt) = (s.scale * shift.z, [arm * turn.x, arm * turn.y]);
        let left = link.translation.z * MOMENT * s.corner * s.corner / link.rotation.x;
        let square = tilt[0] * tilt[0] + tilt[1] * tilt[1];
        let mut energy = 0.5 * even * even + 0.5 * MOMENT * square / left;
        let mut taken = 0.0;
        for (k, (p, before)) in state.crushed.iter().zip(&old.crushed).enumerate() {
            let turned = if k / 6 == 1 { 0.5 } else { 0.0 };
            let (sin, cos) = ((k as Real + turned) * std::f64::consts::FRAC_PI_3).sin_cos();
            let bend = RINGS[k / 6] * (tilt[0] * sin - tilt[1] * cos) / left;
            energy += SHARE * (0.5 * p * p - p * (even + bend));
            taken += SHARE * (even + bend - p) * (p - before);
        }
        let others = [
            Vec3::new(shift.x, shift.y, 0.0),
            Vec3::new(0.0, 0.0, turn.z),
        ];
        s.yield_to(&mut shift, &mut turn, &mut state.crushed.clone());
        let size = s.crush / s.scale;
        let energy = size * energy + spring(link, others);
        (energy, [shift, turn], size * taken)
    }

    fn torn_bonds(solver: &ExplicitStrands) -> usize {
        solver.links.iter().filter(|l| l.damage >= 1.0).count()
    }

    fn stick(rings: i32, corner: Real, damage_rate: Real) -> (Weave, Real) {
        let long = 27.0 * Real::from(2 * rings + 1) * corner;
        let cell = if rings == 0 { 2.0 } else { 6.0 } * corner;
        (
            bundle(rings, corner, [long, cell], [8.0e9, 0.0, damage_rate]),
            long,
        )
    }

    /// Straight stick of strands along X, held at its foot.
    fn bundle(
        rings: i32,
        corner: Real,
        [long, cell_length]: [Real; 2],
        [young, scatter, damage_rate]: [Real; 3],
    ) -> Weave {
        bundle_of(
            rings,
            corner,
            [long, cell_length],
            [young, scatter, damage_rate],
        )
        .build()
        .unwrap()
    }

    fn bundle_of(
        rings: i32,
        corner: Real,
        [long, cell_length]: [Real; 2],
        [young, scatter, damage_rate]: [Real; 3],
    ) -> WeaveDesc {
        let grain = Grain {
            density: 1000.0,
            young,
            young_across: 0.8e9,
            shear: 0.75e9,
            tension: 86.2e6,
            compression: 24.5e6,
            rupture: 59.0e6,
            splitting: 5.0e6,
            shear_strength: 8.9e6,
            scatter,
            damage_rate,
        };
        let mut paths = Vec::new();
        for q in -rings..=rings {
            for r in (-rings).max(-q - rings)..=rings.min(-q + rings) {
                let (q, r) = (Real::from(q), Real::from(r));
                let at = Vec3::new(0.0, 1.5 * q, 3.0_f64.sqrt() * (r + 0.5 * q)) * corner;
                let point = |position| StrandPoint {
                    position,
                    corner: Vec3::Y,
                    radius: corner,
                    joint: false,
                    carried: 0.0,
                    stiffness: 1.0,
                };
                paths.push([at, at + Vec3::X * long].map(point).to_vec());
            }
        }
        WeaveDesc {
            paths,
            cell_length,
            grain,
            pin_below: Some(1e9),
            seed: 7,
        }
    }

    /// Takes the solver one step under the given loads.
    type Go<'a> = &'a mut dyn FnMut(&mut ExplicitStrands, &[CellLoad]);

    fn on_the_processor(solver: &mut ExplicitStrands, loads: &[CellLoad]) {
        solver.set_loads(loads).unwrap();
        solver.advance(1).unwrap();
    }

    fn setting(safety: Real) -> ExplicitConfig {
        ExplicitConfig {
            gravity: Vec3::ZERO,
            ground_height: None,
            contacts: false,
            relaxation: Relaxation {
                ratio: RATIO,
                time: TIME,
            },
            yielding: Some(Yielding {
                bending: 62.9 / 24.5,
                size: 0.02,
                exponent: 0.11,
            }),
            safety,
            ..Default::default()
        }
    }

    /// The stick with another one above it that lies across and is held nowhere.
    fn with_a_second_across(rings: i32, corner: Real, damage_rate: Real) -> Weave {
        let (_, long) = stick(rings, corner, damage_rate);
        let cell = 6.0 * corner;
        let mut desc = bundle_of(rings, corner, [long, cell], [8.0e9, 0.0, damage_rate]);
        let high = Real::from(4 * rings + 4) * corner;
        let middle = Vec3::new(0.6 * long, high, 0.0);
        let across: Vec<_> = desc
            .paths
            .iter()
            .map(|path| {
                let turn = |p: &StrandPoint| StrandPoint {
                    position: middle
                        + Vec3::new(-p.position.z, p.position.y, p.position.x - 0.5 * long),
                    ..*p
                };
                path.iter().map(turn).collect()
            })
            .collect();
        desc.pin_below = Some(0.5 * high);
        desc.paths.extend(across);
        desc.build().unwrap()
    }

    /// How a hand breaks a stick.
    #[derive(Clone, Copy)]
    struct Hand {
        speed: Real,
        /// Share of the strands that have torn when it lets go, and the time that is followed after that.
        part: Real,
        after: Real,
        /// Whether cells touch that no bond joins.
        contacts: bool,
        /// Speed (m/s) of a second bundle that flies across the stick and breaks it instead of the hand.
        thrown: Real,
    }

    const GENTLE: Hand = Hand {
        speed: 0.3,
        part: 1.0 / 3.0,
        after: 0.03,
        contacts: false,
        thrown: 0.0,
    };

    fn broken_by_hand(rings: i32, damage_rate: Real, safety: Real, go: Go) -> Account {
        broken(rings, damage_rate, safety, GENTLE, go)
    }

    /// The end of a stick is moved sideways by a hand until enough of its strands have torn; the
    /// account closes a little later.
    fn broken(rings: i32, damage_rate: Real, safety: Real, hand: Hand, go: Go) -> Account {
        let corner = CORNER;
        let (weave, long) = stick(rings, corner, damage_rate);
        let strands = weave.strands.len();
        let weave = if hand.thrown > 0.0 {
            with_a_second_across(rings, corner, damage_rate)
        } else {
            weave
        };
        let config = ExplicitConfig {
            contacts: hand.contacts,
            ..setting(safety)
        };
        let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
        let lattice = Lattice::new(&weave.model, config).unwrap();
        let dt = solver.step_size();
        let tip = |s: &Vec<u64>| s[s.len() - 1] as usize;
        let ends: Vec<usize> = weave.strands[..strands].iter().map(tip).collect();
        let share = 1.0 / ends.len() as Real;
        let place = |s: &[CellState]| ends.iter().map(|&i| s[i].center.y * share).sum::<Real>();
        let rest = place(&solver.states);
        // The grip gives way about a tenth as much as the stick.
        let thick = Real::from(2 * rings + 1) * corner;
        let grip = 30.0 * 8.0e9 * 0.6 * thick.powi(4) / long.powi(3);
        let mut sum = Account::default();
        let mut held = vec![[Vec3::ZERO; 2]; lattice.links.len()];
        let mut was: Vec<_> = lattice
            .links
            .iter()
            .map(|l| raw(l, &solver.states))
            .collect();
        let fade = 1.0 - (-dt / TIME).exp();
        let mut loads = vec![CellLoad::default(); solver.states.len()];
        let (mut let_go, mut told) = (None, 0);
        if hand.thrown > 0.0 {
            let_go = Some(0.0);
            for &i in weave.strands[strands..].iter().flatten() {
                let s = &mut solver.states[i as usize];
                s.velocity = -Vec3::Y * hand.thrown;
                sum.put_in += 0.5 * hand.thrown.powi(2) / lattice.cells[i as usize].inverse_mass;
            }
        }
        while let_go.is_none_or(|t| solver.time() < t + hand.after) && solver.time() < 0.6 {
            let way = place(&solver.states) - rest;
            let force = if let_go.is_none() {
                grip * (hand.speed * solver.time() - way)
            } else {
                0.0
            };
            ends.iter()
                .for_each(|&i| loads[i].force = Vec3::Y * (force * share));
            let (states, links) = (solver.states.clone(), solver.links.clone());
            for (link, old) in lattice.links.iter().zip(&links) {
                if old.damage >= 1.0 {
                    let [sa, sb] = link.cells.map(|i| &states[i]);
                    let [f, a, b] = solver.link_load(link, &mut old.clone());
                    let power =
                        f.dot(sa.velocity - sb.velocity) + a.dot(sa.omega) + b.dot(sb.omega);
                    sum.touching -= power * dt;
                }
            }
            if hand.contacts {
                let mut pairs = 0;
                for (i, (near, _)) in solver.neighbors(4.0 * dt).into_iter().enumerate() {
                    for j in near.into_iter().filter(|&j| j > i) {
                        let reach = lattice.cells[i].reach + lattice.cells[j].reach;
                        let Some(t) = solver.touch(i, j, reach, None) else {
                            continue;
                        };
                        let (a, b) = (&states[i], &states[j]);
                        let power = t.force.dot(a.velocity - b.velocity)
                            + t.arms[0].cross(t.force).dot(a.omega)
                            - t.arms[1].cross(t.force).dot(b.omega);
                        sum.free -= power * dt;
                        sum.passed += power.abs() * dt;
                        sum.deepest = sum
                            .deepest
                            .max(reach - lattice.axis_gap(&states, i, j).length());
                        pairs += 1;
                    }
                }
                sum.pairs = sum.pairs.max(pairs);
            }
            go(&mut solver, &loads);
            // The bonds are now as they were when the cells lay as in `states`.
            (sum.moving, sum.stored) = (0.0, 0.0);
            for (s, c) in states.iter().zip(&lattice.cells) {
                if c.inverse_mass > 0.0 {
                    sum.moving += 0.5 * s.velocity.length_squared() / c.inverse_mass
                        + 0.5 * s.omega.dot(s.momentum);
                }
            }
            for (k, link) in lattice.links.iter().enumerate() {
                let (old, new) = (&links[k], &solver.links[k]);
                if old.damage >= 1.0 {
                    continue;
                }
                let now = raw(link, &states);
                let (energy, soft, taken) = springs(link, now, new, old);
                let pull = [soft[0] - old.slip, soft[1] - old.turn];
                let kept = pull.map(|h| h * (1.0 - fade));
                let (whole, open) = (1.0 - old.damage, 1.0 - new.damage);
                let slow = |h: [Vec3; 2]| RATIO * spring(link, h);
                sum.torn += (new.damage - old.damage) * (energy + slow(pull));
                sum.crushed += whole * taken;
                let stiff = [link.translation, link.rotation];
                let work: Real = (0..2)
                    .map(|i| (stiff[i] * (held[k][i] + pull[i])).dot(now[i] - was[k][i]))
                    .sum();
                sum.relaxed += whole * (0.5 * RATIO * work - slow(kept) + slow(held[k]));
                (held[k], was[k]) = (kept, now);
                let [sa, sb] = link.cells.map(|i| &states[i]);
                let rb = sb.rotation * link.anchors[1];
                let reach = sb.center - sa.center + rb;
                let rate = sb.velocity + sb.omega.cross(rb) - sa.velocity - sa.omega.cross(reach);
                let back = sa.rotation.conjugate();
                let pace = [back * rate, back * (sb.omega - sa.omega)];
                sum.damped += open * BOND_DAMPING * dt * dt * 2.0 * spring(link, pace);
                sum.stored += open * (energy + slow(kept));
            }
            let torn = solver.links[..weave.end_bonds]
                .iter()
                .filter(|l| l.damage >= 1.0)
                .count();
            if let_go.is_none() && torn as Real >= hand.part * ends.len() as Real {
                let_go = Some(solver.time());
            }
            let mark = usize::from(torn > 0) + usize::from(let_go.is_some());
            if mark != told {
                told = mark;
                let (time, open) = (solver.time(), sum.open());
                eprintln!(
                    "  {time:.5} s, way {:.1} mm: {sum:.4?}, open {open:.4}",
                    1e3 * way
                );
            }
            let pace = |i: &usize| 0.5 * (states[*i].velocity.y + solver.states[*i].velocity.y);
            sum.put_in += ends.iter().map(pace).sum::<Real>() * share * force * dt;
        }
        assert!(let_go.is_some());
        sum.bonds = torn_bonds(&solver);
        sum
    }

    #[test]
    fn a_stick_broken_by_hand_leaves_no_energy_unexplained() {
        let mut worst = 0.0_f64;
        for rings in [0, 1] {
            for rate in [2000.0, 1e6] {
                for safety in [0.8, 0.4] {
                    let sum = broken_by_hand(rings, rate, safety, &mut on_the_processor);
                    let open = 100.0 * sum.open() / sum.put_in;
                    eprintln!(
                        "{rings} rings, tearing {rate}/s, step {safety}: {sum:.4?}, open {open:.2} %"
                    );
                    worst = worst.max(open.abs());
                }
            }
        }
        assert!(worst < 5.0);
    }

    #[test]
    fn a_bond_with_a_fracture_energy_is_refused() {
        let (weave, _) = stick(0, CORNER, 2000.0);
        let mut bonds = weave.model.bonds().to_vec();
        bonds[0] = bonds[0].clone().with_fracture_energy(1e9).unwrap();
        let model = StrandModel::new(weave.model.fibers().to_vec(), bonds).unwrap();
        let error = ExplicitStrands::new(&model, setting(0.8)).err().unwrap();
        assert!(error.to_string().contains("fracture energy"), "{error}");
        assert!(ExplicitStrands::new(&weave.model, setting(0.8)).is_ok());
    }

    /// The same in small, for every day.
    #[test]
    fn free_contacts_between_thin_bundles_give_no_energy_to_a_break() {
        let thrown = Hand {
            after: 0.008,
            contacts: true,
            thrown: 15.0,
            ..GENTLE
        };
        let sum = broken(1, 2000.0, 0.8, thrown, &mut on_the_processor);
        let share = |e: Real| 100.0 * e / sum.put_in;
        eprintln!(
            "{sum:.4?}, open {:.2} %, free contacts took {:.2} % and passed on {:.2} %",
            share(sum.open()),
            share(sum.free),
            share(sum.passed)
        );
        assert!(share(sum.open()).abs() < 5.0);
        assert!(share(sum.free) > -1.0);
        assert!(sum.bonds > 0 && share(sum.passed) > 10.0);
    }

    #[test]
    #[ignore = "minutes on the processor"]
    fn free_contacts_between_pieces_give_no_energy_to_a_break() {
        let thrown = Hand {
            after: 0.03,
            contacts: true,
            thrown: 15.0,
            ..GENTLE
        };
        let sums = std::thread::scope(|s| {
            let run =
                |safety| s.spawn(move || broken(2, 2000.0, safety, thrown, &mut on_the_processor));
            [0.8, 0.4].map(run).map(|r| r.join().unwrap())
        });
        for (safety, sum) in [0.8, 0.4].into_iter().zip(&sums) {
            let share = |e: Real| 100.0 * e / sum.put_in;
            eprintln!(
                "step {safety}: {sum:.4?}, open {:.2} %, free contacts took {:.2} % and passed on {:.2} %",
                share(sum.open()),
                share(sum.free),
                share(sum.passed)
            );
        }
        for sum in &sums {
            let share = |e: Real| 100.0 * e / sum.put_in;
            assert!(share(sum.open()).abs() < 5.0);
            assert!(share(sum.free) > -1.0);
            assert!(sum.pairs > 0 && sum.bonds > 20);
        }
        // Enough has to pass through the free contacts for the case to say something about them. Asked
        // only of the step that the scenes use: stiffer contacts at a smaller one store less.
        assert!(sums[0].passed > 0.1 * sums[0].put_in);
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_stick_broken_by_hand_tears_as_on_the_cpu() {
        use crate::strands::GpuExplicitStrands;
        let engine = molla_compute::Engine::new_gpu().unwrap();
        for rings in [0, 1, 2] {
            let (weave, _) = stick(rings, CORNER, 2000.0);
            let mut gpu = GpuExplicitStrands::new(&engine, &weave.model, setting(0.8)).unwrap();
            let mut on_the_card = |solver: &mut ExplicitStrands, loads: &[CellLoad]| {
                gpu.set_loads(&engine, loads).unwrap();
                gpu.advance(&engine, 1).unwrap();
                let saved = gpu.save(&engine).unwrap();
                solver.crowd =
                    super::super::gpu::decode(&saved, &mut solver.states, &mut solver.links);
                solver.time += solver.lattice.step;
            };
            let (card, cpu) = std::thread::scope(|s| {
                let cpu = s.spawn(|| broken_by_hand(rings, 2000.0, 0.8, &mut on_the_processor));
                let card = broken_by_hand(rings, 2000.0, 0.8, &mut on_the_card);
                (card, cpu.join().unwrap())
            });
            for (name, sum) in [("card", card), ("processor", cpu)] {
                let open = 100.0 * sum.open() / sum.put_in;
                eprintln!("{rings} rings, {name}: {sum:.4?}, open {open:.2} %");
                assert!(open.abs() < 5.0);
            }
            assert!((card.torn / cpu.torn - 1.0).abs() < 0.05);
            assert!((card.bonds as Real / cpu.bonds as Real - 1.0).abs() < 0.05);
        }
    }

    /// How a bundle that is bent and let go moves and tears on the card and on the processor.
    #[cfg(feature = "gpu")]
    struct Compared {
        /// How far cells of the card and of eight runs with its noise are from those of the processor (m).
        off: Real,
        noisy: [Real; 8],
        /// Greatest way of a cell from its rest (m).
        moved: Real,
        /// Torn bonds on processor and card, and in the noisy runs.
        torn: [usize; 2],
        spread: [usize; 8],
        /// Bonds that were torn on one of the two only for a moment of the round, and for more than two
        /// steps, as far as looking every 25 steps shows.
        late: usize,
        alone: usize,
        last: bool,
    }

    #[cfg(feature = "gpu")]
    fn compare_bundle(damage_rate: Real, push: Real, mut check: impl FnMut(Compared)) {
        use crate::strands::GpuExplicitStrands;
        let engine = molla_compute::Engine::new_gpu().unwrap();
        let config = ExplicitConfig {
            relaxation: Relaxation {
                ratio: 0.0,
                time: 1.0,
            },
            ..setting(0.8)
        };
        let weave = bundle(2, 0.012, [0.9, 0.06], [9.5e9, 0.15, damage_rate]);
        let rest: Vec<Vec3> = ExplicitStrands::new(&weave.model, config)
            .unwrap()
            .states
            .iter()
            .map(|s| s.center)
            .collect();
        let new = || ExplicitStrands::new(&weave.model, config).unwrap();
        let (mut cpu, mut card) = (new(), new());
        let mut noisy: [(ExplicitStrands, Option<u64>); 8] =
            std::array::from_fn(|k| (new(), Some(1_000_003 * (k as u64 + 1))));
        let mut gpu = GpuExplicitStrands::new(&engine, &weave.model, config).unwrap();
        let far = |i: &usize| weave.model.fibers()[*i].rest.position.x > 0.81;
        let ends: Vec<usize> = (0..cpu.states.len()).filter(far).collect();
        let mut loads = vec![CellLoad::default(); cpu.states.len()];
        for round in 0..120 {
            let share = if round < 60 {
                Real::from(round) / 60.0
            } else {
                0.0
            };
            let each = push * share / ends.len() as Real;
            ends.iter()
                .for_each(|&i| loads[i].force = Vec3::new(0.0, -0.8, 0.6) * each);
            noisy.par_iter_mut().for_each(|(s, noise)| {
                s.set_loads(&loads).unwrap();
                for _ in 0..100 {
                    s.advance(1).unwrap();
                    shake(s, noise);
                }
            });
            cpu.set_loads(&loads).unwrap();
            gpu.set_loads(&engine, &loads).unwrap();
            let (mut late, mut alone) = (0, 0);
            for _ in 0..4 {
                let mut before: Vec<usize> = Vec::new();
                for steps in [23, 2] {
                    cpu.advance(steps).unwrap();
                    gpu.advance(&engine, steps).unwrap();
                    let saved = gpu.save(&engine).unwrap();
                    card.crowd =
                        super::super::gpu::decode(&saved, &mut card.states, &mut card.links);
                    let gone = |l: &LinkState| l.damage >= 1.0;
                    let both = cpu.links.iter().zip(&card.links).enumerate();
                    let differ: Vec<usize> = both
                        .filter(|(_, (a, b))| gone(a) != gone(b))
                        .map(|(k, _)| k)
                        .collect();
                    late = late.max(differ.len());
                    alone = alone.max(differ.iter().filter(|k| before.contains(k)).count());
                    before = differ;
                }
            }
            let apart = |s: &ExplicitStrands| {
                let pairs = s.states.iter().zip(&cpu.states);
                pairs
                    .map(|(a, b)| a.center.distance(b.center))
                    .fold(0.0, Real::max)
            };
            let (off, noise) = (apart(&card), noisy.each_ref().map(|(s, _)| apart(s)));
            let torn = [&cpu, &card].map(torn_bonds);
            let spread = noisy.each_ref().map(|(s, _)| torn_bonds(s));
            let most = noise.into_iter().fold(0.0, Real::max);
            if round % 6 == 5 || (46..60).contains(&round) {
                eprintln!(
                    "{push} N, tearing {damage_rate}/s, round {round}: card {off:.2e} m off, noisy up to {most:.2e} m; torn {torn:?}, noisy {spread:?}; one side late {late}, alone {alone}"
                );
            }
            let moved = cpu
                .states
                .iter()
                .zip(&rest)
                .map(|(s, r)| s.center.distance(*r))
                .fold(0.0, Real::max);
            check(Compared {
                late,
                alone,
                off,
                noisy: noise,
                moved,
                torn,
                spread,
                last: round == 119,
            });
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_bundle_strays_from_the_cpu_no_more_than_its_noise_makes_it() {
        for push in [6000.0, 9000.0] {
            compare_bundle(1e6, push, |c| {
                if c.torn == [0, 0] {
                    assert!(c.off < 1e-6);
                } else {
                    let most = c.noisy.into_iter().fold(0.0, Real::max);
                    assert!(
                        c.off < (1.5 * most).max(1e-6),
                        "{} m, noisy {most} m",
                        c.off
                    );
                }
                if c.last {
                    let least = c.spread.into_iter().fold(c.torn[0], usize::min) as Real;
                    let most = c.spread.into_iter().fold(c.torn[0], usize::max) as Real;
                    let found = c.torn[1] as Real;
                    assert!(found >= 0.95 * least && found <= 1.05 * most);
                }
            });
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_bundle_tears_the_same_bonds_as_on_the_cpu_at_the_speed_of_wood() {
        let mut failed = false;
        for push in [6000.0, 9000.0] {
            let mut way: Real = 0.0;
            compare_bundle(2000.0, push, |c| {
                way = way.max(c.moved);
                let most = c.noisy.into_iter().fold(0.0, Real::max);
                // The card keeps 1 um before anything tears, and that does not become stricter in the
                // middle of the break. After that it strays as its own noise makes it, within reason.
                let limit = if c.torn == [0, 0] {
                    1e-6
                } else {
                    (1.5 * most).clamp(1e-6, 1e-6 + 1e-3 * way)
                };
                if c.off >= limit {
                    let noisy = c.noisy.map(|n| format!("{n:.1e}")).join(" ");
                    eprintln!(
                        "card {:.2e} m, noisy {noisy} m, limit {limit:.2e} m, farthest {way:.4} m",
                        c.off
                    );
                }
                failed |= c.off >= limit || c.alone > 0;
                if c.late > 0 {
                    eprintln!(
                        "{} bonds torn on one side only for a moment, {} for more than two steps, {:?} in all",
                        c.late, c.alone, c.torn
                    );
                }
                if c.last {
                    eprintln!(
                        "{push} N: at the end {:.2e} m off of {way:.3} m, torn {:?}, noisy {:?}",
                        c.off, c.torn, c.spread
                    );
                    assert!(c.torn[0] > 0);
                }
            });
        }
        assert!(!failed);
    }

    /// The bonds torn in a thick bundle that is bent by up to 9000 N and let go.
    fn torn_by_force(damage_rate: Real, halved: usize, seed: Option<u64>) -> Vec<usize> {
        let config = ExplicitConfig {
            relaxation: Relaxation {
                ratio: 0.0,
                time: 1.0,
            },
            ..setting(0.8 / halved as Real)
        };
        let weave = bundle(2, 0.012, [0.9, 0.06], [9.5e9, 0.15, damage_rate]);
        let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
        let mut noise = seed.map(|seed| 1_000_003 * seed);
        let far = |i: &usize| weave.model.fibers()[*i].rest.position.x > 0.81;
        let ends: Vec<usize> = (0..solver.states.len()).filter(far).collect();
        let mut loads = vec![CellLoad::default(); solver.states.len()];
        for round in 0..120 {
            let share = if round < 60 {
                Real::from(round) / 60.0
            } else {
                0.0
            };
            let each = 9000.0 * share / ends.len() as Real;
            ends.iter()
                .for_each(|&i| loads[i].force = Vec3::new(0.0, -0.8, 0.6) * each);
            solver.set_loads(&loads).unwrap();
            for _ in 0..100 * halved {
                solver.advance(1).unwrap();
                shake(&mut solver, &mut noise);
            }
        }
        let links = solver.links.iter().enumerate();
        links
            .filter(|(_, l)| l.damage >= 1.0)
            .map(|(k, _)| k)
            .collect()
    }

    #[test]
    #[ignore = "minutes on the processor"]
    fn spread_of_the_break_with_noise_in_every_step() {
        let seeds: [Option<u64>; 9] = std::array::from_fn(|k| (k > 0).then_some(k as u64));
        for rate in [2000.0, 1e6] {
            let torn = seeds.map(|seed| torn_by_force(rate, 1, seed));
            let count = torn.each_ref().map(Vec::len);
            let differ = torn.each_ref().map(|t| {
                let only =
                    |a: &Vec<usize>, b: &Vec<usize>| a.iter().filter(|k| !b.contains(k)).count();
                only(t, &torn[0]) + only(&torn[0], t)
            });
            eprintln!(
                "19 strands at 9000 N, tearing {rate}/s: {count:?} bonds, {differ:?} other than without noise"
            );
        }
        for seed in seeds {
            let mut noise = seed.map(|seed| 1_000_003 * seed);
            let sum = broken_by_hand(2, 2000.0, 0.8, &mut |solver, loads| {
                on_the_processor(solver, loads);
                shake(solver, &mut noise);
            });
            eprintln!(
                "19 strands bent by hand, noise {seed:?}: {} bonds, {:.4} J torn, open {:.2} %",
                sum.bonds,
                sum.torn,
                100.0 * sum.open() / sum.put_in
            );
        }
    }

    /// Noise as large as that of single precision on the card, a new one for every step.
    fn shake(solver: &mut ExplicitStrands, noise: &mut Option<u64>) {
        if let Some(count) = noise {
            *count += 1;
            nudge(solver, 1e-8, *count);
        }
    }

    /// Move every free cell by up to `far` in each direction, each its own way.
    fn nudge(solver: &mut ExplicitStrands, far: Real, seed: u64) {
        let mut dice = seed;
        let mut roll = || {
            dice = dice
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            ((dice >> 33) as Real / Real::from(1u32 << 31) * 2.0 - 1.0) * far
        };
        for (s, c) in solver.states.iter_mut().zip(&solver.lattice.cells) {
            if c.inverse_mass > 0.0 {
                s.center += Vec3::new(roll(), roll(), roll());
            }
        }
    }
    /// Greatest difference of speed (m/s) between card and processor after one step from the same
    /// state, before the first bond tears and from then on.
    #[cfg(feature = "gpu")]
    struct Steps {
        calm: Real,
        widest: Real,
        torn: usize,
        /// Steps in which cells touched that no bond joined.
        touching: usize,
    }

    /// Before every step from `start` to `end` the processor takes over the state of the card, so that
    /// no difference adds up. The cells start with the given speeds and are pushed by `loads(step)`.
    #[cfg(feature = "gpu")]
    fn step_by_step(
        weave: &Weave,
        config: ExplicitConfig,
        speeds: &[Vec3],
        [start, end]: [usize; 2],
        loads: impl Fn(usize) -> Vec<CellLoad>,
    ) -> Steps {
        use crate::strands::GpuExplicitStrands;
        use molla_kernels::strands_explicit::StateRecord;
        let engine = molla_compute::Engine::new_gpu().unwrap();
        let mut gpu = GpuExplicitStrands::new(&engine, &weave.model, config).unwrap();
        let new = || ExplicitStrands::new(&weave.model, config).unwrap();
        let (mut card, mut cpu) = (new(), new());
        let bytes = size_of::<StateRecord>() * card.states.len();
        let mut saved = gpu.save(&engine).unwrap();
        let mut records: Vec<StateRecord> = bytemuck::pod_collect_to_vec(&saved[..bytes]);
        for (r, v) in records.iter_mut().zip(speeds) {
            let v = v.as_vec3();
            r.velocity[..3].copy_from_slice(&v.to_array());
        }
        saved[..bytes].copy_from_slice(bytemuck::cast_slice(&records));
        gpu.restore(&engine, &saved).unwrap();
        card.crowd = super::super::gpu::decode(&saved, &mut card.states, &mut card.links);
        let mut found = Steps {
            calm: 0.0,
            widest: 0.0,
            torn: 0,
            touching: 0,
        };
        let mut step = 0;
        while step < end {
            let loads = loads(step);
            let steps = if step < start {
                (start - step).min(100 - step % 100)
            } else {
                cpu.states.clone_from(&card.states);
                cpu.links.clone_from(&card.links);
                cpu.crowd.clone_from(&card.crowd);
                cpu.stretch.clone_from(&card.stretch);
                if config.contacts {
                    let near = cpu.neighbors(4.0 * cpu.step_size()).into_iter().enumerate();
                    let cells = &cpu.lattice.cells;
                    let touch = |i: usize, j: usize| {
                        let reach = cells[i].reach + cells[j].reach;
                        cpu.touch(i, j, reach, None).is_some()
                    };
                    let mut near = near;
                    let any = near.any(|(i, (all, _))| all.into_iter().any(|j| touch(i, j)));
                    found.touching += usize::from(any);
                }
                cpu.set_loads(&loads).unwrap();
                cpu.advance(1).unwrap();
                1
            };
            gpu.set_loads(&engine, &loads).unwrap();
            gpu.advance(&engine, steps).unwrap();
            let saved = gpu.save(&engine).unwrap();
            card.crowd = super::super::gpu::decode(&saved, &mut card.states, &mut card.links);
            let records: Vec<StateRecord> = bytemuck::pod_collect_to_vec(&saved[..bytes]);
            card.stretch = records.iter().map(|r| r.velocity[3].into()).collect();
            step += steps;
            if step <= start {
                continue;
            }
            let pairs = cpu.states.iter().zip(&card.states);
            let apart = pairs
                .map(|(a, b)| a.velocity.distance(b.velocity))
                .fold(0.0, Real::max);
            for (k, (a, b)) in cpu.links.iter().zip(&card.links).enumerate() {
                let alone = (a.damage >= 1.0) != (b.damage >= 1.0);
                assert!(!alone, "bond {k}, step {step}: {} {}", a.damage, b.damage);
            }
            found.torn = torn_bonds(&card);
            if found.torn == 0 {
                found.calm = found.calm.max(apart);
            } else {
                found.widest = found.widest.max(apart);
            }
        }
        eprintln!(
            "steps {start} to {end} of {:.2e} s: {} bonds torn, in one step {:.2e} m/s apart before and {:.2e} m/s after the first; free contacts in {} steps",
            cpu.step_size(),
            found.torn,
            found.calm,
            found.widest,
            found.touching
        );
        found
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_bundle_takes_every_single_step_as_the_cpu_does() {
        let config = ExplicitConfig {
            relaxation: Relaxation {
                ratio: 0.0,
                time: 1.0,
            },
            ..setting(0.8)
        };
        for (rate, push, range) in [
            (1e6, 6000.0, [5850, 6250]),
            (1e6, 9000.0, [4450, 5400]),
            (2000.0, 9000.0, [4450, 6500]),
        ] {
            let weave = bundle(2, 0.012, [0.9, 0.06], [9.5e9, 0.15, rate]);
            let fibers = weave.model.fibers();
            let far = |i: &usize| fibers[*i].rest.position.x > 0.81;
            let ends: Vec<usize> = (0..fibers.len()).filter(far).collect();
            let found = step_by_step(&weave, config, &[], range, |step| {
                let round = step / 100;
                let share = if round < 60 {
                    round as Real / 60.0
                } else {
                    0.0
                };
                let each = push * share / ends.len() as Real;
                let mut loads = vec![CellLoad::default(); fibers.len()];
                ends.iter()
                    .for_each(|&i| loads[i].force = Vec3::new(0.0, -0.8, 0.6) * each);
                loads
            });
            assert!(found.torn > 50 && found.calm > 0.0 && found.widest < 3.0 * found.calm);
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_bundle_thrown_across_another_takes_every_single_step_as_the_cpu_does() {
        let weave = with_a_second_across(2, CORNER, 2000.0);
        let mut speeds = vec![Vec3::ZERO; weave.model.fibers().len()];
        for &i in weave.strands[weave.strands.len() / 2..].iter().flatten() {
            speeds[i as usize] = -Vec3::Y * 15.0;
        }
        let config = ExplicitConfig {
            contacts: true,
            ..setting(0.8)
        };
        let step = ExplicitStrands::new(&weave.model, config)
            .unwrap()
            .step_size();
        let end = (0.006 / step) as usize;
        let still = |_| vec![CellLoad::default(); speeds.len()];
        let found = step_by_step(&weave, config, &speeds, [0, end], still);
        assert!(found.torn > 20 && found.touching > 100 && found.calm > 0.0);
        assert!(found.widest < 3.0 * found.calm);
    }
    #[test]
    #[ignore = "an hour on the processor"]
    fn torn_bonds_at_smaller_steps_in_a_pull_and_in_a_blow() {
        for halved in [1, 2] {
            let sum = broken_by_hand(2, 2000.0, 0.8 / halved as Real, &mut on_the_processor);
            let torn = torn_by_force(2000.0, halved, None).len();
            eprintln!(
                "PULL step 1/{halved}: bent by hand {} bonds, {:.4} J torn; at 9000 N {torn} bonds",
                sum.bonds, sum.torn
            );
        }
        let thrown = Hand {
            after: 0.012,
            contacts: true,
            thrown: 15.0,
            ..GENTLE
        };
        let cases = [
            (0.8, 0_u64),
            (0.8, 1),
            (0.8, 2),
            (0.8, 3),
            (0.4, 0),
            (0.4, 1),
            (0.2, 0),
        ];
        std::thread::scope(|s| {
            for (safety, seed) in cases {
                s.spawn(move || {
                    let mut noise = (seed > 0).then_some(1_000_003 * seed);
                    let sum = broken(2, 2000.0, safety, thrown, &mut |solver, loads| {
                        on_the_processor(solver, loads);
                        shake(solver, &mut noise);
                    });
                    eprintln!(
                        "BLOW step {safety} noise {seed}: {} bonds, {:.4} J torn, {:.4} J crushed, open {:.2} %",
                        sum.bonds, sum.torn, sum.crushed, 100.0 * sum.open() / sum.put_in
                    );
                });
            }
        });
    }
}
