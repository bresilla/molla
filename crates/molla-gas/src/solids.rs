//! Solids in the box and the part of every face they leave open.
//!
//! The pressure sees a solid through the open share of the cell faces (Batty et al. 2007, with
//! the face weights of Ng et al. 2009), so that no air passes it and the pressure acts on it
//! with exactly the impulse it gives the air. Values within a solid continue those outside in
//! such a way that the air at the surface moves as the surface does.

use crate::grid::{Faces, Grid, build, corner, middle};
use crate::transport::Field;
use glam::Vec3 as Vec3f;
use molla_granular::{Collider, SdfGrid};
use molla_math::{Real, Vec3};
use rayon::prelude::*;

/// Distance from the surface at which the air is looked at, in cells.
const REACH: Real = 1.75;
/// Values this deep within a solid move with it, in cells.
const DEEP: Real = 3.0;
/// Points along each edge of a cut cell at which its free volume is measured.
const SAMPLES: usize = 4;

/// Where the force of the air on a solid comes from. The air feels the solid either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Push {
    /// From the pressure and friction in the box.
    #[default]
    Air,
    /// From a drag formula of the caller. The box then hands out no load for this solid, so that
    /// the drag cannot be counted twice.
    Formula,
}

/// A rigid body in the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    /// Shape, pose and velocity. Its friction is not used.
    pub collider: Collider,
    /// The air sticks to the surface; else it slides along freely.
    pub grip: bool,
    pub push: Push,
}

impl Solid {
    pub fn new(collider: Collider) -> Self {
        Self {
            collider,
            grip: true,
            push: Push::Air,
        }
    }

    pub(crate) fn velocity(&self, point: Vec3) -> Vec3 {
        double(self.collider.velocity_at(single(point)))
    }

    pub(crate) fn centre(&self) -> Vec3 {
        double(Vec3f::from(self.collider.position))
    }
}

/// Mean force (N) and torque (N m) of the air on a solid in the last step, the torque about the
/// position of its collider. The lift of still air of the surrounding density is not in it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Load {
    /// By the pressure.
    pub pressure: Vec3,
    /// By the friction that makes the air stick to the surface. On a grid too coarse for the
    /// layer of slow air along the surface, it is that of the grid rather than of the air.
    pub friction: Vec3,
    pub torque: Vec3,
}

impl Load {
    pub fn force(&self) -> Vec3 {
        self.pressure + self.friction
    }
}

fn single(v: Vec3) -> Vec3f {
    Vec3f::new(v.x as f32, v.y as f32, v.z as f32)
}

fn double(v: Vec3f) -> Vec3 {
    Vec3::new(Real::from(v.x), Real::from(v.y), Real::from(v.z))
}

/// Nearest of the `solids`: its number, distance and normal.
pub(crate) fn nearest(solids: &[Solid], grids: &[SdfGrid], x: Vec3) -> Option<(usize, Real, Vec3)> {
    let mut best: Option<(usize, f32, Vec3f)> = None;
    for (s, solid) in solids.iter().enumerate() {
        let (d, n) = solid.collider.distance_in(grids, single(x));
        if best.is_none_or(|b| d < b.1) {
            best = Some((s, d, n));
        }
    }
    best.map(|(s, d, n)| (s, Real::from(d), double(n)))
}

/// The share of a triangle where a value given at its corners is positive.
fn triangle(v: [Real; 3]) -> Real {
    let up = v.iter().filter(|v| **v > 0.0).count();
    let lone = |sign: Real| {
        let i = (0..3).find(|i| v[*i] * sign > 0.0).unwrap_or(0);
        let (a, b, c) = (v[i], v[(i + 1) % 3], v[(i + 2) % 3]);
        a / (a - b) * (a / (a - c))
    };
    match up {
        0 => 0.0,
        1 => lone(1.0),
        2 if v.contains(&0.0) => 1.0,
        2 => 1.0 - lone(-1.0),
        _ => 1.0,
    }
}

/// The same for a square with corners in the order (0,0), (1,0), (0,1), (1,1).
fn square(v: [Real; 4]) -> Real {
    0.25 * (triangle([v[0], v[1], v[3]])
        + triangle([v[0], v[3], v[2]])
        + triangle([v[0], v[1], v[2]])
        + triangle([v[1], v[3], v[2]]))
}

/// How the solids cut the grid.
#[derive(Clone, Debug)]
pub(crate) struct Cut {
    /// Open share of every face.
    pub open: Faces,
    /// Velocity of the nearest solid across every face that is not fully open.
    pub drift: Faces,
    /// Faces whose middle lies in a solid.
    covered: Vec<Covered>,
    /// Which faces those are.
    hidden: [Vec<bool>; 3],
    /// Free share of every cell; zero without an open face.
    pub free: Vec<Real>,
}

#[derive(Clone, Copy, Debug)]
struct Covered {
    solid: usize,
    axis: usize,
    face: usize,
    /// Depth in the solid, in cells.
    depth: Real,
    normal: Vec3,
    /// Place at which the air outside is looked at, in cells from the origin.
    outside: Vec3,
    velocity: Vec3,
    grip: bool,
    closed: bool,
}

/// New value of a face within a solid.
pub(crate) struct Set {
    pub solid: usize,
    pub axis: usize,
    pub face: usize,
    pub value: Real,
}

/// Which faces within solids to set.
pub(crate) enum Within {
    /// Faces without any open part and those within a surface that holds the air.
    All,
    /// Only faces without any open part.
    Closed,
}

impl Cut {
    pub fn new(grid: &Grid, solids: &[Solid], grids: &[SdfGrid]) -> Self {
        if solids.is_empty() {
            return Self {
                open: grid.faces(|_, _, _| 1.0),
                drift: grid.faces(|_, _, _| 0.0),
                covered: Vec::new(),
                hidden: [const { Vec::new() }; 3],
                free: vec![1.0; grid.cell_count()],
            };
        }
        let nodes = grid.cells.map(|n| n + 1);
        let node = |p: [usize; 3]| (p[2] * nodes[1] + p[1]) * nodes[0] + p[0];
        let h = grid.spacing;
        let distance = build(nodes, |_, p| {
            nearest(solids, grids, grid.origin + corner(p) * h).map_or(1.0, |n| n.1 / h)
        });
        let open = grid.faces(|axis, _, p| {
            let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
            square(std::array::from_fn(|i| {
                let mut q = p;
                q[b] += i & 1;
                q[c] += i >> 1;
                distance[node(q)]
            }))
        });
        let drift = grid.faces(|axis, i, p| {
            if open[axis][i] == 1.0 {
                return 0.0;
            }
            let x = grid.face_position(axis, p);
            nearest(solids, grids, x).map_or(0.0, |n| solids[n.0].velocity(x)[axis])
        });
        let mut covered = Vec::new();
        for axis in 0..3 {
            let n = grid.face_cells(axis);
            let open = &open[axis];
            let found = (0..open.len()).into_par_iter().filter_map(|i| {
                if open[i] == 1.0 {
                    return None;
                }
                let p = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
                let x = grid.face_position(axis, p);
                let (s, d, normal) = nearest(solids, grids, x)?;
                if d >= 0.0 && open[i] > 0.0 {
                    return None;
                }
                let depth = (-d / h).max(0.0);
                let surface = x + normal * (depth * h);
                Some(Covered {
                    solid: s,
                    axis,
                    face: i,
                    depth,
                    normal,
                    outside: corner(p) + middle(axis) + normal * (depth + REACH),
                    velocity: solids[s].velocity(surface),
                    grip: solids[s].grip,
                    closed: open[i] == 0.0,
                })
            });
            covered.extend(found.collect::<Vec<_>>());
        }
        let mut hidden = [0, 1, 2].map(|a: usize| vec![false; open[a].len()]);
        for c in &covered {
            hidden[c.axis][c.face] = true;
        }
        let mut cut = Self {
            open,
            drift,
            covered,
            hidden,
            free: Vec::new(),
        };
        cut.free = build(grid.cells, |_, p| {
            let shares = cut.around(grid, p);
            if shares.iter().all(|s| *s == 1.0) {
                return 1.0;
            }
            if shares.iter().all(|s| *s == 0.0) {
                return 0.0;
            }
            let mut inside = 0;
            for i in 0..SAMPLES.pow(3) {
                let at = |v: usize| (v as Real + 0.5) / SAMPLES as Real;
                let t = [
                    at(i % SAMPLES),
                    at(i / SAMPLES % SAMPLES),
                    at(i / (SAMPLES * SAMPLES)),
                ];
                let mut d = 0.0;
                for c in 0..8 {
                    let mut q = p;
                    let mut w = 1.0;
                    for a in 0..3 {
                        let up = c >> a & 1;
                        q[a] += up;
                        w *= if up == 1 { t[a] } else { 1.0 - t[a] };
                    }
                    d += w * distance[node(q)];
                }
                inside += usize::from(d <= 0.0);
            }
            let all = SAMPLES.pow(3);
            (all - inside).max(1) as Real / all as Real
        });
        cut
    }

    /// Open shares of the faces around a cell, lower before upper.
    pub fn around(&self, grid: &Grid, p: [usize; 3]) -> [Real; 6] {
        std::array::from_fn(|i| {
            let axis = i / 2;
            let mut q = p;
            q[axis] += i % 2;
            self.open[axis][grid.face_index(axis, q)]
        })
    }

    pub fn empty(&self) -> bool {
        self.covered.is_empty()
    }

    /// Continue the velocity of the air into the solids.
    pub fn extend(&self, field: &Field, within: Within) -> Vec<Set> {
        self.covered
            .par_iter()
            .with_min_len(256)
            .filter(|c| c.closed || (c.grip && matches!(within, Within::All)))
            .map(|c| {
                let value = if c.depth > DEEP {
                    c.velocity
                } else {
                    let slip = field.velocity(c.outside) - c.velocity;
                    let across = c.normal * slip.dot(c.normal);
                    let past = c.depth / REACH;
                    let along = slip - across;
                    c.velocity - across * past + along * if c.grip { -past } else { 1.0 }
                };
                Set {
                    solid: c.solid,
                    axis: c.axis,
                    face: c.face,
                    value: value[c.axis],
                }
            })
            .collect()
    }

    /// Reaction to the friction by which the values within the solids act on the air next to
    /// them. `mass` is the mass of air of a face, `rate` the viscosity over the squared spacing.
    pub fn rub(
        &self,
        solids: &[Solid],
        velocity: &Field,
        mass: impl Fn(usize, usize) -> Real,
        rate: Real,
        loads: &mut [Load],
    ) {
        let grid = velocity.grid;
        for c in &self.covered {
            let n = grid.face_cells(c.axis);
            let p = [c.face % n[0], c.face / n[0] % n[1], c.face / (n[0] * n[1])];
            let within = velocity.faces[c.axis][c.face];
            for a in 0..3 {
                for up in [false, true] {
                    let mut q = p;
                    if up && p[a] + 1 < n[a] {
                        q[a] += 1;
                    } else if !up && p[a] > 0 {
                        q[a] -= 1;
                    } else {
                        continue;
                    }
                    let i = grid.face_index(c.axis, q);
                    if self.hidden[c.axis][i] {
                        continue;
                    }
                    let mut force = Vec3::ZERO;
                    force[c.axis] = mass(c.axis, i) * rate * (velocity.faces[c.axis][i] - within);
                    let x = grid.face_position(c.axis, q);
                    loads[c.solid].friction += force;
                    loads[c.solid].torque += (x - solids[c.solid].centre()).cross(force);
                }
            }
        }
    }

    /// Add the forces of the `pressure` in the cells.
    pub fn press(
        &self,
        solids: &[Solid],
        grids: &[SdfGrid],
        grid: &Grid,
        pressure: &[Real],
        loads: &mut [Load],
    ) {
        if self.empty() {
            return;
        }
        let area = grid.spacing * grid.spacing;
        for axis in 0..3 {
            let n = grid.face_cells(axis);
            for (i, open) in self.open[axis].iter().enumerate() {
                let p = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
                if *open == 1.0 || grid.side(axis, p).is_some() {
                    continue;
                }
                let mut below = p;
                below[axis] -= 1;
                let drop = pressure[grid.cell_index(below)] - pressure[grid.cell_index(p)];
                let x = grid.face_position(axis, p);
                if let Some((s, _, _)) = nearest(solids, grids, x) {
                    let mut force = Vec3::ZERO;
                    force[axis] = (1.0 - open) * drop * area;
                    loads[s].pressure += force;
                    loads[s].torque += (x - solids[s].centre()).cross(force);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_share_of_a_square_follows_a_straight_edge() {
        assert_eq!(square([1.0; 4]), 1.0);
        assert_eq!(square([-1.0; 4]), 0.0);
        for t in [0.1, 0.5, 0.85] {
            // Positive to the right of x = 1 - t, then above y = 1 - t.
            let (low, high) = (t - 1.0, t);
            assert!((square([low, high, low, high]) - t).abs() < 1e-12);
            assert!((square([low, low, high, high]) - t).abs() < 1e-12);
        }
        // Edge x + y = 1/2 leaves 7/8 open.
        assert!((square([-0.5, 0.5, 0.5, 1.5]) - 0.875).abs() < 1e-12);
        assert_eq!(square([0.0, 1.0, 0.0, 1.0]), 1.0);
        assert_eq!(square([0.0, -1.0, 0.0, -1.0]), 0.0);
    }
}
