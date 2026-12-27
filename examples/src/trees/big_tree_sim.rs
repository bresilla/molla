//! Large strand trees stepped on the GPU, with wind on their crowns and leaves that blow off.
use super::big_tree_draw::TreeSkin;
use super::big_tree_model::{BigTree, Dice};
use crate::harness::Result;
use crate::harness::look::{Canvas, palette};
use molla_compute::Engine;
use molla_math::{Transform, Vec3};
use molla_solvers::strands::{CellLoad, ExplicitConfig, ExplicitState, GpuExplicitStrands};
use std::collections::{HashMap, HashSet};

pub const G: f64 = 9.81;
const AIR: f64 = 1.2;
/// Longest time between two searches for touching cells, and between two updates of the loads (s).
const SEARCH: f64 = 1.0e-3;
const UPDATE: f64 = 8.0e-3;
/// Speed at which a loose leaf falls through still air (m/s).
const LEAF_FALL: f64 = 1.7;

/// Leaf that has come off.
#[derive(Clone, Copy)]
pub struct LooseLeaf {
    pub index: usize,
    pub position: Vec3,
    pub velocity: Vec3,
    pub direction: Vec3,
    pub normal: Vec3,
    spin: Vec3,
}

/// Piece of wood held together by unbroken bonds.
#[derive(Clone, Debug, Default)]
pub struct Piece {
    pub cells: Vec<usize>,
    pub mass: f64,
    pub centre: Vec3,
    pub velocity: Vec3,
    pub rooted: bool,
}

pub struct TreeSim {
    pub tree: BigTree,
    pub skin: TreeSkin,
    pub state: ExplicitState,
    engine: Engine,
    solver: GpuExplicitStrands,
    pub time: f64,
    /// Time the solver had run when the scene started (s).
    start: f64,
    /// Longest time between two updates of the loads (s).
    update: f64,
    masses: Vec<f64>,
    /// Drag area of the foliage and of the bare wood of every cell (m^2).
    foliage: Vec<f64>,
    bare: Vec<f64>,
    /// Wind speed that tears each leaf off (m/s), infinite once it is off.
    grip: Vec<f64>,
    pub loose: Vec<LooseLeaf>,
    /// Colour the fibres by how hard they are pulled.
    pub show_pull: bool,
    dice: Dice,
}

/// Drag coefficient of a crown on its silhouette in still air. It streamlines: 0.22 at 20 m/s.
fn streamlined(speed: f64) -> f64 {
    0.7 * (speed / 4.7).max(1.0).powf(-0.8)
}

/// Distance between the segments `+-u` about the origin and `gap +- v`.
fn axis_distance(gap: Vec3, u: Vec3, v: Vec3) -> f64 {
    let unit = |x: f64| x.clamp(-1.0, 1.0);
    let onto = |p: Vec3, axis: Vec3| unit(p.dot(axis) / axis.length_squared().max(1e-12));
    let from_v = |t: f64| (gap + v * t - u * onto(gap + v * t, u)).length();
    let from_u = |s: f64| (u * s - gap - v * onto(u * s - gap, v)).length();
    let ends = [from_v(-1.0), from_v(1.0), from_u(-1.0), from_u(1.0)];
    let least = ends.into_iter().fold(f64::INFINITY, f64::min);
    let (uu, vv, uv) = (u.dot(u), v.dot(v), u.dot(v));
    let determinant = uu * vv - uv * uv;
    if determinant <= 1e-9 * uu * vv {
        return least;
    }
    let s = (gap.dot(u) * vv - gap.dot(v) * uv) / determinant;
    least.min(from_u(unit(s)))
}

impl TreeSim {
    pub fn new(tree: BigTree, config: ExplicitConfig) -> Result<Self> {
        let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
        let mut solver = GpuExplicitStrands::new(&engine, &tree.model, config)?;
        let state = solver.read(&engine)?;
        let skin = TreeSkin::new(&tree);
        let cells = tree.model.fibers();
        let mut leaves = vec![0usize; cells.len()];
        for leaf in &tree.leaves {
            leaves[leaf.cell] += 1;
        }
        // Silhouette of the crown seen along the wind, shared out over its leaves.
        let mut columns = HashSet::new();
        for leaf in &tree.leaves {
            let p = cells[leaf.cell].rest.transform_point(leaf.centre);
            columns.insert([(p.y / 0.25).floor() as i64, (p.z / 0.25).floor() as i64]);
        }
        let share = columns.len() as f64 * 0.0625 / tree.leaves.len().max(1) as f64;
        let bare = (0..cells.len())
            .map(|i| {
                let v = cells[i].shape.vertices();
                skin.bare_share(i) * 2.0 * v[6].z * v[6].truncate().length()
            })
            .collect();
        let mut dice = Dice::new(0x60f7);
        let grip = tree
            .leaves
            .iter()
            .map(|_| 24.0 + 60.0 * dice.roll().sqrt())
            .collect();
        eprintln!(
            "{} strands, {} cells, {} bonds, {} leaves; mass {:.0} kg, crown {:.1} m^2, step {:.2e} s",
            tree.strands.len(),
            cells.len(),
            tree.model.bonds().len(),
            tree.leaves.len(),
            cells.iter().map(|c| c.mass.mass).sum::<f64>(),
            columns.len() as f64 * 0.0625,
            solver.step_size()
        );
        Ok(Self {
            masses: cells.iter().map(|c| c.mass.mass).collect(),
            foliage: leaves.iter().map(|&n| n as f64 * share).collect(),
            bare,
            grip,
            loose: Vec::new(),
            show_pull: false,
            dice,
            time: 0.0,
            start: 0.0,
            update: UPDATE,
            skin,
            state,
            engine,
            solver,
            tree,
        })
    }

    /// Step for `dt` in the wind `air(position, time)` with the extra forces `push(cell)`.
    pub fn step(
        &mut self,
        dt: f64,
        air: &dyn Fn(Vec3, f64) -> Vec3,
        push: &dyn Fn(usize, &ExplicitState) -> Vec3,
    ) -> Result<()> {
        let rounds = (dt / self.update).ceil().max(1.0) as usize;
        let span = dt / rounds as f64;
        for _ in 0..rounds {
            let mut loads = vec![CellLoad::default(); self.masses.len()];
            for (i, load) in loads.iter_mut().enumerate() {
                let motion = &self.state.motions[i];
                load.force = push(i, &self.state);
                if self.foliage[i] + self.bare[i] > 0.0 {
                    load.air = air(motion.pose.position, self.time);
                    let speed = (load.air - motion.linear_velocity).length();
                    let area = streamlined(speed) * self.foliage[i] + self.bare[i];
                    load.drag = 0.5 * AIR * area;
                }
            }
            self.shed(span, air);
            self.solver.set_loads(&self.engine, &loads)?;
            let end = self.time + span;
            let searches = (span / SEARCH).ceil() as usize;
            for k in 1..=searches {
                let until = self.time + span * k as f64 / searches as f64;
                let left = (self.start + until - self.solver.time()) / self.solver.step_size();
                self.solver
                    .advance(&self.engine, left.round().max(0.0) as usize)?;
            }
            self.time = end;
            self.state = self.solver.read(&self.engine)?;
        }
        Ok(())
    }

    /// Tear leaves off in strong air and carry the loose ones along.
    fn shed(&mut self, dt: f64, air: &dyn Fn(Vec3, f64) -> Vec3) {
        for (index, leaf) in self.tree.leaves.iter().enumerate() {
            if self.grip[index].is_infinite() {
                continue;
            }
            let motion = &self.state.motions[leaf.cell];
            let position = motion.pose.transform_point(leaf.centre);
            let wind = (air(position, self.time) - motion.linear_velocity).length();
            if wind > self.grip[index] {
                self.grip[index] = f64::INFINITY;
                let mut any = || self.dice.within(-1.0, 1.0);
                self.loose.push(LooseLeaf {
                    index,
                    position,
                    velocity: motion.linear_velocity,
                    direction: motion.pose.rotation * leaf.direction,
                    normal: motion.pose.rotation * leaf.normal,
                    spin: Vec3::new(any(), any(), any()) * 14.0,
                });
            }
        }
        for leaf in &mut self.loose {
            let floor = 0.012;
            if leaf.position.y <= floor {
                continue;
            }
            let wind = air(leaf.position, self.time) - leaf.velocity;
            // Drag grows with the square of the speed and balances gravity at the falling speed.
            let rate = G * wind.length() / (LEAF_FALL * LEAF_FALL);
            let steady = wind - Vec3::Y * (G / rate.max(1e-6));
            leaf.velocity += steady * (1.0 - (-rate * dt).exp());
            leaf.position += leaf.velocity * dt;
            let turn = molla_math::Quat::from_scaled_axis(leaf.spin * dt);
            leaf.direction = turn * leaf.direction;
            leaf.normal = turn * leaf.normal;
            if leaf.position.y <= floor {
                leaf.position.y = floor;
                leaf.direction = leaf.direction.with_y(0.0).normalize_or(Vec3::X);
                leaf.normal = Vec3::Y;
            }
        }
    }

    /// Let the tree sag under its weight and a steady `wind` for `seconds` before the scene starts, stopped
    /// now and then so that it does not swing.
    pub fn settle(&mut self, seconds: f64, wind: Vec3) -> Result<()> {
        let pause = 0.2;
        self.update = 0.04;
        for _ in 0..(seconds / pause).round() as usize {
            self.step(pause, &|_, _| wind, &|_, _| Vec3::ZERO)?;
            self.solver.halt(&self.engine)?;
        }
        self.state = self.solver.read(&self.engine)?;
        self.start = self.time;
        self.time = 0.0;
        self.update = UPDATE;
        Ok(())
    }

    /// Saw through the bonds with these indices.
    pub fn sever(&mut self, bonds: &[usize]) -> Result<()> {
        self.skin.sawn.extend(bonds.iter().map(|&b| b as u32));
        Ok(self.solver.sever(&self.engine, bonds)?)
    }

    /// Pieces of wood, the heaviest first.
    pub fn pieces(&self) -> Vec<Piece> {
        let n = self.masses.len();
        let mut root: Vec<usize> = (0..n).collect();
        fn find(root: &mut [usize], mut i: usize) -> usize {
            while root[i] != i {
                root[i] = root[root[i]];
                i = root[i];
            }
            i
        }
        for (bond, &damage) in self.tree.model.bonds().iter().zip(&self.state.damage) {
            if damage < 1.0 {
                let [a, b] = bond.fibers.map(|id| find(&mut root, id as usize));
                root[a.max(b)] = a.min(b);
            }
        }
        let mut pieces = vec![Piece::default(); n];
        for i in 0..n {
            let piece = &mut pieces[find(&mut root, i)];
            let (m, motion) = (self.masses[i], &self.state.motions[i]);
            piece.cells.push(i);
            piece.mass += m;
            piece.centre += motion.pose.position * m;
            piece.velocity += motion.linear_velocity * m;
            piece.rooted |= self.tree.model.fibers()[i].pin.is_some();
        }
        pieces.retain(|p| !p.cells.is_empty());
        for piece in &mut pieces {
            piece.centre /= piece.mass;
            piece.velocity /= piece.mass;
        }
        pieces.sort_by(|a, b| b.mass.total_cmp(&a.mass));
        pieces
    }

    /// Deepest that a cell of `a` presses into one of `b` beyond their distance at rest (m).
    pub fn overlap(&self, a: &[usize], b: &[usize]) -> f64 {
        let cells = self.tree.model.fibers();
        let round = |i: usize| {
            let v = cells[i].shape.vertices();
            let radius = 0.75_f64.sqrt() * v[0].truncate().length().min(v[6].truncate().length());
            (radius, (v[6].z - radius).max(0.0))
        };
        let depth = |i: usize, j: usize, poses: [Transform; 2]| {
            let ((r, h), (q, k)) = (round(i), round(j));
            let axes = [
                poses[0].rotation * Vec3::Z * h,
                poses[1].rotation * Vec3::Z * k,
            ];
            r + q - axis_distance(poses[1].position - poses[0].position, axes[0], axes[1])
        };
        let reach = |i: usize| cells[i].shape.vertices()[6].z;
        let size = 2.0 * a.iter().chain(b).map(|&i| reach(i)).fold(0.01, f64::max);
        let at = |i: usize| self.state.motions[i].pose.position;
        let slot = |p: Vec3| [p.x, p.y, p.z].map(|x| (x / size).floor() as i64);
        let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for &j in b {
            grid.entry(slot(at(j))).or_default().push(j);
        }
        let mut worst = 0.0_f64;
        for &i in a {
            let [x, y, z] = slot(at(i));
            for k in 0..27 {
                let near = [x + k % 3 - 1, y + k / 3 % 3 - 1, z + k / 9 - 1];
                for &j in grid.get(&near).into_iter().flatten() {
                    let now = depth(i, j, [i, j].map(|c| self.state.motions[c].pose));
                    if now > worst {
                        let rest = depth(i, j, [i, j].map(|c| cells[c].rest));
                        worst = worst.max(now - rest.max(0.0));
                    }
                }
            }
        }
        worst
    }

    /// Lowest point of the rounded cells (m).
    pub fn lowest(&self) -> f64 {
        let cells = self.tree.model.fibers().iter().zip(&self.state.motions);
        cells
            .filter(|(c, _)| c.pin.is_none())
            .map(|(c, m)| {
                let v = c.shape.vertices();
                let radius =
                    0.75_f64.sqrt() * v[0].truncate().length().min(v[6].truncate().length());
                let half = (v[6].z - radius).max(0.0);
                m.pose.position.y - (m.pose.rotation * Vec3::Z).y.abs() * half - radius
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Speed of the fastest cell and the mean speed by mass (m/s).
    pub fn speeds(&self) -> [f64; 2] {
        let speed = self
            .state
            .motions
            .iter()
            .map(|m| m.linear_velocity.length());
        let total: f64 = self.masses.iter().sum();
        let mean = speed
            .clone()
            .zip(&self.masses)
            .map(|(v, m)| v * m)
            .sum::<f64>();
        [speed.fold(0.0, f64::max), mean / total]
    }

    /// The fastest cell: speed, height, bond count left, thickness and mass, for the log.
    pub fn fastest(&self) -> String {
        let speed = |i: usize| self.state.motions[i].linear_velocity.length();
        let i = (0..self.masses.len())
            .max_by(|&a, &b| speed(a).total_cmp(&speed(b)))
            .unwrap_or(0);
        let bonds = self.tree.model.bonds().iter().zip(&self.state.damage);
        let held = bonds
            .filter(|(b, d)| **d < 1.0 && b.fibers.contains(&(i as u64)))
            .count();
        let m = &self.state.motions[i];
        format!(
            "cell {i} v {:.1?} at {:.2?} bonds {held} branch {:.3} mass {:.3} spin {:.0}",
            m.linear_velocity.to_array(),
            m.pose.position.to_array(),
            self.tree.seats[i].radius,
            self.masses[i],
            m.angular_velocity.length()
        )
    }

    /// Fraction of the end-to-end bonds that have torn, as a count.
    pub fn torn_fibres(&self) -> usize {
        let torn = |d: &&f64| **d >= 1.0;
        self.state.damage[..self.tree.end_bonds]
            .iter()
            .filter(torn)
            .count()
    }

    /// Pull along the grain on every cell, as a fraction of its tensile strength.
    fn pull(&self) -> Vec<f64> {
        let mut pull = vec![0.0; self.masses.len()];
        let bonds = &self.tree.model.bonds()[..self.tree.end_bonds];
        for (bond, &damage) in bonds.iter().zip(&self.state.damage) {
            let [a, b] = bond.fibers.map(|id| id as usize);
            if damage >= 1.0 {
                continue;
            }
            let [p, q] = [a, b].map(|i| self.state.motions[i].pose);
            let gap = q.transform_point(bond.anchors[1]) - p.transform_point(bond.anchors[0]);
            let along = (p.rotation.conjugate() * gap - bond.rest_offset).z;
            let limit = bond.strength.map_or(f64::INFINITY, |s| s.tension);
            let share = along / (bond.material.translation.z * limit);
            for i in [a, b] {
                pull[i] = f64::max(pull[i], share);
            }
        }
        pull
    }

    /// End-to-end bonds of stems thicker than `radius` that have torn since the last call; `seen`
    /// keeps count.
    pub fn fresh_tears(&self, radius: f64, seen: &mut Vec<bool>) -> Vec<usize> {
        seen.resize(self.tree.end_bonds, false);
        let bonds = self.tree.model.bonds()[..self.tree.end_bonds].iter();
        let mut fresh = Vec::new();
        for ((bond, &damage), seen) in bonds.zip(&self.state.damage).zip(seen) {
            let cell = bond.fibers[0] as usize;
            if damage >= 1.0 && !*seen {
                *seen = true;
                if self.tree.seats[cell].radius > radius {
                    fresh.push(cell);
                }
            }
        }
        fresh
    }

    /// Strands torn through at least once.
    pub fn torn_strands(&self) -> usize {
        let cells = self.tree.strands.iter();
        let mut first = 0;
        cells
            .filter(|ids| {
                let bonds = first..first + ids.len() - 1;
                first = bonds.end;
                self.state.damage[bonds].iter().any(|&d| d >= 1.0)
            })
            .count()
    }

    /// Mean height at rest of the torn end-to-end bonds (m).
    pub fn mean_break_height(&self) -> f64 {
        let cells = self.tree.model.fibers();
        let bonds = self.tree.model.bonds()[..self.tree.end_bonds].iter();
        let (mut sum, mut count) = (0.0, 0.0);
        for (bond, &damage) in bonds.zip(&self.state.damage) {
            if damage >= 1.0 {
                let [a, b] = bond.fibers.map(|id| cells[id as usize].rest.position.y);
                sum += 0.5 * (a + b);
                count += 1.0;
            }
        }
        sum / count
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        let count = 80_000 + 6 * self.tree.shoots.len() + 4 * self.tree.leaves.len();
        canvas.triangles.reserve(count);
        let (tree, motions) = (&self.tree, &self.state.motions);
        let pull = self.show_pull.then(|| self.pull());
        canvas.hero(|c| {
            self.skin
                .wood(tree, motions, &self.state.damage, pull.as_deref(), c);
        });
        let foot = self.tree.foot;
        let plate = [-0.03, 0.012].map(|y| Vec3::Y * y);
        canvas.rod(plate[0], plate[1], 1.12 * foot, 64, palette::STEEL);
        let keep = |i: usize| self.grip[i].is_finite();
        self.skin.foliage(tree, motions, &keep, canvas);
        for leaf in &self.loose {
            self.skin.leaf(
                tree,
                leaf.index,
                [leaf.position, leaf.direction, leaf.normal],
                canvas,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_of_two_axes_matches_a_fine_search() {
        let mut dice = Dice::new(3);
        for _ in 0..200 {
            let mut any = || Vec3::from_array([0; 3].map(|_| dice.within(-1.0, 1.0)));
            let (gap, u, v) = (any() * 1.5, any(), any());
            let steps = (0..=200).map(|i| f64::from(i) / 100.0 - 1.0);
            let points = steps
                .clone()
                .flat_map(|s| steps.clone().map(move |t| (s, t)));
            let found = points
                .map(|(s, t)| (gap + v * t - u * s).length())
                .fold(f64::INFINITY, f64::min);
            let exact = axis_distance(gap, u, v);
            assert!(
                exact <= found + 1e-9 && found < exact + 0.02,
                "{exact} {found}"
            );
        }
    }
}
