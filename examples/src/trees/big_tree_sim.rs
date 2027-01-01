//! Large strand trees stepped on the GPU, with wind on their crowns and leaves that blow off.
use super::big_tree_draw::TreeSkin;
use super::big_tree_foliage::{Foliage, streamlined};
use super::big_tree_model::{BigTree, Dice};
use super::big_tree_saves::Saved;
use crate::harness::Result;
use crate::harness::look::{Canvas, palette};
use molla_compute::Engine;
use molla_geometry::convex_cut::RigidCellMotion;
use molla_math::{Transform, Vec3};
use molla_solvers::strands::{CellLoad, ExplicitConfig, ExplicitState, GpuExplicitStrands};
use std::collections::HashMap;

pub const G: f64 = 9.81;
const AIR: f64 = 1.2;
/// Longest time between two searches for touching cells, and between two updates of the loads (s).
const SEARCH: f64 = 1.0e-3;
const UPDATE: f64 = 8.0e-3;
/// Time over which the weight of the tree comes on (s).
const RAMP: f64 = 2.0;
/// Drag coefficient of a rod across the wind at Reynolds numbers of 1e3 to 1e5.
const ROD: f64 = 1.1;
/// Share of the mass of the tree above which a piece counts as the tree itself.
const MAIN: f64 = 0.3;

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
    /// Time over which the weight comes on (s).
    ramp: f64,
    masses: Vec<f64>,
    /// Drag area of the foliage and of the bare wood of every cell (m^2).
    crown: Vec<f64>,
    bare: Vec<f64>,
    /// Broad side (m^2) of every cell that has come off the tree, as far as it lies open.
    loose: Vec<f64>,
    /// Bonds to neighbours beside every cell at rest, and the torn bonds `loose` was found for.
    beside: Vec<usize>,
    counted: usize,
    pub foliage: Foliage,
    /// The same leaves held on more or less firmly, on the same moving wood. They change nothing else.
    /// The first of them is drawn in place of `foliage`.
    pub others: Vec<Foliage>,
    pub spent: [f64; 3],
    /// Colour the fibres by how hard they are pulled.
    pub show_pull: bool,
}

/// Seed of the wind speeds at which the leaves come off.
const GRIP: u64 = 0x60f7;

fn grip(dice: &mut Dice) -> f64 {
    40.0 + 70.0 * dice.roll().sqrt()
}

/// Distance between the segments `+-u` about the origin and `gap +- v`.
pub(super) fn axis_distance(gap: Vec3, u: Vec3, v: Vec3) -> f64 {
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

/// Area (m^2) of a cell seen from the side, from a corner of its upper end in its own frame.
fn broad_side(corner: Vec3) -> f64 {
    4.0 * corner.z * corner.truncate().length()
}

/// Drag coefficient of a rod along `axis`: only the wind across the rod counts.
fn rod_drag(wind: Vec3, axis: Vec3) -> f64 {
    ROD * wind.cross(axis).length_squared() / wind.length_squared().max(1e-12)
}

/// Number of bonds of each cell to cells beside it, among the bonds that count.
fn beside(tree: &BigTree, counts: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut number = vec![0; tree.model.fibers().len()];
    for (i, bond) in tree.model.bonds().iter().enumerate().skip(tree.end_bonds) {
        if counts(i) {
            bond.fibers.iter().for_each(|&id| number[id as usize] += 1);
        }
    }
    number
}

impl TreeSim {
    pub fn new(tree: BigTree, config: ExplicitConfig) -> Result<Self> {
        let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
        let mut solver = GpuExplicitStrands::new(&engine, &tree.model, config)?;
        let state = solver.read(&engine)?;
        let skin = TreeSkin::new(&tree);
        let cells = tree.model.fibers();
        let mut dice = Dice::new(GRIP);
        let mut foliage = Foliage::new(&tree, &mut || grip(&mut dice));
        foliage.rest(&state.motions);
        // Silhouette of the crown seen along the wind, shared out over its leaves.
        let mut leaves = vec![0usize; cells.len()];
        for twig in &foliage.twigs {
            leaves[twig.cell] += twig.blades.len();
        }
        let count: usize = leaves.iter().sum();
        let crown = foliage.silhouette();
        let share = crown / count.max(1) as f64;
        // The drag measured on crowns contains that of their wood. Only the stem below stands alone.
        let foot = foliage.lowest();
        let bare = (0..cells.len())
            .map(|i| {
                let v = cells[i].shape.vertices();
                let alone = if cells[i].rest.position.y < foot {
                    1.0
                } else {
                    0.0
                };
                alone * skin.bare_share(i) * 2.0 * v[6].z * v[6].truncate().length()
            })
            .collect();
        eprintln!(
            "{} strands, {} cells, {} bonds, {} leaves; mass {:.0} kg, crown {:.1} m^2, step {:.2e} s",
            tree.strands.len(),
            cells.len(),
            tree.model.bonds().len(),
            count,
            cells.iter().map(|c| c.mass.mass).sum::<f64>(),
            crown,
            solver.step_size()
        );
        Ok(Self {
            masses: cells.iter().map(|c| c.mass.mass).collect(),
            crown: leaves.iter().map(|&n| n as f64 * share).collect(),
            bare,
            loose: vec![0.0; cells.len()],
            beside: beside(&tree, |_| true),
            counted: 0,
            foliage,
            others: Vec::new(),
            spent: [0.0; 3],
            show_pull: false,
            time: 0.0,
            start: 0.0,
            update: UPDATE,
            ramp: RAMP,
            skin,
            state,
            engine,
            solver,
            tree,
        })
    }

    /// Find the open wood of the pieces that have come off. The trunk with the crown is no such
    /// piece, even when it falls.
    fn find_loose(&mut self) {
        let torn = self.state.damage.iter().filter(|&&d| d >= 1.0).count();
        if torn == self.counted {
            return;
        }
        self.counted = torn;
        self.loose.fill(0.0);
        let whole = beside(&self.tree, |i| self.state.damage[i] < 1.0);
        let main = |p: &Piece| p.rooted || p.mass > MAIN * self.masses.iter().sum::<f64>();
        for i in self
            .pieces()
            .iter()
            .filter(|p| !main(p))
            .flat_map(|p| &p.cells)
        {
            let bare = self.skin.bare_share(*i);
            let freed = 1.0 - whole[*i] as f64 / self.beside[*i].max(1) as f64;
            let corner = self.tree.model.fibers()[*i].shape.vertices()[6];
            self.loose[*i] = (bare + (1.0 - bare) * freed) * broad_side(corner);
        }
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
            let clock = std::time::Instant::now();
            self.find_loose();
            let mut loads = vec![CellLoad::default(); self.masses.len()];
            for (i, load) in loads.iter_mut().enumerate() {
                let motion = &self.state.motions[i];
                load.force = push(i, &self.state);
                if self.crown[i] + self.bare[i] + self.loose[i] > 0.0 {
                    load.air = air(motion.pose.position, self.time);
                    let wind = load.air - motion.linear_velocity;
                    let speed = wind.length();
                    let area = streamlined(speed) * self.crown[i]
                        + if self.loose[i] > 0.0 {
                            self.loose[i] * rod_drag(wind, motion.pose.rotation * Vec3::Z)
                        } else {
                            self.bare[i]
                        };
                    load.drag = 0.5 * AIR * area;
                }
            }
            self.spent[0] += clock.elapsed().as_secs_f64();
            let clock = std::time::Instant::now();
            self.solver.set_loads(&self.engine, &loads)?;
            let end = self.time + span;
            let searches = (span / SEARCH).ceil() as usize;
            for k in 1..=searches {
                let until = self.time + span * k as f64 / searches as f64;
                let left = (self.start + until - self.solver.time()) / self.solver.step_size();
                self.solver
                    .advance(&self.engine, left.round().max(0.0) as usize)?;
            }
            let before = std::mem::replace(&mut self.state, self.solver.read(&self.engine)?);
            if std::env::var_os("TREE_LOG").is_some() {
                let ends = self.tree.end_bonds;
                let new = (0..before.damage.len())
                    .filter(|&i| self.state.damage[i] >= 1.0 && before.damage[i] < 1.0);
                for i in new.take(12) {
                    let cell = self.tree.model.bonds()[i].fibers[0] as usize;
                    eprintln!(
                        "torn {:.3} s: {} {i} at {:.2} now {:.2} bundle {:.3}",
                        self.start + end,
                        if i < ends { "joint" } else { "side" },
                        self.tree.model.fibers()[cell].rest.position,
                        self.state.motions[cell].pose.position,
                        self.tree.seats[cell].radius
                    );
                }
            }
            self.spent[1] += clock.elapsed().as_secs_f64();
            let clock = std::time::Instant::now();
            if self.update == UPDATE {
                let motions = [&before.motions[..], &self.state.motions[..]];
                let now = self.time;
                self.foliage.step(motions, span, now, &|p| air(p, now))?;
                for leaves in &mut self.others {
                    leaves.step(motions, span, now, &|p| air(p, now))?;
                }
            }
            self.spent[2] += clock.elapsed().as_secs_f64();
            self.time = end;
        }
        Ok(())
    }

    /// Follow the leaves as well with these multiples of the force that holds them on. A saved state is
    /// restored for all of them.
    pub fn compare_leaves(&mut self, firmer: &[f64]) {
        for &times in firmer {
            let mut dice = Dice::new(GRIP);
            let mut leaves = Foliage::new(&self.tree, &mut || grip(&mut dice));
            leaves.hold_firmer(times);
            leaves.move_to(&self.foliage);
            self.others.push(leaves);
        }
    }

    /// Let the tree sag under its weight and the given forces on its cells, stopped every
    /// `pause` seconds so that it does not swing. The clock starts anew afterwards.
    pub fn settle(
        &mut self,
        seconds: f64,
        pause: f64,
        push: &dyn Fn(usize, &ExplicitState) -> Vec3,
    ) -> Result<()> {
        self.update = 0.04;
        if self.start == 0.0 {
            // The weight comes on smoothly over a slow swing, so that no twig is jerked.
            let masses = self.masses.clone();
            while self.time < self.ramp {
                let u = (self.time / self.ramp).min(1.0);
                let held = G * (1.0 - u * u * (3.0 - 2.0 * u));
                let lifted =
                    |i: usize, s: &ExplicitState| push(i, s) + Vec3::Y * (held * masses[i]);
                self.step(self.update, &|_, _| Vec3::ZERO, &lifted)?;
            }
            self.start = self.time;
            self.time = 0.0;
        }
        for _ in 0..(seconds / pause).round() as usize {
            self.step(pause, &|_, _| Vec3::ZERO, push)?;
            self.solver.halt(&self.engine)?;
        }
        self.state = self.solver.read(&self.engine)?;
        self.foliage.rest(&self.state.motions);
        self.start += self.time;
        self.time = 0.0;
        self.update = UPDATE;
        Ok(())
    }

    /// Stand in still air without the leaves for `seconds`; an error as soon as a bond tears.
    #[cfg(test)]
    fn stand(&mut self, seconds: f64) -> Result<()> {
        self.update = 0.04;
        while self.time < seconds {
            self.step(self.update, &|_, _| Vec3::ZERO, &|_, _| Vec3::ZERO)?;
            let torn = self.state.damage.iter().filter(|d| **d >= 1.0).count();
            if torn > 0 {
                return Err(format!("{torn} bonds tore after {:.2} s", self.time).into());
            }
        }
        self.update = UPDATE;
        Ok(())
    }

    /// The state at the end of the last [`Self::step`], for [`Self::restore`].
    pub fn save(&mut self) -> Result<Saved> {
        let mut saved = Saved::default();
        saved.strands = self.solver.save(&self.engine)?;
        saved.put(self.time);
        saved.put(self.start);
        self.foliage.save(&mut saved);
        Ok(saved)
    }

    /// Go on from the saved state of the same tree.
    pub fn restore(&mut self, saved: &mut Saved) -> Result<()> {
        self.time = saved.take();
        self.start = saved.take();
        self.solver.restore(&self.engine, &saved.strands)?;
        self.foliage.restore(saved);
        for leaves in &mut self.others {
            leaves.move_to(&self.foliage);
        }
        self.state = self.solver.read(&self.engine)?;
        Ok(())
    }

    /// Draw these bonds as sawn once they are torn.
    pub fn mark_sawn(&mut self, bonds: &[usize]) {
        self.skin.sawn.extend(bonds.iter().map(|&b| b as u32));
    }

    /// Saw through the bonds with these indices.
    pub fn sever(&mut self, bonds: &[usize]) -> Result<()> {
        self.mark_sawn(bonds);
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
        let found = self.overlaps(a, b).into_iter();
        found.map(|(depth, _)| depth).fold(0.0, f64::max)
    }

    /// Depth (m) of every overlap that these cells did not have at rest, and the two cells.
    pub fn overlaps(&self, a: &[usize], b: &[usize]) -> Vec<(f64, [usize; 2])> {
        Self::overlaps_at(&self.tree, &self.state.motions, a, b)
    }

    /// The same for the cells of a tree in these poses.
    pub fn overlaps_at(
        tree: &BigTree,
        motions: &[RigidCellMotion],
        a: &[usize],
        b: &[usize],
    ) -> Vec<(f64, [usize; 2])> {
        let cells = tree.model.fibers();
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
        let at = |i: usize| motions[i].pose.position;
        let slot = |p: Vec3| [p.x, p.y, p.z].map(|x| (x / size).floor() as i64);
        let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for &j in b {
            grid.entry(slot(at(j))).or_default().push(j);
        }
        let mut found = Vec::new();
        for &i in a {
            let [x, y, z] = slot(at(i));
            for k in 0..27 {
                let near = [x + k % 3 - 1, y + k / 3 % 3 - 1, z + k / 9 - 1];
                for &j in grid.get(&near).into_iter().flatten() {
                    let now = depth(i, j, [i, j].map(|c| motions[c].pose));
                    if now > 0.0 {
                        let rest = depth(i, j, [i, j].map(|c| cells[c].rest));
                        if now > rest.max(0.0) {
                            found.push((now - rest.max(0.0), [i, j]));
                        }
                    }
                }
            }
        }
        found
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

    /// An error if more fibres have torn than the `cut` ones, for use before any load comes on.
    pub fn whole(&self, cut: usize) -> Result<()> {
        match self.torn_fibres().saturating_sub(cut) {
            0 => Ok(()),
            torn => Err(format!("{torn} fibres tore in calm air").into()),
        }
    }

    /// Number of end-to-end bonds that have torn.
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

    /// Strands without a tear from the ground up to a height of the stem at rest.
    pub fn whole_up_to(&self, height: f64) -> usize {
        let cells = self.tree.model.fibers();
        let bonds = &self.tree.model.bonds()[..self.tree.end_bonds];
        let mut first = 0;
        let mut whole = 0;
        for ids in &self.tree.strands {
            let joints = first..first + ids.len() - 1;
            first = joints.end;
            let torn = joints.into_iter().any(|i| {
                let foot = cells[bonds[i].fibers[0] as usize].rest.position.y;
                self.state.damage[i] >= 1.0 && foot < height
            });
            whole += usize::from(!torn);
        }
        whole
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

    /// The leaves that are drawn.
    pub fn shown(&self) -> &Foliage {
        self.others.first().unwrap_or(&self.foliage)
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        let count = 80_000 + 40 * self.foliage.twigs.len();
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
        self.shown().draw(canvas);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trees::big_tree_model::BEECH;
    use std::collections::HashSet;

    /// Lone twigs that lie in other wood at rest: numbers of the two cells and the depth (m).
    fn crossings(tree: &BigTree, all: bool) -> Vec<(usize, usize, f64)> {
        let cells = tree.model.fibers();
        let mut joined = HashSet::new();
        for bond in tree.model.bonds() {
            let [a, b] = bond.fibers.map(|id| id as usize);
            joined.insert((a.min(b), a.max(b)));
        }
        let round = |i: usize| {
            let v = cells[i].shape.vertices();
            let radius = 0.75_f64.sqrt() * v[0].truncate().length().min(v[6].truncate().length());
            let half = (v[6].z - radius).max(0.0);
            (radius, cells[i].rest.rotation * Vec3::Z * half)
        };
        let slot = |p: Vec3| [p.x, p.y, p.z].map(|x| (x / 0.2).floor() as i64);
        let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for (i, cell) in cells.iter().enumerate() {
            grid.entry(slot(cell.rest.position)).or_default().push(i);
        }
        let mut found = Vec::new();
        for i in (0..cells.len()).filter(|&i| all || tree.seats[i].outward == Vec3::ZERO) {
            let [x, y, z] = slot(cells[i].rest.position);
            for n in 0..27 {
                let near = [x + n % 3 - 1, y + n / 3 % 3 - 1, z + n / 9 - 1];
                for &j in grid.get(&near).into_iter().flatten() {
                    if i == j || joined.contains(&(i.min(j), i.max(j))) {
                        continue;
                    }
                    let ((r, u), (q, v)) = (round(i), round(j));
                    let gap = cells[j].rest.position - cells[i].rest.position;
                    let depth = r + q - axis_distance(gap, u, v);
                    if depth > 0.0 {
                        found.push((i, j, depth));
                    }
                }
            }
        }
        found.sort_by(|a, b| b.2.total_cmp(&a.2));
        found
    }

    #[test]
    fn loose_rod_falls_at_its_terminal_speed() {
        // Round rod of 2.4 cm, 10 cm long, lying across its fall.
        let (radius, half) = (0.012, 0.05);
        let area = broad_side(Vec3::new(radius, 0.0, half));
        let mass = 1000.0 * std::f64::consts::PI * radius * radius * 2.0 * half;
        let fall = |axis: Vec3| {
            let mut speed = 0.0;
            for _ in 0..20_000 {
                let drag = 0.5 * AIR * area * rod_drag(Vec3::Y * speed, axis);
                speed += (G - drag * speed * speed / mass) * 1e-3;
            }
            speed
        };
        let expected = (std::f64::consts::PI * radius * 1000.0 * G / (AIR * ROD)).sqrt();
        let level = fall(Vec3::X);
        eprintln!("terminal speed {level:.2} m/s, by hand {expected:.2} m/s");
        assert!((level - expected).abs() < 0.01 * expected);
        assert!((fall(Vec3::new(1.0, 1.0, 0.0).normalize()) / level - 2.0_f64.sqrt()).abs() < 0.01);
        assert!(fall(Vec3::Y) > 190.0);
    }

    #[test]
    #[ignore = "requires a GPU; several minutes"]
    fn storm_tree_stands_in_still_air() {
        let shape = crate::trees::big_tree_storm::SHAPE;
        let seed = std::env::var("TREE_SEED").map_or(shape.seed, |s| s.parse().unwrap());
        let shape = crate::trees::big_tree_model::TreeShape { seed, ..shape };
        let config = crate::trees::big_tree_storm::config();
        let mut sim = TreeSim::new(shape.grow(BEECH).unwrap(), config).unwrap();
        sim.settle(2.4, 0.8, &|_, _| Vec3::ZERO).unwrap();
        sim.stand(10.0).unwrap();
        eprintln!(
            "seed {seed} stands, fastest cell {:.4} m/s",
            sim.speeds()[0]
        );
    }

    /// The weight comes on over `TREE_RAMP` seconds and the tree then stands in still air. Tells
    /// every tear and how far the tops swing past their place at rest.
    #[test]
    #[ignore = "requires a GPU; a quarter of an hour"]
    fn storm_tree_takes_its_weight_slowly() {
        let shape = crate::trees::big_tree_storm::SHAPE;
        let number = |name: &str, or: f64| std::env::var(name).map_or(or, |s| s.parse().unwrap());
        let config = crate::trees::big_tree_storm::config();
        let mut sim = TreeSim::new(shape.grow(BEECH).unwrap(), config).unwrap();
        sim.ramp = number("TREE_RAMP", 6.0);
        let rest: Vec<f64> = sim
            .state
            .motions
            .iter()
            .map(|m| m.pose.position.y)
            .collect();
        let ends: Vec<usize> = sim
            .tree
            .strands
            .iter()
            .map(|s| *s.last().unwrap() as usize)
            .collect();
        let sag = |sim: &TreeSim| -> f64 {
            let each = ends
                .iter()
                .map(|&i| rest[i] - sim.state.motions[i].pose.position.y);
            each.sum::<f64>() / ends.len() as f64
        };
        let torn = |sim: &TreeSim| sim.state.damage.iter().filter(|d| **d >= 1.0).count();
        sim.settle(0.0, 1.0, &|_, _| Vec3::ZERO).unwrap();
        eprintln!(
            "weight on after {:.1} s: {} bonds torn, tops {:.1} mm down",
            sim.ramp,
            torn(&sim),
            1e3 * sag(&sim)
        );
        sim.update = 0.04;
        let mut path = vec![sag(&sim)];
        let seconds = number("TREE_CALM", 10.0);
        while sim.time < seconds {
            sim.step(0.04, &|_, _| Vec3::ZERO, &|_, _| Vec3::ZERO)
                .unwrap();
            path.push(sag(&sim));
            if path.len() % 25 == 0 {
                eprintln!(
                    "calm {:.2} s: {} bonds torn, tops {:.1} mm down, fastest cell {:.4} m/s",
                    sim.time,
                    torn(&sim),
                    1e3 * sag(&sim),
                    sim.speeds()[0]
                );
            }
        }
        let last = &path[path.len() - 75..];
        let place = last.iter().sum::<f64>() / last.len() as f64;
        let past = path.iter().fold(0.0, |a: f64, s| a.max(s - place)) / place;
        eprintln!(
            "swing past the place at rest: {:.2} % of the sag of {:.1} mm",
            100.0 * past,
            1e3 * place
        );
        assert!(past < 0.05, "not calm: {past}");
        assert_eq!(torn(&sim), 0);
    }

    /// Limbs whose axes come closer than their radii after they have parted.
    fn limbs(
        shape: &crate::trees::big_tree_model::TreeShape,
    ) -> Vec<(f64, f64, f64, f64, f64, Vec3)> {
        use crate::trees::big_tree_model::Station;
        // A cut parts the strands, which would then share no fork any more.
        let whole = crate::trees::big_tree_model::TreeShape {
            cut: None,
            ..*shape
        };
        let paths = whole.paths().1;
        let key = |s: &Station| [s.axis.x, s.axis.y, s.axis.z].map(f64::to_bits);
        let mut seen = HashSet::new();
        let mut nodes: Vec<(usize, Station)> = Vec::new();
        for (p, path) in paths.iter().enumerate() {
            for s in path {
                if seen.insert(key(s)) {
                    nodes.push((p, *s));
                }
            }
        }
        let mut found = Vec::new();
        for (a, (p, s)) in nodes.iter().enumerate() {
            for (q, t) in &nodes[..a] {
                let gap = s.axis.distance(t.axis);
                if gap > s.bundle + t.bundle || p == q {
                    continue;
                }
                let fork = paths[*p]
                    .iter()
                    .zip(&paths[*q])
                    .take_while(|(a, b)| key(a) == key(b))
                    .last()
                    .map_or(0.0, |(a, _)| a.age);
                let after = (s.age - fork).min(t.age - fork);
                if after > 1.6 * (s.bundle + t.bundle) + 0.15 {
                    found.push((s.bundle, t.bundle, gap, s.age - fork, t.age - fork, s.axis));
                }
            }
        }
        found.sort_by(|a, b| (b.0 + b.1 - b.2).total_cmp(&(a.0 + a.1 - a.2)));
        found
    }

    #[test]
    #[ignore]
    fn explore_seeds() {
        use crate::trees::tree_felling::SHAPE;
        std::thread::scope(|scope| {
            for (spread, side) in [
                (1.0, [0.26, 0.42]),
                (0.8, [0.26, 0.42]),
                (1.0, [0.34, 0.5]),
                (0.8, [0.34, 0.5]),
            ] {
                scope.spawn(move || {
                    let mut all: Vec<_> = (1..200)
                        .map(|seed| {
                            let shape = crate::trees::big_tree_model::TreeShape {
                                seed,
                                spread,
                                side,
                                ..SHAPE
                            };
                            let found = limbs(&shape);
                            (
                                found.len(),
                                found.first().map_or(0.0, |f| f.0 + f.1 - f.2),
                                seed,
                            )
                        })
                        .collect();
                    all.sort_by(|a, b| a.0.cmp(&b.0));
                    eprintln!("spread {spread} side {side:?}: {:.3?}", &all[..8]);
                });
            }
        });
    }

    #[test]
    fn no_limb_grows_through_another() {
        for shape in [
            crate::trees::big_tree_storm::SHAPE,
            crate::trees::trunk_snap::SHAPE,
            crate::trees::tree_felling::SHAPE,
        ] {
            let found = limbs(&shape);
            assert!(
                found.is_empty(),
                "{} crossings, first {:?}",
                found.len(),
                found[0]
            );
        }
    }

    #[test]
    fn no_twig_grows_through_other_wood() {
        for shape in [
            crate::trees::big_tree_storm::SHAPE,
            crate::trees::trunk_snap::SHAPE,
            crate::trees::tree_felling::SHAPE,
        ] {
            let tree = shape.grow(BEECH).unwrap();
            let pairs = crossings(&tree, false);
            let paths = shape.paths().1;
            let strand = |i: usize| tree.strands.iter().position(|s| s.contains(&(i as u64)));
            let nearest = |s: usize, p: Vec3| {
                let far = |t: &&crate::trees::big_tree_model::Station| t.point.distance(p);
                *paths[s]
                    .iter()
                    .min_by(|a, b| far(a).total_cmp(&far(b)))
                    .unwrap()
            };
            for &(i, j, depth) in pairs.iter().take(20) {
                let at = |i: usize| tree.model.fibers()[i].rest.position;
                let (a, b) = (strand(i).unwrap(), strand(j).unwrap());
                let (s, t) = (nearest(a, at(i)), nearest(b, at(j)));
                let same = |s: &&crate::trees::big_tree_model::Station| {
                    paths[b].iter().any(|t| t.axis.distance(s.axis) < 1e-9)
                };
                let fork = paths[a].iter().rev().find(same).map_or(0.0, |s| s.age);
                eprintln!(
                    "{i} {:.2} {j} {:.2}: {depth:.4} m, {:.3} and {:.3} m after their fork, bundles {:.4} {:.4}, tips after {:.3} {:.3}",
                    at(i),
                    at(j),
                    s.age - fork,
                    t.age - fork,
                    s.bundle,
                    t.bundle,
                    paths[a].last().unwrap().age - fork,
                    paths[b].last().unwrap().age - fork,
                );
            }
            assert!(pairs.is_empty(), "{} crossings", pairs.len());
        }
    }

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
