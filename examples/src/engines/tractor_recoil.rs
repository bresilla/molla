//! How fast wood springs back where a tree tears, against the wood that it was part of.
use crate::trees::big_tree_sim::TreeSim;
use molla_math::Vec3;
use std::collections::HashMap;

/// Time after a tear in which its two cells are watched (s).
const WATCH: f64 = 5.0e-3;
/// Reach of the wood around a cell in the standing tree (m), and the cells of it that must still
/// hang on others to compare with.
const NEAR: f64 = 0.3;
const FEWEST: usize = 5;

#[derive(Default)]
pub struct Recoil {
    /// Bonds that every cell still has, and the bonds seen torn so far.
    left: Vec<u32>,
    torn: Vec<bool>,
    slots: HashMap<[i64; 3], Vec<usize>>,
    /// Cells at a tear and the time until which they are watched (s).
    watched: Vec<(usize, f64)>,
    /// Cells at tears that were compared, and those with too little wood left around them.
    pub compared: usize,
    pub alone: usize,
    /// Fastest against the wood around it (m/s), and what and when it was.
    pub fastest: f64,
    pub what: String,
}

fn slot(p: Vec3) -> [i64; 3] {
    p.to_array().map(|x| (x / NEAR).floor() as i64)
}

impl Recoil {
    pub fn new(sim: &TreeSim) -> Self {
        let mut new = Self {
            left: vec![0; sim.tree.model.fibers().len()],
            torn: sim.state.damage.iter().map(|&d| d >= 1.0).collect(),
            ..Self::default()
        };
        for (bond, &torn) in sim.tree.model.bonds().iter().zip(&new.torn) {
            for id in bond.fibers {
                new.left[id as usize] += u32::from(!torn);
            }
        }
        for (i, cell) in sim.tree.model.fibers().iter().enumerate() {
            let near = new.slots.entry(slot(cell.rest.position)).or_default();
            near.push(i);
        }
        new
    }

    /// Mean velocity of the wood around a cell of the standing tree that still hangs on other wood.
    fn around(&self, sim: &TreeSim, cell: usize) -> Option<Vec3> {
        let cells = sim.tree.model.fibers();
        let at = cells[cell].rest.position;
        let [x, y, z] = slot(at);
        let (mut count, mut mass, mut push) = (0, 0.0, Vec3::ZERO);
        for k in 0..27 {
            let near = [x + k % 3 - 1, y + k / 3 % 3 - 1, z + k / 9 - 1];
            for &i in self.slots.get(&near).into_iter().flatten() {
                let c = &cells[i];
                if i != cell && self.left[i] > 0 && c.rest.position.distance(at) < NEAR {
                    count += 1;
                    mass += c.mass.mass;
                    push += sim.state.motions[i].linear_velocity * c.mass.mass;
                }
            }
        }
        (count >= FEWEST).then(|| push / mass)
    }

    /// Look at the tears of the step that ended at `time`.
    pub fn step(&mut self, sim: &TreeSim, time: f64) {
        let mut new = Vec::new();
        for (i, bond) in sim.tree.model.bonds().iter().enumerate() {
            if self.torn[i] || sim.state.damage[i] < 1.0 {
                continue;
            }
            self.torn[i] = true;
            for id in bond.fibers.map(|id| id as usize) {
                self.left[id] -= 1;
                if i < sim.tree.end_bonds {
                    new.push(id);
                }
            }
        }
        for i in new {
            match self.around(sim, i) {
                Some(_) => self.compared += 1,
                None => self.alone += 1,
            }
            self.watched.push((i, time + WATCH));
        }
        self.watched.retain(|w| w.1 >= time);
        for &(i, _) in &self.watched {
            let Some(mean) = self.around(sim, i) else {
                continue;
            };
            let motion = &sim.state.motions[i];
            let speed = (motion.linear_velocity - mean).length();
            if speed > self.fastest {
                self.fastest = speed;
                self.what = format!(
                    "cell {i} of {:.4} kg in a branch of {:.3} m radius, {} bonds left, {:.1} m/s in all, at {:.2?}, {time:.4} s",
                    sim.tree.model.fibers()[i].mass.mass,
                    sim.tree.seats[i].radius,
                    self.left[i],
                    motion.linear_velocity.length(),
                    motion.pose.position.to_array(),
                );
            }
        }
    }
}
