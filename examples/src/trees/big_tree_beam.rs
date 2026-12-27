//! A grown tree as a network of beams that bend, twist and shear, for comparison with the strands.

use super::big_tree_model::{Station, TreeShape};
use molla_math::Vec3;
use molla_solvers::strands::Grain;
use std::collections::HashMap;
use std::f64::consts::TAU;

/// Beam from the parent node to this one, with the wood of all strands in it.
struct Node {
    parent: usize,
    at: Vec3,
    area: f64,
    mass: f64,
    /// Stiffness in bending as a multiple of what beam theory gives.
    stiff: f64,
}

/// Place on a branch, how thick it is (m), and the wind at 10 m height (m/s) that brings it to the
/// bending strength of the wood.
#[cfg(test)]
pub struct Section {
    pub wind: f64,
    pub thickness: f64,
    /// Mass that hangs on it (kg).
    pub mass: f64,
    pub at: Vec3,
    /// Stress in calm air (Pa).
    pub calm: f64,
}

pub struct BeamTree {
    /// Parents come before their children; the first node is the root.
    nodes: Vec<Node>,
    grain: Grain,
    /// Turning stiffness of the root plate (N m/rad), infinite for a clamped foot.
    pub root: f64,
}

impl BeamTree {
    pub fn new(shape: &TreeShape, grain: Grain) -> Self {
        let (_, paths) = shape.paths();
        let burden = shape.burden_per_length(&paths);
        let key = |s: &Station| [s.axis.x, s.axis.y, s.axis.z].map(f64::to_bits);
        let mut index: HashMap<[u64; 3], usize> = HashMap::new();
        let mut nodes: Vec<Node> = Vec::new();
        for path in &paths {
            let mut parent = 0;
            for (k, s) in path.iter().enumerate() {
                let i = *index.entry(key(s)).or_insert_with(|| {
                    nodes.push(Node {
                        parent,
                        at: s.axis,
                        area: 0.0,
                        mass: 0.0,
                        stiff: 1.0,
                    });
                    nodes.len() - 1
                });
                let area = 1.5 * 3.0_f64.sqrt() * s.radius * s.radius;
                nodes[i].area += area;
                if k > 0 {
                    let line = grain.density * area + burden * shape.line(s);
                    nodes[i].mass += line * path[k - 1].point.distance(s.point);
                }
                parent = i;
            }
        }
        Self {
            nodes,
            grain,
            root: f64::INFINITY,
        }
    }

    /// Weaken the bending of all branches of at most `strands` strands of the given area.
    #[cfg(test)]
    pub fn soften(&mut self, strands: f64, area: f64, stiff: f64) {
        let thin = |n: &&mut Node| n.area < (strands + 0.5) * area;
        self.nodes
            .iter_mut()
            .filter(thin)
            .for_each(|n| n.stiff = stiff);
    }

    #[cfg(test)]
    pub fn mass(&self) -> f64 {
        self.nodes.iter().map(|n| n.mass).sum()
    }

    /// Node nearest to a point.
    pub fn nearest(&self, point: Vec3) -> usize {
        let far = |i: &usize| self.nodes[*i].at.distance_squared(point);
        let all = 0..self.nodes.len();
        all.min_by(|a, b| far(a).total_cmp(&far(b))).unwrap_or(0)
    }

    fn step(&self, i: usize) -> Vec3 {
        self.nodes[i].at - self.nodes[self.nodes[i].parent].at
    }

    /// Every branch section in a steady wind. `crown` is the area that all leaves together turn to it
    /// (m^2).
    #[cfg(test)]
    pub fn ratings(&self, crown: f64) -> Vec<Section> {
        use super::big_tree_foliage::streamlined;
        use super::big_tree_sim::G;
        let n = self.nodes.len();
        let length = |i: usize| self.step(i).length();
        let leafy = |i: usize| {
            (self.nodes[i].mass - self.grain.density * self.nodes[i].area * length(i)).max(0.0)
        };
        let leaves: f64 = (1..n).map(leafy).sum();
        let mut sums = vec![(0.0, [Vec3::ZERO; 2], [Vec3::ZERO; 2]); n];
        for i in (1..n).rev() {
            let node = &self.nodes[i];
            let speed = (node.at.y.max(0.3) / 10.0).powf(0.2);
            let area = crown * leafy(i) / leaves;
            let own = [
                Vec3::NEG_Y * (G * node.mass),
                Vec3::X * (0.5 * 1.2 * area * speed * speed),
            ];
            sums[i].0 += node.mass;
            let arm = self.step(i);
            for (k, own) in own.into_iter().enumerate() {
                sums[i].1[k] += own;
                let (force, moment) = (sums[i].1[k], sums[i].2[k]);
                sums[node.parent].1[k] += force;
                sums[node.parent].2[k] += moment + arm.cross(force);
            }
            let mass = sums[i].0;
            sums[node.parent].0 += mass;
        }
        let stress = |i: usize, wind: f64| {
            let along = self.step(i).normalize_or_zero();
            let [weight, drag] = sums[i].2;
            let moment = weight + drag * (streamlined(wind) * wind * wind);
            let radius = (2.0 * self.nodes[i].area / TAU).sqrt();
            let bend = moment - along * moment.dot(along);
            4.0 * bend.length() / (self.nodes[i].area * radius)
        };
        let rating = |i: usize| {
            (1..200)
                .map(f64::from)
                .find(|&u| stress(i, u) >= self.grain.rupture)
        };
        (1..n)
            .map(|i| Section {
                wind: rating(i).unwrap_or(f64::INFINITY),
                thickness: 2.0 * (2.0 * self.nodes[i].area / TAU).sqrt(),
                at: self.nodes[i].at,
                mass: sums[i].0,
                calm: stress(i, 0.0),
            })
            .collect()
    }

    /// Displacements under given accelerations of all nodes, as in a field of gravity.
    pub fn bend(&self, field: &[Vec3]) -> Vec<Vec3> {
        let n = self.nodes.len();
        let mut force: Vec<Vec3> = (0..n).map(|i| field[i] * self.nodes[i].mass).collect();
        let mut moment = vec![Vec3::ZERO; n];
        for i in (1..n).rev() {
            let (parent, arm) = (self.nodes[i].parent, self.step(i));
            let (f, m) = (force[i], moment[i]);
            force[parent] += f;
            moment[parent] += m + arm.cross(f);
        }
        let mut shift = vec![Vec3::ZERO; n];
        let mut turn = vec![Vec3::ZERO; n];
        turn[0] = moment[0] / self.root;
        for i in 1..n {
            let (node, step) = (&self.nodes[i], self.step(i));
            let (length, along) = (step.length(), step.normalize_or_zero());
            let inertia = node.area * node.area / (2.0 * TAU);
            let middle = moment[i] + (0.5 * step).cross(force[i]);
            let twist = along * middle.dot(along);
            let bent = ((middle - twist) / (node.stiff * self.grain.young * inertia)
                + twist / (2.0 * self.grain.shear * inertia))
                * length;
            let across = force[i] - along * force[i].dot(along);
            let sheared = across * (length / (0.9 * self.grain.shear * node.area));
            let before = turn[node.parent];
            turn[i] = before + bent;
            shift[i] = shift[node.parent] + (before + 0.5 * bent).cross(step) + sheared;
        }
        shift
    }

    /// Slowest swing: frequency (Hz) and shape.
    pub fn slowest(&self) -> (f64, Vec<Vec3>) {
        let mut shape: Vec<Vec3> = self.nodes.iter().map(|n| Vec3::X * n.at.y).collect();
        let mut square = 0.0;
        for _ in 0..200 {
            let next = self.bend(&shape);
            let (mut work, mut inertia) = (0.0, 0.0);
            for (n, (old, new)) in self.nodes.iter().zip(shape.iter().zip(&next)) {
                work += n.mass * old.dot(*new);
                inertia += n.mass * new.length_squared();
            }
            square = work / inertia;
            let scale = 1.0 / inertia.sqrt();
            shape = next.into_iter().map(|v| v * scale).collect();
        }
        (square.sqrt() / TAU, shape)
    }
}

#[cfg(test)]
mod tests {
    use super::super::big_tree_model::BEECH;
    use super::*;

    /// Straight round pole of constant width.
    fn pole(length: f64, radius: f64, grain: Grain) -> BeamTree {
        let count = 200;
        let area = 0.5 * TAU * radius * radius;
        let piece = length / count as f64;
        let nodes = (0..=count).map(|i| Node {
            parent: i.max(1) - 1,
            at: Vec3::Y * (piece * i as f64),
            area,
            mass: grain.density * area * piece * if i % count == 0 { 0.5 } else { 1.0 },
            stiff: 1.0,
        });
        BeamTree {
            nodes: nodes.collect(),
            grain,
            root: f64::INFINITY,
        }
    }

    #[test]
    fn slender_pole_swings_at_the_textbook_frequency() {
        let (length, radius) = (10.0, 0.05);
        let (sway, _) = pole(length, radius, BEECH).slowest();
        let speed = (BEECH.young / BEECH.density).sqrt();
        let exact = 1.875_104_f64.powi(2) * 0.5 * radius * speed / (TAU * length * length);
        assert!((sway / exact - 1.0).abs() < 2e-3, "{sway} {exact}");
    }

    #[test]
    fn soft_root_plate_swings_the_pole_like_a_stiff_rod() {
        let (length, radius) = (10.0, 0.3);
        let mut tree = pole(length, radius, BEECH);
        tree.root = 1e4;
        let inertia = tree.mass() * length * length / 3.0;
        let exact = (tree.root / inertia).sqrt() / TAU;
        let sway = tree.slowest().0;
        assert!((sway / exact - 1.0).abs() < 5e-3, "{sway} {exact}");
    }
}
