//! Large strand trees drawn cell by cell: one colour outside, another in the breaks.
use super::big_tree_model::{BigTree, Dice};
use crate::harness::look::{Canvas, palette};
use crate::render::draw::{Surface, Triangle};
use eframe::egui::Color32;
use molla_geometry::convex_cut::RigidCellMotion;
use molla_math::Vec3;
use std::collections::HashSet;
use std::f64::consts::TAU;

const OUTSIDE: Color32 = palette::CORAL;
const LEAF: Color32 = palette::LIME;
/// Fibres stretched close to their strength.
const PULLED: Color32 = palette::VIOLET;

/// Bonds and faces of a tree by cell.
pub struct TreeSkin {
    /// Bonds on each of the six sides of a cell, and those at its lower and upper end.
    sides: Vec<[Vec<u32>; 6]>,
    ends: Vec<[Option<u32>; 2]>,
    /// Cells below and above on the same strand.
    along: Vec<[Option<u32>; 2]>,
    /// Sides that no neighbour covers at rest.
    bark: Vec<[bool; 6]>,
    /// Sides whose neighbour stands off a little, so that they can be seen through the gap.
    seam: Vec<[bool; 6]>,
    /// Bonds cut by a saw, which leaves flat ends.
    pub sawn: HashSet<u32>,
}

/// Colour of torn wood, a little lighter or darker from strand to strand.
fn wood(strand: usize) -> Color32 {
    let shade = 0.5 * Dice::new(strand as u64).roll();
    palette::mix(palette::AMBER, Color32::from_rgb(255, 214, 70), shade)
}

impl TreeSkin {
    pub fn new(tree: &BigTree) -> Self {
        let cells = tree.model.fibers();
        let mut sides = vec![[const { Vec::new() }; 6]; cells.len()];
        let mut ends = vec![[None; 2]; cells.len()];
        let mut along = vec![[None; 2]; cells.len()];
        let mut covered = vec![[0.0; 6]; cells.len()];
        let mut tight = vec![[0.0; 6]; cells.len()];
        for (i, bond) in tree.model.bonds().iter().enumerate() {
            let [a, b] = bond.fibers.map(|id| id as usize);
            if i < tree.end_bonds {
                (ends[a][1], ends[b][0]) = (Some(i as u32), Some(i as u32));
                (along[a][1], along[b][0]) = (Some(b as u32), Some(a as u32));
                continue;
            }
            for (cell, other) in [(a, b), (b, a)] {
                let pose = cells[cell].rest;
                let half = cells[cell].shape.vertices()[6].z;
                let reach = cells[other].shape.vertices()[6].z;
                let gap = pose.inverse_transform_point(cells[other].rest.position);
                let overlap =
                    ((gap.z + reach).min(half) - (gap.z - reach).max(-half)) / (2.0 * half);
                let turn = gap.y.atan2(gap.x).rem_euclid(TAU) / TAU * 6.0;
                let side = (turn as usize).min(5);
                let width = |c: usize| {
                    let v = cells[c].shape.vertices();
                    0.5 * 0.75_f64.sqrt() * (v[0].truncate().length() + v[6].truncate().length())
                };
                let axis = pose.rotation.conjugate() * (cells[other].rest.rotation * Vec3::Z);
                let across = gap - axis * (gap.z / axis.z);
                let touching = across.length() < 1.03 * (width(cell) + width(other));
                if touching && (0.2..0.8).contains(&turn.fract()) {
                    tight[cell][side] += overlap;
                }
                sides[cell][side].push(i as u32);
                covered[cell][side] += overlap;
                // A neighbour near an edge also hides the side beyond it.
                let within = turn.fract();
                for (next, near) in [(side + 5, within < 0.22), (side + 1, within > 0.78)] {
                    if near {
                        sides[cell][next % 6].push(i as u32);
                        covered[cell][next % 6] += 0.6 * overlap;
                    }
                }
            }
        }
        Self {
            sides,
            ends,
            along,
            bark: covered
                .iter()
                .map(|c| c.map(|share| share < 0.45))
                .collect(),
            seam: tight.iter().map(|t| t.map(|share| share < 0.9)).collect(),
            sawn: HashSet::new(),
        }
    }

    /// Draw the wood of the cells in the pose `motions`, with the damage of every bond and, if given,
    /// how hard each cell is pulled as a fraction of its strength.
    pub fn wood(
        &self,
        tree: &BigTree,
        motions: &[RigidCellMotion],
        damage: &[f64],
        pull: Option<&[f64]>,
        canvas: &mut Canvas,
    ) {
        let cells = tree.model.fibers();
        let torn = |bond: u32| damage[bond as usize] >= 1.0;
        for (strand, ids) in tree.strands.iter().enumerate() {
            let pale = wood(strand);
            for &id in ids {
                let i = id as usize;
                let open: [bool; 6] = std::array::from_fn(|k| {
                    self.bark[i][k] || self.seam[i][k] || self.sides[i][k].iter().any(|&b| torn(b))
                });
                let broken = self.ends[i].map(|bond| bond.is_none_or(torn));
                if !open.contains(&true) && broken == [false; 2] {
                    continue;
                }
                let (pose, seat) = (motions[i].pose, tree.seats[i]);
                let shape = cells[i].shape.vertices();
                let mut corner: [Vec3; 12] = std::array::from_fn(|k| {
                    pose.transform_point((shape[k].truncate() * 1.04).extend(shape[k].z))
                });
                for (end, step) in [(0, 6), (1, 0)] {
                    if let Some(other) = self.along[i][end].filter(|_| !broken[end]) {
                        let other = other as usize;
                        let across = cells[other].shape.vertices();
                        let wide = |v: Vec3| (v.truncate() * 1.04).extend(v.z);
                        for k in 0..6 {
                            let at = motions[other].pose.transform_point(wide(across[k + step]));
                            let own = &mut corner[k + 6 * end];
                            *own = own.lerp(at, 0.5);
                        }
                    }
                }
                let own = pose.rotation * seat.outward;
                let outward = [0, 1].map(|end| {
                    let next = self.along[i][end].filter(|_| !broken[end]);
                    let turned = next.map_or(own, |other| {
                        let other = other as usize;
                        motions[other].pose.rotation * tree.seats[other].outward
                    });
                    (own + turned).normalize_or(own)
                });
                // A lone strand is thin enough for three broad sides.
                let wide = if seat.outward == Vec3::ZERO { 2 } else { 1 };
                for k in (0..6).step_by(wide).filter(|&k| open[k]) {
                    let next = (k + wide) % 6;
                    let ids = [k, next, next + 6, k + 6];
                    let ring = ids.map(|v| shape[v].with_z(0.0).normalize_or_zero());
                    let bark = self.bark[i][k] || !self.sides[i][k].iter().any(|&b| torn(b));
                    let normals: [Vec3; 4] = std::array::from_fn(|c| {
                        let (r, outward) = (ring[c], outward[usize::from(c > 1)]);
                        let own = pose.rotation * r;
                        if seat.outward == Vec3::ZERO {
                            own
                        } else {
                            let flat = pose.rotation * (ring[0] + ring[1]).normalize();
                            (flat * 0.45 + outward * f64::from(u8::from(bark))).normalize_or(flat)
                        }
                    });
                    let strain = pull.map_or(0.0, |p| ((p[i] - 0.1) / 0.8).clamp(0.0, 1.0));
                    let color = if bark {
                        palette::mix(OUTSIDE, PULLED, strain)
                    } else {
                        pale
                    };
                    for t in [[0, 1, 2], [0, 2, 3]] {
                        canvas.triangles.push(Triangle {
                            p: t.map(|v| corner[ids[v]]),
                            color,
                            material: 0.0,
                            surface: Some(Surface {
                                normals: t.map(|v| normals[v]),
                                uv: [[0.0; 2]; 3],
                            }),
                        });
                    }
                }
                for end in 0..2 {
                    if broken[end] {
                        let rough = self.ends[i][end].is_some_and(|b| !self.sawn.contains(&b));
                        self.splinter(i, end, &corner, pale, rough, canvas);
                    }
                }
            }
        }
    }

    /// Torn end of a cell drawn out into a few sharp slivers, or the flat end of a twig.
    fn splinter(
        &self,
        cell: usize,
        end: usize,
        corner: &[Vec3; 12],
        color: Color32,
        torn: bool,
        canvas: &mut Canvas,
    ) {
        let ring: [Vec3; 6] = std::array::from_fn(|k| corner[k + 6 * end]);
        let back: [Vec3; 6] = std::array::from_fn(|k| corner[k + 6 * (1 - end)]);
        let middle = ring.iter().sum::<Vec3>() / 6.0;
        let axis = middle - back.iter().sum::<Vec3>() / 6.0;
        let forward = axis.normalize_or(Vec3::Y);
        let width = ring[0].distance(middle);
        let mut push = |p: [Vec3; 3]| {
            let p = if end == 1 { p } else { [p[0], p[2], p[1]] };
            canvas.triangles.push(Triangle {
                p,
                color,
                material: 0.0,
                surface: None,
            });
        };
        if !torn {
            for k in 0..6 {
                push([middle, ring[k], ring[(k + 1) % 6]]);
            }
            return;
        }
        let mut dice = Dice::new((2 * cell + end) as u64);
        for k in 0..3 {
            let foot = [
                ring[2 * k],
                ring[(2 * k + 1) % 6],
                ring[(2 * k + 2) % 6],
                middle,
            ];
            let along = width * dice.within(1.0, 3.0) + axis.length() * 1.1 * dice.roll().powi(3);
            let shift = dice.within(0.15, 0.85);
            let mut tip = foot[1].lerp(middle, shift) + forward * along;
            tip.y = tip.y.max(0.002);
            for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
                push([foot[a], foot[b], tip]);
            }
        }
    }

    /// Draw the shoots and leaves of the cells for which `keep` holds.
    pub fn foliage(
        &self,
        tree: &BigTree,
        motions: &[RigidCellMotion],
        keep: &dyn Fn(usize) -> bool,
        canvas: &mut Canvas,
    ) {
        let above = |p: Vec3, least: f64| p.with_y(p.y.max(least));
        for shoot in &tree.shoots {
            let pose = motions[shoot.cell].pose;
            let [a, b] = shoot.ends.map(|p| above(pose.transform_point(p), 0.004));
            let forward = (b - a).normalize_or(Vec3::Y);
            let u = forward.any_orthonormal_vector();
            let v = forward.cross(u);
            let ring = |at: Vec3, r: f64| {
                [0.0, TAU / 3.0, 2.0 * TAU / 3.0].map(|t| at + (u * t.cos() + v * t.sin()) * r)
            };
            let (low, high) = (ring(a, 0.004), ring(b, 0.0015));
            for k in 0..3 {
                let n = (k + 1) % 3;
                for p in [[low[k], low[n], high[n]], [low[k], high[n], high[k]]] {
                    canvas.triangles.push(Triangle {
                        p,
                        color: OUTSIDE,
                        material: 0.0,
                        surface: None,
                    });
                }
            }
        }
        for (i, leaf) in tree.leaves.iter().enumerate() {
            if !keep(i) {
                continue;
            }
            let pose = motions[leaf.cell].pose;
            let centre = pose.transform_point(leaf.centre);
            let mut direction = pose.rotation * leaf.direction;
            let mut normal = pose.rotation * leaf.normal;
            let low = 1.0 - (centre.y / (0.5 * leaf.length)).clamp(0.0, 1.0);
            if low > 0.0 {
                direction = direction
                    .with_y(direction.y * (1.0 - low))
                    .normalize_or(Vec3::X);
                let up = if normal.y < 0.0 { -Vec3::Y } else { Vec3::Y };
                normal = normal.lerp(up, low);
                normal = (normal - direction * normal.dot(direction)).normalize_or(Vec3::Y);
            }
            self.leaf(tree, i, [above(centre, 0.012), direction, normal], canvas);
        }
    }

    /// Draw one leaf with its centre, direction and upper normal.
    pub fn leaf(
        &self,
        tree: &BigTree,
        index: usize,
        [centre, direction, normal]: [Vec3; 3],
        canvas: &mut Canvas,
    ) {
        let half = direction * (0.5 * tree.leaves[index].length);
        let side = direction.cross(normal) * (0.3 * tree.leaves[index].length);
        let rim = [centre - half, centre + side, centre + half, centre - side];
        for ids in [[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]] {
            canvas.triangles.push(Triangle {
                p: ids.map(|k| rim[k]),
                color: LEAF,
                material: 0.0,
                surface: None,
            });
        }
    }

    /// Share of the six sides of a cell that lie open to the air at rest.
    pub fn bare_share(&self, cell: usize) -> f64 {
        self.bark[cell].iter().filter(|&&b| b).count() as f64 / 6.0
    }
}
