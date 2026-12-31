//! A tree at rest under its weight, solved without steps in time: how hard every bond is loaded.
use super::big_tree_beam::BeamTree;
use super::big_tree_foliage::{Foliage, streamlined};
use super::big_tree_model::{BEECH, BigTree, TreeShape};
use super::big_tree_sim::G;
use super::big_tree_storm::SHAPE;
use molla_geometry::convex_cut::RigidCellMotion;
use molla_math::Vec3;
use molla_solvers::strands::{Fiber, Grain};

/// Load on a bond as shares of its strength.
#[derive(Clone, Copy, Debug)]
struct Use {
    bond: usize,
    pull: f64,
    bending: f64,
    shear: f64,
    all: f64,
}

struct Spring {
    cells: [usize; 2],
    frame: molla_math::Quat,
    arms: [Vec3; 2],
    gap: Vec3,
    stiff: [Vec3; 2],
}

impl Spring {
    /// Stretch and turn of the bond in the frame of its first cell.
    fn strain(&self, x: &[Vec3]) -> [Vec3; 2] {
        let [a, b] = self.cells;
        let back = self.frame.conjugate();
        let shift = x[2 * b] + x[2 * b + 1].cross(self.arms[1])
            - x[2 * a]
            - x[2 * a + 1].cross(self.arms[0] + self.gap);
        [back * shift, back * (x[2 * b + 1] - x[2 * a + 1])]
    }

    fn pull(&self, x: &[Vec3], out: &mut [Vec3]) {
        let [a, b] = self.cells;
        let [shift, turn] = self.strain(x);
        let force = self.frame * (self.stiff[0] * shift);
        let moment = self.frame * (self.stiff[1] * turn);
        out[2 * a] -= force;
        out[2 * a + 1] -= (self.arms[0] + self.gap).cross(force) + moment;
        out[2 * b] += force;
        out[2 * b + 1] += self.arms[1].cross(force) + moment;
    }
}

/// A tree whose cells move only a little.
struct Rest<'a> {
    /// Largest share of the first energy norm that may be left over.
    left: f64,
    tree: &'a BigTree,
    springs: Vec<Spring>,
    held: Vec<bool>,
    scale: Vec<f64>,
}

impl<'a> Rest<'a> {
    fn new(tree: &'a BigTree) -> Self {
        let cells = tree.model.fibers();
        let centre =
            |i: usize| cells[i].rest.position + cells[i].rest.rotation * cells[i].mass.local_com;
        let springs: Vec<Spring> = tree
            .model
            .bonds()
            .iter()
            .map(|bond| {
                let ids = bond.fibers.map(|id| id as usize);
                let arm = |k: usize| {
                    cells[ids[k]].rest.rotation * (bond.anchors[k] - cells[ids[k]].mass.local_com)
                };
                let arms = [arm(0), arm(1)];
                Spring {
                    cells: ids,
                    frame: cells[ids[0]].rest.rotation,
                    arms,
                    gap: centre(ids[1]) + arms[1] - centre(ids[0]) - arms[0],
                    stiff: [
                        bond.material.translation.recip(),
                        bond.material.rotation.recip(),
                    ],
                }
            })
            .collect();
        let n = 2 * cells.len();
        let held: Vec<bool> = (0..n).map(|k| cells[k / 2].pin.is_some()).collect();
        let mut scale = vec![0.0; n];
        for s in &springs {
            for (k, i) in s.cells.into_iter().enumerate() {
                let arm = s.arms[k].length() + s.gap.length();
                scale[2 * i] += s.stiff[0].max_element();
                scale[2 * i + 1] += s.stiff[1].max_element() + s.stiff[0].max_element() * arm * arm;
            }
        }
        Self {
            left: 1e-7,
            tree,
            springs,
            held,
            scale,
        }
    }

    /// Displacements and turns of the cells under forces at their centres.
    fn bent(&self, force: &dyn Fn(usize) -> Vec3) -> Vec<Vec3> {
        let Self {
            springs,
            held,
            scale,
            ..
        } = self;
        let n = held.len();
        // The bonds are shared out among a few threads, each with its own sums.
        let apply = |x: &[Vec3]| {
            let parts: Vec<Vec<Vec3>> = std::thread::scope(|scope| {
                let share = springs.len().div_ceil(if n > 20_000 { 4 } else { 1 });
                let runs: Vec<_> = springs
                    .chunks(share)
                    .map(|some| {
                        scope.spawn(move || {
                            let mut out = vec![Vec3::ZERO; n];
                            some.iter().for_each(|s| s.pull(x, &mut out));
                            out
                        })
                    })
                    .collect();
                runs.into_iter().map(|r| r.join().unwrap()).collect()
            });
            let sum = |k: usize| parts.iter().map(|p| p[k]).sum::<Vec3>();
            (0..n)
                .map(|k| if held[k] { Vec3::ZERO } else { sum(k) })
                .collect::<Vec<_>>()
        };
        let dot = |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).map(|(a, b)| a.dot(*b)).sum::<f64>();
        let mut x = vec![Vec3::ZERO; n];
        let mut left: Vec<Vec3> = (0..n)
            .map(|k| {
                if held[k] || k % 2 == 1 {
                    Vec3::ZERO
                } else {
                    force(k / 2)
                }
            })
            .collect();
        let eased =
            |r: &[Vec3]| -> Vec<Vec3> { r.iter().zip(scale).map(|(r, s)| *r / *s).collect() };
        let mut z = eased(&left);
        let mut way = z.clone();
        let mut size = dot(&left, &z);
        let first = size;
        let mut rounds = 0;
        while size > self.left * self.left * first && rounds < 150_000 {
            let load = apply(&way);
            let step = size / dot(&way, &load);
            for k in 0..n {
                x[k] += way[k] * step;
                left[k] -= load[k] * step;
            }
            z = eased(&left);
            let next = dot(&left, &z);
            let keep = next / size;
            size = next;
            for k in 0..n {
                way[k] = z[k] + way[k] * keep;
            }
            rounds += 1;
        }
        x
    }

    /// How hard every bond is used at these displacements.
    fn uses(&self, x: &[Vec3]) -> Vec<Use> {
        let Self {
            tree,
            springs,
            held,
            ..
        } = self;
        let cells = tree.model.fibers();
        // Stretched strands lie still against each other, though the rigid cells slide.
        let mut stretch = vec![[0.0; 2]; cells.len()];
        for (b, s) in tree.model.bonds().iter().zip(springs).take(tree.end_bonds) {
            let strain = s.strain(x)[0].z / (b.anchors[0].z - b.anchors[1].z);
            for i in s.cells {
                stretch[i] = [stretch[i][0] + strain, stretch[i][1] + 1.0];
            }
        }
        let stretch = |i: usize| {
            let own = if held[2 * i] { 0.0 } else { stretch[i][0] };
            own / stretch[i][1].max(1.0)
        };
        tree.model
            .bonds()
            .iter()
            .zip(springs)
            .enumerate()
            .map(|(bond, (b, s))| {
                let strength = b.strength.unwrap();
                let along = strength.normal;
                let [shift, turn] = s.strain(x);
                let [a, c] = s.cells;
                let slide = if bond < tree.end_bonds {
                    0.0
                } else {
                    stretch(a) * b.anchors[0].z - stretch(c) * b.anchors[1].z
                };
                let (force, moment) = (s.stiff[0] * shift, s.stiff[1] * turn);
                let across = force - along * force.dot(along);
                let true_shear = across - Vec3::Z * (s.stiff[0].z * slide);
                let (pull, spin) = (force.dot(along), moment.dot(along));
                let limit = if pull > 0.0 {
                    strength.tension
                } else {
                    f64::INFINITY
                };
                let pull = pull.abs() / limit;
                let bending = (moment - along * moment.dot(along)).length() / strength.bending;
                let shear = true_shear.length() / strength.shear;
                let twist = spin.abs() / strength.twist;
                Use {
                    bond,
                    pull,
                    bending,
                    shear,
                    all: (pull + bending).hypot(shear + twist),
                }
            })
            .collect()
    }
}

/// Distance of every cell from the nearest fork along its strand, in radii of the thinner bundle there.
fn from_forks(shape: &TreeShape, tree: &BigTree) -> Vec<f64> {
    let paths = shape.paths().1;
    let mut away = vec![f64::INFINITY; tree.model.fibers().len()];
    for (path, ids) in paths.iter().zip(&tree.strands) {
        let forks: Vec<(f64, f64)> = path
            .windows(2)
            .filter(|p| p[1].count < p[0].count)
            .map(|p| (p[0].age, p[1].bundle))
            .collect();
        for &id in ids {
            let at = tree.model.fibers()[id as usize].rest.position;
            let far = |s: &&super::big_tree_model::Station| s.point.distance(at);
            let age = path
                .iter()
                .min_by(|a, b| far(a).total_cmp(&far(b)))
                .unwrap()
                .age;
            away[id as usize] = forks
                .iter()
                .map(|(fork, radius)| (age - fork).abs() / radius)
                .fold(f64::INFINITY, f64::min);
        }
    }
    away
}

/// What one limb shows: hardest used bond within four radii of a fork, and elsewhere, at rest; and
/// the wind that brings it to its first tear and to its twentieth, and where the first one is.
struct Found {
    fork: f64,
    other: f64,
    winds: [f64; 2],
}

fn limb(seed: u64, scatter: f64, line: f64, change: &dyn Fn(&mut TreeShape)) -> Found {
    let mut shape = TreeShape {
        strands: 24,
        bole: 0.4,
        flare: [0.0, 1.0],
        taper: 0.0,
        crown: SHAPE.crown * (24.0 / SHAPE.strands as f64).cbrt(),
        lean: 0.9,
        seed,
        ..SHAPE
    };
    change(&mut shape);
    shape.burden = line * shape.burden / shape.burden_per_length(&shape.paths().1);
    let tree = shape.grow(Grain { scatter, ..BEECH }).unwrap();
    let away = from_forks(&shape, &tree);
    let cells = tree.model.fibers();
    let rest = Rest::new(&tree);
    let sag = rest.bent(&|i| Vec3::NEG_Y * (G * cells[i].mass.mass));
    let place = |u: &Use| away[tree.model.bonds()[u.bond].fibers[0] as usize];
    let uses = rest.uses(&sag);
    let most = |near: bool| {
        let some = uses.iter().filter(|u| (place(u) < 4.0) == near);
        some.map(|u| u.all).fold(0.0, f64::max)
    };
    let crown = silhouette(&tree);
    let mut leaves = vec![0.0; cells.len()];
    for shoot in &tree.shoots {
        leaves[shoot.cell] += crown / tree.shoots.len() as f64;
    }
    let blown = rest.bent(&|i| Vec3::X * (0.5 * 1.2 * leaves[i]));
    let at = |wind: f64| {
        let push = streamlined(wind) * wind * wind;
        let both: Vec<Vec3> = sag
            .iter()
            .zip(&blown)
            .map(|(s, b)| *s + *b * push)
            .collect();
        let mut uses = rest.uses(&both);
        uses.sort_by(|a, b| b.all.total_cmp(&a.all));
        uses
    };
    let reached = |rank: usize| {
        let winds = (1..150).map(f64::from);
        winds
            .into_iter()
            .find(|&u| at(u)[rank].all > 1.0)
            .unwrap_or(f64::INFINITY)
    };
    let winds = [reached(0), reached(19)];
    Found {
        fork: most(true),
        other: most(false),
        winds,
    }
}

#[test]
#[ignore]
fn explore_rest() {
    // Shapes as "crown,pitch,burden,collar;..."
    let own = format!(
        "{},{},{},{}",
        SHAPE.crown, SHAPE.pitch, SHAPE.burden, SHAPE.collar
    );
    let wanted = std::env::var("TREE_SHAPES").unwrap_or(own);
    let limbs = std::env::var("TREE_LIMBS").map_or(6, |n| n.parse().unwrap());
    let trees: Vec<(TreeShape, String)> = wanted
        .split(';')
        .map(|line| {
            let v: Vec<f64> = line.split(',').map(|x| x.parse().unwrap()).collect();
            let [crown, pitch, burden, collar] = v[..] else {
                panic!("four numbers")
            };
            let shape = TreeShape {
                crown,
                pitch,
                burden,
                collar,
                ..SHAPE
            };
            (
                shape,
                format!("crown {crown} pitch {pitch} burden {burden} collar {collar}"),
            )
        })
        .collect();
    for (shape, name) in &trees {
        let beams = BeamTree::new(shape, BEECH);
        let crown = silhouette(&shape.grow(BEECH).unwrap());
        let all = beams.ratings(crown);
        let least = |low: f64, high: f64| {
            let some = all.iter().filter(|s| (low..high).contains(&s.mass));
            some.map(|s| s.wind).fold(f64::INFINITY, f64::min)
        };
        let line = shape.burden_per_length(&shape.paths().1);
        let found: Vec<Found> = std::thread::scope(|scope| {
            let runs: Vec<_> = (1..=limbs)
                .map(|seed| {
                    scope.spawn(move || {
                        limb(seed, BEECH.scatter, line, &|s: &mut TreeShape| {
                            s.crown *= shape.crown / SHAPE.crown;
                            (s.pitch, s.collar, s.burden) =
                                (shape.pitch, shape.collar, shape.burden);
                        })
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        let most = |f: &dyn Fn(&Found) -> f64| found.iter().map(f).fold(0.0, f64::max);
        eprintln!(
            "{name}: {:.0} kg, {:.4} Hz, limbs over 30 kg {:.0} m/s, over 100 kg {:.0} m/s, stem {:.0} m/s; forks {:.3}, elsewhere {:.3}, twentieth tear {:?} m/s",
            beams.mass(),
            beams.slowest().0,
            least(30.0, 100.0),
            least(100.0, 1000.0),
            least(4000.0, f64::INFINITY),
            most(&|f| f.fork),
            most(&|f| f.other),
            found.iter().map(|f| f.winds[1]).collect::<Vec<_>>()
        );
        let all = |f: &dyn Fn(&Found) -> f64| found.iter().map(f).collect::<Vec<_>>();
        eprintln!("   crown: forks {:.2?}", all(&|f| f.fork));
        eprintln!("   crown: elsewhere {:.2?}", all(&|f| f.other));
    }
}

/// Area that the leaves of a tree at rest turn to the wind (m^2).
pub(super) fn silhouette(tree: &BigTree) -> f64 {
    let still = |cell: &Fiber| RigidCellMotion {
        pose: cell.rest,
        linear_velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
    };
    let motions: Vec<_> = tree.model.fibers().iter().map(still).collect();
    let mut foliage = Foliage::new(tree, &mut || 100.0);
    foliage.rest(&motions);
    foliage.silhouette()
}

/// A slow pull on the stem of trunk_snap without shaking: the bending stress at which the first
/// joints reach their strength, with even wood and with scattered strength.
#[test]
#[ignore]
fn explore_trunk() {
    use crate::trees::trunk_snap::SHAPE as TRUNK;
    const TOP: f64 = 3.0;
    let shape = TreeShape {
        bole: TOP + 0.1,
        crown: 0.3,
        ..TRUNK
    };
    std::thread::scope(|scope| {
        for scatter in [0.0, BEECH.scatter] {
            scope.spawn(move || {
                let tree = shape.grow(Grain { scatter, ..BEECH }).unwrap();
                let cells = tree.model.fibers();
                let near = |i: usize| (cells[i].rest.position.y - TOP).abs() < 0.5 * shape.cell;
                let count = (0..cells.len()).filter(|&i| near(i)).count() as f64;
                let rest = Rest::new(&tree);
                let push = 1e5;
                let x = rest.bent(&|i| if near(i) { Vec3::X * (push / count) } else { Vec3::ZERO });
                let stress = |u: &Use| {
                    let cell = tree.model.bonds()[u.bond].fibers[0] as usize;
                    let height = cells[cell].rest.position.y;
                    let radius = shape.stem_radius(height);
                    push * (TOP - height) / (std::f64::consts::PI * radius.powi(3) / 4.0)
                };
                let mut joints = rest.uses(&x)[..tree.end_bonds].to_vec();
                joints.sort_by(|a, b| b.all.total_cmp(&a.all));
                for u in joints.iter().take(12) {
                    let bond = &tree.model.bonds()[u.bond];
                    let height = cells[bond.fibers[0] as usize].rest.position.y;
                    let strength = bond.strength.unwrap();
                    let area = 1.5 * 3.0_f64.sqrt() * (shape.pitch / 3.0_f64.sqrt()).powi(2);
                    eprintln!(
                        "scatter {scatter}: tears at {:.1} MPa of bending stress, {height:.2} m up; pull {:.2} bend {:.2} shear {:.2}; its tension strength {:.1} MPa",
                        stress(u) / 1e6 / u.all,
                        u.pull / u.all,
                        u.bending / u.all,
                        u.shear / u.all,
                        strength.tension / area / 1e6
                    );
                }
            });
        }
    });
}

/// The whole storm tree under its weight: how many bonds are loaded how hard, at forks and elsewhere.
#[test]
#[ignore]
fn explore_storm() {
    let tree = SHAPE.grow(BEECH).unwrap();
    let away = from_forks(&SHAPE, &tree);
    let cells = tree.model.fibers();
    let mut rest = Rest::new(&tree);
    rest.left = 1e-4;
    let uses = rest.uses(&rest.bent(&|i| Vec3::NEG_Y * (G * cells[i].mass.mass)));
    let cell = |u: &Use| tree.model.bonds()[u.bond].fibers[0] as usize;
    for (kind, joint) in [("joints", true), ("sides", false)] {
        for (place, near) in [("at forks", true), ("elsewhere", false)] {
            let some: Vec<&Use> = uses
                .iter()
                .filter(|u| (u.bond < tree.end_bonds) == joint && (away[cell(u)] < 4.0) == near)
                .collect();
            let over = |x: f64| some.iter().filter(|u| u.all > x).count();
            eprintln!(
                "storm {kind} {place}: {} bonds, over 0.5: {}, over 0.7: {}, over 1: {}",
                some.len(),
                over(0.5),
                over(0.7),
                over(1.0)
            );
        }
    }
    let mut all = uses.clone();
    all.sort_by(|a, b| b.all.total_cmp(&a.all));
    for u in all.iter().take(30) {
        let i = cell(u);
        eprintln!(
            "storm {} at {:.2}, {:.1} radii from a fork, bundle {:.3}: {:.2} = pull {:.2} bend {:.2} shear {:.2}",
            if u.bond < tree.end_bonds {
                "joint"
            } else {
                "side"
            },
            cells[i].rest.position,
            away[i],
            tree.seats[i].radius,
            u.all,
            u.pull,
            u.bending,
            u.shear
        );
    }
}
