use crate::harness::prelude::*;
use crate::harness::soft::SoftWorld;
use molla_core::{BodyId, WorldId};
use molla_sim::{BodyParams, ModelBuilder};
use molla_solvers::VbdSolver;

pub const SPEC: Spec = Spec {
    name: "net_catch",
    about: "A rope net catches four falling crates. Its ties end up pulling just their weight.",
    look_for: "the net bags out under each crate, throws it up a little and holds all four in a sagging pocket; at rest the pull of the ties carries exactly the weight.",
    view: View::Orbit {
        start: camera([0.0, 1.15, 0.0], 5.6, 0.5, 0.3),
        rate: 0.03,
    },
    seconds: 12.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const MESHES: u32 = 20;
/// Rope segments along the side of one mesh.
const SPLIT: u32 = 3;
const SIDE: f64 = 2.4;
const HEIGHT: f64 = 1.7;
const ROPE: f64 = 0.008;
const NODE_MASS: f64 = 0.004;
/// Tensile stiffness of a net rope and of the rim rope, force per unit strain (N).
const PULL: [f64; 2] = [6.0e3, 3.0e4];
/// Mass, half side and start of each crate.
const CRATES: [(f64, f64, Vec3); 4] = [
    (6.0, 0.16, Vec3::new(-0.32, 2.35, 0.2)),
    (3.0, 0.13, Vec3::new(0.38, 2.75, 0.3)),
    (9.0, 0.19, Vec3::new(0.25, 3.3, -0.35)),
    (4.0, 0.14, Vec3::new(-0.35, 3.75, -0.25)),
];
const SETTLED_FROM: f64 = 10.0;
/// Height the camera looks at while the crates fall and after, and when it comes down (s).
const LOOK: [f64; 2] = [2.2, 1.15];
const LOOK_DOWN: [f64; 2] = [0.4, 2.4];
const DT: f64 = 1.0 / 480.0;

struct NetCatch {
    world: SoftWorld,
    ropes: Vec<Vec<usize>>,
    springs: Vec<([usize; 2], f64, f64)>,
    ties: Vec<usize>,
    bodies: Vec<usize>,
    net_mass: f64,
    worst_strain: f64,
    lowest_crate: f64,
    lift: f64,
    samples: usize,
    pulls: Vec<f64>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.25);
    let n = MESHES * SPLIT;
    let cell = SIDE / f64::from(n);
    let mut ids = vec![None; ((n + 1) * (n + 1)) as usize];
    let slot = |i: u32, j: u32| (j * (n + 1) + i) as usize;
    let mut net_mass = 0.0;
    let mut ties = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            if i % SPLIT != 0 && j % SPLIT != 0 {
                continue;
            }
            let at = Vec3::new(f64::from(i) * cell, 0.0, f64::from(j) * cell)
                - Vec3::new(0.5 * SIDE, -HEIGHT, 0.5 * SIDE);
            let id = b.add_particle(at, NODE_MASS, ROPE, WorldId(0));
            ids[slot(i, j)] = Some(id);
            let corner = |x: u32| x == 0 || x == n;
            let tied = |x: u32| x.is_multiple_of(n / 4);
            if (corner(i) && tied(j)) || (corner(j) && tied(i)) {
                b.pin_particle(id);
                ties.push(id as usize);
            } else {
                net_mass += NODE_MASS;
            }
        }
    }
    let mut ropes = Vec::new();
    let mut springs = Vec::new();
    for line in 0..=MESHES {
        for along_x in [true, false] {
            let rope: Vec<u32> = (0..=n)
                .filter_map(|k| {
                    let (i, j) = if along_x {
                        (k, line * SPLIT)
                    } else {
                        (line * SPLIT, k)
                    };
                    ids[slot(i, j)]
                })
                .collect();
            let rim = line == 0 || line == MESHES;
            let stiffness = PULL[usize::from(rim)] / cell;
            for pair in rope.windows(2) {
                b.add_tension_element(pair[0], pair[1], cell, stiffness)?;
                springs.push(([pair[0] as usize, pair[1] as usize], cell, stiffness));
            }
            ropes.push(rope.iter().map(|&i| i as usize).collect());
        }
    }
    let mut bodies = Vec::new();
    for (k, (mass, half, at)) in CRATES.into_iter().enumerate() {
        let turn =
            Quat::from_rotation_y(0.5 * k as f64) * Quat::from_rotation_x(0.35 - 0.2 * k as f64);
        let body = b.add_body(
            BodyParams::new()
                .with_mass(mass)
                .with_inertia(Mat3::from_diagonal(Vec3::splat(
                    mass * (2.0 * half).powi(2) / 6.0,
                )))
                .with_pose(Transform::new(at, turn)),
        );
        let shape = b.add_shape_box(body, Vec3::splat(half), Transform::IDENTITY)?;
        b.set_shape_material(shape, 0.4, 0.0)?;
        b.set_shape_gap(shape, 0.03)?;
        bodies.push(body.index());
    }
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    let solver = VbdSolver::new_cpu()
        .with_iterations(12)
        .with_contact_stiffness(2.0e4)
        .with_contact_damping(20.0);
    Ok(Box::new(NetCatch {
        world: SoftWorld::new(b.build()?, solver)?,
        ropes,
        springs,
        ties,
        bodies,
        net_mass,
        worst_strain: 0.0,
        lowest_crate: f64::INFINITY,
        lift: 0.0,
        samples: 0,
        pulls: Vec::new(),
    }))
}

impl NetCatch {
    /// Vertical pull of the ties on the net (N), summed from the stretched ropes at them.
    fn carried(&self) -> f64 {
        let q = self.world.points();
        self.springs
            .iter()
            .filter_map(|&([a, b], rest, stiffness)| {
                let (tie, other) = if self.ties.contains(&a) {
                    (a, b)
                } else if self.ties.contains(&b) {
                    (b, a)
                } else {
                    return None;
                };
                let d = q[tie] - q[other];
                let length = d.length();
                Some(stiffness * (length - rest).max(0.0) * d.y / length)
            })
            .sum()
    }

    fn weight(&self) -> f64 {
        9.81 * (self.net_mass + CRATES.iter().map(|c| c.0).sum::<f64>())
    }

    fn strain(&self) -> f64 {
        let q = self.world.points();
        self.springs
            .iter()
            .map(|&([a, b], rest, _)| (q[a] - q[b]).length() / rest - 1.0)
            .fold(0.0, f64::max)
    }

    fn crate_height(&self) -> f64 {
        self.bodies
            .iter()
            .map(|&b| self.world.pose(b).position.y)
            .fold(f64::INFINITY, f64::min)
    }
}

impl Scene for NetCatch {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.world.step(DT)?;
        }
        self.worst_strain = self.worst_strain.max(self.strain());
        self.lowest_crate = self.lowest_crate.min(self.crate_height());
        self.pulls.push(self.carried());
        if self.world.time > SETTLED_FROM {
            self.lift += self.carried();
            self.samples += 1;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let s = ((self.world.time - LOOK_DOWN[0]) / (LOOK_DOWN[1] - LOOK_DOWN[0])).clamp(0.0, 1.0);
        let height = LOOK[0] + (LOOK[1] - LOOK[0]) * s * s * (3.0 - 2.0 * s);
        canvas.focus = Some(Vec3::Y * height);
        let q = self.world.points();
        for (k, rope) in self.ropes.iter().enumerate() {
            let line: Vec<Vec3> = rope.iter().map(|&i| q[i]).collect();
            let rim = k / 2 == 0 || k / 2 == MESHES as usize;
            let (radius, colour) = if rim {
                (0.014, palette::CORAL)
            } else {
                (ROPE, palette::SAND)
            };
            canvas.rope(&line, radius, 2, 6, colour);
        }
        let half = 0.5 * SIDE;
        let posts = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(x, z)| Vec3::new(x * (half + 0.05), HEIGHT, z * (half + 0.05)));
        for i in 0..4 {
            let post = posts[i];
            canvas.cylinder(
                post * Vec3::new(1.0, 0.0, 1.0),
                post + Vec3::Y * 0.05,
                0.035,
                palette::TEAL,
            );
            canvas.cylinder(post, posts[(i + 1) % 4], 0.022, palette::TEAL);
        }
        for &t in &self.ties {
            let rail = Vec3::new(
                if q[t].x.abs() > half - 1e-6 {
                    q[t].x.signum() * (half + 0.05)
                } else {
                    q[t].x
                },
                HEIGHT,
                if q[t].z.abs() > half - 1e-6 {
                    q[t].z.signum() * (half + 0.05)
                } else {
                    q[t].z
                },
            );
            canvas.capsule(q[t], rail, 0.012, palette::CORAL);
        }
        for (k, &body) in self.bodies.iter().enumerate() {
            let (pose, half) = (self.world.pose(body), CRATES[k].1);
            let wood = palette::mix(palette::BRICK, palette::AMBER, k as f64 / 3.0);
            canvas.cuboid(pose, Vec3::splat(half * 0.97), wood);
            let batten = palette::mix(wood, palette::IVORY, 0.35);
            for axis in 0..3 {
                for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let mut at = Vec3::ZERO;
                    at[(axis + 1) % 3] = s * half * 0.87;
                    at[(axis + 2) % 3] = t * half * 0.87;
                    let mut size = Vec3::splat(half * 0.13);
                    size[axis] = half;
                    let place = Transform::new(pose.transform_point(at), pose.rotation);
                    canvas.cuboid(place, size, batten);
                }
            }
        }
        let recent = &self.pulls[self.pulls.len().saturating_sub(60)..];
        let mean = recent.iter().sum::<f64>() / recent.len().max(1) as f64;
        canvas.text(format!("pull of the ties   {:6.1} N", self.carried()));
        canvas.text(format!("mean of last 2 s   {mean:6.1} N"));
        canvas.text(format!("weight they carry  {:6.1} N", self.weight()));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.world.finite(),
            energy: None,
            clearance: Some(self.world.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let lift = self.lift / self.samples.max(1) as f64;
        vec![
            Check::at_most(
                "tie pull at rest off the weight",
                1e2 * (lift / self.weight() - 1.0).abs(),
                2.0,
                "%",
            ),
            Check::at_least(
                "lowest crate centre over the floor",
                self.lowest_crate,
                0.5,
                "m",
            ),
            Check::at_most("largest rope stretch", 1e2 * self.worst_strain, 25.0, "%"),
        ]
    }
}
