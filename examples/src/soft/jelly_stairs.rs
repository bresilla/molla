use crate::harness::prelude::*;
use molla_core::{BodyId, WorldId};
use molla_geometry::CollisionPipeline;
use molla_sim::{BodyParams, Contacts, Control, Model, ModelBuilder, State, TetMaterial};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "jelly_stairs",
    about: "A jelly cube bounces down four steps and shoves a box along the floor",
    look_for: "the jelly squashes and bounces on every step, hits the box and shoves it along the floor; the box slides and stops by friction without sinking or jumping. The jelly is a Neo-Hookean VBD cube of 5 by 5 by 5 nodes and 384 tets; the 4 kg box is a 6-DoF block of the same VBD sweep, held up by the collision pipeline's contacts.",
    view: View::Orbit {
        start: camera([1.3, 0.45, 0.0], 3.6, -0.35, 0.3),
        rate: 0.025,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const N: u32 = 5;
const SIDE: f64 = 0.3;
const DENSITY: f64 = 300.0;
const YOUNG: f64 = 4.0e4;
const POISSON: f64 = 0.45;
const RADIUS: f64 = 0.01;
const STEPS: usize = 4;
const RISE: f64 = 0.2;
const RUN: f64 = 0.4;
const WIDTH: f64 = 1.2;
const BOX_HALF: f64 = 0.15;
const BOX_MASS: f64 = 4.0;
const BOX_X: f64 = 2.4;
const FRAME_DT: f64 = 1.0 / 60.0;

struct JellyStairs {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    collision: CollisionPipeline,
    solver: VbdSolver,
    surface: Vec<[usize; 3]>,
    body: usize,
    box_start: f64,
    box_lowest: f64,
    box_highest: f64,
    jelly_lowest_gap: f64,
    time: f64,
}

fn index(i: u32, j: u32, k: u32) -> u32 {
    (k * N + j) * N + i
}

fn cube_tets(c: [u32; 8]) -> [[u32; 4]; 6] {
    [
        [c[0], c[1], c[3], c[7]],
        [c[0], c[3], c[2], c[7]],
        [c[0], c[2], c[6], c[7]],
        [c[0], c[6], c[4], c[7]],
        [c[0], c[4], c[5], c[7]],
        [c[0], c[5], c[1], c[7]],
    ]
}

fn surface() -> Vec<[usize; 3]> {
    let mut faces = Vec::new();
    let mut quad = |a: u32, b: u32, c: u32, d: u32| {
        faces.push([a as usize, b as usize, c as usize]);
        faces.push([a as usize, c as usize, d as usize]);
    };
    for u in 0..N - 1 {
        for v in 0..N - 1 {
            for side in [0, N - 1] {
                quad(
                    index(side, u, v),
                    index(side, u + 1, v),
                    index(side, u + 1, v + 1),
                    index(side, u, v + 1),
                );
                quad(
                    index(u, side, v),
                    index(u + 1, side, v),
                    index(u + 1, side, v + 1),
                    index(u, side, v + 1),
                );
                quad(
                    index(u, v, side),
                    index(u + 1, v, side),
                    index(u + 1, v + 1, side),
                    index(u, v + 1, side),
                );
            }
        }
    }
    faces
}

/// Centre and half extents of step `i`, counted from the top.
fn step_box(i: usize) -> (Vec3, Vec3) {
    let top = RISE * (STEPS - i) as f64;
    (
        Vec3::new(RUN * (i as f64 + 0.5), top / 2.0, 0.0),
        Vec3::new(RUN / 2.0, top / 2.0, WIDTH / 2.0),
    )
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.05);
    let dx = SIDE / f64::from(N - 1);
    let mass = DENSITY * SIDE.powi(3) / f64::from(N.pow(3));
    let tilt = Quat::from_rotation_z(-0.3) * Quat::from_rotation_x(0.2);
    let centre = Vec3::new(0.15, RISE * STEPS as f64 + 0.45, 0.0);
    for k in 0..N {
        for j in 0..N {
            for i in 0..N {
                let local = Vec3::new(f64::from(i), f64::from(j), f64::from(k)) * dx
                    - Vec3::splat(SIDE / 2.0);
                b.add_particle(centre + tilt * local, mass, RADIUS, WorldId(0));
            }
        }
    }
    let mut tets = Vec::new();
    for k in 0..N - 1 {
        for j in 0..N - 1 {
            for i in 0..N - 1 {
                tets.extend_from_slice(&cube_tets([
                    index(i, j, k),
                    index(i + 1, j, k),
                    index(i, j + 1, k),
                    index(i + 1, j + 1, k),
                    index(i, j, k + 1),
                    index(i + 1, j, k + 1),
                    index(i, j + 1, k + 1),
                    index(i + 1, j + 1, k + 1),
                ]));
            }
        }
    }
    let materials = [TetMaterial::neo_hookean(YOUNG, POISSON)?];
    b.add_tet_mesh_per_material(&tets, &materials, &vec![0; tets.len()], None)?;
    for i in 0..STEPS {
        let (c, half) = step_box(i);
        let step = b.add_shape_box(BodyId::NONE, half, Transform::from_translation(c))?;
        b.set_shape_material(step, 0.6, 0.0)?;
    }
    let ground = b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    b.set_shape_material(ground, 0.6, 0.0)?;
    let inertia = BOX_MASS * (2.0 * BOX_HALF).powi(2) / 6.0;
    let body = b.add_body(
        BodyParams::new()
            .with_mass(BOX_MASS)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(inertia)))
            .with_pose(Transform::from_translation(Vec3::new(BOX_X, BOX_HALF, 0.0))),
    );
    let crate_shape = b.add_shape_box(body, Vec3::splat(BOX_HALF), Transform::IDENTITY)?;
    b.set_shape_material(crate_shape, 0.35, 0.0)?;
    b.set_shape_gap(crate_shape, 0.05)?;
    let model = b.build()?;
    let mut state = model.state()?;
    for v in state.particle_qd.host_mut()? {
        *v = Vec3::new(1.6, 0.0, 0.0);
    }
    Ok(Box::new(JellyStairs {
        next: model.state()?,
        control: model.control(),
        contacts: Contacts::with_capacity(256),
        collision: CollisionPipeline::new(),
        solver: VbdSolver::new_cpu()
            .with_iterations(12)
            .with_substeps(4)
            .with_contact_stiffness(4.0e5)
            .with_contact_damping(200.0),
        surface: surface(),
        body: body.index(),
        box_start: BOX_X,
        box_lowest: f64::INFINITY,
        box_highest: f64::NEG_INFINITY,
        jelly_lowest_gap: f64::INFINITY,
        time: 0.0,
        state,
        model,
    }))
}

impl JellyStairs {
    fn points(&self) -> Vec<Vec3> {
        self.state
            .particle_q
            .host()
            .map(<[Vec3]>::to_vec)
            .unwrap_or_default()
    }

    fn pose(&self) -> Transform {
        self.state
            .body_q
            .host()
            .map_or(Transform::IDENTITY, |q| q[self.body])
    }

    /// Lowest jelly node relative to the floor or step below it.
    fn floor_gap(points: &[Vec3]) -> f64 {
        points
            .iter()
            .map(|p| {
                let floor = (0..STEPS)
                    .map(step_box)
                    .filter(|(c, h)| (p.x - c.x).abs() < h.x && (p.z - c.z).abs() < h.z)
                    .map(|(c, h)| c.y + h.y)
                    .fold(0.0, f64::max);
                p.y - floor
            })
            .fold(f64::INFINITY, f64::min)
    }
}

impl Scene for JellyStairs {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / FRAME_DT).round() as usize {
            self.collision
                .collide(&self.model, &self.state, &mut self.contacts)?;
            Solver::step(
                &mut self.solver,
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                FRAME_DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.state, &mut self.next);
            self.time += FRAME_DT;
        }
        let y = self.pose().position.y;
        self.box_lowest = self.box_lowest.min(y);
        self.box_highest = self.box_highest.max(y);
        self.jelly_lowest_gap = self.jelly_lowest_gap.min(Self::floor_gap(&self.points()));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for i in 0..STEPS {
            let (c, half) = step_box(i);
            canvas.cuboid(
                Transform::from_translation(c),
                half,
                palette::mix(palette::STEEL, palette::SAND, 0.3 * i as f64 / STEPS as f64),
            );
        }
        canvas.surface(
            &self.points(),
            &self.surface,
            palette::mix(palette::LIME, palette::TEAL, 0.25),
        );
        canvas.cuboid(self.pose(), Vec3::splat(BOX_HALF), palette::AMBER);
        let v = self
            .state
            .body_qd
            .host()
            .map_or(Vec3::ZERO, |v| v[self.body].linear);
        canvas.text(format!(
            "box pushed      {:8.3} m",
            self.pose().position.x - self.box_start
        ));
        canvas.text(format!("box speed       {:8.3} m/s", v.length()));
        canvas.text(format!("box height      {:8.3} m", self.pose().position.y));
        canvas.text(format!("pipeline pairs  {:8}", self.contacts.count));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.state.particle_q.host()?.iter().all(|p| p.is_finite())
            && self
                .state
                .body_q
                .host()?
                .iter()
                .all(|q| q.position.is_finite());
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_least(
                "box pushed along the floor",
                (self.pose().position.x - self.box_start) * 1e3,
                50.0,
                "mm",
            ),
            Check::at_most(
                "box sinks into the floor",
                (BOX_HALF - self.box_lowest) * 1e3,
                5.0,
                "mm",
            ),
            Check::at_most(
                "box lifts off the floor",
                (self.box_highest - BOX_HALF) * 1e3,
                30.0,
                "mm",
            ),
            Check::at_most(
                "jelly sinks into steps or floor",
                -self.jelly_lowest_gap * 1e3,
                10.0,
                "mm",
            ),
        ]
    }
}
