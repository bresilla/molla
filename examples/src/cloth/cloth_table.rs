use crate::harness::prelude::*;
use crate::harness::soft::{crossings, membrane_energy, plate_energy};
use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_sim::{
    BodyFlags, BodyParams, ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State,
};
use molla_solvers::vbd_air::Air;
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "cloth_table",
    about: "A cotton tablecloth drops on a table, falls into folds and turns with it when it starts to spin.",
    look_for: "the cloth falls, drops over the edge into soft narrow folds that hang almost straight down, and comes to rest; from 3 s the table turns at 0.8 rad/s and takes the cloth along through friction instead of letting it slide off or sink in. The violet knob is fixed to the table top and shows how far the table has turned. No edge stretches past 5 %. Nothing pushes the cloth while it falls, so the sum of its motion, height, stretch and bending energy may not rise. The cloth is 1.3 m square and 128 by 128 nodes on the GPU VBD in 144 substeps of 2 iterations a frame. With 36 substeps the same mesh is not solved far enough: the corners stand out sideways and only 5 folds form, as if the cloth were stiff. The cloth collides with itself, so its hem and corners fold over without passing through. Just before the table turns, the folds are counted and the mean height of the hem is compared with a run of 36 substeps of 16 iterations. Cotton at 200 g/m2 with an 1100 N/m membrane, Poisson 0.35 and bending 1.1e-5 N m: values taken from the ZOZO solver, which names Gan, Ly and Steven 1991; we could not find that paper ourselves. Still air resists the cloth with a pressure coefficient of 1.2 across it and friction 0.01 along it. A general damping of 0.3 per second stands in for the friction inside the cloth, which is assumed and not measured. Coulomb friction on the table is 0.8.",
    view: View::Orbit {
        start: camera([0.0, 0.45, 0.0], 1.8, 0.62, 0.26),
        rate: 0.02,
    },
    seconds: 8.0,
    limits: Limits {
        budget: 1500.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const NODES: u32 = 128;
const SIZE: f64 = 1.3;
const TOP_RADIUS: f64 = 0.42;
const TOP_HALF: f64 = 0.02;
const TABLE_Y: f64 = 0.7;
const SPIN: f64 = 0.8;
const SPIN_START: f64 = 3.0;
const FRAME_DT: f64 = 1.0 / 60.0;
const SUBSTEPS: usize = 144;
const ITERATIONS: usize = 2;
const AREAL_DENSITY: f64 = 0.2;
const THICKNESS: f64 = 5.0e-4;
const MEMBRANE: f64 = 1100.0;
const BENDING: f64 = 1.1e-5;
const STRAIN_LIMIT: f64 = 0.05;
/// General damping (1/s).
const DAMPING: f64 = 0.3;
/// Distance (m) at which two parts of the cloth start to push on each other, less than half the
/// diagonal of a cell.
const SELF_MARGIN: f64 = 0.003;
/// Mean height (m) of the hem at rest, just before the table turns: solved with 36 substeps of 16
/// iterations.
const HEM_AT_REST: f64 = 0.4081;
/// Rest radius (m) of the circle on the cloth along which the folds are counted.
const FOLD_RING: f64 = 0.6;

struct ClothTable {
    engine: Engine,
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    triangles: Vec<[usize; 3]>,
    grid: ClothGrid,
    centre: Vec<usize>,
    table: usize,
    angle: f64,
    time: f64,
    worst_sink: f64,
    stretch_now: f64,
    worst_stretch: f64,
    edges: Vec<([usize; 2], f64)>,
    corner_angle: f64,
    corner_start: Option<f64>,
    material: ClothMaterial,
    /// Lowest energy of the cloth before the table turns, and the largest rise above it (J).
    lowest_energy: f64,
    energy_gained: f64,
    /// Largest number of places where the cloth passes through itself until the table turns, and
    /// after.
    crossed: [usize; 2],
    /// Folds and mean hem height (m) just before the table turns.
    at_rest: Option<(usize, f64)>,
}

fn spin_rate(time: f64) -> f64 {
    SPIN * ((time - SPIN_START) / 1.5).clamp(0.0, 1.0)
}

fn build() -> Result<Box<dyn Scene>> {
    let engine = Engine::new_gpu()?;
    let mut b = ModelBuilder::new();
    b.set_linear_damping(DAMPING);
    let material =
        ClothMaterial::neo_hookean(MEMBRANE / THICKNESS, 0.35, THICKNESS, AREAL_DENSITY)?
            .with_bending(BENDING)
            .with_max_stretch(STRAIN_LIMIT);
    let grid = b.add_cloth_sheet(
        Vec3::new(-SIZE / 2.0, TABLE_Y + 0.1, -SIZE / 2.0),
        Vec3::X * SIZE,
        Vec3::Z * SIZE,
        NODES,
        NODES,
        material,
        0.005,
        WorldId(0),
    )?;
    b.set_cloth_mesh_self_collision(grid.mesh.index(), true);
    let table = b.add_body(
        BodyParams::new()
            .with_mass(0.0)
            .with_flags(BodyFlags::KINEMATIC)
            .with_pose(Transform::from_translation(Vec3::new(0.0, TABLE_Y, 0.0))),
    );
    let top = b.add_shape_cylinder(table, TOP_HALF, TOP_RADIUS, Transform::IDENTITY)?;
    b.set_shape_material(top, 0.8, 0.0)?;
    let post = b.add_shape_cylinder(
        table,
        TABLE_Y / 2.0,
        0.05,
        Transform::from_translation(Vec3::new(0.0, -TABLE_Y / 2.0, 0.0)),
    )?;
    b.set_shape_material(post, 0.8, 0.0)?;
    let ground = b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    b.set_shape_material(ground, 0.8, 0.0)?;
    let mut model = b.build()?;
    let mut triangles = Vec::new();
    for j in 0..NODES - 1 {
        for i in 0..NODES - 1 {
            let [a, bb, c, d] = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                .map(|(x, y)| grid.particle(x, y) as usize);
            triangles.push([a, bb, c]);
            triangles.push([a, c, d]);
        }
    }
    let centre = model
        .initial_particle_q
        .host()?
        .iter()
        .enumerate()
        .filter(|(_, p)| p.x.hypot(p.z) < TOP_RADIUS - 0.1)
        .map(|(i, _)| i)
        .collect();
    let q = model.initial_particle_q.host()?;
    let edges = triangles
        .iter()
        .flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
        .map(|[a, b]| ([a, b], q[a].distance(q[b])))
        .collect();
    let device = engine.device().ok_or("no GPU device")?.clone();
    let queue = engine.queue().ok_or("no GPU queue")?.clone();
    let mut state = model.state()?;
    let mut next = model.state()?;
    let mut control = model.control();
    model.upload_to_device(&device, &queue)?;
    state.upload_to_device(&device, &queue)?;
    next.upload_to_device(&device, &queue)?;
    control.upload_to_device(&device, &queue)?;
    let solver = VbdSolver::new_gpu(&engine, &model)?
        .with_iterations(ITERATIONS)
        .with_vt_contact_margin(SELF_MARGIN)
        .with_substeps(SUBSTEPS)
        .with_air(Air::new(Vec3::ZERO))
        .with_contact_stiffness(2.0e4)
        .with_contact_damping(2.0)
        .with_friction_epsilon(2.0e-3);
    Ok(Box::new(ClothTable {
        engine,
        state,
        next,
        control,
        model,
        contacts: Contacts::with_capacity(1),
        solver,
        triangles,
        grid,
        centre,
        table: table.index(),
        angle: 0.0,
        time: 0.0,
        worst_sink: 0.0,
        stretch_now: 0.0,
        worst_stretch: 0.0,
        edges,
        corner_angle: 0.0,
        corner_start: None,
        material,
        lowest_energy: f64::INFINITY,
        energy_gained: 0.0,
        crossed: [0; 2],
        at_rest: None,
    }))
}

impl ClothTable {
    fn points(&self) -> Vec<Vec3> {
        self.state
            .particle_q
            .host()
            .map(<[Vec3]>::to_vec)
            .unwrap_or_default()
    }

    fn pose(&self) -> Transform {
        Transform::new(
            Vec3::new(0.0, TABLE_Y, 0.0),
            Quat::from_rotation_y(self.angle),
        )
    }

    /// Energy of motion, height, stretch and bending of the cloth (J).
    fn energy(&self) -> Result<f64> {
        let q = self.state.particle_q.host()?;
        let v = self.state.particle_qd.host()?;
        let mass = self.model.particle_mass.host()?;
        let moving: f64 = q
            .iter()
            .zip(v)
            .zip(mass)
            .map(|((q, v), m)| m * (0.5 * v.length_squared() + molla_math::GRAVITY * q.y))
            .sum();
        Ok(moving
            + membrane_energy(&self.model, q, &self.material)?
            + plate_energy(&self.model, q)?)
    }

    /// Mean height of the nodes on the four edges of the cloth.
    fn hem_height(&self) -> f64 {
        let points = self.points();
        let last = NODES - 1;
        (0..last)
            .flat_map(|i| [(i, 0), (last, i), (last - i, last), (0, last - i)])
            .map(|(i, j)| points[self.grid.particle(i, j) as usize].y)
            .sum::<f64>()
            / f64::from(4 * last)
    }

    /// Folds along [`FOLD_RING`]: maxima of its distance from the table's axis, up to 20 waves
    /// around, that stand at least 10 mm above the dips on both sides.
    fn folds(&self) -> usize {
        const SAMPLES: usize = 360;
        let points = self.points();
        let cell = SIZE / f64::from(NODES - 1);
        let bearing = |k: usize| std::f64::consts::TAU * k as f64 / SAMPLES as f64;
        let raw: Vec<f64> = (0..SAMPLES)
            .map(|k| {
                let (sin, cos) = bearing(k).sin_cos();
                let [u, v] = [cos, sin].map(|c| (FOLD_RING * c + 0.5 * SIZE) / cell);
                let (i, j) = (u as u32, v as u32);
                let (s, t) = (u - f64::from(i), v - f64::from(j));
                let at = |i, j| points[self.grid.particle(i, j) as usize];
                let p = at(i, j)
                    .lerp(at(i + 1, j), s)
                    .lerp(at(i, j + 1).lerp(at(i + 1, j + 1), s), t);
                p.x.hypot(p.z)
            })
            .collect();
        let mut ring = vec![raw.iter().sum::<f64>() / SAMPLES as f64; SAMPLES];
        for wave in 1..=20 {
            let part = |f: fn(f64) -> f64| {
                let sum: f64 = raw
                    .iter()
                    .enumerate()
                    .map(|(k, r)| r * f(bearing(wave * k)))
                    .sum();
                2.0 * sum / SAMPLES as f64
            };
            let (c, s) = (part(f64::cos), part(f64::sin));
            for (k, r) in ring.iter_mut().enumerate() {
                *r += c * bearing(wave * k).cos() + s * bearing(wave * k).sin();
            }
        }
        let rise = |k: usize, step: usize| {
            let top = ring[k];
            let side = (1..SAMPLES).map(|d| ring[(k + d * step) % SAMPLES]);
            top - side.take_while(|r| *r <= top).fold(top, f64::min)
        };
        (0..SAMPLES)
            .filter(|&k| ring[k] > ring[(k + SAMPLES - 1) % SAMPLES])
            .filter(|&k| rise(k, 1) > 0.01 && rise(k, SAMPLES - 1) > 0.01)
            .count()
    }

    fn corner_bearing(&self) -> f64 {
        let p = self.points()[self.grid.particle(NODES - 1, NODES - 1) as usize];
        p.z.atan2(p.x)
    }

    fn stretch(&self) -> f64 {
        let points = self.points();
        self.edges
            .iter()
            .map(|&([a, b], rest)| points[a].distance(points[b]) / rest - 1.0)
            .fold(0.0, f64::max)
    }

    /// Sets the table's pose and spin on the device.
    fn drive(&mut self, omega: f64) -> Result<()> {
        let device = self.engine.device().ok_or("no GPU device")?.clone();
        let queue = self.engine.queue().ok_or("no GPU queue")?.clone();
        let pose = self.pose();
        self.state.body_q.download(&device, &queue)?;
        self.state.body_q.host_mut()?[self.table] = pose;
        self.state.body_q.upload(&queue)?;
        self.state.body_qd.download(&device, &queue)?;
        self.state.body_qd.host_mut()?[self.table] = SpatialVector {
            linear: Vec3::ZERO,
            angular: Vec3::Y * omega,
        };
        self.state.body_qd.upload(&queue)?;
        Ok(())
    }

    /// Deepest particle below the table-top surface among those dropped onto the top
    /// and still over it.
    fn sink(&self) -> f64 {
        let points = self.points();
        self.centre
            .iter()
            .map(|&i| points[i])
            .filter(|p| p.x.hypot(p.z) < TOP_RADIUS - 0.03)
            .map(|p| (TABLE_Y + TOP_HALF) - p.y)
            .fold(0.0, f64::max)
    }
}

impl Scene for ClothTable {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / FRAME_DT).round() as usize {
            let omega = spin_rate(self.time);
            self.drive(omega)?;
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
            self.angle += omega * FRAME_DT;
            self.time += FRAME_DT;
        }
        let device = self.engine.device().ok_or("no GPU device")?.clone();
        let queue = self.engine.queue().ok_or("no GPU queue")?.clone();
        self.state.particle_q.download(&device, &queue)?;
        self.state.particle_qd.download(&device, &queue)?;
        if self.time < SPIN_START {
            let energy = self.energy()?;
            self.lowest_energy = self.lowest_energy.min(energy);
            self.energy_gained = self.energy_gained.max(energy - self.lowest_energy);
        }
        self.worst_sink = self.worst_sink.max(self.sink());
        let crossed = crossings(&self.model, &self.points());
        let most = &mut self.crossed[usize::from(self.time >= SPIN_START)];
        *most = crossed.max(*most);
        self.stretch_now = self.stretch();
        self.worst_stretch = self.worst_stretch.max(self.stretch_now);
        if self.time >= SPIN_START && self.corner_start.is_none() {
            self.corner_start = Some(self.corner_bearing());
            self.corner_angle = 0.0;
            self.at_rest = Some((self.folds(), self.hem_height()));
        }
        if let Some(start) = self.corner_start {
            let mut turned = start - self.corner_bearing();
            while turned < -0.5 {
                turned += std::f64::consts::TAU;
            }
            self.corner_angle = self.corner_angle.max(turned);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let points = self.points();
        canvas.fabric(
            &points,
            &self.triangles,
            palette::mix(palette::CORAL, palette::IVORY, 0.25),
        );
        let pose = self.pose();
        let up = pose.rotation * Vec3::Y;
        canvas.cylinder(
            pose.position - up * TOP_HALF,
            pose.position + up * TOP_HALF,
            TOP_RADIUS,
            palette::SAND,
        );
        canvas.cylinder(Vec3::ZERO, pose.position, 0.05, palette::TEAL);
        let mark = pose.position + pose.rotation * Vec3::new(TOP_RADIUS * 0.8, TOP_HALF, 0.0);
        canvas.ball(mark, 0.025, palette::VIOLET);
        if self.corner_start.is_some() {
            canvas.text(format!("table turned  {:6.2} rad", self.angle));
            canvas.text(format!("cloth turned  {:6.2} rad", self.corner_angle));
        }
        canvas.text(format!("stretch now   {:6.2} %", self.stretch_now * 100.0));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.state.particle_q.host()?.iter().all(|p| p.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let (folds, hem) = self.at_rest.unwrap_or((0, 0.0));
        vec![
            Check::at_most(
                "cloth sinks into the table top",
                self.worst_sink * 1e3,
                8.0,
                "mm",
            ),
            Check::at_most(
                "worst edge stretch",
                self.worst_stretch * 100.0,
                STRAIN_LIMIT * 100.0 + 0.5,
                "%",
            ),
            Check::at_most(
                "energy the falling cloth gains",
                self.energy_gained,
                0.02,
                "J",
            ),
            Check::at_most(
                "cloth through itself while it falls and settles",
                self.crossed[0] as f64,
                0.0,
                "places",
            ),
            Check::at_most(
                "cloth through itself from rest on",
                self.crossed[1] as f64,
                0.0,
                "places",
            ),
            Check::at_least("folds at rest", folds as f64, 11.0, ""),
            Check::at_most(
                "mean hem height at rest, off the finer solve",
                (hem - HEM_AT_REST).abs() * 1e3,
                2.0,
                "mm",
            ),
            Check::at_least(
                "cloth corner turns with the table",
                self.corner_angle,
                0.5 * self.angle,
                "rad",
            ),
        ]
    }
}
