use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_sim::{
    BodyFlags, BodyParams, ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State,
};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "cloth_table",
    about: "A cotton tablecloth drops on a table, falls into folds and turns with it when it starts to spin.",
    look_for: "the cloth drapes over the edge in many soft round folds, then turns with the table top through friction instead of sliding off or sinking in; no edge stretches past 5%. The cloth is 1.3 m square and 64 by 64 nodes on the GPU VBD, and the round table turns at 0.8 rad/s: cotton at 200 g/m2 with ZOZO PPF's cotton ratios (Cusick drape and ASTM D1388 cantilever fits, Gan, Ly and Steven 1991), an 1100 N/m FEM membrane, Poisson 0.35, plate bending 1.1e-5 N m, a strict 5% stretch cap, Coulomb friction 0.8 on the table and a 0.3 /s drag for air.",
    view: View::Orbit {
        start: camera([0.0, 0.5, 0.0], 1.9, 0.4, 0.42),
        rate: 0.03,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const NODES: u32 = 64;
const SIZE: f64 = 1.3;
const TOP_RADIUS: f64 = 0.42;
const TOP_HALF: f64 = 0.02;
const TABLE_Y: f64 = 0.7;
const SPIN: f64 = 0.8;
const SPIN_START: f64 = 2.0;
const FRAME_DT: f64 = 1.0 / 60.0;
const SUBSTEPS: usize = 6;
const AREAL_DENSITY: f64 = 0.2;
const THICKNESS: f64 = 5.0e-4;
const MEMBRANE: f64 = 1100.0;
const BENDING: f64 = 1.1e-5;
const STRAIN_LIMIT: f64 = 0.05;
const AIR: f64 = 0.3;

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
}

fn spin_rate(time: f64) -> f64 {
    SPIN * ((time - SPIN_START) / 1.5).clamp(0.0, 1.0)
}

fn build() -> Result<Box<dyn Scene>> {
    let engine = Engine::new_gpu()?;
    let mut b = ModelBuilder::new();
    b.set_linear_damping(AIR);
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
        .with_iterations(12)
        .with_substeps(SUBSTEPS)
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
        self.worst_sink = self.worst_sink.max(self.sink());
        self.stretch_now = self.stretch();
        self.worst_stretch = self.worst_stretch.max(self.stretch_now);
        if self.time >= SPIN_START && self.corner_start.is_none() {
            self.corner_start = Some(self.corner_bearing());
            self.corner_angle = 0.0;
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
        canvas.text(format!(
            "table spin      {:8.2} rad/s",
            spin_rate(self.time)
        ));
        canvas.text(format!("table turned    {:8.2} rad", self.angle));
        canvas.text(format!("cloth turned    {:8.2} rad", self.corner_angle));
        canvas.text(format!("deepest sink    {:8.1} mm", self.sink() * 1e3));
        canvas.text(format!(
            "stretch now     {:8.2} %",
            self.stretch_now * 100.0
        ));
        canvas.text(format!(
            "largest so far  {:8.2} %  cap {:.0} %",
            self.worst_stretch * 100.0,
            STRAIN_LIMIT * 100.0
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.state.particle_q.host()?.iter().all(|p| p.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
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
            Check::at_least(
                "cloth corner turns with the table",
                self.corner_angle,
                0.5 * self.angle,
                "rad",
            ),
        ]
    }
}
