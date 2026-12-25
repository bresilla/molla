use crate::harness::prelude::*;
use molla_core::{BodyId, WorldId};
use molla_sim::{
    BodyFlags, BodyParams, ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State,
};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "cloth_table",
    about: "A VBD tablecloth (FEM membrane, plate bending, Coulomb friction) dropped on a round table that turns at 0.8 rad/s.",
    look_for: "the cloth drapes over the edge in folds, then turns with the table top through friction instead of sliding off or sinking in.",
    view: View::Orbit {
        start: camera([0.0, 0.55, 0.0], 2.6, 0.4, 0.42),
        rate: 0.03,
    },
    seconds: 10.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const NODES: u32 = 21;
const SIZE: f64 = 1.3;
const TOP_RADIUS: f64 = 0.42;
const TOP_HALF: f64 = 0.02;
const TABLE_Y: f64 = 0.7;
const SPIN: f64 = 0.8;
const SPIN_START: f64 = 2.0;
const FRAME_DT: f64 = 1.0 / 60.0;

struct ClothTable {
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
    corner_angle: f64,
    corner_start: Option<f64>,
}

fn spin_rate(time: f64) -> f64 {
    SPIN * ((time - SPIN_START) / 1.5).clamp(0.0, 1.0)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.2);
    let material = ClothMaterial::neo_hookean(5.0e4, 0.3, 5.0e-4, 0.25)?
        .with_bending(2.0e-4)
        .with_viscosity(5.0e2);
    let grid = b.add_cloth_sheet(
        Vec3::new(-SIZE / 2.0, TABLE_Y + 0.1, -SIZE / 2.0),
        Vec3::X * SIZE,
        Vec3::Z * SIZE,
        NODES,
        NODES,
        material,
        0.008,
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
    let model = b.build()?;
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
    Ok(Box::new(ClothTable {
        state: model.state()?,
        next: model.state()?,
        control: model.control(),
        model,
        contacts: Contacts::with_capacity(1),
        solver: VbdSolver::new_cpu()
            .with_iterations(12)
            .with_substeps(6)
            .with_contact_stiffness(2.0e4)
            .with_contact_damping(2.0)
            .with_friction_epsilon(2.0e-3),
        triangles,
        grid,
        centre,
        table: table.index(),
        angle: 0.0,
        time: 0.0,
        worst_sink: 0.0,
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
            self.state.body_q.host_mut()?[self.table] = self.pose();
            self.state.body_qd.host_mut()?[self.table] = SpatialVector {
                linear: Vec3::ZERO,
                angular: Vec3::Y * omega,
            };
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
        self.worst_sink = self.worst_sink.max(self.sink());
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
        canvas.surface(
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
        canvas.cylinder(Vec3::ZERO, pose.position, 0.05, palette::STEEL);
        let mark = pose.position + pose.rotation * Vec3::new(TOP_RADIUS * 0.8, TOP_HALF, 0.0);
        canvas.ball(mark, 0.025, palette::GRAPHITE);
        canvas.text(format!(
            "table spin      {:8.2} rad/s",
            spin_rate(self.time)
        ));
        canvas.text(format!("table turned    {:8.2} rad", self.angle));
        canvas.text(format!("cloth turned    {:8.2} rad", self.corner_angle));
        canvas.text(format!("deepest sink    {:8.1} mm", self.sink() * 1e3));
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
            Check::at_least(
                "cloth corner turns with the table",
                self.corner_angle,
                0.5 * self.angle,
                "rad",
            ),
        ]
    }
}
