use crate::harness::prelude::*;
use molla_core::WorldId;
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::vbd_air::Air;
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "hammock",
    about: "A box drops into a slack canvas hammock that catches and holds it",
    look_for: "the slack cloth takes the box, deepens and wraps under it in soft creases, the box decelerates and is held by the cloth instead of falling through and comes to rest on it; the HUD shows the worst edge stretch so far. The box weighs 1 kg; the hammock is a VBD canvas of 64 by 64 nodes, a 60 cm square hung slack between two bars 54 cm apart as an unstretched arc 114 mm deep, and box and cloth exchange contact forces both ways. Cotton canvas at 300 g/m2: a 25 kN/m membrane, the secant stiffness of a heavy canvas stretched about 2% at 500 gf/cm in a KES-FB1 tensile test (Kawabata 1980), Poisson 0.35, plate bending 5e-5 N m, near KES-FB2 values for canvas and denim (about 0.5 gf cm2/cm), and quadratic drag in still air (density 1.225 kg/m3, normal coefficient 1.2).",
    view: View::Fixed(camera([0.0, 0.5, 0.0], 1.35, 0.35, 0.12)),
    seconds: 8.0,
    limits: Limits {
        budget: 600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const SIZE: f64 = 0.6;
const ARC: f64 = 0.8;
const NODES: u32 = 64;
const HEIGHT: f64 = 0.6;
const HALF: f64 = 0.1;
const MASS: f64 = 1.0;
const FRAME_DT: f64 = 1.0 / 60.0;
const AREAL_DENSITY: f64 = 0.3;
const THICKNESS: f64 = 8.0e-4;
const MEMBRANE: f64 = 2.5e4;
const BENDING: f64 = 5.0e-5;

struct Hammock {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    triangles: Vec<[usize; 3]>,
    grid: ClothGrid,
    body: usize,
    lowest_gap: f64,
    unloaded_centre: f64,
    edges: Vec<([usize; 2], f64)>,
    worst_stretch: f64,
    time: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    let material =
        ClothMaterial::neo_hookean(MEMBRANE / THICKNESS, 0.35, THICKNESS, AREAL_DENSITY)?
            .with_bending(BENDING);
    let grid = b.add_cloth_sheet(
        Vec3::new(-SIZE / 2.0, HEIGHT, -SIZE / 2.0),
        Vec3::X * SIZE,
        Vec3::Z * SIZE,
        NODES,
        NODES,
        material,
        0.006,
        WorldId(0),
    )?;
    for iy in 0..NODES {
        b.pin_particle(grid.particle(0, iy));
        b.pin_particle(grid.particle(NODES - 1, iy));
    }
    let inertia = MASS * (2.0 * HALF).powi(2) / 6.0;
    let body = b.add_body(
        molla_sim::BodyParams::new()
            .with_mass(MASS)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(inertia)))
            .with_pose(Transform::new(
                Vec3::new(0.05, HEIGHT + 0.45, 0.0),
                Quat::from_rotation_z(0.3) * Quat::from_rotation_x(0.2),
            )),
    );
    b.add_shape_box(body, Vec3::splat(HALF), Transform::IDENTITY)?;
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
    let q = model.initial_particle_q.host()?;
    let edges = triangles
        .iter()
        .flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
        .map(|[a, b]| ([a, b], q[a].distance(q[b])))
        .collect();
    let mut state = model.state()?;
    for p in state.particle_q.host_mut()? {
        *p = hung(*p);
    }
    let unloaded_centre = hung(Vec3::new(0.0, HEIGHT, 0.0)).y;
    Ok(Box::new(Hammock {
        state,
        next: model.state()?,
        control: model.control(),
        model,
        contacts: Contacts::with_capacity(1),
        solver: VbdSolver::new_cpu()
            .with_iterations(10)
            .with_substeps(4)
            .with_stretch_limit_sweeps(0)
            .with_contact_stiffness(5.0e4)
            .with_contact_damping(20.0)
            .with_air(Air::new(Vec3::ZERO)),
        triangles,
        grid,
        body: body.index(),
        lowest_gap: f64::INFINITY,
        unloaded_centre,
        edges,
        worst_stretch: 0.0,
        time: 0.0,
    }))
}

/// Radius of the arc of length `SIZE` the cloth hangs in.
fn radius() -> f64 {
    SIZE / (2.0 * ARC)
}

/// Half the distance between the bars.
fn half_span() -> f64 {
    radius() * ARC.sin()
}

/// Point `p` of the flat sheet carried onto the hanging arc, lengths kept.
fn hung(p: Vec3) -> Vec3 {
    let (r, angle) = (radius(), p.x / radius());
    Vec3::new(r * angle.sin(), HEIGHT - r * (angle.cos() - ARC.cos()), p.z)
}

impl Hammock {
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

    fn stretch(&self) -> f64 {
        let points = self.points();
        self.edges
            .iter()
            .map(|&([a, b], rest)| points[a].distance(points[b]) / rest - 1.0)
            .fold(0.0, f64::max)
    }

    fn centre_y(&self) -> f64 {
        let points = self.points();
        points[self.grid.particle(NODES / 2, NODES / 2) as usize].y
    }
}

impl Scene for Hammock {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / FRAME_DT).round() as usize {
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
        if self.time > 1.0 {
            let gap = self.pose().position.y - self.centre_y();
            self.lowest_gap = self.lowest_gap.min(gap);
        }
        self.worst_stretch = self.worst_stretch.max(self.stretch());
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::TABLE_TOP);
        let points = self.points();
        canvas.fabric(
            &points,
            &self.triangles,
            palette::mix(palette::TEAL, palette::LIME, 0.3),
        );
        canvas.cuboid(self.pose(), Vec3::splat(HALF), palette::cycle(1));
        let end = SIZE / 2.0 + 0.04;
        for x in [-half_span(), half_span()] {
            canvas.cylinder(
                Vec3::new(x, HEIGHT, -end),
                Vec3::new(x, HEIGHT, end),
                0.012,
                palette::STEEL,
            );
            for z in [-end, end] {
                canvas.cylinder(
                    Vec3::new(x, 0.0, z),
                    Vec3::new(x, HEIGHT, z),
                    0.015,
                    palette::VIOLET,
                );
            }
        }
        let v = self
            .state
            .body_qd
            .host()
            .map_or(Vec3::ZERO, |v| v[self.body].linear);
        canvas.text(format!("box height      {:8.3} m", self.pose().position.y));
        canvas.text(format!("box speed       {:8.3} m/s", v.length()));
        canvas.text(format!(
            "box sinks cloth {:8.1} mm",
            (self.unloaded_centre - self.centre_y()) * 1e3
        ));
        canvas.text(format!(
            "worst stretch   {:8.2} %",
            self.worst_stretch * 100.0
        ));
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
                "box centre above cloth centre after 1 s",
                self.lowest_gap * 1e3,
                0.5 * HALF * 1e3,
                "mm",
            ),
            Check::at_most(
                "box centre over cloth centre at the end, within the box's half diagonal",
                (self.pose().position.y - self.centre_y()) * 1e3,
                3.0_f64.sqrt() * HALF * 1e3,
                "mm",
            ),
        ]
    }
}
