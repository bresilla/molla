use crate::harness::prelude::*;
use molla_core::WorldId;
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "hammock",
    about: "A 1 kg box dropped into a viscous VBD cloth hammock pinned along two bars; box and cloth exchange contact forces both ways.",
    look_for: "the cloth sags and wraps under the box, the box decelerates and is held by the cloth instead of falling through.",
    view: View::Fixed(camera([0.0, 0.5, 0.0], 1.35, 0.35, 0.12)),
    seconds: 8.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const SIZE: f64 = 0.6;
const NODES: u32 = 13;
const HEIGHT: f64 = 0.6;
const HALF: f64 = 0.1;
const MASS: f64 = 1.0;
const FRAME_DT: f64 = 1.0 / 60.0;
const VISCOSITY: f64 = 1.0e5;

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
    time: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.5);
    let material = ClothMaterial::neo_hookean(2.0e6, 0.3, 1.0e-3, 0.5)?.with_viscosity(VISCOSITY);
    let grid = b.add_cloth_sheet(
        Vec3::new(-SIZE / 2.0, HEIGHT, -SIZE / 2.0),
        Vec3::X * SIZE,
        Vec3::Z * SIZE,
        NODES,
        NODES,
        material,
        0.01,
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
    Ok(Box::new(Hammock {
        state: model.state()?,
        next: model.state()?,
        control: model.control(),
        model,
        contacts: Contacts::with_capacity(1),
        solver: VbdSolver::new_cpu()
            .with_iterations(20)
            .with_substeps(8)
            .with_contact_stiffness(5.0e4)
            .with_contact_damping(20.0),
        triangles,
        grid,
        body: body.index(),
        lowest_gap: f64::INFINITY,
        time: 0.0,
    }))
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
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let points = self.points();
        canvas.surface(
            &points,
            &self.triangles,
            palette::mix(palette::TEAL, palette::LIME, 0.3),
        );
        canvas.cuboid(self.pose(), Vec3::splat(HALF), palette::cycle(1));
        let end = SIZE / 2.0 + 0.04;
        for x in [-SIZE / 2.0, SIZE / 2.0] {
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
                    palette::STEEL,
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
            "cloth sag       {:8.1} mm",
            (HEIGHT - self.centre_y()) * 1e3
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
            Check::at_least("cloth sag", (HEIGHT - self.centre_y()) * 1e3, 20.0, "mm"),
        ]
    }
}
