use crate::harness::prelude::*;
use crate::harness::soft::{Fabric, edges, sheet_triangles};
use molla_core::WorldId;
use molla_math::GRAVITY;
use molla_sim::{
    BodyParams, ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State,
};
use molla_solvers::barrier_contact::BarrierParams;
use molla_solvers::vbd_air::Air;
use molla_solvers::{BarrierSolver, Solver};

pub const SPEC: Spec = Spec {
    name: "hammock",
    about: "A 3 kg box is thrown into slack canvas between two bars. It swings from bar to bar and tips over as the canvas buckles.",
    look_for: "slowed twice, the box flies in towards the right bar, swings back and forth and tips far to one side in the canvas, which bends around its edges, hangs loose and buckles behind it; the swing dies down as it rubs. The canvas is 1.2 m by 0.7 m of 61 by 36 nodes, 300 g/m2, hung slack as an arc between bars 0.75 m apart. The box, 0.25 m wide, starts 12 cm above the lowest point at 1.6 m/s, tilted by 5 degrees. One barrier solve on the CPU moves box and canvas together at 240 steps a second, friction 0.5, in still air. Cotton canvas: a 25 kN/m membrane, the secant stiffness of a heavy canvas stretched about 2% at 500 gf/cm in a KES-FB1 tensile test (Kawabata 1980), Poisson 0.35, plate bending 5e-5 N m, near KES-FB2 values for canvas and denim (about 0.5 gf cm2/cm).",
    view: View::Fixed(camera([0.0, 0.35, 0.0], 1.55, -0.1, 0.18)),
    seconds: 8.0,
    limits: Limits {
        budget: 3600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const LENGTH: f64 = 1.2;
const WIDTH: f64 = 0.7;
const SPAN: f64 = 0.75;
const NX: u32 = 61;
const NY: u32 = 36;
/// Height (m) of the bars.
const BAR: f64 = 0.58;
const HALF: f64 = 0.125;
const MASS: f64 = 3.0;
/// Gap (m) between box and canvas at the start.
const DROP: f64 = 0.12;
/// Start (m) of the box beside the middle, and the speed (m/s) it is thrown at.
const ASIDE: Vec3 = Vec3::new(-0.06, 0.0, 0.02);
const THROW: f64 = 1.6;
const FRICTION: f64 = 0.5;
const DENSITY: f64 = 0.3;
const THICKNESS: f64 = 8.0e-4;
const MEMBRANE: f64 = 2.5e4;
const BENDING: f64 = 5.0e-5;
const STEP: f64 = 1.0 / 240.0;
const SLOW: f64 = 2.0;
const TIME_SLACK: f64 = 1.0e-9;
const HEM: f64 = 0.03;

struct Hammock {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: BarrierSolver,
    grid: ClothGrid,
    body: usize,
    edges: Vec<([usize; 2], f64)>,
    masses: Vec<f64>,
    solved: usize,
    clock: f64,
    /// Nodes and box before the last solver step.
    before: (Vec<Vec3>, Transform),
    /// Motion and height energy (J) at the start, and its largest rise above that.
    start: f64,
    gain: f64,
    stretch: f64,
    worst_stretch: f64,
    /// Smallest distance (m) between box and canvas.
    gap: f64,
    /// Farthest places (m) of the box towards the left and the right bar, and farthest across.
    reach: [f64; 3],
}

/// Half the angle of an arc of length `LENGTH` over the chord `SPAN`.
fn half_angle() -> f64 {
    let (mut low, mut high) = (1.0e-3, std::f64::consts::PI);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if middle.sin() / middle > SPAN / LENGTH {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

/// Point `p` of the flat canvas carried onto the arc it hangs in, lengths kept.
fn hung(p: Vec3) -> Vec3 {
    let half = half_angle();
    let radius = LENGTH / (2.0 * half);
    let angle = p.x / radius;
    let y = BAR - radius * (angle.cos() - half.cos());
    Vec3::new(radius * angle.sin(), y, p.z)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(MEMBRANE / THICKNESS, 0.35, THICKNESS, DENSITY)?
        .with_bending(BENDING);
    let grid = b.add_cloth_sheet(
        Vec3::new(-LENGTH / 2.0, BAR, -WIDTH / 2.0),
        Vec3::X * LENGTH,
        Vec3::Z * WIDTH,
        NX,
        NY,
        material,
        0.003,
        WorldId(0),
    )?;
    b.set_cloth_friction(grid.mesh, FRICTION);
    for j in 0..NY {
        b.pin_particle(grid.particle(0, j));
        b.pin_particle(grid.particle(NX - 1, j));
    }
    let inertia = MASS * (2.0 * HALF).powi(2) / 6.0;
    let lowest = hung(Vec3::ZERO).y;
    let body = b.add_body(
        BodyParams::new()
            .with_mass(MASS)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(inertia)))
            .with_pose(Transform::new(
                ASIDE + Vec3::Y * (lowest + DROP + HALF),
                Quat::from_rotation_y(0.21) * Quat::from_rotation_z(-0.087),
            )),
    );
    let shape = b.add_shape_box(body, Vec3::splat(HALF), Transform::IDENTITY)?;
    b.set_shape_material(shape, FRICTION, 0.0)?;
    let model = b.build()?;
    let q = model.initial_particle_q.host()?;
    let edges = edges(&sheet_triangles(&grid))
        .into_iter()
        .map(|[a, b]| ([a, b], q[a].distance(q[b])))
        .collect();
    let mut state = model.state()?;
    for p in state.particle_q.host_mut()? {
        *p = hung(*p);
    }
    state.body_qd.host_mut()?[body.index()].linear = Vec3::X * THROW;
    let mut scene = Hammock {
        before: (
            state.particle_q.host()?.to_vec(),
            state.body_q.host()?[body.index()],
        ),
        state,
        next: model.state()?,
        control: model.control(),
        contacts: Contacts::with_capacity(4),
        solver: BarrierSolver::new()
            .with_params(BarrierParams {
                dhat: 3.0e-3,
                newton_tol: 1.0e-2,
                cg_tol: 1.0e-3,
                max_newton_iters: 300,
                ..BarrierParams::default()
            })
            .with_air(Air::new(Vec3::ZERO)),
        grid,
        body: body.index(),
        edges,
        masses: model.particle_mass.host()?.to_vec(),
        model,
        solved: 0,
        clock: 0.0,
        start: 0.0,
        gain: f64::NEG_INFINITY,
        stretch: 0.0,
        worst_stretch: 0.0,
        gap: f64::INFINITY,
        reach: [0.0; 3],
    };
    scene.start = scene.energy()?;
    Ok(Box::new(scene))
}

impl Hammock {
    /// Energy (J) of motion and height of canvas and box, without what the canvas stores.
    fn energy(&self) -> Result<f64> {
        let q = self.state.particle_q.host()?;
        let v = self.state.particle_qd.host()?;
        let pose = self.state.body_q.host()?[self.body];
        let twist = self.state.body_qd.host()?[self.body];
        let of = |m: f64, v: Vec3, y: f64| m * (0.5 * v.length_squared() + GRAVITY * y);
        let canvas: f64 = (0..q.len()).map(|i| of(self.masses[i], v[i], q[i].y)).sum();
        let inertia = MASS * (2.0 * HALF).powi(2) / 6.0;
        let turning = 0.5 * inertia * twist.angular.length_squared();
        Ok(canvas + of(MASS, twist.linear, pose.position.y) + turning)
    }

    fn pose(&self) -> Transform {
        self.state
            .body_q
            .host()
            .map_or(Transform::IDENTITY, |q| q[self.body])
    }

    fn speed(&self) -> f64 {
        self.state
            .body_qd
            .host()
            .map_or(f64::NAN, |v| v[self.body].linear.length())
    }

    /// Angle (degrees) between the box's upright axis and the vertical.
    fn tilt(&self) -> f64 {
        let up = self.pose().rotation * Vec3::Y;
        up.y.clamp(-1.0, 1.0).acos().to_degrees()
    }

    fn solve(&mut self) -> Result<()> {
        self.before = (self.state.particle_q.host()?.to_vec(), self.pose());
        Solver::step(
            &mut self.solver,
            &self.model,
            &self.state,
            &self.control,
            &self.contacts,
            STEP,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        self.solved += 1;
        let q = self.state.particle_q.host()?;
        self.stretch = self
            .edges
            .iter()
            .map(|&([a, b], rest)| q[a].distance(q[b]) / rest - 1.0)
            .fold(0.0, f64::max);
        self.worst_stretch = self.worst_stretch.max(self.stretch);
        self.gain = self.gain.max(self.energy()? - self.start);
        self.gap = self.gap.min(self.solver.last_min_gap);
        let at = self.pose().position;
        for (reach, now) in self.reach.iter_mut().zip([-at.x, at.x, at.z.abs()]) {
            *reach = reach.max(now);
        }
        Ok(())
    }
}

impl Scene for Hammock {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.clock += dt;
        while self.solved as f64 * STEP < self.clock - TIME_SLACK {
            self.solve()?;
        }
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        SLOW
    }

    fn draw(&self, canvas: &mut Canvas) {
        let share = (1.0 - (self.solved as f64 - self.clock / STEP)).clamp(0.0, 1.0);
        let Ok(now) = self.state.particle_q.host() else {
            return;
        };
        let points: Vec<Vec3> = self
            .before
            .0
            .iter()
            .zip(now)
            .map(|(a, b)| a.lerp(*b, share))
            .collect();
        let look = Fabric {
            refine: 3,
            thickness: 0.003,
            colour: &|u, v, _| {
                let rim = (u.min(1.0 - u) * LENGTH).min(v.min(1.0 - v) * WIDTH) < HEM;
                if rim { palette::IVORY } else { palette::SKY }
            },
        };
        canvas.cloth_grid(&self.grid, &points, &look);
        let (from, to) = (self.before.1, self.pose());
        let pose = Transform::new(
            from.position.lerp(to.position, share),
            from.rotation.slerp(to.rotation, share),
        );
        canvas.cuboid(pose, Vec3::splat(HALF), palette::CORAL);
        let end = WIDTH / 2.0 + 0.05;
        for x in [-SPAN / 2.0, SPAN / 2.0] {
            let bar = [-end, end].map(|z| Vec3::new(x, BAR, z));
            canvas.capsule(bar[0], bar[1], 0.014, palette::AMBER);
            for top in bar {
                canvas.cylinder(top.with_y(0.0), top, 0.014, palette::VIOLET);
            }
        }
        canvas.text(format!("box speed    {:6.2} m/s", self.speed()));
        canvas.text(format!("box tilt     {:6.1} deg", self.tilt()));
        canvas.text(format!("stretch now  {:6.2} %", self.stretch * 100.0));
        canvas.text(format!("slow motion, {SLOW:.0} times"));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.state.particle_q.host()?.iter().all(|p| p.is_finite())
            && self.pose().position.is_finite();
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_least("smallest gap of box and canvas", self.gap * 1e3, 0.0, "mm"),
            Check::at_most(
                "energy of motion and height gained, without the canvas stretch",
                self.gain,
                0.0,
                "J",
            ),
            Check::at_least("swing towards the left bar", self.reach[0], 0.15, "m"),
            Check::at_least("swing towards the right bar", self.reach[1], 0.15, "m"),
            Check::at_most(
                "box off the middle across the canvas",
                self.reach[2],
                WIDTH / 2.0 - HALF,
                "m",
            ),
            Check::at_most(
                "largest stretch on landing",
                self.worst_stretch * 100.0,
                8.0,
                "%",
            ),
            Check::at_most("stretch at the end", self.stretch * 100.0, 3.5, "%"),
        ]
    }
}
