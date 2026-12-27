use crate::harness::prelude::*;
use crate::harness::soft::Fabric;
use molla_core::WorldId;
use molla_math::GRAVITY;
use molla_sim::{ClothGrid, ClothMeshId, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "cloth_swing",
    about: "Two equal ribbons swing. The usual calculation swallows the blue one's energy; the yellow one keeps most of its own.",
    look_for: "the blue ribbon swings lower each time and its whip dies out, because the plain time step quietly takes energy away; the yellow one, corrected after every small step, keeps whipping up past level. The panel shows how much of its swing energy each ribbon has lost, counting motion, height and stretch. Each ribbon is 60 cm by 8 cm of 40 by 6 nodes, 120 g on 1 kN/m springs, hinged along one end and let go level, on the CPU VBD at 8 substeps of 80 iterations, with no air. The blue one runs plain implicit Euler. The yellow one sets the speed of its nodes after every substep to the kinetic energy that the work of the forces leaves, and carries on what one correction may not reach. It measures that work along straight paths, so it still loses about 1 % of its swing energy a second.",
    view: View::Orbit {
        start: camera([0.0, 0.46, 0.0], 1.54, 0.6, 0.3),
        rate: 0.015,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const LENGTH: f64 = 0.6;
const WIDTH: f64 = 0.08;
const NX: u32 = 40;
const NY: u32 = 6;
/// Mass (kg) of a node.
const MASS: f64 = 0.12 / (NX * NY) as f64;
const COMPLIANCE: f64 = 1.0e-3;
const HINGE: f64 = 1.0;
const APART: f64 = 0.3;
/// Height of the hinges in the picture; no force depends on it.
const DRAWN_HINGE: f64 = 0.7;
const FRAME_DT: f64 = 1.0 / 60.0;
const SUBSTEPS: usize = 8;

struct Ribbon {
    state: State,
    next: State,
    solver: VbdSolver,
    /// Largest share of the drop lost or gained over the run.
    worst_loss: f64,
    projected: u32,
    clamped: u32,
}

struct ClothSwing {
    model: Model,
    control: Control,
    contacts: Contacts,
    ribbons: [Ribbon; 2],
    grid: ClothGrid,
    start: f64,
    drop: f64,
}

fn ribbon(model: &Model, projection: bool) -> Result<Ribbon> {
    Ok(Ribbon {
        state: model.state()?,
        next: model.state()?,
        solver: VbdSolver::new_cpu()
            .with_iterations(80)
            .with_substeps(SUBSTEPS)
            .with_energy_projection(projection),
        worst_loss: 0.0,
        projected: 0,
        clamped: 0,
    })
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    let (first, _, _) = b.add_cloth_grid(
        Vec3::new(0.0, HINGE, -WIDTH / 2.0),
        Vec3::X * LENGTH,
        Vec3::Z * WIDTH,
        NX,
        NY,
        MASS,
        0.004,
        COMPLIANCE,
        1.5,
        WorldId(0),
    );
    for j in 0..NY {
        b.pin_particle(first + j * NX);
    }
    let model = b.build()?;
    let ribbons = [ribbon(&model, false)?, ribbon(&model, true)?];
    let start = energy(&model, &ribbons[0].state)?;
    let free = f64::from((NX - 1) * NY);
    Ok(Box::new(ClothSwing {
        control: model.control(),
        contacts: Contacts::with_capacity(1),
        ribbons,
        grid: ClothGrid {
            mesh: ClothMeshId(0),
            first,
            nx: NX,
            ny: NY,
        },
        start,
        drop: free * MASS * GRAVITY * LENGTH / 2.0,
        model,
    }))
}

/// Kinetic, gravity and spring energy of `state`, the springs at `1 / compliance`.
fn energy(model: &Model, state: &State) -> Result<f64> {
    let (q, v) = (state.particle_q.host()?, state.particle_qd.host()?);
    let inv_mass = model.particle_inv_mass.host()?;
    let mut e = 0.0;
    for i in 0..q.len() {
        if inv_mass[i] > 0.0 {
            let m = 1.0 / inv_mass[i];
            e += 0.5 * m * v[i].length_squared() + m * GRAVITY * q[i].y;
        }
    }
    let (a, b) = (model.spring_a.host()?, model.spring_b.host()?);
    let (rest, compliance) = (
        model.spring_rest_length.host()?,
        model.spring_compliance.host()?,
    );
    for s in 0..a.len() {
        let stretch = q[a[s] as usize].distance(q[b[s] as usize]) - rest[s];
        e += 0.5 * stretch * stretch / compliance[s];
    }
    Ok(e)
}

impl ClothSwing {
    /// Share of the drop `ribbon` has lost since the level start.
    fn loss(&self, ribbon: &Ribbon) -> f64 {
        energy(&self.model, &ribbon.state).map_or(f64::NAN, |e| (self.start - e) / self.drop)
    }
}

impl Scene for ClothSwing {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / FRAME_DT).round() as usize {
            for k in 0..2 {
                let ribbon = &mut self.ribbons[k];
                Solver::step(
                    &mut ribbon.solver,
                    &self.model,
                    &ribbon.state,
                    &self.control,
                    &self.contacts,
                    FRAME_DT,
                    &mut ribbon.next,
                )?;
                std::mem::swap(&mut ribbon.state, &mut ribbon.next);
                let stats = ribbon.solver.read_stats()?;
                ribbon.projected += stats.projected;
                ribbon.clamped += stats.clamped;
                let loss = self.loss(&self.ribbons[k]);
                let ribbon = &mut self.ribbons[k];
                ribbon.worst_loss = ribbon.worst_loss.max(loss.abs());
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let colours = [palette::SKY, palette::AMBER];
        let names = ["blue ribbon", "yellow ribbon"];
        for (k, ribbon) in self.ribbons.iter().enumerate() {
            let shift = Vec3::new(0.0, DRAWN_HINGE - HINGE, APART * (0.5 - k as f64));
            let points: Vec<Vec3> = ribbon
                .state
                .particle_q
                .host()
                .map(|q| q.iter().map(|p| *p + shift).collect())
                .unwrap_or_default();
            let look = Fabric {
                refine: 3,
                thickness: 0.002,
                colour: &|_, v, _| {
                    let hem = v.min(1.0 - v) < 0.08;
                    if hem { palette::IVORY } else { colours[k] }
                },
            };
            canvas.cloth_grid(&self.grid, &points, &look);
            canvas.text(format!(
                "{:13}  lost {:5.1} % of its swing energy",
                names[k],
                self.loss(ribbon) * 100.0
            ));
        }
        let posts = [-1.0, 1.0].map(|side| Vec3::new(0.0, DRAWN_HINGE, side * (APART + 0.03)));
        canvas.capsule(posts[0], posts[1], 0.008, palette::VIOLET);
        for post in posts {
            canvas.cylinder(post.with_y(0.0), post, 0.01, palette::VIOLET);
        }
    }

    fn sample(&self) -> Result<Sample> {
        let mut finite = true;
        for ribbon in &self.ribbons {
            finite &= ribbon
                .state
                .particle_q
                .host()?
                .iter()
                .all(|p| p.is_finite());
        }
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let [plain, projected] = &self.ribbons;
        let substeps = f64::from((projected.projected + projected.clamped).max(1));
        vec![
            Check::at_least(
                "plain ribbon's energy lost by the end",
                self.loss(plain) * 100.0,
                70.0,
                "%",
            ),
            Check::at_most(
                "corrected ribbon's worst energy change",
                projected.worst_loss * 100.0,
                15.0,
                "%",
            ),
            Check::at_most(
                "corrections cut short",
                f64::from(projected.clamped) / substeps * 100.0,
                5.0,
                "%",
            ),
        ]
    }
}
