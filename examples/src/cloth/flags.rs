use crate::harness::prelude::*;
use molla_core::WorldId;
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "flags",
    about: "Three VBD banners of the same FEM membrane and mass, clamped in a split horizontal pole and released flat; plate bending rigidity 0.01, 0.25 and 2 N m.",
    look_for: "the limp banner swings down and hangs, the middle one bends into a deep curve, the stiff one bobs and holds out like a board; none of them stretch.",
    view: View::Orbit {
        start: camera([0.4, 1.1, 0.25], 3.6, 1.1, 0.18),
        rate: 0.02,
    },
    seconds: 10.0,
    budget: BUDGET,
    gpu: false,
    build,
};

const LENGTH: f64 = 0.8;
const HEIGHT: f64 = 0.5;
const NX: u32 = 17;
const NY: u32 = 11;
const POLE_TOP: f64 = 1.5;
const SPACING: f64 = 1.0;
const RIGIDITY: [f64; 3] = [0.01, 0.25, 2.0];
const FRAME_DT: f64 = 1.0 / 60.0;

struct Flags {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    grids: Vec<ClothGrid>,
    triangles: Vec<[usize; 3]>,
    worst_stretch: f64,
    time: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.3);
    let mut grids = Vec::new();
    for (k, &rigidity) in RIGIDITY.iter().enumerate() {
        let z = (k as f64 - 1.0) * SPACING;
        let material = ClothMaterial::neo_hookean(2.0e6, 0.3, 4.0e-4, 0.2)?
            .with_bending(rigidity)
            .with_max_stretch(0.02)
            .with_viscosity(2.0e4);
        let grid = b.add_cloth_sheet(
            Vec3::new(0.0, POLE_TOP, z),
            Vec3::X * LENGTH,
            Vec3::new(0.0, 0.0, HEIGHT),
            NX,
            NY,
            material,
            0.01,
            WorldId(0),
        )?;
        for j in 0..NY {
            b.pin_particle(grid.particle(0, j));
            b.pin_particle(grid.particle(1, j));
        }
        grids.push(grid);
    }
    let model = b.build()?;
    let mut triangles = Vec::new();
    for grid in &grids {
        for j in 0..NY - 1 {
            for i in 0..NX - 1 {
                let [a, bb, c, d] = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    .map(|(x, y)| grid.particle(x, y) as usize);
                triangles.push([a, bb, c]);
                triangles.push([a, c, d]);
            }
        }
    }
    Ok(Box::new(Flags {
        state: model.state()?,
        next: model.state()?,
        control: model.control(),
        model,
        contacts: Contacts::with_capacity(1),
        solver: VbdSolver::new_cpu().with_iterations(12).with_substeps(8),
        grids,
        triangles,
        worst_stretch: 0.0,
        time: 0.0,
    }))
}

impl Flags {
    fn points(&self) -> Vec<Vec3> {
        self.state
            .particle_q
            .host()
            .map(<[Vec3]>::to_vec)
            .unwrap_or_default()
    }

    /// Height drop of the free edge's middle node below the pole top, per flag.
    fn droop(&self, points: &[Vec3], k: usize) -> f64 {
        POLE_TOP - points[self.grids[k].particle(NX - 1, NY / 2) as usize].y
    }

    fn stretch(&self, points: &[Vec3]) -> f64 {
        let dx = LENGTH / f64::from(NX - 1);
        let mut worst: f64 = 0.0;
        for grid in &self.grids {
            for j in 0..NY {
                for i in 0..NX - 1 {
                    let a = points[grid.particle(i, j) as usize];
                    let c = points[grid.particle(i + 1, j) as usize];
                    worst = worst.max((a - c).length() / dx - 1.0);
                }
            }
        }
        worst
    }
}

impl Scene for Flags {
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
        let points = self.points();
        self.worst_stretch = self.worst_stretch.max(self.stretch(&points));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let points = self.points();
        let colours = [palette::SKY, palette::AMBER, palette::LIME];
        let per_flag = self.triangles.len() / self.grids.len();
        for (k, colour) in colours.iter().enumerate() {
            canvas.surface(
                &points,
                &self.triangles[k * per_flag..(k + 1) * per_flag],
                *colour,
            );
        }
        let (near, far) = (-SPACING - 0.15, SPACING + HEIGHT + 0.15);
        canvas.cylinder(
            Vec3::new(0.0, POLE_TOP, near),
            Vec3::new(0.0, POLE_TOP, far),
            0.02,
            palette::STEEL,
        );
        for z in [near, far] {
            canvas.cylinder(
                Vec3::new(0.0, 0.0, z),
                Vec3::new(0.0, POLE_TOP, z),
                0.03,
                palette::GRAPHITE,
            );
        }
        for (k, rigidity) in RIGIDITY.iter().enumerate() {
            canvas.text(format!(
                "D {rigidity:6.3} N m   droop {:6.0} mm",
                self.droop(&points, k) * 1e3
            ));
        }
        canvas.text(format!(
            "worst edge stretch {:6.2} %",
            self.stretch(&points) * 100.0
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
        let points = self.points();
        let droop: Vec<f64> = (0..3).map(|k| self.droop(&points, k)).collect();
        vec![
            Check::at_least(
                "limp flag droops more than the middle one",
                droop[0] - droop[1],
                0.05,
                "m",
            ),
            Check::at_least(
                "middle flag droops more than the stiff one",
                droop[1] - droop[2],
                0.05,
                "m",
            ),
            Check::at_most("worst edge stretch", self.worst_stretch * 100.0, 2.5, "%"),
        ]
    }
}
