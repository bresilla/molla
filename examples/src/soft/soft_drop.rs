use crate::harness::prelude::*;
use crate::harness::soft::{SoftWorld, SolidBlock, uniaxial_stretch};
use molla_core::BodyId;
use molla_sim::{ModelBuilder, TetMaterial, TetViscosity};
use molla_solvers::VbdSolver;

pub const SPEC: Spec = Spec {
    name: "soft_drop",
    about: "Five cubes, from very soft to hard, fall together. Each ring marks the height its own weight should leave.",
    look_for: "the softest cube flattens and wobbles, the hardest barely gives; each comes to rest level with the ring on its pin. The cubes have a Young's modulus of 8, 20, 60, 200 and 1000 kPa. The checks compare all five heights over the last second with the theory of a block under its own weight.",
    view: View::Orbit {
        start: camera([0.17, 0.3, 0.0], 2.5, -0.15, 0.62),
        rate: 0.024,
    },
    seconds: 5.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const SIDE: f64 = 0.3;
const CELLS: u32 = 5;
const DENSITY: f64 = 1000.0;
const YOUNG: [f64; 5] = [8.0e3, 2.0e4, 6.0e4, 2.0e5, 1.0e6];
const POISSON: f64 = 0.35;
const SPACING: f64 = 0.34;
const ROW_GAP: f64 = 0.56;
/// Distance of each height pin from the drop point, clear of where the cube comes to rest.
const PINS: [f64; 5] = [0.27, 0.27, 0.27, 0.55, 0.58];
const DROP: f64 = 0.55;
const RADIUS: f64 = 0.004;
const CONTACT: f64 = 1.0e5;
/// Damping ratio of the first axial mode.
const DAMPING: f64 = 0.1;
const SETTLED_FROM: f64 = 4.0;
const DT: f64 = 1.0 / 480.0;
/// Positive nodes and weights of the six-point Gauss rule on -1..1.
const GAUSS: [(f64, f64); 3] = [
    (0.238_619_186_083_196_9, 0.467_913_934_572_691_04),
    (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (0.932_469_514_203_152, 0.171_324_492_379_170_36),
];

struct SoftDrop {
    world: SoftWorld,
    blocks: Vec<SolidBlock>,
    theory: Vec<f64>,
    settled: Vec<f64>,
    samples: usize,
}

/// Height of a cube standing on a slick floor under its own weight: the uniaxial law
/// `P(stretch) = -rho g (H - Z)` integrated over the reference height.
fn standing_height(material: &TetMaterial) -> Result<f64> {
    GAUSS
        .iter()
        .flat_map(|&(at, weight)| {
            [
                (0.5 - 0.5 * at, 0.5 * weight),
                (0.5 + 0.5 * at, 0.5 * weight),
            ]
        })
        .map(|(at, weight)| {
            Ok(SIDE * weight * uniaxial_stretch(material, -DENSITY * 9.81 * SIDE * at)?)
        })
        .sum()
}

/// Floor position of cube `k`, in two staggered rows.
fn place(k: usize) -> Vec3 {
    let row = if k.is_multiple_of(2) { 0.5 } else { -0.5 };
    Vec3::new((k as f64 - 2.0) * SPACING, 0.0, row * ROW_GAP)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    let mut blocks = Vec::new();
    let mut theory = Vec::new();
    for (k, &young) in YOUNG.iter().enumerate() {
        let rate = std::f64::consts::FRAC_PI_2 / SIDE * (young / DENSITY).sqrt();
        let material = TetMaterial::neo_hookean(young, POISSON)?.with_viscosity(TetViscosity {
            shear: 2.0 * DAMPING * young / rate / 3.0,
            bulk: 0.0,
        });
        let place = place(k);
        let tilt =
            Quat::from_rotation_y(0.35) * Quat::from_rotation_z(0.2) * Quat::from_rotation_x(0.14);
        let pose = Transform::new(place + Vec3::Y * (DROP + 0.5 * SIDE), tilt);
        blocks.push(SolidBlock::add(
            &mut b,
            pose,
            Vec3::splat(SIDE),
            [CELLS; 3],
            DENSITY,
            material,
            RADIUS,
        )?);
        theory.push(standing_height(&material)?);
    }
    let ground = b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    b.set_shape_material(ground, 0.1, 0.0)?;
    let solver = VbdSolver::new_cpu()
        .with_iterations(10)
        .with_contact_stiffness(CONTACT);
    Ok(Box::new(SoftDrop {
        world: SoftWorld::new(b.build()?, solver)?,
        settled: vec![0.0; blocks.len()],
        samples: 0,
        blocks,
        theory,
    }))
}

impl SoftDrop {
    /// Mean height of the top face over the mean height of the bottom one, whichever pair of
    /// faces is the vertical one.
    fn height(&self, k: usize) -> f64 {
        let (block, q) = (&self.blocks[k], self.world.points());
        (0..3)
            .map(|axis| {
                let mean = |end: u32| {
                    let mut total = 0.0;
                    for a in 0..=CELLS {
                        for c in 0..=CELLS {
                            let mut at = [end; 3];
                            (at[(axis + 1) % 3], at[(axis + 2) % 3]) = (a, c);
                            let edge = |n: u32| if n == 0 || n == CELLS { 0.5 } else { 1.0 };
                            total += edge(a) * edge(c) * q[block.node(at[0], at[1], at[2])].y;
                        }
                    }
                    total / f64::from(CELLS * CELLS)
                };
                (mean(CELLS) - mean(0)).abs()
            })
            .fold(0.0, f64::max)
    }
}

impl Scene for SoftDrop {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.world.step(DT)?;
        }
        let late = self.world.time > SETTLED_FROM;
        self.samples += usize::from(late);
        for k in 0..self.blocks.len() {
            let height = self.height(k);
            if late {
                self.settled[k] += height;
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let q = self.world.points();
        for (k, block) in self.blocks.iter().enumerate() {
            let colour = palette::mix(palette::TEAL, palette::VIOLET, k as f64 / 4.0);
            let line = palette::mix(colour, palette::IVORY, 0.55);
            canvas.block(block, q, 3, |axis, at| {
                let near = |x: f64| x.min(1.0 - x) < 0.07;
                let edge = (0..3).any(|a| a != axis && near(at[a]));
                if edge { line } else { colour }
            });
            let pin = place(k) + Vec3::X * PINS[k];
            canvas.cylinder(pin, pin + Vec3::Y * 0.4, 0.006, palette::CORAL);
            let mark = pin + Vec3::Y * self.theory[k];
            canvas.cylinder(
                mark - Vec3::Y * 0.006,
                mark + Vec3::Y * 0.006,
                0.026,
                palette::AMBER,
            );
        }
        for (name, k) in [("softest", 0), ("hardest", 4)] {
            canvas.text(format!(
                "{name} cube  {:3.0} mm high, in theory {:3.0} mm",
                1e3 * self.height(k),
                1e3 * self.theory[k]
            ));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.world.finite(),
            energy: None,
            clearance: Some(self.world.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let samples = self.samples.max(1) as f64;
        let mut checks: Vec<Check> = (0..self.blocks.len())
            .map(|k| {
                let gave = SIDE - self.settled[k] / samples;
                let expected = SIDE - self.theory[k];
                Check::at_most(
                    format!("{:.0} kPa: height off theory", YOUNG[k] / 1e3),
                    1e3 * (gave - expected).abs(),
                    3.0,
                    "mm",
                )
            })
            .collect();
        checks.push(Check::at_most(
            "fastest node at the end",
            self.world.fastest(),
            0.05,
            "m/s",
        ));
        checks
    }
}
