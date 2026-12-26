use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand};
use molla_granular::measure::deposit_front;
use molla_granular::{GranularConfig, GranularMaterial, MaterialId};

pub const SPEC: Spec = Spec {
    name: "sand_collapse",
    about: "A layered column of sand slumps into a wedge between smooth walls.",
    look_for: "the column slumps into a wedge; the runout lands near Lube et al. 2005, 1.9 a^(2/3) column widths.",
    view: View::Orbit {
        start: camera([0.16, 0.06, 0.03], 0.62, 0.3, 0.28),
        rate: 0.03,
    },
    seconds: 5.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.005;
const WIDTH: f32 = 0.06;
const ASPECT: f32 = 3.0;
const THICKNESS: f32 = 0.06;
const BANDS: u32 = 6;

struct Collapse {
    sand: Sand,
    energy0: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let height = ASPECT * WIDTH;
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [0.42, height + 0.02, THICKNESS]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 17;
    let material = GranularMaterial {
        friction_angle: 28.0,
        ..GranularMaterial::dry_sand()
    };
    let mut sand = Sand::new(cfg, material)?;
    let band = height / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        sand.world.spawn_box(
            [0.0, y, 0.0],
            [WIDTH, y + band, THICKNESS],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    sand.read()?;
    let energy0 = sand.energy();
    Ok(Box::new(Collapse { sand, energy0 }))
}

impl Collapse {
    /// Runout `(front - width) / width` of the deposit.
    fn runout(&self) -> f64 {
        let s = self.sand.world.config().particle_spacing();
        let per_column = (THICKNESS / s).round() as usize * (CELL / s).round() as usize;
        let front = deposit_front(&self.sand.points(), 0.0, CELL, per_column / 2);
        f64::from((front - WIDTH) / WIDTH)
    }
}

fn lube() -> f64 {
    1.9 * f64::from(ASPECT).powf(2.0 / 3.0)
}

impl Scene for Collapse {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.sand.step(dt)
    }

    fn draw(&self, canvas: &mut Canvas) {
        let h = f64::from(ASPECT * WIDTH);
        let t = f64::from(THICKNESS);
        canvas.cuboid(
            Transform::from_translation(Vec3::new(-0.004, 0.5 * h, 0.5 * t)),
            Vec3::new(0.004, 0.5 * h + 0.01, 0.5 * t),
            palette::CORAL,
        );
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.21, 0.5 * h, -0.003)),
            Vec3::new(0.215, 0.5 * h + 0.01, 0.003),
            palette::mix(palette::STEEL, palette::SKY, 0.35),
        );
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                detail: 8,
                ..Default::default()
            },
        );
        canvas.text(format!("runout / width {:6.2}", self.runout()));
        canvas.text(format!("expected       {:6.2}", lube()));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: Some(Energy {
                total: self.sand.energy(),
                scale: self.energy0,
            }),
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::within(
                "runout error vs Lube 2005",
                100.0 * (self.runout() / lube() - 1.0),
                25.0,
                "%",
            ),
            Check::at_most("fastest grain at the end", self.sand.fastest(), 0.05, "m/s"),
        ]
    }
}
