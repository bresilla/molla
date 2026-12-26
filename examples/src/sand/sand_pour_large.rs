use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand};
use molla_granular::measure::{heap_slope, radial_profile};
use molla_granular::{Emitter, EmitterId, GranularConfig, GranularMaterial};

pub const SPEC: Spec = Spec {
    name: "sand_pour_large",
    about: "Dry sand pours from a nozzle for 11 seconds, builds a banded cone and comes to rest.",
    look_for: "a wide banded cone that grows while the nozzle runs and then stands still at a flank angle near the 33 degree friction angle.",
    view: View::Orbit {
        start: camera([0.0, 0.13, 0.0], 1.05, 0.61, 0.36),
        rate: 0.105,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.008;
const NOZZLE: [f32; 3] = [0.0, 0.3, 0.0];
const RADIUS: f32 = 0.035;
/// Time the nozzle runs, and the length of each colour band (s).
const POUR: f64 = 11.0;
const BAND: f64 = 1.5;
const RINGS: usize = 70;

struct PourLarge {
    sand: Sand,
    time: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([-0.6, 0.0, -0.6], [0.6, 0.6, 0.6]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.6;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 700_000;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    sand.world.add_emitter(Emitter {
        jitter: 1.0,
        ..Emitter::new(NOZZLE, [0.0, -1.0, 0.0], RADIUS, 0.6)
    });
    Ok(Box::new(PourLarge { sand, time: 0.0 }))
}

impl PourLarge {
    fn flank(&self) -> Option<f64> {
        let spacing = self.sand.world.config().particle_spacing();
        let profile = radial_profile(&self.sand.points(), [0.0, 0.0], 0.0, CELL, RINGS);
        heap_slope(&profile, CELL, 2.0 * spacing, 0.3, 0.9).map(|s| f64::from(s.angle_deg))
    }
}

impl Scene for PourLarge {
    fn step(&mut self, dt: f64) -> Result<()> {
        if let Some(e) = self.sand.world.emitter_mut(EmitterId(0)) {
            e.enabled = self.time < POUR;
            e.tag = (self.time / BAND) as u32 % 2;
        }
        self.sand.step(dt)?;
        self.time += dt;
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let y = f64::from(NOZZLE[1]);
        canvas.cylinder(
            Vec3::new(0.0, y, 0.0),
            Vec3::new(0.0, y + 0.1, 0.0),
            f64::from(RADIUS) + 0.006,
            palette::CORAL,
        );
        let board = 0.1 * f64::from(CELL);
        canvas.rod(Vec3::ZERO, Vec3::Y * board, 0.36, 72, palette::TEAL);
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                ..Default::default()
            },
        );
        canvas.text(format!("grains     {:7}", self.sand.grains.len()));
        let state = if self.time < POUR { "open" } else { "off" };
        canvas.text(format!("nozzle     {state:>7}"));
        canvas.text(format!("flank      {} deg", reading(self.flank(), 7, 1)));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let angle = self.flank().unwrap_or(f64::NAN);
        vec![
            Check::at_least(
                "grains poured",
                self.sand.grains.len() as f64,
                150_000.0,
                "",
            ),
            Check::at_least("heap flank angle", angle, 26.0, "deg"),
            Check::at_most("heap flank angle", angle, 40.0, "deg"),
            Check::at_most("fastest grain at the end", self.sand.fastest(), 0.05, "m/s"),
        ]
    }
}
