use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand};
use molla_granular::measure::{heap_slope, radial_profile};
use molla_granular::{Emitter, EmitterId, GranularConfig, GranularMaterial};

pub const SPEC: Spec = Spec {
    name: "sand_pour",
    about: "Dry sand pours from a nozzle and builds a cone.",
    look_for: "a conical heap growing at a steady flank angle near the 33 degree friction angle.",
    view: View::Orbit {
        start: camera([0.0, 0.07, 0.0], 0.95, 0.5, 0.38),
        rate: 0.05,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const NOZZLE: f32 = 0.2;
const CELL: f32 = 0.008;
const SWITCH: f64 = 2.5;

struct Pour {
    sand: Sand,
    time: f64,
    colour: u32,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([-0.25, 0.0, -0.25], [0.25, 0.26, 0.25]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 2.0;
    cfg.floor_friction = 2.0;
    cfg.max_particles = 1 << 17;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    sand.world.add_emitter(Emitter::new(
        [0.0, NOZZLE, 0.0],
        [0.0, -1.0, 0.0],
        0.015,
        0.5,
    ));
    Ok(Box::new(Pour {
        sand,
        time: 0.0,
        colour: 0,
    }))
}

impl Pour {
    fn flank(&self) -> Option<f64> {
        let spacing = self.sand.world.config().particle_spacing();
        let profile = radial_profile(&self.sand.points(), [0.0, 0.0], 0.0, CELL, 40);
        heap_slope(&profile, CELL, 2.0 * spacing, 0.3, 0.9).map(|s| f64::from(s.angle_deg))
    }
}

impl Scene for Pour {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        let colour = (self.time / SWITCH) as u32 % 2;
        if colour != self.colour {
            self.colour = colour;
            if let Some(e) = self.sand.world.emitter_mut(EmitterId(0)) {
                e.tag = colour;
            }
        }
        self.sand.step(dt)
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.cylinder(
            Vec3::new(0.0, f64::from(NOZZLE), 0.0),
            Vec3::new(0.0, f64::from(NOZZLE) + 0.05, 0.0),
            0.02,
            palette::CORAL,
        );
        let board = 0.1 * f64::from(CELL);
        canvas.rod(Vec3::ZERO, Vec3::Y * board, 0.24, 72, palette::TEAL);
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                detail: 8,
                ..Default::default()
            },
        );
        canvas.text(format!("grains     {:7}", self.sand.grains.len()));
        match self.flank() {
            Some(angle) => canvas.text(format!("flank      {angle:7.1} deg")),
            None => canvas.text("flank       heap too small"),
        }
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
            Check::at_least("grains poured", self.sand.grains.len() as f64, 40_000.0, ""),
            Check::at_least("heap flank angle", angle, 26.0, "deg"),
            Check::at_most("heap flank angle", angle, 40.0, "deg"),
        ]
    }
}
