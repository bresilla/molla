use crate::harness::prelude::*;
use crate::harness::sand::{LAYERS, Sand};
use molla_granular::{BodyId, DrivenWheel, GranularConfig, GranularMaterial, MaterialId};

pub const SPEC: Spec = Spec {
    name: "sand_field",
    about: "A four-wheel cart driven at 25% slip down a 24 m x 3.5 m two-tone sand bed on the sparse grid (molla-granular driven wheels).",
    look_for: "two ruts pressed through the light top layer into the dark sand below; the grid only holds blocks around the grains.",
    view: View::Fixed(camera([2.0, 0.1, 1.75], 6.0, 0.62, 0.42)),
    seconds: 21.2,
    limits: Limits {
        budget: 2000.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const LENGTH: f32 = 24.0;
const WIDTH: f32 = 3.5;
const CELL: f32 = 0.025;
const BED: f32 = 0.15;
const TOP: f32 = 0.025;
const RADIUS: f32 = 0.3;
const TRACK: f32 = 1.4;
const BASE: f32 = 1.3;
const START: f32 = 0.8;
const WHEEL: DrivenWheel = DrivenWheel {
    radius: RADIUS,
    width: 0.25,
    load: 1200.0,
    forward_speed: 1.2,
    slip: 0.25,
    friction: 0.6,
};

struct Field {
    sand: Sand,
    wheels: Vec<BodyId>,
    surface: f32,
    time: f64,
    stopped: bool,
    /// Sinkage of each wheel when the drive stops (m).
    sinkage: Vec<f64>,
    peak_blocks: u32,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [LENGTH, BED + 2.5 * RADIUS, WIDTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.3;
    let spacing = cfg.particle_spacing();
    cfg.max_particles = (LENGTH * BED * WIDTH / spacing.powi(3) * 1.02) as u32 + 4096;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    sand.world.spawn_box(
        [0.0; 3],
        [LENGTH, BED - TOP, WIDTH],
        MaterialId(0),
        1,
        [0.0; 3],
    )?;
    sand.world.spawn_box(
        [0.0, BED - TOP, 0.0],
        [LENGTH, BED, WIDTH],
        MaterialId(0),
        0,
        [0.0; 3],
    )?;
    for _ in 0..15 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let g = sand.world.config().gravity[1];
    let mut wheels = Vec::new();
    for x in [START, START + BASE] {
        for z in [0.5 * (WIDTH - TRACK), 0.5 * (WIDTH + TRACK)] {
            wheels.push(sand.world.add_body(WHEEL.body([x, BED, z], g))?);
        }
    }
    Ok(Box::new(Field {
        sand,
        wheels,
        surface: BED,
        time: 0.0,
        stopped: false,
        sinkage: Vec::new(),
        peak_blocks: 0,
    }))
}

/// Simulated time at which the front wheels are a base length from the far wall (s).
fn drive_time() -> f64 {
    f64::from((LENGTH - 2.0 * BASE - START) / WHEEL.forward_speed)
}

impl Field {
    fn sinkage(&self, id: BodyId) -> f64 {
        match (self.sand.world.body(id), self.sand.world.body_load(id)) {
            (Some(body), Some(load)) => f64::from(WHEEL.report(body, &load, self.surface).sinkage),
            _ => f64::NAN,
        }
    }

    /// Depth of the far rut below the surface over the first metre the cart crossed (m).
    fn rut(&self) -> f64 {
        let track = 0.5 * (WIDTH + TRACK);
        let mut strip: Vec<f32> = self
            .sand
            .grains
            .iter()
            .filter(|g| {
                (START + 0.6..START + 1.6).contains(&g.position[0])
                    && (g.position[2] - track).abs() < 0.04
            })
            .map(|g| g.position[1])
            .collect();
        if strip.len() < 50 {
            return f64::NAN;
        }
        strip.sort_by(f32::total_cmp);
        f64::from(self.surface - strip[strip.len() - strip.len() / 50 - 1])
    }
}

impl Scene for Field {
    fn step(&mut self, dt: f64) -> Result<()> {
        if !self.stopped && self.time >= drive_time() {
            self.sinkage = self.wheels.iter().map(|&id| self.sinkage(id)).collect();
            for &id in &self.wheels {
                let c = &mut self.sand.world.body_mut(id).ok_or("wheel body")?.collider;
                c.linear_velocity[0] = 0.0;
                c.angular_velocity = [0.0; 3];
            }
            self.stopped = true;
        }
        self.sand.step(dt)?;
        self.time += dt;
        self.peak_blocks = self
            .peak_blocks
            .max(self.sand.world.grid_usage().peak_blocks);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sand.draw(canvas, f64::from(CELL), &LAYERS);
        let mut centre = Vec3::ZERO;
        for &id in &self.wheels {
            let Some(body) = self.sand.world.body(id) else {
                continue;
            };
            let p = Vec3::from(body.collider.position.map(f64::from));
            centre += p / self.wheels.len() as f64;
            let half = Vec3::Z * 0.5 * f64::from(WHEEL.width);
            canvas.cylinder(p - half, p + half, f64::from(RADIUS), palette::GRAPHITE);
        }
        canvas.cuboid(
            Transform::from_translation(centre + Vec3::Y * 0.12),
            Vec3::new(
                0.5 * f64::from(BASE) + 0.25,
                0.05,
                0.5 * f64::from(TRACK) - 0.18,
            ),
            palette::AMBER,
        );
        canvas.focus = Some(Vec3::new(centre.x, 0.1, 0.5 * f64::from(WIDTH)));
        let usage = self.sand.world.grid_usage();
        canvas.text(format!(
            "sinkage {:5.1} mm  rut {:5.1} mm",
            1e3 * self.sinkage(self.wheels[0]),
            1e3 * self.rut()
        ));
        canvas.text(format!(
            "grid blocks {} of {} spanned  {:.0} MB",
            usage.peak_blocks,
            self.sand.world.config().block_count(),
            usage.total_bytes() as f64 * 1e-6
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let shallowest = self.sinkage.iter().copied().fold(f64::NAN, f64::min);
        let deepest = self.sinkage.iter().copied().fold(f64::NAN, f64::max);
        let spanned = self.sand.world.config().block_count() as f64;
        vec![
            Check::at_least("drive finished", f64::from(u8::from(self.stopped)), 1.0, ""),
            Check::at_least("shallowest wheel sinkage", 1e3 * shallowest, 5.0, "mm"),
            Check::at_most("deepest wheel sinkage", 1e3 * deepest, 80.0, "mm"),
            Check::at_least("rut depth behind the cart", 1e3 * self.rut(), 5.0, "mm"),
            Check::at_most(
                "peak grid blocks of those spanned",
                100.0 * f64::from(self.peak_blocks) / spanned,
                60.0,
                "%",
            ),
        ]
    }
}
