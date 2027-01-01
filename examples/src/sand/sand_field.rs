use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand, draw_tray};
use molla_granular::{BodyId, DrivenWheel, GranularConfig, GranularMaterial, MaterialId};

pub const SPEC: Spec = Spec {
    name: "sand_field",
    about: "A car drives down a 24 m bed of sand with its wheels slipping and presses two ruts into it.",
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

    /// Depth of the far rut below the surface over the first metre the car crossed (m).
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

/// Body of the car over the point `centre` between its wheels.
fn draw_car(canvas: &mut Canvas, centre: Vec3) {
    let long = 0.5 * f64::from(BASE);
    for x in [-long, long] {
        let half = Vec3::Z * 0.5 * f64::from(TRACK);
        let axle = centre + Vec3::X * x;
        canvas.cylinder(axle - half, axle + half, 0.04, palette::STEEL);
    }
    for (at, half, color) in [
        ([0.0, 0.13, 0.0], [long + 0.28, 0.08, 0.5], palette::TEAL),
        ([0.62, 0.26, 0.0], [0.3, 0.05, 0.42], palette::AMBER),
        ([-0.08, 0.38, 0.0], [0.38, 0.17, 0.44], palette::GRAPHITE),
        ([-0.08, 0.57, 0.0], [0.42, 0.025, 0.47], palette::TEAL),
        ([-0.68, 0.28, 0.0], [0.21, 0.07, 0.46], palette::AMBER),
        ([long + 0.3, 0.1, 0.0], [0.03, 0.05, 0.52], palette::IVORY),
        ([-long - 0.3, 0.1, 0.0], [0.03, 0.05, 0.52], palette::IVORY),
    ] {
        let pose = Transform::from_translation(centre + Vec3::from(at));
        canvas.cuboid(pose, Vec3::from(half), color);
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
        let (x, z) = (f64::from(LENGTH), f64::from(WIDTH));
        canvas.ground(|canvas| {
            draw_tray(
                canvas,
                (0.0, x),
                (0.0, z),
                f64::from(BED),
                false,
                palette::VIOLET,
            );
            self.sand.draw_grains(
                canvas,
                GrainView {
                    colors: &LAYERS,
                    hidden: &[[1, 0]],
                    detail: 2,
                    ..Default::default()
                },
            );
        });
        let mut centre = Vec3::ZERO;
        for &id in &self.wheels {
            let Some(body) = self.sand.world.body(id) else {
                continue;
            };
            let p = Vec3::from(body.collider.position.map(f64::from));
            centre += p / self.wheels.len() as f64;
            let half = Vec3::Z * 0.5 * f64::from(WHEEL.width);
            canvas.cylinder(p - half, p + half, f64::from(RADIUS), palette::GRAPHITE);
            canvas.cylinder(p - half * 1.04, p + half * 1.04, 0.17, palette::CORAL);
        }
        draw_car(canvas, centre);
        canvas.focus = Some(Vec3::new(centre.x, 0.1, 0.5 * f64::from(WIDTH)));
        canvas.text(format!(
            "wheel sinks {:4.0} mm   rut {:4.0} mm",
            1e3 * self.sinkage(self.wheels[0]),
            1e3 * self.rut()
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
