use crate::harness::prelude::*;
use crate::harness::sand::{LAYERS, Sand};
use molla_granular::{
    BodyId, Collider, DrivenWheel, GranularConfig, GranularMaterial, MaterialId, WheelReport,
};

pub const SPEC: Spec = Spec {
    name: "sand_wheel",
    about: "Wheel C of Agarwal et al. 2019 driven at 30% slip under 130 N through medium sand, in the plane-strain slab of their MPM (molla-granular bodies).",
    look_for: "a rut with bent layers below it and a bow wave ahead; sinkage and driving torque against the measured point of the paper. Known FAIL: driving torque 5.35 N m against the measured 7.16 N m, 1.81 N m off with a 1.76 N m bound; pull is -12 N where +18 N was measured, the known failure of make test-granular-agarwal.",
    view: View::Orbit {
        start: camera([0.58, 0.12, 0.02], 1.25, 3.5, 0.25),
        rate: 0.03,
    },
    seconds: 5.0,
    budget: BUDGET,
    gpu: true,
    build,
};

const CELL: f32 = 0.005;
const SLAB: f32 = 8.0 * CELL;
const LENGTH: f32 = 1.15;
const BED: f32 = 0.16;
const BANDS: u32 = 4;
const RADIUS: f32 = 0.13;
const WIDTH: f32 = 0.16;
const LOAD: f32 = 130.0;
const SLIP: f32 = 0.3;
const SPEED: f32 = 0.15;
const START: f32 = 0.18;
const AVERAGE_FRAMES: usize = 36;

/// Wheel C on medium sand at 130 N and slip 0.3, mean and one standard
/// deviation of Fig. 11 of arXiv:1901.10667 (Agarwal et al. 2019): pull (N),
/// torque (N m) and sinkage (mm).
const MEASURED_PULL: (f64, f64) = (18.06, 1.39);
const MEASURED_TORQUE: (f64, f64) = (7.16, 0.11);
const MEASURED_SINKAGE: (f64, f64) = (17.90, 5.58);

/// 1.5 times the mean absolute error of the paper's own MPM at 130 N (Table 5).
const TORQUE_BOUND: f64 = 1.5 * 1.17;
const SINKAGE_BOUND: f64 = 1.5 * 3.45;

struct WheelScene {
    sand: Sand,
    wheel: DrivenWheel,
    id: BodyId,
    surface: f32,
    reports: Vec<WheelReport>,
}

/// Medium sand of `make test-granular-agarwal`: friction angle fitted to the
/// zero-slip sinkage at a 5 mm grid, Young's modulus raised 16 times.
fn medium_sand() -> GranularMaterial {
    GranularMaterial {
        density: 1560.0,
        friction_angle: 21.75,
        youngs: GranularMaterial::dry_sand().youngs * 16.0,
        ..GranularMaterial::dry_sand()
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([0.0; 3], [LENGTH, BED + 2.0 * RADIUS + 0.03, SLAB]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = (LENGTH * BED * SLAB / (0.5 * CELL).powi(3) * 1.05) as u32 + 4096;
    let mut sand = Sand::new(cfg, medium_sand())?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        sand.world.spawn_box(
            [0.0, y, 0.0],
            [LENGTH, y + band, SLAB],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    for _ in 0..24 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let mut heights: Vec<f32> = sand.grains.iter().map(|g| g.position[1]).collect();
    heights.sort_by(|a, b| b.total_cmp(a));
    let top = (heights.len() / 100).max(1);
    let surface = heights[..top].iter().sum::<f32>() / top as f32;
    let wheel = DrivenWheel {
        radius: RADIUS,
        width: SLAB + 4.0 * CELL,
        load: LOAD * SLAB / WIDTH,
        forward_speed: SPEED,
        slip: SLIP,
        friction: 0.55,
    };
    let gravity = sand.world.config().gravity[1];
    let id = sand
        .world
        .add_body(wheel.body([START, surface, 0.5 * SLAB], gravity))?;
    Ok(Box::new(WheelScene {
        sand,
        wheel,
        id,
        surface,
        reports: Vec::new(),
    }))
}

impl WheelScene {
    fn collider(&self) -> Option<Collider> {
        self.sand.world.body(self.id).map(|b| b.collider)
    }

    /// Mean report over the last `AVERAGE_FRAMES` frames, scaled from the
    /// slab to the full wheel width.
    fn mean(&self) -> Option<WheelReport> {
        let tail = &self.reports[self.reports.len().saturating_sub(AVERAGE_FRAMES)..];
        if tail.is_empty() {
            return None;
        }
        let scale = WIDTH / SLAB / tail.len() as f32;
        let sum = |f: fn(&WheelReport) -> f32| tail.iter().map(f).sum::<f32>();
        Some(WheelReport {
            drawbar_pull: scale * sum(|r| r.drawbar_pull),
            driving_torque: scale * sum(|r| r.driving_torque),
            normal_load: scale * sum(|r| r.normal_load),
            sinkage: sum(|r| r.sinkage) / tail.len() as f32,
            ..tail[tail.len() - 1]
        })
    }
}

impl Scene for WheelScene {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.sand.step(dt)?;
        let body = self.sand.world.body(self.id).ok_or("wheel body")?;
        let load = self.sand.world.body_load(self.id).ok_or("wheel load")?;
        self.reports
            .push(self.wheel.report(body, &load, self.surface));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sand.draw(canvas, f64::from(CELL), &LAYERS);
        let Some(c) = self.collider() else {
            return;
        };
        let half = 0.5 * f64::from(self.wheel.width);
        let centre = Vec3::new(
            f64::from(c.position[0]),
            f64::from(c.position[1]),
            f64::from(c.position[2]),
        );
        let r = f64::from(self.wheel.radius);
        canvas.cylinder(
            centre - Vec3::Z * half,
            centre + Vec3::Z * half,
            r,
            palette::GRAPHITE,
        );
        let spin = Quat::from_array(c.rotation.map(f64::from))
            * Quat::from_rotation_x(std::f64::consts::FRAC_PI_2).inverse();
        for k in 0..3 {
            let turn = spin * Quat::from_rotation_z(f64::from(k) * std::f64::consts::FRAC_PI_3);
            canvas.cuboid(
                Transform::new(centre - Vec3::Z * (half + 0.002), turn),
                Vec3::new(0.92 * r, 0.004, 0.0015),
                palette::AMBER,
            );
        }
        if let Some(m) = self.mean() {
            canvas.text(format!(
                "{LOAD:.0} N, slip {SLIP:.2}: sinkage {:5.1} mm (measured {:.1} +/- {:.1}), torque {:5.2} N m (measured {:.2} +/- {:.2})",
                1e3 * m.sinkage,
                MEASURED_SINKAGE.0,
                MEASURED_SINKAGE.1,
                m.driving_torque,
                MEASURED_TORQUE.0,
                MEASURED_TORQUE.1
            ));
            canvas.text(format!(
                "pull {:+6.1} N (measured {:+.1} +/- {:.1}), load {:5.1} N",
                m.drawbar_pull, MEASURED_PULL.0, MEASURED_PULL.1, m.normal_load
            ));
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
        let Some(m) = self.mean() else {
            return vec![Check::at_most("wheel never stepped", 1.0, 0.0, "")];
        };
        vec![
            Check::at_most(
                "normal load error",
                100.0 * (f64::from(m.normal_load) / f64::from(LOAD) - 1.0).abs(),
                10.0,
                "%",
            ),
            Check::at_most(
                "sinkage off the measured mean",
                (1e3 * f64::from(m.sinkage) - MEASURED_SINKAGE.0).abs(),
                SINKAGE_BOUND,
                "mm",
            ),
            Check::at_most(
                "driving torque off the measured mean",
                (f64::from(m.driving_torque) - MEASURED_TORQUE.0).abs(),
                TORQUE_BOUND,
                "N m",
            ),
        ]
    }
}
