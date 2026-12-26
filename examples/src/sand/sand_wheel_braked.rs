use crate::harness::prelude::*;
use crate::harness::sand::{LAYERS, Sand, draw_tray};
use molla_granular::{
    BodyId, Collider, DrivenWheel, GranularConfig, GranularMaterial, MaterialId, WheelReport,
};

pub const SPEC: Spec = Spec {
    name: "sand_wheel_braked",
    about: "Wheel C of Agarwal et al. 2019 braked at their slip -0.3 under 130 N in medium sand, 2x slow motion.",
    look_for: "a rut behind the braked wheel and the sand it pushes ahead; half of a 0.4 m bin is simulated, mirrored at the wheel's mid-plane. At this slip the Agarwal lane gives torque 1.70 against 0.35 N m measured and 2.40 from the paper's MPM, sinkage 14.5 against 12.9 and 9.5 mm, and pull -31.9 against -38.7 and -32.5 N. The checks hold our torque and sinkage errors to the measured mean to those of the paper's MPM, with the load within 10%; the pull is shown and not checked. Torque and sinkage are as close to the experiment as the published simulation, the pull misses that by 0.6 N; a driven wheel pulls far too little in this model. None of the nine slips passes on all three; the table and the grid limits are in the granular chapter of the book.",
    view: View::Orbit {
        start: camera([0.3, 0.16, 0.0], 0.88, 3.5, 0.3),
        rate: 0.03,
    },
    seconds: 5.37,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.005;
const HALF_BIN: f32 = 0.2;
const LENGTH: f32 = 0.75;
const BED: f32 = 0.16;
/// Height of the tray rim round the foot of the bed, m.
const RIM: f64 = 0.015;
const BANDS: u32 = 4;
const RADIUS: f32 = 0.13;
const WIDTH: f32 = 0.16;
const LOAD: f32 = 130.0;
/// Their braking slip `1 - v / (r w)`.
const PAPER_SLIP: f32 = -0.3;
/// The same rim speed as the wheel's braking slip `r w / v - 1`.
const SLIP: f32 = PAPER_SLIP / (1.0 - PAPER_SLIP);
const SPEED: f32 = 0.15;
const START: f32 = 0.18;
const SLOW: f64 = 2.0;
/// Drive frames of 1/60 s averaged into the report: the last 1.2 s.
const AVERAGE_FRAMES: usize = 72;

/// Wheel C on medium sand at 130 N and their slip -0.3 from Fig. 11 of
/// arXiv:1901.10667 (Agarwal et al. 2019): the measured mean and the
/// paper's MPM, as pull (N), torque (N m) and sinkage (mm).
const MEASURED: [f64; 3] = [-38.66, 0.35, 12.86];
const PAPER_MPM: [f64; 3] = [-32.47, 2.40, 9.52];
const QUANTITIES: [(&str, &str); 3] = [("pull", "N"), ("torque", "N m"), ("sinkage", "mm")];

struct WheelScene {
    sand: Sand,
    wheel: DrivenWheel,
    id: BodyId,
    surface: f32,
    reports: Vec<WheelReport>,
    /// Simulated time, s.
    time: f64,
    /// First report inside the averaging window that ends the run.
    window: Option<usize>,
}

/// Medium sand of `make test-granular-agarwal`: friction angle fitted in the
/// bin to the zero-slip sinkage at a 5 mm grid, Young's modulus raised 16
/// times.
fn medium_sand() -> GranularMaterial {
    GranularMaterial {
        density: 1560.0,
        friction_angle: 24.4,
        youngs: GranularMaterial::dry_sand().youngs * 16.0,
        ..GranularMaterial::dry_sand()
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([0.0; 3], [LENGTH, BED + 2.0 * RADIUS + 0.03, HALF_BIN])
        .with_mirror(2, 0);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = (LENGTH * BED * HALF_BIN / (0.5 * CELL).powi(3) * 1.05) as u32 + 4096;
    let mut sand = Sand::new(cfg, medium_sand())?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        sand.world.spawn_box(
            [0.0, y, 0.0],
            [LENGTH, y + band, HALF_BIN],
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
        width: WIDTH,
        load: 0.5 * LOAD,
        forward_speed: SPEED,
        slip: SLIP,
        friction: 0.55,
    };
    let gravity = sand.world.config().gravity[1];
    let id = sand
        .world
        .add_body(wheel.body([START, surface, 0.0], gravity))?;
    Ok(Box::new(WheelScene {
        sand,
        wheel,
        id,
        surface,
        reports: Vec::new(),
        time: 0.0,
        window: None,
    }))
}

impl WheelScene {
    fn collider(&self) -> Option<Collider> {
        self.sand.world.body(self.id).map(|b| b.collider)
    }

    /// Mean report over the last `AVERAGE_FRAMES` frames, doubled from the
    /// half wheel in the domain to the whole wheel.
    fn mean(&self) -> Option<WheelReport> {
        self.mean_from(0)
    }

    /// Mean report like [`Self::mean`] over the reports from `first` on.
    fn mean_from(&self, first: usize) -> Option<WheelReport> {
        let from = first.max(self.reports.len().saturating_sub(AVERAGE_FRAMES));
        let tail = &self.reports[from.min(self.reports.len())..];
        if tail.is_empty() {
            return None;
        }
        let scale = 2.0 / tail.len() as f32;
        let sum = |f: fn(&WheelReport) -> f32| tail.iter().map(f).sum::<f32>();
        Some(WheelReport {
            drawbar_pull: scale * sum(|r| r.drawbar_pull),
            driving_torque: scale * sum(|r| r.driving_torque),
            normal_load: scale * sum(|r| r.normal_load),
            sinkage: sum(|r| r.sinkage) / tail.len() as f32,
            ..tail[tail.len() - 1]
        })
    }

    /// Pull (N), torque (N m) and sinkage (mm) of the mean report.
    fn steady(m: &WheelReport) -> [f64; 3] {
        [
            f64::from(m.drawbar_pull),
            f64::from(m.driving_torque),
            1e3 * f64::from(m.sinkage),
        ]
    }
}

impl Scene for WheelScene {
    fn slowdown(&self) -> f64 {
        SLOW
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        self.sand.step(dt)?;
        self.time += dt;
        let window = AVERAGE_FRAMES as f64 / 60.0;
        if self.window.is_none() && self.time > SPEC.seconds / SLOW - window {
            self.window = Some(self.reports.len());
        }
        let body = self.sand.world.body(self.id).ok_or("wheel body")?;
        let load = self.sand.world.body_load(self.id).ok_or("wheel load")?;
        self.reports
            .push(self.wheel.report(body, &load, self.surface));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (length, bin) = (f64::from(LENGTH), f64::from(HALF_BIN));
        draw_tray(canvas, (0.0, length), (0.0, bin), RIM, false, palette::TEAL);
        self.sand.draw(canvas, f64::from(CELL), &LAYERS);
        let Some(c) = self.collider() else {
            return;
        };
        let half = 0.5 * f64::from(self.wheel.width);
        let centre = Vec3::new(f64::from(c.position[0]), f64::from(c.position[1]), 0.0);
        let r = f64::from(self.wheel.radius);
        canvas.focus = Some(Vec3::new(
            centre.x - 1.2 * r,
            f64::from(self.surface) + 0.02,
            0.0,
        ));
        canvas.rod(centre, centre + Vec3::Z * half, r, 96, palette::SKY);
        let spin = Quat::from_array(c.rotation.map(f64::from))
            * Quat::from_rotation_x(std::f64::consts::FRAC_PI_2).inverse();
        for k in 0..3 {
            let turn = spin * Quat::from_rotation_z(f64::from(k) * std::f64::consts::FRAC_PI_3);
            canvas.cuboid(
                Transform::new(centre - Vec3::Z * 0.002, turn),
                Vec3::new(0.92 * r, 0.004, 0.0015),
                palette::AMBER,
            );
        }
        canvas.text(format!(
            "slow motion x{SLOW}, {LOAD:.0} N, braked at their slip {PAPER_SLIP:.1}"
        ));
        let shown = self.window.and_then(|first| self.mean_from(first));
        let ours = shown.as_ref().map(Self::steady);
        for (q, (name, unit)) in QUANTITIES.iter().enumerate() {
            let value = ours.map_or_else(|| format!("{:>7}", "-"), |v| format!("{:+7.2}", v[q]));
            canvas.text(format!(
                "{name} {value} {unit}  measured {:+7.2}  paper MPM {:+7.2}",
                MEASURED[q], PAPER_MPM[q]
            ));
        }
        let load = shown.map_or_else(
            || format!("{:>5}", "-"),
            |m| format!("{:5.1}", m.normal_load),
        );
        canvas.text(format!("load {load} N"));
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
        let ours = Self::steady(&m);
        let mut checks = vec![Check::at_most(
            "normal load error",
            100.0 * (f64::from(m.normal_load) / f64::from(LOAD) - 1.0).abs(),
            10.0,
            "%",
        )];
        for (q, (name, unit)) in QUANTITIES.iter().enumerate().skip(1) {
            checks.push(Check::at_most(
                format!("{name} error, at most the paper MPM's"),
                (ours[q] - MEASURED[q]).abs(),
                (PAPER_MPM[q] - MEASURED[q]).abs(),
                unit,
            ));
        }
        checks
    }
}
