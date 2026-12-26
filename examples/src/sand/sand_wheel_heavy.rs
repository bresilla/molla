use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand};
use molla_granular::{
    BodyId, Collider, DrivenWheel, GranularConfig, GranularMaterial, MaterialId, WheelReport,
};

pub const SPEC: Spec = Spec {
    name: "sand_wheel_heavy",
    about: "A rigid 0.2 m wheel carrying 80 N on its half driven at 50% slip and 0.2 m/s through a 0.1 m layered bed, cut along a mirror wall (molla-granular bodies).",
    look_for: "a deep rut with bent layers below it and a bow wave ahead, in 2x slow motion, then the wheel stopping and resting in its rut.",
    view: View::Orbit {
        start: camera([0.3, 0.1, 0.0], 0.85, 3.5, 0.2),
        rate: 0.05,
    },
    seconds: 8.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.004;
const LENGTH: [f32; 2] = [-0.05, 0.75];
const DEPTH: f32 = 0.12;
const BED: f32 = 0.1;
const BANDS: u32 = 5;
const WHEEL: DrivenWheel = DrivenWheel {
    radius: 0.1,
    width: 0.1,
    load: 80.0,
    forward_speed: 0.2,
    slip: 0.5,
    friction: 0.6,
};
/// Video time of the slowed drive, and its slow-motion factor.
const DRIVE: f64 = 4.5;
const SLOW: f64 = 2.0;
/// Frames of the drive's end averaged into its report.
const AVERAGE_FRAMES: usize = 30;

struct WheelHeavy {
    sand: Sand,
    id: BodyId,
    surface: f32,
    /// Video time (s).
    clock: f64,
    stopped: bool,
    reports: Vec<WheelReport>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([LENGTH[0], 0.0, 0.0], [LENGTH[1], 0.4, DEPTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 21;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        sand.world.spawn_box(
            [LENGTH[0], y, 0.0],
            [LENGTH[1], y + band, DEPTH],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    for _ in 0..20 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let surface = sand
        .grains
        .iter()
        .map(|g| g.position[1])
        .fold(0.0, f32::max);
    let gravity = sand.world.config().gravity[1];
    let id = sand
        .world
        .add_body(WHEEL.body([0.07, surface, 0.0], gravity))?;
    Ok(Box::new(WheelHeavy {
        sand,
        id,
        surface,
        clock: 0.0,
        stopped: false,
        reports: Vec::new(),
    }))
}

impl WheelHeavy {
    fn collider(&self) -> Option<Collider> {
        self.sand.world.body(self.id).map(|b| b.collider)
    }

    /// Mean report over the last driven frames, for the half wheel in the domain.
    fn mean(&self) -> Option<WheelReport> {
        let tail = &self.reports[self.reports.len().saturating_sub(AVERAGE_FRAMES)..];
        if tail.is_empty() {
            return None;
        }
        let n = tail.len() as f32;
        let sum = |f: fn(&WheelReport) -> f32| tail.iter().map(f).sum::<f32>() / n;
        Some(WheelReport {
            drawbar_pull: sum(|r| r.drawbar_pull),
            driving_torque: sum(|r| r.driving_torque),
            normal_load: sum(|r| r.normal_load),
            sinkage: sum(|r| r.sinkage),
            ..tail[tail.len() - 1]
        })
    }

    /// Depth of the rut below the surface over the first 0.15 m behind the start (m).
    fn rut(&self) -> f64 {
        let mut strip: Vec<f32> = self
            .sand
            .grains
            .iter()
            .filter(|g| (0.1..0.25).contains(&g.position[0]) && g.position[2] < 0.03)
            .map(|g| g.position[1])
            .collect();
        if strip.len() < 50 {
            return f64::NAN;
        }
        strip.sort_by(f32::total_cmp);
        f64::from(self.surface - strip[strip.len() - strip.len() / 50 - 1])
    }
}

impl Scene for WheelHeavy {
    fn slowdown(&self) -> f64 {
        if self.clock < DRIVE { SLOW } else { 1.0 }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let driving = self.clock < DRIVE;
        if !driving && !self.stopped {
            let c = &mut self
                .sand
                .world
                .body_mut(self.id)
                .ok_or("wheel body")?
                .collider;
            c.linear_velocity[0] = 0.0;
            c.angular_velocity = [0.0; 3];
            self.stopped = true;
        }
        self.clock += dt * self.slowdown();
        self.sand.step(dt)?;
        if driving {
            let body = self.sand.world.body(self.id).ok_or("wheel body")?;
            let load = self.sand.world.body_load(self.id).ok_or("wheel load")?;
            self.reports.push(WHEEL.report(body, &load, self.surface));
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                ..Default::default()
            },
        );
        let Some(c) = self.collider() else {
            return;
        };
        let centre = Vec3::new(f64::from(c.position[0]), f64::from(c.position[1]), 0.0);
        let r = f64::from(WHEEL.radius);
        let half = 0.5 * f64::from(WHEEL.width);
        canvas.rod(centre, centre + Vec3::Z * half, r, 96, palette::SKY);
        let spin = Quat::from_array(c.rotation.map(f64::from))
            * Quat::from_rotation_x(std::f64::consts::FRAC_PI_2).inverse();
        for k in 0..3 {
            let turn = spin * Quat::from_rotation_z(f64::from(k) * std::f64::consts::FRAC_PI_3);
            canvas.cuboid(
                Transform::new(centre - Vec3::Z * 0.002, turn),
                Vec3::new(0.92 * r, 0.006, 0.002),
                palette::AMBER,
            );
        }
        if self.clock < DRIVE {
            canvas.text(format!("slow motion x{SLOW}"));
        }
        if let Some(m) = self.mean() {
            canvas.text(format!(
                "slip {:.2}  sinkage {:5.1} mm  load {:5.1} N",
                WHEEL.slip,
                1e3 * m.sinkage,
                m.normal_load
            ));
            canvas.text(format!(
                "pull {:+5.2} N  torque {:5.3} N m  rut {:5.1} mm",
                m.drawbar_pull,
                m.driving_torque,
                1e3 * self.rut()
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
        let speed = self.collider().map_or(f64::NAN, |c| {
            let v = c.linear_velocity;
            f64::from((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        });
        vec![
            Check::at_most(
                "normal load error",
                100.0 * (f64::from(m.normal_load / WHEEL.load) - 1.0).abs(),
                10.0,
                "%",
            ),
            Check::at_least("drawbar pull", f64::from(m.drawbar_pull), 0.0, "N"),
            Check::at_least("sinkage", 1e3 * f64::from(m.sinkage), 5.0, "mm"),
            Check::at_most(
                "sinkage over radius",
                f64::from(m.sinkage / WHEEL.radius),
                0.5,
                "",
            ),
            Check::at_least("rut depth behind the wheel", 1e3 * self.rut(), 5.0, "mm"),
            Check::at_most("wheel speed at the end", speed, 0.05, "m/s"),
        ]
    }
}
