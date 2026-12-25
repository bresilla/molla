use crate::harness::prelude::*;
use crate::harness::sand::{LAYERS, Sand};
use molla_granular::terramechanics::{BekkerSoil, RigidWheel};
use molla_granular::{
    BodyId, Collider, DrivenWheel, GranularConfig, GranularMaterial, MaterialId, WheelReport,
};

pub const SPEC: Spec = Spec {
    name: "sand_wheel",
    about: "A rigid wheel driven at 40% slip through layered sand, cut along a mirror wall (molla-granular bodies).",
    look_for: "a steady rut with bent layers below it and a bow wave ahead; the sand carries the load and the pull is forward, near Wong-Reece.",
    view: View::Orbit {
        start: camera([0.25, 0.08, 0.0], 0.95, 3.5, 0.25),
        rate: 0.03,
    },
    seconds: 5.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: true,
    build,
};

const CELL: f32 = 0.005;
const LENGTH: [f32; 2] = [-0.08, 0.55];
const DEPTH: f32 = 0.12;
const BED: f32 = 0.06;
const BANDS: u32 = 4;
const AVERAGE_FRAMES: usize = 30;

struct WheelScene {
    sand: Sand,
    wheel: DrivenWheel,
    id: BodyId,
    surface: f32,
    reports: Vec<WheelReport>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([LENGTH[0], 0.0, 0.0], [LENGTH[1], 0.3, DEPTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 18;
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
    let wheel = DrivenWheel {
        radius: 0.1,
        width: 0.1,
        load: 20.0,
        forward_speed: 0.08,
        slip: 0.4,
        friction: 0.6,
    };
    let gravity = sand.world.config().gravity[1];
    let id = sand
        .world
        .add_body(wheel.body([0.04, surface, 0.0], gravity))?;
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

    /// Mean report over the last `AVERAGE_FRAMES` frames, for the whole wheel.
    fn mean(&self) -> Option<WheelReport> {
        let tail = &self.reports[self.reports.len().saturating_sub(AVERAGE_FRAMES)..];
        if tail.is_empty() {
            return None;
        }
        let n = tail.len() as f32;
        let sum = |f: fn(&WheelReport) -> f32| tail.iter().map(f).sum::<f32>() / n;
        Some(WheelReport {
            drawbar_pull: 2.0 * sum(|r| r.drawbar_pull),
            driving_torque: 2.0 * sum(|r| r.driving_torque),
            normal_load: 2.0 * sum(|r| r.normal_load),
            sinkage: sum(|r| r.sinkage),
            ..tail[tail.len() - 1]
        })
    }

    /// Wong-Reece prediction for the whole wheel on the published dry-sand set.
    fn model(&self) -> Option<(f64, f64)> {
        let model = RigidWheel::new(f64::from(self.wheel.radius), f64::from(self.wheel.width));
        let load = 2.0 * f64::from(self.wheel.load);
        let f = model.settle(&BekkerSoil::dry_sand(), load, f64::from(self.wheel.slip))?;
        Some((f.drawbar_pull, f.driving_torque))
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
        let centre = Vec3::new(f64::from(c.position[0]), f64::from(c.position[1]), 0.0);
        let r = f64::from(self.wheel.radius);
        let half = 0.5 * f64::from(self.wheel.width);
        canvas.cylinder(centre, centre + Vec3::Z * half, r, palette::GRAPHITE);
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
        if let Some(m) = self.mean() {
            canvas.text(format!(
                "slip {:.2}  sinkage {:5.1} mm  load {:5.1} N",
                self.wheel.slip,
                1e3 * m.sinkage,
                m.normal_load
            ));
            let (pull, torque) = self.model().unwrap_or((f64::NAN, f64::NAN));
            canvas.text(format!(
                "pull {:+5.2} N (Wong-Reece {pull:+5.2})  torque {:5.3} N m (Wong-Reece {torque:5.3})",
                m.drawbar_pull, m.driving_torque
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
        let (pull, torque) = self.model().unwrap_or((f64::NAN, f64::NAN));
        let load = 2.0 * f64::from(self.wheel.load);
        let order = |a: f32, b: f64| (f64::from(a) / b).ln().abs() / 3f64.ln();
        vec![
            Check::at_most(
                "normal load error",
                100.0 * (f64::from(m.normal_load) / load - 1.0).abs(),
                10.0,
                "%",
            ),
            Check::at_least("drawbar pull", f64::from(m.drawbar_pull), 0.0, "N"),
            Check::at_least("Wong-Reece drawbar pull", pull, 0.0, "N"),
            Check::at_most(
                "pull vs Wong-Reece, in factors of 3",
                order(m.drawbar_pull, pull),
                1.0,
                "",
            ),
            Check::at_most(
                "torque vs Wong-Reece, in factors of 3",
                order(m.driving_torque, torque),
                1.0,
                "",
            ),
            Check::at_most(
                "sinkage over radius",
                f64::from(m.sinkage / self.wheel.radius),
                0.5,
                "",
            ),
        ]
    }
}
