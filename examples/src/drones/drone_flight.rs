use super::drone_orchard::drone_asset;
use crate::harness::prelude::*;
use crate::robots::kit;
use molla_solvers::airflow::{
    FlightReference, FlightSegment, MotionLimits, Quadrotor, QuadrotorConfig,
};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "drone_flight",
    about: "A 5.6 kg quadrotor flies sideways, forward and diagonally, then holds its place in a gust.",
    look_for: "the thrust axis leans into each start and back against each stop, the heading turns on the diagonal leg, and the drone holds its last point through the gust (blue arrows).",
    view: View::Fixed(camera([-0.99, 2.0, 1.21], 4.6, -1.0, 0.32)),
    seconds: 22.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 120.0;
const POINTS: [Vec3; 5] = [
    Vec3::new(-2.0, 2.0, 0.0),
    Vec3::new(2.0, 2.0, 0.0),
    Vec3::new(2.0, 2.0, 3.0),
    Vec3::new(-2.0, 2.0, 0.0),
    Vec3::new(-2.0, 3.0, 0.0),
];
/// Start and duration of each leg (s), and the heading flown on it.
const LEGS: [(f64, f64); 4] = [(0.5, 4.0), (5.0, 4.0), (9.5, 5.0), (15.0, 3.0)];
const HEADINGS: [Vec3; 4] = [Vec3::Z, Vec3::Z, Vec3::NEG_X, Vec3::NEG_X];
const GUST: f64 = 18.2;
/// Rate of the gust (rad/s), which comes in two pushes.
const GUST_RATE: f64 = 1.8;
/// Wind at the height of a push (m/s), across the picture.
const GUST_WIND: Vec3 = Vec3::new(-2.16, 0.0, -3.37);
/// Windows where the thrust axis must lean along `direction` by `sign`: start and stop of
/// each horizontal leg.
const LEANS: [(&str, f64, f64, [f64; 3], f64); 6] = [
    ("lateral start", 0.5, 1.7, [1.0, 0.0, 0.0], 1.0),
    ("lateral stop", 3.3, 4.5, [1.0, 0.0, 0.0], -1.0),
    ("forward start", 5.0, 6.2, [0.0, 0.0, 1.0], 1.0),
    ("forward stop", 7.8, 9.0, [0.0, 0.0, 1.0], -1.0),
    ("diagonal start", 9.5, 11.0, [-0.8, 0.0, -0.6], 1.0),
    ("diagonal stop", 13.0, 14.5, [-0.8, 0.0, -0.6], -1.0),
];

fn reference(t: f64) -> Result<(FlightReference, Vec3)> {
    if t < LEGS[0].0 {
        return Ok((FlightReference::hold(POINTS[0]), Vec3::Z));
    }
    let i = LEGS.iter().rposition(|(begin, _)| t >= *begin).unwrap_or(0);
    let (begin, duration) = LEGS[i];
    let limits = MotionLimits {
        speed: if i == 3 { 0.8 } else { 1.5 },
        ..Default::default()
    };
    let reference = FlightSegment::new(POINTS[i], POINTS[i + 1], limits)?
        .with_duration(duration)?
        .sample(t - begin)?;
    Ok((reference, HEADINGS[i]))
}

fn gust(t: f64) -> Vec3 {
    let phase = (t - GUST) * GUST_RATE;
    if (0.0..TAU).contains(&phase) {
        GUST_WIND * phase.sin().powi(2)
    } else {
        Vec3::ZERO
    }
}

struct Flight {
    drone: Quadrotor,
    time: f64,
    trail: Vec<Vec3>,
    peak_error: f64,
    peak_tilt: f64,
    /// Largest |air force + rotor body force| over the flight (N).
    peak_imbalance: f64,
    /// Frames where the air pushed along the thrust axis instead of against it.
    aligned_air: usize,
    /// Most signed lean of the thrust axis in each `LEANS` window.
    leans: [f64; 6],
}

fn build() -> Result<Box<dyn Scene>> {
    let (initial, heading) = reference(0.0)?;
    let mut drone = Quadrotor::new(
        initial.position,
        QuadrotorConfig {
            mass: 5.6,
            ..Default::default()
        },
    )?;
    for _ in 0..480 {
        drone.track(initial, heading)?;
        drone.step(DT, Vec3::ZERO)?;
    }
    Ok(Box::new(Flight {
        drone,
        time: 0.0,
        trail: Vec::new(),
        peak_error: 0.0,
        peak_tilt: 0.0,
        peak_imbalance: 0.0,
        aligned_air: 0,
        leans: [f64::NEG_INFINITY; 6],
    }))
}

impl Flight {
    fn thrust_axis(&self) -> Result<Vec3> {
        Ok(self.drone.pose()?.rotation * Vec3::Z)
    }

    fn record(&mut self) -> Result<()> {
        let axis = self.thrust_axis()?;
        self.peak_tilt = self.peak_tilt.max(axis.y.clamp(-1.0, 1.0).acos());
        let air: Vec3 = self.drone.air_loads()?.iter().map(|l| l.force).sum();
        let mut rotors = Vec3::ZERO;
        for id in &self.drone.propellers {
            let reading = self
                .drone
                .world
                .devices
                .propellers
                .reading(*id)
                .ok_or("propeller reading")?;
            rotors += reading.world_force;
        }
        self.peak_imbalance = self.peak_imbalance.max((air + rotors).length());
        if air.dot(axis) >= 0.0 {
            self.aligned_air += 1;
        }
        for (k, (_, begin, end, direction, sign)) in LEANS.iter().enumerate() {
            if (*begin..*end).contains(&self.time) {
                let lean = sign * axis.dot(Vec3::from(*direction));
                self.leans[k] = self.leans[k].max(lean);
            }
        }
        let position = self.drone.pose()?.position;
        if self
            .trail
            .last()
            .is_none_or(|p| p.distance(position) > 0.05)
        {
            self.trail.push(position);
        }
        Ok(())
    }
}

impl Scene for Flight {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / DT).round().max(1.0) as usize;
        for _ in 0..steps {
            let (r, heading) = reference(self.time)?;
            self.drone.track(r, heading)?;
            self.drone.step(DT, gust(self.time))?;
            self.time += DT;
            let position = self.drone.pose()?.position;
            self.peak_error = self.peak_error.max(position.distance(r.position));
        }
        self.record()
    }

    fn draw(&self, canvas: &mut Canvas) {
        for p in POINTS {
            canvas.ball(p, 0.05, palette::SKY);
            canvas.cylinder(p.with_y(0.0), p.with_y(0.004), 0.3, palette::SKY);
        }
        for pair in self.trail.windows(2) {
            canvas.capsule(pair[0], pair[1], 0.01, palette::AMBER);
        }
        canvas.hero(|canvas| {
            canvas
                .triangles
                .extend(drone_asset::flying(&self.drone, palette::CORAL));
        });
        if let Ok((r, _)) = reference(self.time) {
            canvas.ball(r.position, 0.03, palette::LIME);
        }
        canvas.text(format!("peak tracking error {:5.3} m", self.peak_error));
        canvas.text(format!(
            "peak tilt           {:5.1} deg",
            self.peak_tilt.to_degrees()
        ));
        let wind = gust(self.time);
        canvas.text(format!("wind                {:5.1} m/s", wind.length()));
        if let Ok(pose) = self.drone.pose() {
            let (along, reach) = (wind.normalize_or_zero(), wind * 0.25);
            for height in [-0.25, 0.0, 0.25] {
                let tail = pose.position - along * 0.9 - reach + Vec3::Y * height;
                kit::arrow(canvas, tail, reach, 1.0, 0.014, palette::SKY);
            }
        }
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.drone.world.row_totals())
    }
    fn sample(&self) -> Result<Sample> {
        let pose = self.drone.pose()?;
        let velocity = self.drone.velocity()?;
        Ok(Sample {
            finite: pose.position.is_finite() && pose.rotation.is_finite() && velocity.is_finite(),
            energy: None,
            clearance: Some(pose.position.y),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let (end, _) = reference(self.time).unwrap_or((FlightReference::hold(POINTS[4]), Vec3::Z));
        let pose = self
            .drone
            .pose()
            .map_or(Vec3::splat(f64::NAN), |p| p.position);
        let speed = self.drone.velocity().map_or(f64::NAN, |v| v.length());
        let mut checks = vec![
            Check::at_most("peak tracking error", self.peak_error, 0.5, "m"),
            Check::at_most(
                "final position error",
                pose.distance(end.position),
                0.08,
                "m",
            ),
            Check::at_most("final speed", speed, 0.08, "m/s"),
            Check::at_least("peak tilt", self.peak_tilt.to_degrees(), 5.7, "deg"),
            Check::at_most(
                "rotor and air force imbalance",
                self.peak_imbalance,
                1e-9,
                "N",
            ),
            Check::at_most(
                "frames with air along the thrust",
                self.aligned_air as f64,
                0.0,
                "",
            ),
        ];
        for ((name, ..), lean) in LEANS.iter().zip(self.leans) {
            checks.push(Check::at_least(
                format!("thrust lean at the {name}"),
                lean,
                0.05,
                "",
            ));
        }
        checks
    }
}
