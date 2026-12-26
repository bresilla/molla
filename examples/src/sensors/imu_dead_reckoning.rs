use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_core::BodyId;
use molla_sensors::{Mount, Noise, PhysicsFrame, Sensor, SensorId, SensorKind, SensorRig};
use molla_sim::runtime::ColliderDesc;
use molla_solvers::airflow::{FlightReference, Quadrotor, QuadrotorConfig};
use std::collections::VecDeque;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "imu_dead_reckoning",
    about: "200 noisy motion sensors ride one drone; each works out the flight path on its own and slowly drifts off.",
    look_for: "the drone flies the amber figure of eight while 200 estimated paths fan out from it; the cloud of estimates grows with the white outline that the sensor noise predicts, and the measured error on the right stays on the predicted curve.",
    view: View::Orbit {
        start: camera([0.0, 1.05, 0.0], 11.4, 0.45, 0.42),
        rate: 0.035,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const IMUS: usize = 200;
/// White noise densities: accelerometer (m/s2/sqrt(Hz)) and gyroscope (rad/s/sqrt(Hz)).
const ACCEL_NOISE: f64 = 0.008;
const GYRO_NOISE: f64 = 3.0e-4;
const DT: f64 = 1.0 / 1200.0;
const G: Vec3 = Vec3::new(0.0, -9.81, 0.0);
const START: Vec3 = Vec3::new(0.0, 0.2, 0.0);
const CLIMB: f64 = 2.0;
const DEPART: f64 = 0.8;
const EASE: f64 = 2.0;
const TURN: f64 = 12.0;
const WIND: Vec3 = Vec3::new(0.6, 0.0, 0.3);
/// Frames between stored points of the drawn estimate paths.
const STRIDE: usize = 6;
const TRACES: usize = 120;
const PLOT_SECONDS: f64 = 16.0;

/// Attitude, velocity and position integrated from one IMU by the trapezoidal rule.
#[derive(Clone, Copy)]
struct Strapdown {
    rotation: Quat,
    velocity: Vec3,
    position: Vec3,
    /// Latest gyro reading.
    gyro: Vec3,
}

impl Strapdown {
    /// One sample: body rate `gyro` and specific force `accel`, both in sensor axes.
    fn advance(&mut self, gyro: Vec3, accel: Vec3, h: f64) {
        let turn = Quat::from_scaled_axis((self.gyro + gyro) * (0.5 * h));
        self.gyro = gyro;
        self.rotation = (self.rotation * turn).normalize();
        let gained = (self.rotation * accel + G) * h;
        self.position += (self.velocity + 0.5 * gained) * h;
        self.velocity += gained;
    }
}

/// Covariance of attitude, velocity and position errors, in that order, world axes.
#[derive(Clone)]
struct Covariance([[f64; 9]; 9]);

impl Covariance {
    /// Linear error propagation through one [`Strapdown::advance`] with world specific force
    /// `force`; the noise densities are isotropic, so their rotation drops out.
    fn advance(&mut self, force: Vec3, h: f64) {
        let f = force.to_array();
        let skew = [[0.0, -f[2], f[1]], [f[2], 0.0, -f[0]], [-f[1], f[0], 0.0]];
        let mut step = [[0.0; 9]; 9];
        for i in 0..9 {
            step[i][i] = 1.0;
        }
        for i in 0..3 {
            step[6 + i][3 + i] = h;
            for j in 0..3 {
                step[3 + i][j] = -h * skew[i][j];
                step[6 + i][j] = -h * h * skew[i][j];
            }
        }
        let gyro = GYRO_NOISE * GYRO_NOISE * h;
        let accel = ACCEL_NOISE * ACCEL_NOISE * h;
        for i in 0..3 {
            self.0[i][i] += gyro;
        }
        let mut half = [[0.0; 9]; 9];
        for i in 0..9 {
            for j in 0..9 {
                half[i][j] = (0..9).map(|k| step[i][k] * self.0[k][j]).sum();
            }
        }
        for i in 0..9 {
            for j in 0..9 {
                self.0[i][j] = (0..9).map(|k| half[i][k] * step[j][k]).sum();
            }
        }
        for i in 0..3 {
            self.0[3 + i][3 + i] += accel;
            self.0[3 + i][6 + i] += accel * h;
            self.0[6 + i][3 + i] += accel * h;
            self.0[6 + i][6 + i] += accel * h * h;
        }
    }

    fn position(&self) -> Mat3 {
        let at = |i: usize, j: usize| self.0[6 + i][6 + j];
        Mat3::from_cols(
            Vec3::new(at(0, 0), at(1, 0), at(2, 0)),
            Vec3::new(at(0, 1), at(1, 1), at(2, 1)),
            Vec3::new(at(0, 2), at(1, 2), at(2, 2)),
        )
    }

    fn rms(&self) -> f64 {
        (0..3).map(|i| self.0[6 + i][6 + i]).sum::<f64>().sqrt()
    }
}

/// Lower Cholesky factor of a symmetric positive matrix; zero where it is singular.
fn cholesky(m: Mat3) -> Mat3 {
    let a = |i: usize, j: usize| m.col(j)[i];
    let l00 = a(0, 0).max(0.0).sqrt();
    let div = |x: f64, d: f64| if d > 1e-12 { x / d } else { 0.0 };
    let (l10, l20) = (div(a(1, 0), l00), div(a(2, 0), l00));
    let l11 = (a(1, 1) - l10 * l10).max(0.0).sqrt();
    let l21 = div(a(2, 1) - l20 * l10, l11);
    let l22 = (a(2, 2) - l20 * l20 - l21 * l21).max(0.0).sqrt();
    Mat3::from_cols(
        Vec3::new(l00, l10, l20),
        Vec3::new(0.0, l11, l21),
        Vec3::new(0.0, 0.0, l22),
    )
}

/// Rms position error of a hovering IMU: velocity random walk, tilt random walk and both.
fn hover_drift(t: f64) -> (f64, f64, f64) {
    let accel = ACCEL_NOISE * t.powi(3).sqrt();
    let gyro = 9.81 * GYRO_NOISE * (t.powi(5) / 10.0).sqrt();
    (accel, gyro, accel.hypot(gyro))
}

/// One instant of the error history.
struct Moment {
    time: f64,
    measured: f64,
    predicted: f64,
    consistency: f64,
}

struct DeadReckoning {
    drone: Quadrotor,
    rig: SensorRig,
    imus: Vec<(SensorId, SensorId)>,
    estimates: Vec<Strapdown>,
    ideal: Strapdown,
    covariance: Covariance,
    time: f64,
    frame: usize,
    trail: Vec<Vec3>,
    paths: Vec<Vec<Vec3>>,
    history: Vec<Moment>,
    traces: VecDeque<(f64, Vec3, Vec3)>,
    ideal_error: f64,
    tracking: f64,
}

/// Figure of eight entered from rest above the start pad.
fn path(t: f64) -> Vec3 {
    let ramp = |u: f64| {
        let u = u.clamp(0.0, 1.0);
        u * u * u * (10.0 - u * (15.0 - 6.0 * u))
    };
    let u = ((t - DEPART) / EASE).max(0.0);
    let run = if u < 1.0 {
        EASE * u.powi(4) * (2.5 - u * (3.0 - u))
    } else {
        EASE * (u - 0.5)
    };
    let phase = TAU * run / TURN;
    Vec3::new(
        3.2 * phase.sin(),
        START.y + 1.45 * ramp(t / CLIMB) + 0.3 * (0.5 * phase).sin(),
        1.6 * (2.0 * phase).sin(),
    )
}

fn reference(t: f64) -> FlightReference {
    let h = 2e-3;
    let at = |k: f64| path((t + k * h).max(0.0));
    let (a, b, c, d, e) = (at(-2.0), at(-1.0), at(0.0), at(1.0), at(2.0));
    FlightReference {
        position: c,
        velocity: (d - b) / (2.0 * h),
        acceleration: (d - c * 2.0 + b) / (h * h),
        jerk: (e - d * 2.0 + b * 2.0 - a) / (2.0 * h * h * h),
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut config = QuadrotorConfig::default();
    config.flight_limits.max_speed = 4.0;
    config.flight_limits.max_climb = 2.5;
    config.flight_limits.max_tilt = 0.6;
    let mut drone = Quadrotor::new(START, config)?;
    let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(30.0, 0.1, 30.0),
    });
    floor.pose.position.y = -0.1;
    drone.world.scene.insert_collider(floor)?;
    let body: BodyId = drone
        .world
        .scene
        .body_index(drone.body)
        .ok_or("drone body")?;
    let model = drone.world.scene.model();
    let mut rig = SensorRig::new(model, 2026)?;
    let mount = Mount::at(body, Vec3::ZERO);
    let density = |density: f64| Noise {
        density,
        ..Noise::default()
    };
    let mut imus = Vec::with_capacity(IMUS);
    for _ in 0..IMUS {
        let gyro = Sensor::from(SensorKind::Gyro(mount)).with_noise(density(GYRO_NOISE));
        let accel = Sensor::from(SensorKind::Accelerometer(mount)).with_noise(density(ACCEL_NOISE));
        imus.push((rig.add(model, gyro)?, rig.add(model, accel)?));
    }
    rig.evaluate(PhysicsFrame::new(model, drone.world.scene.state(), 0.0))?;
    let pose = drone.pose()?;
    let start = Strapdown {
        rotation: pose.rotation,
        velocity: drone.velocity()?,
        position: pose.position,
        gyro: Vec3::ZERO,
    };
    Ok(Box::new(DeadReckoning {
        drone,
        rig,
        imus,
        estimates: vec![start; IMUS],
        ideal: start,
        covariance: Covariance([[0.0; 9]; 9]),
        time: 0.0,
        frame: 0,
        trail: vec![start.position],
        paths: vec![vec![start.position]; IMUS],
        history: Vec::new(),
        traces: VecDeque::new(),
        ideal_error: 0.0,
        tracking: 0.0,
    }))
}

impl DeadReckoning {
    fn position(&self) -> Vec3 {
        self.drone.pose().map_or(Vec3::NAN, |p| p.position)
    }

    fn truth(&self, id: SensorId) -> Vec3 {
        Vec3::from_slice(self.rig.truth(id))
    }

    /// Integrate every IMU over one physics step.
    fn navigate(&mut self) -> Result<()> {
        let scene = &self.drone.world.scene;
        self.rig
            .evaluate(PhysicsFrame::new(scene.model(), scene.state(), self.time))?;
        for (estimate, &(gyro, accel)) in self.estimates.iter_mut().zip(&self.imus) {
            estimate.advance(self.rig.read_vec3(gyro), self.rig.read_vec3(accel), DT);
        }
        let (gyro, accel) = self.imus[0];
        let force = self.truth(accel);
        self.ideal.advance(self.truth(gyro), force, DT);
        let pose = self.drone.pose()?;
        self.covariance.advance(pose.rotation * force, DT);
        self.ideal_error = self
            .ideal_error
            .max(self.ideal.position.distance(pose.position));
        Ok(())
    }

    /// Compare the spread of the estimates with the covariance.
    fn measure(&mut self) {
        let truth = self.position();
        let inverse = self.covariance.position().inverse();
        let (mut square, mut weighted) = (0.0, 0.0);
        for estimate in &self.estimates {
            let e = estimate.position - truth;
            square += e.length_squared();
            weighted += e.dot(inverse * e);
        }
        self.history.push(Moment {
            time: self.time,
            measured: (square / IMUS as f64).sqrt(),
            predicted: self.covariance.rms(),
            consistency: weighted / (3.0 * IMUS as f64),
        });
    }

    /// Moments after the first second, once the errors are well above rounding.
    fn settled(&self) -> impl Iterator<Item = &Moment> {
        self.history.iter().filter(|m| m.time > 1.0)
    }

    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(196, 206, 222);
        let mut sheet = Sheet::default();

        // Error growth
        let area = Area(62, 36, 836, 372);
        let axes = Axes {
            x: (0.0, PLOT_SECONDS),
            y: (0.0, 1.8),
            x_ticks: &[0.0, 4.0, 8.0, 12.0, 16.0],
            y_ticks: &[0.0, 0.5, 1.0, 1.5],
        };
        let map = sheet.axes(area, &axes);
        let times = || (0..=160).map(|i| 0.1 * f64::from(i));
        let muted = |c| palette::mix(c, panel::EMPTY, 0.35);
        sheet.curve(
            area,
            &map,
            times().map(|t| (t, hover_drift(t).0)),
            1.5,
            muted(palette::TEAL),
        );
        sheet.curve(
            area,
            &map,
            times().map(|t| (t, hover_drift(t).1)),
            1.5,
            muted(palette::VIOLET),
        );
        let predicted = self.history.iter().map(|m| (m.time, m.predicted));
        sheet.curve(area, &map, predicted, 7.0, Color32::from_rgb(92, 104, 124));
        let measured = self.history.iter().map(|m| (m.time, m.measured));
        sheet.curve(area, &map, measured, 2.5, palette::AMBER);
        sheet.text(
            62,
            8,
            "typical distance from the true path (m) over time (s)",
            ink,
        );
        sheet.text(82, 52, "measured with 200 sensors", palette::AMBER);
        sheet.text(
            82,
            74,
            "predicted from the sensor noise",
            Color32::from_rgb(140, 152, 172),
        );
        sheet.text(82, 96, "from noisy acceleration alone", palette::TEAL);
        sheet.text(82, 118, "from noisy turning alone", palette::VIOLET);

        // Errors seen from above with 1, 2 and 3 sigma ellipses
        let area = Area(62, 486, 420, 420);
        let reach = 3.0;
        let axes = Axes {
            x: (-reach, reach),
            y: (-reach, reach),
            x_ticks: &[-2.0, 0.0, 2.0],
            y_ticks: &[-2.0, 0.0, 2.0],
        };
        let map = sheet.axes(area, &axes);
        let p = self.covariance.position();
        let (xx, xz, zz) = (p.x_axis.x, p.x_axis.z, p.z_axis.z);
        let a = xx.max(0.0).sqrt();
        let b = if a > 0.0 { xz / a } else { 0.0 };
        let c = (zz - b * b).max(0.0).sqrt();
        for sigma in 1..=3 {
            let ring = (0..=72).map(|i| {
                let (s, k) = (TAU * f64::from(i) / 72.0).sin_cos();
                let sigma = f64::from(sigma);
                (sigma * a * k, -sigma * (b * k + c * s))
            });
            sheet.curve(area, &map, ring, 1.5, Color32::from_rgb(140, 152, 172));
        }
        let truth = self.position();
        for (i, estimate) in self.estimates.iter().enumerate() {
            let e = estimate.position - truth;
            let (x, y) = map(e.x, -e.z);
            let colour = tone::readable(estimate_colour(i), tone::GROUND, tone::LINE);
            sheet.line(area, (x - 0.1, y), (x + 0.1, y), 4.0, colour);
        }
        sheet.text(62, 458, "errors from above (m), predicted rings", ink);

        // Raw signals of the first IMU
        let from = self.time - TRACES as f64 * 1.0 / 30.0;
        for (top, title, range, ticks, pick) in [
            (
                486,
                "sensor 1: acceleration (m/s2)",
                (-4.0, 14.0),
                [0.0, 5.0, 10.0],
                0,
            ),
            (
                726,
                "sensor 1: turning (rad/s)",
                (-1.2, 1.2),
                [-1.0, 0.0, 1.0],
                1,
            ),
        ] {
            let area = Area(560, top, 338, 180);
            let axes = Axes {
                x: (from, from + TRACES as f64 / 30.0),
                y: range,
                x_ticks: &[],
                y_ticks: &ticks,
            };
            let map = sheet.axes(area, &axes);
            for (axis, colour) in [palette::CORAL, palette::LIME, palette::SKY]
                .into_iter()
                .enumerate()
            {
                let points = self.traces.iter().map(|(t, accel, gyro)| {
                    let v = if pick == 0 { accel } else { gyro };
                    (*t, v[axis])
                });
                sheet.curve(area, &map, points, 1.5, colour);
            }
            sheet.text(560, top - 28, title, ink);
        }
        sheet.into_panel("how far the estimated paths are off")
    }
}

fn estimate_colour(i: usize) -> Color32 {
    let t = (i * 37 % IMUS) as f64 / IMUS as f64;
    palette::mix(palette::SKY, palette::VIOLET, t)
}

impl Scene for DeadReckoning {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let target = reference(self.time);
            self.drone.track(target, Vec3::X)?;
            self.drone.step(DT, WIND)?;
            self.time += DT;
            self.navigate()?;
            let error = self.position().distance(reference(self.time).position);
            self.tracking = self.tracking.max(error);
        }
        self.measure();
        self.frame += 1;
        self.trail.push(self.position());
        if self.frame.is_multiple_of(STRIDE) {
            for (path, estimate) in self.paths.iter_mut().zip(&self.estimates) {
                path.push(estimate.position);
            }
        }
        let (gyro, accel) = self.imus[0];
        self.traces.push_back((
            self.time,
            self.rig.read_vec3(accel),
            self.rig.read_vec3(gyro),
        ));
        if self.traces.len() > TRACES {
            self.traces.pop_front();
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        // Start pad and slalom rings
        canvas.cylinder(Vec3::ZERO, Vec3::Y * 0.004, 0.55, palette::TEAL);
        for t in [4.3, 7.3, 10.3, 13.3] {
            let r = reference(t);
            let axis = r.velocity.normalize_or(Vec3::X);
            let u = axis.cross(Vec3::Y).normalize_or(Vec3::Z);
            let v = u.cross(axis);
            let ring: Vec<Vec3> = (0..=32)
                .map(|i| {
                    let (s, c) = (TAU * f64::from(i) / 32.0).sin_cos();
                    r.position + (u * c + v * s) * 0.95
                })
                .collect();
            canvas.polyline(&ring, 0.035, palette::CORAL);
            let foot = r.position - v * 0.95;
            canvas.cylinder(foot.with_y(0.0), foot, 0.03, palette::GRAPHITE);
        }

        // Estimates and the true path
        for (i, (path, estimate)) in self.paths.iter().zip(&self.estimates).enumerate() {
            let colour = estimate_colour(i);
            let first = path.len().saturating_sub(24);
            for pair in path[first..].windows(2) {
                canvas.beam(
                    pair[0],
                    pair[1],
                    0.005,
                    palette::mix(colour, palette::GRAPHITE, 0.5),
                );
            }
            if let Some(last) = path.last() {
                canvas.beam(
                    *last,
                    estimate.position,
                    0.005,
                    palette::mix(colour, palette::GRAPHITE, 0.5),
                );
            }
            canvas.spark(estimate.position, 0.04, colour);
        }
        for pair in self.trail.windows(2) {
            canvas.cylinder(pair[0], pair[1], 0.018, palette::AMBER);
        }

        // Two-sigma ellipsoid of the covariance
        let at = self.position();
        let root = cholesky(self.covariance.position()) * 2.0;
        for (u, v) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
            let ring = |i: usize| {
                let (s, c) = (TAU * i as f64 / 64.0).sin_cos();
                at + root * (u * c + v * s)
            };
            for i in 0..64 {
                canvas.beam(ring(i), ring(i + 1), 0.012, palette::IVORY);
            }
        }

        let Ok(pose) = self.drone.pose() else { return };
        canvas.ball(pose.position, 0.17, palette::CORAL);
        if let Ok(rotors) = self.drone.rotor_frames() {
            for rotor in rotors {
                let axis = rotor.rotation * Vec3::X;
                let p = rotor.position;
                canvas.capsule(pose.position, p, 0.03, palette::GRAPHITE);
                canvas.cylinder(p - axis * 0.05, p + axis * 0.03, 0.05, palette::STEEL);
                let disk = palette::mix(palette::IVORY, palette::STEEL, 0.4);
                canvas.cylinder(
                    p + axis * 0.03,
                    p + axis * 0.045,
                    self.drone.config.rotor_radius,
                    disk,
                );
            }
        }
        if let Some(m) = self.history.last() {
            canvas.text(format!("typical error  {:5.2} m", m.measured));
            canvas.text(format!("predicted      {:5.2} m", m.predicted));
            canvas.text(format!("without noise  {:5.2} mm", 1e3 * self.ideal_error));
        }
        canvas.panel(self.sheet());
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.drone.world)
                && self.estimates.iter().all(|e| e.position.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let ratio = self
            .settled()
            .map(|m| (m.measured / m.predicted - 1.0).abs())
            .fold(0.0, f64::max);
        let consistency = self
            .settled()
            .map(|m| (m.consistency - 1.0).abs())
            .fold(0.0, f64::max);
        let last = self.history.last();
        let hover = last.map_or(f64::NAN, |m| {
            (m.predicted / hover_drift(m.time).2 - 1.0).abs()
        });
        vec![
            Check::at_most(
                "noise-free dead reckoning off the true path",
                1000.0 * self.ideal_error,
                1.0,
                "mm",
            ),
            Check::at_most(
                "worst rms error off the predicted growth",
                100.0 * ratio,
                20.0,
                "%",
            ),
            Check::at_most(
                "covariance-weighted squared error off 1",
                consistency,
                0.25,
                "",
            ),
            Check::at_most(
                "final prediction off the hover law",
                100.0 * hover,
                10.0,
                "%",
            ),
            Check::at_least(
                "final rms drift",
                last.map_or(0.0, |m| m.measured),
                0.5,
                "m",
            ),
            Check::at_most("flight tracking error", self.tracking, 0.35, "m"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hovering_covariance_follows_the_closed_form() {
        let mut p = Covariance([[0.0; 9]; 9]);
        for _ in 0..(10.0 / DT).round() as usize {
            p.advance(-G, DT);
        }
        let (_, _, both) = hover_drift(10.0);
        assert!((p.rms() / both - 1.0).abs() < 2e-3, "{} vs {both}", p.rms());
    }

    #[test]
    fn cholesky_squares_back() {
        let l = Mat3::from_cols(
            Vec3::new(1.2, 0.3, -0.4),
            Vec3::new(0.0, 0.7, 0.2),
            Vec3::new(0.0, 0.0, 0.5),
        );
        let m = l * l.transpose();
        let c = cholesky(m);
        assert!((0..3).all(|i| (c.col(i) - l.col(i)).length() < 1e-12));
    }
}
