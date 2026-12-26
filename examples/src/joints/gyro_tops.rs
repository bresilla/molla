use super::pendulum::elliptic_k;
use crate::harness::prelude::*;
use molla_core::WorldId;
use molla_sim::BodyParams;
use molla_sim::runtime::BodyDesc;
use molla_solvers::Integrator;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "gyro_tops",
    about: "Two heavy tops, one steady and one released from rest, and a body spun about its middle axis in zero g.",
    look_for: "a level circle, a chain of cusps, and a wing nut that keeps flipping over while its angular momentum stays put.",
    view: View::Orbit {
        start: camera([0.0, 0.86, 0.0], 3.9, -0.2, 0.24),
        rate: 0.03,
    },
    seconds: 14.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const MASS: f64 = 2.0;
const RIM: f64 = 0.4;
const TUBE: f64 = 0.035;
const ARM: f64 = 0.3;
const TILT: f64 = 1.0;
const PRECESSION: f64 = 1.1;
const TOPS: [Vec3; 2] = [Vec3::new(-1.35, 0.9, 0.0), Vec3::new(0.0, 0.9, 0.0)];
const NUT: Vec3 = Vec3::new(1.4, 1.2, 0.0);
/// Principal moments of the free body (kg m^2) about its local x, y and z axes.
const NUT_INERTIA: Vec3 = Vec3::new(0.010, 0.022, 0.028);
const NUT_SPIN: f64 = 7.0;
const NUT_KICK: f64 = 0.03;
const SUBSTEPS: usize = 16;

struct GyroTops {
    world: RigidWorld,
    tops: [BodyHandle; 2],
    nut: BodyHandle,
    time: f64,
    trace: [Vec<Vec3>; 2],
    turned: f64,
    heading: f64,
    tilt: [[f64; 2]; 2],
    vertical: [f64; 2],
    momentum: f64,
    nut_start: Vec3,
    nut_drift: f64,
    flips: Vec<f64>,
    middle: f64,
}

/// Moments of a top about its own axis and across it at the pivot.
fn top_moments() -> (f64, f64) {
    let axial = MASS * RIM * RIM;
    (axial, 0.5 * axial + MASS * ARM * ARM)
}

/// Spin about the axis that makes steady precession at `PRECESSION` exact:
/// `I1 W^2 cos(tilt) - I3 s W + m g l = 0`.
fn steady_spin() -> f64 {
    let (axial, across) = top_moments();
    (across * PRECESSION * PRECESSION * TILT.cos() + MASS * 9.81 * ARM) / (axial * PRECESSION)
}

/// Deepest tilt of a top released at `TILT` with its axis at rest: the root of
/// `(1 + cos)(...)` left when the release angle is divided out of the energy integral.
fn nutation_tilt() -> f64 {
    let (axial, across) = top_moments();
    let u0 = TILT.cos();
    let a = axial * steady_spin();
    let b = 2.0 * across * MASS * 9.81 * ARM;
    // a^2 (u0 - u) = b (1 - u^2) with u < u0.
    let root = (a.powi(4) - 4.0 * b * (a * a * u0 - b)).sqrt();
    ((a * a - root) / (2.0 * b)).acos()
}

/// Time between flips of the free body: half the period of the Jacobi functions.
fn flip_period(omega: Vec3) -> f64 {
    let i = NUT_INERTIA;
    let l2 = (i * omega).length_squared();
    let e2 = omega.dot(i * omega);
    let (a, c) = if l2 > e2 * i.y {
        (i.x, i.z)
    } else {
        (i.z, i.x)
    };
    let rate = ((c - i.y) * (l2 - e2 * a) / (i.x * i.y * i.z)).sqrt();
    let k2 = (i.y - a) * (e2 * c - l2) / ((c - i.y) * (l2 - e2 * a));
    2.0 * elliptic_k(k2.sqrt()) / rate
}

fn nut_rates() -> Vec3 {
    Vec3::new(NUT_KICK, NUT_SPIN, 0.0)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.integrator = Integrator::Rk4;
    let (axial, across) = top_moments();
    let at_com = across - MASS * ARM * ARM;
    let mut tops = Vec::new();
    for (k, &pivot) in TOPS.iter().enumerate() {
        let rotation = Quat::from_rotation_z(-TILT);
        let axis = rotation * Vec3::Y;
        let top = rigid::body(
            &mut world,
            Transform::new(pivot + axis * ARM, rotation),
            MASS,
            Vec3::new(at_com, axial, at_com),
        )?;
        rigid::joint(&mut world, None, top, JointType::Ball, pivot, Vec3::Y)?;
        let precession = if k == 0 { PRECESSION } else { 0.0 };
        let omega = axis * (steady_spin() - precession * TILT.cos()) + Vec3::Y * precession;
        world
            .scene
            .set_body_velocity(top, SpatialVector::new(omega.cross(axis * ARM), omega))?;
        tops.push(top);
    }
    let zero_g = WorldId(1);
    world.scene.set_world_gravity(zero_g, Vec3::ZERO)?;
    let rotation = Quat::from_rotation_z(0.35);
    let nut = world.scene.insert_body(BodyDesc {
        params: BodyParams::new()
            .with_pose(Transform::new(NUT, rotation))
            .with_world(zero_g),
        velocity: SpatialVector::new(Vec3::ZERO, rotation * nut_rates()),
        additional_mass: Some(molla_sim::MassProperties {
            mass: 1.0,
            local_com: Vec3::ZERO,
            inertia: Mat3::from_diagonal(NUT_INERTIA),
        }),
        ..Default::default()
    })?;
    let mut scene = GyroTops {
        world,
        tops: [tops[0], tops[1]],
        nut,
        time: 0.0,
        trace: [Vec::new(), Vec::new()],
        turned: 0.0,
        heading: 0.0,
        tilt: [[TILT; 2]; 2],
        vertical: [0.0; 2],
        momentum: 0.0,
        nut_start: Vec3::ZERO,
        nut_drift: 0.0,
        flips: Vec::new(),
        middle: NUT_SPIN,
    };
    scene.vertical = [scene.top_momentum(0).y, scene.top_momentum(1).y];
    scene.nut_start = scene.nut_momentum();
    Ok(Box::new(scene))
}

impl GyroTops {
    fn pose(&self, b: BodyHandle) -> Transform {
        self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY)
    }

    fn omega(&self, b: BodyHandle) -> Vec3 {
        self.world
            .scene
            .body_velocity(b)
            .map_or(Vec3::NAN, |v| v.angular)
    }

    fn axis(&self, k: usize) -> Vec3 {
        self.pose(self.tops[k]).rotation * Vec3::Y
    }

    /// Angular momentum of top `k` about its pivot.
    fn top_momentum(&self, k: usize) -> Vec3 {
        let (axial, across) = top_moments();
        let (axis, omega) = (self.axis(k), self.omega(self.tops[k]));
        let spin = omega.dot(axis);
        axis * (axial * spin) + (omega - axis * spin) * across
    }

    fn nut_momentum(&self) -> Vec3 {
        let rotation = self.pose(self.nut).rotation;
        rotation * (NUT_INERTIA * (rotation.inverse() * self.omega(self.nut)))
    }

    fn mean_flip(&self) -> Option<f64> {
        let n = self.flips.len();
        (n >= 2).then(|| (self.flips[n - 1] - self.flips[0]) / (n - 1) as f64)
    }

    fn rate(&self) -> f64 {
        self.turned / self.time.max(1e-9)
    }

    fn draw_top(&self, canvas: &mut Canvas, k: usize, color: Color32) {
        let (pivot, pose) = (TOPS[k], self.pose(self.tops[k]));
        canvas.cylinder(
            pivot.with_y(0.0),
            pivot.with_y(0.03),
            0.2,
            palette::GRAPHITE,
        );
        canvas.cylinder(
            pivot.with_y(0.03),
            pivot - Vec3::Y * 0.02,
            0.022,
            palette::STEEL,
        );
        canvas.ball(pivot, 0.03, palette::IVORY);
        let axis = pose.rotation * Vec3::Y;
        canvas.capsule(pivot, pivot + axis * (ARM + 0.22), 0.014, palette::IVORY);
        let hub = pose.position;
        canvas.cylinder(
            hub - axis * 0.03,
            hub + axis * 0.03,
            0.05,
            palette::GRAPHITE,
        );
        let rim = |i: usize, n: usize| {
            let t = TAU * i as f64 / n as f64;
            pose.transform_point(Vec3::new(t.cos(), 0.0, t.sin()) * RIM)
        };
        for i in 0..48 {
            let shade = if i % 48 < 6 { palette::IVORY } else { color };
            canvas.capsule(rim(i, 48), rim(i + 1, 48), TUBE, shade);
        }
        for i in 0..5 {
            canvas.capsule(hub, rim(i, 5), 0.012, palette::STEEL);
        }
        canvas.polyline(&self.trace[k], 0.006, color);
    }
}

impl Scene for GyroTops {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            self.time += h;
            let axis = self.axis(0);
            let heading = (-axis.z).atan2(axis.x);
            let step = heading - self.heading;
            self.turned += step - TAU * (step / TAU).round();
            self.heading = heading;
            for k in 0..2 {
                let tilt = self.axis(k).y.clamp(-1.0, 1.0).acos();
                self.tilt[k] = [self.tilt[k][0].min(tilt), self.tilt[k][1].max(tilt)];
                let off = (self.top_momentum(k).y / self.vertical[k] - 1.0).abs();
                self.momentum = self.momentum.max(off);
            }
            let off = (self.nut_momentum() - self.nut_start).length() / self.nut_start.length();
            self.nut_drift = self.nut_drift.max(off);
            let local = self.pose(self.nut).rotation.inverse() * self.omega(self.nut);
            if local.y * self.middle < 0.0 {
                let part = self.middle.abs() / (self.middle - local.y).abs();
                self.flips.push(self.time - h * (1.0 - part));
            }
            self.middle = local.y;
        }
        for k in 0..2 {
            let tip = TOPS[k] + self.axis(k) * (ARM + 0.22);
            self.trace[k].push(tip);
            let keep = self.trace[k].len().saturating_sub(190);
            self.trace[k].drain(..keep);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.draw_top(canvas, 0, palette::TEAL);
        self.draw_top(canvas, 1, palette::AMBER);
        let pose = self.pose(self.nut);
        let at = |x: f64, y: f64| pose.transform_point(Vec3::new(x, y, 0.0));
        canvas.capsule(at(-0.36, 0.0), at(0.36, 0.0), 0.05, palette::VIOLET);
        canvas.capsule(at(0.0, 0.0), at(0.0, 0.3), 0.045, palette::CORAL);
        canvas.ball(at(-0.36, 0.0), 0.075, palette::VIOLET);
        canvas.ball(at(0.36, 0.0), 0.075, palette::VIOLET);
        canvas.ball(at(0.0, 0.3), 0.065, palette::CORAL);
        let along = self.nut_momentum().normalize_or(Vec3::Y);
        canvas.cylinder(
            NUT - along * 0.62,
            NUT + along * 0.62,
            0.007,
            palette::AMBER,
        );
        canvas.ball(NUT + along * 0.62, 0.02, palette::AMBER);
        canvas.text(format!(
            "steady top    {:6.4} rad/s   closed form {PRECESSION:6.4}",
            self.rate()
        ));
        canvas.text(format!(
            "released top  dips to {:5.2} deg   closed form {:5.2}",
            self.tilt[1][1].to_degrees(),
            nutation_tilt().to_degrees()
        ));
        let expected = flip_period(nut_rates());
        match self.mean_flip() {
            Some(t) => canvas.text(format!(
                "free body     flips every {t:6.4} s   closed form {expected:6.4}"
            )),
            None => canvas.text("free body     waiting for two flips"),
        }
        canvas.text(format!(
            "amber rod     its angular momentum, drift {:7.1e}",
            self.nut_drift
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &self.tops)?,
                scale: MASS * 9.81 * ARM,
            }),
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let expected = flip_period(nut_rates());
        let flip = self.mean_flip().unwrap_or(f64::NAN);
        vec![
            Check::at_most(
                "steady precession off closed form",
                100.0 * (self.rate() / PRECESSION - 1.0).abs(),
                0.1,
                "%",
            ),
            Check::at_most(
                "nutation of the steady top",
                (self.tilt[0][1] - self.tilt[0][0]).to_degrees(),
                0.05,
                "deg",
            ),
            Check::at_most(
                "deepest dip off the energy cubic",
                (self.tilt[1][1] - nutation_tilt()).abs().to_degrees(),
                0.05,
                "deg",
            ),
            Check::at_most(
                "vertical angular momentum drift",
                100.0 * self.momentum,
                0.1,
                "%",
            ),
            Check::at_least("flips of the free body", self.flips.len() as f64, 4.0, ""),
            Check::at_most(
                "flip time off the elliptic integral",
                100.0 * (flip / expected - 1.0).abs(),
                1.0,
                "%",
            ),
            Check::at_most(
                "free angular momentum drift",
                100.0 * self.nut_drift,
                0.1,
                "%",
            ),
        ]
    }
}
