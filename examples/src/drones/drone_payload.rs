use super::drone_orchard::drone_asset;
use crate::harness::outdoor::{self, Chase};
use crate::harness::prelude::*;
use crate::joints::pendulum::elliptic_k;
use molla_sim::joint_control::DistanceLimits;
use molla_solvers::airflow::{FlightReference, Quadrotor, QuadrotorConfig};
use molla_solvers::devices::CopterLimits;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "drone_payload",
    about: "A quadrotor flies a 1 kg load on a 1.4 m rope through four gates, then stops dead.",
    look_for: "the load swings out in every turn and lags behind each change of speed; after the hard stop it swings below the hovering drone at a pendulum's period.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 13.0, 0.5, 0.24)),
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 240.0;
const MASS: f64 = 10.0;
const LOAD_MASS: f64 = 1.0;
const LOAD_RADIUS: f64 = 0.16;
const ROPE: f64 = 1.4;
/// Rope attachment below the drone's centre.
const HOOK: f64 = 0.1;
const RATE: f64 = 0.5;
const START: f64 = 0.4;
const SPEED_UP: f64 = 1.5;
const SLOW_DOWN: f64 = 1.1;
const GATES: [f64; 4] = [0.75, 2.4, 3.9, 5.5];
const GATE_RADIUS: f64 = 1.45;
/// Gate centre below the drone's path.
const GATE_DROP: f64 = 0.55;
const POINTS: usize = 260;

fn cruise() -> f64 {
    TAU / RATE - 0.5 * (SPEED_UP + SLOW_DOWN)
}

fn stop_time() -> f64 {
    START + SPEED_UP + cruise() + SLOW_DOWN
}

/// Course angle at time `t`: smooth start, constant rate, smooth stop after one lap.
fn progress(t: f64) -> f64 {
    let blend = |s: f64| {
        let s = s.clamp(0.0, 1.0);
        s * s * s - 0.5 * s.powi(4)
    };
    let t = t - START;
    let up = SPEED_UP * blend(t / SPEED_UP);
    let level = (t - SPEED_UP).clamp(0.0, cruise());
    let s = ((t - SPEED_UP - cruise()) / SLOW_DOWN).clamp(0.0, 1.0);
    RATE * (up + level + SLOW_DOWN * (s - blend(s)))
}

fn course(angle: f64) -> Vec3 {
    Vec3::new(
        4.6 * angle.sin(),
        3.3 + 0.45 * (angle + 0.6).sin(),
        2.7 * (2.0 * angle).sin(),
    )
}

fn reference(t: f64) -> FlightReference {
    let h = 1e-3;
    let [a, b, c] = [t - h, t, t + h].map(|t| course(progress(t)));
    FlightReference {
        velocity: (c - a) / (2.0 * h),
        acceleration: (c - 2.0 * b + a) / (h * h),
        ..FlightReference::hold(b)
    }
}

struct Gate {
    centre: Vec3,
    through: Vec3,
}

fn gates() -> [Gate; 4] {
    GATES.map(|angle| Gate {
        centre: course(angle) - Vec3::Y * GATE_DROP,
        through: (course(angle + 1e-3) - course(angle))
            .with_y(0.0)
            .normalize_or(Vec3::X),
    })
}

/// Point mass on an inextensible rope below a prescribed hook path, stepped by the
/// second-order SHAKE scheme.
struct Pendulum {
    at: Vec3,
    before: Vec3,
    hook: Vec3,
}

impl Pendulum {
    fn step(&mut self, hook: Vec3, h: f64) {
        let free = 2.0 * self.at - self.before - Vec3::Y * (9.81 * h * h);
        let along = self.at - self.hook;
        let rope = free - hook;
        self.before = self.at;
        self.hook = hook;
        self.at = free;
        if rope.length() > ROPE {
            let (a, b) = (along.length_squared(), rope.dot(along));
            let c = rope.length_squared() - ROPE * ROPE;
            let pull = c / (b + (b * b - a * c).max(0.0).sqrt());
            self.at -= along * pull;
        }
    }
}

struct Delivery {
    drone: Quadrotor,
    load: BodyHandle,
    time: f64,
    model: Pendulum,
    model_error: f64,
    stretch: f64,
    tracking: f64,
    /// Smallest room between the hoops and the rotor tips or the load as they pass.
    gate_room: f64,
    passes: usize,
    last: [Vec3; 2],
    swing: Vec3,
    /// Swing angle along the stopping direction and its zero crossings while hovering.
    angle: f64,
    crossings: Vec<f64>,
    amplitude: f64,
    peak_swing: f64,
    trail: Vec<Vec3>,
    chase: Chase,
}

fn build() -> Result<Box<dyn Scene>> {
    let start = course(0.0);
    let mut drone = Quadrotor::new(
        start,
        QuadrotorConfig {
            mass: MASS,
            thrust_coefficient: 6.0e-5,
            flight_limits: CopterLimits {
                max_speed: 5.0,
                max_climb: 2.0,
                max_tilt: 0.6,
                velocity_gain: 4.0,
                position_gain: 2.4,
                attitude_frequency: 14.0,
                disturbance_time: 0.15,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let hook = start - Vec3::Y * HOOK;
    let hung = hook - Vec3::Y * ROPE;
    let load = rigid::body(
        &mut drone.world,
        Transform::from_translation(hung),
        LOAD_MASS,
        rigid::ball_inertia(LOAD_MASS, LOAD_RADIUS),
    )?;
    let pose = drone.pose()?;
    let rope = drone
        .world
        .scene
        .insert_joint(molla_sim::runtime::JointDesc {
            parent: Some(drone.body),
            child: load,
            kind: JointType::Distance,
            frame_parent: Transform::from_translation(pose.inverse_transform_point(hook)),
            frame_child: Transform::IDENTITY,
            axis: Vec3::Y,
        })?;
    drone.world.scene.set_distance_limits(
        rope,
        DistanceLimits {
            min: None,
            max: Some(ROPE),
        },
    )?;
    for _ in 0..480 {
        drone.track(FlightReference::hold(start), Vec3::Z)?;
        drone.step(DT, Vec3::ZERO)?;
    }
    let hung = drone.world.scene.body_pose(load)?.position;
    let velocity = drone.world.scene.body_velocity(load)?.linear;
    Ok(Box::new(Delivery {
        time: 0.0,
        model: Pendulum {
            at: hung,
            before: hung - velocity * DT,
            hook: hung + Vec3::Y * ROPE,
        },
        model_error: 0.0,
        stretch: 0.0,
        tracking: 0.0,
        gate_room: f64::INFINITY,
        passes: 0,
        last: [drone.pose()?.position, hung],
        swing: Vec3::ZERO,
        angle: 0.0,
        crossings: Vec::new(),
        amplitude: 0.0,
        peak_swing: 0.0,
        trail: Vec::new(),
        chase: Chase::new(Vec3::new(0.0, 2.2, 0.0), 1.6),
        drone,
        load,
    }))
}

impl Delivery {
    fn load_at(&self) -> Vec3 {
        self.drone
            .world
            .scene
            .body_pose(self.load)
            .map_or(Vec3::NAN, |p| p.position)
    }

    fn hook(&self) -> Vec3 {
        self.drone
            .pose()
            .map_or(Vec3::NAN, |p| p.position - p.rotation * Vec3::Z * HOOK)
    }

    fn measure(&mut self) -> Result<()> {
        let pose = self.drone.pose()?;
        let (hook, load) = (self.hook(), self.load_at());
        let rope = load - hook;
        self.stretch = self.stretch.max(rope.length() - ROPE);
        self.model.step(hook, DT);
        self.model_error = self.model_error.max(self.model.at.distance(load));
        let swing = rope.with_y(0.0).length().atan2(-rope.y);
        self.peak_swing = self.peak_swing.max(swing);
        let tip = self.drone.config.arm * std::f64::consts::SQRT_2 + self.drone.config.rotor_radius;
        for gate in gates() {
            let now = [pose.position, load];
            for (k, reach) in [(0, tip), (1, LOAD_RADIUS)] {
                let side = |p: Vec3| (p - gate.centre).dot(gate.through);
                let near = now[k].distance(gate.centre) < 2.0 * GATE_RADIUS;
                if near && side(self.last[k]) < 0.0 && side(now[k]) >= 0.0 {
                    let off = now[k] - gate.centre;
                    let across = off.dot(gate.through.cross(Vec3::Y)).abs() + reach;
                    let room = GATE_RADIUS - across.hypot(off.y);
                    self.gate_room = self.gate_room.min(room);
                    self.passes += 1;
                }
            }
        }
        self.last = [pose.position, load];
        if self.time < stop_time() + 0.8 {
            self.swing = rope.with_y(0.0).normalize_or(Vec3::X);
        } else {
            let angle = rope.dot(self.swing).atan2(-rope.y);
            if (angle < 0.0) != (self.angle < 0.0) && self.angle != 0.0 {
                self.crossings
                    .push(self.time - DT * angle / (angle - self.angle));
            }
            self.angle = angle;
            self.amplitude = self.amplitude.max(swing);
        }
        Ok(())
    }

    fn period(&self) -> f64 {
        match self.crossings.as_slice() {
            [first, .., last] => 2.0 * (last - first) / (self.crossings.len() - 1) as f64,
            _ => f64::NAN,
        }
    }

    /// Period of a pendulum on a fixed hook at the hovering swing amplitude.
    fn pendulum_period(&self) -> f64 {
        4.0 * (ROPE / 9.81).sqrt() * elliptic_k((0.5 * self.amplitude).sin())
    }
}

impl Scene for Delivery {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let wanted = reference(self.time);
            let heading = wanted.velocity.with_y(0.0);
            let heading = if heading.length() > 0.3 {
                heading
            } else {
                self.drone.pose()?.rotation * Vec3::X
            };
            self.drone.track(wanted, heading)?;
            self.drone.step(DT, Vec3::ZERO)?;
            self.time += DT;
            let at = self.drone.pose()?.position;
            self.tracking = self
                .tracking
                .max(at.distance(reference(self.time).position));
            self.measure()?;
        }
        self.trail.push(self.load_at());
        let at = self.drone.pose()?.position;
        self.chase
            .follow(Vec3::new(0.62 * at.x, at.y - 0.75, 0.55 * at.z), dt);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        outdoor::ground(canvas, Vec3::ZERO, 90.0, outdoor::GRASS);
        for angle in GATES.iter().map(|a| course(*a)) {
            canvas.cylinder(
                angle.with_y(-0.01),
                angle.with_y(0.03),
                0.5,
                outdoor::CONCRETE,
            );
        }
        for (gate, colour) in gates().iter().zip(palette::CYCLE) {
            let side = gate.through.cross(Vec3::Y);
            let rim: Vec<Vec3> = (0..=40)
                .map(|k| {
                    let a = TAU * k as f64 / 40.0;
                    gate.centre + (side * a.cos() + Vec3::Y * a.sin()) * GATE_RADIUS
                })
                .collect();
            for pair in rim.windows(2) {
                canvas.capsule(pair[0], pair[1], 0.06, colour);
            }
            let foot = gate.centre - Vec3::Y * GATE_RADIUS;
            canvas.cylinder(foot.with_y(0.0), foot, 0.05, palette::GRAPHITE);
        }
        let path: Vec<Vec3> = (0..=POINTS)
            .map(|k| course(TAU * k as f64 / POINTS as f64))
            .collect();
        canvas.polyline(&path, 0.008, palette::IVORY);
        for pair in self.trail.windows(2) {
            canvas.cylinder(pair[0], pair[1], 0.014, palette::AMBER);
        }
        canvas
            .triangles
            .extend(drone_asset::mesh(&self.drone, self.time));
        let (hook, load) = (self.hook(), self.load_at());
        canvas.cylinder(hook, load, 0.012, palette::GRAPHITE);
        canvas.ball(load, LOAD_RADIUS, palette::CORAL);
        canvas.cylinder(
            load - Vec3::Y * 0.03,
            load + Vec3::Y * 0.03,
            1.02 * LOAD_RADIUS,
            palette::IVORY,
        );
        let rope = load - hook;
        let swing = rope.with_y(0.0).length().atan2(-rope.y).to_degrees();
        let speed = self.drone.velocity().map_or(f64::NAN, |v| v.length());
        canvas.text(format!("drone speed      {speed:6.2} m/s"));
        canvas.text(format!("rope swing       {swing:6.1} deg"));
        canvas.text(format!(
            "pendulum model   {:6.1} mm off, hung from the hook path",
            self.model.at.distance(load) * 1e3
        ));
        if self.crossings.len() > 1 {
            canvas.text(format!(
                "swing period     {:6.3} s   fixed-hook pendulum {:6.3} s",
                self.period(),
                self.pendulum_period()
            ));
        }
        let View::Fixed(view) = SPEC.view else { return };
        outdoor::frame(
            canvas,
            crate::render::draw::Camera {
                target: self.chase.at * Vec3::new(0.35, 1.0, 0.35) - Vec3::Y * 0.7,
                yaw: view.yaw - 0.03 * self.time,
                ..view
            },
        );
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.drone.world),
            energy: None,
            clearance: Some(self.load_at().y - LOAD_RADIUS),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let wanted = self.pendulum_period();
        vec![
            Check::at_most(
                "load off a pendulum hung from the hook path",
                self.model_error * 1e3,
                30.0,
                "mm",
            ),
            Check::at_most(
                "hover swing period off the pendulum period",
                100.0 * (self.period() / wanted - 1.0).abs(),
                5.0,
                "%",
            ),
            Check::at_least(
                "hover half swings timed",
                self.crossings.len() as f64 - 1.0,
                3.0,
                "",
            ),
            Check::at_least("peak rope swing", self.peak_swing.to_degrees(), 12.0, "deg"),
            Check::at_most("rope stretch", self.stretch * 1e3, 2.0, "mm"),
            Check::at_least("gate passes, drone and load", self.passes as f64, 8.0, ""),
            Check::at_least("room inside the gates", self.gate_room, 0.05, "m"),
            Check::at_most("drone off its course", self.tracking, 0.4, "m"),
        ]
    }
}
