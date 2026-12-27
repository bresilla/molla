use super::kit::{self, Slot};
use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "wheeled_balancer",
    about: "Two equal balancing robots take the same shoves, then one gets more than its motors can recover from.",
    look_for: "both robots catch the first two shoves; the third one is 15 % under the capture limit \
               for the teal robot, which recovers, and 15 % over it for the coral one, which falls.",
    view: View::Orbit {
        start: camera([0.04, 0.31, 0.06], 1.95, 0.42, 0.17),
        rate: 0.014,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

pub(super) const DT: f64 = 1.0 / 480.0;
pub(super) const GRAVITY: f64 = 9.81;
pub(super) const MU: f64 = 0.9;
pub(super) const RADIUS: f64 = 0.10;
pub(super) const TRACK: f64 = 0.17;
const BODY_MASS: f64 = 7.0;
const WHEEL_MASS: f64 = 0.7;
/// Centre of mass of the body over the axle, and its height range (m).
pub(super) const LEVER: f64 = 0.34;
pub(super) const BODY_HALF: Vec3 = Vec3::new(0.055, 0.27, 0.085);
/// Total wheel torque of one robot (N m).
pub(super) const TORQUE: f64 = 1.7;
pub(super) const PUSH_HEIGHT: f64 = 0.50;
pub(super) const PUSH_TIME: f64 = 0.025;
const TIMES: [f64; 3] = [0.5, 4.6, 8.8];
const PUSHES: [[f64; 3]; 2] = [[0.40, -0.60, 0.85], [0.40, -0.60, 1.15]];
pub(super) const FALLEN: f64 = 1.0;

/// Linear model of lean and travel about the upright pose, wheels rolling without slip.
pub(super) struct Linear {
    /// Effective travelling mass, lean-travel coupling and lean inertia about the axle.
    pub travel: f64,
    pub couple: f64,
    pub lean: f64,
    pub det: f64,
}

impl Linear {
    pub fn new() -> Self {
        let wheel = 0.5 * WHEEL_MASS * RADIUS * RADIUS;
        let travel = BODY_MASS + 2.0 * WHEEL_MASS + 2.0 * wheel / (RADIUS * RADIUS);
        let couple = BODY_MASS * LEVER;
        let lean = rigid::box_inertia(BODY_MASS, BODY_HALF).z + BODY_MASS * LEVER * LEVER;
        Self {
            travel,
            couple,
            lean,
            det: travel * lean - couple * couple,
        }
    }

    /// Growth rate of an uncontrolled fall (1/s).
    fn rate(&self) -> f64 {
        (self.travel * self.couple * GRAVITY / self.det).sqrt()
    }

    /// Lean acceleration per unit wheel torque.
    pub fn grip(&self) -> f64 {
        (self.travel + self.couple / RADIUS) / self.det
    }

    /// Lean rate given by a unit horizontal impulse at `height` over the axle.
    fn kick(&self, height: f64) -> f64 {
        (self.travel * height - self.couple) / self.det
    }

    /// Largest capture lean `theta + theta' / rate` that the torque limit can bring back.
    fn capture(&self) -> f64 {
        self.grip() * TORQUE / (self.rate() * self.rate())
    }

    /// Largest recoverable impulse on an upright robot at rest (N s).
    pub fn limit(&self) -> f64 {
        self.capture() * self.rate() / self.kick(PUSH_HEIGHT)
    }

    /// Feedback gains on lean, lean rate, travel and speed: discrete Riccati iteration.
    pub fn gains(&self) -> [f64; 4] {
        let h = 0.002;
        let fall = self.travel * self.couple * GRAVITY / self.det;
        let roll = -self.couple * self.couple * GRAVITY / self.det;
        let drive = (self.lean / RADIUS + self.couple) / self.det;
        let a = [
            [1.0, h, 0.0, 0.0],
            [h * fall, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, h],
            [h * roll, 0.0, 0.0, 1.0],
        ];
        let b = [0.0, -h * self.grip(), 0.0, h * drive];
        let q = [60.0, 2.0, 1.2, 1.6];
        let r = 0.6;
        let mut p = [[0.0; 4]; 4];
        for (i, row) in p.iter_mut().enumerate() {
            row[i] = q[i];
        }
        let mut gain = [0.0; 4];
        for _ in 0..20_000 {
            let pa: [[f64; 4]; 4] = std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..4).map(|k| p[i][k] * a[k][j]).sum())
            });
            let bpa: [f64; 4] = std::array::from_fn(|j| (0..4).map(|k| b[k] * pa[k][j]).sum());
            let pb: [f64; 4] = std::array::from_fn(|i| (0..4).map(|k| p[i][k] * b[k]).sum());
            let s = r + (0..4).map(|k| b[k] * pb[k]).sum::<f64>();
            gain = bpa.map(|v| v / s);
            let next: [[f64; 4]; 4] = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let apa: f64 = (0..4).map(|k| a[k][i] * pa[k][j]).sum();
                    apa - bpa[i] * gain[j] + if i == j { q[i] } else { 0.0 }
                })
            });
            p = std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (next[i][j] + next[j][i])));
        }
        gain
    }
}

pub(super) struct Robot {
    pub body: BodyHandle,
    wheels: [BodyHandle; 2],
    pub joints: [JointHandle; 2],
    pub slots: [Slot; 2],
    pub lane: f64,
    pub fallen: Option<f64>,
    pub torque: f64,
    slip: f64,
    rolled: f64,
    leans: Vec<f64>,
}

/// Lean, lean rate, travel, speed and heading of a robot.
#[derive(Clone, Copy)]
pub(super) struct Motion {
    pub lean: f64,
    pub rate: f64,
    pub travel: f64,
    pub speed: f64,
    pub yaw: f64,
    pub turn: f64,
}

impl Robot {
    pub fn motion(&self, world: &RigidWorld) -> Result<Motion> {
        let scene = &world.scene;
        let pose = scene.body_pose(self.body)?;
        let velocity = scene.body_velocity(self.body)?;
        let up = pose.rotation * Vec3::Y;
        let axle = pose.position - up * LEVER;
        let speed = scene.body_velocity_at_point(self.body, axle)?;
        let side = pose.rotation * Vec3::Z;
        Ok(Motion {
            lean: up.x.atan2(up.y),
            rate: -velocity.angular.z,
            travel: axle.x,
            speed: speed.x,
            yaw: side.x.atan2(side.z),
            turn: velocity.angular.y,
        })
    }
}

struct Balance {
    world: RigidWorld,
    model: Linear,
    gains: [f64; 4],
    robots: [Robot; 2],
    time: f64,
    before: [f64; 2],
    kicks: f64,
    /// Lean rate the linear model adds during the running push.
    drift: [f64; 2],
    settled: f64,
    home: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, MU)?;
    let first = place(&mut world, 0.36)?;
    let second = place(&mut world, -0.36)?;
    let mut robots = [first, second];
    for robot in &mut robots {
        for k in 0..2 {
            robot.slots[k] = kit::slot(&world, robot.joints[k])?;
        }
    }
    let model = Linear::new();
    Ok(Box::new(Balance {
        gains: model.gains(),
        model,
        world,
        robots,
        time: 0.0,
        before: [0.0; 2],
        kicks: 0.0,
        drift: [0.0; 2],
        settled: 0.0,
        home: 0.0,
    }))
}

pub(super) fn place(world: &mut RigidWorld, lane: f64) -> Result<Robot> {
    let axle = Vec3::new(0.0, RADIUS, lane);
    let body = rigid::body(
        world,
        Transform::from_translation(axle + Vec3::Y * LEVER),
        BODY_MASS,
        rigid::box_inertia(BODY_MASS, BODY_HALF),
    )?;
    kit::part(
        world,
        Some(body),
        Transform::IDENTITY,
        ColliderGeometry::Cuboid {
            half_extents: BODY_HALF,
        },
        MU,
        (2, 1),
    )?;
    let mut wheels = Vec::new();
    let mut joints = Vec::new();
    for side in [-1.0, 1.0] {
        let hub = axle + Vec3::Z * TRACK * side;
        let spin = 0.5 * WHEEL_MASS * RADIUS * RADIUS;
        let wheel = rigid::body(
            world,
            Transform::from_translation(hub),
            WHEEL_MASS,
            Vec3::new(0.55 * spin, 0.55 * spin, spin),
        )?;
        kit::part(
            world,
            Some(wheel),
            Transform::from_rotation(Quat::from_rotation_x(std::f64::consts::FRAC_PI_2)),
            ColliderGeometry::Cylinder {
                half_height: 0.018,
                radius: RADIUS,
            },
            MU,
            (2, 1),
        )?;
        joints.push(rigid::joint(
            world,
            Some(body),
            wheel,
            JointType::Revolute,
            hub,
            Vec3::Z,
        )?);
        wheels.push(wheel);
    }
    Ok(Robot {
        body,
        wheels: [wheels[0], wheels[1]],
        joints: [joints[0], joints[1]],
        slots: [Slot { q: 0, v: 0 }; 2],
        lane,
        fallen: None,
        torque: 0.0,
        slip: 0.0,
        rolled: 0.0,
        leans: Vec::new(),
    })
}

impl Balance {
    fn motion(&self, i: usize) -> Result<Motion> {
        self.robots[i].motion(&self.world)
    }

    /// Running push of robot `i`: its number and size in N s, if one is on.
    fn pushing(&self, i: usize) -> Option<(usize, f64)> {
        let n = TIMES
            .iter()
            .position(|t| (*t..t + PUSH_TIME).contains(&(self.time + 1e-9)))?;
        Some((n, PUSHES[i][n] * self.model.limit()))
    }

    fn drive(&mut self, i: usize) -> Result<()> {
        let m = self.motion(i)?;
        if self.robots[i].fallen.is_none() && m.lean.abs() > FALLEN {
            self.robots[i].fallen = Some(self.time);
        }
        let mut torque = 0.0;
        let mut steer = 0.0;
        if self.robots[i].fallen.is_none() {
            let k = self.gains;
            torque = -(k[0] * m.lean + k[1] * m.rate + k[2] * m.travel + k[3] * m.speed);
            torque = torque.clamp(-TORQUE, TORQUE);
            steer = (-3.0 * m.yaw - 0.4 * m.turn).clamp(-0.4, 0.4);
        }
        self.robots[i].torque = torque;
        for (k, side) in [-1.0, 1.0].into_iter().enumerate() {
            let joint = self.robots[i].joints[k];
            kit::effort(&mut self.world, joint, -0.5 * torque - side * steer)?;
        }
        Ok(())
    }
}

impl Scene for Balance {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let count = (PUSH_TIME / DT).round();
            for i in 0..2 {
                self.drive(i)?;
                let Motion { rate, lean, .. } = self.motion(i)?;
                let starts = TIMES.iter().any(|t| (self.time - t).abs() < 0.5 * DT);
                if starts {
                    self.before[i] = rate;
                    self.drift[i] = 0.0;
                }
                let gravity = self.model.travel * self.model.couple * GRAVITY / self.model.det;
                self.drift[i] += (gravity * lean - self.model.grip() * self.robots[i].torque) * DT;
                if let Some((_, size)) = self.pushing(i) {
                    let pose = self.world.scene.body_pose(self.robots[i].body)?;
                    let at = pose.transform_point(Vec3::Y * (PUSH_HEIGHT - LEVER));
                    self.world.apply_body_impulse_at_point(
                        self.robots[i].body,
                        Vec3::X * (size / count),
                        at,
                    )?;
                }
            }
            self.world.step(DT)?;
            self.time += DT;
            for i in 0..2 {
                let m = self.motion(i)?;
                for (n, t) in TIMES.into_iter().enumerate() {
                    if (self.time - t - PUSH_TIME).abs() < 0.5 * DT {
                        let expected = self.drift[i]
                            + PUSHES[i][n] * self.model.limit() * self.model.kick(PUSH_HEIGHT);
                        let got = m.rate - self.before[i];
                        self.kicks = self.kicks.max((got / expected - 1.0).abs());
                    }
                }
                let mut turns = 0.0;
                for slot in self.robots[i].slots {
                    turns -= 0.5 * kit::reading(&self.world, slot)?.0;
                }
                let rolled = RADIUS * (turns + m.lean);
                if self.robots[i].fallen.is_none() {
                    let slip = (rolled - m.travel).abs();
                    self.robots[i].slip = self.robots[i].slip.max(slip);
                }
                self.robots[i].rolled = rolled;
            }
            if self.time > SPEC.seconds - 1.0 {
                let m = self.motion(0)?;
                self.settled = self.settled.max(m.lean.abs());
                self.home = self.home.max(m.travel.abs());
            }
        }
        for i in 0..2 {
            let lean = self.motion(i)?.lean;
            self.robots[i].leans.push(lean);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let tints = [palette::TEAL, palette::CORAL];
        for (i, robot) in self.robots.iter().enumerate() {
            let line = Vec3::new(0.0, 0.0008, robot.lane);
            for k in -8..=8 {
                let long = if k % 4 == 0 { 0.030 } else { 0.014 };
                canvas.cuboid(
                    Transform::from_translation(line + Vec3::X * 0.1 * f64::from(k)),
                    Vec3::new(0.002, 0.0008, long),
                    palette::mix(tints[i], palette::GRAPHITE, 0.4),
                );
            }
            draw_robot(canvas, &self.world, robot, tints[i]);
        }
        for i in 0..2 {
            let recent = TIMES
                .iter()
                .enumerate()
                .rev()
                .find(|(_, t)| (**t - 0.02..**t + 0.35).contains(&self.time));
            let Some((n, _)) = recent else { continue };
            let Ok(pose) = self.world.scene.body_pose(self.robots[i].body) else {
                continue;
            };
            let share = PUSHES[i][n];
            let at = pose.transform_point(Vec3::new(
                -share.signum() * (BODY_HALF.x + 0.015),
                PUSH_HEIGHT - LEVER,
                0.0,
            ));
            let reach = Vec3::X * 0.45 * share;
            kit::arrow(canvas, at - reach, reach, 1.0, 0.010, palette::ROSE);
        }
        let limit = self.model.limit();
        canvas.text(format!(
            "recoverable push     {limit:5.2} N s at {:.2} m    motor limit {TORQUE:.1} N m",
            PUSH_HEIGHT + RADIUS
        ));
        let done = TIMES.iter().rposition(|t| self.time >= *t);
        for (i, name) in ["teal ", "coral"].into_iter().enumerate() {
            let m = self.motion(i);
            let lean = m.map_or(f64::NAN, |m| m.lean.to_degrees());
            let push = done.map_or(0.0, |n| 100.0 * PUSHES[i][n].abs());
            let state = match self.robots[i].fallen {
                Some(_) => "fallen",
                None => "balancing",
            };
            canvas.text(format!(
                "{name}  push {push:3.0} %   lean {lean:6.1} deg   torque {:5.2} N m   {state}",
                self.robots[i].torque
            ));
        }
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let stood = self.robots[0].fallen.is_none();
        let fell = self.robots[1].fallen;
        vec![
            Check::at_least(
                "push recovered at 85 % of the limit",
                f64::from(u8::from(stood)),
                1.0,
                "",
            ),
            Check::at_least(
                "fall at 115 % of the limit after the push",
                fell.map_or(f64::NAN, |t| t - TIMES[2]),
                0.0,
                "s",
            ),
            Check::at_most(
                "lean rate after a push against the impulse law",
                100.0 * self.kicks,
                6.0,
                "%",
            ),
            Check::at_most(
                "rolled distance against travel",
                1e3 * self.robots[0].slip,
                5.0,
                "mm",
            ),
            Check::at_most(
                "lean in the last second",
                self.settled.to_degrees(),
                0.5,
                "deg",
            ),
            Check::at_most("distance from the mark at the end", self.home, 0.03, "m"),
        ]
    }
}

pub(super) fn draw_robot(canvas: &mut Canvas, world: &RigidWorld, robot: &Robot, tint: Color32) {
    let Ok(pose) = world.scene.body_pose(robot.body) else {
        return;
    };
    let at = |v: Vec3| Transform::new(pose.transform_point(v), pose.rotation);
    let upright = Transform::new(
        pose.position,
        pose.rotation * Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
    );
    let shell = [
        kit::ring(-0.300, 0.030, 0.075),
        kit::ring(-0.285, 0.044, 0.092),
        kit::ring(-0.240, 0.052, 0.100),
        kit::ring(-0.120, 0.048, 0.080),
        kit::ring(0.040, 0.044, 0.070),
        kit::ring(0.160, 0.046, 0.076),
        kit::ring(0.180, 0.036, 0.064),
    ];
    kit::loft(canvas, upright, &shell, 3.4, kit::PAINT, kit::SHELL);
    let sash = [
        kit::ring(-0.100, 0.0490, 0.0795),
        kit::ring(-0.060, 0.0480, 0.0775),
    ];
    kit::loft(canvas, upright, &sash, 3.4, kit::PAINT, tint);
    kit::hub(
        canvas,
        pose.transform_point(Vec3::Y * 0.192),
        pose.rotation * Vec3::Y,
        0.016,
        0.022,
        kit::PAINT,
        kit::CARBON,
    );
    let head = [
        kit::ring_at(-0.050, 0.0, 0.0, 0.030, 0.054),
        kit::ring_at(-0.040, 0.0, 0.0, 0.042, 0.068),
        kit::ring_at(0.030, 0.0, 0.0, 0.044, 0.070),
        kit::ring_at(0.048, 0.0, 0.0, 0.036, 0.062),
    ];
    let crown = at(Vec3::new(0.005, 0.250, 0.0));
    kit::loft(canvas, crown, &head, 4.0, kit::PAINT, tint);
    let face = [
        kit::ring_at(0.040, 0.0, 0.0, 0.030, 0.056),
        kit::ring_at(0.053, 0.0, 0.0, 0.028, 0.053),
    ];
    kit::loft(
        canvas,
        crown,
        &face,
        5.0,
        kit::PAINT,
        Color32::from_rgb(14, 18, 26),
    );
    let glow = if robot.fallen.is_some() {
        palette::CORAL
    } else {
        palette::TEAL
    };
    for side in [-1.0, 1.0] {
        let eye = crown.transform_point(Vec3::new(0.054, 0.003, 0.024 * side));
        kit::lamp(canvas, eye, 0.0075, glow);
        let shoulder = pose.transform_point(Vec3::new(0.0, 0.120, 0.082 * side));
        let elbow = pose.transform_point(Vec3::new(-0.012, 0.010, 0.112 * side));
        let hand = pose.transform_point(Vec3::new(0.052, -0.080, 0.112 * side));
        let across = pose.rotation * Vec3::Z;
        kit::hub(
            canvas,
            shoulder,
            across,
            0.020,
            0.026,
            kit::PAINT,
            kit::CARBON,
        );
        kit::link(
            canvas,
            shoulder + across * 0.024 * side,
            elbow,
            across,
            (0.018, 0.014),
            (0.015, 0.012),
            kit::PAINT,
            kit::SHELL,
        );
        kit::link(
            canvas,
            elbow,
            hand,
            across,
            (0.015, 0.012),
            (0.013, 0.011),
            kit::PAINT,
            tint,
        );
    }
    for (k, side) in [-1.0, 1.0].into_iter().enumerate() {
        let Ok(wheel) = world.scene.body_pose(robot.wheels[k]) else {
            continue;
        };
        let axis = wheel.rotation * Vec3::Z;
        let centre = wheel.position;
        kit::hub(canvas, centre, axis, 0.018, RADIUS, kit::PAINT, kit::RUBBER);
        kit::hub(canvas, centre, axis, 0.0195, 0.074, kit::METAL, kit::ALLOY);
        kit::hub(canvas, centre, axis, 0.0205, 0.060, kit::PAINT, kit::CARBON);
        for s in 0..5 {
            let a = std::f64::consts::TAU * f64::from(s) / 5.0;
            let arm = wheel.rotation * Vec3::new(a.cos(), a.sin(), 0.0);
            kit::link(
                canvas,
                centre + arm * 0.012 + axis * 0.019 * side,
                centre + arm * 0.062 + axis * 0.019 * side,
                axis,
                (0.009, 0.004),
                (0.007, 0.004),
                kit::PAINT,
                palette::VIOLET,
            );
        }
        kit::hub(canvas, centre, axis, 0.025, 0.016, kit::PAINT, tint);
        let inner = pose.transform_point(Vec3::new(0.0, -LEVER, 0.10 * side));
        kit::hub(canvas, inner, axis, 0.050, 0.034, kit::PAINT, kit::CARBON);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_places_every_mode_in_the_stable_half() {
        let model = Linear::new();
        let k = model.gains();
        let fall = model.travel * model.couple * GRAVITY / model.det;
        let roll = -model.couple * model.couple * GRAVITY / model.det;
        let drive = (model.lean / RADIUS + model.couple) / model.det;
        let mut x = [0.05, 0.0, 0.1, 0.0];
        for _ in 0..20_000 {
            let u: f64 = -(0..4).map(|i| k[i] * x[i]).sum::<f64>();
            let h = 5e-4;
            let dx = [
                x[1],
                fall * x[0] - model.grip() * u,
                x[3],
                roll * x[0] + drive * u,
            ];
            for i in 0..4 {
                x[i] += h * dx[i];
            }
        }
        assert!(x.iter().all(|v| v.abs() < 1e-3), "{x:?}");
    }
}
