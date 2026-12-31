//! Rover on wheels with slanted rollers. Every roller is a body of its own on a free axle.

use super::rover::machine::draw_linkage;
use super::rover::small::{Small, draw_axle};
use crate::harness::follow::{Filmed, passing};
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::steering::{Pilot, Plan, Twist, ease, wrap};
use crate::harness::tone;
use crate::render::draw::Camera;
use molla_sim::runtime::ColliderDesc;
use molla_solvers::suspension::Corner;
use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

pub const SPEC: Spec = Spec {
    name: "mecanum_rover",
    about: "A rover drives sideways and diagonally without steering: 36 free rollers do it.",
    look_for: "the wheels never steer. Driven alike they push the rover ahead, driven against each other they push it sideways, and with two of them standing still it moves at 45 degrees. Only the rollers on the ground turn.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 2.6, 0.9, 0.42)),
    seconds: 22.5,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const RATE: f64 = 480.0;
const INNER: usize = 4;
const FRICTION: f64 = 0.8;
const SPEED: f64 = 0.4;
const RADIUS: f64 = 0.12;
const ROLLERS: usize = 9;
/// Thickest radius of a roller, and the distance of its axle from the wheel's.
const THICK: f64 = 0.028;
const RING: f64 = RADIUS - THICK;
/// Half the drawn and used length of a roller.
const LONG: f64 = 0.056;
const REACH: f64 = 0.26;
const SIDE: f64 = 0.24;
const BODY_MASS: f64 = 18.0;
const HUB_MASS: f64 = 1.0;
const ROLLER_MASS: f64 = 0.08;
const RIDE: f64 = 0.17;
const DRIVE_GAINS: [f64; 2] = [2.5, 16.0];
const DRIVE_TORQUE: f64 = 15.0;
/// Time the camera spends close to a wheel (s).
const CLOSE: [f64; 2] = [3.2, 9.6];
/// Time the camera takes to come close, and to go back (s).
const APPROACH: f64 = 2.5;
const COLOURS: [Color32; 4] = [palette::CORAL, palette::AMBER, palette::SKY, palette::LIME];

/// Half length of the ellipsoid whose outline keeps the wheel round: the distance from the
/// wheel axle to the outside grows with the square of the place along the slanted roller, and
/// the roller thins just as fast.
fn long_axis() -> f64 {
    (2.0 * THICK * RING).sqrt()
}

struct Wheel {
    corner: Corner,
    rollers: Vec<BodyHandle>,
    at: [f64; 2],
    /// Slant of the rollers: the one on the ground points ahead and to the right (+1) or ahead
    /// and to the left (-1).
    slant: f64,
    held: f64,
    rate: f64,
}

struct Mecanum {
    world: RigidWorld,
    body: BodyHandle,
    wheels: Vec<Wheel>,
    plan: Plan,
    pilot: Pilot,
    time: f64,
    trail: Vec<Vec3>,
    history: Vec<(f64, [f64; 4])>,
    /// Place, heading and way as the wheel speeds alone tell them.
    told: [f64; 3],
    told_trail: Vec<Vec3>,
    /// Largest distance between the told and the driven place, and the way driven (m).
    apart: f64,
    way: f64,
    lift: f64,
    /// Steps with 0 to 8 rollers under load.
    loaded_steps: [usize; 9],
    /// Largest change of a wheel rim speed in one step (m/s).
    jerk: f64,
    path: Filmed,
}

fn plan() -> Plan {
    let mut plan = Plan::new([0.0; 2], 0.0);
    plan.stand(0.5, [1.0, 0.0, 0.0]);
    let mut stroke = |way: f64, right: f64| {
        let seconds = way / SPEED * 1.25;
        plan.go(seconds, None, move |u, _| {
            let v = SPEED * ease(u / 0.2) * ease((1.0 - u) / 0.2);
            [v * right.cos(), v * right.sin(), 0.0]
        });
    };
    stroke(1.2, 0.0);
    stroke(1.2, 0.5 * PI);
    stroke(1.2 * 2.0_f64.sqrt(), -0.75 * PI);
    // A circle whose middle the nose looks at all the time.
    let (radius, seconds) = (0.6, 8.0);
    plan.go(seconds, None, |u, yaw| {
        let rate = TAU / seconds * ease(u / 0.15) * ease((1.0 - u) / 0.15) / 0.85;
        let v = radius * rate;
        [-v * yaw.sin(), -v * yaw.cos(), -rate]
    });
    plan.stand(0.6, [1.0, 0.0, 0.0]);
    plan
}

/// Pose of roller `k` in the frame of its hub, its Y axis along the roller.
fn seat(k: usize, slant: f64) -> Transform {
    let angle = TAU * k as f64 / ROLLERS as f64;
    let out = Vec3::new(angle.cos(), angle.sin(), 0.0);
    let round = Vec3::new(-angle.sin(), angle.cos(), 0.0);
    let along = (round * slant + Vec3::Z) * FRAC_1_SQRT_2;
    let turn = Mat3::from_cols(out, along, out.cross(along));
    Transform::new(out * RING, Quat::from_mat3(&turn))
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = INNER;
    rigid::ground(&mut world, FRICTION)?;
    let inertia = rigid::box_inertia(BODY_MASS, Vec3::new(0.30, 0.05, 0.16));
    let place = Transform::from_translation(Vec3::Y * RIDE);
    let body = rigid::body(&mut world, place, BODY_MASS, inertia)?;
    let mut wheels = Vec::new();
    for (x, z) in [
        (REACH, -SIDE),
        (REACH, SIDE),
        (-REACH, -SIDE),
        (-REACH, SIDE),
    ] {
        let slant = -(x * z).signum();
        let linkage = Small {
            x,
            ride: RIDE,
            front: x > 0.0,
            steers: false,
            carried: BODY_MASS,
            side: SIDE,
            radius: RADIUS,
            width: 0.10,
            mass: HUB_MASS,
            friction: None,
        }
        .wishbone()?;
        let linkage = if z > 0.0 { linkage } else { linkage.mirrored() };
        let corner = linkage.insert(&mut world, body)?;
        let place = world.scene.body_pose(corner.wheel)?;
        let revolute = JointType::Revolute;
        let mut rollers = Vec::new();
        for k in 0..ROLLERS {
            let pose = place.compose(&seat(k, slant));
            let across = ROLLER_MASS * (0.2 * LONG * LONG + 0.2 * THICK * THICK);
            let axial = 0.4 * ROLLER_MASS * THICK * THICK;
            let inertia = Vec3::new(across, axial, across);
            let roller = rigid::body(&mut world, pose, ROLLER_MASS, inertia)?;
            let mut skin = ColliderDesc::new(ColliderGeometry::Ellipsoid {
                half_axes: Vec3::new(THICK, long_axis(), THICK),
            });
            skin.parent = Some(roller);
            skin.friction = FRICTION;
            skin.memberships = 2;
            skin.filter = 1;
            world.scene.insert_collider(skin)?;
            let axle = pose.rotation * Vec3::Y;
            rigid::joint(
                &mut world,
                Some(corner.wheel),
                roller,
                revolute,
                pose.position,
                axle,
            )?;
            rollers.push(roller);
        }
        wheels.push(Wheel {
            corner,
            rollers,
            at: [x, z],
            slant,
            held: 0.0,
            rate: 0.0,
        });
    }
    let mut rover = Mecanum {
        world,
        body,
        wheels,
        plan: plan(),
        pilot: Pilot::default(),
        time: 0.0,
        trail: Vec::new(),
        history: Vec::new(),
        told: [0.0; 3],
        told_trail: Vec::new(),
        apart: 0.0,
        way: 0.0,
        lift: 0.0,
        loaded_steps: [0; 9],
        jerk: 0.0,
        path: Filmed::new(1.0 / 30.0),
    };
    rover.path.add(rover.camera());
    Ok(Box::new(rover))
}

impl Wheel {
    /// Speed of the rim at which the roller on the ground does not slide: only motion across
    /// its axle is free, so `(v_ahead - rim) slant + v_right = 0`.
    fn rim(&self, twist: Twist) -> f64 {
        let [ahead, right] = twist.at(self.at);
        ahead + self.slant * right
    }
}

impl Mecanum {
    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Distance between the told and the driven place now (m).
    fn apart_now(&self) -> f64 {
        let at = self.pose(self.body).position;
        (at.x - self.told[0]).hypot(at.z - self.told[1])
    }

    /// Rollers that the floor pushes on now.
    fn loaded(&self) -> usize {
        let pairs = self.world.contact_pairs();
        let pushed = |roller: &BodyHandle| {
            pairs.iter().any(|p| {
                p.bodies.contains(&Some(*roller)) && p.points.iter().any(|q| q.normal_impulse > 0.0)
            })
        };
        let rollers = self.wheels.iter().flat_map(|w| &w.rollers);
        rollers.filter(|r| pushed(r)).count()
    }

    fn yaw(&self) -> f64 {
        let ahead = self.pose(self.body).rotation * Vec3::X;
        (-ahead.z).atan2(ahead.x)
    }

    /// Motion of the body in its own frame.
    fn twist(&self) -> Result<Twist> {
        let v = self.world.scene.body_velocity(self.body)?;
        let local = self.pose(self.body).rotation.inverse() * v.linear;
        Ok(Twist {
            ahead: local.x,
            right: local.z,
            turn: v.angular.y,
        })
    }

    fn advance(&mut self, h: f64) -> Result<()> {
        let at = self.pose(self.body).position;
        let [_, go] = self.pilot.step(&self.plan, [at.x, at.z], self.yaw(), h);
        for wheel in &mut self.wheels {
            let rate = wheel.corner.reading(&self.world)?.spin;
            self.jerk = self.jerk.max(RADIUS * (rate - wheel.rate).abs());
            wheel.rate = rate;
            let error = wheel.rim(go) / RADIUS - wheel.rate;
            wheel.held = (wheel.held + DRIVE_GAINS[1] * error * h).clamp(-10.0, 10.0);
            let torque = DRIVE_GAINS[0] * error + wheel.held;
            let torque = torque.clamp(-DRIVE_TORQUE, DRIVE_TORQUE);
            wheel.corner.set_drive(&mut self.world, torque)?;
        }
        self.tell(h);
        self.world.step(h)?;
        self.time += h;
        Ok(())
    }

    /// Adds one step to the way that follows from the wheel speeds alone: with four wheels for
    /// three motions, the mean of what each wheel says.
    fn tell(&mut self, h: f64) {
        let (mut ahead, mut right, mut turn) = (0.0, 0.0, 0.0);
        for wheel in &self.wheels {
            let rim = 0.25 * wheel.rate * RADIUS;
            ahead += rim;
            right += wheel.slant * rim;
            turn += wheel.at[1].signum() * rim / (REACH + SIDE);
        }
        let [x, z, yaw] = &mut self.told;
        let (sin, cos) = (*yaw + 0.5 * turn * h).sin_cos();
        *x += h * (cos * ahead + sin * right);
        *z += h * (cos * right - sin * ahead);
        *yaw += turn * h;
    }

    fn panel(&self) -> Panel {
        let mut sheet = Sheet::new(520, 960).with_letters(22.0);
        let names = ["front left", "front right", "rear left", "rear right"];
        for (k, name) in names.into_iter().enumerate() {
            let area = Area(70, 40 + 230 * k, 430, 170);
            sheet.text(70, area.1 - 32, name, tone::INK);
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y: (-1.25, 1.25),
                x_ticks: if k == 3 {
                    &[0.0, 5.0, 10.0, 15.0, 20.0]
                } else {
                    &[]
                },
                y_ticks: &[-1.0, 0.0, 1.0],
            };
            let map = sheet.axes(area, &axes);
            let points = self.history.iter().map(|(t, v)| (*t, v[k]));
            sheet.curve(area, &map, points, 4.0, COLOURS[k]);
        }
        sheet.into_panel("Wheel speeds (m/s)")
    }

    /// Low from the front corner; during the slide to the side close to one wheel, where a roller
    /// turns on the floor.
    fn camera(&self) -> Camera {
        let near =
            passing((self.time - CLOSE[0]) / APPROACH) * passing((CLOSE[1] - self.time) / APPROACH);
        let body = self.pose(self.body).position.with_y(0.12);
        let wheel = self.pose(self.wheels[1].corner.wheel).position.with_y(0.10);
        let mix = |far: f64, close: f64| far + (close - far) * near;
        Camera {
            yaw: mix(0.85, 1.05),
            pitch: mix(0.30, 0.10),
            distance: mix(1.9, 0.8),
            target: body.lerp(wheel, near),
        }
    }

    /// What the rover does now, by the plan.
    fn doing(&self) -> &'static str {
        let now = self.plan.at(self.pilot.clock);
        let twist = self.twist().unwrap_or_default();
        if now.speed[2].abs() > 0.05 {
            "round a point, always looking at it"
        } else if twist.ahead.hypot(twist.right) < 0.03 {
            "standing"
        } else if twist.right.abs() < 0.1 * twist.ahead.abs() {
            "straight ahead: all wheels alike"
        } else if twist.ahead.abs() < 0.1 * twist.right.abs() {
            "sideways: front and rear wheels against each other"
        } else {
            "diagonal: two wheels stand still"
        }
    }
}

/// Flat strip of width `2 half` painted along `points` on the floor, round at sharp corners.
fn draw_strip(canvas: &mut Canvas, points: &[Vec3], half: f64, colour: Color32) {
    const ROUND: usize = 16;
    let mut line: Vec<Vec3> = Vec::new();
    for p in points {
        if line.last().is_none_or(|q| q.distance(*p) > 4e-3) {
            line.push(*p);
        }
    }
    let ways: Vec<Vec3> = line
        .windows(2)
        .map(|p| (p[1] - p[0]).normalize_or_zero())
        .collect();
    let side = |way: Vec3| Vec3::new(-way.z, 0.0, way.x) * half;
    for (i, way) in ways.iter().enumerate() {
        let edge = |other: Option<&Vec3>| match other {
            Some(o) if o.dot(*way) > 0.9 => side((*o + *way).normalize_or_zero()),
            _ => side(*way),
        };
        let from = edge(i.checked_sub(1).and_then(|k| ways.get(k)));
        let to = edge(ways.get(i + 1));
        let (a, b) = (line[i], line[i + 1]);
        canvas.quad([a - from, a + from, b + to, b - to], a - Vec3::Y, colour);
        if ways.get(i + 1).is_some_and(|o| o.dot(*way) <= 0.9) {
            let rim = |k: usize| {
                let (sin, cos) = (TAU * k as f64 / ROUND as f64).sin_cos();
                b + Vec3::new(cos, 0.0, sin) * half
            };
            for k in 0..ROUND {
                canvas.quad([b, rim(k), rim(k + 1), b], b - Vec3::Y, colour);
            }
        }
    }
}

/// Triangles of a roller about its Y axis.
fn draw_roller(canvas: &mut Canvas, pose: Transform, colour: Color32) {
    const ROUND: usize = 12;
    const ALONG: usize = 8;
    let long = long_axis();
    let point = |i: usize, j: usize| {
        let y = LONG * (2.0 * i as f64 / ALONG as f64 - 1.0);
        let r = THICK * (1.0 - (y / long).powi(2)).sqrt();
        let (sin, cos) = (TAU * j as f64 / ROUND as f64).sin_cos();
        pose.transform_point(Vec3::new(r * cos, y, r * sin))
    };
    for i in 0..ALONG {
        for j in 0..ROUND {
            let q = [
                point(i, j),
                point(i + 1, j),
                point(i + 1, j + 1),
                point(i, j + 1),
            ];
            let paint = if j < 2 { palette::IVORY } else { colour };
            canvas.quad(q, pose.position, paint);
        }
    }
    for end in [-1.0, 1.0] {
        let at = |s: f64| pose.transform_point(Vec3::Y * (end * s * LONG));
        canvas.cylinder(at(0.98), at(1.12), 0.010, palette::GRAPHITE);
    }
}

impl Scene for Mecanum {
    fn step(&mut self, dt: f64) -> Result<()> {
        let count = (dt * RATE).round().max(1.0);
        for _ in 0..count as usize {
            self.advance(dt / count)?;
            if self.time > 0.5 {
                let v = self.world.scene.body_velocity(self.body)?.linear;
                self.way += v.x.hypot(v.z) * dt / count;
                self.apart = self.apart.max(self.apart_now());
                self.loaded_steps[self.loaded().min(8)] += 1;
                let lift = (self.pose(self.body).position.y - RIDE).abs();
                self.lift = self.lift.max(lift);
            }
        }
        self.trail.push(self.pose(self.body).position.with_y(0.001));
        self.told_trail
            .push(Vec3::new(self.told[0], 0.002, self.told[1]));
        let rates = std::array::from_fn(|k| self.wheels[k].rate * RADIUS);
        self.history.push((self.time, rates));
        self.path.add(self.camera());
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.ground(|canvas| {
            draw_strip(canvas, &self.trail, 0.015, palette::CORAL);
            draw_strip(canvas, &self.told_trail, 0.004, palette::GRAPHITE);
        });
        canvas.hero(|canvas| {
            let frame = self.pose(self.body);
            let blue = Color32::from_rgb(48, 112, 224);
            outdoor::block(
                canvas,
                frame,
                Vec3::Y * 0.045,
                Vec3::new(0.34, 0.035, 0.062),
                blue,
            );
            for x in [-REACH, REACH] {
                draw_axle(canvas, frame, x, blue);
            }
            let nose = Vec3::new(0.30, 0.10, 0.0);
            outdoor::block(
                canvas,
                frame,
                nose,
                Vec3::new(0.03, 0.022, 0.055),
                palette::IVORY,
            );
            for (k, wheel) in self.wheels.iter().enumerate() {
                if let Ok(points) = wheel.corner.points(&self.world) {
                    draw_linkage(canvas, &points, 0.6, [palette::GRAPHITE, palette::ROSE]);
                }
                let hub = self.pose(wheel.corner.wheel);
                let axle = hub.rotation * Vec3::Z;
                for side in [-1.0, 1.0] {
                    let plate = hub.position + axle * (side * 0.047);
                    let half = axle * 0.003;
                    canvas.rod(plate - half, plate + half, 0.085, 40, COLOURS[k]);
                }
                for roller in &wheel.rollers {
                    draw_roller(canvas, self.pose(*roller), palette::GRAPHITE);
                }
            }
        });
        canvas.side = Some(0.28);
        canvas.panel(self.panel());
        canvas.text(self.doing());
        canvas.text(format!(
            "dark line: path from wheel speeds alone, {:2.0} mm off",
            1e3 * self.apart_now()
        ));
        canvas.camera = Some(self.camera());
        canvas.focus = canvas.camera.map(|c| c.target);
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let at = self.pose(self.body).position;
        let off = (at.x - self.plan.at[0]).hypot(at.z - self.plan.at[1]);
        let turned = wrap(self.yaw() - self.plan.yaw).abs().to_degrees();
        let steps = self.loaded_steps;
        let all = steps.iter().sum::<usize>().max(1) as f64;
        let share = |n: usize| 100.0 * steps[n] as f64 / all;
        let mean = steps
            .iter()
            .enumerate()
            .map(|(n, s)| (n * s) as f64)
            .sum::<f64>()
            / all;
        vec![
            self.path.check(),
            Check::note("rollers under load at once, mean", mean, ""),
            Check::note(
                "time with less than 4 rollers",
                share(0) + share(1) + share(2) + share(3),
                "%",
            ),
            Check::note("time with 4 rollers", share(4), "%"),
            Check::note("time with 8 rollers", share(8), "%"),
            Check::at_most("end off the plan", 1e3 * off, 20.0, "mm"),
            Check::at_most("heading at the end off", turned, 2.0, "deg"),
            Check::at_most(
                "way told by the wheels off the driven way",
                100.0 * self.apart / self.way.max(0.1),
                2.0,
                "%",
            ),
            Check::at_most(
                "body up or down between rollers",
                1e3 * self.lift,
                3.0,
                "mm",
            ),
            Check::at_most("change of a rim speed in one step", self.jerk, 0.1, "m/s"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rollers_keep_the_wheel_round() {
        for k in 0..=20 {
            // Outside of a roller at `s` along it, seen along the wheel axle.
            let s = RADIUS * (PI / ROLLERS as f64).sin() * 2.0_f64.sqrt() * f64::from(k) / 20.0;
            let thick = THICK * (1.0 - (s / long_axis()).powi(2)).sqrt();
            let far = RING.hypot(s * FRAC_1_SQRT_2) + thick;
            assert!((far - RADIUS).abs() < 3e-3, "{s} {far}");
        }
    }
}
