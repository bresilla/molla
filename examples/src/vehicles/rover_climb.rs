use crate::harness::outdoor;
use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{DistanceLimits, JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::FRAC_PI_2;

pub const SPEC: Spec = Spec {
    name: "rover_climb",
    about: "A six-wheeled rocker-bogie rover climbs over blocks taller than its wheels.",
    look_for: "each wheel in turn is pressed against a block face by the other five and walks up it, while the differential keeps the body at the average tilt of its two rockers. An average is never steeper than the steeper of the two, so the body passes the steepest rocker at most by the error of the differential. Blocks on one side must stand further apart than the wheelbase: closer, and the rear wheels still climb down one while the front pushes at the next.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 4.4, 0.55, 0.26)),
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Simulated seconds per second of video.
const PACE: f64 = 1.8;
const SUBSTEPS: usize = 14;
const SPEED: f64 = 0.3;
const FRICTION: f64 = 0.9;
/// Contact spring and damper of a wheel's tread.
const TREAD_SPRING: f64 = 5.0e5;
const TREAD_DAMPING: f64 = 5.0e3;
const RADIUS: f64 = 0.17;
const WIDTH: f64 = 0.17;
const TRACK: f64 = 1.1;
const FRONT: f64 = 0.75;
const MIDDLE: f64 = 0.0;
const REAR: f64 = -0.72;
/// Bogie pivot midway between the middle and rear wheels.
const BOGIE: Vec3 = Vec3::new(-0.36, 0.36, 0.0);
/// Rocker pivot at a third of the way to the front wheel, which loads all six wheels equally.
const ROCKER: Vec3 = Vec3::new(0.01, 0.58, 0.0);
const BODY_HALF: Vec3 = Vec3::new(0.46, 0.13, 0.32);
const BODY_RISE: f64 = 0.08;
/// Differential bar on the deck: its pivot behind the rocker pivots and above them, and the
/// half length that puts its ends in line with the rocker horns.
const BAR_BACK: f64 = 0.3;
const BAR_RISE: f64 = 0.32;
const BAR_HALF: f64 = 0.5 * TRACK - 0.16;
const BAR_MASS: f64 = 2.0;
const BODY_MASS: f64 = 90.0;
const ROCKER_MASS: f64 = 8.0;
const BOGIE_MASS: f64 = 5.0;
const WHEEL_MASS: f64 = 5.0;
const MOTOR_TORQUE: f64 = 90.0;

/// Low blocks under one side only, then the tall block across both. The blocks in
/// the way of one side stand further apart than the wheelbase.
const LOW: f64 = 0.2;
const TALL: f64 = 0.36;
const TALL_AT: [f64; 2] = [3.9, 8.0];
const BLOCKS: [([f64; 2], [f64; 2], f64); 3] = [
    ([0.35, 0.95], [0.1, 1.1], LOW),
    ([1.35, 1.95], [-1.1, -0.1], LOW),
    (TALL_AT, [-1.1, 1.1], TALL),
];
const START: f64 = -1.0;

struct Side {
    rocker: BodyHandle,
    bogie: BodyHandle,
    pivots: [JointHandle; 2],
}

struct Rover {
    world: RigidWorld,
    body: BodyHandle,
    bar: BodyHandle,
    sides: [Side; 2],
    wheels: Vec<BodyHandle>,
    time: f64,
    /// Summed wheel loads on the flat and the number of samples.
    settled_loads: Vec<f64>,
    settled_count: usize,
    differential_error: f64,
    peak_tilt: f64,
    peak_rocker: f64,
    /// Body pitch while only the front wheels stand on the tall block.
    front_up: Vec<f64>,
    pin_gap: f64,
    highest: f64,
    trail: Vec<[Vec3; 3]>,
}

fn total_mass() -> f64 {
    BODY_MASS + 2.0 * (ROCKER_MASS + BOGIE_MASS) + 6.0 * WHEEL_MASS
}

/// Pitch of a rocker whose front wheel stands `rise` above its other two wheels.
fn rocker_pitch(rise: f64) -> f64 {
    let run = FRONT - BOGIE.x;
    let drop = BOGIE.y - RADIUS;
    let span = run.hypot(drop);
    ((rise - drop) / span).asin() + (drop / span).asin()
}

fn pitch(pose: Transform) -> f64 {
    (pose.rotation * Vec3::X).y.asin()
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, FRICTION)?;
    for (x, z, height) in BLOCKS {
        let half = Vec3::new(0.5 * (x[1] - x[0]), 0.5 * height, 0.5 * (z[1] - z[0]));
        let centre = Vec3::new(0.5 * (x[0] + x[1]), half.y, 0.5 * (z[0] + z[1]));
        let block = rigid::fixed(&mut world, Transform::from_translation(centre))?;
        let cuboid = ColliderGeometry::Cuboid { half_extents: half };
        rigid::collider(&mut world, block, cuboid, FRICTION, 0.0)?;
    }
    let base = Vec3::X * START;
    let body = rigid::body(
        &mut world,
        Transform::from_translation(base + ROCKER + Vec3::Y * BODY_RISE),
        BODY_MASS,
        rigid::box_inertia(BODY_MASS, BODY_HALF),
    )?;
    let mut wheels = Vec::new();
    let mut sides = Vec::new();
    for z in [-0.5 * TRACK, 0.5 * TRACK] {
        let out = Vec3::Z * z;
        let arm = Vec3::Z * (z - 0.16 * z.signum());
        let pivot = base + ROCKER + arm;
        let rocker = rigid::body(
            &mut world,
            Transform::from_translation(pivot),
            ROCKER_MASS,
            Vec3::new(0.15, 0.9, 0.9),
        )?;
        let shoulder = rigid::joint(
            &mut world,
            Some(body),
            rocker,
            JointType::Revolute,
            pivot,
            Vec3::Z,
        )?;
        let knee = base + BOGIE + arm;
        let bogie = rigid::body(
            &mut world,
            Transform::from_translation(knee),
            BOGIE_MASS,
            Vec3::new(0.05, 0.35, 0.35),
        )?;
        let hinge = rigid::joint(
            &mut world,
            Some(rocker),
            bogie,
            JointType::Revolute,
            knee,
            Vec3::Z,
        )?;
        for (carrier, x) in [(rocker, FRONT), (bogie, MIDDLE), (bogie, REAR)] {
            let hub = base + out + Vec3::new(x, RADIUS, 0.0);
            let wheel = rigid::body(
                &mut world,
                Transform::from_translation(hub),
                WHEEL_MASS,
                WHEEL_MASS * RADIUS * RADIUS * Vec3::new(0.35, 0.35, 0.6),
            )?;
            let mut tread = ColliderDesc::new(ColliderGeometry::Cylinder {
                half_height: 0.5 * WIDTH,
                radius: RADIUS,
            });
            tread.parent = Some(wheel);
            tread.pose = Transform::new(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
            tread.friction = FRICTION;
            tread.contact_material.stiffness = TREAD_SPRING;
            tread.contact_material.damping = TREAD_DAMPING;
            world.scene.insert_collider(tread)?;
            let axle = rigid::joint(
                &mut world,
                Some(carrier),
                wheel,
                JointType::Revolute,
                hub,
                -Vec3::Z,
            )?;
            world.scene.set_joint_motor(
                axle,
                JointAxis::AngX,
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    target_velocity: SPEED / RADIUS,
                    damping: 120.0,
                    max_force: MOTOR_TORQUE,
                    ..Default::default()
                },
            )?;
            wheels.push(wheel);
        }
        sides.push(Side {
            rocker,
            bogie,
            pivots: [shoulder, hinge],
        });
    }
    let sides: [Side; 2] = sides.try_into().map_err(|_| "two rocker sides")?;
    let pivot = base + ROCKER + Vec3::new(-BAR_BACK, BAR_RISE, 0.0);
    let bar = rigid::body(
        &mut world,
        Transform::from_translation(pivot),
        BAR_MASS,
        rigid::box_inertia(BAR_MASS, Vec3::new(0.02, 0.02, BAR_HALF)),
    )?;
    rigid::joint(
        &mut world,
        Some(body),
        bar,
        JointType::Revolute,
        pivot,
        Vec3::Y,
    )?;
    for (side, z) in sides.iter().zip([-BAR_HALF, BAR_HALF]) {
        let link = world.scene.insert_joint(molla_sim::runtime::JointDesc {
            parent: Some(bar),
            child: side.rocker,
            kind: JointType::Distance,
            frame_parent: Transform::from_translation(Vec3::Z * z),
            frame_child: Transform::from_translation(Vec3::Y * BAR_RISE),
            axis: Vec3::X,
        })?;
        world.scene.set_distance_limits(
            link,
            DistanceLimits {
                min: Some(BAR_BACK),
                max: Some(BAR_BACK),
            },
        )?;
    }
    Ok(Box::new(Rover {
        world,
        body,
        bar,
        sides,
        wheels,
        time: 0.0,
        settled_loads: Vec::new(),
        settled_count: 0,
        differential_error: 0.0,
        peak_tilt: 0.0,
        peak_rocker: 0.0,
        front_up: Vec::new(),
        pin_gap: 0.0,
        highest: 0.0,
        trail: Vec::new(),
    }))
}

impl Rover {
    fn pose(&self, b: BodyHandle) -> Transform {
        self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY)
    }

    /// Mean contact force on each wheel over the latest step of `h` seconds (N).
    fn loads(&self, h: f64) -> Vec<f64> {
        let mut loads = vec![0.0; self.wheels.len()];
        for pair in self.world.contact_pairs() {
            for point in &pair.points {
                for (i, w) in self.wheels.iter().enumerate() {
                    if pair.bodies.contains(&Some(*w)) {
                        loads[i] += point.normal_impulse / h;
                    }
                }
            }
        }
        loads
    }

    /// Height of the wheel's lowest point above the floor.
    fn lift(&self, wheel: usize) -> f64 {
        self.pose(self.wheels[wheel]).position.y - RADIUS
    }

    fn arm(&self, canvas: &mut Canvas, points: &[Vec3], radius: f64, colour: Color32) {
        for pair in points.windows(2) {
            canvas.capsule(pair[0], pair[1], radius, colour);
        }
    }

    fn draw_rover(&self, canvas: &mut Canvas) {
        let pose = self.pose(self.body);
        let gold = Color32::from_rgb(206, 158, 72);
        outdoor::block(canvas, pose, Vec3::ZERO, BODY_HALF, palette::TEAL);
        let skirt = Vec3::new(BODY_HALF.x + 0.01, 0.05, BODY_HALF.z + 0.01);
        outdoor::block(canvas, pose, Vec3::Y * -0.07, skirt, gold);
        let deck = Vec3::new(0.52, 0.012, 0.44);
        outdoor::block(
            canvas,
            pose,
            Vec3::new(-0.06, BODY_HALF.y + 0.04, 0.0),
            deck,
            Color32::from_rgb(38, 52, 96),
        );
        for i in 0..5 {
            let x = -0.46 + 0.2 * i as f64;
            outdoor::block(
                canvas,
                pose,
                Vec3::new(x, BODY_HALF.y + 0.054, 0.0),
                Vec3::new(0.004, 0.003, 0.44),
                palette::STEEL,
            );
        }
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z));
        canvas.capsule(
            at(0.36, 0.14, 0.2),
            at(0.36, 0.62, 0.2),
            0.022,
            palette::STEEL,
        );
        outdoor::block(
            canvas,
            pose,
            Vec3::new(0.38, 0.66, 0.2),
            Vec3::new(0.05, 0.05, 0.13),
            palette::CORAL,
        );
        for z in [0.13, 0.27] {
            canvas.cylinder(
                at(0.42, 0.66, z),
                at(0.46, 0.66, z),
                0.032,
                palette::GRAPHITE,
            );
        }
        canvas.capsule(
            at(-0.5, 0.14, -0.2),
            at(-0.5, 0.42, -0.2),
            0.008,
            palette::STEEL,
        );
        canvas.cylinder(
            at(-0.5, 0.42, -0.2),
            at(-0.51, 0.45, -0.19),
            0.12,
            palette::IVORY,
        );
        let bar = self.pose(self.bar);
        let end = |z: f64| bar.transform_point(Vec3::Z * z);
        canvas.capsule(end(-BAR_HALF), end(BAR_HALF), 0.02, palette::CORAL);
        canvas.cylinder(
            bar.transform_point(Vec3::Y * -0.06),
            bar.transform_point(Vec3::Y * 0.035),
            0.04,
            palette::GRAPHITE,
        );
        for (k, side) in self.sides.iter().enumerate() {
            let out: f64 = if k == 0 { -0.16 } else { 0.16 };
            let rocker = self.pose(side.rocker);
            let horn = rocker.transform_point(Vec3::Y * BAR_RISE);
            canvas.capsule(rocker.position, horn, 0.022, palette::STEEL);
            canvas.capsule(end(BAR_HALF * out.signum()), horn, 0.013, palette::CORAL);
            let bogie = self.pose(side.bogie);
            let r =
                |x: f64, y: f64| rocker.transform_point(Vec3::new(x - ROCKER.x, y - ROCKER.y, 0.0));
            let b =
                |x: f64, y: f64| bogie.transform_point(Vec3::new(x - BOGIE.x, y - BOGIE.y, 0.0));
            let elbow = 0.5;
            self.arm(
                canvas,
                &[
                    r(BOGIE.x, BOGIE.y),
                    r(BOGIE.x + 0.14, elbow),
                    r(ROCKER.x, ROCKER.y),
                    r(0.45, elbow + 0.02),
                    r(FRONT, 0.36),
                    r(FRONT, RADIUS),
                ],
                0.03,
                palette::STEEL,
            );
            self.arm(
                canvas,
                &[
                    b(MIDDLE, RADIUS),
                    b(MIDDLE - 0.02, 0.32),
                    b(BOGIE.x, BOGIE.y),
                    b(REAR + 0.02, 0.32),
                    b(REAR, RADIUS),
                ],
                0.026,
                gold,
            );
            for (joint, radius) in [(rocker, 0.06), (bogie, 0.05)] {
                let z = joint.rotation * Vec3::Z * 0.06;
                canvas.cylinder(
                    joint.position - z,
                    joint.position + z,
                    radius,
                    palette::GRAPHITE,
                );
            }
            let ends = [r(FRONT, RADIUS), b(MIDDLE, RADIUS), b(REAR, RADIUS)];
            for (hub, wheel) in ends.iter().zip(&self.wheels[3 * k..3 * k + 3]) {
                let w = self.pose(*wheel);
                canvas.cylinder(
                    *hub,
                    *hub + w.rotation * Vec3::Z * out,
                    0.03,
                    palette::STEEL,
                );
                outdoor::wheel(canvas, w, RADIUS, WIDTH, palette::AMBER);
                outdoor::lugs(canvas, w, RADIUS - 0.004, WIDTH, 20);
            }
        }
    }
}

impl Scene for Rover {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = PACE * dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            self.time += h;
        }
        let tilt = pitch(self.pose(self.body));
        let rockers = [0, 1].map(|k| pitch(self.pose(self.sides[k].rocker)));
        self.differential_error = self
            .differential_error
            .max((tilt - 0.5 * (rockers[0] + rockers[1])).abs());
        self.peak_tilt = self.peak_tilt.max(tilt.abs());
        self.peak_rocker = rockers.iter().fold(self.peak_rocker, |m, r| m.max(r.abs()));
        if self.time > 0.6 && self.time < 1.2 {
            let loads = self.loads(h);
            self.settled_loads.resize(loads.len(), 0.0);
            for (sum, load) in self.settled_loads.iter_mut().zip(loads) {
                *sum += load;
            }
            self.settled_count += 1;
        }
        let on = |rover: &Self, k: usize, rise: f64| {
            let x = rover.pose(rover.wheels[k]).position.x;
            let near = (rover.lift(k) - rise).abs() < 0.004;
            near && if rise > 0.0 {
                x > TALL_AT[0]
            } else {
                x < TALL_AT[0]
            }
        };
        if [0, 3].iter().all(|&k| on(self, k, TALL))
            && [1, 2, 4, 5].iter().all(|&k| on(self, k, 0.0))
        {
            self.front_up.push(tilt);
        }
        for side in &self.sides {
            for joint in side.pivots {
                let (a, b) = rigid::joint_anchors(&self.world, joint)?;
                self.pin_gap = self.pin_gap.max(a.distance(b));
            }
        }
        self.highest = self
            .highest
            .max((0..6).map(|k| self.lift(k)).fold(f64::INFINITY, f64::min));
        self.trail
            .push([0, 1, 2].map(|k| self.pose(self.wheels[3 + k]).position));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (x, z, height) in BLOCKS {
            let half = Vec3::new(0.5 * (x[1] - x[0]), 0.5 * height, 0.5 * (z[1] - z[0]));
            let centre = Vec3::new(0.5 * (x[0] + x[1]), half.y, 0.5 * (z[0] + z[1]));
            let paint = palette::mix(palette::AMBER, palette::IVORY, 0.35);
            outdoor::tiled(canvas, |canvas| {
                canvas.cuboid(Transform::from_translation(centre), half, paint);
            });
        }
        for (k, colour) in [palette::CORAL, palette::AMBER, palette::TEAL]
            .iter()
            .enumerate()
        {
            let points: Vec<Vec3> = self
                .trail
                .iter()
                .step_by(3)
                .map(|p| p[k] + Vec3::Z * (0.5 * WIDTH + 0.012))
                .collect();
            canvas.polyline(&points, 0.008, *colour);
        }
        canvas.hero(|canvas| self.draw_rover(canvas));
        let tilt = pitch(self.pose(self.body)).to_degrees();
        let rockers = [0, 1].map(|k| pitch(self.pose(self.sides[k].rocker)).to_degrees());
        canvas.text(format!(
            "tall block {:.0} mm   wheel diameter {:.0} mm",
            TALL * 1e3,
            2e3 * RADIUS
        ));
        let shown = |v: f64, step: f64| (v / step).round() * step + 0.0;
        canvas.text(format!(
            "rocker tilt  left {:6.1}  right {:6.1} deg",
            shown(rockers[0], 0.1),
            shown(rockers[1], 0.1)
        ));
        canvas.text(format!("body tilt    {:6.1} deg", shown(tilt, 0.1)));
        let lifts: Vec<String> = [0, 1, 2, 3, 4, 5]
            .iter()
            .map(|&k| format!("{:4.0}", shown(self.lift(k) * 1e3, 1.0)))
            .collect();
        canvas.text(format!("wheel heights mm  {}", lifts.join(" ")));
        canvas.focus = Some(self.pose(self.body).position + Vec3::new(0.2, -0.22, 0.0));
        let View::Fixed(view) = SPEC.view else { return };
        canvas.camera = Some(crate::render::draw::Camera {
            yaw: view.yaw - 0.02 * self.time,
            ..view
        });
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
        let share = total_mass() * 9.81 / 6.0;
        let uneven = if self.settled_count == 0 {
            f64::NAN
        } else {
            let whole = self.settled_count as f64 * share;
            self.settled_loads
                .iter()
                .map(|l| 100.0 * (l / whole - 1.0).abs())
                .fold(0.0, f64::max)
        };
        let measured = self.front_up.iter().sum::<f64>() / self.front_up.len().max(1) as f64;
        let wanted = rocker_pitch(TALL);
        let last = self.pose(self.wheels[2]).position.x;
        vec![
            Check::at_most(
                "wheel load off a sixth of the weight, on the flat",
                uneven,
                8.0,
                "%",
            ),
            Check::at_least(
                "tall block / wheel diameter",
                TALL / (2.0 * RADIUS),
                1.0,
                "",
            ),
            Check::at_least(
                "frames with only the front wheels up",
                self.front_up.len() as f64,
                5.0,
                "",
            ),
            Check::at_most(
                "body tilt then, off the linkage geometry",
                (measured - wanted).abs().to_degrees(),
                0.5,
                "deg",
            ),
            Check::at_most(
                "body tilt off the mean rocker tilt",
                self.differential_error.to_degrees(),
                0.3,
                "deg",
            ),
            Check::at_most(
                "body tilt past the steepest rocker tilt",
                (self.peak_tilt - self.peak_rocker).to_degrees(),
                self.differential_error.to_degrees(),
                "deg",
            ),
            Check::at_least(
                "lowest wheel at the top",
                self.highest * 1e3,
                0.98 * TALL * 1e3,
                "mm",
            ),
            Check::at_least(
                "rear wheel past the edge of the tall block",
                last - TALL_AT[0],
                0.0,
                "m",
            ),
            Check::at_most("pivot gap", self.pin_gap * 1e3, 1.0, "mm"),
        ]
    }
}
