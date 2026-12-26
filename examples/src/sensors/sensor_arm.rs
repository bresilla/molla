use crate::harness::prelude::*;
use molla_core::BodyId;
use molla_sensors::{Mount, Noise, Sensor, SensorId, SensorKind, SensorRig, Zone};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use molla_solvers::devices::WorldReadout;

pub const SPEC: Spec = Spec {
    name: "sensor_arm",
    about: "An arm carries a box while sensors read its motion, the forces at its wrist and its touch pads.",
    look_for: "the HUD channels follow the motion: touch under the floor box stays at 9.81 N, the tray touch reads the carried box (4.9 N) and swings with the arm, wrist force tracks tray plus box weight.",
    view: View::Orbit {
        start: camera([0.38, 0.58, 0.0], 2.15, 0.9, 0.28),
        rate: 0.05,
    },
    seconds: 14.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 16;
const SHOULDER: Vec3 = Vec3::new(0.0, 0.62, 0.0);
const UPPER: f64 = 0.5;
const FORE: f64 = 0.45;
const TRAY_HALF: Vec3 = Vec3::new(0.15, 0.015, 0.15);
const CARGO_HALF: f64 = 0.07;
const CARGO_MASS: f64 = 0.5;
const TRAY_MASS: f64 = 0.5;
const FLOOR_BOX: Vec3 = Vec3::new(-0.55, 0.1, 0.55);
const SETTLE: f64 = 1.5;

struct Channels {
    accel: SensorId,
    gyro: SensorId,
    force: SensorId,
    torque: SensorId,
    tray_touch: SensorId,
    floor_touch: SensorId,
    joints: [SensorId; 4],
    drive: SensorId,
    kinetic: SensorId,
}

struct SensorArm {
    world: RigidWorld,
    readout: WorldReadout,
    rig: SensorRig,
    channels: Channels,
    links: [BodyHandle; 4],
    joints: [JointHandle; 4],
    motors: [JointMotor; 4],
    cargo: BodyHandle,
    floor_box: BodyHandle,
    time: f64,
    floor_touch_error: f64,
    resting_tray_touch: f64,
    resting_force: f64,
    cargo_slip: f64,
}

fn link(world: &mut RigidWorld, centre: Vec3, mass: f64, half: Vec3) -> Result<BodyHandle> {
    rigid::body(
        world,
        Transform::from_translation(centre),
        mass,
        rigid::box_inertia(mass, half),
    )
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.9)?;
    let elbow = SHOULDER + Vec3::X * UPPER;
    let wrist = elbow + Vec3::X * FORE;
    let turret = link(
        &mut world,
        SHOULDER - Vec3::Y * 0.06,
        3.0,
        Vec3::new(0.09, 0.06, 0.09),
    )?;
    let upper = link(
        &mut world,
        SHOULDER + Vec3::X * (0.5 * UPPER),
        2.0,
        Vec3::new(0.25, 0.04, 0.04),
    )?;
    let fore = link(
        &mut world,
        elbow + Vec3::X * (0.5 * FORE),
        1.5,
        Vec3::new(0.22, 0.035, 0.035),
    )?;
    let tray_centre = wrist + Vec3::X * TRAY_HALF.x;
    let tray = link(&mut world, tray_centre, TRAY_MASS, TRAY_HALF)?;
    rigid::collider(
        &mut world,
        tray,
        ColliderGeometry::Cuboid {
            half_extents: TRAY_HALF,
        },
        0.9,
        0.0,
    )?;
    let base = SHOULDER - Vec3::Y * 0.12;
    let joints = [
        rigid::joint(&mut world, None, turret, JointType::Revolute, base, Vec3::Y)?,
        rigid::joint(
            &mut world,
            Some(turret),
            upper,
            JointType::Revolute,
            SHOULDER,
            Vec3::Z,
        )?,
        rigid::joint(
            &mut world,
            Some(upper),
            fore,
            JointType::Revolute,
            elbow,
            Vec3::Z,
        )?,
        rigid::joint(
            &mut world,
            Some(fore),
            tray,
            JointType::Revolute,
            wrist,
            Vec3::Z,
        )?,
    ];
    let cargo_at = tray_centre + Vec3::Y * (TRAY_HALF.y + CARGO_HALF);
    let cargo = link(&mut world, cargo_at, CARGO_MASS, Vec3::splat(CARGO_HALF))?;
    rigid::collider(
        &mut world,
        cargo,
        ColliderGeometry::Cuboid {
            half_extents: Vec3::splat(CARGO_HALF),
        },
        0.9,
        0.0,
    )?;
    let floor_box = link(&mut world, FLOOR_BOX, 1.0, Vec3::splat(0.1))?;
    rigid::collider(
        &mut world,
        floor_box,
        ColliderGeometry::Cuboid {
            half_extents: Vec3::splat(0.1),
        },
        0.9,
        0.0,
    )?;
    let mut pedestal = ColliderDesc::new(ColliderGeometry::Cylinder {
        half_height: 0.25,
        radius: 0.08,
    });
    pedestal.pose = Transform::from_translation(Vec3::Y * 0.25);
    world.scene.insert_collider(pedestal)?;
    let motors = [1500.0, 3000.0, 2000.0, 600.0].map(|gain| JointMotor {
        mode: JointTargetMode::Position,
        stiffness: gain,
        damping: 0.12 * gain,
        max_force: 400.0,
        ..JointMotor::default()
    });
    for (joint, motor) in joints.iter().zip(motors) {
        world
            .scene
            .set_joint_motor(*joint, JointAxis::AngX, motor)?;
    }
    let id = |b: BodyHandle| -> Result<BodyId> {
        world
            .scene
            .body_index(b)
            .ok_or_else(|| "missing body".into())
    };
    let model = world.scene.model();
    let mut rig = SensorRig::new(model, 7)?;
    let wrist_mount = Mount::at(id(tray)?, -Vec3::X * TRAY_HALF.x);
    let imu_noise = |std: f64| Noise::white(std);
    let mut add = |s: Sensor| rig.add(model, s);
    let channels = Channels {
        accel: add(
            Sensor::from(SensorKind::Accelerometer(wrist_mount)).with_noise(imu_noise(0.02))
        )?,
        gyro: add(Sensor::from(SensorKind::Gyro(wrist_mount)).with_noise(imu_noise(0.002)))?,
        force: add(SensorKind::Force(wrist_mount).into())?,
        torque: add(SensorKind::Torque(wrist_mount).into())?,
        tray_touch: add(SensorKind::Touch {
            body: id(tray)?,
            zone: Some(Zone::Box {
                pose: Transform::from_translation(Vec3::Y * TRAY_HALF.y),
                half_extents: Vec3::new(TRAY_HALF.x, 0.01, TRAY_HALF.z),
            }),
        }
        .into())?,
        floor_touch: add(SensorKind::Touch {
            body: id(floor_box)?,
            zone: Some(Zone::Box {
                pose: Transform::from_translation(-Vec3::Y * 0.1),
                half_extents: Vec3::new(0.1, 0.01, 0.1),
            }),
        }
        .into())?,
        joints: [
            add(SensorKind::JointPos(world.scene.joint_index(joints[0]).ok_or("joint")?).into())?,
            add(SensorKind::JointPos(world.scene.joint_index(joints[1]).ok_or("joint")?).into())?,
            add(SensorKind::JointPos(world.scene.joint_index(joints[2]).ok_or("joint")?).into())?,
            add(SensorKind::JointPos(world.scene.joint_index(joints[3]).ok_or("joint")?).into())?,
        ],
        drive: add(SensorKind::ActuatorFrc(molla_sensors::Actuator {
            joint: world.scene.joint_index(joints[1]).ok_or("joint")?,
            axis: 0,
        })
        .into())?,
        kinetic: add(SensorKind::EKinetic.into())?,
    };
    Ok(Box::new(SensorArm {
        world,
        readout: WorldReadout::new(),
        rig,
        channels,
        links: [turret, upper, fore, tray],
        joints,
        motors,
        cargo,
        floor_box,
        time: 0.0,
        floor_touch_error: 0.0,
        resting_tray_touch: 0.0,
        resting_force: 0.0,
        cargo_slip: 0.0,
    }))
}

/// Joint targets at time `t`: yaw, shoulder, elbow, and a wrist that keeps the tray level.
fn targets(t: f64) -> [f64; 4] {
    let s = ((t - SETTLE) / 1.5).clamp(0.0, 1.0);
    let ramp = s * s * (3.0 - 2.0 * s);
    let m = (t - SETTLE).max(0.0);
    let yaw = ramp * 0.9 * (0.45 * m).sin();
    let shoulder = ramp * (0.22 + 0.2 * (0.7 * m).sin());
    let elbow = ramp * (-0.45 + 0.25 * (0.7 * m + 1.2).sin());
    [yaw, shoulder, elbow, -(shoulder + elbow)]
}

impl SensorArm {
    fn v3(&self, id: SensorId) -> Vec3 {
        self.rig.read_vec3(id)
    }

    fn s(&self, id: SensorId) -> f64 {
        self.rig.read(id)[0]
    }

    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::IDENTITY)
    }
}

impl Scene for SensorArm {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            for ((joint, motor), target) in self
                .joints
                .iter()
                .zip(&mut self.motors)
                .zip(targets(self.time))
            {
                motor.target_position = target;
                self.world
                    .scene
                    .set_joint_motor(*joint, JointAxis::AngX, *motor)?;
            }
            self.world.step(h)?;
            self.time += h;
            self.readout.capture(&self.world, h)?;
            self.rig.evaluate(self.readout.frame(&self.world))?;
            if self.time > 0.5 {
                let floor = self.s(self.channels.floor_touch);
                self.floor_touch_error = self.floor_touch_error.max((floor - 9.81).abs());
            }
            if self.time > 0.8 && self.time < SETTLE {
                self.resting_tray_touch = self.s(self.channels.tray_touch);
                self.resting_force = self.v3(self.channels.force).length();
            }
            let tray = self.pose(self.links[3]);
            let offset = tray.inverse_transform_point(self.pose(self.cargo).position);
            self.cargo_slip = self
                .cargo_slip
                .max(Vec3::new(offset.x, 0.0, offset.z).length());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.cylinder(Vec3::ZERO, Vec3::Y * 0.5, 0.08, palette::GRAPHITE);
        let anchors = [
            SHOULDER - Vec3::Y * 0.12,
            SHOULDER,
            SHOULDER + Vec3::X * UPPER,
            SHOULDER + Vec3::X * (UPPER + FORE),
        ];
        let rest = [
            SHOULDER - Vec3::Y * 0.06,
            SHOULDER + Vec3::X * (0.5 * UPPER),
            SHOULDER + Vec3::X * (UPPER + 0.5 * FORE),
        ];
        let world_anchor = |i: usize, body: usize| -> Vec3 {
            let rest_pose = Transform::from_translation(rest[body]);
            self.pose(self.links[body])
                .transform_point(rest_pose.inverse_transform_point(anchors[i]))
        };
        let shoulder = world_anchor(1, 0);
        let elbow = world_anchor(2, 1);
        let wrist = world_anchor(3, 2);
        canvas.cylinder(world_anchor(0, 0), shoulder, 0.07, palette::STEEL);
        canvas.capsule(shoulder, elbow, 0.045, palette::AMBER);
        canvas.capsule(elbow, wrist, 0.038, palette::AMBER);
        for joint in [shoulder, elbow, wrist] {
            canvas.ball(joint, 0.055, palette::GRAPHITE);
        }
        canvas.cuboid(self.pose(self.links[3]), TRAY_HALF, palette::IVORY);
        canvas.cuboid(
            self.pose(self.cargo),
            Vec3::splat(CARGO_HALF),
            palette::cycle(2),
        );
        canvas.cuboid(
            self.pose(self.floor_box),
            Vec3::splat(0.1),
            palette::cycle(4),
        );
        let force = self.v3(self.channels.force);
        let tray = self.pose(self.links[3]);
        let world_force = tray.rotation * force;
        canvas.polyline(
            &[wrist, wrist + world_force * 0.03],
            0.012,
            palette::cycle(1),
        );
        let touch = self.s(self.channels.floor_touch);
        let foot = FLOOR_BOX - Vec3::Y * 0.1;
        canvas.polyline(
            &[foot + Vec3::Y * 0.2, foot + Vec3::Y * (0.2 + 0.03 * touch)],
            0.012,
            palette::cycle(3),
        );
        let a = self.v3(self.channels.accel);
        let g = self.v3(self.channels.gyro);
        let t = self.v3(self.channels.torque);
        let q: Vec<f64> = self.channels.joints.iter().map(|&j| self.s(j)).collect();
        canvas.text(format!(
            "t {:5.2} s   sensor rig on the physics state, 16 substeps per frame",
            self.time
        ));
        canvas.text(format!(
            "wrist IMU accel  [{:6.2} {:6.2} {:6.2}] m/s2",
            a.x, a.y, a.z
        ));
        canvas.text(format!(
            "wrist IMU gyro   [{:6.2} {:6.2} {:6.2}] rad/s",
            g.x, g.y, g.z
        ));
        canvas.text(format!(
            "wrist force      [{:6.2} {:6.2} {:6.2}] N  |F| {:5.2}",
            force.x,
            force.y,
            force.z,
            force.length()
        ));
        canvas.text(format!(
            "wrist torque     [{:6.2} {:6.2} {:6.2}] N m",
            t.x, t.y, t.z
        ));
        canvas.text(format!(
            "touch tray pad   {:6.2} N   (carried box {:.2} N)",
            self.s(self.channels.tray_touch),
            CARGO_MASS * 9.81
        ));
        canvas.text(format!(
            "touch floor box  {:6.2} N   (1 kg box 9.81 N)",
            touch
        ));
        canvas.text(format!(
            "joints q [{:6.2} {:6.2} {:6.2} {:6.2}] rad",
            q[0], q[1], q[2], q[3]
        ));
        canvas.text(format!(
            "shoulder drive   {:6.2} N m   kinetic {:6.3} J",
            self.s(self.channels.drive),
            self.s(self.channels.kinetic)
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let carried = CARGO_MASS * 9.81;
        vec![
            Check::at_most("floor box touch error", self.floor_touch_error, 0.2, "N"),
            Check::at_most(
                "resting tray touch error",
                (self.resting_tray_touch - carried).abs(),
                0.1,
                "N",
            ),
            Check::at_most(
                "resting wrist force error",
                (self.resting_force - (CARGO_MASS + TRAY_MASS) * 9.81).abs(),
                0.15,
                "N",
            ),
            Check::at_most("box slip on tray", self.cargo_slip, 0.05, "m"),
        ]
    }
}
