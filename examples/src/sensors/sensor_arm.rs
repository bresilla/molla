use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use molla_core::BodyId;
use molla_sensors::{Mount, Sensor, SensorId, SensorKind, SensorRig, Zone};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use molla_solvers::devices::WorldReadout;

pub const SPEC: Spec = Spec {
    name: "sensor_arm",
    about: "An arm carries a box while sensors read the force at its wrist and on its touch pads.",
    look_for: "the box on the floor always reads its weight, 9.8 N; the reading of the tray stays near the 4.9 N of the carried box and moves a little as the arm speeds up and slows down; the wrist feels tray and box together; the graphs on the right show each reading over time, with the weight at rest as a pale band.",
    view: View::Orbit {
        start: camera([0.2, 0.5, 0.1], 3.1, 0.9, 0.28),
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
const FLOOR_BOX_MASS: f64 = 1.0;
const FLOOR_BOX: Vec3 = Vec3::new(-0.55, 0.1, 0.55);
const SETTLE: f64 = 1.5;

struct Channels {
    force: SensorId,
    tray_touch: SensorId,
    floor_touch: SensorId,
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
    /// Time and the forces (N) at the wrist, on the tray and under the floor box, once per frame.
    history: Vec<(f64, [f64; 3])>,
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
    let floor_box = link(&mut world, FLOOR_BOX, FLOOR_BOX_MASS, Vec3::splat(0.1))?;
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
    let mut add = |s: Sensor| rig.add(model, s);
    let channels = Channels {
        force: add(SensorKind::Force(wrist_mount).into())?,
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
        history: Vec::new(),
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

    /// Forces (N) at the wrist, on the tray and under the floor box.
    fn readings(&self) -> [f64; 3] {
        [
            self.v3(self.channels.force).length(),
            self.s(self.channels.tray_touch),
            self.s(self.channels.floor_touch),
        ]
    }

    /// The three readings over time, each over the weight that it carries at rest.
    fn graphs(&self) -> Panel {
        let mut sheet = Sheet::default().with_letters(20.0);
        let rows = [
            (
                "force at the wrist (N)",
                "tray and box at rest",
                palette::ROSE,
                CARGO_MASS + TRAY_MASS,
            ),
            (
                "box on the tray (N)",
                "weight of the box",
                palette::cycle(2),
                CARGO_MASS,
            ),
            (
                "box on the floor (N)",
                "weight of the box",
                palette::cycle(4),
                FLOOR_BOX_MASS,
            ),
        ];
        for (k, (name, rest, colour, mass)) in rows.into_iter().enumerate() {
            let top = 44 + 312 * k;
            let area = Area(48, top, 852, 226);
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y: (0.0, 15.0),
                x_ticks: &[0.0, 4.0, 8.0, 12.0],
                y_ticks: &[0.0, 5.0, 10.0, 15.0],
            };
            let map = sheet.axes(area, &axes);
            let weight = 9.81 * mass;
            let band = [(0.0, weight), (SPEC.seconds, weight)];
            sheet.curve(area, &map, band, 9.0, palette::STEEL);
            let line = self.history.iter().map(|(t, forces)| (*t, forces[k]));
            sheet.curve(area, &map, line, 3.0, colour);
            sheet.text(48, top - 32, name, colour);
            sheet.text(420, top - 32, format!("pale: {rest}"), palette::STEEL);
        }
        sheet.into_panel("what the three sensors feel over time (s)")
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
        self.history.push((self.time, self.readings()));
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
        canvas.cuboid(self.pose(self.links[3]), TRAY_HALF, palette::TEAL);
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
        let [wrist_force, tray_touch, floor_touch] = self.readings();
        canvas.text(format!("force at the wrist  {wrist_force:4.1} N"));
        canvas.text(format!("box on the tray     {tray_touch:4.1} N"));
        canvas.text(format!("box on the floor    {floor_touch:4.1} N"));
        canvas.panel(self.graphs());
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
