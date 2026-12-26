use crate::harness::car::{self, Machine, MachineSpec};
use crate::harness::outdoor;
use crate::harness::prelude::*;
use molla_solvers::vehicle::{SteeringMotor, Vehicle, VehicleInput, VehicleWheel};
use molla_solvers::wheel_forces::WheelDesc;
use molla_vehicle::{
    BrushTire, Clutch, Coupling, DiffNode, Differential, Driveline, Engine, Gear, Gearbox,
    TireModel, TorqueCurve,
};
use std::f64::consts::PI;
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "truck_trailer",
    about: "A truck weaves its 12 t trailer through three cones, then backs it into a loading dock.",
    look_for: "the trailer cuts inside the truck's path at every cone; in reverse the driver steers the wrong way first to swing the trailer into line, and it stops square in the dock.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 19.5, 0.62, 0.34)),
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Simulated seconds per second of video.
const PACE: f64 = 1.75;
const SUBSTEPS: usize = 8;
const SPEED: f64 = 6.5;
const BACK_SPEED: f64 = 2.6;
const FIRST_CONE: f64 = 22.0;
const SPACING: f64 = 23.0;
const CONES: usize = 3;
const AMPLITUDE: f64 = 2.9;
const LOOKAHEAD: f64 = 6.0;
/// Rear axle position where the truck brakes for the reversing manoeuvre.
const TURNAROUND: f64 = 97.0;
/// Lane the truck leaves the cones on, and the lane of the dock.
const EXIT_LANE: f64 = 6.5;
const DOCK_LANE: f64 = 9.0;
/// Trailer axle position at the dock.
const DOCK: f64 = 61.0;

const WHEELBASE: f64 = 3.7;
/// Fifth wheel ahead of the truck's rear axle.
const COUPLING: f64 = 0.4;
const COUPLING_HEIGHT: f64 = 1.15;
/// Kingpin to the middle of the trailer's tandem axle.
const TRAILER_BASE: f64 = 7.4;
const TANDEM: f64 = 0.62;
const TRAILER_MASS: f64 = 11_200.0;
const TRAILER_WHEEL: f64 = 200.0;
const TRAILER_RADIUS: f64 = 0.48;
const TRAILER_TRACK: f64 = 2.0;
const TRAILER_COM: Vec3 = Vec3::new(-4.4, 0.55, 0.0);
const BOX_HALF: Vec3 = Vec3::new(4.9, 1.2, 1.25);
const BOX_AT: Vec3 = Vec3::new(-4.1, 1.45, 0.0);

fn tyre(radius: f64, _load: f64) -> Arc<dyn TireModel> {
    Arc::new(BrushTire::from_slip_stiffness(
        radius,
        25_000.0,
        0.2 * radius,
        12.0,
        12.0,
        0.9,
    ))
}

fn truck_spec() -> MachineSpec {
    MachineSpec {
        chassis_mass: 6200.0,
        body_half: Vec3::new(2.6, 0.5, 1.1),
        cabin: true,
        wheel_mass: 110.0,
        wheel_inertia: 13.0,
        radius: 0.5,
        width: 0.42,
        wheelbase: WHEELBASE,
        com_ahead: 2.3,
        com_height: 0.95,
        track: 2.0,
        tyre,
        brake_torque: 11_000.0,
    }
}

fn driveline() -> Driveline {
    Driveline {
        engine: Engine {
            curve: TorqueCurve::new(vec![[0.0, 900.0], [120.0, 1700.0], [230.0, 1300.0]])
                .expect("torque curve"),
            inertia: 2.5,
            idle: 60.0,
            redline: 230.0,
            drag: 0.6,
        },
        coupling: Coupling::Clutch(Clutch {
            stiffness: 500.0,
            capacity: 3000.0,
            engage: [65.0, 100.0],
        }),
        gearbox: Gearbox {
            forward: vec![5.5, 3.4, 2.1, 1.35],
            reverse: 5.2,
            final_drive: 4.4,
            efficiency: 0.93,
            shift_up: 205.0,
            shift_down: 90.0,
            shift_time: 0.5,
        },
        diff: DiffNode::axle(Differential::Open, 2, 3),
        pto: None,
    }
}

/// Lateral position (+Z) of the driven line at `x`; cones stand on z = 0 at its extremes.
fn line(x: f64) -> f64 {
    let start = FIRST_CONE - 0.5 * SPACING;
    let end = start + CONES as f64 * SPACING;
    if x < start {
        0.0
    } else if x < end {
        AMPLITUDE * (PI * (x - start) / SPACING).sin()
    } else {
        let s = ((x - end) / 20.0).min(1.0);
        EXIT_LANE * s * s * (3.0 - 2.0 * s)
    }
}

fn cone(i: usize) -> Vec3 {
    Vec3::new(FIRST_CONE + i as f64 * SPACING, 0.0, 0.0)
}

fn wrap(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}

/// Heading angle of a pose, positive to the left of +X.
fn yaw(pose: Transform) -> f64 {
    let h = pose.rotation * Vec3::X;
    (-h.z).atan2(h.x)
}

/// Rate of the hitch angle of a no-slip trailer behind a truck moving at `v` along its heading
/// and turning at `w`.
fn hitch_rate(angle: f64, v: f64, w: f64) -> f64 {
    w - (v * angle.sin() + COUPLING * w * angle.cos()) / TRAILER_BASE
}

#[derive(Clone, Copy, PartialEq)]
enum Leg {
    Forward,
    Stopping(f64),
    Reverse,
    Docked,
}

struct Rig {
    world: RigidWorld,
    truck: Machine,
    trailer: BodyHandle,
    axles: Vehicle,
    kingpin: JointHandle,
    time: f64,
    leg: Leg,
    steer: f64,
    /// Hitch angle integrated from the start by the no-slip model.
    model: f64,
    model_error: f64,
    /// Start time, start angle and running prediction of the current reversing window.
    window: Option<(f64, f64)>,
    window_error: f64,
    windows: usize,
    peak: [f64; 2],
    clearance: f64,
    pin_gap: f64,
    trail: Vec<[Vec3; 2]>,
}

fn trailer_wheels(world: &mut RigidWorld, trailer: BodyHandle, pin: Vec3) -> Result<Vehicle> {
    let load = (TRAILER_MASS * -TRAILER_COM.x / TRAILER_BASE + 4.0 * TRAILER_WHEEL) * car::G / 4.0;
    let stiffness = load / (0.045 * TRAILER_RADIUS);
    let com = pin + TRAILER_COM;
    let mut wheels = Vec::new();
    for (along, side) in [
        (TANDEM, -1.0),
        (TANDEM, 1.0),
        (-TANDEM, -1.0),
        (-TANDEM, 1.0),
    ] {
        let hub = Vec3::new(
            pin.x - TRAILER_BASE + along,
            TRAILER_RADIUS - load / stiffness,
            side * 0.5 * TRAILER_TRACK,
        );
        let wheel = rigid::body(
            world,
            Transform::from_translation(hub),
            TRAILER_WHEEL,
            Vec3::new(9.0, 9.0, 16.0),
        )?;
        let spin = world.scene.insert_joint(molla_sim::runtime::JointDesc {
            parent: Some(trailer),
            child: wheel,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(hub - com),
            frame_child: Transform::IDENTITY,
            axis: -Vec3::Z,
        })?;
        world.wheels.insert(
            &world.scene,
            WheelDesc {
                body: wheel,
                spin_joint: spin,
                heading_body: trailer,
                local_heading: Vec3::X,
                local_hub: Vec3::ZERO,
                spin_sign: 1.0,
                radius: TRAILER_RADIUS,
                normal_stiffness: stiffness,
                normal_damping: 0.4 * (stiffness * load / car::G).sqrt(),
                tire: tyre(TRAILER_RADIUS, load),
            },
        )?;
        wheels.push(VehicleWheel {
            body: wheel,
            steer: None,
            brake_torque: 9000.0,
            handbrake_torque: 0.0,
        });
    }
    let fixed = SteeringMotor {
        stiffness: 0.0,
        damping: 0.0,
        max_torque: 0.0,
        max_angle: 0.0,
    };
    Ok(Vehicle::new(wheels, TRAILER_BASE, fixed))
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(400.0, 0.0, 400.0), 1.0, None)?;
    let mut truck = car::build(&mut world, truck_spec(), Vec3::ZERO)?;
    truck.vehicle.steering.max_angle = 0.75;
    truck.vehicle = truck
        .vehicle
        .clone()
        .with_driveline(driveline(), Gear::Forward(2), true)?;
    let pin = Vec3::new(COUPLING, COUPLING_HEIGHT, 0.0);
    let inertia = rigid::box_inertia(TRAILER_MASS, Vec3::new(4.9, 1.0, 1.2));
    let trailer = rigid::body(
        &mut world,
        Transform::from_translation(pin + TRAILER_COM),
        TRAILER_MASS,
        inertia,
    )?;
    let axles = trailer_wheels(&mut world, trailer, pin)?;
    let kingpin = rigid::joint(
        &mut world,
        Some(truck.chassis),
        trailer,
        JointType::Ball,
        pin,
        Vec3::Y,
    )?;
    let mut rig = Rig {
        world,
        truck,
        trailer,
        axles,
        kingpin,
        time: 0.0,
        leg: Leg::Forward,
        steer: 0.0,
        model: 0.0,
        model_error: 0.0,
        window: None,
        window_error: 0.0,
        windows: 0,
        peak: [0.0; 2],
        clearance: f64::INFINITY,
        pin_gap: 0.0,
        trail: Vec::new(),
    };
    for _ in 0..120 {
        rig.advance(VehicleInput::default(), 1.0 / 120.0)?;
    }
    rig.launch(SPEED)?;
    Ok(Box::new(rig))
}

impl Rig {
    fn launch(&mut self, speed: f64) -> Result<()> {
        self.truck.launch(&mut self.world, speed)?;
        let v = Vec3::X * speed;
        self.world
            .scene
            .set_body_velocity(self.trailer, SpatialVector::new(v, Vec3::ZERO))?;
        for w in &self.axles.wheels {
            self.world.scene.set_body_velocity(
                w.body,
                SpatialVector::new(v, -Vec3::Z * (speed / TRAILER_RADIUS)),
            )?;
        }
        Ok(())
    }

    fn advance(&mut self, input: VehicleInput, h: f64) -> Result<()> {
        self.truck.vehicle.apply(&mut self.world, input, h)?;
        let trailing = VehicleInput {
            brake: input.brake,
            ..Default::default()
        };
        self.axles.apply(&mut self.world, trailing, h)?;
        let vehicle = &mut self.truck.vehicle;
        self.world.step_with_forces(
            h,
            |_, _| false,
            |_, state, h, wrenches| vehicle.drive(state, h, wrenches),
        )?;
        Ok(())
    }

    fn trailer_pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.trailer)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Trailer body frame moved to its kingpin.
    fn pin_pose(&self) -> Transform {
        self.trailer_pose()
            .compose(&Transform::from_translation(-TRAILER_COM))
    }

    /// Ground point under the middle of the tandem axle.
    fn trailer_axle(&self) -> Vec3 {
        self.pin_pose()
            .transform_point(-Vec3::X * TRAILER_BASE)
            .with_y(0.0)
    }

    /// Point the camera follows: above the middle between bumper and rear doors.
    fn aim(&self) -> Vec3 {
        let ahead = self.truck.pose(&self.world).rotation * Vec3::X * 5.0;
        let doors = self.pin_pose().transform_point(-Vec3::X * 9.0);
        ((self.truck_axle() + ahead + doors) * 0.5).with_y(1.2)
    }

    fn truck_axle(&self) -> Vec3 {
        let pose = self.truck.pose(&self.world);
        (pose.position - pose.rotation * Vec3::X * self.truck.spec.com_ahead).with_y(0.0)
    }

    fn hitch_angle(&self) -> f64 {
        wrap(yaw(self.truck.pose(&self.world)) - yaw(self.trailer_pose()))
    }

    /// Speed along the truck's heading and its yaw rate, at the rear axle.
    fn truck_motion(&self) -> (f64, f64) {
        let twist = self.truck.velocity(&self.world);
        let heading = self.truck.heading(&self.world);
        (twist.linear.dot(heading), twist.angular.y)
    }

    fn forward_input(&mut self, v: f64) -> VehicleInput {
        let rear = self.truck_axle();
        let heading = yaw(self.truck.pose(&self.world));
        let x = rear.x + LOOKAHEAD;
        let to = Vec3::new(x, 0.0, line(x)) - rear;
        let alpha = wrap((-to.z).atan2(to.x) - heading);
        self.steer = (2.0 * WHEELBASE * alpha.sin() / to.length()).atan();
        VehicleInput {
            throttle: (0.6 * (SPEED - v)).clamp(0.0, 1.0),
            brake: (0.2 * (v - SPEED - 0.4)).clamp(0.0, 1.0),
            steer: self.steer,
            ..Default::default()
        }
    }

    /// Steer that drives the trailer axle back onto the dock lane: the lane error sets a trailer
    /// heading, the heading error a hitch angle, and the no-slip model inverts to the steer.
    fn reverse_input(&mut self, v: f64) -> VehicleInput {
        let axle = self.trailer_axle();
        let heading = yaw(self.trailer_pose());
        let angle = self.hitch_angle();
        let left_error = DOCK_LANE - axle.z;
        let wanted_heading = (0.13 * left_error).clamp(-0.32, 0.32).asin();
        let turn = 0.34 * TRAILER_BASE * wrap(heading - wanted_heading);
        let wanted_angle = turn.clamp(-0.5, 0.5).asin();
        let curvature = 0.75 * (angle - wanted_angle) + angle.sin() / TRAILER_BASE;
        self.steer = (WHEELBASE * curvature).atan().clamp(-0.7, 0.7);
        let left = axle.x - DOCK;
        let speed = BACK_SPEED.min(0.35 + 0.55 * left.max(0.0));
        VehicleInput {
            throttle: (0.7 * (speed + v)).clamp(0.0, 0.8),
            brake: if left < 0.05 {
                0.6
            } else {
                (0.5 * (-v - speed - 0.1)).clamp(0.0, 0.5)
            },
            steer: self.steer,
            ..Default::default()
        }
    }

    fn set_gear(&mut self, gear: Gear) {
        if let Some(power) = &mut self.truck.vehicle.powertrain {
            power.state.gear = gear;
            power.state.automatic = matches!(gear, Gear::Forward(_));
        }
    }

    fn control(&mut self) -> VehicleInput {
        let (v, _) = self.truck_motion();
        match self.leg {
            Leg::Forward => {
                if self.truck_axle().x > TURNAROUND {
                    self.leg = Leg::Stopping(self.time);
                }
                self.forward_input(v)
            }
            Leg::Stopping(since) => {
                if v.abs() < 0.05 && self.time - since > 0.5 {
                    self.set_gear(Gear::Reverse);
                    self.leg = Leg::Reverse;
                }
                VehicleInput {
                    brake: 0.55,
                    steer: self.steer * (since - self.time).exp(),
                    ..Default::default()
                }
            }
            Leg::Reverse => {
                if self.trailer_axle().x < DOCK + 0.05 && v.abs() < 0.05 {
                    self.set_gear(Gear::Neutral);
                    self.leg = Leg::Docked;
                }
                self.reverse_input(v)
            }
            Leg::Docked => VehicleInput {
                brake: 1.0,
                steer: self.steer,
                ..Default::default()
            },
        }
    }

    /// Smallest gap between the cones and the trailer box or the truck body, seen from above.
    fn cone_gap(&self) -> f64 {
        let shapes = [
            (
                self.pin_pose()
                    .compose(&Transform::from_translation(BOX_AT)),
                BOX_HALF,
            ),
            (
                self.truck
                    .pose(&self.world)
                    .compose(&Transform::from_translation(Vec3::new(0.4, 0.0, 0.0))),
                Vec3::new(2.9, 1.0, 1.2),
            ),
        ];
        (0..CONES)
            .flat_map(|i| {
                shapes.map(|(pose, half)| {
                    let p = pose.inverse_transform_point(cone(i).with_y(pose.position.y));
                    let out = Vec3::new(p.x.abs() - half.x, 0.0, p.z.abs() - half.z);
                    out.max(Vec3::ZERO).length() + out.x.max(out.z).min(0.0)
                })
            })
            .fold(f64::INFINITY, f64::min)
            - 0.17
    }

    /// Compare the hitch angle with the no-slip model: free running from the start while
    /// driving forward, in fresh two-second predictions while reversing.
    fn compare(&mut self, h: f64) {
        let (v, w) = self.truck_motion();
        let angle = self.hitch_angle();
        match self.leg {
            Leg::Forward | Leg::Stopping(_) => {
                self.model += h * hitch_rate(self.model, v, w);
                self.model_error = self.model_error.max((self.model - angle).abs());
                self.peak[0] = self.peak[0].max(angle.abs());
            }
            Leg::Reverse => {
                let (since, predicted) = self.window.unwrap_or((self.time, angle));
                let predicted = predicted + h * hitch_rate(predicted, v, w);
                self.model = predicted;
                self.window_error = self.window_error.max((predicted - angle).abs());
                self.peak[1] = self.peak[1].max(angle.abs());
                self.window = Some((since, predicted));
                if self.time - since > 2.0 {
                    self.window = None;
                    self.windows += 1;
                }
            }
            Leg::Docked => self.model = angle,
        }
    }

    fn draw_truck(&self, canvas: &mut Canvas) {
        let pose = self.truck.pose(&self.world);
        let ground = pose.compose(&Transform::from_translation(Vec3::new(
            -self.truck.spec.com_ahead,
            -self.truck.spec.com_height,
            0.0,
        )));
        let paint = Color32::from_rgb(204, 72, 52);
        let dark = palette::mix(paint, palette::GRAPHITE, 0.6);
        outdoor::block(
            canvas,
            ground,
            Vec3::new(1.4, 0.72, 0.0),
            Vec3::new(2.5, 0.13, 0.45),
            palette::GRAPHITE,
        );
        let cab = [
            [2.25, 0.62],
            [4.95, 0.62],
            [5.0, 1.55],
            [4.72, 2.72],
            [4.3, 2.95],
            [2.25, 2.95],
        ];
        outdoor::prism(canvas, ground, &cab, 1.18, paint);
        let deflector = [[2.3, 2.95], [4.2, 2.95], [2.6, 3.7], [2.3, 3.75]];
        outdoor::prism(canvas, ground, &deflector, 1.0, dark);
        let screen = [[4.93, 1.75], [5.0, 1.72], [4.76, 2.62], [4.68, 2.62]];
        outdoor::prism(canvas, ground, &screen, 1.05, outdoor::GLASS);
        let window = [[3.45, 1.7], [4.6, 1.7], [4.42, 2.55], [3.45, 2.55]];
        outdoor::prism(canvas, ground, &window, 1.195, outdoor::GLASS);
        outdoor::block(
            canvas,
            ground,
            Vec3::new(4.98, 0.6, 0.0),
            Vec3::new(0.08, 0.16, 1.18),
            palette::STEEL,
        );
        for side in [-1.0, 1.0] {
            outdoor::block(
                canvas,
                ground,
                Vec3::new(5.0, 0.98, side * 0.85),
                Vec3::new(0.04, 0.1, 0.2),
                palette::IVORY,
            );
            let tank = ground.transform_point(Vec3::new(1.3, 0.68, side * 0.85));
            let along = ground.rotation * Vec3::X * 0.55;
            canvas.cylinder(tank - along, tank + along, 0.28, palette::STEEL);
        }
        let plate = ground.transform_point(Vec3::new(COUPLING, 1.0, 0.0));
        canvas.cylinder(plate, plate + Vec3::Y * 0.12, 0.45, palette::STEEL);
        for (i, w) in self.truck.vehicle.wheels.iter().enumerate() {
            if let Ok(p) = self.world.scene.body_pose(w.body) {
                let width = if i < 2 { 0.32 } else { 0.55 };
                outdoor::wheel(canvas, p, 0.5, width, palette::STEEL);
            }
        }
    }

    fn draw_trailer(&self, canvas: &mut Canvas) {
        let pin = self.pin_pose();
        let shell = Color32::from_rgb(226, 228, 224);
        outdoor::block(canvas, pin, BOX_AT, BOX_HALF, shell);
        let stripe = Vec3::new(BOX_HALF.x - 0.3, 0.16, BOX_HALF.z + 0.012);
        outdoor::block(
            canvas,
            pin,
            BOX_AT - Vec3::Y * 0.75,
            stripe,
            Color32::from_rgb(42, 116, 148),
        );
        for i in 0..11 {
            let x = -BOX_HALF.x + 0.02 + i as f64 * 0.97;
            outdoor::block(
                canvas,
                pin,
                BOX_AT + Vec3::X * x,
                Vec3::new(0.03, BOX_HALF.y + 0.02, BOX_HALF.z + 0.025),
                palette::STEEL,
            );
        }
        outdoor::block(
            canvas,
            pin,
            Vec3::new(-4.6, 0.12, 0.0),
            Vec3::new(4.2, 0.12, 0.45),
            palette::GRAPHITE,
        );
        for side in [-1.0, 1.0] {
            outdoor::block(
                canvas,
                pin,
                Vec3::new(-2.6, -0.3, side * 0.8),
                Vec3::new(0.07, 0.38, 0.07),
                palette::GRAPHITE,
            );
            outdoor::block(
                canvas,
                pin,
                BOX_AT + Vec3::new(-BOX_HALF.x - 0.02, -1.05, side * 1.05),
                Vec3::new(0.02, 0.08, 0.14),
                palette::CORAL,
            );
        }
        for w in &self.axles.wheels {
            if let Ok(p) = self.world.scene.body_pose(w.body) {
                outdoor::wheel(canvas, p, TRAILER_RADIUS, 0.5, palette::STEEL);
            }
        }
    }

    fn draw_yard(&self, canvas: &mut Canvas, at: Vec3) {
        let (reach, low) = (Vec3::new(260.0, 0.0, 260.0), at.with_y(-0.06));
        outdoor::patch(canvas, low - reach, low + reach, outdoor::GRASS);
        outdoor::patch(
            canvas,
            Vec3::new(-60.0, 0.0, -8.0),
            Vec3::new(170.0, 0.0, 15.0),
            outdoor::ASPHALT,
        );
        for z in [-7.6, 14.6] {
            canvas.quad(
                [
                    Vec3::new(-60.0, car::MARK, z - 0.08),
                    Vec3::new(170.0, car::MARK, z - 0.08),
                    Vec3::new(170.0, car::MARK, z + 0.08),
                    Vec3::new(-60.0, car::MARK, z + 0.08),
                ],
                Vec3::new(0.0, -1.0, z),
                palette::IVORY,
            );
        }
        for i in 0..CONES {
            outdoor::cone(canvas, cone(i), 0.75);
        }
        let back = DOCK - (BOX_HALF.x + 4.1 - TRAILER_BASE) - 0.25;
        for side in [-1.0, 1.0] {
            let z = DOCK_LANE + side * 1.75;
            canvas.quad(
                [
                    Vec3::new(back, car::MARK, z - 0.07),
                    Vec3::new(back + 16.0, car::MARK, z - 0.07),
                    Vec3::new(back + 16.0, car::MARK, z + 0.07),
                    Vec3::new(back, car::MARK, z + 0.07),
                ],
                Vec3::new(back, -1.0, z),
                palette::AMBER,
            );
            canvas.cuboid(
                Transform::from_translation(Vec3::new(back - 0.15, 0.75, z)),
                Vec3::new(0.15, 0.75, 0.3),
                palette::AMBER,
            );
        }
        canvas.cuboid(
            Transform::from_translation(Vec3::new(back - 3.3, 0.6, DOCK_LANE)),
            Vec3::new(3.0, 0.6, 3.4),
            outdoor::CONCRETE,
        );
    }
}

impl Scene for Rig {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = PACE * dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let input = self.control();
            self.advance(input, h)?;
            self.time += h;
            self.compare(h);
        }
        self.clearance = self.clearance.min(self.cone_gap());
        let (a, b) = rigid::joint_anchors(&self.world, self.kingpin)?;
        self.pin_gap = self.pin_gap.max(a.distance(b));
        self.trail.push([self.truck_axle(), self.trailer_axle()]);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.draw_yard(canvas, self.aim());
        for (k, colour) in [(0, palette::CORAL), (1, palette::SKY)] {
            for pair in self.trail.windows(2) {
                let [a, b] = [pair[0][k], pair[1][k]].map(|p| p.with_y(1.5 * car::MARK));
                let side = (b - a).cross(Vec3::Y).normalize_or_zero() * 0.07;
                if side != Vec3::ZERO {
                    canvas.quad(
                        [a - side, b - side, b + side, a + side],
                        a - Vec3::Y,
                        colour,
                    );
                }
            }
        }
        self.draw_truck(canvas);
        self.draw_trailer(canvas);
        let (v, _) = self.truck_motion();
        let angle = self.hitch_angle().to_degrees();
        canvas.text(format!(
            "speed          {v:6.2} m/s   steer {:6.1} deg",
            self.steer.to_degrees()
        ));
        canvas.text(format!("hitch angle    {angle:6.1} deg"));
        canvas.text(format!(
            "no-slip model  {:6.1} deg",
            self.model.to_degrees()
        ));
        canvas.text(match self.leg {
            Leg::Forward => "weaving through the cones",
            Leg::Stopping(_) => "stopping",
            Leg::Reverse => "backing into the dock",
            Leg::Docked => "docked",
        });
        canvas.text("red: truck rear axle   blue: trailer axle");
        canvas.focus = Some(self.aim());
        let View::Fixed(view) = SPEC.view else { return };
        outdoor::frame(
            canvas,
            crate::render::draw::Camera {
                yaw: view.yaw - 0.01 * self.time,
                ..view
            },
        );
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let axle = self.trailer_axle();
        vec![
            Check::at_most(
                "forward hitch angle off the no-slip model",
                self.model_error.to_degrees(),
                2.0,
                "deg",
            ),
            Check::at_most(
                "reverse hitch angle off 2 s predictions",
                self.window_error.to_degrees(),
                2.0,
                "deg",
            ),
            Check::at_least("reverse predictions made", self.windows as f64, 3.0, ""),
            Check::at_least(
                "peak hitch angle in the cones",
                self.peak[0].to_degrees(),
                15.0,
                "deg",
            ),
            Check::at_least("gap to the nearest cone", self.clearance, 0.1, "m"),
            Check::at_most(
                "trailer off the dock lane",
                (axle.z - DOCK_LANE).abs(),
                0.1,
                "m",
            ),
            Check::at_most(
                "trailer heading off the dock",
                yaw(self.trailer_pose()).abs().to_degrees(),
                1.5,
                "deg",
            ),
            Check::at_most(
                "trailer short of the dock",
                (axle.x - DOCK).abs(),
                0.15,
                "m",
            ),
            Check::at_most("kingpin gap", self.pin_gap * 1e3, 1.0, "mm"),
        ]
    }
}
