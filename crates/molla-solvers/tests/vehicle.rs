//! Whole-vehicle checks on RigidWorld against closed-form vehicle dynamics.

use std::sync::Arc;

use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::vehicle::{SteerJoint, SteeringMotor, Vehicle, VehicleInput, VehicleWheel};
use molla_solvers::wheel_forces::{FrictionGrid, WheelDesc};
use molla_vehicle::{
    Abs, BrushTire, Clutch, Coupling, DiffNode, Differential, Driveline, Engine, EngineModel, Gear,
    Gearbox, Hydrostatic, MagicFormula, MfCoefficients, Output, Pto, ShaftLine, ShaftStage,
    StageKind, TireModel, TireSlip, TorqueConverter, TorqueCurve,
};

const G: Real = 9.81;
const DT: Real = 1.0 / 120.0;

type Tyre = fn(Real, Real) -> Arc<dyn TireModel>;

#[derive(Clone)]
struct Spec {
    chassis_mass: Real,
    wheel_mass: Real,
    wheel_inertia: Real,
    radius: Real,
    wheelbase: Real,
    /// Chassis centre of mass ahead of the rear axle.
    com_ahead: Real,
    com_height: Real,
    track: Real,
    front: Tyre,
    rear: Tyre,
    friction: Option<FrictionGrid>,
    brake_torque: Real,
}

struct Car {
    world: RigidWorld,
    chassis: BodyHandle,
    vehicle: Vehicle,
    spec: Spec,
}

fn brush(cx: Real, cy: Real, mu: Real, rolling: Real) -> impl Fn(Real, Real) -> BrushTire {
    move |radius, load| {
        let mut tyre = BrushTire::from_slip_stiffness(radius, load, 0.08, cx, cy, mu);
        tyre.rolling_resistance = rolling;
        tyre
    }
}

fn road_tyre(radius: Real, load: Real) -> Arc<dyn TireModel> {
    Arc::new(brush(15.0, 10.0, 1.0, 0.0)(radius, load))
}

fn car_spec() -> Spec {
    Spec {
        chassis_mass: 1200.0,
        wheel_mass: 20.0,
        wheel_inertia: 1.0,
        radius: 0.3,
        wheelbase: 2.6,
        com_ahead: 1.5,
        com_height: 0.5,
        track: 1.5,
        front: road_tyre,
        rear: road_tyre,
        friction: None,
        brake_torque: 3000.0,
    }
}

impl Spec {
    fn total_mass(&self) -> Real {
        self.chassis_mass + 4.0 * self.wheel_mass
    }

    /// Static load on one wheel of the front or rear axle.
    fn wheel_load(&self, front: bool) -> Real {
        let share = if front {
            self.com_ahead / self.wheelbase
        } else {
            1.0 - self.com_ahead / self.wheelbase
        };
        0.5 * self.chassis_mass * G * share + self.wheel_mass * G
    }
}

fn body(world: &mut RigidWorld, at: Vec3, mass: Real, inertia: Mat3) -> BodyHandle {
    world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(at)),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia,
            }),
            ..Default::default()
        })
        .unwrap()
}

fn build(spec: Spec) -> Car {
    let mut world = RigidWorld::new().unwrap();
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(3000.0, 0.5, 3000.0),
    });
    ground.pose = Transform::from_translation(Vec3::new(0.0, -0.5, 0.0));
    ground.friction = 1.0;
    let ground = world.scene.insert_collider(ground).unwrap();
    world
        .wheels
        .register_ground(&world.scene, ground, spec.friction.clone())
        .unwrap();
    let (chassis, vehicle) = machine(&mut world, &spec, Vec3::ZERO);
    Car {
        vehicle,
        world,
        chassis,
        spec,
    }
}

/// Chassis and wheels of `spec` with the centre of mass above `origin`.
fn machine(world: &mut RigidWorld, spec: &Spec, origin: Vec3) -> (BodyHandle, Vehicle) {
    let com = origin + Vec3::new(0.0, spec.com_height, 0.0);
    let half = Vec3::new(0.5 * spec.wheelbase + 0.3, 0.25, 0.5 * spec.track);
    let m = spec.chassis_mass;
    let inertia = Mat3::from_diagonal(Vec3::new(
        m * (half.y * half.y + half.z * half.z) / 3.0,
        m * (half.x * half.x + half.z * half.z) / 3.0,
        m * (half.x * half.x + half.y * half.y) / 3.0,
    ));
    let chassis = body(world, com, m, inertia);
    let spin_inertia = Mat3::from_diagonal(Vec3::new(0.6, 0.6, 1.0) * spec.wheel_inertia);
    let mut wheels = Vec::new();
    for (front, z) in [(true, -1.0), (true, 1.0), (false, -1.0), (false, 1.0)] {
        let x = if front {
            spec.wheelbase - spec.com_ahead
        } else {
            -spec.com_ahead
        };
        let load = spec.wheel_load(front);
        let normal_stiffness = load / (0.015 * spec.radius);
        let hub = origin
            + Vec3::new(
                x,
                spec.radius - load / normal_stiffness,
                z * 0.5 * spec.track,
            );
        let wheel_mass = if front {
            spec.wheel_mass - 2.0
        } else {
            spec.wheel_mass
        };
        let wheel = body(world, hub, wheel_mass, spin_inertia);
        let (carrier, steer) = if front {
            let knuckle = body(world, hub, 2.0, Mat3::IDENTITY * 0.05);
            let joint = world
                .scene
                .insert_joint(JointDesc {
                    parent: Some(chassis),
                    child: knuckle,
                    kind: JointType::Revolute,
                    frame_parent: Transform::from_translation(hub - com),
                    frame_child: Transform::IDENTITY,
                    axis: Vec3::Y,
                })
                .unwrap();
            let steer = SteerJoint {
                joint,
                sign: 1.0,
                along: spec.wheelbase,
                lateral: -z * 0.5 * spec.track,
            };
            (knuckle, Some(steer))
        } else {
            (chassis, None)
        };
        let frame = if front {
            Transform::IDENTITY
        } else {
            Transform::from_translation(hub - com)
        };
        let spin = world
            .scene
            .insert_joint(JointDesc {
                parent: Some(carrier),
                child: wheel,
                kind: JointType::Revolute,
                frame_parent: frame,
                frame_child: Transform::IDENTITY,
                axis: -Vec3::Z,
            })
            .unwrap();
        let tyre = if front { spec.front } else { spec.rear };
        world
            .wheels
            .insert(
                &world.scene,
                WheelDesc {
                    body: wheel,
                    spin_joint: spin,
                    heading_body: carrier,
                    local_heading: Vec3::X,
                    local_hub: Vec3::ZERO,
                    spin_sign: 1.0,
                    radius: spec.radius,
                    normal_stiffness,
                    normal_damping: 0.4 * (normal_stiffness * load / G).sqrt(),
                    tire: tyre(spec.radius, load),
                },
            )
            .unwrap();
        wheels.push(VehicleWheel {
            body: wheel,
            steer,
            brake_torque: spec.brake_torque,
            handbrake_torque: 0.0,
        });
    }
    let steering = SteeringMotor {
        stiffness: 2e5,
        damping: 4e3,
        max_torque: 2e4,
        max_angle: 0.6,
    };
    (chassis, Vehicle::new(wheels, spec.wheelbase, steering))
}

fn engine(peak: Real, idle: Real, redline: Real) -> Engine {
    Engine {
        curve: TorqueCurve::new(vec![
            [0.0, 0.5 * peak],
            [0.5 * redline, peak],
            [redline, 0.8 * peak],
        ])
        .unwrap(),
        inertia: 0.25,
        idle,
        redline,
        drag: 0.08,
    }
}

fn car_driveline(rear: Differential) -> Driveline {
    Driveline {
        engine: engine(300.0, 90.0, 650.0).into(),
        coupling: Coupling::Clutch(Clutch {
            stiffness: 60.0,
            capacity: 600.0,
            engage: [100.0, 180.0],
        }),
        gearbox: Gearbox {
            forward: vec![3.6, 2.2, 1.5, 1.1, 0.9],
            reverse: 3.3,
            final_drive: 3.9,
            efficiency: 0.95,
            shift_up: 560.0,
            shift_down: 220.0,
            shift_time: 0.4,
        },
        diff: DiffNode::axle(rear, 2, 3),
        pto: None,
    }
}

impl Car {
    fn velocity(&self) -> Vec3 {
        self.world.scene.body_velocity(self.chassis).unwrap().linear
    }

    fn yaw_rate(&self) -> Real {
        self.world
            .scene
            .body_velocity(self.chassis)
            .unwrap()
            .angular
            .y
    }

    fn launch(&mut self, speed: Real) {
        let v = Vec3::X * speed;
        for b in self.bodies() {
            self.world
                .scene
                .set_body_velocity(b, SpatialVector::new(v, Vec3::ZERO))
                .unwrap();
        }
        for w in &self.vehicle.wheels {
            let pose = self.world.scene.body_pose(w.body).unwrap();
            self.world
                .scene
                .set_body_velocity(
                    w.body,
                    SpatialVector::new(v, pose.rotation * (-Vec3::Z) * (speed / self.spec.radius)),
                )
                .unwrap();
        }
    }

    fn bodies(&self) -> Vec<BodyHandle> {
        let mut all = vec![self.chassis];
        for w in &self.vehicle.wheels {
            if let Some(parent) = w
                .steer
                .and_then(|s| self.world.scene.joint(s.joint).map(|j| j.child))
            {
                all.push(parent);
            }
        }
        all
    }

    fn step(&mut self, input: VehicleInput) {
        self.vehicle.step(&mut self.world, input, DT).unwrap();
    }

    fn settle(&mut self, seconds: Real) {
        for _ in 0..(seconds / DT) as usize {
            self.step(VehicleInput::default());
        }
    }
}

/// Steady circle at a cruise speed held by a throttle loop; returns (radius, lateral acceleration).
fn steady_circle(spec: Spec, steer: Real, speed: Real) -> (Real, Real) {
    let mut car = build(spec);
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(car_driveline(Differential::Open), Gear::Forward(1), true)
        .unwrap();
    car.settle(0.5);
    car.launch(speed);
    let (mut rate, mut lateral, mut samples) = (0.0, 0.0, 0.0);
    let total = 24.0;
    for i in 0..(total / DT) as usize {
        let v = car.velocity().with_y(0.0).length();
        let throttle = (0.8 * (speed - v)).clamp(0.0, 1.0);
        car.step(VehicleInput {
            throttle,
            steer,
            ..Default::default()
        });
        if i as Real * DT > total - 6.0 {
            let r = car.yaw_rate();
            rate += r;
            lateral += v * r;
            samples += 1.0;
        }
    }
    let (rate, lateral) = (rate / samples, lateral / samples);
    let v = lateral / rate;
    (v / rate, lateral)
}

/// Slip angle at which two tyres at `load` each carry half of `force`, and their pneumatic trail.
fn axle_slip(tyre: &dyn TireModel, load: Real, force: Real) -> (Real, Real) {
    let at = |alpha: Real| {
        tyre.forces(&TireSlip {
            alpha,
            ..TireSlip::rolling(load, 10.0)
        })
    };
    let (mut lo, mut hi) = (0.0, 0.5);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if 2.0 * at(mid).fy.abs() < force {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let f = at(lo);
    (lo, (f.mz / f.fy).abs())
}

/// Steady-state understeer angle of the nonlinear bicycle model with the
/// vehicle's own tyres: lateral and yaw balance including pneumatic trail.
fn bicycle_understeer(spec: &Spec, lateral: Real) -> Real {
    let (nf, nr) = (spec.wheel_load(true), spec.wheel_load(false));
    let (front, rear) = ((spec.front)(spec.radius, nf), (spec.rear)(spec.radius, nr));
    let m = spec.total_mass();
    let to_rear = spec.wheelbase * nf / (nf + nr);
    let (mut trail_f, mut trail_r) = (0.0, 0.0);
    let (mut alpha_f, mut alpha_r) = (0.0, 0.0);
    for _ in 0..20 {
        let force_f = m * lateral * (to_rear + trail_r) / (spec.wheelbase + trail_r - trail_f);
        (alpha_f, trail_f) = axle_slip(front.as_ref(), nf, force_f);
        (alpha_r, trail_r) = axle_slip(rear.as_ref(), nr, m * lateral - force_f);
    }
    alpha_f - alpha_r
}

#[test]
fn understeer_gradient_matches_the_bicycle_model() {
    fn soft_front(radius: Real, load: Real) -> Arc<dyn TireModel> {
        Arc::new(brush(15.0, 6.0, 1.0, 0.0)(radius, load))
    }
    let mut spec = car_spec();
    spec.front = soft_front;
    let steer = 0.07;
    let l = spec.wheelbase;
    let (slow_radius, slow_lateral) = steady_circle(spec.clone(), steer, 3.0);
    let (fast_radius, fast_lateral) = steady_circle(spec.clone(), steer, 9.0);
    let kinematic = l / steer.tan();
    assert!(
        (slow_radius - kinematic).abs() < 0.04 * kinematic,
        "slow radius {slow_radius} vs Ackermann {kinematic}"
    );
    for (radius, lateral) in [(slow_radius, slow_lateral), (fast_radius, fast_lateral)] {
        let measured = steer - (l / radius).atan();
        let predicted = bicycle_understeer(&spec, lateral);
        assert!(
            (measured - predicted).abs() < 0.05 * predicted + 2e-4,
            "understeer angle {measured} rad vs bicycle {predicted} at {lateral} m/s2"
        );
    }
    let measured = (l / slow_radius - l / fast_radius) / (fast_lateral - slow_lateral);
    let linear = (1.0 / 6.0 - 1.0 / 10.0) / G;
    assert!(
        measured > 1.05 * linear && measured < 1.3 * linear,
        "understeer gradient {measured} vs linear tyres without trail {linear}"
    );
}

fn braking_deceleration(spec: Spec, abs: bool) -> (Real, Real) {
    let mut car = build(spec);
    if abs {
        car.vehicle = car.vehicle.clone().with_abs(Abs::default());
    }
    car.settle(0.5);
    car.launch(25.0);
    car.settle(0.3);
    let (mut t0, mut t1) = (None, None);
    let mut history = vec![car.velocity().x];
    for i in 0..(8.0 / DT) as usize {
        car.step(VehicleInput {
            brake: 1.0,
            ..Default::default()
        });
        let v = car.velocity().x;
        history.push(v);
        let t = i as Real * DT;
        if v < 22.0 && t0.is_none() {
            t0 = Some(t);
        }
        if v < 6.0 && t1.is_none() {
            t1 = Some(t);
        }
    }
    let mean = 16.0 / (t1.unwrap() - t0.unwrap());
    let window = (0.25 / DT) as usize;
    let peak = history
        .windows(window + 1)
        .filter(|w| w[window] > 1.0)
        .map(|w| (w[0] - w[window]) / (window as Real * DT))
        .fold(0.0, Real::max);
    (mean, peak)
}

#[test]
fn locked_brush_wheels_stop_at_the_friction_limit() {
    let (mean, peak) = braking_deceleration(car_spec(), false);
    assert!(
        (mean - G).abs() < 0.04 * G,
        "mean deceleration {mean} vs mu g {G}"
    );
    assert!(peak < 1.05 * G, "peak deceleration {peak}");
}

#[test]
fn brake_torque_below_the_lock_limit_decelerates_by_torque_over_radius() {
    let mut spec = car_spec();
    spec.brake_torque = 400.0;
    let mass = spec.total_mass() + 4.0 * spec.wheel_inertia / (spec.radius * spec.radius);
    let expected = 4.0 * spec.brake_torque / spec.radius / mass;
    let (mean, _) = braking_deceleration(spec, false);
    assert!(
        (mean - expected).abs() < 0.03 * expected,
        "deceleration {mean} vs brake torque over radius {expected}"
    );
}

fn mf_tyre(radius: Real, _load: Real) -> Arc<dyn TireModel> {
    Arc::new(MagicFormula::new(
        MfCoefficients::car_205_60r15().scaled(radius, 4000.0),
    ))
}

/// Peak and locked-wheel friction of the MF car tyre at its reference load.
fn mf_friction() -> (Real, Real) {
    let tyre = MagicFormula::new(MfCoefficients::car_205_60r15().scaled(0.3, 4000.0));
    let force = |kappa: Real| {
        tyre.forces(&TireSlip {
            kappa,
            ..TireSlip::rolling(3000.0, 20.0)
        })
        .fx
        .abs()
            / 3000.0
    };
    let peak = (1..400)
        .map(|i| force(-(i as Real) * 0.0025))
        .fold(0.0, Real::max);
    (peak, force(-1.0))
}

#[test]
fn abs_brakes_near_peak_friction_and_beats_locked_wheels() {
    let mut spec = car_spec();
    spec.front = mf_tyre;
    spec.rear = mf_tyre;
    let (peak_mu, locked_mu) = mf_friction();
    assert!(
        peak_mu > locked_mu + 0.1,
        "peak {peak_mu} locked {locked_mu}"
    );
    let (locked, _) = braking_deceleration(spec.clone(), false);
    let (abs, abs_peak) = braking_deceleration(spec, true);
    assert!(
        (locked - locked_mu * G).abs() < 0.08 * locked_mu * G,
        "locked {locked} vs {}",
        locked_mu * G
    );
    assert!(
        abs > 0.85 * peak_mu * G && abs_peak < 1.06 * peak_mu * G,
        "abs mean {abs} peak {abs_peak} vs mu_peak g {}",
        peak_mu * G
    );
    assert!(abs > locked * 1.05, "abs {abs} locked {locked}");
}

/// Forward speed after every step of a full-throttle launch from rest in `gear`.
fn launch(spec: Spec, rear: Differential, gear: usize, seconds: Real) -> Vec<Real> {
    let mut car = build(spec);
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(car_driveline(rear), Gear::Forward(gear), false)
        .unwrap();
    car.settle(0.5);
    (0..(seconds / DT) as usize)
        .map(|_| {
            car.step(VehicleInput {
                throttle: 1.0,
                ..Default::default()
            });
            car.velocity().x
        })
        .collect()
}

/// Traction-limited acceleration of a rear-drive car whose two rear tyres
/// grip with friction coefficients summing to `mu_sum`, with the rearward load
/// transfer and the spin-up of the undriven front wheels.
fn rear_traction_limit(spec: &Spec, mu_sum: Real) -> Real {
    let height = spec.chassis_mass * spec.com_height + 4.0 * spec.wheel_mass * spec.radius;
    let mass = spec.total_mass() + 2.0 * spec.wheel_inertia / (spec.radius * spec.radius);
    mu_sum * spec.wheel_load(false) / (mass - mu_sum * height / (2.0 * spec.wheelbase))
}

#[test]
fn rear_drive_launch_is_bounded_by_rear_axle_friction() {
    let spec = car_spec();
    let limit = rear_traction_limit(&spec, 2.0);
    let speeds = launch(spec, Differential::Open, 1, 1.5);
    let mean = 2.0 * speeds.iter().sum::<Real>() * DT / (1.5 * 1.5);
    let peak = speeds
        .windows(2)
        .filter(|w| w[0] > 1.0)
        .map(|w| (w[1] - w[0]) / DT)
        .fold(0.0, Real::max);
    assert!(
        peak < 1.05 * limit && mean > 0.85 * limit,
        "launch mean {mean} peak {peak} vs rear traction limit {limit}"
    );
}

#[test]
fn split_friction_pull_follows_the_differential() {
    let mut spec = car_spec();
    spec.friction = Some(FrictionGrid {
        origin: [-3000.0, -3000.0],
        cell_size: [6000.0, 3000.0],
        cols: 1,
        rows: 2,
        values: vec![0.1, 1.0],
    });
    let wheel = spec.wheel_load(false);
    let hitch = spec.radius;
    let expected = |mu_sum: Real| mu_sum * wheel / (1.0 - mu_sum * hitch / (2.0 * spec.wheelbase));
    for (name, diff, mu_sum) in [
        ("open, twice the ice tyre", Differential::Open, 2.0 * 0.1),
        ("locked, both tyres", Differential::Locked, 0.1 + 1.0),
        (
            "limited slip, bias ratio 3",
            Differential::LimitedSlip {
                preload: 0.0,
                bias: 3.0,
            },
            (1.0 + 3.0) * 0.1,
        ),
    ] {
        let pull = drawbar_pull(build(spec.clone()), car_driveline(diff), 2, hitch);
        let want = expected(mu_sum);
        assert!(
            (pull - want).abs() < 0.05 * want,
            "{name}: pull {pull} N vs {want} N"
        );
    }
}

const ROLLING: Real = 0.05;

#[test]
fn coast_down_follows_rolling_resistance() {
    fn rolling_tyre(radius: Real, load: Real) -> Arc<dyn TireModel> {
        Arc::new(brush(15.0, 10.0, 1.0, ROLLING)(radius, load))
    }
    let mut spec = car_spec();
    spec.front = rolling_tyre;
    spec.rear = rolling_tyre;
    let mut car = build(spec.clone());
    car.settle(0.5);
    let v0 = 6.0;
    car.launch(v0);
    let m = spec.total_mass() + 4.0 * spec.wheel_inertia / (spec.radius * spec.radius);
    let decel = ROLLING * spec.total_mass() * G / m;
    let stop = v0 / decel;
    let mut at_half = None;
    let mut stopped = None;
    for i in 0..((stop * 1.3) / DT) as usize {
        car.step(VehicleInput::default());
        let t = (i + 1) as Real * DT;
        let v = car.velocity().x;
        if at_half.is_none() && t >= 0.5 * stop {
            at_half = Some(v);
        }
        if stopped.is_none() && v < 0.05 {
            stopped = Some(t);
        }
    }
    let half = at_half.unwrap();
    assert!(
        (half - 0.5 * v0).abs() < 0.04 * v0,
        "speed at half time {half} vs {}",
        0.5 * v0
    );
    let stopped = stopped.expect("the car coasts to rest");
    assert!(
        (stopped - stop).abs() < 0.06 * stop,
        "stopped after {stopped} s vs {stop} s"
    );
}

fn tractor_spec() -> Spec {
    fn lug(radius: Real, load: Real) -> Arc<dyn TireModel> {
        Arc::new(brush(10.0, 8.0, 0.8, 0.0)(radius, load))
    }
    Spec {
        chassis_mass: 4000.0,
        wheel_mass: 80.0,
        wheel_inertia: 12.0,
        radius: 0.6,
        wheelbase: 2.4,
        com_ahead: 1.0,
        com_height: 0.9,
        track: 1.8,
        front: lug,
        rear: lug,
        friction: None,
        brake_torque: 0.0,
    }
}

fn tractor_driveline(four_wheel: bool) -> Driveline {
    let rear = DiffNode::axle(Differential::Locked, 2, 3);
    let diff = if four_wheel {
        DiffNode::new(
            Differential::Locked,
            Output::Diff(Box::new(DiffNode::axle(Differential::Locked, 0, 1))),
            Output::Diff(Box::new(rear)),
        )
    } else {
        rear
    };
    Driveline {
        engine: engine(700.0, 80.0, 250.0).into(),
        coupling: Coupling::Clutch(Clutch {
            stiffness: 400.0,
            capacity: 1400.0,
            engage: [85.0, 120.0],
        }),
        gearbox: Gearbox {
            forward: vec![4.0, 2.5, 1.5],
            reverse: 4.0,
            final_drive: 18.0,
            efficiency: 0.9,
            shift_up: 230.0,
            shift_down: 100.0,
            shift_time: 1.0,
        },
        diff,
        pto: None,
    }
}

/// Settled drawbar pull against a stiff horizontal spring at the hitch.
fn drawbar_pull(mut car: Car, driveline: Driveline, gear: usize, hitch_height: Real) -> Real {
    let spec = car.spec.clone();
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(driveline, Gear::Forward(gear), false)
        .unwrap();
    car.settle(0.5);
    let chassis = car.world.scene.body_index(car.chassis).unwrap().index();
    let hitch_local = Vec3::new(-spec.com_ahead - 0.5, hitch_height - spec.com_height, 0.0);
    let anchor = car
        .world
        .scene
        .body_pose(car.chassis)
        .unwrap()
        .transform_point(hitch_local)
        .x;
    let (stiffness, damping) = (4e4, 3e4);
    let mut pull = 0.0;
    let mut mean = 0.0;
    let total = 10.0;
    for i in 0..(total / DT) as usize {
        car.vehicle
            .apply(
                &mut car.world,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                DT,
            )
            .unwrap();
        car.world
            .step_with_forces(
                DT,
                |_, _| false,
                |_, state, h, forces| {
                    let pose = state.body_q.host()?[chassis];
                    let twist = state.body_qd.host()?[chassis];
                    let hitch = pose.transform_point(hitch_local);
                    let velocity = twist.linear + twist.angular.cross(hitch - pose.position);
                    let force = Vec3::X * (-stiffness * (hitch.x - anchor) - damping * velocity.x);
                    pull = -force.x;
                    forces[chassis].linear += force;
                    forces[chassis].angular += (hitch - pose.position).cross(force);
                    car.vehicle.drive(state, h, forces)
                },
            )
            .unwrap();
        if i as Real * DT > total - 2.0 {
            mean += pull * DT / 2.0;
        }
    }
    mean
}

#[test]
fn tractor_drawbar_pull_matches_tyre_traction() {
    let spec = tractor_spec();
    let mu = 0.8;
    let weight = spec.total_mass() * G;
    let four = drawbar_pull(build(spec.clone()), tractor_driveline(true), 1, spec.radius);
    assert!(
        (four - mu * weight).abs() < 0.04 * mu * weight,
        "4WD pull {four} N vs mu W {}",
        mu * weight
    );
    let hitch = 0.9;
    let rear = drawbar_pull(build(spec.clone()), tractor_driveline(false), 1, hitch);
    let static_rear = 2.0 * spec.wheel_load(false);
    let expected = mu * static_rear / (1.0 - mu * hitch / spec.wheelbase);
    assert!(
        (rear - expected).abs() < 0.05 * expected,
        "rear-drive pull {rear} N vs mu N_r with hitch load transfer {expected}"
    );
}

#[test]
fn clutch_torque_holds_steady_pulling_a_braked_trailer() {
    const H: Real = 1.0 / 120.0;
    const TRAILER_MU: Real = 0.6;
    fn trailer_tyre(radius: Real, load: Real) -> Arc<dyn TireModel> {
        Arc::new(BrushTire::from_slip_stiffness(
            radius,
            load,
            0.1 * radius,
            10.0,
            8.0,
            TRAILER_MU,
        ))
    }
    fn lug(radius: Real, load: Real) -> Arc<dyn TireModel> {
        Arc::new(BrushTire::from_slip_stiffness(
            radius,
            load,
            0.12 * radius,
            10.0,
            8.0,
            0.85,
        ))
    }
    let spec = Spec {
        chassis_mass: 5200.0,
        wheel_mass: 90.0,
        wheel_inertia: 14.0,
        radius: 0.75,
        wheelbase: 2.8,
        com_ahead: 1.2,
        com_height: 1.1,
        track: 2.0,
        front: lug,
        rear: lug,
        friction: None,
        brake_torque: 0.0,
    };
    let mut driveline = tractor_driveline(true);
    driveline.engine = EngineModel::Curve(Engine {
        curve: TorqueCurve::new(vec![[0.0, 400.0], [130.0, 800.0], [240.0, 650.0]]).unwrap(),
        inertia: 1.2,
        idle: 85.0,
        redline: 240.0,
        drag: 0.4,
    });
    driveline.coupling = Coupling::Clutch(Clutch {
        stiffness: 400.0,
        capacity: 1600.0,
        engage: [90.0, 130.0],
    });
    driveline.gearbox.forward = vec![4.5, 2.8, 1.8];
    let mut car = build(spec.clone());
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(driveline, Gear::Forward(1), false)
        .unwrap();
    let trailer_spec = Spec {
        chassis_mass: 3300.0,
        wheel_mass: 50.0,
        wheel_inertia: 4.0,
        radius: 0.45,
        wheelbase: 2.4,
        com_ahead: 1.2,
        com_height: 0.6,
        track: 1.8,
        front: trailer_tyre,
        rear: trailer_tyre,
        friction: None,
        brake_torque: 2.0e4,
    };
    let hitch = Vec3::new(-spec.com_ahead - 1.3, 0.8, 0.0);
    let eye = hitch - Vec3::X * 2.2;
    let trailer_com = Vec3::new(
        eye.x - 0.9 - (trailer_spec.wheelbase - trailer_spec.com_ahead),
        0.0,
        0.0,
    );
    let (trailer_chassis, mut trailer) = machine(&mut car.world, &trailer_spec, trailer_com);
    let bar_at = 0.5 * (hitch + eye);
    let bar = body(
        &mut car.world,
        bar_at,
        30.0,
        Mat3::from_diagonal(Vec3::new(0.5, 10.0, 10.0)),
    );
    let tractor_com = Vec3::new(0.0, spec.com_height, 0.0);
    let trailer_com = trailer_com + Vec3::new(0.0, trailer_spec.com_height, 0.0);
    let mut eye_joint = None;
    for (parent, child, at, parent_at, child_at) in [
        (car.chassis, bar, hitch, tractor_com, bar_at),
        (bar, trailer_chassis, eye, bar_at, trailer_com),
    ] {
        let joint = car
            .world
            .scene
            .insert_joint(JointDesc {
                parent: Some(parent),
                child,
                kind: JointType::Ball,
                frame_parent: Transform::from_translation(at - parent_at),
                frame_child: Transform::from_translation(at - child_at),
                axis: Vec3::X,
            })
            .unwrap();
        eye_joint = Some(joint);
    }
    let eye_joint = eye_joint.unwrap();
    car.world.set_reaction_readout(true).unwrap();
    car.settle(0.5);
    let (mut clutch, mut ratio, mut slip) = (Vec::new(), Vec::new(), Vec::new());
    let gear = 4.5 * 18.0;
    let trailer_mass = trailer_spec.total_mass();
    for _ in 0..(10.0 / H) as usize {
        car.vehicle
            .apply(
                &mut car.world,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                H,
            )
            .unwrap();
        trailer
            .apply(
                &mut car.world,
                VehicleInput {
                    brake: 1.0,
                    ..Default::default()
                },
                H,
            )
            .unwrap();
        let tractor = &mut car.vehicle;
        car.world
            .step_with_forces(
                H,
                |_, _| false,
                |_, state, h, forces| tractor.drive(state, h, forces),
            )
            .unwrap();
        let state = &car.vehicle.powertrain.as_ref().unwrap().state;
        clutch.push(state.clutch_torque);
        let spin = car.vehicle.readout().iter().map(|w| w.spin).sum::<Real>() / 4.0;
        slip.push(state.engine_speed - gear * spin);
        let pull = car.world.joint_reaction(eye_joint).unwrap().child.linear;
        ratio.push(pull.x / (TRAILER_MU * (trailer_mass * G - pull.y)));
    }
    let tail = &clutch[clutch.len() / 2..];
    let mean = tail.iter().sum::<Real>() / tail.len() as Real;
    let jump = tail
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, Real::max);
    let ratio = ratio[ratio.len() / 2..].iter().sum::<Real>() / (ratio.len() / 2) as Real;
    assert!(
        (ratio - 1.0).abs() < 0.02,
        "drawbar pull / mu (m g - lift) {ratio}"
    );
    assert!(
        mean > 0.0 && jump < 0.02 * mean,
        "clutch torque jumps {jump} N m between steps around {mean} N m"
    );
    let slip = slip[slip.len() / 2..].iter().sum::<Real>() / (slip.len() / 2) as Real;
    let locked = mean / 400.0;
    assert!(
        (slip - locked).abs() < 0.5,
        "clutch slips {slip} rad/s; a locked clutch carrying {mean} N m slips {locked} rad/s"
    );
}

#[test]
fn braked_converter_car_stalls_where_the_engine_meets_the_impeller() {
    let c0 = 4.2e-3;
    let converter = TorqueConverter {
        impeller: TorqueCurve::new(vec![[0.0, c0], [0.6, 4.0e-3], [1.0, 0.0]]).unwrap(),
        torque_ratio: TorqueCurve::new(vec![[0.0, 2.1], [0.85, 1.0]]).unwrap(),
        lockup: None,
    };
    let line = Driveline {
        coupling: Coupling::Converter(converter),
        ..car_driveline(Differential::Open)
    };
    let engine = line.engine.curve().unwrap().clone();
    let gearbox = line.gearbox.clone();
    let mut spec = car_spec();
    spec.brake_torque = 8000.0;
    let mut car = build(spec);
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(line, Gear::Forward(1), false)
        .unwrap();
    car.settle(0.5);
    let input = VehicleInput {
        throttle: 1.0,
        brake: 1.0,
        ..Default::default()
    };
    for _ in 0..(3.0 / DT) as usize {
        car.step(input);
    }
    let (mut lo, mut hi) = (engine.idle, engine.redline);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if engine.torque(mid, 1.0) > c0 * mid * mid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let stall = 0.5 * (lo + hi);
    let speed = car.vehicle.powertrain.as_ref().unwrap().state.engine_speed;
    let r = car.vehicle.readout();
    let drive = r[2].drive_torque + r[3].drive_torque;
    // The loss of the gears fades out with the last creep of the held wheels.
    let ratio = gearbox.ratio(Gear::Forward(1));
    let ratio = ratio * gearbox.passing(1.0, ratio * 0.5 * (r[2].spin + r[3].spin));
    let want = ratio * 2.1 * c0 * stall * stall;
    eprintln!("braked stall: engine {speed} vs {stall}, drive {drive} vs {want}");
    assert!(
        (speed / stall - 1.0).abs() < 1e-3,
        "engine {speed} vs stall {stall}"
    );
    assert!((drive / want - 1.0).abs() < 2e-3, "drive {drive} vs {want}");
    assert!(
        car.velocity().length() < 1e-2,
        "held car moves at {}",
        car.velocity()
    );
}

#[test]
fn parked_tractor_pto_droops_the_engine_to_its_implement_load() {
    let pto = Pto {
        ratio: 3.7,
        efficiency: 0.95,
        stiffness: 200.0,
        capacity: 900.0,
    };
    let line = Driveline {
        pto: Some(pto),
        ..tractor_driveline(false)
    };
    let engine = line.engine.curve().unwrap().clone();
    let mut car = build(tractor_spec());
    let at = car.world.scene.body_pose(car.chassis).unwrap().position - Vec3::X * 1.6;
    let (jh, jf) = (40.0, 8.0);
    let housing = body(
        &mut car.world,
        at,
        90.0,
        Mat3::from_diagonal(Vec3::new(jh, 20.0, 20.0)),
    );
    car.world
        .scene
        .insert_joint(JointDesc {
            parent: Some(car.chassis),
            child: housing,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(Vec3::X * -1.6),
            frame_child: Transform::IDENTITY,
            axis: Vec3::X,
        })
        .unwrap();
    let flywheel = body(
        &mut car.world,
        at,
        60.0,
        Mat3::from_diagonal(Vec3::new(jf, 4.0, 4.0)),
    );
    let joint = car
        .world
        .scene
        .insert_joint(JointDesc {
            parent: Some(housing),
            child: flywheel,
            kind: JointType::Revolute,
            frame_parent: Transform::IDENTITY,
            frame_child: Transform::IDENTITY,
            axis: Vec3::X,
        })
        .unwrap();
    let plain = car.vehicle.clone();
    assert!(plain.clone().with_pto(joint).is_err());
    let plain = plain.with_driveline(tractor_driveline(false), Gear::Neutral, false);
    assert!(plain.unwrap().with_pto(joint).is_err());
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(line, Gear::Neutral, false)
        .unwrap()
        .with_pto(joint)
        .unwrap();
    car.settle(0.5);
    let c = 40.0;
    let index = |b| car.world.scene.body_index(b).unwrap().index();
    let (fly, frame) = (index(flywheel), index(housing));
    let mut momentum = 0.0;
    let (mut spin, mut idle) = (0.0, 0.0f64);
    for i in 0..(10.5 / DT) as usize {
        let t = i as Real * DT;
        let input = VehicleInput {
            throttle: 1.0,
            pto: ((t - 0.5) / 2.0).clamp(0.0, 1.0),
            ..Default::default()
        };
        car.vehicle.apply(&mut car.world, input, DT).unwrap();
        let vehicle = &mut car.vehicle;
        car.world
            .step_with_forces(
                DT,
                |_, _| false,
                |_, state, h, wrenches| {
                    let poses = state.body_q.host()?;
                    let twists = state.body_qd.host()?;
                    let axle = poses[fly].rotation * Vec3::X;
                    spin = (twists[fly].angular - twists[frame].angular).dot(axle);
                    wrenches[fly].angular -= axle * (c * spin);
                    wrenches[frame].angular += axle * (c * spin);
                    momentum = (twists[fly].angular * jf + twists[frame].angular * jh).dot(axle);
                    vehicle.drive(state, h, wrenches)
                },
            )
            .unwrap();
        if t < 0.5 {
            idle = idle.max(spin.abs() + car.vehicle.pto_torque().abs());
        }
    }
    assert!(idle < 1e-6, "disengaged PTO turns its shaft: {idle}");
    let gain = 1.0 / (1.0 / pto.stiffness + pto.ratio * pto.ratio * pto.efficiency / c);
    let (mut lo, mut hi) = (engine.idle, engine.redline);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if engine.torque(mid, 1.0) > gain * mid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let want = 0.5 * (lo + hi);
    let power = car.vehicle.powertrain.as_ref().unwrap();
    let speed = power.state.engine_speed;
    let torque = car.vehicle.pto_torque();
    let shaft = pto.ratio * pto.efficiency * gain * want;
    eprintln!(
        "parked pto: engine {speed} vs {want}, shaft torque {torque} vs {shaft}, flywheel {spin} vs {}",
        shaft / c
    );
    assert!(
        (speed / want - 1.0).abs() < 1e-6,
        "engine {speed} vs {want}"
    );
    assert!(
        (torque / shaft - 1.0).abs() < 1e-6,
        "torque {torque} vs {shaft}"
    );
    assert!((spin / (shaft / c) - 1.0).abs() < 1e-6, "flywheel {spin}");
    assert!(
        momentum.abs() < 1e-6 * jf * spin,
        "housing and flywheel gain momentum {momentum}"
    );
    assert!(
        car.velocity().length() < 1e-2,
        "parked tractor moves at {}",
        car.velocity()
    );
}

#[test]
fn braked_hydrostatic_tractor_holds_its_relief_torque() {
    let hst = Hydrostatic {
        pump: 45e-6 / std::f64::consts::TAU,
        motor: 45e-6 / std::f64::consts::TAU,
        leakage: 4e-12,
        compliance: 5e-13,
        relief: 4e7,
    };
    let line = Driveline {
        coupling: Coupling::Hydrostatic(hst),
        ..tractor_driveline(false)
    };
    let engine = line.engine.curve().unwrap().clone();
    let gearbox = line.gearbox.clone();
    let mut spec = tractor_spec();
    spec.brake_torque = 2e4;
    let mut car = build(spec);
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(line, Gear::Forward(1), false)
        .unwrap();
    car.settle(0.5);
    let mut spin = 0.0;
    for i in 0..(4.0 / DT) as usize {
        let r = car.vehicle.readout();
        spin = 0.5 * (r[2].spin + r[3].spin);
        car.step(VehicleInput {
            throttle: 1.0,
            brake: 1.0,
            stroke: (i as Real * DT).min(1.0),
            ..Default::default()
        });
    }
    let (mut lo, mut hi) = (engine.idle, engine.redline);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if engine.torque(mid, 1.0) > hst.pump * hst.relief {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let stall = 0.5 * (lo + hi);
    let state = &car.vehicle.powertrain.as_ref().unwrap().state;
    let r = car.vehicle.readout();
    let drive = r[2].drive_torque + r[3].drive_torque;
    // The loss of the gears fades out with the creep of the held wheels, which changes within the
    // step: the torque agrees up to what one step of that creep changes.
    let ratio = gearbox.ratio(Gear::Forward(1));
    let [before, want] = [spin, 0.5 * (r[2].spin + r[3].spin)]
        .map(|spin| ratio * gearbox.passing(1.0, ratio * spin) * hst.motor * hst.relief);
    eprintln!(
        "hydrostatic stall: engine {} vs {stall}, drive {drive} vs {want}, pressure {}",
        state.engine_speed, state.pressure
    );
    assert_eq!(state.pressure, hst.relief);
    assert!((state.engine_speed / stall - 1.0).abs() < 1e-6);
    assert!((drive - want).abs() < (want - before).abs());
    assert!((want - before).abs() < 2e-5 * want);
    assert!(
        car.velocity().length() < 1e-2,
        "held tractor moves at {}",
        car.velocity()
    );
}

#[test]
fn work_of_the_pto_reaches_the_tool_through_its_shaft_line() {
    let stage = |kind, efficiency, stiffness: Real| ShaftStage {
        kind,
        efficiency,
        inertia: 0.05,
        stiffness,
        damping: 20.0,
    };
    let bent = |phase| StageKind::Universal { bend: 0.25, phase };
    let line = ShaftLine::new(vec![
        stage(bent(0.0), 0.99, 2.0e4),
        stage(bent(0.5 * std::f64::consts::PI), 0.99, 4.0e4),
        stage(StageKind::Gear { ratio: 1.0 }, 0.97, 4.0e4),
        stage(StageKind::Chain { ratio: 2.45 }, 0.97, 6.0e4),
    ])
    .unwrap();
    let mut car = build(tractor_spec());
    let at = car.world.scene.body_pose(car.chassis).unwrap().position - Vec3::X * 1.6;
    let inertia = 6.0;
    let flywheel = body(
        &mut car.world,
        at,
        60.0,
        Mat3::from_diagonal(Vec3::new(4.0, 4.0, inertia)),
    );
    let joint = car
        .world
        .scene
        .insert_joint(JointDesc {
            parent: Some(car.chassis),
            child: flywheel,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(Vec3::X * -1.6),
            frame_child: Transform::IDENTITY,
            axis: Vec3::Z,
        })
        .unwrap();
    let driveline = Driveline {
        pto: Some(Pto {
            ratio: 3.7,
            efficiency: 0.95,
            stiffness: 200.0,
            capacity: 900.0,
        }),
        ..tractor_driveline(false)
    };
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(driveline, Gear::Neutral, false)
        .unwrap()
        .with_pto_line(joint, line.clone())
        .unwrap();
    let index = |b| car.world.scene.body_index(b).unwrap().index();
    let (fly, chassis) = (index(flywheel), index(car.chassis));
    let chassis_body = car.chassis;
    let brake = 30.0;
    let (mut given, mut lost, mut braked, mut was) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..(4.0 / DT) as usize {
        let input = VehicleInput {
            throttle: 1.0,
            pto: (i as Real * DT / 1.0).min(1.0),
            ..Default::default()
        };
        car.vehicle.apply(&mut car.world, input, DT).unwrap();
        let vehicle = &mut car.vehicle;
        car.world
            .step_with_forces(
                DT,
                |_, _| false,
                |_, state, h, wrenches| {
                    let twists = state.body_qd.host()?;
                    let spin = (twists[fly].angular - twists[chassis].angular).z;
                    wrenches[fly].angular.z -= brake * spin;
                    wrenches[chassis].angular.z += brake * spin;
                    vehicle.drive(state, h, wrenches)?;
                    let stages = vehicle.pto_line().unwrap();
                    given += h
                        * vehicle.powertrain.as_ref().unwrap().state.pto_torque
                        * stages[0].speed[0];
                    lost += h * stages.iter().map(|s| s.loss[0] + s.loss[1]).sum::<Real>();
                    was = spin;
                    Ok(())
                },
            )
            .unwrap();
        let turn = |b| car.world.scene.body_velocity(b).unwrap().angular.z;
        let now = turn(flywheel) - turn(chassis_body);
        braked += DT * brake * was * 0.5 * (was + now);
        was = now;
    }
    let turning = 0.5 * inertia * was * was;
    let stored = line.energy(car.vehicle.pto_line().unwrap());
    let used = lost + braked + turning + stored;
    eprintln!(
        "pto line: given {given} J, lost {lost}, braked {braked}, turning {turning}, stored {stored}, speed {was}"
    );
    assert!(
        was > 20.0 && lost > 0.02 * given,
        "speed {was}, lost {lost}"
    );
    assert!((used / given - 1.0).abs() < 1e-3, "{used} J of {given} J");
}
