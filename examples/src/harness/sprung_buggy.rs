//! Open buggy on real suspensions: wishbones with a steering rack in front,
//! trailing arms with half shafts behind, and a body too narrow to hide them.

use super::prelude::*;
use super::{linkage, outdoor};
use molla_solvers::suspension::{
    AntiRollBar, Arm, Coil, DoubleWishbone, RackSpec, Steer, TrailingArm, WheelBody,
};
use molla_solvers::vehicle::{
    Axle, AxleKind, AxleSteer, DriveSide, Ride, Tyre, Vehicle, VehicleSpec,
};
use molla_vehicle::{
    BrushTire, Clutch, Coupling, DiffNode, Differential, Driveline, Engine, Gear, Gearbox,
    TorqueCurve,
};
use std::sync::Arc;

pub const MASS: f64 = 900.0;
pub const RADIUS: f64 = 0.33;
pub const WIDTH: f64 = 0.22;
pub const FRONT: f64 = 1.2;
pub const REAR: f64 = -1.3;
/// Height of the body's centre of mass above the wheel centres (m).
pub const RISE: f64 = 0.24;
pub const TYRE_RATE: f64 = 220_000.0;
pub const TYRE_DAMPING: f64 = 900.0;
/// Mass of a wheel with its share of the arms, for the tyre's sink at rest.
const CORNER_MASS: f64 = 32.0;
/// Thickness of the drawn tubes (m).
const TUBE: f64 = 0.04;
const NO_COIL: Coil = Coil {
    rate: 0.0,
    free_length: 0.0,
    bump: 0.0,
    rebound: 0.0,
    lengths: [0.0, f64::INFINITY],
    stop_rate: 0.0,
    stop_damping: 0.0,
};
const WHEEL: WheelBody = WheelBody {
    centre: Vec3::new(0.0, 0.0, 0.84),
    radius: RADIUS,
    width: WIDTH,
    mass: 18.0,
    camber: 0.0,
    toe: 0.0,
    friction: None,
};

fn arm(pivot: [f64; 2], joint: [f64; 2], mass: f64) -> Arm {
    Arm {
        pivot: Vec3::new(0.0, pivot[1], pivot[0]),
        axis: Vec3::X,
        span: 0.36,
        joint: Vec3::new(0.0, joint[1], joint[0]),
        mass,
    }
}

/// Suspension of the rear wheels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rear {
    TrailingArms,
    Wishbones,
}

/// Wishbones of an axle; in front the rack moves their toe links.
pub fn wishbones() -> DoubleWishbone {
    DoubleWishbone {
        lower: arm([0.27, -0.12], [0.72, -0.12], 4.0),
        upper: arm([0.38, 0.13], [0.7, 0.16], 2.5),
        toe_link: [Vec3::new(-0.14, -0.1, 0.27), Vec3::new(-0.14, -0.1, 0.72)],
        spring_body: Vec3::new(0.0, 0.44, 0.38),
        spring_arm: Vec3::new(0.0, -0.1, 0.56),
        coil: NO_COIL,
        steer: Steer::Fixed,
        upright_mass: 6.0,
        wheel: WHEEL,
    }
}

/// The buggy with one ride for all wheels and an optional front bar.
pub fn spec(ride: Ride, rear: Rear, bar: Option<AntiRollBar>) -> VehicleSpec {
    let trailing = TrailingArm {
        arm: Arm {
            pivot: Vec3::new(0.5, 0.04, 0.46),
            axis: Vec3::Z,
            span: 0.34,
            joint: Vec3::new(0.0, 0.0, 0.7),
            mass: 9.0,
        },
        spring_body: Vec3::new(0.05, 0.46, 0.44),
        spring_arm: Vec3::new(0.12, 0.0, 0.54),
        coil: NO_COIL,
        wheel: WHEEL,
    };
    let rack = AxleSteer::Rack {
        size: RackSpec {
            centre: Vec3::new(-0.14, -0.1, 0.0),
            length: 0.54,
            mass: 3.0,
            stiffness: 1e6,
            damping: 1.5e4,
            max_force: 1.5e4,
        },
        reach: 0.06,
    };
    let mut tyre = BrushTire::from_slip_stiffness(RADIUS, 2600.0, 0.08, 15.0, 11.0, 1.0);
    tyre.rolling_resistance = 0.01;
    let model = Arc::new(tyre);
    let axle = |kind, x: f64, steer, bar| Axle {
        kind,
        middle: Vec3::new(x, -RISE, 0.0),
        ride,
        share: None,
        steer,
        bar,
        tyre: Tyre {
            model: model.clone(),
            stiffness: TYRE_RATE,
            damping: TYRE_DAMPING,
        },
        drive: DriveSide::HalfShafts,
        brake_torque: 1500.0,
        handbrake_torque: 0.0,
    };
    let back = match rear {
        Rear::TrailingArms => AxleKind::TrailingArm(trailing),
        Rear::Wishbones => AxleKind::DoubleWishbone(wishbones()),
    };
    VehicleSpec {
        chassis_mass: MASS,
        chassis_half: Vec3::new(1.7, 0.3, 0.6),
        axles: vec![
            axle(AxleKind::DoubleWishbone(wishbones()), FRONT, rack, bar),
            axle(back, REAR, AxleSteer::None, None),
        ],
        max_steer: 0.4,
    }
}

/// Height of the body at rest over flat ground (m).
pub fn rest_height() -> f64 {
    let sink = (0.25 * MASS + CORNER_MASS) * 9.81 / TYRE_RATE;
    RADIUS + RISE - sink
}

/// A buggy at rest at `at` on the ground, facing +X.
pub fn insert(world: &mut RigidWorld, spec: &VehicleSpec, at: Vec3) -> Result<Vehicle> {
    let pose = Transform::from_translation(at + Vec3::Y * rest_height());
    let driveline = Driveline {
        engine: Engine {
            curve: TorqueCurve::new(vec![[0.0, 160.0], [500.0, 180.0], [800.0, 120.0]])
                .map_err(|e| molla_core::Error::Build(e.into()))?,
            inertia: 0.15,
            idle: 90.0,
            redline: 800.0,
            drag: 0.05,
        }
        .into(),
        coupling: Coupling::Clutch(Clutch {
            stiffness: 50.0,
            capacity: 500.0,
            engage: [100.0, 170.0],
        }),
        gearbox: Gearbox {
            forward: vec![2.2],
            reverse: 2.5,
            final_drive: 5.0,
            efficiency: 0.95,
            shift_up: 780.0,
            shift_down: 100.0,
            shift_time: 0.3,
        },
        diff: DiffNode::axle(Differential::Open, 2, 3),
        pto: None,
    };
    let vehicle = Vehicle::build(world, spec, pose)?;
    Ok(vehicle.with_driveline(driveline, Gear::Forward(1), false)?)
}

/// Gives the whole buggy a speed with its wheels rolling.
pub fn launch(world: &mut RigidWorld, car: &Vehicle, speed: f64) -> Result<()> {
    let chassis = car.chassis().into_iter();
    let mut bodies: Vec<BodyHandle> = chassis.collect();
    for axle in car.axles() {
        bodies.extend(axle.rack.map(|r| r.body));
        bodies.extend(axle.bar.iter().flat_map(|b| b.halves));
        bodies.extend(axle.corners.iter().flat_map(|c| c.bodies().iter().copied()));
    }
    let wheels: Vec<BodyHandle> = car.wheels.iter().map(|w| w.body).collect();
    for body in bodies {
        let spin = if wheels.contains(&body) {
            speed / RADIUS
        } else {
            0.0
        };
        let twist = SpatialVector::new(Vec3::X * speed, -Vec3::Z * spin);
        world.scene.set_body_velocity(body, twist)?;
    }
    Ok(())
}

pub fn pose(world: &RigidWorld, car: &Vehicle) -> Transform {
    car.chassis()
        .and_then(|b| world.scene.body_pose(b).ok())
        .unwrap_or(Transform::IDENTITY)
}

pub fn draw(canvas: &mut Canvas, world: &RigidWorld, car: &Vehicle, colour: Color32) {
    let pose = pose(world, car);
    let dark = palette::GRAPHITE;
    let hull = [
        [-1.62, -0.36],
        [1.5, -0.36],
        [1.72, -0.24],
        [0.95, 0.08],
        [0.3, 0.12],
        [-1.62, 0.12],
    ];
    outdoor::prism(canvas, pose, &hull, 0.23, colour);
    let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z));
    // Bars across the body that carry the springs and the arms.
    for axle in car.axles() {
        let [Ok(right), Ok(left)] = [0, 1].map(|i| axle.corners[i].points(world)) else {
            continue;
        };
        canvas.capsule(right.spring[0], left.spring[0], 0.026, dark);
        for (a, b) in right.arms.iter().zip(&left.arms) {
            canvas.capsule(a[0], b[0], 0.026, dark);
            canvas.capsule(a[1], b[1], 0.026, dark);
        }
    }
    for (x, foot) in [(FRONT, 0.0), (REAR + 0.05, 0.1)] {
        for z in [-0.16, 0.16] {
            canvas.capsule(at(x, foot, z), at(x, 0.45 - RISE, z), 0.022, dark);
        }
    }
    // Seat and roll bar.
    outdoor::block(
        canvas,
        pose,
        Vec3::new(-0.35, 0.3, 0.0),
        Vec3::new(0.06, 0.24, 0.2),
        dark,
    );
    for side in [-1.0, 1.0] {
        let z = 0.21 * side;
        canvas.capsule(at(-0.55, 0.1, z), at(-0.55, 0.72, z), 0.03, dark);
        canvas.capsule(at(-0.55, 0.72, z), at(-1.35, 0.12, z), 0.03, dark);
    }
    canvas.capsule(at(-0.55, 0.72, -0.21), at(-0.55, 0.72, 0.21), 0.03, dark);
    for axle in car.axles() {
        for corner in &axle.corners {
            if let Ok(points) = corner.points(world) {
                linkage::draw(canvas, &points, TUBE, linkage::Paint::default());
            }
            if let Ok(hub) = world.scene.body_pose(corner.wheel) {
                outdoor::wheel(canvas, hub, RADIUS, WIDTH, palette::STEEL);
                outdoor::lugs(canvas, hub, RADIUS, WIDTH, 18);
            }
        }
        let Some(Ok((halves, links))) = axle.bar.as_ref().map(|b| b.points(world)) else {
            continue;
        };
        for [middle, bend, lever] in halves {
            canvas.capsule(middle, bend, 0.024, palette::LIME);
            canvas.capsule(bend, lever, 0.024, palette::LIME);
        }
        for [a, b] in links {
            canvas.capsule(a, b, 0.014, palette::STEEL);
        }
    }
}
