//! Four-wheel-drive tractor on soft soil: wishbones, coils and a steering rack in front, a rear
//! axle that is bolted to the body.

use super::prelude::*;
use super::{linkage, outdoor};
use molla_core::Error;
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderHandle, JointDesc};
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::soil::{SoilFootprint, SoilForces};
use molla_solvers::suspension::{
    Arm, Coil, Corner, CornerPoints, DoubleWishbone, Rack, RackSpec, Steer, WheelBody, WheelRates,
};
use std::f64::consts::{FRAC_PI_2, TAU};

pub const MASS: f64 = 4600.0;
/// Wheel centres in the frame of the body, whose origin is its centre of mass (m).
pub const FRONT: [f64; 2] = [1.56, -0.43];
pub const REAR: [f64; 2] = [-1.04, -0.2];
/// Half the distance between the wheels of an axle: both axles run in one track.
pub const TRACK: f64 = 1.0;
pub const FRONT_RADIUS: f64 = 0.62;
pub const REAR_RADIUS: f64 = 0.85;
pub const FRONT_WIDTH: f64 = 0.42;
pub const REAR_WIDTH: f64 = 0.5;
const FRONT_WHEEL: f64 = 110.0;
const REAR_WHEEL: f64 = 230.0;
/// Undamped bounce of the front end on its springs (Hz), and its damping ratio.
const RIDE: [f64; 2] = [1.3, 0.3];
/// Wheel travel down and up from rest before a stop touches (m).
pub const TRAVEL: [f64; 2] = [0.14, 0.14];
/// Way of the toe links behind the steering axis (m).
const LEVER: f64 = 0.22;
/// Share of the drive torque on the front axle.
const FRONT_SHARE: f64 = 0.4;
const G: f64 = 9.81;

pub struct SprungTractor {
    pub chassis: BodyHandle,
    /// Front suspension, right before left.
    pub front: [Corner; 2],
    pub rack: Rack,
    /// Geometry and coil of the right front wheel.
    pub bones: DoubleWishbone,
    /// Front right, front left, rear right, rear left.
    pub wheels: [BodyHandle; 4],
    pub treads: [ColliderHandle; 4],
    /// Drive torque of the whole tractor (N m).
    pub torque: f64,
}

/// Body weight on one front wheel at rest (N).
fn front_load() -> f64 {
    0.5 * MASS * G * -REAR[0] / (FRONT[0] - REAR[0])
}

/// Weight of the tractor (N) from its parts.
pub fn weight(world: &RigidWorld) -> Result<f64> {
    let masses = world.scene.model().body_mass.host()?;
    Ok(masses.iter().sum::<f64>() * G)
}

fn arm(pivot: [f64; 2], joint: [f64; 2], mass: f64) -> Arm {
    Arm {
        pivot: Vec3::new(FRONT[0], pivot[1], pivot[0]),
        axis: Vec3::X,
        span: 0.42,
        joint: Vec3::new(FRONT[0], joint[1], joint[0]),
        mass,
    }
}

/// Right front suspension; its load, rate and damping are given at the wheel.
fn wishbones(rack: Rack) -> Result<DoubleWishbone> {
    let (load, pace) = (front_load(), TAU * RIDE[0]);
    let mass = load / G;
    let link = |z: f64| Vec3::new(FRONT[0] - LEVER, -0.5, z);
    let bones = DoubleWishbone {
        lower: arm([0.22, -0.56], [0.7, -0.59], 18.0),
        upper: arm([0.3, -0.29], [0.68, -0.26], 12.0),
        toe_link: [link(0.24), link(0.7)],
        spring_body: Vec3::new(FRONT[0], 0.1, 0.36),
        spring_arm: Vec3::new(FRONT[0], -0.55, 0.54),
        coil: Coil {
            rate: 0.0,
            free_length: 0.0,
            bump: 0.0,
            rebound: 0.0,
            lengths: [0.0, f64::INFINITY],
            stop_rate: 0.0,
            stop_damping: 0.0,
        },
        steer: Steer::Rack(rack),
        upright_mass: 40.0,
        wheel: WheelBody {
            centre: Vec3::new(FRONT[0], FRONT[1], TRACK),
            radius: FRONT_RADIUS,
            width: FRONT_WIDTH,
            mass: FRONT_WHEEL,
            camber: 0.0,
            toe: 0.0,
            friction: None,
        },
    };
    Ok(bones.with_wheel_rates(WheelRates {
        load,
        rate: mass * pace * pace,
        damping: 2.0 * RIDE[1] * mass * pace,
        travel: TRAVEL,
    })?)
}

/// Tread on `body` that only the soil sees.
fn tread(world: &mut RigidWorld, body: BodyHandle, size: [f64; 2]) -> Result<ColliderHandle> {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cylinder {
        radius: size[0],
        half_height: 0.5 * size[1],
    });
    desc.parent = Some(body);
    desc.pose = Transform::new(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
    desc.memberships = 0;
    desc.filter = 0;
    Ok(world.scene.insert_collider(desc)?)
}

fn body(world: &mut RigidWorld, at: Vec3, mass: f64, inertia: Vec3) -> Result<BodyHandle> {
    Ok(world.scene.insert_body(BodyDesc {
        params: BodyParams::new().with_pose(Transform::from_translation(at)),
        additional_mass: Some(MassProperties {
            mass,
            local_com: Vec3::ZERO,
            inertia: Mat3::from_diagonal(inertia),
        }),
        ..Default::default()
    })?)
}

/// Builds the tractor heading +X with the lowest point of its wheels at height `at.y`.
pub fn build(world: &mut RigidWorld, soil: &mut SoilForces, at: Vec3) -> Result<SprungTractor> {
    let origin = at + Vec3::Y * (REAR_RADIUS - REAR[1]);
    // A box of 3.2 x 1.1 x 0.8 m.
    let inertia = Vec3::new(1.85, 10.9, 11.45) * (MASS / 12.0);
    let chassis = body(world, origin, MASS, inertia)?;
    let rack = Rack::insert(
        world,
        chassis,
        RackSpec {
            centre: Vec3::new(FRONT[0] - LEVER, -0.5, 0.0),
            length: 0.48,
            mass: 12.0,
            stiffness: 4e6,
            damping: 8e4,
            max_force: 6e4,
        },
    )?;
    let right = wishbones(rack)?;
    let front = [
        right.insert(world, chassis)?,
        right.mirrored().insert(world, chassis)?,
    ];
    let mut wheels = vec![front[0].wheel, front[1].wheel];
    for z in [TRACK, -TRACK] {
        let hub = Vec3::new(REAR[0], REAR[1], z);
        let square = REAR_WHEEL * REAR_RADIUS * REAR_RADIUS;
        let across = 0.35 * square + REAR_WHEEL * REAR_WIDTH * REAR_WIDTH / 12.0;
        let wheel = body(
            world,
            origin + hub,
            REAR_WHEEL,
            Vec3::new(across, across, 0.7 * square),
        )?;
        world.scene.insert_joint(JointDesc {
            parent: Some(chassis),
            child: wheel,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(hub),
            frame_child: Transform::IDENTITY,
            axis: -Vec3::Z,
        })?;
        wheels.push(wheel);
    }
    let mut treads = Vec::new();
    for (i, &wheel) in wheels.iter().enumerate() {
        let size = if i < 2 {
            [FRONT_RADIUS, FRONT_WIDTH]
        } else {
            [REAR_RADIUS, REAR_WIDTH]
        };
        let collider = tread(world, wheel, size)?;
        soil.insert(
            &world.scene,
            SoilFootprint {
                collider,
                width: Some(size[1]),
                belt: None,
            },
        )?;
        treads.push(collider);
    }
    let four = || Error::Build("a tractor has four wheels".into());
    Ok(SprungTractor {
        chassis,
        front,
        rack,
        bones: right,
        wheels: wheels.try_into().map_err(|_| four())?,
        treads: treads.try_into().map_err(|_| four())?,
        torque: 0.0,
    })
}

impl SprungTractor {
    pub fn pose(&self, world: &RigidWorld) -> Transform {
        world.scene.body_pose(self.chassis).unwrap_or_default()
    }

    pub fn velocity(&self, world: &RigidWorld) -> SpatialVector {
        world.scene.body_velocity(self.chassis).unwrap_or_default()
    }

    /// Turns the front wheels toward `angle` (rad), positive to the left.
    pub fn steer(&self, world: &mut RigidWorld, angle: f64) -> Result<()> {
        Ok(self.rack.set_position(world, LEVER * angle.sin())?)
    }

    /// One step of the world with the drive torque on half shafts: every wheel pushes back on
    /// the body, and the wheels of an axle get the same torque.
    pub fn step(&self, world: &mut RigidWorld, soil: &mut SoilForces, h: f64) -> Result<()> {
        let index = |world: &RigidWorld, body| {
            let found = world.scene.body_index(body).map(|i| i.index());
            found.ok_or_else(|| Error::Solver("a part of the tractor is gone".into()))
        };
        let chassis = index(world, self.chassis)?;
        let mut wheels = [0; 4];
        for (wheel, &body) in wheels.iter_mut().zip(&self.wheels) {
            *wheel = index(world, body)?;
        }
        let axles = [FRONT_SHARE, 1.0 - FRONT_SHARE].map(|s| 0.5 * s * self.torque);
        world.step_with_forces(
            h,
            |_, _| false,
            |scene, state, sub, wrenches| {
                soil.apply(scene, state, sub, wrenches)?;
                let poses = state.body_q.host()?;
                for (i, &wheel) in wheels.iter().enumerate() {
                    let turn = poses[wheel].rotation * -Vec3::Z * axles[i / 2];
                    wrenches[wheel].angular += turn;
                    wrenches[chassis].angular -= turn;
                }
                Ok(())
            },
        )?;
        Ok(())
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas, colour: Color32) {
        let pose = self.pose(world);
        let dark = palette::GRAPHITE;
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z));
        let block = |canvas: &mut Canvas, p: [f64; 3], half: [f64; 3], colour| {
            outdoor::block(canvas, pose, Vec3::from(p), Vec3::from(half), colour);
        };
        // Narrow frame, engine and rear housing.
        block(canvas, [0.95, -0.42, 0.0], [1.15, 0.13, 0.16], dark);
        block(canvas, [0.55, -0.12, 0.0], [0.6, 0.2, 0.22], palette::STEEL);
        block(canvas, [-0.75, -0.12, 0.0], [0.75, 0.32, 0.3], dark);
        let hood = [
            [0.12, 0.1],
            [2.05, 0.1],
            [2.12, 0.22],
            [2.05, 0.52],
            [1.7, 0.62],
            [0.12, 0.74],
        ];
        outdoor::prism(canvas, pose, &hood, 0.27, colour);
        block(canvas, [2.11, 0.31, 0.0], [0.03, 0.15, 0.2], dark);
        for z in [-0.17, 0.17] {
            block(canvas, [2.09, 0.5, z], [0.03, 0.035, 0.06], palette::IVORY);
        }
        let cab = [
            [-1.25, 0.2],
            [0.12, 0.2],
            [0.16, 0.75],
            [-0.05, 1.5],
            [-1.15, 1.5],
            [-1.32, 0.75],
        ];
        outdoor::prism(canvas, pose, &cab, 0.56, outdoor::GLASS);
        for (from, to) in [
            ([0.16, 0.75], [-0.05, 1.5]),
            ([-1.32, 0.75], [-1.15, 1.5]),
            ([-0.6, 0.25], [-0.6, 1.5]),
        ] {
            for z in [-0.57, 0.57] {
                let [a, b] = [from, to].map(|p| at(p[0], p[1], z));
                canvas.capsule(a, b, 0.03, dark);
            }
        }
        block(canvas, [-0.6, 0.27, 0.0], [0.72, 0.1, 0.58], colour);
        block(canvas, [-0.6, 1.56, 0.0], [0.72, 0.06, 0.62], colour);
        canvas.cylinder(at(0.4, 0.6, 0.36), at(0.4, 1.35, 0.36), 0.04, dark);
        canvas.cylinder(
            at(0.4, 0.75, 0.36),
            at(0.4, 1.05, 0.36),
            0.065,
            palette::STEEL,
        );
        // Mudguards over the rear wheels.
        for z in [-TRACK, TRACK] {
            for n in 0..9 {
                let angle = 0.35 + 0.29 * f64::from(n);
                let turn = Quat::from_rotation_z(angle);
                let hub = Vec3::new(REAR[0], REAR[1], z);
                let place = Transform::new(hub + turn * (Vec3::X * (REAR_RADIUS + 0.11)), turn);
                let half = Vec3::new(0.02, 0.155, 0.28);
                canvas.cuboid(pose.compose(&place), half, colour);
            }
        }
        let beam = |x: f64, y: f64, z: f64, r: f64, canvas: &mut Canvas| {
            canvas.cylinder(at(x, y, -z), at(x, y, z), r, palette::STEEL);
        };
        beam(REAR[0], REAR[1], TRACK - 0.2, 0.12, canvas);
        block(
            canvas,
            [-1.6, -0.38, 0.0],
            [0.16, 0.04, 0.12],
            palette::STEEL,
        );

        // Towers for the springs, and the bars that carry the arms.
        let Ok([right, left]) = self.points(world) else {
            return;
        };
        canvas.capsule(right.spring[0], left.spring[0], 0.05, dark);
        for (a, b) in right.arms.iter().zip(&left.arms) {
            canvas.capsule(a[0], b[0], 0.035, dark);
            canvas.capsule(a[1], b[1], 0.035, dark);
        }
        for z in [-0.14, 0.14] {
            canvas.capsule(at(FRONT[0], -0.35, z), at(FRONT[0], 0.1, z), 0.05, dark);
        }
        let paint = linkage::Paint {
            upright: palette::IVORY,
            ..Default::default()
        };
        for points in [&right, &left] {
            linkage::draw(canvas, points, 0.07, paint);
        }
        // The rack between the toe links.
        if let ([[a, _]], [[b, _]]) = (right.rods.as_slice(), left.rods.as_slice()) {
            canvas.capsule(*a, *b, 0.03, palette::STEEL);
        }
        for (i, &wheel) in self.wheels.iter().enumerate() {
            let Ok(hub) = world.scene.body_pose(wheel) else {
                continue;
            };
            let (radius, width, lugs) = if i < 2 {
                (FRONT_RADIUS, FRONT_WIDTH, 20)
            } else {
                (REAR_RADIUS, REAR_WIDTH, 24)
            };
            outdoor::wheel(canvas, hub, radius - 0.02, width, palette::AMBER);
            outdoor::lugs(canvas, hub, radius - 0.02, width, lugs);
        }
    }

    /// Points of the front suspension, right before left.
    fn points(&self, world: &RigidWorld) -> Result<[CornerPoints; 2]> {
        let [right, left] = &self.front;
        Ok([right.points(world)?, left.points(world)?])
    }
}
