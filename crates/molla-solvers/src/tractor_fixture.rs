//! Six-body rigid tractor used by articulated runtime tests.

use molla_core::Result;
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc, JointHandle, RigidScene};
use molla_sim::{BodyParams, JointType, MassProperties};

pub(crate) const WHEEL_RADIUS: Real = 0.45;
pub(crate) const WHEEL_HALF_WIDTH: Real = 0.14;
pub(crate) const CHASSIS_HALF_EXTENTS: Vec3 = Vec3::new(0.95, 0.22, 0.42);
pub(crate) const TINE_HALF_EXTENTS: Vec3 = Vec3::new(0.10, 0.35, 0.10);

#[derive(Clone, Copy, Debug)]
pub(crate) struct TractorHandles {
    pub wheels: [BodyHandle; 4],
    pub axles: [JointHandle; 4],
    pub tine: BodyHandle,
}

fn box_inertia(mass: Real, half: Vec3) -> Mat3 {
    Mat3::from_diagonal(
        Vec3::new(
            half.y * half.y + half.z * half.z,
            half.x * half.x + half.z * half.z,
            half.x * half.x + half.y * half.y,
        ) * (mass / 3.0),
    )
}

fn body(scene: &mut RigidScene, pose: Transform, mass: Real, inertia: Mat3) -> Result<BodyHandle> {
    scene.insert_body(BodyDesc {
        params: BodyParams {
            pose,
            ..Default::default()
        },
        additional_mass: Some(MassProperties {
            mass,
            local_com: Vec3::ZERO,
            inertia,
        }),
        ..Default::default()
    })
}

/// Chassis, four wheels on revolute axles and one tine on a fixed hitch.
/// +X is forward, +Y is up; cylinder local Y maps to the world Z axle.
pub(crate) fn build_tractor_scene() -> Result<(RigidScene, TractorHandles)> {
    let mut scene = RigidScene::new()?;
    scene.set_gravity(Vec3::new(0.0, -9.81, 0.0))?;
    let origin = Vec3::new(0.0, 0.95, 0.0);
    let chassis = body(
        &mut scene,
        Transform::from_translation(origin),
        700.0,
        box_inertia(700.0, CHASSIS_HALF_EXTENTS),
    )?;
    let wheel_rotation = Quat::from_rotation_x(std::f64::consts::FRAC_PI_2);
    let radial = 35.0 * (3.0 * WHEEL_RADIUS.powi(2) + (2.0 * WHEEL_HALF_WIDTH).powi(2)) / 12.0;
    let axial = 35.0 * WHEEL_RADIUS.powi(2) / 2.0;
    let mut wheels = Vec::new();
    let mut axles = Vec::new();
    for (x, z) in [(-0.75, -0.65), (-0.75, 0.65), (0.75, -0.65), (0.75, 0.65)] {
        let position = Vec3::new(x, 0.40, z);
        let wheel = body(
            &mut scene,
            Transform::new(position, wheel_rotation),
            35.0,
            Mat3::from_diagonal(Vec3::new(radial, axial, radial)),
        )?;
        let axle = scene.insert_joint(JointDesc {
            parent: Some(chassis),
            child: wheel,
            kind: JointType::Revolute,
            axis: Vec3::Z,
            frame_parent: Transform::from_translation(position - origin),
            frame_child: Transform::new(Vec3::ZERO, wheel_rotation.inverse()),
        })?;
        wheels.push(wheel);
        axles.push(axle);
    }
    let tine_position = Vec3::new(-1.45, 0.23, 0.0);
    let tine = body(
        &mut scene,
        Transform::from_translation(tine_position),
        20.0,
        box_inertia(20.0, TINE_HALF_EXTENTS),
    )?;
    scene.insert_joint(JointDesc {
        parent: Some(chassis),
        child: tine,
        kind: JointType::Fixed,
        axis: Vec3::X,
        frame_parent: Transform::from_translation(tine_position - origin),
        frame_child: Transform::IDENTITY,
    })?;
    Ok((
        scene,
        TractorHandles {
            wheels: wheels.try_into().unwrap(),
            axles: axles.try_into().unwrap(),
            tine,
        },
    ))
}
