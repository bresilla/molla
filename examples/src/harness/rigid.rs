//! Helpers for scenes built on `RigidWorld` (Y-up, gravity -Y).

use super::Result;
use super::landing::Compliance;
use super::look::Canvas;
use eframe::egui::Color32;
use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry, JointDesc, JointHandle,
};
use molla_sim::{JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;

/// Static ground slab whose top face is the plane y = 0.
pub fn ground(world: &mut RigidWorld, friction: f64) -> Result<()> {
    let body = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Fixed,
        params: molla_sim::BodyParams::new()
            .with_pose(Transform::from_translation(Vec3::new(0.0, -0.5, 0.0))),
        ..Default::default()
    })?;
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(60.0, 0.5, 60.0),
    });
    desc.parent = Some(body);
    desc.friction = friction;
    world.scene.insert_collider(desc)?;
    Ok(())
}

/// Dynamic body with explicit mass and principal inertia about its origin.
pub fn body(
    world: &mut RigidWorld,
    pose: Transform,
    mass: f64,
    inertia: Vec3,
) -> Result<BodyHandle> {
    Ok(world.scene.insert_body(BodyDesc {
        params: molla_sim::BodyParams::new().with_pose(pose),
        additional_mass: Some(MassProperties {
            mass,
            local_com: Vec3::ZERO,
            inertia: Mat3::from_diagonal(inertia),
        }),
        ..Default::default()
    })?)
}

/// Fixed body at `pose`.
pub fn fixed(world: &mut RigidWorld, pose: Transform) -> Result<BodyHandle> {
    Ok(world.scene.insert_body(BodyDesc {
        kind: BodyKind::Fixed,
        params: molla_sim::BodyParams::new().with_pose(pose),
        ..Default::default()
    })?)
}

/// Collider on `body` at its origin.
pub fn collider(
    world: &mut RigidWorld,
    body: BodyHandle,
    geometry: ColliderGeometry,
    friction: f64,
    restitution: f64,
) -> Result<()> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    desc.friction = friction;
    desc.restitution = restitution;
    world.scene.insert_collider(desc)?;
    Ok(())
}

/// Joint description at the world point `anchor` with world-aligned frames; `axis` is in
/// world coordinates.
pub fn joint_desc(
    world: &RigidWorld,
    parent: Option<BodyHandle>,
    child: BodyHandle,
    kind: JointType,
    anchor: Vec3,
    axis: Vec3,
) -> Result<JointDesc> {
    let anchor = Transform::from_translation(anchor);
    let frame = |body: Option<BodyHandle>| -> Result<Transform> {
        Ok(match body {
            Some(b) => world.scene.body_pose(b)?.inverse().compose(&anchor),
            None => anchor,
        })
    };
    Ok(JointDesc {
        parent,
        child,
        kind,
        frame_parent: frame(parent)?,
        frame_child: frame(Some(child))?,
        axis,
    })
}

/// Tree joint at a world anchor (see [`joint_desc`]).
pub fn joint(
    world: &mut RigidWorld,
    parent: Option<BodyHandle>,
    child: BodyHandle,
    kind: JointType,
    anchor: Vec3,
    axis: Vec3,
) -> Result<JointHandle> {
    let desc = joint_desc(world, parent, child, kind, anchor, axis)?;
    Ok(world.scene.insert_joint(desc)?)
}

/// World positions of a joint's parent and child frames; they coincide when the joint holds.
pub fn joint_anchors(world: &RigidWorld, joint: JointHandle) -> Result<(Vec3, Vec3)> {
    let desc = world.scene.joint(joint).ok_or("missing joint")?;
    let parent = match desc.parent {
        Some(b) => world.scene.body_pose(b)?.compose(&desc.frame_parent),
        None => desc.frame_parent,
    };
    let child = world
        .scene
        .body_pose(desc.child)?
        .compose(&desc.frame_child);
    Ok((parent.position, child.position))
}

/// Signed distance from `point` to a box of half extents `half` at `pose`; negative inside.
pub fn box_distance(point: Vec3, pose: Transform, half: Vec3) -> f64 {
    let local = pose.inverse_transform_point(point).abs() - half;
    local.max(Vec3::ZERO).length() + local.max_element().min(0.0)
}

pub fn box_inertia(mass: f64, half: Vec3) -> Vec3 {
    let s = half * 2.0;
    Vec3::new(
        s.y * s.y + s.z * s.z,
        s.x * s.x + s.z * s.z,
        s.x * s.x + s.y * s.y,
    ) * (mass / 12.0)
}

pub fn ball_inertia(mass: f64, radius: f64) -> Vec3 {
    Vec3::splat(0.4 * mass * radius * radius)
}

/// Shape of a part a body is made of.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub enum Solid {
    /// Half extents.
    Box(Vec3),
    /// Radius.
    Ball(f64),
    /// Radius and half length, along Y.
    Cylinder(f64, f64),
}

#[allow(dead_code)]
impl Solid {
    pub fn volume(self) -> f64 {
        let pi = std::f64::consts::PI;
        match self {
            Self::Box(half) => 8.0 * half.x * half.y * half.z,
            Self::Ball(r) => 4.0 / 3.0 * pi * r.powi(3),
            Self::Cylinder(r, half) => 2.0 * pi * r * r * half,
        }
    }

    /// Inertia about its own middle for a mass of 1 kg.
    fn inertia(self) -> Vec3 {
        match self {
            Self::Box(half) => box_inertia(1.0, half),
            Self::Ball(r) => ball_inertia(1.0, r),
            Self::Cylinder(r, half) => {
                let across = 0.25 * r * r + half * half / 3.0;
                Vec3::new(across, 0.5 * r * r, across)
            }
        }
    }
}

/// Part of a body: where it sits in the body, its shape and its mass (kg).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub pose: Transform,
    pub solid: Solid,
    pub mass: f64,
}

/// Parts of one material that weigh `mass` together.
#[allow(dead_code)]
pub fn spread(mass: f64, parts: &[(Transform, Solid)]) -> Vec<Part> {
    let volume: f64 = parts.iter().map(|p| p.1.volume()).sum();
    let part = |&(pose, solid): &(Transform, Solid)| Part {
        pose,
        solid,
        mass: mass * solid.volume() / volume,
    };
    parts.iter().map(part).collect()
}

/// Mass, centre of mass and inertia of a body made of `parts`.
#[allow(dead_code)]
pub fn weigh(parts: &[Part]) -> MassProperties {
    let mass: f64 = parts.iter().map(|p| p.mass).sum();
    let local_com = parts.iter().map(|p| p.pose.position * p.mass).sum::<Vec3>() / mass;
    let mut inertia = Mat3::ZERO;
    for part in parts {
        let turn = Mat3::from_quat(part.pose.rotation);
        let own = turn * Mat3::from_diagonal(part.solid.inertia()) * turn.transpose();
        let r = part.pose.position - local_com;
        let away = Mat3::from_diagonal(Vec3::splat(r.length_squared()))
            - Mat3::from_cols(r * r.x, r * r.y, r * r.z);
        inertia += (own + away) * part.mass;
    }
    MassProperties {
        mass,
        local_com,
        inertia,
    }
}

/// Dynamic body at `pose` with the mass, centre of mass and inertia of its `parts`.
#[allow(dead_code)]
pub fn body_of(world: &mut RigidWorld, pose: Transform, parts: &[Part]) -> Result<BodyHandle> {
    Ok(world.scene.insert_body(BodyDesc {
        params: molla_sim::BodyParams::new().with_pose(pose),
        additional_mass: Some(weigh(parts)),
        ..Default::default()
    })?)
}

/// Kinetic plus gravitational energy of `bodies` (J).
pub fn energy(world: &RigidWorld, bodies: &[BodyHandle]) -> Result<f64> {
    let gravity = world.scene.gravity();
    let mut total = 0.0;
    for &b in bodies {
        let mass = world.scene.body_mass_properties(b)?;
        let pose = world.scene.body_pose(b)?;
        let velocity = world.scene.body_velocity(b)?;
        let rotation = Mat3::from_quat(pose.rotation);
        let inertia = rotation * mass.inertia * rotation.transpose();
        total += 0.5 * mass.mass * velocity.linear.length_squared()
            + 0.5 * velocity.angular.dot(inertia * velocity.angular)
            - mass.mass * gravity.dot(world.scene.body_world_com(b)?);
    }
    Ok(total)
}

/// Linear momentum of `bodies`, and their angular momentum about the world origin.
pub fn momentum(world: &RigidWorld, bodies: &[BodyHandle]) -> Result<SpatialVector> {
    let mut total = SpatialVector::ZERO;
    for &b in bodies {
        let mass = world.scene.body_mass_properties(b)?;
        let velocity = world.scene.body_velocity(b)?;
        let rotation = Mat3::from_quat(world.scene.body_pose(b)?.rotation);
        let inertia = rotation * mass.inertia * rotation.transpose();
        let push = velocity.linear * mass.mass;
        total.linear += push;
        total.angular += inertia * velocity.angular + world.scene.body_world_com(b)?.cross(push);
    }
    Ok(total)
}

/// Lowest world height of a collider shape at `pose`, if the shape is a primitive.
pub fn lowest(geometry: &ColliderGeometry, pose: Transform) -> Option<f64> {
    let axis = |v: Vec3| pose.rotation * v;
    Some(match geometry {
        ColliderGeometry::Ball { radius } => pose.position.y - radius,
        ColliderGeometry::Cuboid { half_extents: h } => {
            pose.position.y
                - axis(Vec3::X).y.abs() * h.x
                - axis(Vec3::Y).y.abs() * h.y
                - axis(Vec3::Z).y.abs() * h.z
        }
        ColliderGeometry::Capsule {
            half_height,
            radius,
        } => pose.position.y - axis(Vec3::Y).y.abs() * half_height - radius,
        ColliderGeometry::Cylinder {
            half_height,
            radius,
        } => {
            let up = axis(Vec3::Y).y.abs();
            pose.position.y - up * half_height - radius * (1.0 - up * up).max(0.0).sqrt()
        }
        ColliderGeometry::ConvexHull(points) => points
            .iter()
            .map(|p| pose.transform_point(*p).y)
            .fold(f64::INFINITY, f64::min),
        _ => return None,
    })
}

/// Lowest point of every collider on a dynamic body above the plane y = 0 (m).
pub fn clearance(world: &RigidWorld) -> Result<f64> {
    let mut low = f64::INFINITY;
    for (handle, desc) in world.scene.colliders() {
        let Some(body) = desc.parent else { continue };
        if world
            .scene
            .body(body)
            .is_none_or(|b| b.kind != BodyKind::Dynamic)
        {
            continue;
        }
        if let Some(y) = lowest(&desc.geometry, world.scene.collider_world_pose(handle)?) {
            low = low.min(y);
        }
    }
    Ok(low)
}

/// Contact law of the first collider on `body` against the ground, the mean of both materials.
pub fn compliance(world: &RigidWorld, body: BodyHandle) -> Compliance {
    let fixed = |b: BodyHandle| {
        let body = world.scene.body(b);
        body.is_some_and(|b| b.kind == BodyKind::Fixed)
    };
    let of = |wanted: &dyn Fn(BodyHandle) -> bool| {
        let mut colliders = world.scene.colliders();
        let own = colliders.find(|(_, d)| d.parent.is_some_and(wanted));
        let material = own.map(|(_, d)| &d.contact_material);
        material.map_or([f64::NAN; 2], |m| [m.stiffness, m.damping])
    };
    let (own, ground) = (of(&|b| b == body), of(&fixed));
    Compliance {
        stiffness: 0.5 * (own[0] + ground[0]),
        damping: 0.5 * (own[1] + ground[1]),
    }
}

/// True when every body pose and velocity is finite.
pub fn finite(world: &RigidWorld) -> bool {
    world.scene.bodies().all(|(b, _)| {
        let pose = world.scene.body_pose(b);
        let velocity = world.scene.body_velocity(b);
        matches!((pose, velocity), (Ok(p), Ok(v))
            if p.position.is_finite() && p.rotation.is_finite()
                && v.linear.is_finite() && v.angular.is_finite())
    })
}

/// Draw every collider of the world in `colour(body)`, skipping the ground slab.
pub fn draw_colliders(
    world: &RigidWorld,
    canvas: &mut Canvas,
    colour: impl Fn(BodyHandle) -> Option<Color32>,
) {
    for (handle, desc) in world.scene.colliders() {
        let Some(body) = desc.parent else { continue };
        let Some(color) = colour(body) else { continue };
        let Ok(pose) = world.scene.collider_world_pose(handle) else {
            continue;
        };
        match &desc.geometry {
            ColliderGeometry::Ball { radius } => canvas.ball(pose.position, *radius, color),
            ColliderGeometry::Cuboid { half_extents } => canvas.cuboid(pose, *half_extents, color),
            ColliderGeometry::Capsule {
                half_height,
                radius,
            } => canvas.capsule_frame(pose, *half_height, *radius, color),
            ColliderGeometry::Cylinder {
                half_height,
                radius,
            } => {
                let axis = pose.rotation * Vec3::Y * *half_height;
                canvas.cylinder(pose.position - axis, pose.position + axis, *radius, color);
            }
            _ => {}
        }
    }
}

/// Move kinematic `body` along its velocity for `dt`.
pub fn glide(world: &mut RigidWorld, body: BodyHandle, dt: f64) -> Result<()> {
    let pose = world.scene.body_pose(body)?;
    let velocity = world.scene.body_velocity(body)?;
    let position = pose.position + velocity.linear * dt;
    world
        .scene
        .set_body_pose(body, Transform::new(position, pose.rotation))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_math::Quat;

    /// An L of a lying beam of 2 kg and a standing one of 1 kg: hand calculation about its centre
    /// of mass, and the turn it starts when it hangs on a hinge at one end.
    #[test]
    fn an_l_shape_weighs_as_by_hand() {
        let part = |x: f64, y: f64, half: [f64; 3], mass: f64| Part {
            pose: Transform::from_translation(Vec3::new(x, y, 0.0)),
            solid: Solid::Box(Vec3::from_array(half)),
            mass,
        };
        let parts = [
            part(0.20, 0.0, [0.2, 0.02, 0.03], 2.0),
            part(0.38, 0.12, [0.02, 0.1, 0.03], 1.0),
        ];
        let l = weigh(&parts);
        assert!((l.mass - 3.0).abs() < 1e-12);
        assert!((l.local_com - Vec3::new(0.26, 0.04, 0.0)).length() < 1e-12);
        assert!((l.inertia.z_axis.z - 0.0616).abs() < 1e-12);
        assert!((l.inertia.y_axis.x + 0.0144).abs() < 1e-12);

        let mut world = RigidWorld::new().unwrap();
        let body = body_of(&mut world, Transform::IDENTITY, &parts).unwrap();
        joint(
            &mut world,
            None,
            body,
            JointType::Revolute,
            Vec3::ZERO,
            Vec3::Z,
        )
        .unwrap();
        world.step(1e-3).unwrap();
        let spin = world.scene.body_velocity(body).unwrap().angular.z;
        let about_hinge = 0.0616 + 3.0 * (0.26 * 0.26 + 0.04 * 0.04);
        let by_hand = -1e-3 * 3.0 * 9.81 * 0.26 / about_hinge;
        assert!((spin / by_hand - 1.0).abs() < 1e-3, "{spin} {by_hand}");
    }

    #[test]
    fn glide_moves_a_kinematic_body_by_its_velocity() {
        let mut world = RigidWorld::new().unwrap();
        let start = Transform::new(Vec3::new(1.0, 2.0, 3.0), Quat::from_rotation_y(0.4));
        let body = world
            .scene
            .insert_body(BodyDesc {
                kind: BodyKind::Kinematic,
                params: molla_sim::BodyParams::new().with_pose(start),
                ..Default::default()
            })
            .unwrap();
        let velocity = SpatialVector::new(Vec3::new(0.7, -0.2, 0.3), Vec3::ZERO);
        world.scene.set_body_velocity(body, velocity).unwrap();
        for _ in 0..4 {
            world.step(0.25).unwrap();
            glide(&mut world, body, 0.25).unwrap();
        }
        let pose = world.scene.body_pose(body).unwrap();
        assert!((pose.position - Vec3::new(1.7, 1.8, 3.3)).length() < 1e-12);
        assert!(pose.rotation.angle_between(start.rotation) < 1e-12);
        let after = world.scene.body_velocity(body).unwrap();
        assert!((after.linear - velocity.linear).length() < 1e-12);
    }

    #[test]
    fn lowest_point_of_rotated_primitives() {
        let tilted = Transform::new(Vec3::new(0.0, 1.0, 0.0), Quat::from_rotation_z(0.5));
        let half = Vec3::new(0.3, 0.2, 0.1);
        let corners = (0..8).map(|i| {
            tilted.transform_point(Vec3::new(
                if i & 1 == 0 { -half.x } else { half.x },
                if i & 2 == 0 { -half.y } else { half.y },
                if i & 4 == 0 { -half.z } else { half.z },
            ))
        });
        let expected = corners.map(|p| p.y).fold(f64::INFINITY, f64::min);
        let got = lowest(&ColliderGeometry::Cuboid { half_extents: half }, tilted).unwrap();
        assert!((got - expected).abs() < 1e-12);
        let capsule = ColliderGeometry::Capsule {
            half_height: 0.5,
            radius: 0.1,
        };
        let flat = Transform::new(Vec3::Y, Quat::from_rotation_z(std::f64::consts::FRAC_PI_2));
        assert!((lowest(&capsule, flat).unwrap() - 0.9).abs() < 1e-12);
    }
}
