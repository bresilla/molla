//! Accelerations of contact points at held joint rates: the change of a contact row over a
//! substep that its Jacobian at the start pose leaves out.

use molla_core::Result;
use molla_math::{Real, SpatialVector, Transform, Vec3, spatial_cross};
use molla_sim::{BodyFlags, JointType, Model, ShapeGeometry, State};
use std::collections::BTreeMap;

/// Sine of the angle between a contact normal and a cylinder's axis below which the contact
/// lies on a cap.
const CAP_SINE: Real = 1e-3;

/// Spatial velocity and acceleration of a body about its articulation's origin.
#[derive(Clone, Copy)]
struct Motion {
    origin: Vec3,
    velocity: SpatialVector,
    acceleration: SpatialVector,
}

/// Motion of every body with its joint rates held.
struct Drift {
    bodies: Vec<Option<Motion>>,
}

impl Drift {
    /// Reads the joints of `state` articulation by articulation, parent first.
    fn new(model: &Model, state: &State) -> Result<Self> {
        let starts = if model.articulation_count == 0 {
            vec![0, model.joint_count as u32]
        } else {
            model.articulation_start.host()?.to_vec()
        };
        let poses = state.body_q.host()?;
        let rates = state.body_qd.host()?;
        let coms = model.body_com.host()?;
        let flags = model.body_flags.host()?;
        let (parents, children) = (model.joint_parent.host()?, model.joint_child.host()?);
        let kinds = model.joint_type.host()?;
        let mut bodies: Vec<Option<Motion>> = vec![None; model.body_count];
        for range in starts.windows(2) {
            if range[0] == range[1] {
                continue;
            }
            let origin = poses[children[range[0] as usize] as usize].position;
            for joint in range[0] as usize..range[1] as usize {
                let child = children[joint] as usize;
                if flags[child] & BodyFlags::IMMOVABLE != 0 {
                    continue;
                }
                let com = poses[child].position - origin + poses[child].rotation * coms[child];
                let angular = rates[child].angular;
                let velocity =
                    SpatialVector::new(rates[child].linear - angular.cross(com), angular);
                let parent = usize::try_from(parents[joint])
                    .ok()
                    .and_then(|parent| bodies[parent]);
                let (held, carried) = parent
                    .map_or((SpatialVector::ZERO, SpatialVector::ZERO), |parent| {
                        (parent.velocity, parent.acceleration)
                    });
                let relative = velocity - held;
                let mut acceleration = carried + spatial_cross(velocity, relative);
                let free = [JointType::Free, JointType::Distance, JointType::D6]
                    .map(|kind| kind as u32)
                    .contains(&kinds[joint]);
                if free {
                    let (frame, _) =
                        model.joint_motion_frame(poses, state.joint_q.host()?, joint)?;
                    let at = frame.position - origin;
                    acceleration.linear -= relative
                        .angular
                        .cross(relative.linear + relative.angular.cross(at));
                }
                bodies[child] = Some(Motion {
                    origin,
                    velocity,
                    acceleration,
                });
            }
        }
        Ok(Self { bodies })
    }

    /// Acceleration of the surface of `body` at `point`, on a shape that rolls around `core`.
    fn at(&self, body: usize, point: Vec3, core: Vec3) -> Vec3 {
        self.bodies[body].map_or(Vec3::ZERO, |motion| {
            let (v, a) = (motion.velocity, motion.acceleration);
            let arm = core - motion.origin;
            a.linear
                + a.angular.cross(point - motion.origin)
                + v.angular.cross(v.linear + v.angular.cross(arm))
        })
    }
}

/// Contact of two sides at a point, the normal from the first towards the second.
pub(crate) struct Touch {
    pub(crate) colliders: [Option<usize>; 2],
    pub(crate) bodies: [Option<usize>; 2],
    pub(crate) point: Vec3,
    pub(crate) normal: Vec3,
}

/// Accelerations of both surfaces of every contact at held joint rates: at the contact itself,
/// then at the mean contact point of its pair of colliders.
pub(crate) fn surfaces(
    model: &Model,
    state: &State,
    touches: &[Option<Touch>],
) -> Result<Vec<[[Vec3; 2]; 2]>> {
    let mut held = vec![[[Vec3::ZERO; 2]; 2]; touches.len()];
    if touches.iter().all(Option::is_none) {
        return Ok(held);
    }
    let drift = Drift::new(model, state)?;
    let poses = state.body_q.host()?;
    let shapes = model.shape_transform.host()?;
    // Per pair and side: sums of the contact points and of their cores, and their count.
    let mut pairs = BTreeMap::<_, (Vec3, Vec3, Real)>::new();
    for (touch, held) in touches.iter().zip(&mut held) {
        let Some(touch) = touch else { continue };
        for (side, held) in held.iter_mut().enumerate() {
            let Some(body) = touch.bodies[side] else {
                continue;
            };
            let core = touch.colliders[side].map_or(touch.point, |shape| {
                let pose = Transform::new(
                    poses[body].transform_point(shapes[shape].position),
                    poses[body].rotation * shapes[shape].rotation,
                );
                let out = touch.normal * if side == 0 { 1.0 } else { -1.0 };
                core(&model.shape_geometry[shape], pose, touch.point, out)
            });
            held[0] = drift.at(body, touch.point, core);
            let pair = pairs.entry((touch.colliders, side)).or_default();
            *pair = (pair.0 + touch.point, pair.1 + core, pair.2 + 1.0);
        }
    }
    for (touch, held) in touches.iter().zip(&mut held) {
        let Some(touch) = touch else { continue };
        for (side, held) in held.iter_mut().enumerate() {
            if let Some(body) = touch.bodies[side] {
                let (points, cores, count) = pairs[&(touch.colliders, side)];
                held[1] = drift.at(body, points / count, cores / count);
            }
        }
    }
    Ok(held)
}

/// Core that a shape at `pose` rolls around in a contact at `point`, facing `out`: the centre of
/// a sphere, the nearest point on the axis of a capsule or a cylinder's side, else the contact.
fn core(geometry: &ShapeGeometry, pose: Transform, point: Vec3, out: Vec3) -> Vec3 {
    let axis = pose.rotation * Vec3::Y;
    let near = point - rolling(geometry, axis, out);
    let on_axis = |half: Real| {
        let along = (near - pose.position).dot(axis);
        pose.position + axis * along.clamp(-half, half)
    };
    match *geometry {
        ShapeGeometry::Sphere { .. } => pose.position,
        ShapeGeometry::Capsule { half_height, .. } => on_axis(half_height),
        ShapeGeometry::Cylinder { half_height, .. }
        | ShapeGeometry::RoundCylinder { half_height, .. }
            if (out - axis * out.dot(axis)).length() > CAP_SINE =>
        {
            on_axis(half_height)
        }
        _ => near,
    }
}

/// Offset of the surface point facing `out` from the core it rolls around, for a shape whose
/// local Y axis is `axis`; zero for shapes with no such core.
pub(crate) fn rolling(geometry: &ShapeGeometry, axis: Vec3, out: Vec3) -> Vec3 {
    let across = out - axis * out.dot(axis);
    let side = |radius: Real| {
        if across.length() > CAP_SINE {
            across.normalize() * radius
        } else {
            Vec3::ZERO
        }
    };
    match *geometry {
        ShapeGeometry::Sphere { radius } | ShapeGeometry::Capsule { radius, .. } => out * radius,
        ShapeGeometry::Cylinder { radius, .. } => side(radius),
        ShapeGeometry::RoundCylinder {
            radius,
            border_radius,
            ..
        } => side(radius) + out * border_radius,
        _ => Vec3::ZERO,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigid_world::RigidWorld;
    use molla_math::{Mat3, Quat};
    use molla_sim::runtime::{BodyDesc, JointDesc};
    use molla_sim::{BodyParams, MassProperties, eval_body_velocities, eval_fk};

    const LINKS: usize = 5;

    /// `state` with its joints moved on for `time` at their rates.
    fn moved(model: &Model, state: &State, time: Real) -> State {
        let mut after = state.clone_host().unwrap();
        let rates = state.joint_qd.host().unwrap();
        let q = after.joint_q.host_mut().unwrap();
        for joint in 0..model.joint_count {
            let mut coordinate = model.joint_coord_offset.host().unwrap()[joint] as usize;
            let mut dof = model.joint_dof_offset.host().unwrap()[joint] as usize;
            let kind = model.joint_type.host().unwrap()[joint];
            if kind == JointType::Revolute as u32 {
                q[coordinate] += time * rates[dof];
                continue;
            }
            if kind == JointType::Free as u32 {
                for axis in 0..3 {
                    q[coordinate + axis] += time * rates[dof + axis];
                }
                (coordinate, dof) = (coordinate + 3, dof + 3);
            }
            let spin = Vec3::from_slice(&rates[dof..dof + 3]);
            let turn = Quat::from_axis_angle(spin.normalize(), spin.length() * time);
            let turned = turn * Quat::from_slice(&q[coordinate..coordinate + 4]).normalize();
            q[coordinate..coordinate + 4].copy_from_slice(&turned.to_array());
        }
        eval_fk(model, &mut after).unwrap();
        eval_body_velocities(model, &mut after).unwrap();
        after
    }

    /// Position and velocity of a point fixed in `body`.
    fn point(model: &Model, state: &State, body: usize, local: Vec3) -> (Vec3, Vec3) {
        let pose = state.body_q.host().unwrap()[body];
        let rate = state.body_qd.host().unwrap()[body];
        let at = pose.transform_point(local);
        let com = pose.transform_point(model.body_com.host().unwrap()[body]);
        (at, rate.linear + rate.angular.cross(at - com))
    }

    /// A floating chain with ball joints and a hinge, against central differences.
    #[test]
    fn accelerations_match_the_motion_at_held_rates() {
        let mut world = RigidWorld::new().unwrap();
        let mut last = None;
        for link in 0..LINKS {
            let at = Vec3::new(0.3, 1.0 - 0.24 * link as Real, -0.2);
            let body = world
                .scene
                .insert_body(BodyDesc {
                    params: BodyParams::new().with_pose(Transform::from_translation(at)),
                    additional_mass: Some(MassProperties {
                        mass: 0.8 + 0.1 * link as Real,
                        local_com: Vec3::new(0.01, 0.02, -0.01),
                        inertia: Mat3::from_diagonal(Vec3::new(0.02, 0.01, 0.015)),
                    }),
                    ..Default::default()
                })
                .unwrap();
            if last.is_some() {
                let kind = if link == 3 {
                    JointType::Revolute
                } else {
                    JointType::Ball
                };
                world
                    .scene
                    .insert_joint(JointDesc {
                        parent: last,
                        child: body,
                        kind,
                        frame_parent: Transform::from_translation(Vec3::Y * -0.12),
                        frame_child: Transform::from_translation(Vec3::Y * 0.12),
                        axis: Vec3::X,
                    })
                    .unwrap();
            }
            last = Some(body);
        }
        let model = world.scene.model();
        let mut state = world.scene.state().clone_host().unwrap();
        for (dof, rate) in state.joint_qd.host_mut().unwrap().iter_mut().enumerate() {
            *rate = 7.0 * (dof as Real * 1.7 + 0.4).sin();
        }
        let state = moved(model, &state, 0.11);
        let time = 1e-5;
        let (before, after) = (moved(model, &state, -time), moved(model, &state, time));
        let drift = Drift::new(model, &state).unwrap();
        for body in 0..LINKS {
            let local = Vec3::new(0.03, -0.12, 0.02);
            let (at, _) = point(model, &state, body, local);
            let ends = [&before, &after].map(|state| point(model, state, body, local).1);
            let expected = (ends[1] - ends[0]) / (2.0 * time);
            let off = (drift.at(body, at, at) - expected).length();
            assert!(off < 1e-4, "body {body}: {off:e} of {expected:?}");
            // The surface point of a round shape about `at` keeps its offset while the shape turns.
            let reach = Vec3::new(0.02, -0.05, 0.01);
            let ends = [&before, &after].map(|state| {
                let spin = state.body_qd.host().unwrap()[body].angular;
                point(model, state, body, local).1 + spin.cross(reach)
            });
            let expected = (ends[1] - ends[0]) / (2.0 * time);
            let off = (drift.at(body, at + reach, at) - expected).length();
            assert!(off < 1e-4, "body {body} rolling: {off:e} of {expected:?}");
        }
    }
}
