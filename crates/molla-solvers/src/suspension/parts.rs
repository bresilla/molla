//! Bodies and joints shared by all suspensions.

use super::*;

pub(super) fn flip(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.y, -v.z)
}

pub(super) fn missing(part: &str) -> Error {
    Error::Build(format!("suspension {part} is missing"))
}

pub(super) fn servo(stiffness: Real, damping: Real, max_force: Real) -> JointMotor {
    JointMotor {
        mode: JointTargetMode::Position,
        stiffness,
        damping,
        max_force,
        ..Default::default()
    }
}

/// Changes the target of a position motor that is already on `joint`.
pub(super) fn retarget(
    world: &mut RigidWorld,
    joint: JointHandle,
    axis: JointAxis,
    target: Real,
) -> Result<()> {
    let settings = world.scene.joint_axis_settings(joint, axis)?;
    let motor = settings.motor.ok_or_else(|| missing("motor"))?;
    let motor = JointMotor {
        target_position: target,
        ..motor
    };
    world.scene.set_joint_motor(joint, axis, motor)
}

/// Straight rod between two points, for the mass of a link.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rod {
    ends: [Vec3; 2],
    mass: Real,
}

impl Rod {
    pub fn new(a: Vec3, b: Vec3, mass: Real) -> Self {
        Self { ends: [a, b], mass }
    }
}

/// Mass, centre and inertia about the centre of a set of rods, each as thick
/// as a tenth of its length.
fn rods_mass(rods: &[Rod]) -> Result<(Real, Vec3, Mat3)> {
    if rods.iter().any(|r| !(r.mass > 0.0 && r.mass.is_finite())) {
        return Err(Error::Build("suspension parts need positive masses".into()));
    }
    let mass: Real = rods.iter().map(|r| r.mass).sum();
    let middle = |r: &Rod| 0.5 * (r.ends[0] + r.ends[1]);
    let centre = rods.iter().map(|r| middle(r) * r.mass).sum::<Vec3>() / mass;
    let mut inertia = Mat3::ZERO;
    for r in rods {
        let along = r.ends[1] - r.ends[0];
        let offset = middle(r) - centre;
        let thickness = 0.05 * along.length();
        for (v, m) in [(along, r.mass / 12.0), (offset, r.mass)] {
            let outer = Mat3::from_cols(v * v.x, v * v.y, v * v.z);
            inertia += (Mat3::from_diagonal(Vec3::splat(v.length_squared())) - outer) * m;
        }
        inertia += Mat3::from_diagonal(Vec3::splat(0.5 * r.mass * thickness * thickness));
    }
    Ok((mass, centre, inertia))
}

/// The body that carries the suspension and its pose while building.
#[derive(Clone, Copy, Debug)]
pub(super) struct Base {
    pub body: BodyHandle,
    pub pose: Transform,
}

impl Base {
    pub fn new(world: &RigidWorld, body: BodyHandle) -> Result<Self> {
        let pose = world.scene.body_pose(body)?;
        Ok(Self { body, pose })
    }

    pub fn link(&self) -> Link {
        Link {
            body: self.body,
            origin: Vec3::ZERO,
        }
    }
}

/// A body whose frame at rest is the chassis frame moved to `origin`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Link {
    pub body: BodyHandle,
    pub origin: Vec3,
}

impl Link {
    pub fn insert(world: &mut RigidWorld, base: Base, rods: &[Rod]) -> Result<Self> {
        let (mass, origin, inertia) = rods_mass(rods)?;
        let pose = Transform::from_translation(origin);
        let body = add_body(world, base, pose, mass, inertia)?;
        Ok(Self { body, origin })
    }

    /// Link of a body that is already in place on the chassis.
    pub fn existing(world: &RigidWorld, base: Base, body: BodyHandle) -> Result<Self> {
        let at = world.scene.body_pose(body)?.position;
        Ok(Self {
            body,
            origin: base.pose.inverse_transform_point(at),
        })
    }

    /// Chassis-frame rest `point` in this body's frame.
    pub fn local(&self, point: Vec3) -> Vec3 {
        point - self.origin
    }
}

/// Body at `pose` in the chassis frame that starts moving with the chassis.
fn add_body(
    world: &mut RigidWorld,
    base: Base,
    pose: Transform,
    mass: Real,
    inertia: Mat3,
) -> Result<BodyHandle> {
    let scene = &mut world.scene;
    let pose = base.pose.compose(&pose);
    let mut velocity = scene.body_velocity(base.body)?;
    velocity.linear = scene.body_velocity_at_point(base.body, pose.position)?;
    let chassis = scene.body(base.body).ok_or_else(|| missing("body"))?;
    let params = BodyParams::new()
        .with_pose(pose)
        .with_world(chassis.params.world);
    scene.insert_body(BodyDesc {
        params,
        velocity,
        additional_mass: Some(MassProperties {
            mass,
            local_com: Vec3::ZERO,
            inertia,
        }),
        ..Default::default()
    })
}

/// Joint of `kind` from a parent to a child link between two chassis-frame rest points.
fn joint_desc(links: [&Link; 2], at: [Vec3; 2], kind: JointType, axis: Vec3) -> JointDesc {
    let [parent, child] = links;
    JointDesc {
        parent: Some(parent.body),
        child: child.body,
        kind,
        frame_parent: Transform::from_translation(parent.local(at[0])),
        frame_child: Transform::from_translation(child.local(at[1])),
        axis,
    }
}

/// Tree joint from the first link to the second.
pub(super) fn connect(
    scene: &mut RigidScene,
    links: [&Link; 2],
    at: Vec3,
    kind: JointType,
    axis: Vec3,
) -> Result<JointHandle> {
    scene.insert_joint(joint_desc(links, [at; 2], kind, axis))
}

/// Ball joint that closes a loop between two links.
pub(super) fn close_ball(
    scene: &mut RigidScene,
    links: [&Link; 2],
    at: Vec3,
) -> Result<JointHandle> {
    scene.insert_rigid_loop_joint(joint_desc(links, [at; 2], JointType::Ball, Vec3::X))
}

/// Massless rod of fixed length with a ball joint at each end.
pub(super) fn add_rod(
    scene: &mut RigidScene,
    links: [&Link; 2],
    ends: [Vec3; 2],
) -> Result<(JointHandle, Real)> {
    let length = ends[0].distance(ends[1]);
    let joint = scene.insert_joint(joint_desc(links, ends, JointType::Distance, Vec3::X))?;
    let limits = DistanceLimits {
        min: Some(length),
        max: Some(length),
    };
    scene.set_distance_limits(joint, limits)?;
    Ok((joint, length))
}

/// World positions of both anchors of a joint.
pub(super) fn anchors(scene: &RigidScene, joint: JointHandle) -> Result<[Vec3; 2]> {
    let desc = scene.joint(joint).ok_or_else(|| missing("joint"))?;
    let parent = match desc.parent {
        Some(body) => scene
            .body_pose(body)?
            .transform_point(desc.frame_parent.position),
        None => desc.frame_parent.position,
    };
    let child = scene
        .body_pose(desc.child)?
        .transform_point(desc.frame_child.position);
    Ok([parent, child])
}

/// Wheel on `upright` with its spin joint and collider.
pub(super) fn add_wheel(
    world: &mut RigidWorld,
    base: Base,
    upright: &Link,
    wheel: &WheelBody,
) -> Result<(BodyHandle, JointHandle, Option<ColliderHandle>)> {
    if !(wheel.radius > 0.0 && wheel.width > 0.0 && wheel.mass > 0.0) {
        return Err(Error::Build("a wheel needs a size and a mass".into()));
    }
    let rotation = wheel.rotation();
    let square = wheel.radius * wheel.radius;
    let across = wheel.mass * (0.35 * square + wheel.width * wheel.width / 12.0);
    let axial = 0.7 * wheel.mass * square;
    let body = add_body(
        world,
        base,
        Transform::new(wheel.centre, rotation),
        wheel.mass,
        Mat3::from_diagonal(Vec3::new(across, across, axial)),
    )?;
    let spin = world.scene.insert_joint(JointDesc {
        parent: Some(upright.body),
        child: body,
        kind: JointType::Revolute,
        frame_parent: Transform::new(upright.local(wheel.centre), rotation),
        frame_child: Transform::IDENTITY,
        axis: -Vec3::Z,
    })?;
    let Some(friction) = wheel.friction else {
        return Ok((body, spin, None));
    };
    let mut desc = ColliderDesc::new(ColliderGeometry::Cylinder {
        radius: wheel.radius,
        half_height: 0.5 * wheel.width,
    });
    desc.parent = Some(body);
    let turn = Quat::from_rotation_x(std::f64::consts::FRAC_PI_2);
    desc.pose = Transform::new(Vec3::ZERO, turn);
    desc.friction = friction;
    let tread = world.scene.insert_collider(desc)?;
    world.scene.set_body_pair_excluded(body, base.body, true)?;
    Ok((body, spin, Some(tread)))
}

/// Coil from a point on the body to a point on a link.
pub(super) fn add_spring(
    world: &mut RigidWorld,
    base: Base,
    link: &Link,
    ends: [Vec3; 2],
    coil: Coil,
) -> Result<SpringId> {
    let spec = SpringSpec {
        bodies: [Some(base.body), Some(link.body)],
        points: [ends[0], link.local(ends[1])],
        coil,
    };
    world.devices.springs.insert(&world.scene, spec)
}

/// Angle, rate and mean motor torque of a hinge in the joint tree.
pub(super) fn hinge(world: &RigidWorld, joint: JointHandle) -> Result<[Real; 3]> {
    let scene = &world.scene;
    let index = scene
        .joint_index(joint)
        .ok_or_else(|| missing("hinge"))?
        .index();
    let model = scene.model();
    let coordinate = model.joint_coord_offset.host()?[index] as usize;
    let dof = model.joint_dof_offset.host()?[index] as usize;
    let effort = world.solver.joint_efforts().get(dof);
    Ok([
        scene.state().joint_q.host()?[coordinate],
        scene.state().joint_qd.host()?[dof],
        effort.map_or(0.0, |e| e.drive),
    ])
}
