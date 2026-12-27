use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc, RigidScene,
};
use molla_sim::{
    BodyParams, ColliderMass, ContactMaterial, FrictionCoefficients, JointType, MassProperties,
};
use molla_solvers::rigid_world::RigidWorld;

const G: Real = 9.81;
const MU: Real = 0.1;
const SPEED: Real = 2.0;
const HEIGHT: Real = 0.5;
const RADIUS: Real = 0.1;
const CARRIAGE: Real = 2.0;
const ARM: Real = 1.0;
const FLAP: Real = 0.5;

pub fn body(scene: &mut RigidScene, position: Vec3, mass: Real) -> BodyHandle {
    scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(position),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * (0.1 * mass),
            }),
            ..Default::default()
        })
        .unwrap()
}

pub fn collider(parent: Option<BodyHandle>, geometry: ColliderGeometry, at: Vec3) -> ColliderDesc {
    let mut collider = ColliderDesc::new(geometry);
    collider.parent = parent;
    collider.mass = ColliderMass::Mass(0.0);
    collider.pose = Transform::from_translation(at);
    collider.contact_material = ContactMaterial {
        friction: Some(FrictionCoefficients {
            mu_static: MU,
            mu_dynamic: MU,
        }),
        ..Default::default()
    };
    collider
}

pub fn ground(scene: &mut RigidScene) {
    scene.set_gravity(-Vec3::Y * G).unwrap();
    let slab = ColliderGeometry::Cuboid {
        half_extents: Vec3::new(20.0, 0.5, 20.0),
    };
    scene
        .insert_collider(collider(None, slab, -0.5 * Vec3::Y))
        .unwrap();
}

/// A carriage on a level rail that pushes a hinged arm ahead of it. The ball at the arm's end
/// drags on the ground, and its friction presses it down harder.
pub struct DragArm {
    pub scene: RigidScene,
    carriage: BodyHandle,
    arm: BodyHandle,
    moved: Real,
}

impl DragArm {
    /// With `stopped`, a flap on the carriage rests on the stop of its hinge.
    pub fn new(stopped: bool) -> Self {
        let mut scene = RigidScene::new().unwrap();
        ground(&mut scene);
        let at = Vec3::Y * HEIGHT;
        let carriage = body(&mut scene, at, CARRIAGE);
        let reach = Vec3::new(0.5, RADIUS - HEIGHT, 0.0);
        let arm = body(&mut scene, at + reach, ARM);
        let ball = ColliderGeometry::Ball { radius: RADIUS };
        scene
            .insert_collider(collider(Some(arm), ball, Vec3::ZERO))
            .unwrap();
        let mut join = |parent, child, kind, axis, from: Vec3, to: Vec3| {
            let frame_parent = Transform::from_translation(from);
            let frame_child = Transform::from_translation(to);
            let desc = JointDesc {
                parent,
                child,
                kind,
                axis,
                frame_parent,
                frame_child,
            };
            scene.insert_joint(desc).unwrap()
        };
        join(
            None,
            carriage,
            JointType::Prismatic,
            Vec3::X,
            at,
            Vec3::ZERO,
        );
        let hinge = JointType::Revolute;
        join(Some(carriage), arm, hinge, Vec3::Z, Vec3::ZERO, -reach);
        let mut bodies = vec![carriage, arm];
        let mut moved = CARRIAGE + ARM;
        if stopped {
            let ahead = Vec3::X * 0.2;
            let flap = body(&mut scene, at + ahead, FLAP);
            let desc = JointDesc {
                parent: Some(carriage),
                child: flap,
                kind: hinge,
                axis: Vec3::Z,
                frame_parent: Transform::IDENTITY,
                frame_child: Transform::from_translation(-ahead),
            };
            let stop = scene.insert_joint(desc).unwrap();
            scene
                .set_joint_limits(stop, JointAxis::AngX, Some([0.0, 1.0]))
                .unwrap();
            bodies.push(flap);
            moved += FLAP;
        }
        for body in bodies {
            scene
                .set_body_velocity(body, SpatialVector::new(Vec3::X * SPEED, Vec3::ZERO))
                .unwrap();
        }
        Self {
            scene,
            carriage,
            arm,
            moved,
        }
    }

    /// Relative error of the braking in the last of `steps` steps of `dt`, against the balance
    /// of the arm about its hinge where the world holds it. At a contact `a` ahead of the hinge
    /// and `d` below it, with the arm's centre `c` below it, the ground pushes with
    /// `N = m g a / (a - mu d + mu m c / total)` and brakes with `mu N / total`.
    pub fn braking_error(&self, world: &mut RigidWorld, steps: usize, dt: Real) -> Real {
        let speed = |world: &RigidWorld| world.scene.body_velocity(self.carriage).unwrap().linear.x;
        let mut before = speed(world);
        for step in 1..=steps {
            before = speed(world);
            world.step(dt).unwrap();
            if step == 5 {
                eprintln!(
                    "braking after 5 steps {} m/s²",
                    (before - speed(world)) / dt
                );
            }
        }
        let braking = (before - speed(world)) / dt;
        let hinge = world.scene.body_pose(self.carriage).unwrap().position;
        let arm = world.scene.body_pose(self.arm).unwrap().position - hinge;
        let pairs = world.contact_pairs();
        assert_eq!(pairs.len(), 1);
        let contact = pairs[0].points.last().unwrap();
        let depth = hinge.y - contact.point.y;
        let share = ARM / self.moved;
        let normal = ARM * G * arm.x / (arm.x - MU * depth - MU * share * arm.y);
        let expected = MU * normal / self.moved;
        eprintln!("braking {braking} m/s², expected {expected}, normal force {normal} N");
        (braking / expected - 1.0).abs()
    }
}
