//! Contacts of articulations whose substeps are refined, and the substeps that are.

use molla_core::BodyId;
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, Quat, SpatialInertia, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, ColliderHandle, JointDesc, JointHandle,
};
use molla_sim::{BodyParams, Contacts, JointType, MassProperties, ModelBuilder};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, RefineStats, Solver};

const G: f64 = 9.81;
const LINK: f64 = 0.25;
const TORQUE: f64 = 60.0;

fn world_with_floor() -> (RigidWorld, ColliderHandle) {
    let mut world = RigidWorld::new().unwrap();
    let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.5, 5.0),
    });
    floor.pose.position = Vec3::Y * -0.5;
    floor.friction = 1.0;
    let floor = world.scene.insert_collider(floor).unwrap();
    world.solver.substeps = 1;
    (world, floor)
}

fn body(world: &mut RigidWorld, at: Vec3, turn: f64, mass: f64, inertia: Vec3) -> BodyHandle {
    let pose = Transform::new(at, Quat::from_rotation_z(turn));
    let desc = BodyDesc {
        params: BodyParams::new().with_pose(pose),
        additional_mass: Some(MassProperties {
            mass,
            local_com: Vec3::ZERO,
            inertia: Mat3::from_diagonal(inertia),
        }),
        ..Default::default()
    };
    world.scene.insert_body(desc).unwrap()
}

fn foot(world: &mut RigidWorld, body: BodyHandle, at: Vec3, radius: f64) {
    let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius });
    ball.parent = Some(body);
    ball.friction = 1.0;
    ball.pose.position = at;
    world.scene.insert_collider(ball).unwrap();
}

fn join(
    world: &mut RigidWorld,
    parent: Option<BodyHandle>,
    child: BodyHandle,
    at: Vec3,
    kind: JointType,
    axis: Vec3,
) -> JointHandle {
    let anchor = Transform::from_translation(at);
    let frame = |body: Option<BodyHandle>| {
        body.map_or(anchor, |body| {
            let pose = world.scene.body_pose(body).unwrap();
            pose.inverse().compose(&anchor)
        })
    };
    let desc = JointDesc {
        parent,
        child,
        kind,
        axis,
        frame_parent: frame(parent),
        frame_child: frame(Some(child)),
    };
    world.scene.insert_joint(desc).unwrap()
}

/// Two links on the floor under a constant knee torque, hinged to the world or, with a
/// `trunk`, to that mass on a vertical slide.
struct Leg {
    world: RigidWorld,
    floor: ColliderHandle,
    trunk: Option<BodyHandle>,
    links: [BodyHandle; 2],
}

fn leg(trunk: Option<f64>, link: f64) -> Leg {
    let (mut world, floor) = world_with_floor();
    let (bend, radius) = (1.0_f64, 0.02);
    let hip = Vec3::Y * (2.0 * LINK * bend.cos() + radius);
    let knee = hip + Vec3::new(bend.sin(), -bend.cos(), 0.0) * LINK;
    let toe = Vec3::Y * radius;
    let across = link * LINK * LINK / 12.0;
    let rod = Vec3::new(across, 0.05 * across, across);
    let trunk = trunk.map(|mass| {
        let trunk = body(&mut world, hip, 0.0, mass, Vec3::splat(0.1));
        join(&mut world, None, trunk, hip, JointType::Prismatic, Vec3::Y);
        trunk
    });
    let thigh = body(&mut world, (hip + knee) * 0.5, bend, link, rod);
    let shank = body(&mut world, (knee + toe) * 0.5, -bend, link, rod);
    foot(&mut world, shank, Vec3::Y * (-0.5 * LINK), radius);
    let turning = JointType::Revolute;
    join(&mut world, trunk, thigh, hip, turning, Vec3::Z);
    let joint = join(&mut world, Some(thigh), shank, knee, turning, Vec3::Z);
    world
        .scene
        .set_joint_feedforward(joint, JointAxis::AngX, TORQUE)
        .unwrap();
    Leg {
        world,
        floor,
        trunk,
        links: [thigh, shank],
    }
}

impl Leg {
    fn knee(&self) -> f64 {
        let [thigh, shank] = self.links.map(|link| {
            let x = self.world.scene.body_pose(link).unwrap().rotation * Vec3::X;
            x.y.atan2(x.x)
        });
        shank - thigh
    }

    fn energy(&self) -> f64 {
        let scene = &self.world.scene;
        self.links
            .into_iter()
            .chain(self.trunk)
            .map(|link| {
                let mass = scene.body_mass_properties(link).unwrap();
                let velocity = scene.body_velocity(link).unwrap();
                let pose = scene.body_pose(link).unwrap();
                let spin = pose.rotation.inverse() * velocity.angular;
                let moving = mass.mass * velocity.linear.length_squared();
                0.5 * (moving + spin.dot(mass.inertia * spin)) + mass.mass * G * pose.position.y
            })
            .sum()
    }

    /// Steps until the knee passes `end`, and returns by how much the torque's work exceeds
    /// the energy gained, relative to it.
    fn push(&mut self, h: f64, end: f64) -> f64 {
        let (start, from) = (self.energy(), self.knee());
        while self.knee() < end {
            self.world.step(h).unwrap();
        }
        TORQUE * (self.knee() - from) / (self.energy() - start) - 1.0
    }
}

#[test]
fn a_pressing_leg_keeps_its_knee_angle() {
    for halvings in 0..3 {
        let hz = 1920.0 * f64::powi(2.0, halvings);
        let mut leg = leg(None, 0.1);
        let mut angles = Vec::new();
        for _ in 0..2 {
            for _ in 0..(0.5 * hz) as usize {
                leg.world.step(1.0 / hz).unwrap();
            }
            angles.push(leg.knee());
        }
        println!("{hz} Hz: knee at {angles:?} rad");
        assert!((angles[1] - angles[0]).abs() < 1e-9, "{hz} Hz: {angles:?}");
    }
}

#[test]
fn a_pushing_leg_turns_its_work_into_energy() {
    for halvings in 0..3 {
        let hz = 1920.0 * f64::powi(2.0, halvings);
        let off = [true, false].map(|refined| {
            let mut leg = leg(Some(10.0), 0.1);
            if !refined {
                leg.world.solver.refine_above = None;
            }
            leg.push(1.0 / hz, -0.8)
        });
        println!("{hz} Hz: work off by {off:?}");
        assert!((off[0] - off[1]).abs() < 0.003, "{hz} Hz: {off:?}");
        assert!(off[0].abs() < 0.04, "{hz} Hz: {off:?}");
    }
}

#[test]
fn a_released_leg_gains_the_torques_work_from_the_first_substep() {
    for halvings in 0..3 {
        let hz = 1920.0 * f64::powi(2.0, halvings);
        let mut leg = leg(None, 1.0);
        for _ in 0..(0.25 * hz) as usize {
            leg.world.step(1.0 / hz).unwrap();
        }
        leg.world.scene.remove_collider(leg.floor).unwrap();
        let (start, from) = (leg.energy(), leg.knee());
        for _ in 0..19 << halvings {
            leg.world.step(1.0 / hz).unwrap();
        }
        let off = TORQUE * (leg.knee() - from) / (leg.energy() - start) - 1.0;
        println!("{hz} Hz: work after the release off by {off:.3e}");
        assert!(off.abs() < 1e-4, "{hz} Hz: {off}");
    }
}

/// Coordinates and rates of two links that swing level over the ground under a knee torque,
/// their tip 5 mm above it, and the most contacts listed at once with a tip of this `gap`.
fn hovering_arm(gap: f64) -> (Vec<f64>, RefineStats, i32) {
    let (radius, hz) = (0.02, 1920.0);
    let mut b = ModelBuilder::new();
    b.begin_articulation();
    let across = LINK * LINK / 12.0;
    let links = [0.5, 1.5].map(|along| {
        let at = Vec3::new(along * LINK, radius + 0.005, 0.0);
        let inertia = Mat3::from_diagonal(Vec3::new(0.05 * across, across, across));
        b.add_body(
            BodyParams::new()
                .with_position(at)
                .with_spatial_inertia(SpatialInertia {
                    mass: 1.0,
                    com: Vec3::ZERO,
                    inertia,
                }),
        )
    });
    let near = Transform::from_translation(Vec3::X * (-0.5 * LINK));
    let far = Transform::from_translation(Vec3::X * (0.5 * LINK));
    let hip = Transform::from_translation(Vec3::Y * (radius + 0.005));
    b.add_joint_revolute(BodyId::NONE, links[0], hip, near, Vec3::Y)
        .unwrap();
    b.add_joint_revolute(links[0], links[1], far, near, Vec3::Y)
        .unwrap();
    let tip = b.add_shape_sphere(links[1], radius, far).unwrap();
    b.set_shape_gap(tip, gap).unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut control = model.control();
    control.joint_force.host_mut().unwrap()[1] = TORQUE;
    let (mut now, mut next) = (model.state().unwrap(), model.state().unwrap());
    let (mut pipeline, mut contacts) = (CollisionPipeline::new(), Contacts::with_capacity(8));
    let mut solver = FeatherstoneSolver::new_cpu().with_refine_above(Some(20.0));
    let mut listed = 0;
    for _ in 0..96 {
        pipeline.collide(&model, &now, &mut contacts).unwrap();
        listed = listed.max(contacts.count as i32);
        solver
            .step(&model, &now, &control, &contacts, 1.0 / hz, &mut next)
            .unwrap();
        std::mem::swap(&mut now, &mut next);
    }
    let mut end = now.joint_q.host().unwrap().to_vec();
    end.extend(now.joint_qd.host().unwrap());
    (end, solver.refine_stats(), listed)
}

#[test]
fn a_listed_contact_without_load_changes_nothing() {
    let (free, stats, none) = hovering_arm(0.0);
    let (near, _, listed) = hovering_arm(0.01);
    println!("free {free:?}, near {near:?}, {stats:?}");
    assert_eq!((none, listed), (0, 1));
    assert!(stats.refined > 0, "{stats:?}");
    assert_eq!(free, near);
}
