//! A foot standing on springs that still closes slowly at one end, judged by a hand solution of
//! the step: the touch is a resting one, so its springs carry the foot and no impact stops it.

use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc, JointHandle, RigidScene,
};
use molla_sim::{
    BodyParams, ColliderMass, ContactMaterial, FrictionCoefficients, JointType, MassProperties,
};
use molla_solvers::rigid_world::RigidWorld;

const DT: Real = 2.165e-3;
const GRAVITY: Real = 9.81;
const FOOT: Real = 1.15;
const UPPER: Real = 74.3;
/// Inertia of the foot about the ankle and of the upper body about its centre (kg m²).
const INERTIA: [Real; 2] = [0.0046, 2.4];
/// Centre of the upper body from the ankle.
const CENTRE: [Real; 2] = [-0.15, 0.78];
/// Ankle above the unloaded springs.
const HEIGHT: Real = 0.1;
const HEEL: Real = -0.053;
const TOE: Real = 0.169;
const STIFFNESS: [Real; 2] = [4.10e5, 1.67e4];
const DAMPING: [Real; 2] = [338.0, 34.0];
/// Ankle speed, spin of the foot and spin of the upper body.
const START: [Real; 4] = [-0.048, 0.003, -0.058, 0.286];
const RADIUS: Real = 0.02;

fn sink() -> Real {
    (FOOT + UPPER) * GRAVITY / (STIFFNESS[0] + STIFFNESS[1])
}

fn scene(start: [Real; 4]) -> (RigidScene, [BodyHandle; 2]) {
    let (scene, bodies, _) = linked(start, false);
    (scene, bodies)
}

/// The foot carries the upper body, or `hanging` is the last link below it.
fn linked(start: [Real; 4], hanging: bool) -> (RigidScene, [BodyHandle; 2], JointHandle) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(-Vec3::Y * GRAVITY).unwrap();
    let material = |stiffness, damping| ContactMaterial {
        stiffness,
        damping,
        friction: Some(FrictionCoefficients::uniform(0.0)),
        ..Default::default()
    };
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.5, 5.0),
    });
    ground.pose = Transform::from_translation(-0.5 * Vec3::Y);
    ground.contact_material = material(1e-3, 1e-3);
    scene.insert_collider(ground).unwrap();
    let ankle = Vec3::Y * (HEIGHT - sink());
    let centre = Vec3::new(CENTRE[0], CENTRE[1], 0.0);
    let [x, y, foot_spin, upper_spin] = start;
    let base = Vec3::new(x, y, 0.0);
    let mut body = |mass: Real, inertia: Real, at: Vec3, spin: Real| {
        scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_position(ankle + at),
                velocity: SpatialVector::new(base + (Vec3::Z * spin).cross(at), Vec3::Z * spin),
                additional_mass: Some(MassProperties {
                    mass,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::IDENTITY * inertia,
                }),
                ..Default::default()
            })
            .unwrap()
    };
    let foot = body(FOOT, INERTIA[0], Vec3::ZERO, foot_spin);
    let upper = body(UPPER, INERTIA[1], centre, upper_spin);
    for (end, x) in [HEEL, TOE].into_iter().enumerate() {
        for side in [-0.05, 0.05] {
            let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: RADIUS });
            ball.parent = Some(foot);
            ball.mass = ColliderMass::Mass(0.0);
            ball.pose = Transform::from_translation(Vec3::new(x, RADIUS - HEIGHT, side));
            // A pair takes the mean of both materials, and two balls share one end.
            ball.contact_material = material(STIFFNESS[end] - 1e-3, DAMPING[end] - 1e-3);
            scene.insert_collider(ball).unwrap();
        }
    }
    let mut ends = [
        (foot, Transform::IDENTITY),
        (upper, Transform::from_translation(-centre)),
    ];
    if hanging {
        ends.reverse();
    }
    let joint = scene
        .insert_joint(JointDesc {
            parent: Some(ends[0].0),
            child: ends[1].0,
            kind: JointType::Revolute,
            axis: Vec3::Z,
            frame_parent: ends[0].1,
            frame_child: ends[1].1,
        })
        .unwrap();
    (scene, [foot, upper], joint)
}

/// Impulses of heel and toe and the spins of foot and upper body after one implicit step with
/// both springs loaded: momentum of the ankle's plane motion and the two spins.
fn by_hand() -> [Real; 4] {
    let [cx, cy] = CENTRE;
    let mass = FOOT + UPPER;
    let inertia = [
        [mass, 0.0, 0.0, -UPPER * cy],
        [0.0, mass, 0.0, UPPER * cx],
        [0.0, 0.0, INERTIA[0], 0.0],
        [
            -UPPER * cy,
            UPPER * cx,
            0.0,
            INERTIA[1] + UPPER * (cx * cx + cy * cy),
        ],
    ];
    let swing = DT * UPPER * START[3] * START[3];
    let loads = [
        swing * cx,
        swing * cy - DT * mass * GRAVITY,
        0.0,
        -DT * UPPER * GRAVITY * cx,
    ];
    let (mut a, mut b) = (inertia, [0.0; 4]);
    for i in 0..4 {
        b[i] = loads[i] + (0..4).map(|k| inertia[i][k] * START[k]).sum::<Real>();
    }
    let ends = [[0.0, 1.0, HEEL, 0.0], [0.0, 1.0, TOE, 0.0]];
    for (end, row) in ends.iter().enumerate() {
        let gain = DT * (DAMPING[end] + DT * STIFFNESS[end]);
        for i in 0..4 {
            b[i] += row[i] * DT * STIFFNESS[end] * sink();
            for k in 0..4 {
                a[i][k] += gain * row[i] * row[k];
            }
        }
    }
    // The matrix is symmetric and positive, so it is eliminated in order.
    for p in 0..4 {
        for i in p + 1..4 {
            let part = a[i][p] / a[p][p];
            for k in p..4 {
                a[i][k] -= part * a[p][k];
            }
            b[i] -= part * b[p];
        }
    }
    let mut speed = [0.0; 4];
    for i in (0..4).rev() {
        let rest: Real = (i + 1..4).map(|k| a[i][k] * speed[k]).sum();
        speed[i] = (b[i] - rest) / a[i][i];
    }
    let impulse = |end: usize| {
        let closing = (0..4).map(|k| ends[end][k] * speed[k]).sum::<Real>();
        DT * (STIFFNESS[end] * (sink() - DT * closing) - DAMPING[end] * closing)
    };
    [impulse(0), impulse(1), speed[2], speed[3]]
}

fn check(mut world: RigidWorld, bodies: [BodyHandle; 2], tolerance: Real) {
    let wanted = by_hand();
    let closing = START[1] + TOE * START[2];
    assert!(closing < -1e-3 && wanted[0] > 0.0 && wanted[1] > 0.0);
    world.solver.substeps = 1;
    world.step(DT).unwrap();
    let mut found = [0.0; 4];
    for point in world.contact_pairs().iter().flat_map(|pair| &pair.points) {
        found[usize::from(point.point.x > 0.0)] += point.normal_impulse;
    }
    for (spin, body) in found[2..].iter_mut().zip(bodies) {
        *spin = world.scene.body_velocity(body).unwrap().angular.z;
    }
    for (name, (found, wanted)) in ["heel", "toe", "foot spin", "upper spin"]
        .into_iter()
        .zip(found.into_iter().zip(wanted))
    {
        eprintln!("{name}: {found:.6}, by hand {wanted:.6}");
        assert!(
            (found - wanted).abs() <= tolerance * wanted.abs(),
            "{name}: {found}, by hand {wanted}"
        );
    }
}

/// The toe strikes at 0.4 m/s while the heel already rests on its springs. Without friction only
/// the contacts turn the foot about its ankle, so what they report must explain its change of spin.
fn strike(mut world: RigidWorld, foot: BodyHandle) {
    world.solver.substeps = 1;
    world.step(DT).unwrap();
    let spin = world.scene.body_velocity(foot).unwrap().angular.z;
    let given = INERTIA[0] * (spin - STRIKE[2]);
    let (mut told, mut size) = (0.0, 0.0);
    for point in world.contact_pairs().iter().flat_map(|pair| &pair.points) {
        let arm = if point.point.x > 0.0 { TOE } else { HEEL };
        told += arm * point.normal_impulse;
        size += arm.abs() * point.normal_impulse;
    }
    eprintln!("told {told:.6}, given {given:.6}, all contacts {size:.6}");
    assert!(
        size > 0.0 && (told - given).abs() <= 1e-3 * size,
        "told {told}, given {given}"
    );
}

const STRIKE: [Real; 4] = [-0.048, 0.003, -2.4, 0.286];

/// The striking foot as the last link: only gravity and the ankle act on the upper body, so its
/// change of momentum gives the force the ankle has to report.
fn ankle(mut world: RigidWorld, upper: BodyHandle, joint: JointHandle) {
    world.solver.substeps = 1;
    world.set_reaction_readout(true).unwrap();
    let before = world.scene.body_velocity(upper).unwrap().linear.y;
    world.step(DT).unwrap();
    let after = world.scene.body_velocity(upper).unwrap().linear.y;
    let given = UPPER * (after - before + DT * GRAVITY);
    let told = -DT * world.joint_reaction(joint).unwrap().child.linear.y;
    eprintln!("ankle told {told:.6}, given {given:.6}");
    assert!(
        given > 0.0 && (told - given).abs() <= 0.02 * given,
        "ankle told {told}, given {given}"
    );
}

#[test]
fn the_ankle_of_a_striking_foot_reports_what_it_carried() {
    let (scene, bodies, joint) = linked(STRIKE, true);
    ankle(RigidWorld::from_scene(scene).unwrap(), bodies[1], joint);
}

#[test]
fn contacts_of_a_striking_foot_report_what_they_gave() {
    let (scene, bodies) = scene(STRIKE);
    strike(RigidWorld::from_scene(scene).unwrap(), bodies[0]);
}

#[test]
fn a_slowly_closing_foot_is_carried_by_its_springs() {
    let (scene, bodies) = scene(START);
    check(RigidWorld::from_scene(scene).unwrap(), bodies, 1e-3);
}

#[cfg(feature = "gpu")]
#[path = "support/hardware_engine.rs"]
mod hardware_engine;

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires GPU"]
fn a_slowly_closing_foot_is_carried_by_its_springs_on_the_gpu() {
    let (scene, bodies) = scene(START);
    let world = RigidWorld::from_scene_gpu(scene, hardware_engine::engine()).unwrap();
    check(world, bodies, 1e-3);
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires GPU"]
fn contacts_of_a_striking_foot_report_what_they_gave_on_the_gpu() {
    let (scene, bodies) = scene(STRIKE);
    let world = RigidWorld::from_scene_gpu(scene, hardware_engine::engine()).unwrap();
    strike(world, bodies[0]);
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires GPU"]
fn the_ankle_of_a_striking_foot_reports_what_it_carried_on_the_gpu() {
    let (scene, bodies, joint) = linked(STRIKE, true);
    let world = RigidWorld::from_scene_gpu(scene, hardware_engine::engine()).unwrap();
    ankle(world, bodies[1], joint);
}
