//! World momentum over one frictionless hit between a free ball and a free body with a hinged arm.

use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, ColliderMass, JointType, MassProperties};
use molla_solvers::{Integrator, rigid_world::RigidWorld};

const DT: f64 = 1.0 / 240.0;
const RADIUS: f64 = 0.05;
const ARM: f64 = 0.5;

/// A resting root of 2 kg with an arm of 1 kg that turns about Z or slides along Y
/// at `turn` (rad/s, or half as many m/s), and a ball of
/// 1 kg that flies at `speed` against the tip of the arm.
fn thrown(kind: JointType, speed: f64, turn: f64) -> (RigidWorld, [BodyHandle; 3]) {
    let mut world = RigidWorld::new().unwrap();
    let scene = &mut world.scene;
    scene.set_gravity(Vec3::ZERO).unwrap();
    let mut body = |at: Vec3, mass: f64, com: Vec3, inertia: Vec3, velocity: SpatialVector| {
        scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_position(at),
                velocity,
                additional_mass: Some(MassProperties {
                    mass,
                    local_com: com,
                    inertia: Mat3::from_diagonal(inertia),
                }),
                ..Default::default()
            })
            .unwrap()
    };
    let (axis, motion) = if kind == JointType::Revolute {
        let middle = Vec3::Y * 0.5 * ARM * turn;
        (Vec3::Z, SpatialVector::new(middle, Vec3::Z * turn))
    } else {
        (
            Vec3::Y,
            SpatialVector::new(Vec3::Y * ARM * turn, Vec3::ZERO),
        )
    };
    let hinge = Vec3::X * 0.2;
    let root = body(
        Vec3::ZERO,
        2.0,
        Vec3::ZERO,
        Vec3::new(0.3, 0.4, 0.5),
        SpatialVector::ZERO,
    );
    let arm = body(
        hinge,
        1.0,
        Vec3::X * 0.5 * ARM,
        Vec3::new(0.01, 0.03, 0.03),
        motion,
    );
    let tip = hinge + Vec3::X * ARM;
    let ball = body(
        tip + Vec3::Y * (2.0 * RADIUS + 0.05 * (speed + ARM * turn)),
        1.0,
        Vec3::ZERO,
        Vec3::splat(0.001),
        SpatialVector::new(Vec3::NEG_Y * speed, Vec3::ZERO),
    );
    scene
        .insert_joint(JointDesc {
            parent: Some(root),
            child: arm,
            kind,
            frame_parent: Transform::from_translation(hinge),
            frame_child: Transform::IDENTITY,
            axis,
        })
        .unwrap();
    for (parent, at) in [(arm, Vec3::X * ARM), (ball, Vec3::ZERO)] {
        let mut skin = ColliderDesc::new(ColliderGeometry::Ball { radius: RADIUS });
        skin.parent = Some(parent);
        skin.pose = Transform::from_translation(at);
        skin.mass = ColliderMass::Mass(0.0);
        skin.friction = 0.0;
        skin.restitution = 0.0;
        scene.insert_collider(skin).unwrap();
    }
    (world, [root, arm, ball])
}

/// Linear momentum and angular momentum about the origin.
fn momentum(world: &RigidWorld, bodies: impl IntoIterator<Item = BodyHandle>) -> (Vec3, Vec3) {
    let (mut linear, mut angular) = (Vec3::ZERO, Vec3::ZERO);
    for body in bodies {
        let mass = world.scene.body_mass_properties(body).unwrap();
        let velocity = world.scene.body_velocity(body).unwrap();
        let turn = Mat3::from_quat(world.scene.body_pose(body).unwrap().rotation);
        let push = velocity.linear * mass.mass;
        let centre = world.scene.body_world_com(body).unwrap();
        linear += push;
        angular += turn * mass.inertia * turn.transpose() * velocity.angular + centre.cross(push);
    }
    (linear, angular)
}

/// Largest change of the linear and the angular momentum over 0.2 s as shares
/// of those of the ball.
fn shift(kind: JointType, speed: f64, turn: f64) -> [f64; 2] {
    let (mut world, bodies) = thrown(kind, speed, turn);
    let start = momentum(&world, bodies);
    let scale = [speed, speed * (0.2 + ARM)];
    let before = world.scene.body_velocity(bodies[2]).unwrap().linear;
    let mut worst = [0.0_f64; 2];
    for _ in 0..(0.2 / DT).round() as usize {
        world.step(DT).unwrap();
        let now = momentum(&world, bodies);
        worst[0] = worst[0].max((now.0 - start.0).length() / scale[0]);
        worst[1] = worst[1].max((now.1 - start.1).length() / scale[1]);
    }
    let after = world.scene.body_velocity(bodies[2]).unwrap().linear;
    assert!(
        (after - before).length() > 0.1 * speed,
        "the ball missed the arm"
    );
    worst
}

fn kept(shift: [f64; 2]) {
    let [linear, angular] = shift;
    assert!(
        linear <= 1e-12 && angular <= 1e-12,
        "momentum changed by {linear:e} linear and {angular:e} angular of the ball's"
    );
}

#[test]
fn a_soft_touch_keeps_the_momentum() {
    kept(shift(JointType::Revolute, 0.05, 0.1));
    kept(shift(JointType::Prismatic, 0.05, 0.1));
}

#[test]
fn an_impact_on_a_sliding_arm_keeps_the_momentum() {
    kept(shift(JointType::Prismatic, 0.3, 0.8));
}

#[test]
fn an_impact_on_a_swinging_arm_keeps_the_momentum() {
    kept(shift(JointType::Revolute, 0.3, 0.8));
}

/// Spin of a frictionless ball after it hits the floor at 5 m/s down and 5 m/s across.
fn spin_off_the_floor(integrator: Integrator, substeps: usize, restitution: f64) -> f64 {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.solver.integrator = integrator;
    world.solver.substeps = substeps;
    let ball = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(Vec3::Y * (RADIUS + 5.0 * 0.0213)),
            velocity: SpatialVector::new(Vec3::new(5.0, -5.0, 0.0), Vec3::ZERO),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * 0.001,
            }),
            ..Default::default()
        })
        .unwrap();
    let floor = ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.1, 5.0),
    };
    for (parent, at, geometry) in [
        (
            Some(ball),
            Vec3::ZERO,
            ColliderGeometry::Ball { radius: RADIUS },
        ),
        (None, Vec3::NEG_Y * 0.1, floor),
    ] {
        let mut skin = ColliderDesc::new(geometry);
        skin.parent = parent;
        skin.pose = Transform::from_translation(at);
        skin.mass = ColliderMass::Mass(0.0);
        skin.friction = 0.0;
        skin.restitution = restitution;
        world.scene.insert_collider(skin).unwrap();
    }
    for _ in 0..12 {
        world.step(DT).unwrap();
    }
    let velocity = world.scene.body_velocity(ball).unwrap();
    assert!(velocity.linear.y > -0.5, "the ball missed the floor");
    velocity.angular.length()
}

#[test]
fn a_frictionless_ball_leaves_the_floor_without_spin() {
    for integrator in [Integrator::Euler, Integrator::ImplicitGyroscopic] {
        for substeps in [1, 8] {
            for restitution in [0.0, 0.5] {
                let spin = spin_off_the_floor(integrator, substeps, restitution);
                assert!(
                    spin < 1e-9,
                    "{integrator:?} {substeps} e={restitution}: {spin} rad/s"
                );
            }
        }
    }
}

#[test]
fn a_frictionless_ball_leaves_the_floor_without_spin_under_symplectic_euler() {
    for substeps in [1, 8] {
        for restitution in [0.0, 0.5] {
            let spin = spin_off_the_floor(Integrator::SymplecticEuler, substeps, restitution);
            assert!(spin < 1e-9, "{substeps} e={restitution}: {spin} rad/s");
        }
    }
}

#[cfg(feature = "gpu")]
fn on_gpu(engine: &std::sync::Arc<molla_compute::Engine>, cpu: &RigidWorld) -> RigidWorld {
    let mut world = RigidWorld::from_scene_gpu_with_contact_capacity(
        cpu.scene.fork().unwrap(),
        engine.clone(),
        molla_solvers::rigid_world::GpuContactCapacity {
            pairs: 8,
            contacts_per_island: 8,
        },
    )
    .unwrap();
    world.solver.substeps = cpu.solver.substeps;
    world
}

/// Two frictionless balls of 1 kg that graze each other at 5 m/s across and 5 m/s
/// down, the lower one free or at rest with `gap` to a floor.
#[cfg(feature = "gpu")]
fn grazing(substeps: usize, floor: Option<f64>) -> (RigidWorld, [BodyHandle; 2]) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.solver.substeps = substeps;
    let away = 5.0 * 0.0213;
    let bodies = [
        (Vec3::ZERO, Vec3::ZERO),
        (
            Vec3::new(-away, 2.0 * RADIUS + away, 0.0),
            Vec3::new(5.0, -5.0, 0.0),
        ),
    ]
    .map(|(at, velocity)| {
        world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_position(at),
                velocity: SpatialVector::new(velocity, Vec3::ZERO),
                additional_mass: Some(MassProperties {
                    mass: 1.0,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::IDENTITY * 0.001,
                }),
                ..Default::default()
            })
            .unwrap()
    });
    let ball = ColliderGeometry::Ball { radius: RADIUS };
    let slab = ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.1, 5.0),
    };
    let mut skins: Vec<_> = bodies
        .map(|body| (Some(body), Vec3::ZERO, ball.clone()))
        .into();
    if let Some(gap) = floor {
        skins.push((None, Vec3::NEG_Y * (RADIUS + 0.1 + gap), slab));
    }
    for (parent, at, geometry) in skins {
        let mut skin = ColliderDesc::new(geometry);
        skin.parent = parent;
        skin.pose = Transform::from_translation(at);
        skin.mass = ColliderMass::Mass(0.0);
        skin.friction = 0.0;
        skin.restitution = 0.0;
        world.scene.insert_collider(skin).unwrap();
    }
    (world, bodies)
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires real GPU"]
fn the_card_keeps_and_turns_the_momentum_as_the_cpu_does() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    let mut wrong = Vec::new();
    for floor in [None, Some(0.0), Some(1e-5)] {
        for substeps in [1, 8] {
            let (mut cpu, bodies) = grazing(substeps, floor);
            let mut gpu = on_gpu(&engine, &cpu);
            let start = {
                let velocity = cpu.scene.body_velocity(bodies[1]).unwrap().linear;
                let at = cpu.scene.body_world_com(bodies[1]).unwrap();
                at.cross(velocity)
            };
            for _ in 0..12 {
                cpu.step(DT).unwrap();
                gpu.step(DT).unwrap();
            }
            let mut end = Vec3::ZERO;
            for body in bodies {
                let [a, b] = [&cpu, &gpu].map(|w| w.scene.body_velocity(body).unwrap());
                let apart = (a.linear - b.linear).length();
                let spin = (a.angular - b.angular).length();
                if !(apart < 5e-5 && spin < 5e-4) {
                    wrong.push(format!(
                        "gap {floor:?}, {substeps} substeps: {a:?} on the cpu, {b:?} on the card"
                    ));
                }
                end += b.angular * 0.001 + gpu.scene.body_world_com(body).unwrap().cross(b.linear);
            }
            let lost = (end - start).length() / start.length();
            if floor.is_none() && !(lost < 1e-5) {
                wrong.push(format!("{substeps} substeps: lost {lost:e} on the card"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires real GPU"]
fn a_hit_on_an_arm_keeps_the_momentum_on_the_card() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    for kind in [JointType::Revolute, JointType::Prismatic] {
        let (cpu, bodies) = thrown(kind, 3.0, 3.0);
        let mut gpu = on_gpu(&engine, &cpu);
        let start = momentum(&gpu, bodies);
        for _ in 0..48 {
            gpu.step(DT).unwrap();
        }
        let end = momentum(&gpu, bodies);
        let linear = (end.0 - start.0).length() / 3.0;
        let angular = (end.1 - start.1).length() / (3.0 * (0.2 + ARM));
        assert!(
            linear < 1e-5 && angular < 1e-5,
            "{kind:?}: momentum changed by {linear:e} linear and {angular:e} angular"
        );
    }
}

/// A 2 kg root with a hinged arm of 0.7 kg whose tip touches a free 4 kg block below
/// it, all drifting across at 1 m/s, and a 0.3 kg ball that hits the tip off its
/// middle at 3 m/s down.
fn sandwiched(substeps: usize) -> (RigidWorld, [BodyHandle; 4]) {
    let mut world = RigidWorld::new().unwrap();
    world.solver.substeps = substeps;
    let scene = &mut world.scene;
    scene.set_gravity(Vec3::ZERO).unwrap();
    let hinge = Vec3::X * 0.2;
    let tip = hinge + Vec3::X * ARM;
    let half = Vec3::new(0.2, 0.1, 0.2);
    let drift = Vec3::X;
    let bodies = [
        (Vec3::ZERO, 2.0, Vec3::ZERO, Vec3::new(0.3, 0.4, 0.5), drift),
        (hinge, 0.7, Vec3::X * 0.3 * ARM, Vec3::splat(0.02), drift),
        (
            tip - Vec3::Y * (RADIUS + half.y),
            4.0,
            Vec3::ZERO,
            Vec3::splat(0.07),
            drift,
        ),
        (
            tip + Vec3::new(0.6 * RADIUS, 1.6 * RADIUS + 3.0 * 0.0213, 0.0),
            0.3,
            Vec3::ZERO,
            Vec3::splat(0.0003),
            drift - Vec3::Y * 3.0,
        ),
    ]
    .map(|(at, mass, com, inertia, velocity)| {
        scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_position(at),
                velocity: SpatialVector::new(velocity, Vec3::ZERO),
                additional_mass: Some(MassProperties {
                    mass,
                    local_com: com,
                    inertia: Mat3::from_diagonal(inertia),
                }),
                ..Default::default()
            })
            .unwrap()
    });
    let [root, arm, block, ball] = bodies;
    scene
        .insert_joint(JointDesc {
            parent: Some(root),
            child: arm,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(hinge),
            frame_child: Transform::IDENTITY,
            axis: Vec3::Z,
        })
        .unwrap();
    let round = ColliderGeometry::Ball { radius: RADIUS };
    let slab = ColliderGeometry::Cuboid { half_extents: half };
    for (parent, at, geometry) in [
        (arm, Vec3::X * ARM, round.clone()),
        (block, Vec3::ZERO, slab),
        (ball, Vec3::ZERO, round),
    ] {
        let mut skin = ColliderDesc::new(geometry);
        skin.parent = Some(parent);
        skin.pose = Transform::from_translation(at);
        skin.mass = ColliderMass::Mass(0.0);
        skin.friction = 0.0;
        skin.restitution = 0.0;
        scene.insert_collider(skin).unwrap();
    }
    (world, bodies)
}

/// Change of the linear and the angular momentum of the four bodies over 12 steps, as
/// shares of those of the ball.
fn sandwich_shift(world: &mut RigidWorld, bodies: [BodyHandle; 4]) -> [f64; 2] {
    let start = momentum(world, bodies);
    let before = world.scene.body_velocity(bodies[3]).unwrap().linear;
    for _ in 0..12 {
        world.step(DT).unwrap();
    }
    let after = world.scene.body_velocity(bodies[3]).unwrap().linear;
    assert!((after - before).length() > 0.3, "the ball missed the arm");
    let end = momentum(world, bodies);
    [
        (end.0 - start.0).length() / 0.9,
        (end.1 - start.1).length() / (0.9 * (0.2 + ARM)),
    ]
}

#[test]
fn a_drifting_arm_hit_against_a_third_body_keeps_the_momentum() {
    for substeps in [1, 8] {
        let (mut world, bodies) = sandwiched(substeps);
        kept(sandwich_shift(&mut world, bodies));
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires real GPU"]
fn a_drifting_arm_hit_against_a_third_body_keeps_the_momentum_on_the_card() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    let mut wrong = Vec::new();
    for substeps in [1, 8] {
        let (cpu, bodies) = sandwiched(substeps);
        let mut gpu = on_gpu(&engine, &cpu);
        let [linear, angular] = sandwich_shift(&mut gpu, bodies);
        println!("{substeps} substeps: momentum changed by {linear:e} and {angular:e}");
        if !(linear < 1e-5 && angular < 1e-5) {
            wrong.push((substeps, linear, angular));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires real GPU"]
fn a_hit_on_a_ball_that_touches_the_floor_turns_nothing_on_the_card() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    for substeps in [1, 8] {
        let (cpu, bodies) = grazing(substeps, Some(-1e-5));
        let mut world = on_gpu(&engine, &cpu);
        for _ in 0..12 {
            world.step(DT).unwrap();
        }
        let [low, high] = bodies.map(|b| world.scene.body_velocity(b).unwrap());
        assert!(high.linear.y > -4.0, "the balls missed each other");
        assert!(
            low.linear.y.abs() < 5e-5 && low.angular.length().max(high.angular.length()) < 5e-4,
            "{substeps} substeps: {low:?} below, {high:?} above"
        );
    }
}
