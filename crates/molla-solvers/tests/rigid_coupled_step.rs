//! `CoupledStep`: a world step solved under impulses on chosen bodies and
//! published as the step those impulses' forces give.

use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry};
use molla_solvers::rigid_world::RigidWorld;

const HALF: Vec3 = Vec3::new(0.06, 0.03, 0.06);
const DT: Real = 1.0 / 60.0;
const MASS: Real = 1.5;
const INERTIA: Real = 2e-3;

fn floor(world: &mut RigidWorld) {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(1.0, 0.05, 1.0),
    });
    desc.pose = Transform::from_translation(Vec3::new(0.0, -0.05, 0.0));
    world.scene.insert_collider(desc).unwrap();
}

fn crate_at(world: &mut RigidWorld, position: Vec3) -> BodyHandle {
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: molla_sim::BodyParams::new().with_pose(Transform::from_translation(position)),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(INERTIA)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: HALF });
    desc.parent = Some(body);
    world.scene.insert_collider(desc).unwrap();
    body
}

/// Crates on a rough floor: crate 0 sinks 0.1 mm into the floor, crate 1 sinks
/// 0.1 mm into crate 0 and crate 2, left out of the coupling, sits 0.1 mm
/// into crate 0's side. Crate 3 falls in the air beside them.
fn scene() -> (RigidWorld, Vec<BodyHandle>) {
    let mut world = RigidWorld::new().unwrap();
    floor(&mut world);
    let sink = 1e-4;
    let low = crate_at(&mut world, Vec3::new(0.0, HALF.y - sink, 0.0));
    let high = crate_at(&mut world, Vec3::new(0.0, 3.0 * HALF.y - 2.0 * sink, 0.0));
    crate_at(
        &mut world,
        Vec3::new(2.0 * HALF.x - sink, HALF.y - sink, 0.0),
    );
    let free = crate_at(&mut world, Vec3::new(0.6, 0.5, 0.0));
    (world, vec![low, high, free])
}

fn pushes() -> Vec<SpatialVector> {
    vec![
        SpatialVector::new(Vec3::new(0.02, 0.0, -0.01), Vec3::new(0.0, 1e-4, 0.0)),
        SpatialVector::new(Vec3::new(-0.01, 0.005, 0.0), Vec3::new(2e-5, 0.0, 0.0)),
        SpatialVector::new(Vec3::new(0.3, 0.1, -0.2), Vec3::new(1e-3, -2e-3, 5e-4)),
    ]
}

/// Every body's pose and twist.
fn snapshot(world: &RigidWorld) -> Vec<(Transform, SpatialVector)> {
    world
        .scene
        .bodies()
        .map(|(b, _)| {
            (
                world.scene.body_pose(b).unwrap(),
                world.scene.body_velocity(b).unwrap(),
            )
        })
        .collect()
}

fn with_forces(world: &mut RigidWorld, bodies: &[BodyHandle], impulses: &[SpatialVector]) {
    let slots: Vec<_> = bodies
        .iter()
        .map(|&b| world.scene.body_index(b).unwrap().index())
        .collect();
    world
        .step_with_forces(
            DT,
            |_, _| false,
            |_, _, _, wrenches| {
                for (&i, &p) in slots.iter().zip(impulses) {
                    wrenches[i] = wrenches[i] + p * (1.0 / DT);
                }
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn commit_without_impulses_is_a_step() {
    let (mut stepped, _) = scene();
    let (mut coupled, bodies) = scene();
    let rest = vec![SpatialVector::ZERO; bodies.len()];
    for frame in 0..30 {
        stepped.step(DT).unwrap();
        let mut step = coupled.begin_coupled_step(DT, &bodies).unwrap();
        step.solve(&pushes()).unwrap();
        step.solve(&rest).unwrap();
        step.commit().unwrap();
        assert_eq!(snapshot(&stepped), snapshot(&coupled), "frame {frame}");
    }
    assert_eq!(stepped.completed_steps(), coupled.completed_steps());
}

#[test]
fn commit_is_the_step_under_the_impulses_forces() {
    let (mut forced, _) = scene();
    let (mut coupled, bodies) = scene();
    for frame in 0..30 {
        with_forces(&mut forced, &bodies, &pushes());
        let mut step = coupled.begin_coupled_step(DT, &bodies).unwrap();
        step.solve(&vec![SpatialVector::ZERO; bodies.len()])
            .unwrap();
        let twists = step.solve(&pushes()).unwrap().to_vec();
        step.commit().unwrap();
        assert_eq!(snapshot(&forced), snapshot(&coupled), "frame {frame}");
        for (&b, twist) in bodies.iter().zip(twists) {
            assert_eq!(coupled.scene.body_velocity(b).unwrap(), twist);
        }
    }
}

#[test]
fn solving_leaves_the_world_and_repeats_exactly() {
    let (mut world, bodies) = scene();
    world.step(DT).unwrap();
    let before = snapshot(&world);
    let pairs = world.contact_pairs().len();
    let steps = world.completed_steps();
    let mut step = world.begin_coupled_step(DT, &bodies).unwrap();
    let first = step.solve(&pushes()).unwrap().to_vec();
    let rest = step
        .solve(&vec![SpatialVector::ZERO; bodies.len()])
        .unwrap()
        .to_vec();
    let again = step.solve(&pushes()).unwrap().to_vec();
    assert_eq!(first, again);
    assert_ne!(first, rest);
    drop(step);
    assert_eq!(snapshot(&world), before);
    assert_eq!(world.completed_steps(), steps);
    assert!(pairs > 0);
}

#[test]
fn a_free_body_takes_the_impulse_whole() {
    let (mut world, bodies) = scene();
    let free = bodies[2];
    let start = world.scene.body_velocity(free).unwrap();
    let gravity = world.scene.gravity();
    let push = pushes()[2];
    let mut step = world.begin_coupled_step(DT, &bodies).unwrap();
    let twist = step.solve(&pushes()).unwrap()[2];
    let linear = start.linear + gravity * DT + push.linear / MASS;
    let angular = start.angular + push.angular / INERTIA;
    assert!(
        (twist.linear - linear).length() < 1e-12,
        "{:?} vs {linear:?}",
        twist.linear
    );
    assert!(
        (twist.angular - angular).length() < 1e-12,
        "{:?} vs {angular:?}",
        twist.angular
    );
}

#[test]
fn solves_meet_static_coupled_and_uncoupled_bodies() {
    let (mut world, bodies) = scene();
    let all: Vec<_> = world.scene.bodies().map(|(b, _)| b).collect();
    let mut step = world.begin_coupled_step(DT, &bodies).unwrap();
    step.solve(&vec![SpatialVector::ZERO; bodies.len()])
        .unwrap();
    let pairs = step.contact_pairs();
    let meets = |a: Option<BodyHandle>, b: Option<BodyHandle>| {
        pairs
            .iter()
            .any(|p| p.bodies == [a, b] || p.bodies == [b, a])
    };
    assert!(
        meets(Some(all[0]), None),
        "crate 0 and the floor: {pairs:?}"
    );
    assert!(meets(Some(all[0]), Some(all[1])), "crates 0 and 1");
    assert!(meets(Some(all[0]), Some(all[2])), "crate 0 and uncoupled 2");
    assert!(pairs.iter().all(|p| p.points.iter().any(|c| c.acted)));
}

#[test]
fn begin_refuses_bodies_it_cannot_push() {
    let (mut world, bodies) = scene();
    let fixed = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            ..Default::default()
        })
        .unwrap();
    let message = |result: molla_core::Result<_>| match result {
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    };
    let twice = message(
        world
            .begin_coupled_step(DT, &[bodies[0], bodies[0]])
            .map(|_| ()),
    );
    assert!(twice.contains("listed twice"), "{twice}");
    let still = message(world.begin_coupled_step(DT, &[fixed]).map(|_| ()));
    assert!(still.contains("dynamic"), "{still}");
    let stop = message(world.begin_coupled_step(0.0, &bodies).map(|_| ()));
    assert!(stop.contains("dt"), "{stop}");
    let mut step = world.begin_coupled_step(DT, &bodies).unwrap();
    assert!(step.solve(&[SpatialVector::ZERO]).is_err());
}

#[test]
fn absurd_and_non_finite_asks_leave_no_trace() {
    let (mut stepped, _) = scene();
    let (mut coupled, bodies) = scene();
    let rest = vec![SpatialVector::ZERO; bodies.len()];
    for frame in 0..30 {
        stepped.step(DT).unwrap();
        let before = snapshot(&coupled);
        let mut step = coupled.begin_coupled_step(DT, &bodies).unwrap();
        let first = step.solve(&pushes()).unwrap().to_vec();
        let mut wild = pushes();
        wild[0] = SpatialVector::new(Vec3::new(1e12, -1e15, 3e12), Vec3::new(1e9, 0.0, -1e10));
        wild[1].angular = Vec3::splat(1e30);
        let outcome = step.solve(&wild).map(|t| t.to_vec());
        let mut broken = pushes();
        broken[2].linear.y = Real::NAN;
        let refused = step.solve(&broken).err().map(|e| e.to_string());
        assert!(
            refused
                .as_deref()
                .is_some_and(|e| e.contains("non-finite impulse")),
            "a non-finite ask: {refused:?}"
        );
        assert_eq!(step.solve(&pushes()).unwrap(), &first[..], "frame {frame}");
        if frame % 2 == 0 {
            drop(step);
            assert_eq!(snapshot(&coupled), before, "frame {frame}: {outcome:?}");
            coupled
                .begin_coupled_step(DT, &bodies)
                .unwrap()
                .commit()
                .unwrap();
        } else {
            step.solve(&rest).unwrap();
            step.commit().unwrap();
        }
        assert_eq!(snapshot(&stepped), snapshot(&coupled), "frame {frame}");
    }
}
