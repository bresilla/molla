//! A rigid world goes on from its saved state as if it had never stopped, and a group that slept
//! until it was touched does what one that stayed awake does.

use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry, JointDesc, JointHandle,
};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::devices::{BumpRubber, Coil, SpringId, SpringSpec};
use molla_solvers::rigid_world::{RigidWorld, SleepSettings};

const DT: Real = 1.0 / 300.0;

fn body(world: &mut RigidWorld, pose: Transform, mass: Real, half: Vec3) -> BodyHandle {
    let s = half * half;
    let inertia = Vec3::new(s.y + s.z, s.x + s.z, s.x + s.y) * (mass / 3.0);
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.parent = Some(body);
    desc.friction = 0.5;
    world.scene.insert_collider(desc).unwrap();
    body
}

fn world(sleep: bool) -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    world.solver.substeps = 2;
    let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.1, 5.0),
    });
    floor.pose = Transform::from_translation(Vec3::new(0.0, -0.1, 0.0));
    floor.friction = 0.6;
    world.scene.insert_collider(floor).unwrap();
    if sleep {
        world
            .set_sleep_settings(Some(SleepSettings {
                linear_speed: 0.01,
                angular_speed: 0.05,
                quiet_time: 0.2,
            }))
            .unwrap();
    }
    world
}

/// Boxes that fall on each other, and a swinging bar that hits them.
fn heap(sleep: bool) -> (RigidWorld, Vec<BodyHandle>) {
    let mut world = world(sleep);
    let mut bodies: Vec<_> = (0..4)
        .map(|i| {
            let i = Real::from(i);
            let turn = Quat::from_rotation_y(0.3 * i) * Quat::from_rotation_x(0.1 * i);
            let at = Vec3::new(0.02 * i, 0.08 + 0.17 * i, 0.01 * i);
            body(
                &mut world,
                Transform::new(at, turn),
                0.5,
                Vec3::new(0.08, 0.05, 0.06),
            )
        })
        .collect();
    let half = Vec3::new(0.02, 0.3, 0.02);
    let hinge = Vec3::new(-0.45, 0.75, 0.0);
    let turn = Quat::from_rotation_z(-1.2);
    let pose = Transform::new(hinge - turn * (Vec3::Y * half.y), turn);
    let bar = body(&mut world, pose, 0.8, half);
    world
        .scene
        .insert_joint(JointDesc {
            parent: None,
            child: bar,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(hinge),
            frame_child: Transform::new(Vec3::Y * half.y, turn.inverse()),
            axis: Vec3::Z,
        })
        .unwrap();
    bodies.push(bar);
    (world, bodies)
}

fn bits(world: &RigidWorld, bodies: &[BodyHandle]) -> Vec<u64> {
    let mut out = Vec::new();
    for &body in bodies {
        let pose = world.scene.body_pose(body).unwrap();
        let twist = world.scene.body_velocity(body).unwrap();
        out.extend(pose.position.to_array().map(f64::to_bits));
        out.extend(pose.rotation.to_array().map(f64::to_bits));
        out.extend(twist.linear.to_array().map(f64::to_bits));
        out.extend(twist.angular.to_array().map(f64::to_bits));
    }
    out
}

/// A box that bounces on a spring with a damper and stops, over a floor.
fn bouncing() -> (RigidWorld, BodyHandle, SpringId) {
    let mut world = world(false);
    let at = Transform::from_translation(Vec3::Y * 0.6);
    let body = body(&mut world, at, 2.0, Vec3::splat(0.05));
    let coil = Coil {
        rate: 300.0,
        free_length: 0.4,
        bump: 2.0,
        rebound: 5.0,
        lengths: [0.2, 0.42],
        stop_rate: 5000.0,
        stop_damping: 20.0,
    };
    let spec = SpringSpec {
        bodies: [None, Some(body)],
        points: [Vec3::new(0.05, 0.1, 0.0), Vec3::ZERO],
        coil,
    };
    let scene = &world.scene;
    let spring = world.devices.springs.insert(scene, spec).unwrap();
    (world, body, spring)
}

#[test]
fn springs_keep_their_forces_and_lost_energy() {
    let (mut whole, body, spring) = bouncing();
    for _ in 0..90 {
        whole.step(DT).unwrap();
    }
    let (mut again, ..) = bouncing();
    again.restore(&whole.save().unwrap()).unwrap();
    let reading = |w: &RigidWorld| w.devices.springs.reading(spring).unwrap();
    assert!(reading(&whole).damper_loss > 0.0);
    assert_eq!(reading(&whole), reading(&again));
    for _ in 0..60 {
        whole.step(DT).unwrap();
        again.step(DT).unwrap();
    }
    assert_eq!(reading(&whole), reading(&again));
    assert_eq!(bits(&whole, &[body]), bits(&again, &[body]));
}

/// A box that lands on a bump rubber goes on bit for bit from every state on the way, and a
/// world without the same rubber refuses the state.
#[test]
fn springs_keep_their_bump_rubbers() {
    let rubber = BumpRubber::through(0.1, [[0.3, 40.0], [0.7, 400.0]]).unwrap();
    let build = |rubber| {
        let (mut world, body, spring) = bouncing();
        world.devices.springs.set_rubber(spring, rubber).unwrap();
        (world, body, spring)
    };
    let (mut whole, body, spring) = build(Some(rubber));
    let reading = |w: &RigidWorld| w.devices.springs.reading(spring).unwrap();
    let mut run = Vec::new();
    for _ in 0..240 {
        whole.step(DT).unwrap();
        let state = whole.save().unwrap();
        run.push((state, bits(&whole, &[body]), reading(&whole)));
    }
    let squeezed = run.iter().filter(|r| r.2.rubber_force > 0.0).count();
    assert!((5..235).contains(&squeezed), "{squeezed}");
    for start in (0..200).step_by(5) {
        let (mut again, ..) = build(Some(rubber));
        again.restore(&run[start].0).unwrap();
        assert_eq!(reading(&again), run[start].2);
        for _ in 0..30 {
            again.step(DT).unwrap();
        }
        assert_eq!(bits(&again, &[body]), run[start + 30].1, "from {start}");
        assert_eq!(reading(&again), run[start + 30].2);
    }
    let harder = BumpRubber {
        soft: 1.01 * rubber.soft,
        ..rubber
    };
    for other in [None, Some(harder)] {
        let told = build(other).0.restore(&run[0].0).unwrap_err().to_string();
        assert!(told.contains("bump rubber"), "{told}");
    }
}

/// Every state on the way, saved while bodies fall, hit, slide and sleep, leads to the same steps.
#[test]
fn a_restored_world_goes_on_bit_for_bit() {
    for sleep in [false, true] {
        let (mut first, bodies) = heap(sleep);
        for part in 0..12 {
            for _ in 0..53 {
                first.step(DT).unwrap();
            }
            let saved = first.save().unwrap();
            let (mut second, same) = heap(sleep);
            for _ in 0..7 {
                second.step(DT).unwrap();
            }
            second.restore(&saved).unwrap();
            assert_eq!(second.completed_steps(), first.completed_steps());
            assert_eq!(second.save().unwrap(), saved, "sleep {sleep}, part {part}");
            let asleep = |w: &RigidWorld| bodies.iter().filter(|&&b| w.is_sleeping(b)).count();
            assert_eq!(asleep(&first), asleep(&second));
            assert_eq!(first.contact_pairs().len(), second.contact_pairs().len());
            let (mut ahead, _) = heap(sleep);
            ahead.restore(&saved).unwrap();
            for step in 0..60 {
                second.step(DT).unwrap();
                ahead.step(DT).unwrap();
                assert_eq!(bits(&second, &same), bits(&ahead, &same), "step {step}");
            }
            let mut whole = heap(sleep).0;
            for _ in 0..53 * (part + 1) + 60 {
                whole.step(DT).unwrap();
            }
            assert_eq!(
                bits(&second, &same),
                bits(&whole, &bodies),
                "sleep {sleep}, part {part}: not the steps of the run that never stopped"
            );
        }
        let asleep = bodies.iter().filter(|&&b| first.is_sleeping(b)).count();
        assert_eq!(asleep > 0, sleep, "the heap does not come to rest in time");
    }
}

#[test]
fn a_state_of_another_scene_or_a_cut_one_is_refused() {
    let (mut first, _) = heap(true);
    first.step(DT).unwrap();
    let saved = first.save().unwrap();
    assert!(world(true).restore(&saved).is_err());
    assert!(heap(true).0.restore(&saved[..saved.len() - 1]).is_err());
}

/// A row of dominoes and a box that slides into it after `wait` seconds.
fn row(sleep: bool, wait: Real) -> (Vec<Option<Real>>, Vec<Vec3>, usize) {
    let mut world = world(sleep);
    let half = Vec3::new(0.012, 0.08, 0.04);
    let dominoes: Vec<_> = (0..8)
        .map(|i| {
            let at = Vec3::new(0.07 * Real::from(i), half.y, 0.0);
            body(&mut world, Transform::from_translation(at), 0.1, half)
        })
        .collect();
    let speed = 1.5;
    let high = 0.5 * 9.81 * wait * wait;
    let at = Vec3::new(-0.25, 0.1 + high, 0.0);
    let hammer = body(
        &mut world,
        Transform::from_translation(at),
        0.3,
        Vec3::splat(0.03),
    );
    let mut fell = vec![None; dominoes.len()];
    let mut slept = 0;
    let mut started = false;
    for step in 0..((wait + 3.0) / DT) as usize {
        let time = step as Real * DT;
        // The hammer falls beside the row and gets its push where it passes the dominoes' tops.
        if !started && world.scene.body_pose(hammer).unwrap().position.y < 0.13 {
            started = true;
            slept = dominoes.iter().filter(|&&d| world.is_sleeping(d)).count();
            world
                .scene
                .set_body_velocity(hammer, SpatialVector::new(Vec3::X * speed, Vec3::ZERO))
                .unwrap();
        }
        world.step(DT).unwrap();
        for (fell, &domino) in fell.iter_mut().zip(&dominoes) {
            let up = world.scene.body_pose(domino).unwrap().rotation * Vec3::Y;
            if fell.is_none() && up.y < 0.98 {
                *fell = Some(time);
            }
        }
    }
    let ends = dominoes
        .iter()
        .map(|&d| world.scene.body_pose(d).unwrap().position)
        .collect();
    (fell, ends, slept)
}

/// Limits set beforehand: each domino starts to fall within 5 ms and ends within 1 mm of the row
/// that was awake all the time.
#[test]
fn dominoes_woken_late_fall_like_those_that_stayed_awake() {
    let (awake, awake_ends, none) = row(false, 1.5);
    let (woken, woken_ends, slept) = row(true, 1.5);
    assert_eq!((none, slept), (0, 8), "the row must sleep until it is hit");
    for i in 0..8 {
        let (a, b) = (awake[i].unwrap(), woken[i].unwrap());
        let gap = (awake_ends[i] - woken_ends[i]).length();
        println!(
            "domino {i}: falls at {a:.4} and {b:.4} s, ends {:.4} mm apart",
            1e3 * gap
        );
        assert!((a - b).abs() < 0.005 && gap < 0.001);
    }
}

/// Without the hammer's push nothing wakes: a sleeping row stays where it is.
#[test]
fn a_sleeping_row_that_nothing_touches_stays_still() {
    let mut world = world(true);
    let half = Vec3::new(0.012, 0.08, 0.04);
    let at = Transform::from_translation(Vec3::Y * half.y);
    let domino = body(&mut world, at, 0.1, half);
    for _ in 0..300 {
        world.step(DT).unwrap();
    }
    assert!(world.is_sleeping(domino));
    let before = world.scene.body_pose(domino).unwrap();
    for _ in 0..600 {
        world.step(DT).unwrap();
    }
    assert!(world.is_sleeping(domino));
    assert_eq!(world.scene.body_pose(domino).unwrap(), before);
}

/// Two boxes hang on fixed joints from a beam that is let go later; one joint is cut before.
fn hanging() -> (RigidWorld, Vec<BodyHandle>, Vec<JointHandle>) {
    let mut world = world(false);
    let half = Vec3::new(0.05, 0.05, 0.05);
    let beam = body(
        &mut world,
        Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        1.0,
        Vec3::new(0.3, 0.03, 0.03),
    );
    world.scene.set_body_kind(beam, BodyKind::Fixed).unwrap();
    let mut bodies = vec![beam];
    let mut joints = Vec::new();
    for x in [-0.2, 0.2] {
        let at = Vec3::new(x, 0.9, 0.0);
        let hung = body(&mut world, Transform::from_translation(at), 0.4, half);
        let joint = JointDesc {
            parent: Some(beam),
            child: hung,
            kind: JointType::Fixed,
            frame_parent: Transform::from_translation(Vec3::new(x, -0.05, 0.0)),
            frame_child: Transform::from_translation(Vec3::Y * 0.05),
            axis: Vec3::Z,
        };
        joints.push(world.scene.insert_joint(joint).unwrap());
        bodies.push(hung);
    }
    (world, bodies, joints)
}

/// Joints cut and bodies let go before the state was saved are cut and free in the restored world.
#[test]
fn cut_joints_and_freed_bodies_come_back() {
    let (mut first, bodies, joints) = hanging();
    for step in 0..150 {
        if step == 40 {
            assert_eq!(first.scene.break_joints(&joints[..1]).unwrap().len(), 1);
        }
        if step == 90 {
            first
                .scene
                .set_body_kind(bodies[0], BodyKind::Dynamic)
                .unwrap();
        }
        first.step(DT).unwrap();
    }
    let saved = first.save().unwrap();
    let (mut second, same, seams) = hanging();
    second.restore(&saved).unwrap();
    assert!(second.scene.joint_broken(seams[0]).unwrap());
    assert!(!second.scene.joint_broken(seams[1]).unwrap());
    assert_eq!(second.save().unwrap(), saved);
    for step in 0..200 {
        first.step(DT).unwrap();
        second.step(DT).unwrap();
        assert_eq!(bits(&first, &bodies), bits(&second, &same), "step {step}");
    }
}
