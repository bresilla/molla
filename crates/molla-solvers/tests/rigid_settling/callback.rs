use super::*;
use molla_math::Transform;
use molla_sim::{ContactMaterial, FrictionCoefficients};

const DT: f64 = 1.0 / 240.0;
const WIND: f64 = 1.0;
/// Force change on a block of 1 kg that brings it to the sleep speed within the quiet time.
const TOLERANCE: f64 = 0.02;

fn cuboid(world: &mut RigidWorld, parent: Option<BodyHandle>, half_extents: Vec3) {
    let mut collider = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
    collider.parent = parent;
    collider.contact_material = ContactMaterial {
        stiffness: 1e4,
        damping: 100.0,
        friction: Some(FrictionCoefficients::uniform(0.4)),
        ..Default::default()
    };
    if parent.is_none() {
        collider.pose = Transform::from_translation(-Vec3::Y * half_extents.y);
    }
    world.scene.insert_collider(collider).unwrap();
}

/// Two blocks of 1 kg on a floor, 3 m apart.
fn blocks(sleep: bool) -> (RigidWorld, BodyHandle, BodyHandle) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(-Vec3::Y * 9.81).unwrap();
    cuboid(&mut world, None, Vec3::new(20.0, 0.1, 20.0));
    let [a, b] = [0.0, 3.0].map(|x| {
        let block = body(&mut world, x, BodyKind::Dynamic);
        cuboid(&mut world, Some(block), Vec3::splat(0.25));
        let pose = Transform::from_translation(Vec3::new(x, 0.25, 0.0));
        world.scene.set_body_pose(block, pose).unwrap();
        block
    });
    let settings = SleepSettings {
        linear_speed: 1e-3,
        angular_speed: 1e-3,
        quiet_time: 0.05,
    };
    world.set_sleep_settings(sleep.then_some(settings)).unwrap();
    (world, a, b)
}

/// One step with a force along x on both blocks; returns how often the callback ran.
fn blow(world: &mut RigidWorld, bodies: [BodyHandle; 2], force: f64) -> usize {
    let mut calls = 0;
    world
        .step_with_forces(
            DT,
            |_, _| false,
            |scene, _, _, wrenches| {
                calls += 1;
                for body in bodies {
                    let i = scene.body_index(body).unwrap().index();
                    wrenches[i].linear.x += force;
                }
                Ok(())
            },
        )
        .unwrap();
    calls
}

/// The two blocks asleep in a steady wind.
fn resting() -> (RigidWorld, BodyHandle, BodyHandle) {
    let (mut world, a, b) = blocks(true);
    for _ in 0..480 {
        blow(&mut world, [a, b], WIND);
    }
    assert!(world.is_sleeping(a) && world.is_sleeping(b));
    (world, a, b)
}

#[test]
fn a_block_in_steady_wind_stays_asleep_and_the_callback_still_runs() {
    let (mut world, a, b) = resting();
    let pose = world.scene.body_pose(a).unwrap();
    for _ in 0..240 {
        assert_eq!(blow(&mut world, [a, b], WIND), world.solver.substeps);
        assert!(world.is_sleeping(a) && world.is_sleeping(b));
    }
    assert_eq!(world.scene.body_pose(a).unwrap(), pose);
}

#[test]
fn a_gust_wakes_and_moves_the_block_in_the_same_step() {
    let (mut world, a, b) = resting();
    blow(&mut world, [a, a], 4.0 * WIND);
    assert!(!world.is_sleeping(a));
    assert!(world.scene.body_velocity(a).unwrap().linear.x > 0.0);
    blow(&mut world, [b, b], WIND / 2.0);
    assert!(!world.is_sleeping(b));
}

#[test]
fn wind_that_stops_or_was_never_there_at_rest_wakes_the_block() {
    let (mut world, a, _) = resting();
    world.step(DT).unwrap();
    assert!(!world.is_sleeping(a));

    let (mut world, a, b) = blocks(true);
    for _ in 0..480 {
        world.step(DT).unwrap();
    }
    assert!(world.is_sleeping(a));
    blow(&mut world, [a, b], 4.0 * WIND);
    assert!(!world.is_sleeping(a));
}

#[test]
fn wind_that_grows_slowly_wakes_the_block() {
    let (mut world, a, b) = resting();
    let step = 0.3 * TOLERANCE;
    for i in 1..=3 {
        blow(&mut world, [a, b], WIND + f64::from(i) * step);
        assert!(world.is_sleeping(a), "step {i}");
    }
    blow(&mut world, [a, b], WIND + 4.0 * step);
    assert!(!world.is_sleeping(a));
}

#[test]
fn a_moving_block_wakes_the_one_it_hits() {
    let (mut world, a, b) = resting();
    let speed = SpatialVector::new(Vec3::X * 6.0, Vec3::ZERO);
    world.scene.set_body_velocity(a, speed).unwrap();
    let start = world.scene.body_pose(b).unwrap();
    let mut woken = None;
    for _ in 0..240 {
        blow(&mut world, [a, b], WIND);
        if woken.is_none() && !world.is_sleeping(b) {
            let gap = start.position.x - world.scene.body_pose(a).unwrap().position.x;
            woken = Some(gap);
        }
    }
    let gap = woken.expect("the block was hit");
    assert!((0.4..0.6).contains(&gap), "woken at a distance of {gap} m");
    let moved = world.scene.body_pose(b).unwrap().position.x - start.position.x;
    assert!(moved > 0.05, "moved {moved} m");
}

#[test]
fn a_small_ripple_leaves_the_block_asleep_and_a_large_one_keeps_it_awake() {
    let ripple = |i: i32, size: f64| WIND + size * (0.7 * f64::from(i)).sin();
    let (mut world, a, b) = blocks(true);
    let mut asleep = Vec::new();
    for i in 0..960 {
        blow(&mut world, [a, b], ripple(i, 0.4 * TOLERANCE));
        asleep.push(world.is_sleeping(a));
    }
    let changes = asleep.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(asleep[959] && changes == 1, "{changes} changes");

    let (mut world, a, b) = blocks(true);
    for i in 0..960 {
        blow(&mut world, [a, b], ripple(i, 4.0 * TOLERANCE));
        assert!(!world.is_sleeping(a), "step {i}");
    }
}

#[test]
fn sleeping_changes_nothing_until_the_block_rests() {
    let run = |sleep: bool| {
        let (mut world, a, b) = blocks(sleep);
        let speed = SpatialVector::new(Vec3::X, Vec3::ZERO);
        world.scene.set_body_velocity(a, speed).unwrap();
        world.scene.set_body_velocity(b, speed).unwrap();
        (0..480)
            .map(|_| {
                blow(&mut world, [a, b], WIND);
                (world.scene.body_pose(a).unwrap(), world.is_sleeping(a))
            })
            .collect::<Vec<_>>()
    };
    let (off, on) = (run(false), run(true));
    let slept = on.iter().position(|step| step.1).expect("the block rests");
    assert!(slept > 60, "asleep after {slept} steps");
    assert!(
        off[..slept]
            .iter()
            .map(|s| s.0)
            .eq(on[..slept].iter().map(|s| s.0))
    );
    let apart = (off[479].0.position - on[479].0.position).length();
    assert!(apart < 1e-3, "{apart} m apart at the end");
    assert!(off.iter().all(|step| !step.1));
}
