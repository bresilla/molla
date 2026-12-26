//! Energy of a free-swinging chain of rods on alternating hinge axes, released
//! straight and at rest.

use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, Integrator};

const PITCH: f64 = 0.12;
const RADIUS: f64 = 0.025;
const MASS: f64 = 0.2;
const PIVOT: Vec3 = Vec3::new(-1.4, 4.3, -0.6);

/// `count` rods hinged end to end from a fixed pivot, about world Z and X in turn.
fn chain(count: usize, limit: Option<f64>) -> (RigidWorld, Vec<BodyHandle>) {
    linked(count, limit, true)
}

/// The rods of [`chain`] with nothing holding the first.
fn loose_chain(count: usize) -> (RigidWorld, Vec<BodyHandle>) {
    linked(count, None, false)
}

fn linked(count: usize, limit: Option<f64>, pinned: bool) -> (RigidWorld, Vec<BodyHandle>) {
    let mut world = RigidWorld::new().unwrap();
    let links = add_rods(&mut world, PIVOT, count, limit, pinned);
    (world, links)
}

fn add_rods(
    world: &mut RigidWorld,
    pivot: Vec3,
    count: usize,
    limit: Option<f64>,
    pinned: bool,
) -> Vec<BodyHandle> {
    let along = Vec3::new(1.0, 0.0, 0.6).normalize();
    let rotation = Quat::from_rotation_arc(Vec3::Y, along);
    let across = MASS * PITCH * PITCH / 12.0;
    let inertia = Vec3::new(across, 0.5 * MASS * RADIUS * RADIUS, across);
    let mut links: Vec<BodyHandle> = Vec::new();
    for i in 0..count {
        let centre = pivot + along * ((i as f64 + 0.5) * PITCH);
        let link = world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_pose(Transform::new(centre, rotation)),
                additional_mass: Some(MassProperties {
                    mass: MASS,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(inertia),
                }),
                ..Default::default()
            })
            .unwrap();
        if i == 0 && !pinned {
            links.push(link);
            continue;
        }
        let anchor = Transform::from_translation(centre - along * (0.5 * PITCH));
        let parent = links.last().copied();
        let frame = |body: Option<BodyHandle>| match body {
            Some(body) => world
                .scene
                .body_pose(body)
                .unwrap()
                .inverse()
                .compose(&anchor),
            None => anchor,
        };
        let joint = JointDesc {
            parent,
            child: link,
            kind: JointType::Revolute,
            frame_parent: frame(parent),
            frame_child: frame(Some(link)),
            axis: if i % 2 == 0 { Vec3::Z } else { Vec3::X },
        };
        let joint = world.scene.insert_joint(joint).unwrap();
        if let Some(limit) = limit {
            world
                .scene
                .set_joint_limits(joint, JointAxis::AngX, Some([-limit, limit]))
                .unwrap();
        }
        links.push(link);
    }
    links
}

fn energy(world: &RigidWorld, links: &[BodyHandle]) -> f64 {
    let scene = &world.scene;
    links
        .iter()
        .map(|&link| {
            let mass = scene.body_mass_properties(link).unwrap();
            let velocity = scene.body_velocity(link).unwrap();
            let turn = Mat3::from_quat(scene.body_pose(link).unwrap().rotation);
            let spin = turn.transpose() * velocity.angular;
            0.5 * mass.mass * velocity.linear.length_squared() + 0.5 * spin.dot(mass.inertia * spin)
                - mass.mass
                    * scene
                        .gravity()
                        .dot(scene.body_world_com(link).unwrap() - PIVOT)
        })
        .sum()
}

/// Energy extremes of a run over its scale, `m g` of the chain times its length.
#[derive(Debug, Default)]
struct Extremes {
    /// Most energy above the start.
    gain: f64,
    /// Most energy below the start.
    loss: f64,
    /// Largest rise from any earlier energy.
    rise: f64,
}

fn swing(world: &mut RigidWorld, links: &[BodyHandle], hz: f64, seconds: f64) -> Extremes {
    swing_with(world, links, hz, seconds, |_| ())
}

/// [`swing`] with a look at the world after every step.
fn swing_with(
    world: &mut RigidWorld,
    links: &[BodyHandle],
    hz: f64,
    seconds: f64,
    mut look: impl FnMut(&RigidWorld),
) -> Extremes {
    let start = energy(world, links);
    let count = links.len() as f64;
    let scale = count * MASS * world.scene.gravity().length() * count * PITCH;
    let mut extremes = Extremes::default();
    for step in 0..(seconds * hz).round() as usize {
        world
            .step(1.0 / hz)
            .unwrap_or_else(|error| panic!("step {step} at {hz} Hz: {error}"));
        look(world);
        let change = (energy(world, links) - start) / scale;
        assert!(change.is_finite(), "step {step} at {hz} Hz: {change}");
        extremes.gain = extremes.gain.max(change);
        extremes.loss = extremes.loss.max(-change);
        extremes.rise = extremes.rise.max(change + extremes.loss);
    }
    extremes
}

#[test]
fn rk4_stops_never_add_energy() {
    let long = [120.0, 240.0].map(|hz| (32, hz, 4.0));
    let short = [120.0, 240.0, 480.0].map(|hz| (8, hz, 3.0));
    for (count, hz, seconds) in long.into_iter().chain(short) {
        let (mut world, links) = chain(count, Some(0.45));
        world.solver.integrator = Integrator::Rk4;
        let extremes = swing(&mut world, &links, hz, seconds);
        println!("rk4 limits, {count} rods, {hz} Hz: {extremes:?}");
        assert!(extremes.gain < 1e-9, "{count} rods, {hz} Hz: {extremes:?}");
    }
}

/// Rate above which `RigidWorld` refines a substep.
const RATE: f64 = 20.0;

/// Colliders make the runtime solve the joint stops in the common solve after the substep.
fn add_ground(world: &mut RigidWorld) {
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(1.0, 0.1, 1.0),
    });
    ground.pose.position = Vec3::new(0.0, -50.0, 0.0);
    world.scene.insert_collider(ground).unwrap();
}

#[test]
fn free_chain_keeps_its_energy_for_ten_seconds() {
    let (mut world, links) = chain(32, None);
    let extremes = swing(&mut world, &links, 240.0, 10.0);
    let stats = world.solver.refine_stats();
    println!("free chain: {extremes:?} {stats:?}");
    assert!(extremes.gain < 0.01 && extremes.loss < 0.01, "{extremes:?}");
    assert_eq!(stats.checked, 19200);
    assert!(stats.refined > stats.checked / 2, "{stats:?}");
    assert_eq!(stats.exhausted, 0);
}

#[test]
fn energy_error_falls_with_the_step() {
    let errors: Vec<f64> = [60.0, 120.0, 240.0, 480.0]
        .into_iter()
        .map(|hz| {
            let (mut world, links) = chain(32, None);
            let extremes = swing(&mut world, &links, hz, 5.0);
            println!(
                "free chain {hz} Hz: {extremes:?} {:?}",
                world.solver.refine_stats()
            );
            extremes.gain.max(extremes.loss)
        })
        .collect();
    assert!(
        errors.windows(2).all(|pair| pair[1] < pair[0]),
        "{errors:?}"
    );
}

#[test]
fn stops_do_not_feed_the_chain() {
    for ground in [false, true] {
        let runs: Vec<Extremes> = [120.0, 240.0, 480.0]
            .into_iter()
            .map(|hz| {
                let (mut world, links) = chain(32, Some(0.45));
                if ground {
                    add_ground(&mut world);
                }
                let extremes = swing(&mut world, &links, hz, 6.0);
                println!("limited chain {hz} Hz, ground {ground}: {extremes:?}");
                extremes
            })
            .collect();
        assert!(
            runs[1].gain < 0.01 && runs[1].rise < 0.02,
            "ground {ground}: {runs:?}"
        );
        assert!(
            runs.windows(2).all(|pair| pair[1].gain < pair[0].gain),
            "ground {ground}: {runs:?}"
        );
    }
}

#[test]
fn capped_rates_stay_coupled_when_refined() {
    let cap = 8.0;
    let (mut world, links) = chain(8, None);
    let joints: Vec<_> = world.scene.joints().map(|(joint, _)| joint).collect();
    for joint in joints {
        world
            .scene
            .set_joint_velocity_limit(joint, JointAxis::AngX, Some(cap))
            .unwrap();
    }
    add_ground(&mut world);
    let extremes = swing(&mut world, &links, 240.0, 4.0);
    let stats = world.solver.refine_stats();
    println!("capped chain: {extremes:?} {stats:?}");
    let rates = world.scene.state().joint_qd.host().unwrap();
    assert!(rates.iter().all(|rate| rate.abs() < cap + 1e-6));
    assert!(stats.refined > 0);
    assert!(extremes.gain < 1e-9 && extremes.rise < 5e-3, "{extremes:?}");
}

/// Joint coordinates and rates after `steps` steps at 240 Hz from a bend of `angle` per joint.
fn swung(count: usize, angle: f64, rate: Option<f64>, steps: usize) -> (Vec<f64>, u64) {
    let (mut world, _) = chain(count, None);
    world.solver.refine_above = rate;
    // The hinge nearest the ground hangs straight down but for `angle`.
    let down = Vec3::new(1.0, 0.0, 0.6).normalize();
    world
        .scene
        .set_gravity((down + Vec3::Y * angle) * 9.81)
        .unwrap();
    for _ in 0..steps {
        world.step(1.0 / 240.0).unwrap();
    }
    let state = world.scene.state();
    let mut values = state.joint_q.host().unwrap().to_vec();
    values.extend_from_slice(state.joint_qd.host().unwrap());
    (values, world.solver.refine_stats().refined)
}

#[test]
fn calm_chain_steps_as_plain_euler() {
    let (plain, none) = swung(32, 0.05, None, 480);
    let (watched, refined) = swung(32, 0.05, Some(RATE), 480);
    assert_eq!((none, refined), (0, 0));
    assert!(plain.iter().any(|value| value.abs() > 0.01));
    assert_eq!(plain, watched);
}

#[test]
fn only_the_runtime_refines_by_default() {
    assert_eq!(FeatherstoneSolver::new_cpu().refine_above, None);
    assert_eq!(RigidWorld::new().unwrap().solver.refine_above, Some(RATE));
}

/// Total momentum of the bodies and their moment of momentum about the origin.
fn momentum(world: &RigidWorld, links: &[BodyHandle]) -> (Vec3, Vec3) {
    let scene = &world.scene;
    links
        .iter()
        .fold((Vec3::ZERO, Vec3::ZERO), |(linear, angular), &link| {
            let mass = scene.body_mass_properties(link).unwrap();
            let velocity = scene.body_velocity(link).unwrap();
            let turn = Mat3::from_quat(scene.body_pose(link).unwrap().rotation);
            let push = velocity.linear * mass.mass;
            let spin = turn * (mass.inertia * (turn.transpose() * velocity.angular));
            (
                linear + push,
                angular + spin + scene.body_world_com(link).unwrap().cross(push),
            )
        })
}

#[test]
fn thrown_chain_keeps_energy_and_momentum() {
    let (mut world, links) = loose_chain(6);
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let spin = Vec3::new(30.0, 45.0, 80.0);
    let centre = PIVOT + Vec3::new(1.0, 0.0, 0.6).normalize() * (3.0 * PITCH);
    for &link in &links {
        let arm = world.scene.body_world_com(link).unwrap() - centre;
        let velocity = SpatialVector::new(Vec3::new(0.3, 0.1, 0.0) + spin.cross(arm), spin);
        world.scene.set_body_velocity(link, velocity).unwrap();
    }
    let start = momentum(&world, &links);
    let before = energy(&world, &links);
    let mut drift: f64 = 0.0;
    for _ in 0..480 {
        world.step(1.0 / 240.0).unwrap();
        drift = drift.max((energy(&world, &links) / before - 1.0).abs());
    }
    let end = momentum(&world, &links);
    let stats = world.solver.refine_stats();
    println!("thrown chain: {drift:e} {stats:?} {start:?} {end:?}");
    assert!(stats.refined > 0);
    assert!(drift < 1e-5, "{drift:e}");
    assert!(
        (end.0 - start.0).length() < 1e-9 * start.0.length(),
        "{start:?} {end:?}"
    );
    assert!(
        (end.1 - start.1).length() < 1e-9 * start.1.length(),
        "{start:?} {end:?}"
    );
}

/// In free fall from rest nothing turns, so rounding is all there is to refine.
#[test]
fn falling_chain_is_left_to_euler() {
    for count in [2, 8, 14, 32] {
        let (mut world, _) = loose_chain(count);
        for _ in 0..60 {
            world.step(1.0 / 240.0).unwrap();
        }
        let stats = world.solver.refine_stats();
        assert_eq!(
            (stats.refined, stats.exhausted),
            (0, 0),
            "{count}: {stats:?}"
        );
    }
}

/// A single body has no joint to err at, only the turning of its unequal moments.
#[test]
fn tumbling_rod_is_refined() {
    let (mut world, links) = loose_chain(1);
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let velocity = SpatialVector::new(Vec3::ZERO, Vec3::new(30.0, 45.0, 80.0));
    world.scene.set_body_velocity(links[0], velocity).unwrap();
    let start = energy(&world, &links);
    for _ in 0..240 {
        world.step(1.0 / 240.0).unwrap();
    }
    let drift = (energy(&world, &links) / start - 1.0).abs();
    let stats = world.solver.refine_stats();
    println!("tumbling rod: {drift:e} {stats:?}");
    assert_eq!((stats.refined, stats.exhausted), (1920, 0), "{stats:?}");
    assert!(drift < 1e-6, "{drift:e}");
}

#[test]
fn unreachable_tolerance_is_counted() {
    let (mut world, _) = chain(3, None);
    for _ in 0..60 {
        world.step(1.0 / 240.0).unwrap();
    }
    world
        .scene
        .set_generalized_velocities_with_wake(&[2e6, 1e6, 3e6], true)
        .unwrap();
    let before = world.solver.refine_stats();
    world.solver.substeps = 1;
    let _ = world.step(1.0 / 240.0);
    let after = world.solver.refine_stats();
    assert_eq!(
        (after.exhausted, after.refined),
        (before.exhausted + 1, before.refined),
        "{before:?} {after:?}"
    );
    assert_eq!(
        after.steps + after.rejections - before.steps - before.rejections,
        64,
        "{before:?} {after:?}"
    );
}

#[test]
fn turns_past_half_a_turn_per_substep_are_counted() {
    let run = |rate: f64| {
        let (mut world, links) = loose_chain(1);
        let velocity = SpatialVector::new(Vec3::ZERO, Vec3::new(0.6, 0.0, 0.8) * rate);
        world.scene.set_body_velocity(links[0], velocity).unwrap();
        world.solver.substeps = 1;
        world.step(1.0 / 240.0).unwrap();
        world.solver.refine_stats()
    };
    let half = std::f64::consts::PI * 240.0;
    let (below, above) = (run(0.9 * half), run(1.1 * half));
    assert_eq!((below.refined, below.exhausted), (1, 0), "{below:?}");
    assert_eq!((above.exhausted, above.steps), (1, 0), "{above:?}");
}

#[test]
fn chain_beside_a_sleeping_body_is_refined() {
    let (mut world, links) = chain(16, None);
    let block = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(Vec3::new(30.0, 0.0, 0.0)),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY,
            }),
            ..Default::default()
        })
        .unwrap();
    world.sleep_body(block).unwrap();
    let extremes = swing(&mut world, &links, 240.0, 5.0);
    let stats = world.solver.refine_stats();
    println!("beside a sleeper: {extremes:?} {stats:?}");
    assert!(world.is_sleeping(block));
    assert!(stats.refined > 0);
    assert!(extremes.gain < 0.01 && extremes.loss < 0.01, "{extremes:?}");
}

/// A chain with turning hinges, `beside` a hanging one. If `touching`, a large soft ball on
/// its first link overlaps a floor throughout its swing.
fn turning_chain(rate: Option<f64>, touching: bool, beside: bool) -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    world.solver.refine_above = rate;
    world.solver.contact_impacts = false;
    let links = add_rods(&mut world, Vec3::ZERO, 8, None, true);
    if touching {
        let slab = ColliderGeometry::Cuboid {
            half_extents: Vec3::new(20.0, 0.5, 20.0),
        };
        let ball = ColliderGeometry::Ball { radius: 1.0 };
        for (geometry, parent, height) in [(slab, None, -1.3), (ball, Some(links[0]), 0.0)] {
            let mut desc = ColliderDesc::new(geometry);
            desc.parent = parent;
            desc.pose.position = Vec3::new(0.0, height, 0.0);
            desc.friction = 0.0;
            desc.contact_material.stiffness = 1.0;
            desc.contact_material.damping = 0.0;
            world.scene.insert_collider(desc).unwrap();
        }
    }
    if beside {
        add_rods(&mut world, PIVOT, 16, None, true);
    }
    let rates: Vec<f64> = (0..world.scene.model().joint_dof_total)
        .map(|dof| if dof < 8 { [2.0, -3.0][dof % 2] } else { 0.0 })
        .collect();
    world
        .scene
        .set_generalized_velocities_with_wake(&rates, true)
        .unwrap();
    world
}

/// Joint coordinates and rates after one second.
fn after_a_second(world: &mut RigidWorld) -> [Vec<f64>; 2] {
    for _ in 0..240 {
        world.step(1.0 / 240.0).unwrap();
    }
    let state = world.scene.state();
    [&state.joint_q, &state.joint_qd].map(|values| values.host().unwrap().to_vec())
}

/// Each chain is refined on its own, with a contact on it or not.
#[test]
fn chain_in_contact_is_refined_like_one_alone() {
    let rate = Some(RATE);
    let mut touching = turning_chain(rate, true, false);
    let alone = after_a_second(&mut touching);
    let stats = touching.solver.refine_stats();
    println!("in contact: {stats:?}");
    assert!(stats.checked == 1920 && stats.refined > 0, "{stats:?}");
    assert_ne!(alone, after_a_second(&mut turning_chain(None, true, false)));

    let (mut hanging, _) = chain(16, None);
    hanging.solver.contact_impacts = false;
    let free = after_a_second(&mut hanging);
    let mut both = turning_chain(rate, true, true);
    let together = after_a_second(&mut both);
    let refined = both.solver.refine_stats().refined;
    println!("beside a hanging chain: {refined} refined");
    assert_eq!(
        refined,
        stats.refined + hanging.solver.refine_stats().refined
    );
    for ((together, alone), free) in together.iter().zip(&alone).zip(&free) {
        assert_eq!(together[..8], alone[..]);
        assert_eq!(together[8..], free[..]);
    }
}

/// Whipping chains strike floors at six heights: energy extremes and contacts that pushed.
#[test]
fn striking_chain_never_rises_above_its_start() {
    let mut pushes = 0;
    for share in [0.6, 0.6391, 0.65, 0.7, 0.75, 0.8] {
        let (mut world, links) = chain(24, None);
        let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(20.0, 0.5, 20.0),
        });
        floor.pose.position = Vec3::new(0.0, PIVOT.y - share * 24.0 * PITCH - 0.5, 0.0);
        floor.friction = 0.0;
        world.scene.insert_collider(floor).unwrap();
        for &link in &links {
            let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.02 });
            ball.parent = Some(link);
            ball.friction = 0.0;
            world.scene.insert_collider(ball).unwrap();
        }
        let mut struck = 0;
        let extremes = swing_with(&mut world, &links, 240.0, 6.0, |world| {
            let forces = world.solver.contact_forces();
            struck += forces.iter().filter(|c| c.normal_force > 0.0).count();
        });
        let stats = world.solver.refine_stats();
        println!("floor at {share}: {struck} pushes, {extremes:?} {stats:?}");
        assert!(stats.refined > 0 && stats.exhausted == 0, "{stats:?}");
        assert!(extremes.gain < 0.01, "floor at {share}: {extremes:?}");
        assert!(extremes.rise < 0.1, "floor at {share}: {extremes:?}");
        pushes += struck;
    }
    assert!(pushes > 1000, "{pushes} pushes");
}
