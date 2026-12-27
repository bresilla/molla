//! Resting boxes under large external wrenches: friction rows converge relative
//! to their impulses, report their residuals, and never fail a step.

use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry};
use molla_solvers::rigid_world::RigidWorld;

const HALF: f64 = 0.1;
const MASS: f64 = 4.0;
const FRICTION: f64 = 0.5;
const GRAVITY: f64 = 9.81;
const DT: f64 = 1.0 / 240.0;
/// Roundoff floor of the relative row residual. A row under `FLOOR = 1e-8`
/// of its island's largest scale is measured against that floor, and its
/// shift `R df`, with `R` a `HARDNESS = 1e-6` share of its mass response,
/// carries `eps` times the island's condition `1e6` of that scale:
/// `HARDNESS / FLOOR * eps * 1e6`.
const ROUNDOFF_RESIDUAL: f64 = 1e-6 / 1e-8 * f64::EPSILON * 1e6;
/// Worst residual above which a swept push counts toward `HIGH_PUSHES`.
const HIGH_RESIDUAL: f64 = 1e-9;
/// Most of the 30 swept pushes whose worst residual may exceed `HIGH_RESIDUAL`.
const HIGH_PUSHES: usize = 14;

fn collider(world: &mut RigidWorld, parent: BodyHandle, half: Vec3) {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.parent = Some(parent);
    desc.friction = FRICTION;
    desc.contact_material.stiffness = 1e6;
    desc.contact_material.damping = 5e2;
    world.scene.insert_collider(desc).unwrap();
}

fn resting_boxes(count: usize) -> (RigidWorld, Vec<BodyHandle>) {
    let mut world = RigidWorld::new().unwrap();
    let ground = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            params: molla_sim::BodyParams::new()
                .with_pose(Transform::from_translation(Vec3::new(0.0, -0.5, 0.0))),
            ..Default::default()
        })
        .unwrap();
    collider(&mut world, ground, Vec3::new(500.0, 0.5, 500.0));
    let inertia = MASS * (2.0 * HALF) * (2.0 * HALF) / 6.0;
    let boxes = (0..count)
        .map(|i| {
            let at = Vec3::new(i as f64 - 0.5 * (count - 1) as f64, HALF, 0.0);
            let body = world
                .scene
                .insert_body(BodyDesc {
                    params: molla_sim::BodyParams::new().with_pose(Transform::from_translation(at)),
                    additional_mass: Some(MassProperties {
                        mass: MASS,
                        local_com: Vec3::ZERO,
                        inertia: Mat3::from_diagonal(Vec3::splat(inertia)),
                    }),
                    ..Default::default()
                })
                .unwrap();
            collider(&mut world, body, Vec3::splat(HALF));
            body
        })
        .collect();
    (world, boxes)
}

/// Force `push` with its line of action in the contact plane, plus `spin` about the vertical.
fn push(world: &mut RigidWorld, body: BodyHandle, push: Vec3, spin: f64) {
    let lever = Vec3::new(0.0, -HALF, 0.0);
    let wrench = SpatialVector::new(push, lever.cross(push) + Vec3::Y * spin);
    let index = world.scene.body_index(body).unwrap().index();
    world
        .scene
        .control_mut()
        .body_external_f
        .host_mut()
        .unwrap()[index] = wrench;
}

#[test]
fn large_wrenches_on_resting_boxes_hold_or_slide_without_failing_a_step() {
    let press = 2e4;
    let normal = press + MASS * GRAVITY;
    let (mut world, boxes) = resting_boxes(3);
    let limit = FRICTION * normal;
    let wrenches = [
        (Vec3::new(0.5 * limit, -press, 0.0), 0.0),
        (Vec3::new(0.0, -press, 0.4 * limit), 0.2 * limit * HALF),
        (Vec3::new(1.5 * limit, -press, 0.0), 0.0),
    ];
    for (&body, &(force, spin)) in boxes.iter().zip(&wrenches) {
        push(&mut world, body, force, spin);
    }
    let settle = 24;
    for _ in 0..settle {
        world.step(DT).unwrap();
    }
    let start: Vec<_> = boxes
        .iter()
        .map(|&b| world.scene.body_pose(b).unwrap())
        .collect();
    let speed = world.scene.body_velocity(boxes[2]).unwrap().linear.x;
    let steps = 96;
    let mut worst: f64 = 0.0;
    let (mut solves, mut newton) = (0, 0);
    for _ in 0..steps {
        world.step(DT).unwrap();
        let stats = world.row_stats();
        assert!(stats.solves > 0, "{stats:?}");
        worst = worst.max(stats.residual);
        solves += stats.solves;
        newton += stats.newton_iterations;
    }
    eprintln!("worst residual {worst:e} solves {solves} newton {newton}");
    assert!(worst <= 1e-6, "relative row residual {worst:e}");
    assert!(
        newton <= 2 * solves,
        "{newton} newton iterations over {solves} row solves"
    );
    for k in 0..2 {
        let pose = world.scene.body_pose(boxes[k]).unwrap();
        let travel = (pose.position - start[k].position) * Vec3::new(1.0, 0.0, 1.0);
        let turn = start[k].rotation.angle_between(pose.rotation);
        eprintln!("box {k} travel {:e} turn {:e}", travel.length(), turn);
        assert!(travel.length() < 1e-6 && turn < 1e-5, "box {k} slipped");
    }
    let gained = world.scene.body_velocity(boxes[2]).unwrap().linear.x - speed;
    let expected = (0.5 * limit / MASS) * steps as f64 * DT;
    eprintln!("sliding speed gain {gained} expected {expected}");
    assert!(
        (gained - expected).abs() <= 1e-6 * expected,
        "kinetic friction gain {gained} against {expected}"
    );
}

/// `crates` boxes stacked on a floor slab, each sunk `sink` into what it rests on.
fn crate_stack(crates: usize, sink: f64) -> (RigidWorld, Vec<BodyHandle>) {
    let mut world = RigidWorld::new().unwrap();
    let floor = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            ..Default::default()
        })
        .unwrap();
    let mut slab = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(1.0, 0.05, 1.0),
    });
    slab.parent = Some(floor);
    world.scene.insert_collider(slab).unwrap();
    let half = Vec3::new(0.06, 0.03, 0.06);
    let mass = 1.5;
    let square = half * half;
    let inertia = Vec3::new(
        square.y + square.z,
        square.x + square.z,
        square.x + square.y,
    ) * (mass / 3.0);
    let mut top = 0.05;
    let bodies = (0..crates)
        .map(|_| {
            let at = Vec3::new(0.0, top + half.y - sink, 0.0);
            top = at.y + half.y;
            let body = world
                .scene
                .insert_body(BodyDesc {
                    params: molla_sim::BodyParams::new().with_pose(Transform::from_translation(at)),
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
            world.scene.insert_collider(desc).unwrap();
            body
        })
        .collect();
    (world, bodies)
}

/// Worst row residual over 60 steps of a pushed crate stack; every step's
/// rows converge.
fn pushed_stack_residual(crates: usize, sink: f64, factor: f64) -> f64 {
    let friction = ColliderDesc::new(ColliderGeometry::Ball { radius: 1.0 }).friction;
    let (mut world, bodies) = crate_stack(crates, sink);
    let top = *bodies.last().unwrap();
    push(
        &mut world,
        top,
        Vec3::X * (factor * friction * 1.5 * GRAVITY),
        0.0,
    );
    let mut worst: f64 = 0.0;
    let mut solves = 0;
    for step in 0..60 {
        world
            .step(1.0 / 60.0)
            .unwrap_or_else(|e| panic!("crates={crates} sink={sink} step={step}: {e}"));
        let stats = world.row_stats();
        assert!(
            stats.converged(),
            "crates={crates} sink={sink} factor={factor} step={step}: {stats:?}"
        );
        solves += stats.solves;
        worst = worst.max(stats.residual);
    }
    eprintln!(
        "crates={crates} sink={sink} factor={factor} solves {solves} worst residual {worst:e}"
    );
    assert!(solves > 0, "crates={crates} sink={sink} solves {solves}");
    worst
}

#[test]
fn stacked_crates_step_with_default_friction_and_exact_rows() {
    for (crates, sink) in [(2, 1e-4), (2, 0.0), (1, 1e-4)] {
        let worst = pushed_stack_residual(crates, sink, 0.2);
        assert!(
            worst <= ROUNDOFF_RESIDUAL,
            "crates={crates} sink={sink} residual {worst:e}"
        );
    }
}

/// At most `HIGH_PUSHES` of the 30 pushes may end a solve on the stall rule
/// above `HIGH_RESIDUAL` instead of the tolerance, and none above `ROUNDOFF_RESIDUAL`.
#[test]
fn stacked_crates_keep_exact_rows_around_their_resting_sink_and_push() {
    let (mut above, mut high, mut peak) = (Vec::new(), 0, (0.0, 0.0, 0.0));
    for sink in [0.0, 0.8e-4, 0.9e-4, 1e-4, 1.1e-4, 1.2e-4] {
        for factor in [0.16, 0.18, 0.2, 0.22, 0.24] {
            let worst = pushed_stack_residual(2, sink, factor);
            high += usize::from(worst > HIGH_RESIDUAL);
            if worst > peak.2 {
                peak = (sink, factor, worst);
            }
            if worst > ROUNDOFF_RESIDUAL {
                above.push((sink, factor, worst));
            }
        }
    }
    let (sink, factor, worst) = peak;
    let share = format!(
        "{high} of 30 pushes above {HIGH_RESIDUAL:e}, limit {HIGH_PUSHES}; worst sink={sink} factor={factor} residual {worst:e}"
    );
    eprintln!("{share}");
    assert!(
        above.is_empty(),
        "residuals above {ROUNDOFF_RESIDUAL:e}: {above:?}"
    );
    assert!(high <= HIGH_PUSHES, "{share}");
}
