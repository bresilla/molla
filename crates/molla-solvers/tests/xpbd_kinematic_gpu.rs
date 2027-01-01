//! Bodies carried and pushed by a kinematic body with a prescribed
//! velocity: the device moves them as the processor does.

#![cfg(feature = "gpu")]

#[path = "common/xpbd_twin.rs"]
mod xpbd_twin;

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{GRAVITY, Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyFlags, BodyParams, Model, ModelBuilder};
use xpbd_twin::run;

const STEPS: usize = 240;
const SPEED: Real = 0.5;
const FRICTION: Real = 0.5;
/// Largest difference of the free body between both backends.
const SPEED_LIMIT: Real = 0.01;
const PLACE_LIMIT: Real = 2e-3;
/// Largest difference of its way on the processor from the formula.
const WAY_LIMIT: Real = 5e-3;

/// A kinematic slab and a free 1 kg cube of 0.2 m at `cube`.
fn scene(slab_half: Vec3, slab: Vec3, cube: Vec3) -> Model {
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.0);
    b.set_linear_damping(0.0);
    b.set_default_friction(FRICTION).unwrap();
    b.set_default_restitution(0.0).unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let mover = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_position(slab)
            .with_flags(BodyFlags::KINEMATIC),
    );
    b.add_shape_box(mover, slab_half, Transform::IDENTITY)
        .unwrap();
    let side = 0.2;
    let inertia = Vec3::splat(side * side / 6.0);
    let body = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(inertia))
            .with_position(cube),
    );
    b.add_shape_box(body, Vec3::splat(0.5 * side), Transform::IDENTITY)
        .unwrap();
    b.build().unwrap()
}

/// `way` is how far the free body gets in one second; speeds are compared from step `from` on.
fn compare(what: &str, way: Real, from: usize, build: impl Fn() -> Model) {
    let speeds = [(0, SpatialVector::new(Vec3::X * SPEED, Vec3::ZERO))];
    let engine = Engine::new_gpu().expect("GPU adapter");
    let cpu = run(None, build(), &speeds, STEPS, 1);
    let gpu = run(Some(&engine), build(), &speeds, STEPS, 1);
    let (q, v) = cpu[STEPS - 1][1];
    println!(
        "{what}: processor x {:.5} m, {:.5} m/s",
        q.position.x, v.linear.x
    );
    let (q, v) = gpu[STEPS - 1][1];
    println!(
        "{what}: card      x {:.5} m, {:.5} m/s",
        q.position.x, v.linear.x
    );
    let worst = |f: fn(&(Transform, SpatialVector)) -> Vec3, from: usize| {
        let gaps = cpu[from..]
            .iter()
            .zip(&gpu[from..])
            .map(|(a, b)| (f(&a[1]) - f(&b[1])).length());
        gaps.fold(0.0, Real::max)
    };
    let place = worst(|s| s.0.position, 0);
    let speed = worst(|s| s.1.linear, from);
    println!("{what}: apart by {place:.2e} m, {speed:.2e} m/s");
    assert!((cpu[STEPS - 1][1].0.position.x - way).abs() < WAY_LIMIT);
    assert!(place < PLACE_LIMIT && speed < SPEED_LIMIT);
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_moving_platform_carries_a_box_on_device() {
    // Friction brings the box up to speed first.
    let way = SPEED - SPEED * SPEED / (2.0 * FRICTION * GRAVITY);
    compare("platform", way, 60, || {
        scene(
            Vec3::new(2.0, 0.05, 1.0),
            Vec3::Y * 0.5,
            Vec3::Y * (0.55 + 0.1),
        )
    });
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_moving_body_pushes_a_box_on_device() {
    compare("pusher", SPEED, 0, || {
        scene(
            Vec3::new(0.05, 0.1, 0.3),
            Vec3::new(-0.15, 0.11, 0.0),
            Vec3::Y * 0.1,
        )
    });
}
