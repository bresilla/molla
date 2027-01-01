//! A box at rest below the friction angle stays where it is, on the
//! device as on the processor.

#![cfg(feature = "gpu")]

#[path = "common/xpbd_twin.rs"]
mod xpbd_twin;

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::{BodyParams, Model, ModelBuilder};
use xpbd_twin::{DT, run};

/// Slope of the ground; friction 0.5 holds up to 26.6 degrees.
const SLOPE: Real = 20.0;
const FRICTION: Real = 0.5;
const SIDE: Real = 0.2;
/// Longest way of the box in five seconds, after a tenth of a second to settle.
const LIMIT: Real = 1e-3;

/// A cube of 1 kg on a sloping plane.
fn scene() -> Model {
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.0);
    b.set_linear_damping(0.0);
    b.set_default_friction(FRICTION).unwrap();
    b.set_default_restitution(0.0).unwrap();
    let turn = Quat::from_rotation_z(SLOPE.to_radians());
    b.add_shape_plane(BodyId::NONE, turn * Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let body = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(SIDE * SIDE / 6.0)))
            .with_pose(Transform::new(turn * Vec3::Y * (0.5 * SIDE), turn)),
    );
    b.add_shape_box(body, Vec3::splat(0.5 * SIDE), Transform::IDENTITY)
        .unwrap();
    b.build().unwrap()
}

fn stays(substeps: usize) {
    let engine = Engine::new_gpu().expect("GPU adapter");
    let steps = (5.1 / DT) as usize;
    let settled = (0.1 / DT) as usize;
    let mut moved = Vec::new();
    for (name, engine) in [("processor", None), ("card", Some(&engine))] {
        let track = run(engine, scene(), &[], steps, substeps);
        let start = track[settled][0].0.position;
        let ways = track[settled..]
            .iter()
            .map(|s| (s[0].0.position - start).length());
        let way = ways.fold(0.0, Real::max);
        println!("{substeps} substeps, {name}: {:.4} mm", way * 1e3);
        moved.push(way);
    }
    assert!(moved.iter().all(|&way| way < LIMIT), "{moved:?}");
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_box_on_a_slope_stays_on_device() {
    stays(1);
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_box_on_a_slope_stays_with_substeps_on_device() {
    stays(4);
}
