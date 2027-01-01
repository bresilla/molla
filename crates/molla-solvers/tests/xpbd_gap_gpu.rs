//! A contact found ahead of time must not stop a body before it touches,
//! on the GPU XPBD kernel.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_geometry::CollisionPipeline;
use molla_math::{Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, ModelBuilder};
use molla_solvers::{Solver, XpbdSolver};

const RADIUS: Real = 0.1;
const GAP: Real = 0.03;
const DT: Real = 1.0 / 60.0;

/// A ball falling at 3 m/s from a gap of 30 mm meets the floor within one
/// step of 1/60 s in eight substeps, and stays on it.
#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_falling_ball_reaches_the_floor_it_was_warned_of_on_device() {
    let engine = Engine::new_gpu().expect("GPU adapter required");
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.0);
    b.set_default_friction(0.0).unwrap();
    b.set_default_restitution(0.0).unwrap();
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia::sphere(1.0, RADIUS))
            .with_position(Vec3::new(0.0, RADIUS + GAP, 0.0)),
    );
    b.add_shape_sphere(body, RADIUS, Transform::IDENTITY)
        .unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let mut model = b.build().unwrap();
    model.upload_to_device(device, queue).unwrap();
    let mut before = model.state().unwrap();
    let mut after = model.state().unwrap();
    before.body_qd.host_mut().unwrap()[0].linear = Vec3::new(0.0, -3.0, 0.0);
    before.upload_to_device(device, queue).unwrap();
    after.upload_to_device(device, queue).unwrap();
    let mut control = model.control();
    control.upload_to_device(device, queue).unwrap();
    let mut contacts = Contacts::with_capacity(16);
    let mut pipeline = CollisionPipeline::new();
    pipeline.set_speculative_time(DT);
    pipeline.collide(&model, &before, &mut contacts).unwrap();
    assert_eq!(contacts.count, 1, "the look-ahead finds the floor");
    contacts.upload_to_device(device, queue).unwrap();
    XpbdSolver::new_gpu(&engine, 1)
        .unwrap()
        .with_substeps(8)
        .step(&model, &before, &control, &contacts, DT, &mut after)
        .unwrap();
    after.download_from_device(device, queue).unwrap();
    let gap = after.body_q.host().unwrap()[0].position.y - RADIUS;
    assert!(gap.abs() < 1e-6, "the ball ends {gap} m above the floor");
}
