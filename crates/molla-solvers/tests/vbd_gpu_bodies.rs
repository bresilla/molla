//! The GPU VBD backend refuses a free body whose shapes can touch its particles, and steps
//! cloth over a kinematic one.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::WorldId;
use molla_math::{Real, Transform, Vec3};
use molla_sim::{BodyFlags, BodyParams, ClothMaterial, Contacts, ModelBuilder};
use molla_solvers::{Solver, VbdSolver};

const DT: Real = 1.0 / 60.0;

/// One GPU step of a sheet above a box of `mass` with `flags`.
fn step_over_box(flags: u32, mass: Real) -> molla_core::Result<()> {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 1.0e-3, 0.2)?.with_bending(0.0);
    b.add_cloth_sheet(
        Vec3::new(-0.2, 0.5, -0.2),
        Vec3::X * 0.4,
        Vec3::Z * 0.4,
        8,
        8,
        material,
        0.005,
        WorldId(0),
    )?;
    let body = b.add_body(
        BodyParams::new()
            .with_mass(mass)
            .with_flags(flags)
            .with_pose(Transform::from_translation(Vec3::Y * 0.2)),
    );
    b.add_shape_box(body, Vec3::splat(0.1), Transform::IDENTITY)?;
    let mut model = b.build()?;
    let engine = Engine::new_gpu().expect("GPU adapter");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue)?;
    let (mut a, mut next) = (model.state()?, model.state()?);
    a.upload_to_device(&device, &queue)?;
    next.upload_to_device(&device, &queue)?;
    let mut control = model.control();
    let mut contacts = Contacts::with_capacity(1);
    control.upload_to_device(&device, &queue)?;
    contacts.upload_to_device(&device, &queue)?;
    let mut vbd = VbdSolver::new_gpu(&engine, &model)?.with_contact_stiffness(1.0e4);
    vbd.step(&model, &a, &control, &contacts, DT, &mut next)
}

#[test]
fn a_free_box_under_gpu_cloth_is_refused_by_name() {
    let error = step_over_box(BodyFlags::DYNAMIC, 1.0)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("does not move free bodies: body 0"),
        "{error}"
    );
}

#[test]
fn a_kinematic_box_under_gpu_cloth_steps() {
    step_over_box(BodyFlags::KINEMATIC, 0.0).unwrap();
}
