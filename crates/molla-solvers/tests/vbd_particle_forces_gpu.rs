//! Particle forces on the GPU VBD backend: refused by name while any is set, and a sheet
//! with none steps as before.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{ClothMaterial, Contacts, ModelBuilder};
use molla_solvers::{Solver, VbdSolver};

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu P=molla-solvers T=vbd_particle_forces_gpu"]
fn gpu_refuses_particle_forces_by_name() {
    let engine = Engine::new_gpu().expect("GPU adapter");
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 1.0e-3, 0.2).unwrap();
    b.add_cloth_sheet(
        Vec3::ZERO,
        Vec3::X * 0.1,
        Vec3::Z * 0.1,
        3,
        3,
        material,
        0.0,
        WorldId(0),
    )
    .unwrap();
    let mut model = b.build().unwrap();
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    let (mut a, mut next) = (model.state().unwrap(), model.state().unwrap());
    let mut control = model.control();
    a.upload_to_device(&device, &queue).unwrap();
    next.upload_to_device(&device, &queue).unwrap();
    control.upload_to_device(&device, &queue).unwrap();
    let contacts = Contacts::with_capacity(1);
    let mut solver = VbdSolver::new_gpu(&engine, &model).unwrap();
    let dt: Real = 1.0 / 60.0;
    solver
        .step(&model, &a, &control, &contacts, dt, &mut next)
        .unwrap();
    a.particle_f.host_mut().unwrap()[4] = Vec3::new(0.0, -1.0, 0.0);
    let error = solver
        .step(&model, &a, &control, &contacts, dt, &mut next)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("particle forces"),
        "the GPU step took a particle force: {error}"
    );
}
