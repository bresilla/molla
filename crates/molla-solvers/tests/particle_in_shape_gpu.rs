//! A particle caught on a middle plane of a box, or on the axis of a
//! cylinder, leaves it on the device the way it does on the processor.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sim::{Contacts, Model, ModelBuilder};
use molla_solvers::{Solver, VbdSolver, XpbdSolver};

const DT: Real = 1.0 / 240.0;
/// Largest distance between the particle on both backends after one step.
const LIMIT: Real = 1e-5;

enum Shape {
    Box(Vec3),
    Cylinder { half: Real, radius: Real },
}

fn model(shape: &Shape, at: Vec3) -> Model {
    let mut b = ModelBuilder::new();
    b.add_particle(at, 0.1, 0.01, WorldId(0));
    match *shape {
        Shape::Box(half) => b.add_shape_box(BodyId::NONE, half, Transform::IDENTITY),
        Shape::Cylinder { half, radius } => {
            b.add_shape_cylinder(BodyId::NONE, half, radius, Transform::IDENTITY)
        }
    }
    .unwrap();
    b.build().unwrap()
}

/// Place of the particle after one step of `solver`.
fn step(engine: Option<&Engine>, solver: &mut dyn Solver, model: &Model) -> Vec3 {
    let (mut now, mut next) = (model.state().unwrap(), model.state().unwrap());
    let mut control = model.control();
    let mut contacts = Contacts::with_capacity(1);
    let gpu = engine.map(|e| (e.device().unwrap(), e.queue().unwrap()));
    if let Some((device, queue)) = gpu {
        now.upload_to_device(device, queue).unwrap();
        next.upload_to_device(device, queue).unwrap();
        control.upload_to_device(device, queue).unwrap();
        contacts.upload_to_device(device, queue).unwrap();
    }
    solver
        .step(model, &now, &control, &contacts, DT, &mut next)
        .unwrap();
    if let Some((device, queue)) = gpu {
        next.particle_q.download(device, queue).unwrap();
    }
    next.particle_q.host().unwrap()[0]
}

fn compare(name: &str, solvers: impl Fn(Option<&Engine>, &Model) -> Box<dyn Solver>) {
    let engine = Engine::new_gpu().expect("GPU adapter");
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let rod = Shape::Cylinder {
        half: 0.3,
        radius: 0.1,
    };
    let cases = [
        (Shape::Box(Vec3::new(0.1, 0.2, 0.3)), Vec3::ZERO),
        (Shape::Box(Vec3::new(0.3, 0.1, 0.2)), Vec3::ZERO),
        (Shape::Box(Vec3::new(0.3, 0.2, 0.1)), Vec3::ZERO),
        (Shape::Box(Vec3::new(0.1, 0.2, 0.3)), Vec3::Y * 0.05),
        (rod, Vec3::Y * 0.05),
    ];
    let mut apart = Vec::new();
    for (k, (shape, at)) in cases.iter().enumerate() {
        let mut model = model(shape, *at);
        let cpu = step(None, solvers(None, &model).as_mut(), &model);
        model.upload_to_device(device, queue).unwrap();
        let gpu = step(
            Some(&engine),
            solvers(Some(&engine), &model).as_mut(),
            &model,
        );
        println!("{name} {k}: processor {cpu:.6?}, card {gpu:.6?}");
        let gap = (cpu - gpu).length();
        if !(gap < LIMIT) {
            apart.push((k, gap));
        }
    }
    assert!(apart.is_empty(), "{name}: {apart:?}");
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn xpbd_particle_leaves_the_middle_of_a_shape_on_device() {
    compare("xpbd", |engine, _| {
        Box::new(match engine {
            Some(engine) => XpbdSolver::new_gpu(engine, 0).unwrap(),
            None => XpbdSolver::new_cpu(),
        })
    });
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn vbd_particle_leaves_the_middle_of_a_shape_on_device() {
    compare("vbd", |engine, model| {
        Box::new(match engine {
            Some(engine) => VbdSolver::new_gpu(engine, model).unwrap(),
            None => VbdSolver::new_cpu(),
        })
    });
}
