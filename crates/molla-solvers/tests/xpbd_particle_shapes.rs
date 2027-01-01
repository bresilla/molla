//! XPBD particles against the model's collision shapes on the CPU.

use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sim::{Contacts, Model, ModelBuilder};
use molla_solvers::{Solver, XpbdSolver};

fn fall(model: &Model, steps: usize) -> Vec3 {
    let mut a = model.state().unwrap();
    let mut b = model.state().unwrap();
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut solver = XpbdSolver::new_cpu();
    for _ in 0..steps {
        Solver::step(
            &mut solver,
            model,
            &a,
            &control,
            &contacts,
            1.0 / 120.0,
            &mut b,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a.particle_q.host().unwrap()[0]
}

#[test]
fn particles_rest_on_shapes_and_fall_freely_without_them() {
    let radius: Real = 0.02;
    let mut b = ModelBuilder::new();
    b.add_particle(Vec3::new(0.0, 1.5, 0.0), 0.1, radius, WorldId(0));
    b.add_shape_box(
        BodyId::NONE,
        Vec3::splat(0.5),
        Transform::from_translation(Vec3::Y * 0.5),
    )
    .unwrap();
    let on_box = fall(&b.build().unwrap(), 240);
    assert!(
        (on_box.y - (1.0 + radius)).abs() < 1.0e-3,
        "particle must rest on the box: {on_box:?}"
    );

    let mut b = ModelBuilder::new();
    b.add_particle(Vec3::new(0.0, 0.5, 0.0), 0.1, radius, WorldId(0));
    let free = fall(&b.build().unwrap(), 120);
    assert!(free.y < -3.0, "no shape means no floor: {free:?}");

    let mut b = ModelBuilder::new();
    b.add_particle(Vec3::new(0.0, 1.0, 0.0), 0.1, radius, WorldId(0));
    b.add_shape_capsule(BodyId::NONE, 0.2, 0.3, Transform::IDENTITY)
        .unwrap();
    let on_capsule = fall(&b.build().unwrap(), 240);
    assert!(
        (on_capsule.y - (0.5 + radius)).abs() < 1.0e-3,
        "particle must rest on the capsule: {on_capsule:?}"
    );
}
