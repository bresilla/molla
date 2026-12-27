//! `BarrierSolver` either solves every term of a model as built or refuses the model.

use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{ClothMaterial, Contacts, Model, ModelBuilder};
use molla_solvers::{BarrierSolver, Solver};

fn step(model: &Model) -> molla_core::Result<()> {
    let (input, mut output) = (model.state()?, model.state()?);
    BarrierSolver::new().step(
        model,
        &input,
        &model.control(),
        &Contacts::with_capacity(0),
        1.0 / 240.0,
        &mut output,
    )
}

fn grid(b: &mut ModelBuilder, max_stretch: Real) {
    b.add_cloth_grid(
        Vec3::ZERO,
        Vec3::X * 0.1,
        Vec3::Z * 0.1,
        4,
        4,
        0.01,
        0.002,
        1.0e-3,
        max_stretch,
        WorldId(0),
    );
}

fn rejection(b: ModelBuilder) -> String {
    step(&b.build().unwrap()).unwrap_err().to_string()
}

#[test]
fn terms_without_a_barrier_energy_are_rejected_by_name() {
    let mut plain = ModelBuilder::new();
    grid(&mut plain, 1.5);
    step(&plain.build().unwrap()).unwrap();

    let mut sheet = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e6, 0.3, 1.0e-3, 0.2)
        .unwrap()
        .with_bending(1.0e-4);
    sheet
        .add_cloth_sheet(
            Vec3::ZERO,
            Vec3::X * 0.1,
            Vec3::Z * 0.1,
            4,
            4,
            material,
            0.002,
            WorldId(0),
        )
        .unwrap();
    let sheet = sheet.build().unwrap();
    assert!(sheet.membrane_count > 0 && sheet.hinge_count > 0);
    step(&sheet).unwrap();

    let mut capped = ModelBuilder::new();
    grid(&mut capped, 0.05);
    let message = rejection(capped);
    assert!(message.contains("stretch limits"), "{message}");

    let mut damped = ModelBuilder::new();
    grid(&mut damped, 1.5);
    damped.set_linear_damping(0.5);
    let message = rejection(damped);
    assert!(message.contains("linear_damping"), "{message}");
}

/// A bob hung from a pinned particle by a spring of compliance `compliance`.
fn hung_bob(mass: Real, compliance: Real) -> (Model, usize) {
    let mut b = ModelBuilder::new();
    let top = b.add_particle(Vec3::new(0.0, 1.0, 0.0), 0.0, 0.001, WorldId(0));
    b.pin_particle(top);
    let bob = b.add_particle(Vec3::new(0.0, 0.9, 0.0), mass, 0.001, WorldId(0));
    b.add_distance_constraint(top, bob, 0.1, compliance, 2.0);
    (b.build().unwrap(), bob as usize)
}

#[test]
fn stiff_springs_keep_their_compliance() {
    let (mass, stiffness, h) = (0.01, 1.0e8, 1.0 / 240.0);
    let (model, bob) = hung_bob(mass, 1.0 / stiffness);
    let (input, mut output) = (model.state().unwrap(), model.state().unwrap());
    BarrierSolver::new()
        .step(
            &model,
            &input,
            &model.control(),
            &Contacts::with_capacity(0),
            h,
            &mut output,
        )
        .unwrap();
    let drop = 0.9 - output.particle_q.host().unwrap()[bob].y;
    let exact = mass * molla_math::GRAVITY * h * h / (mass + stiffness * h * h);
    assert!(
        (drop / exact - 1.0).abs() < 1.0e-3,
        "drop {drop:e} m against {exact:e} m"
    );
    let message = step(&hung_bob(mass, 0.0).0).unwrap_err().to_string();
    assert!(message.contains("compliance above zero"), "{message}");
}

/// Bob path of a pendulum released level, its spring stiffness proportional to the bob's mass.
fn pendulum(mass: Real) -> Vec<Vec3> {
    let mut b = ModelBuilder::new();
    let top = b.add_particle(Vec3::new(0.0, 1.0, 0.0), 0.0, 0.001, WorldId(0));
    b.pin_particle(top);
    let bob = b.add_particle(Vec3::new(0.1, 1.0, 0.0), mass, 0.001, WorldId(0));
    b.add_distance_constraint(top, bob, 0.1, 1.0 / (mass * 1.0e4), 2.0);
    let model = b.build().unwrap();
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let mut solver = BarrierSolver::new();
    let mut path = Vec::new();
    for _ in 0..120 {
        solver
            .step(
                &model,
                &a,
                &model.control(),
                &Contacts::with_capacity(0),
                1.0 / 240.0,
                &mut s,
            )
            .unwrap();
        std::mem::swap(&mut a, &mut s);
        path.push(a.particle_q.host().unwrap()[bob as usize]);
    }
    path
}

#[test]
fn pinned_particles_leave_the_newton_tolerance_alone() {
    let (light, heavy) = (pendulum(1.0e-4), pendulum(1.0e-2));
    let apart = light
        .iter()
        .zip(&heavy)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0, Real::max);
    assert!(apart < 1.0e-9, "paths {apart:e} m apart");
}
