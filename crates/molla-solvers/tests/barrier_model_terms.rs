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
    let material = ClothMaterial::neo_hookean(1.0e6, 0.3, 1.0e-3, 0.2).unwrap();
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
    let message = rejection(sheet);
    assert!(
        message.contains("cloth membranes") && message.contains("bending hinges"),
        "{message}"
    );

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
