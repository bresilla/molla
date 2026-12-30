//! Particle forces in CPU VBD: a free sheet whose every particle carries the same acceleration
//! as force over mass moves as one, gaining that acceleration times the step each step.

use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{ClothMaterial, Contacts, Model, ModelBuilder};
use molla_solvers::{Solver, VbdSolver};

const STEP: Real = 1.0 / 60.0;

/// A free 3 by 3 sheet 10 cm on a side without gravity.
fn sheet() -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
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
    b.build().unwrap()
}

#[test]
fn forces_in_proportion_to_mass_accelerate_a_free_sheet_as_one() {
    let model = sheet();
    let accel = Vec3::new(1.0, 2.0, -3.0);
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let mass = model.particle_mass.host().unwrap().to_vec();
    for s in [&mut a, &mut b] {
        for (f, m) in s.particle_f.host_mut().unwrap().iter_mut().zip(&mass) {
            *f = accel * *m;
        }
    }
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut solver = VbdSolver::new_cpu().with_iterations(4);
    for step in 1..=20 {
        Solver::step(&mut solver, &model, &a, &control, &contacts, STEP, &mut b).unwrap();
        std::mem::swap(&mut a, &mut b);
        let expected = accel * (STEP * Real::from(step));
        for v in a.particle_qd.host().unwrap() {
            assert!(
                (*v - expected).length() <= 1.0e-12 * expected.length(),
                "step {step}: velocity {v:?}, not {expected:?}"
            );
        }
    }
}
