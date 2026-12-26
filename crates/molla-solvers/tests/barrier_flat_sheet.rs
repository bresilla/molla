//! A clamped sheet starting flat: a triangle edge meeting a coplanar triangle only at their
//! shared vertex touches it, and the step goes on.

use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{Contacts, ModelBuilder};
use molla_solvers::{BarrierSolver, Solver};

/// An 8 x 8 sheet clamped along two columns, stiff enough in bending that its free part
/// falls flat at first, steps 48 times at the default tolerance and sags.
#[test]
fn a_flat_clamped_sheet_steps_through_its_coplanar_start() {
    let mut b = ModelBuilder::new();
    let (first, _, _) = b.add_cloth_grid_with_bending(
        Vec3::new(0.0, 1.5, -0.35),
        Vec3::X,
        Vec3::Z * 0.7,
        8,
        8,
        0.04,
        0.02,
        5.0e-6,
        2.0,
        1.0e-8,
        WorldId(0),
    );
    for row in 0..8 {
        b.pin_particle(first + row * 8);
        b.pin_particle(first + row * 8 + 1);
    }
    let model = b.build().unwrap();
    let mut solver = BarrierSolver::new();
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    for step in 0..48 {
        if let Err(e) = Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 240.0,
            &mut s,
        ) {
            panic!("step {step}: {e}");
        }
        std::mem::swap(&mut a, &mut s);
    }
    let q = a.particle_q.host().unwrap();
    let sag = 1.5 - (0..8).map(|row| q[row * 8 + 7].y).sum::<Real>() / 8.0;
    assert!(sag > 0.01, "the free edge dropped {sag}");
}
