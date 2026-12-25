//! The barrier solve's conjugate gradients on a stiff cantilever, preconditioned by the
//! diagonal 3x3 blocks of each vertex.

use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{Contacts, ModelBuilder};
use molla_solvers::{BarrierSolver, Solver};

/// Newton and conjugate-gradient iterations of 120 steps of an 8 x 8 sheet clamped along two
/// columns, its stretch springs at 2e5 N/m and its bending springs at 1e8 N/m, and the sag of
/// its free edge.
fn cantilever() -> (usize, usize, Real) {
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
    let (mut newton, mut cg) = (0, 0);
    for _ in 0..120 {
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 240.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
        newton += solver.last_newton_iters;
        cg += solver.last_cg_iters;
    }
    let q = a.particle_q.host().unwrap();
    let sag = 1.5 - (0..8).map(|row| q[row * 8 + 7].y).sum::<Real>() / 8.0;
    (newton, cg, sag)
}

/// The stiff springs make the Hessian's diagonal blocks far from the mass the plain diagonal
/// preconditioner uses; the vertex blocks keep the gradients under 200 iterations per Newton
/// iteration while the sheet swings down.
#[test]
fn vertex_blocks_keep_conjugate_gradients_short() {
    let (newton, cg, sag) = cantilever();
    let per_newton = cg as Real / newton as Real;
    eprintln!("{newton} Newton, {cg} CG iterations: {per_newton:.1} per Newton, sag {sag:.4}");
    assert!(sag > 0.2, "the sheet sags only {sag}");
    assert!(
        per_newton < 200.0,
        "{per_newton} CG iterations per Newton iteration"
    );
}
