//! The momentum of a free fold against the net force the solve leaves on it.

#[path = "../../tests/common/self_fold.rs"]
#[allow(dead_code)]
mod self_fold;

use super::VbdSolver;
use crate::Solver;
use crate::math::{Real, Vec3};
use crate::sim::Contacts;

/// The free fold with 10, 20 and 40 iterations: every step changes the momentum by minus the
/// impulse of the net forces left at the end positions, to round-off of the forces behind it,
/// whatever the iterations leave unbalanced.
#[test]
fn free_fold_changes_momentum_by_the_unbalanced_impulse() {
    for iterations in [10, 20, 40] {
        let model = self_fold::free_fold();
        let mass: Vec<Real> = model
            .particle_inv_mass
            .host()
            .unwrap()
            .iter()
            .map(|w| if *w > 0.0 { 1.0 / *w } else { 0.0 })
            .collect();
        let momentum = |qd: &[Vec3]| -> Vec3 { qd.iter().zip(&mass).map(|(v, m)| *v * *m).sum() };
        let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
        self_fold::launch(&mut a, 1.0);
        let (control, contacts) = (model.control(), Contacts::with_capacity(8));
        let mut solver = VbdSolver::new_cpu()
            .with_iterations(iterations)
            .with_contact_stiffness(1.0e3)
            .with_vt_contact_margin(0.01);
        let (mut worst, mut largest): (Real, Real) = (0.0, 0.0);
        for step in 0..60 {
            let before = momentum(a.particle_qd.host().unwrap());
            solver.audit = Some((Vec3::ZERO, 0.0));
            Solver::step(
                &mut solver,
                &model,
                &a,
                &control,
                &contacts,
                1.0 / 120.0,
                &mut b,
            )
            .unwrap();
            std::mem::swap(&mut a, &mut b);
            let (unbalanced, scale) = solver.audit.unwrap();
            let change = momentum(a.particle_qd.host().unwrap()) - before;
            let off = (change + unbalanced).length();
            worst = worst.max(off / scale);
            largest = largest.max(change.length());
            assert!(
                off <= 1.0e-10 * scale,
                "{iterations} iterations, step {step}: momentum changed by {change:?}, the \
                 unbalanced impulse is {unbalanced:?} of {scale} N s"
            );
        }
        eprintln!(
            "free fold momentum, {iterations} iterations: largest change {largest:.3e} N s, off \
             the unbalanced impulse by at most {worst:.1e} of the forces"
        );
    }
}
