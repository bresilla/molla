//! The barrier solve's conjugate gradients on a stiff cantilever, preconditioned by the
//! diagonal 3x3 blocks of each vertex, and on a cube caught by a pinned sheet, preconditioned by
//! its 12x12 affine block.

use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{Contacts, ModelBuilder};
use molla_solvers::barrier_contact::{BarrierParams, BarrierShell, BarrierSpring};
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

/// Newton and conjugate-gradient iterations of a 0.1 m affine cube of 14 proxies, 0.7 kg,
/// dropped onto a 9 x 9 sheet of 800 N/m springs pinned along its rim and resting there for
/// 1 s, and the cube's final height.
fn cube_on_cloth() -> (usize, usize, Real) {
    let (n, span) = (9, 0.4);
    let spacing = span / (n - 1) as Real;
    let mut positions = Vec::new();
    for j in 0..n {
        for i in 0..n {
            positions.push(Vec3::new(
                i as Real * spacing - span / 2.0,
                0.0,
                j as Real * spacing - span / 2.0,
            ));
        }
    }
    let idx = |i: usize, j: usize| (j * n + i) as u32;
    let mut triangles = Vec::new();
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            triangles.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
            triangles.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
        }
    }
    let mut springs = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for t in &triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if seen.insert((a.min(b), a.max(b))) {
                springs.push(BarrierSpring {
                    a,
                    b,
                    rest: (positions[a as usize] - positions[b as usize]).length(),
                    k: 800.0,
                });
            }
        }
    }
    let masses = vec![0.02; positions.len()];
    let mut shell = BarrierShell::new(
        positions,
        masses,
        springs,
        Vec::new(),
        BarrierParams::default(),
    )
    .unwrap();
    let rim: Vec<usize> = (0..n * n)
        .filter(|k| k % n == 0 || k / n == 0 || k % n == n - 1 || k / n == n - 1)
        .collect();
    shell.pin_vertices(&rim);
    let mut proxies = Vec::new();
    for corner in 0..8 {
        let sign = |bit: usize| if corner & bit == 0 { -0.05 } else { 0.05 };
        proxies.push(Vec3::new(sign(1), 0.06 + sign(2), sign(4)));
    }
    for axis in 0..3 {
        for side in [-0.05, 0.05] {
            let mut p = Vec3::new(0.0, 0.06, 0.0);
            p[axis] += side;
            proxies.push(p);
        }
    }
    let proxy_masses = vec![0.05; proxies.len()];
    let body = shell.add_affine_body(proxies, proxy_masses, 1.0e5);
    shell = shell.with_triangles(triangles);
    let (mut newton, mut cg) = (0, 0);
    for _ in 0..240 {
        let stats = shell.step(1.0 / 240.0).unwrap();
        newton += stats.newton_iters;
        cg += stats.cg_iters;
    }
    (newton, cg, shell.affine_bodies[body].p.y)
}

/// The cube's 12 coordinates couple through the contact barriers at its proxies; its affine
/// block keeps the conjugate gradients short while the sheet catches it.
#[test]
fn affine_blocks_keep_conjugate_gradients_short() {
    let (newton, cg, height) = cube_on_cloth();
    let per_newton = cg as Real / newton as Real;
    eprintln!(
        "{newton} Newton, {cg} CG iterations: {per_newton:.1} per Newton, height {height:.4}"
    );
    assert!(height > -0.2 && height < 0.04, "the cube rests at {height}");
    assert!(
        per_newton < 50.0,
        "{per_newton} CG iterations per Newton iteration"
    );
}
