//! The VBD start: free bodies fall as a free particle does at any stiffness, and a clamped
//! cantilever settles at its converged sag at any bending stiffness on a fixed budget.

use molla_core::WorldId;
use molla_math::{GRAVITY, Real, Vec3};
use molla_sim::{Contacts, Model, ModelBuilder, TetMaterial};
use molla_solvers::{Solver, VbdSolver};

const DT: Real = 1.0 / 240.0;

fn simulate(model: &Model, solver: &mut VbdSolver, steps: usize) -> Vec<Vec3> {
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    for _ in 0..steps {
        Solver::step(solver, model, &a, &control, &contacts, DT, &mut b).unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a.particle_q.host().unwrap().to_vec()
}

fn cube_to_six_tets(c: [u32; 8]) -> [[u32; 4]; 6] {
    [
        [c[0], c[1], c[3], c[7]],
        [c[0], c[3], c[2], c[7]],
        [c[0], c[2], c[6], c[7]],
        [c[0], c[6], c[4], c[7]],
        [c[0], c[4], c[5], c[7]],
        [c[0], c[5], c[1], c[7]],
    ]
}

/// A 4 x 4 x 4 particle tet cube, 0.15 m wide, 1 m up.
fn tet_cube(young: Real) -> Model {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.0);
    let (nx, dx): (u32, Real) = (4, 0.05);
    for k in 0..nx {
        for j in 0..nx {
            for i in 0..nx {
                let p = Vec3::new(i as Real, j as Real + 20.0, k as Real) * dx;
                b.add_particle(p, 0.05, dx * 0.4, WorldId(0));
            }
        }
    }
    let at = |i: u32, j: u32, k: u32| (k * nx + j) * nx + i;
    let mut tets = Vec::new();
    for k in 0..nx - 1 {
        for j in 0..nx - 1 {
            for i in 0..nx - 1 {
                tets.extend_from_slice(&cube_to_six_tets([
                    at(i, j, k),
                    at(i + 1, j, k),
                    at(i, j + 1, k),
                    at(i + 1, j + 1, k),
                    at(i, j, k + 1),
                    at(i + 1, j, k + 1),
                    at(i, j + 1, k + 1),
                    at(i + 1, j + 1, k + 1),
                ]));
            }
        }
    }
    let materials = vec![TetMaterial::neo_hookean(young, 0.3).unwrap()];
    let index = vec![0; tets.len()];
    b.add_tet_mesh_per_material(&tets, &materials, &index, None)
        .unwrap();
    b.build().unwrap()
}

/// An 8 x 8 spring sheet in a vertical plane, stretch stiffness 1e7 N/m.
fn edge_on_sheet() -> Model {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.0);
    b.add_cloth_grid_with_bending(
        Vec3::new(0.0, 5.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.7, 0.0),
        8,
        8,
        0.04,
        0.02,
        1.0e-7,
        0.05,
        1.0e-7,
        WorldId(0),
    );
    b.build().unwrap()
}

/// Tet cubes of Young's modulus 2e5 and 1e9 Pa and a stiff sheet held edge-on to gravity drop,
/// at 8 and 32 iterations, the implicit Euler distance of a free particle, g dt² n (n + 1) / 2
/// after n steps.
#[test]
fn stiff_bodies_fall_like_a_free_particle() {
    let steps = 60;
    let exact = GRAVITY * DT * DT * (steps * (steps + 1)) as Real / 2.0;
    let bodies = [
        ("soft cube", tet_cube(2.0e5)),
        ("stiff cube", tet_cube(1.0e9)),
        ("edge-on sheet", edge_on_sheet()),
    ];
    for (name, model) in &bodies {
        let rest = model.state().unwrap().particle_q.host().unwrap().to_vec();
        for iterations in [8, 32] {
            let mut solver = VbdSolver::new_cpu().with_iterations(iterations);
            let q = simulate(model, &mut solver, steps);
            let drop = rest.iter().zip(&q).map(|(r, p)| r.y - p.y).sum::<Real>() / q.len() as Real;
            let share = drop / exact;
            eprintln!("{name} at {iterations} iterations falls {share:.9} of a free particle");
            assert!(
                (share - 1.0).abs() < 1.0e-9,
                "{name} at {iterations} iterations falls {share} of a free particle"
            );
        }
    }
}

/// An 8 x 8 sheet with two clamped columns.
fn clamped_cantilever(bending: Real) -> Model {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(2.0);
    let (first, _, _) = b.add_cloth_grid_with_bending(
        Vec3::new(0.0, 1.5, -0.35),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.7),
        8,
        8,
        0.04,
        0.02,
        5.0e-6,
        0.05,
        bending,
        WorldId(0),
    );
    for row in 0..8 {
        b.pin_particle(first + row * 8);
        b.pin_particle(first + row * 8 + 1);
    }
    b.build().unwrap()
}

/// Mean drop of the free edge after 6 s.
fn settled_sag(bending: Real, iterations: usize, substeps: usize) -> Real {
    let model = clamped_cantilever(bending);
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(iterations)
        .with_substeps(substeps)
        .with_max_spring_stiffness(1.0e10);
    let q = simulate(&model, &mut solver, 1440);
    1.5 - (0..8).map(|row| q[row * 8 + 7].y).sum::<Real>() / 8.0
}

/// Bending compliance and settled sag of the clamped cantilever at 400 iterations x 8 substeps.
const CONVERGED: [(Real, Real); 8] = [
    (1.0e-3, 0.76776),
    (1.0e-4, 0.62569),
    (1.0e-5, 0.43115),
    (1.0e-6, 0.34899),
    (3.0e-7, 0.33847),
    (1.0e-7, 0.33532),
    (3.0e-8, 0.33421),
    (1.0e-8, 0.33388),
];

/// The clamped cantilever sags within 2% of `CONVERGED` from compliance 1e-3 to 3e-8 at 12
/// iterations and to 1e-8 at 24, and the error moves by under 2% between neighbouring
/// compliances. The largest block ratio dt² ĝᵀKĝ / m of a run grows from 407 at 1e-3 to 8.9e3
/// at 1e-7, 2.9e4 at 3e-8 and 8.6e4 at 1e-8. It passes for SEED_STIFFNESS 3 to 100 and fails at
/// 1 and 300.
#[test]
fn clamped_cantilever_settles_at_the_converged_sag_across_stiffness() {
    for pair in CONVERGED.windows(2) {
        assert!(pair[1].1 < pair[0].1, "stiffer sags less: {pair:?}");
    }
    for (iterations, count) in [(12, 7), (24, 8)] {
        let mut previous: Option<Real> = None;
        for &(bending, converged) in &CONVERGED[..count] {
            let sag = settled_sag(bending, iterations, 1);
            let error = sag / converged - 1.0;
            eprintln!(
                "compliance {bending:e} at {iterations} iterations: sag {sag:.5} m, converged \
                 {converged:.5} m, error {error:+.4}"
            );
            assert!(
                error.abs() < 0.02,
                "compliance {bending:e} at {iterations} iterations sags {sag}, not {converged}"
            );
            if let Some(last) = previous {
                assert!(
                    (error - last).abs() < 0.02,
                    "the error jumps from {last} to {error} at compliance {bending:e}"
                );
            }
            previous = Some(error);
        }
    }
}

/// `CONVERGED` holds at 400 iterations x 8 substeps.
#[test]
#[ignore]
fn converged_cantilever_sags_match_the_table() {
    for &(bending, converged) in &CONVERGED {
        let sag = settled_sag(bending, 400, 8);
        eprintln!("compliance {bending:e}: converged sag {sag:.5} m");
        assert!(
            (sag - converged).abs() < 1.0e-4,
            "{bending:e}: {sag} against {converged}"
        );
    }
}
