//! VBD finite-element cloth against plate and membrane theory.

use molla_core::WorldId;
use molla_math::constitutive::dihedral_angle_gradient;
use molla_math::{Real, Vec3};
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Model, ModelBuilder};
use molla_solvers::{Solver, VbdSolver};

const G: Real = molla_math::GRAVITY;

fn settle(model: &Model, solver: &mut VbdSolver, steps: usize, dt: Real) -> Vec<Vec3> {
    let mut a = model.state().unwrap();
    let mut b = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(1);
    for _ in 0..steps {
        Solver::step(solver, model, &a, &control, &contacts, dt, &mut b).unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a.particle_q.host().unwrap().to_vec()
}

fn sheet(
    b: &mut ModelBuilder,
    length: Real,
    width: Real,
    nx: u32,
    ny: u32,
    material: ClothMaterial,
    v_axis: Vec3,
) -> ClothGrid {
    b.add_cloth_sheet(Vec3::ZERO, Vec3::X * length, v_axis * width, nx, ny, material, 0.0, WorldId(0))
        .unwrap()
}

const STRIP_LENGTH: Real = 0.2;
const STRIP_DENSITY: Real = 0.2;
const STRIP_RIGIDITY: Real = 0.02;

/// Strip of `segments` free cells beyond two pinned columns, three rows wide.
fn cantilever_strip(segments: u32) -> (Model, ClothGrid) {
    let cell = STRIP_LENGTH / segments as Real;
    let material = ClothMaterial::neo_hookean(1.0e5, 0.0, 1.0e-3, STRIP_DENSITY)
        .unwrap()
        .with_bending(STRIP_RIGIDITY);
    let mut b = ModelBuilder::new();
    b.set_linear_damping(8.0);
    let nx = segments + 2;
    let grid = sheet(&mut b, cell * (nx - 1) as Real, 2.0 * cell, nx, 3, material, Vec3::Z);
    for iy in 0..3 {
        b.pin_particle(grid.particle(0, iy));
        b.pin_particle(grid.particle(1, iy));
    }
    (b.build().unwrap(), grid)
}

/// Euler-Bernoulli tip deflection `q L^4 / (8 D)` per unit width.
fn cantilever_theory() -> Real {
    STRIP_DENSITY * G * STRIP_LENGTH.powi(4) / (8.0 * STRIP_RIGIDITY)
}

fn tip(q: &[Vec3], grid: &ClothGrid) -> Real {
    -(0..grid.ny).map(|iy| q[grid.particle(grid.nx - 1, iy) as usize].y).sum::<Real>() / grid.ny as Real
}

fn solve_dense(mut a: Vec<Vec<Real>>, mut b: Vec<Real>) -> Vec<Real> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        x[c] = (b[c] - (c + 1..n).map(|k| a[c][k] * x[k]).sum::<Real>()) / a[c][c];
    }
    x
}

/// Small-deflection static equilibrium of the model's bending energy under gravity.
fn linear_static_deflection(model: &Model) -> Vec<Vec3> {
    let q = model.initial_particle_q.host().unwrap().to_vec();
    let inv_mass = model.particle_inv_mass.host().unwrap();
    let mass = model.particle_mass.host().unwrap();
    let ids = model.hinge_indices.host().unwrap();
    let diagonal = model.hinge_stiffness.host().unwrap();
    let offsets = model.hinge_coupling_offsets.host().unwrap();
    let others = model.hinge_coupling_hinges.host().unwrap();
    let coupling = model.hinge_coupling_stiffness.host().unwrap();
    let free: Vec<usize> = (0..q.len()).filter(|&v| inv_mass[v] > 0.0).collect();
    let slot = |v: u32| free.iter().position(|&f| f == v as usize);
    let gradient = |h: usize| dihedral_angle_gradient(std::array::from_fn(|i| q[ids[4 * h + i] as usize])).unwrap().1;
    let mut k = vec![vec![0.0; free.len()]; free.len()];
    let mut add = |a: usize, b: usize, stiffness: Real| {
        let (ga, gb) = (gradient(a), gradient(b));
        for i in 0..4 {
            for j in 0..4 {
                if let (Some(r), Some(c)) = (slot(ids[4 * a + i]), slot(ids[4 * b + j])) {
                    k[r][c] += stiffness * ga[i].y * gb[j].y;
                }
            }
        }
    };
    for h in 0..model.hinge_count {
        add(h, h, diagonal[h]);
        for c in offsets[h] as usize..offsets[h + 1] as usize {
            add(h, others[c] as usize, coupling[c]);
        }
    }
    let rhs: Vec<Real> = free.iter().map(|&v| -mass[v] * G).collect();
    let u = solve_dense(k, rhs);
    let mut out = q;
    for (&v, du) in free.iter().zip(u) {
        out[v].y += du;
    }
    out
}

/// The plate discretisation converges to the Euler-Bernoulli cantilever at first order.
#[test]
fn plate_bending_converges_to_cantilever_theory() {
    let errors: Vec<Real> = [10u32, 20, 40]
        .iter()
        .map(|&segments| {
            let (model, grid) = cantilever_strip(segments);
            let deflection = tip(&linear_static_deflection(&model), &grid);
            let error = deflection / cantilever_theory() - 1.0;
            eprintln!("{segments} cells: static tip {deflection:.5} m, theory {:.5} m, error {:.2}%", cantilever_theory(), error * 100.0);
            error
        })
        .collect();
    assert!(errors[2].abs() < 0.10, "40-cell strip off by {:.2}%", errors[2] * 100.0);
    assert!(errors[1].abs() < 0.6 * errors[0].abs() && errors[2].abs() < 0.6 * errors[1].abs(), "{errors:?}");
}

/// VBD settles the clamped strip at the static equilibrium of its plate energy.
#[test]
fn vbd_cantilever_settles_at_static_equilibrium() {
    let (model, grid) = cantilever_strip(10);
    let expected = tip(&linear_static_deflection(&model), &grid);
    let mut solver = VbdSolver::new_cpu().with_iterations(20).with_substeps(40);
    let deflection = tip(&settle(&model, &mut solver, 120, 1.0 / 60.0), &grid);
    let error = (deflection - expected).abs() / expected;
    eprintln!(
        "VBD tip {deflection:.5} m, static {expected:.5} m, error {:.2}%, plate theory {:.5} m",
        error * 100.0,
        cantilever_theory()
    );
    assert!(error < 0.03, "VBD tip {deflection} vs static {expected}");
}

/// Sheet hanging from its top edge: elongation `rho_A g L^2 / (2 E t)` for `nu = 0`.
#[test]
fn hanging_membrane_elongation_matches_linear_theory() {
    let (length, width, nx, ny) = (0.1, 0.3, 4u32, 16u32);
    let (youngs, thickness, areal_density) = (2.0e4, 1.0e-3, 0.5);
    let material = ClothMaterial::neo_hookean(youngs, 0.0, thickness, areal_density)
        .unwrap()
        .with_bending(0.0);
    let mut b = ModelBuilder::new();
    b.set_linear_damping(6.0);
    let grid = sheet(&mut b, length, width, nx, ny, material, -Vec3::Y);
    for ix in 0..nx {
        b.pin_particle(grid.particle(ix, 0));
    }
    let model = b.build().unwrap();
    assert_eq!(model.hinge_count, 0);
    let mut solver = VbdSolver::new_cpu().with_iterations(30);
    let q = settle(&model, &mut solver, 600, 1.0 / 120.0);

    let expected = areal_density * G * width * width / (2.0 * youngs * thickness);
    let bottom = -(0..nx).map(|ix| q[grid.particle(ix, ny - 1) as usize].y).sum::<Real>() / nx as Real;
    let elongation = bottom - width;
    let error = (elongation - expected).abs() / expected;
    eprintln!("hanging sheet elongation {elongation:.5} m, theory {expected:.5} m, error {:.2}%", error * 100.0);
    assert!(error < 0.10, "elongation {elongation} vs theory {expected}");
}

/// A very soft sheet with a 5% stretch cap never exceeds the cap on any edge.
#[test]
fn stretch_limit_caps_soft_cloth_edges() {
    let material = ClothMaterial::neo_hookean(200.0, 0.3, 1.0e-3, 0.3)
        .unwrap()
        .with_max_stretch(0.05);
    let mut b = ModelBuilder::new();
    b.set_linear_damping(1.0);
    let grid = sheet(&mut b, 0.3, 0.3, 8, 8, material, -Vec3::Y);
    for ix in 0..8 {
        b.pin_particle(grid.particle(ix, 0));
    }
    let model = b.build().unwrap();
    assert_eq!(model.stretch_limit_count, 7 * 8 * 2 + 7 * 7);
    let rest0 = model.initial_particle_q.host().unwrap().to_vec();
    let mut solver = VbdSolver::new_cpu().with_iterations(10);
    let q = settle(&model, &mut solver, 240, 1.0 / 120.0);
    let ids = model.stretch_limit_indices.host().unwrap();
    let mut worst: Real = 0.0;
    for e in ids.chunks_exact(2) {
        let (a, b) = (e[0] as usize, e[1] as usize);
        let strain = (q[b] - q[a]).length() / (rest0[b] - rest0[a]).length() - 1.0;
        worst = worst.max(strain);
    }
    eprintln!("worst edge strain with 5% cap: {:.3}%", worst * 100.0);
    assert!(worst < 0.05 + 1.0e-3, "edge strain {worst} exceeds cap");
}

/// A stiff 48-particle cable keeps every segment within its `max_stretch` under VBD.
#[test]
fn vbd_cable_respects_max_stretch() {
    let n = 48u32;
    let mut b = ModelBuilder::new();
    let ids: Vec<u32> = (0..n)
        .map(|i| b.add_particle(Vec3::new(0.02 * i as Real, 1.0, 0.0), 0.01, 0.005, WorldId(0)))
        .collect();
    b.pin_particle(ids[0]);
    b.add_cable(&ids, 5.0e5, 0.002);
    let model = b.build().unwrap();
    assert_eq!(model.stretch_limit_count, (n - 1) as usize);
    let mut solver = VbdSolver::new_cpu().with_iterations(12);
    let q = settle(&model, &mut solver, 480, 1.0 / 240.0);
    let worst = ids
        .windows(2)
        .map(|w| (q[w[1] as usize] - q[w[0] as usize]).length() / 0.02 - 1.0)
        .fold(0.0, Real::max);
    eprintln!("worst cable segment strain with 0.2% cap: {:.4}%", worst * 100.0);
    assert!(worst < 0.002 + 2.0e-4, "segment strain {worst} exceeds cap");
}
