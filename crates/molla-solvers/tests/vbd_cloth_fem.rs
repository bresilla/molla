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
    b.add_cloth_sheet(
        Vec3::ZERO,
        Vec3::X * length,
        v_axis * width,
        nx,
        ny,
        material,
        0.0,
        WorldId(0),
    )
    .unwrap()
}

const STRIP_LENGTH: Real = 0.2;
const STRIP_DENSITY: Real = 0.2;
const STRIP_RIGIDITY: Real = 0.02;

/// Strip of `segments` free cells beyond two pinned columns, three rows wide.
fn cantilever_strip(segments: u32) -> (Model, ClothGrid) {
    strip(segments, STRIP_RIGIDITY, 8.0)
}

fn strip(segments: u32, rigidity: Real, damping: Real) -> (Model, ClothGrid) {
    let cell = STRIP_LENGTH / segments as Real;
    let material = ClothMaterial::neo_hookean(1.0e5, 0.0, 1.0e-3, STRIP_DENSITY)
        .unwrap()
        .with_bending(rigidity);
    let mut b = ModelBuilder::new();
    b.set_linear_damping(damping);
    let nx = segments + 2;
    let grid = sheet(
        &mut b,
        cell * (nx - 1) as Real,
        2.0 * cell,
        nx,
        3,
        material,
        Vec3::Z,
    );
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

/// Tip drop of the heavy-cantilever elastica `D θ'' = -q (L - s) cos θ`, `θ(0) = 0`, `θ'(L) = 0`.
fn elastica_droop(q: Real, rigidity: Real, length: Real) -> Real {
    let rate = |s: Real, theta: Real| -q / rigidity * (length - s) * theta.cos();
    let shoot = |curvature: Real| {
        let n = 2000;
        let h = length / n as Real;
        let (mut theta, mut bend, mut drop) = (0.0, curvature, 0.0);
        for i in 0..n {
            let s = i as Real * h;
            let (a1, b1) = (bend, rate(s, theta));
            let (a2, b2) = (bend + 0.5 * h * b1, rate(s + 0.5 * h, theta + 0.5 * h * a1));
            let (a3, b3) = (bend + 0.5 * h * b2, rate(s + 0.5 * h, theta + 0.5 * h * a2));
            let (a4, b4) = (bend + h * b3, rate(s + h, theta + h * a3));
            let next = theta + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
            drop += 0.5 * h * (theta.sin() + next.sin());
            bend += h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
            theta = next;
        }
        (bend, drop)
    };
    let (mut lo, mut hi) = (0.0, q * length * length / (2.0 * rigidity));
    while shoot(hi).0 < 0.0 {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if shoot(mid).0 < 0.0 {
            lo = mid
        } else {
            hi = mid
        }
    }
    shoot(0.5 * (lo + hi)).1
}

fn tip(q: &[Vec3], grid: &ClothGrid) -> Real {
    -(0..grid.ny)
        .map(|iy| q[grid.particle(grid.nx - 1, iy) as usize].y)
        .sum::<Real>()
        / grid.ny as Real
}

fn solve_dense(mut a: Vec<Vec<Real>>, mut b: Vec<Real>) -> Vec<Real> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap();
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
    let gradient = |h: usize| {
        dihedral_angle_gradient(std::array::from_fn(|i| q[ids[4 * h + i] as usize]))
            .unwrap()
            .1
    };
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
            eprintln!(
                "{segments} cells: static tip {deflection:.5} m, theory {:.5} m, error {:.2}%",
                cantilever_theory(),
                error * 100.0
            );
            error
        })
        .collect();
    assert!(
        errors[2].abs() < 0.10,
        "40-cell strip off by {:.2}%",
        errors[2] * 100.0
    );
    assert!(
        errors[1].abs() < 0.6 * errors[0].abs() && errors[2].abs() < 0.6 * errors[1].abs(),
        "{errors:?}"
    );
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

/// A stiff clamped strip settles at the same droop whatever the iteration and substep budget.
#[test]
fn stiff_strip_droop_does_not_depend_on_the_iteration_budget() {
    let (model, grid) = cantilever_strip(16);
    let droop = |iterations, substeps| {
        let mut solver = VbdSolver::new_cpu()
            .with_iterations(iterations)
            .with_substeps(substeps);
        tip(&settle(&model, &mut solver, 120, 1.0 / 60.0), &grid)
    };
    let base = droop(12, 8);
    for (iterations, substeps) in [(40, 8), (12, 32)] {
        let other = droop(iterations, substeps);
        eprintln!("{iterations} x {substeps}: tip {other:.5} m, 12 x 8: {base:.5} m");
        assert!(
            (base - other).abs() < 0.02 * other,
            "tip {base} at 12 x 8 vs {other} at {iterations} x {substeps}"
        );
    }
}

/// The excess of the clamped strip's droop over the elastica roughly halves with the cell.
#[test]
fn strip_droop_excess_over_the_elastica_halves_with_the_cell() {
    let (rigidity, q) = (0.005, STRIP_DENSITY * G);
    let light = 1.0e-3 * q;
    let linear = light * STRIP_LENGTH.powi(4) / (8.0 * rigidity);
    assert!((elastica_droop(light, rigidity, STRIP_LENGTH) / linear - 1.0).abs() < 1.0e-3);
    let theory = elastica_droop(q, rigidity, STRIP_LENGTH);
    let excess: Vec<Real> = [8u32, 16, 32]
        .iter()
        .map(|&segments| {
            let (model, grid) = strip(segments, rigidity, 8.0);
            let mut solver = VbdSolver::new_cpu().with_iterations(40).with_substeps(8);
            let droop = tip(&settle(&model, &mut solver, 180, 1.0 / 60.0), &grid);
            eprintln!(
                "{segments} cells: tip {droop:.5} m, elastica {theory:.5} m, excess {:.2}%",
                (droop / theory - 1.0) * 100.0
            );
            droop / theory - 1.0
        })
        .collect();
    for pair in excess.windows(2) {
        let ratio = pair[1] / pair[0];
        assert!(
            (0.35..0.65).contains(&ratio),
            "excess must halve with the cell: {excess:?}"
        );
    }
    assert!(excess[2] > 0.0 && excess[2] < 0.1, "{excess:?}");
}

/// Hinge bending energy `½ θᵀ K θ` of the model's coupled hinges at `q`.
fn bending_energy(model: &Model, q: &[Vec3]) -> Real {
    let ids = model.hinge_indices.host().unwrap();
    let rest = model.hinge_rest_angle.host().unwrap();
    let diagonal = model.hinge_stiffness.host().unwrap();
    let offsets = model.hinge_coupling_offsets.host().unwrap();
    let others = model.hinge_coupling_hinges.host().unwrap();
    let coupling = model.hinge_coupling_stiffness.host().unwrap();
    let theta: Vec<Real> = (0..model.hinge_count)
        .map(|h| {
            let corners = std::array::from_fn(|i| q[ids[4 * h + i] as usize]);
            dihedral_angle_gradient(corners).map_or(0.0, |(angle, _)| angle) - rest[h]
        })
        .collect();
    (0..model.hinge_count)
        .map(|h| {
            let coupled: Real = (offsets[h] as usize..offsets[h + 1] as usize)
                .map(|c| coupling[c] * theta[others[c] as usize])
                .sum();
            0.5 * theta[h] * (diagonal[h] * theta[h] + coupled)
        })
        .sum()
}

/// Largest kinetic, gravity and bending energy per second of an undamped release from rest,
/// over `m g length`.
fn undamped_energy_peaks(model: &Model, length: Real, seconds: usize) -> Vec<Real> {
    let mass = model.particle_mass.host().unwrap().to_vec();
    let inv_mass = model.particle_inv_mass.host().unwrap().to_vec();
    let free: Vec<usize> = (0..mass.len()).filter(|&i| inv_mass[i] > 0.0).collect();
    let scale: Real = free.iter().map(|&i| mass[i] * G * length).sum();
    let mut solver = VbdSolver::new_cpu().with_iterations(12).with_substeps(8);
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let start: Real = {
        let q = a.particle_q.host().unwrap();
        free.iter().map(|&i| mass[i] * G * q[i].y).sum::<Real>() + bending_energy(model, q)
    };
    let mut peaks = vec![Real::NEG_INFINITY; seconds];
    for frame in 0..60 * seconds {
        Solver::step(
            &mut solver,
            model,
            &a,
            &control,
            &contacts,
            1.0 / 60.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
        let (q, v) = (a.particle_q.host().unwrap(), a.particle_qd.host().unwrap());
        let motion: Real = free
            .iter()
            .map(|&i| mass[i] * (0.5 * v[i].length_squared() + G * q[i].y))
            .sum();
        let energy = (motion + bending_energy(model, q) - start) / scale;
        peaks[frame / 60] = Real::max(peaks[frame / 60], energy);
    }
    peaks
}

fn assert_no_energy_growth(peaks: &[Real], what: &str) {
    eprintln!("{what}: energy peaks per second over m g L {peaks:.5?}");
    for pair in peaks.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1.0e-3,
            "{what} gains energy: {peaks:?}"
        );
    }
}

/// The vibration of an undamped stiff strip released flat does not grow.
#[test]
fn undamped_stiff_strip_energy_does_not_grow() {
    let (model, _) = strip(16, STRIP_RIGIDITY, 0.0);
    assert_no_energy_growth(
        &undamped_energy_peaks(&model, STRIP_LENGTH, 6),
        "stiff strip",
    );
}

/// An undamped sheet swinging down from horizontal on a pinned edge gains no energy.
#[test]
fn undamped_swinging_sheet_gains_no_energy() {
    let (size, n) = (0.4, 9u32);
    let material = ClothMaterial::neo_hookean(1.0e6, 0.3, 1.0e-3, 0.2)
        .unwrap()
        .with_bending(1.0e-4);
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.0);
    let grid = sheet(&mut b, size, size, n, n, material, Vec3::Z);
    for iy in 0..n {
        b.pin_particle(grid.particle(0, iy));
    }
    let model = b.build().unwrap();
    let peaks = undamped_energy_peaks(&model, size, 6);
    assert_no_energy_growth(&peaks, "swinging sheet");
    assert!(
        peaks.iter().all(|&e| e < 1.0e-3),
        "the swing rises above its release energy: {peaks:?}"
    );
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
    let bottom = -(0..nx)
        .map(|ix| q[grid.particle(ix, ny - 1) as usize].y)
        .sum::<Real>()
        / nx as Real;
    let elongation = bottom - width;
    let error = (elongation - expected).abs() / expected;
    eprintln!(
        "hanging sheet elongation {elongation:.5} m, theory {expected:.5} m, error {:.2}%",
        error * 100.0
    );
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
        .map(|i| {
            b.add_particle(
                Vec3::new(0.02 * i as Real, 1.0, 0.0),
                0.01,
                0.005,
                WorldId(0),
            )
        })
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
    eprintln!(
        "worst cable segment strain with 0.2% cap: {:.4}%",
        worst * 100.0
    );
    assert!(worst < 0.002 + 2.0e-4, "segment strain {worst} exceeds cap");
}
