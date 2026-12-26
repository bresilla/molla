//! Cloth membranes and dihedral bending hinges in the barrier solve: hinge forces and
//! Gauss-Newton tangents against finite differences, and a clamped sheet held up by its
//! bending stiffness and bent at rest as a cantilever.

use molla_core::WorldId;
use molla_math::{GRAVITY, Real, Vec3};
use molla_sim::{ClothMaterial, Contacts, Model, ModelBuilder};
use molla_solvers::barrier_contact::{BarrierHinges, BarrierParams, BarrierShell};
use molla_solvers::{BarrierSolver, Solver};

/// An 8 x 8 sheet, 0.2 m square, of 1 MPa cloth 0.5 mm thick, clamped along its first two
/// columns, with plate bending rigidity `bending` (N m).
fn clamped_sheet(bending: Real) -> Model {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e6, 0.3, 5.0e-4, 0.2)
        .unwrap()
        .with_bending(bending);
    let grid = b
        .add_cloth_sheet(
            Vec3::new(0.0, 1.0, -0.1),
            Vec3::X * 0.2,
            Vec3::Z * 0.2,
            8,
            8,
            material,
            0.002,
            WorldId(0),
        )
        .unwrap();
    for row in 0..8 {
        b.pin_particle(grid.particle(0, row));
        b.pin_particle(grid.particle(1, row));
    }
    b.build().unwrap()
}

/// Mean drop of the free edge after `steps` of `dt`, and the Newton and conjugate-gradient
/// iterations of the barrier solve.
fn settle(
    model: &Model,
    solver: &mut BarrierSolver,
    steps: usize,
    dt: Real,
) -> (Real, usize, usize) {
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    let (mut newton, mut cg) = (0, 0);
    for _ in 0..steps {
        solver
            .step(model, &a, &control, &contacts, dt, &mut s)
            .unwrap();
        std::mem::swap(&mut a, &mut s);
        newton += solver.last_newton_iters;
        cg += solver.last_cg_iters;
    }
    let q = a.particle_q.host().unwrap();
    let sag = 1.0 - (0..8).map(|row| q[row * 8 + 7].y).sum::<Real>() / 8.0;
    (sag, newton, cg)
}

/// The hinges of a sheet with 2e-3 N m of plate rigidity hold its free edge at under 0.7 of
/// the drop of the same sheet without them, with the hinges' diagonal blocks in the
/// preconditioner keeping the conjugate gradients short.
#[test]
fn bending_holds_a_clamped_sheet_up() {
    let (limp, _, _) = settle(
        &clamped_sheet(0.0),
        &mut BarrierSolver::new(),
        180,
        1.0 / 120.0,
    );
    let bent_model = clamped_sheet(2.0e-3);
    assert!(bent_model.hinge_count > 0 && bent_model.membrane_count > 0);
    let (bent, newton, cg) = settle(&bent_model, &mut BarrierSolver::new(), 180, 1.0 / 120.0);
    let per_newton = cg as Real / newton as Real;
    eprintln!("sag limp {limp:.4} bent {bent:.4}; {newton} Newton, {per_newton:.1} CG per Newton");
    assert!(limp > 0.1, "the limp sheet drops {limp}");
    assert!(
        bent < 0.7 * limp,
        "the bent sheet drops {bent} against {limp}"
    );
    assert!(
        per_newton < 140.0,
        "{per_newton} CG iterations per Newton iteration"
    );
}

/// At rest the clamped sheet bends as a cantilever under its own weight: eight steps of 0.25 s,
/// whose inertia is negligible next to the bending stiffness, settle it. Its drop halves when
/// the rigidity doubles and lies between 1 and 1.5 times the q L^4 / (8 D) of a beam clamped at
/// the second column, the sheet being softer by its free side edges and its 7 intervals.
#[test]
fn a_clamped_plate_sags_as_a_cantilever() {
    let length: Real = 0.2 * 6.0 / 7.0;
    let [soft, stiff] = [1.0e-2, 2.0e-2].map(|bending| {
        let (sag, _, _) = settle(&clamped_sheet(bending), &mut BarrierSolver::new(), 8, 0.25);
        sag / (0.2 * GRAVITY * length.powi(4) / (8.0 * bending))
    });
    eprintln!("rest drop over the beam's: {soft:.4} at 1e-2 N m, {stiff:.4} at 2e-2 N m");
    assert!((soft / stiff - 1.0).abs() < 0.05, "{soft} against {stiff}");
    assert!(
        soft > 1.0 && soft < 1.5,
        "the plate drops {soft} of the beam"
    );
}

/// Hinges of a 4 x 4 sheet bent into a cylinder, coupled as the model builds them, with
/// rest angles `rest_shift` off the bent shape.
fn bent_hinges(rest_shift: Real) -> (Vec<Vec3>, BarrierHinges) {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 5.0e-4, 0.2)
        .unwrap()
        .with_bending(1.0e-3);
    b.add_cloth_sheet(
        Vec3::ZERO,
        Vec3::X * 0.09,
        Vec3::Z * 0.09,
        4,
        4,
        material,
        0.002,
        WorldId(0),
    )
    .unwrap();
    let model = b.build().unwrap();
    let positions: Vec<Vec3> = model
        .initial_particle_q
        .host()
        .unwrap()
        .iter()
        .map(|p| {
            let angle = p.x / 0.08;
            Vec3::new(
                0.08 * angle.sin(),
                0.08 * (1.0 - angle.cos()) + 0.003 * p.z,
                p.z,
            )
        })
        .collect();
    let ids: Vec<u32> = model.hinge_indices.host().unwrap().to_vec();
    let indices: Vec<[u32; 4]> = ids
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    let rest = indices
        .iter()
        .map(|h| {
            molla_math::constitutive::dihedral_angle(h.map(|i| positions[i as usize])).unwrap()
                + rest_shift
        })
        .collect();
    let hinges = BarrierHinges {
        indices,
        stiffness: model.hinge_stiffness.host().unwrap().to_vec(),
        rest,
        coupling_offsets: model.hinge_coupling_offsets.host().unwrap().to_vec(),
        coupling_hinges: model.hinge_coupling_hinges.host().unwrap().to_vec(),
        coupling_stiffness: model.hinge_coupling_stiffness.host().unwrap().to_vec(),
    };
    (positions, hinges)
}

fn hinge_shell(positions: &[Vec3], hinges: BarrierHinges) -> BarrierShell {
    BarrierShell::new(
        positions.to_vec(),
        vec![1.0e-3; positions.len()],
        Vec::new(),
        Vec::new(),
        BarrierParams::default(),
    )
    .unwrap()
    .with_hinges(hinges)
    .unwrap()
}

#[test]
fn hinge_forces_and_tangents_match_finite_differences() {
    let h = 1.0 / 120.0;
    let (x, hinges) = bent_hinges(0.2);
    assert!(!hinges.coupling_hinges.is_empty());
    let shell = hinge_shell(&x, hinges);
    let mut gradient = vec![Vec3::ZERO; x.len()];
    shell.fd_probe_gradient(&x, &x, h, &mut gradient);
    let step = 1.0e-6;
    let mut worst: Real = 0.0;
    let scale = gradient.iter().map(|g| g.length()).fold(0.0, Real::max);
    for v in 0..x.len() {
        for axis in 0..3 {
            let (mut up, mut down) = (x.clone(), x.clone());
            up[v][axis] += step;
            down[v][axis] -= step;
            let fd = (shell.fd_probe_energy(&up, &x, h) - shell.fd_probe_energy(&down, &x, h))
                / (2.0 * step);
            worst = worst.max((fd - gradient[v][axis]).abs());
        }
    }
    assert!(scale > 1.0e-9, "no bending force: {scale:e}");
    assert!(
        worst < 1.0e-5 * scale,
        "gradient off by {worst:e} of {scale:e}"
    );

    let (x, hinges) = bent_hinges(0.0);
    let shell = hinge_shell(&x, hinges);
    let direction: Vec<Vec3> = (0..x.len())
        .map(|i| Vec3::new((i as Real * 0.7).sin(), (i as Real * 1.3).cos(), 0.4))
        .collect();
    let mut product = vec![Vec3::ZERO; x.len()];
    shell.fd_probe_hessian_mul(&x, h, &direction, &mut product);
    let inertia: Vec<Vec3> = direction.iter().map(|d| *d * 1.0e-3).collect();
    let (mut up, mut down) = (x.clone(), x.clone());
    for i in 0..x.len() {
        up[i] += direction[i] * step;
        down[i] -= direction[i] * step;
    }
    let (mut g_up, mut g_down) = (vec![Vec3::ZERO; x.len()], vec![Vec3::ZERO; x.len()]);
    shell.fd_probe_gradient(&up, &x, h, &mut g_up);
    shell.fd_probe_gradient(&down, &x, h, &mut g_down);
    let bend_scale = product
        .iter()
        .zip(&inertia)
        .map(|(p, m)| (*p - *m).length())
        .fold(0.0, Real::max);
    let mut worst: Real = 0.0;
    for i in 0..x.len() {
        let fd = (g_up[i] - g_down[i]) / (2.0 * step);
        worst = worst.max((fd - product[i]).length());
    }
    assert!(bend_scale > 1.0e-9, "no bending tangent: {bend_scale:e}");
    assert!(
        worst < 1.0e-4 * bend_scale,
        "tangent off by {worst:e} of {bend_scale:e}"
    );
    let curvature: Real = direction.iter().zip(&product).map(|(d, p)| d.dot(*p)).sum();
    assert!(curvature > 0.0);
}

/// Bending energy `1/2 sum_ij K_ij d_i d_j` of `hinges` at `x`, summed hinge by hinge.
fn hinge_energy(x: &[Vec3], hinges: &BarrierHinges) -> Real {
    let offsets: Vec<Real> = hinges
        .indices
        .iter()
        .zip(&hinges.rest)
        .map(|(h, rest)| {
            molla_math::constitutive::dihedral_angle(h.map(|i| x[i as usize])).unwrap() - rest
        })
        .collect();
    let mut energy = 0.0;
    for (h, d) in offsets.iter().enumerate() {
        energy += 0.5 * hinges.stiffness[h] * d * d;
        let (lo, hi) = (
            hinges.coupling_offsets[h] as usize,
            hinges.coupling_offsets[h + 1] as usize,
        );
        for c in lo..hi {
            energy += 0.5
                * hinges.coupling_stiffness[c]
                * d
                * offsets[hinges.coupling_hinges[c] as usize];
        }
    }
    energy
}

#[test]
fn the_shell_bends_with_the_coupled_plate_energy() {
    let h = 1.0 / 120.0;
    let (x, hinges) = bent_hinges(0.2);
    let expected = hinge_energy(&x, &hinges);
    let shell = hinge_shell(&x, hinges);
    let actual = shell.fd_probe_energy(&x, &x, h) / (h * h);
    assert!(expected > 0.0);
    assert!(
        (actual - expected).abs() < 1.0e-12 * expected.max(1.0),
        "{actual} against {expected}"
    );
}
