//! Newton convergence of the barrier solve: the unprojected Hessian of contact pairs, pressed
//! membranes and springs against finite differences of the gradient, and the energy the line
//! search measures against the unprojected Hessian.

use molla_core::{BodyId, WorldId};
use molla_math::{
    Real, Transform, Vec3,
    constitutive::{ElasticMaterial, ElasticModel},
};
use molla_sim::{Contacts, ElasticElement, ModelBuilder};
use molla_solvers::barrier_contact::{
    BarrierFriction, BarrierObstacle, BarrierParams, BarrierShell, BarrierSpring, BarrierTet,
};
use molla_solvers::{BarrierSolver, Solver};

/// Triangulated `n`×`n` patch in the plane y = `y`, with its springs and triangles.
fn patch(
    n: usize,
    y: Real,
    spacing: Real,
    origin: Real,
) -> (Vec<Vec3>, Vec<BarrierSpring>, Vec<[u32; 3]>) {
    let pos: Vec<Vec3> = (0..n * n)
        .map(|k| {
            Vec3::new(
                origin + (k % n) as Real * spacing,
                y,
                origin + (k / n) as Real * spacing,
            )
        })
        .collect();
    let idx = |i: usize, j: usize| (j * n + i) as u32;
    let mut tris = Vec::new();
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            tris.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
            tris.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut springs = Vec::new();
    for t in &tris {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if seen.insert((a.min(b), a.max(b))) {
                let rest = (pos[a as usize] - pos[b as usize]).length();
                springs.push(BarrierSpring {
                    a,
                    b,
                    rest: rest * 1.02,
                    k: 400.0,
                });
            }
        }
    }
    (pos, springs, tris)
}

/// A free 5 x 5 patch at `height` above a pinned 7 x 7 patch, jittered so that the closest
/// points of its pairs lie inside the primitives; the springs are 2% compressed.
fn layers(height: Real) -> (BarrierShell, usize) {
    let (mut pos, mut springs, mut tris) = patch(5, height, 0.03, -0.06);
    let top = pos.len();
    let (lower, lower_springs, lower_tris) = patch(7, 0.0, 0.03, -0.09);
    let base = top as u32;
    pos.extend(lower);
    springs.extend(lower_springs.iter().map(|s| BarrierSpring {
        a: s.a + base,
        b: s.b + base,
        ..*s
    }));
    tris.extend(lower_tris.iter().map(|t| t.map(|i| i + base)));
    let mut seed = 0x5EED_u64;
    let mut rng = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as Real / Real::from(1u32 << 31)) - 0.5
    };
    for p in pos[..top].iter_mut() {
        p.x += 0.011 * rng();
        p.z += 0.011 * rng();
        p.y += 1.0e-4 * rng();
    }
    let total = pos.len();
    let mut shell = BarrierShell::new(
        pos,
        vec![0.02; total],
        springs,
        Vec::new(),
        BarrierParams::default(),
    )
    .unwrap()
    .with_triangles(tris);
    shell.pin_vertices(&(top..total).collect::<Vec<_>>());
    (shell, top)
}

/// The patches of [`layers`] 0.7 mm apart, with vertex-triangle and edge-edge pairs inside the
/// barrier band.
fn two_layers() -> (BarrierShell, usize) {
    layers(0.7e-3)
}

fn direction(shell: &BarrierShell) -> Vec<Vec3> {
    (0..shell.positions.len())
        .map(|i| {
            if shell.pinned[i] {
                Vec3::ZERO
            } else {
                let s = i as Real;
                Vec3::new((0.7 * s).sin(), (1.3 * s).cos(), (2.1 * s).sin())
            }
        })
        .collect()
}

/// The unprojected Hessian of the contact pairs and compressed springs, taken through closest
/// points that move along the primitives, matches central differences of the gradient.
#[test]
fn the_unprojected_hessian_matches_differences_of_the_gradient() {
    let (shell, top) = two_layers();
    let x = shell.positions.clone();
    let h = 1.0 / 240.0;
    let v = direction(&shell);
    let mut product = vec![Vec3::ZERO; x.len()];
    shell
        .fd_probe_hessian_mul_unprojected(&x, h, &v, &mut product)
        .unwrap();
    let step = 1.0e-8;
    let shifted = |sign: Real| -> Vec<Vec3> {
        let moved: Vec<Vec3> = x
            .iter()
            .zip(&v)
            .map(|(p, d)| *p + *d * (sign * step))
            .collect();
        let mut g = vec![Vec3::ZERO; x.len()];
        shell.fd_probe_gradient(&moved, &x, h, &mut g);
        g
    };
    let (up, down) = (shifted(1.0), shifted(-1.0));
    let scale = product[..top]
        .iter()
        .zip(&v)
        .map(|(p, d)| (*p - *d * 0.02).length())
        .fold(0.0, Real::max);
    let worst = (0..top)
        .map(|i| ((up[i] - down[i]) / (2.0 * step) - product[i]).length())
        .fold(0.0, Real::max);
    eprintln!("unprojected Hessian: worst {worst:.3e} of {scale:.3e}");
    assert!(scale > 1.0, "no contact curvature: {scale:e}");
    assert!(worst < 1.0e-5 * scale, "off by {worst:e} of {scale:e}");
}

/// The energy the line search measures curves along a direction as the unprojected Hessian
/// says, so its contact pairs take the closest points anew at every trial position.
#[test]
fn the_energy_curves_as_the_unprojected_hessian() {
    let (shell, _) = two_layers();
    let x = shell.positions.clone();
    let h = 1.0 / 240.0;
    let v = direction(&shell);
    let mut product = vec![Vec3::ZERO; x.len()];
    shell
        .fd_probe_hessian_mul_unprojected(&x, h, &v, &mut product)
        .unwrap();
    let curvature: Real = v.iter().zip(&product).map(|(d, p)| d.dot(*p)).sum();
    let step = 1.0e-5;
    let energy = |sign: Real| {
        let moved: Vec<Vec3> = x
            .iter()
            .zip(&v)
            .map(|(p, d)| *p + *d * (sign * step))
            .collect();
        shell.fd_probe_energy_from(&x, &moved, &x, h)
    };
    let second = (energy(1.0) - 2.0 * energy(0.0) + energy(-1.0)) / (step * step);
    eprintln!("curvature along the direction: Hessian {curvature:.6e}, energy {second:.6e}");
    assert!(
        (second - curvature).abs() < 1.0e-4 * curvature.abs(),
        "energy curves {second:e} against {curvature:e}"
    );
}

/// The Hessian of a patch gripped between a pinned patch and a plane, slipping in the stick well
/// and past it, with a volume spring near its rest volume, matches central differences of the
/// gradient.
#[test]
fn the_hessian_of_gripped_layers_matches_differences_of_the_gradient() {
    let (shell, top) = two_layers();
    let mut shell = shell
        .with_friction(BarrierFriction::uniform(0.4))
        .unwrap()
        .with_tets(vec![BarrierTet {
            ids: [0, 1, 5, top as u32 + 8],
            kv: 1.0e16,
        }]);
    shell.obstacles = vec![BarrierObstacle::HalfSpace {
        n: -Vec3::Y,
        offset: -1.2e-3,
    }];
    let h = 1.0 / 240.0;
    shell.rebuild_friction_lag(h);
    let well = shell.params.friction_epsv * h;
    let mut x = shell.positions.clone();
    for (i, p) in x[..top].iter_mut().enumerate() {
        *p += Vec3::new(0.6, 0.0, 0.8) * (well * [0.3, 1.5, 3.0][i % 3]);
    }
    let v = direction(&shell);
    let mut product = vec![Vec3::ZERO; x.len()];
    shell
        .fd_probe_hessian_mul_unprojected(&x, h, &v, &mut product)
        .unwrap();
    let step = 1.0e-9;
    let shifted = |sign: Real| -> Vec<Vec3> {
        let moved: Vec<Vec3> = x
            .iter()
            .zip(&v)
            .map(|(p, d)| *p + *d * (sign * step))
            .collect();
        let mut g = vec![Vec3::ZERO; x.len()];
        shell.fd_probe_gradient(&moved, &x, h, &mut g);
        g
    };
    let (up, down) = (shifted(1.0), shifted(-1.0));
    let scale = product[..top].iter().map(|p| p.length()).sum::<Real>() / top as Real;
    let worst = (0..top)
        .map(|i| ((up[i] - down[i]) / (2.0 * step) - product[i]).length())
        .fold(0.0, Real::max);
    eprintln!("gripped layers: worst {worst:.3e} of {scale:.3e}");
    assert!(worst < 1.0e-5 * scale, "off by {worst:e} of {scale:e}");
}

/// A shell that has already stepped moves as a fresh one in the same state after a spring is
/// tied to another vertex, and after a vertex is pinned.
#[test]
fn a_changed_mesh_steps_as_a_fresh_shell() {
    let h = 1.0 / 240.0;
    let retie = |shell: &mut BarrierShell| {
        let a = shell.positions[shell.springs[3].a as usize];
        shell.springs[3].b = 12;
        shell.springs[3].rest = a.distance(shell.positions[12]);
    };
    let pin = |shell: &mut BarrierShell| shell.pin_vertices(&[24]);
    let changes: [&dyn Fn(&mut BarrierShell); 2] = [&retie, &pin];
    for change in changes {
        let (mut used, _) = two_layers();
        used.step(h).unwrap();
        let (mut fresh, _) = two_layers();
        fresh.positions = used.positions.clone();
        fresh.velocities = used.velocities.clone();
        let before = used.positions[0];
        for shell in [&mut used, &mut fresh] {
            change(shell);
            shell.step(h).unwrap();
        }
        assert!(used.positions[0].distance(before) > 1.0e-6);
        assert_eq!(used.positions, fresh.positions);
    }
}

/// A free 6 x 6 patch of 1 kPa membranes and springs pressed to 90% of its width, with a
/// 1 mm out-of-plane ripple.
fn pressed_patch() -> BarrierShell {
    let (rest, springs, tris) = patch(6, 0.0, 0.03, 0.0);
    let material = ElasticMaterial {
        model: ElasticModel::StableNeoHookean,
        mu: 1000.0,
        lambda: 1000.0,
    };
    let elements = tris
        .iter()
        .map(|t| ElasticElement::membrane(&rest, *t, 5.0e-4, material).unwrap())
        .collect();
    let x: Vec<Vec3> = rest
        .iter()
        .map(|p| {
            Vec3::new(
                0.9 * p.x,
                1.0e-3 * (40.0 * p.x).sin() * (30.0 * p.z).cos(),
                p.z,
            )
        })
        .collect();
    let count = x.len();
    let mut shell = BarrierShell::new(
        x,
        vec![1.0e-3; count],
        springs,
        Vec::new(),
        BarrierParams::default(),
    )
    .unwrap()
    .with_elastic_elements(elements)
    .unwrap();
    shell.pin_vertices(&[0, 5]);
    shell
}

/// The unprojected Hessian of pressed membranes and springs, whose compression the projection
/// would drop, matches central differences of the gradient.
#[test]
fn pressed_membranes_and_springs_match_differences_of_the_gradient() {
    let shell = pressed_patch();
    let x = shell.positions.clone();
    let h = 1.0 / 60.0;
    let v = direction(&shell);
    let mut product = vec![Vec3::ZERO; x.len()];
    shell
        .fd_probe_hessian_mul_unprojected(&x, h, &v, &mut product)
        .unwrap();
    let mut projected = vec![Vec3::ZERO; x.len()];
    shell.fd_probe_hessian_mul(&x, h, &v, &mut projected);
    let step = 1.0e-7;
    let shifted = |sign: Real| -> Vec<Vec3> {
        let moved: Vec<Vec3> = x
            .iter()
            .zip(&v)
            .map(|(p, d)| *p + *d * (sign * step))
            .collect();
        let mut g = vec![Vec3::ZERO; x.len()];
        shell.fd_probe_gradient(&moved, &x, h, &mut g);
        g
    };
    let (up, down) = (shifted(1.0), shifted(-1.0));
    let free: Vec<usize> = (0..x.len()).filter(|&i| !shell.pinned[i]).collect();
    let scale = free
        .iter()
        .map(|&i| (product[i] - v[i] * 1.0e-3).length())
        .fold(0.0, Real::max);
    let off = |hv: &[Vec3]| {
        free.iter()
            .map(|&i| ((up[i] - down[i]) / (2.0 * step) - hv[i]).length())
            .fold(0.0, Real::max)
    };
    let (worst, dropped) = (off(&product), off(&projected));
    eprintln!(
        "pressed patch: unprojected off by {worst:.3e}, projected by {dropped:.3e}, of {scale:.3e}"
    );
    assert!(worst < 1.0e-5 * scale, "off by {worst:e} of {scale:e}");
    assert!(
        dropped > 1.0e-2 * scale,
        "the projection drops only {dropped:e} of {scale:e}"
    );
}

/// The free patch of [`two_layers`] thrown down onto the pinned one, at 0.85 m/s.
fn thrown(max_newton_iters: usize) -> BarrierShell {
    let (mut shell, top) = two_layers();
    shell.params.max_newton_iters = max_newton_iters;
    for v in &mut shell.velocities[..top] {
        *v = Vec3::new(0.3, -0.8, 0.1);
    }
    shell
}

/// A step whose Newton solve stops unconverged is undone and covered by two converged steps of
/// half the size at the barrier stiffness of the whole step: the same two a caller takes at half
/// the size with a quarter of the stiffness scale.
#[test]
fn a_stopped_step_is_covered_by_two_half_steps() {
    let (mut split, mut halves) = (thrown(24), thrown(24));
    split.params.elasticity_inclusive_kappa = false;
    halves.params.elasticity_inclusive_kappa = false;
    halves.params.kappa_scale *= 0.25;
    let stats = split.step(1.0 / 60.0).unwrap();
    for _ in 0..2 {
        halves.step(1.0 / 120.0).unwrap();
    }
    eprintln!(
        "split: {} halvings, {} Newton iterations, residual {:.3e}",
        stats.splits, stats.newton_iters, stats.residual
    );
    assert!(stats.splits >= 1, "the step was not split");
    assert!(!stats.hit_iter_cap && stats.residual <= split.params.newton_tol);
    assert_eq!(split.positions, halves.positions);
    assert_eq!(split.velocities, halves.velocities);
}

/// A step whose Newton solve still stops after the last halving fails by name.
#[test]
fn a_step_stopped_after_the_last_halving_fails_by_name() {
    let error = thrown(2).step(1.0 / 60.0).unwrap_err().to_string();
    assert!(error.contains("halvings down"), "{error}");
}

/// Kinetic, gravitational, elastic and barrier energy of a shell without friction.
fn total_energy(shell: &BarrierShell, h: Real) -> Real {
    let x = &shell.positions;
    let motion: Real = (0..x.len())
        .filter(|&i| !shell.pinned[i])
        .map(|i| {
            0.5 * shell.masses[i] * shell.velocities[i].length_squared()
                - shell.masses[i] * shell.gravity.dot(x[i])
        })
        .sum();
    motion + shell.fd_probe_energy(x, x, h) / (h * h)
}

/// The total energy of a free patch dropped 2 cm onto a pinned one without friction falls at
/// every step through the landing, split steps included.
#[test]
fn a_frictionless_landing_does_not_gain_energy() {
    let (mut shell, _) = layers(0.02);
    let h = 1.0 / 240.0;
    let start = total_energy(&shell, h);
    let (mut before, mut rise, mut touched, mut split) = (start, Real::NEG_INFINITY, 0, 0);
    for _ in 0..240 {
        let stats = shell.step(h).unwrap();
        touched += usize::from(stats.min_gap < shell.params.dhat);
        split += usize::from(stats.splits > 0);
        let now = total_energy(&shell, h);
        rise = rise.max(now - before);
        before = now;
    }
    eprintln!(
        "landing: energy {start:.6e} J to {before:.6e} J, largest rise in a step {rise:.3e} J, {touched} steps in contact, {split} split"
    );
    assert!(touched > 100, "the patch touched in only {touched} steps");
    assert!(
        before < start && rise <= 0.0,
        "energy rose by {rise:e} J in a step"
    );
}

/// The free 4 x 4 patch 0.5 mm above a pinned 6 x 6 patch on the same grid, turned by `angle`
/// about the vertical, so that edges of the two patches run nearly parallel.
fn turned_layers(angle: Real) -> BarrierShell {
    let (mut pos, mut springs, mut tris) = patch(4, 0.5e-3, 0.03, -0.045);
    let top = pos.len();
    let (c, s) = (angle.cos(), angle.sin());
    for p in &mut pos {
        *p = Vec3::new(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
    }
    let (lower, lower_springs, lower_tris) = patch(6, 0.0, 0.03, -0.075);
    let base = top as u32;
    pos.extend(lower);
    springs.extend(lower_springs.iter().map(|s| BarrierSpring {
        a: s.a + base,
        b: s.b + base,
        ..*s
    }));
    tris.extend(lower_tris.iter().map(|t| t.map(|i| i + base)));
    let total = pos.len();
    let mut shell = BarrierShell::new(
        pos,
        vec![0.02; total],
        springs,
        Vec::new(),
        BarrierParams::default(),
    )
    .unwrap()
    .with_triangles(tris);
    shell.pin_vertices(&(top..total).collect::<Vec<_>>());
    shell
}

/// Edge-edge barriers of nearly parallel edges are mollified smoothly: the gradient matches
/// central differences of the energy, and the unprojected Hessian central differences of the
/// gradient.
#[test]
fn nearly_parallel_edges_are_mollified_smoothly() {
    let shell = turned_layers(0.01);
    let x = shell.positions.clone();
    let h = 1.0 / 240.0;
    let v = direction(&shell);
    let moved =
        |step: Real| -> Vec<Vec3> { x.iter().zip(&v).map(|(p, d)| *p + *d * step).collect() };
    let mut gradient = vec![Vec3::ZERO; x.len()];
    shell.fd_probe_gradient(&x, &x, h, &mut gradient);
    let slope: Real = gradient.iter().zip(&v).map(|(g, d)| g.dot(*d)).sum();
    let step = 1.0e-7;
    let differences = (shell.fd_probe_energy_from(&x, &moved(step), &x, h)
        - shell.fd_probe_energy_from(&x, &moved(-step), &x, h))
        / (2.0 * step);
    let mut product = vec![Vec3::ZERO; x.len()];
    shell
        .fd_probe_hessian_mul_unprojected(&x, h, &v, &mut product)
        .unwrap();
    let gradient_at = |step: Real| {
        let mut g = vec![Vec3::ZERO; x.len()];
        shell.fd_probe_gradient(&moved(step), &x, h, &mut g);
        g
    };
    let (up, down) = (gradient_at(step), gradient_at(-step));
    let scale = product.iter().map(|p| p.length()).fold(0.0, Real::max);
    let worst = (0..x.len())
        .filter(|&i| !shell.pinned[i])
        .map(|i| ((up[i] - down[i]) / (2.0 * step) - product[i]).length())
        .fold(0.0, Real::max);
    eprintln!(
        "parallel edges: slope {slope:.9e} against {differences:.9e}; Hessian off by {worst:.3e} of {scale:.3e}"
    );
    assert!(slope.abs() > 1.0e-3, "no contact force: {slope:e}");
    assert!(
        (slope - differences).abs() < 1.0e-6 * slope.abs(),
        "slope {slope:e} against {differences:e}"
    );
    assert!(worst < 1.0e-5 * scale, "off by {worst:e} of {scale:e}");
}

/// A 6 cm cloth patch laid on a plane at 15 degrees half a barrier width above it starts deep in
/// the barrier, where one-ulp moves of the positions change the gradient by about the residual
/// the first step stops at; that step is accepted at its rounding floor instead of split, with
/// the Newton step left under a micrometre.
#[test]
fn a_solve_stopped_on_its_rounding_floor_is_accepted() {
    let theta: Real = 15.0_f64.to_radians();
    let n = Vec3::new(theta.sin(), theta.cos(), 0.0);
    let downhill = Vec3::new(theta.cos(), -theta.sin(), 0.0);
    let mut b = ModelBuilder::new();
    let shape = b
        .add_shape_plane(BodyId::NONE, n, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, 0.4, 0.0).unwrap();
    b.add_cloth_grid(
        n * 5.0e-4,
        downhill * 0.06,
        Vec3::Z * 0.06,
        4,
        4,
        0.01,
        0.002,
        1.0e-4,
        1.5,
        WorldId(0),
    );
    let model = b.build().unwrap();
    let mut solver = BarrierSolver::new();
    let (state, mut next) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    Solver::step(
        &mut solver,
        &model,
        &state,
        &control,
        &contacts,
        1.0 / 240.0,
        &mut next,
    )
    .unwrap();
    eprintln!(
        "floor: residual {:.3e}, {} Newton iterations, Newton step left under {:.3e} m, floor \
         steps {}, split steps {}",
        solver.last_residual,
        solver.last_newton_iters,
        solver.last_floor_reach,
        solver.floor_steps,
        solver.split_steps
    );
    assert_eq!(
        (
            solver.floor_steps,
            solver.split_steps,
            solver.unconverged_steps
        ),
        (1, 0, 0)
    );
    assert!(solver.last_floor_reach > 0.0 && solver.last_floor_reach <= 1.0e-6);
}
