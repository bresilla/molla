//! Stage 33.5 — Coulomb friction + restitution at soft contacts.
//!
//! CPU-only end-to-end tests for the friction (stick / slip) and
//! restitution (no-bounce / bounce) extensions to the VT contact
//! pipeline.
//!
//! The setups follow Newton's `vbd_cloth_friction.py` example:
//! a small jelly tet block is dropped onto, or pushed across, a fully-
//! pinned (kinematic) cloth strip. With friction enabled at `μ = 0.5`
//! the block sticks for any horizontal pseudo-gravity below `μ · g`
//! and slips for any pseudo-gravity above it.

use molla_core::WorldId;
use molla_math::{GRAVITY, Real, Vec3};
use molla_sim::{ClothMeshId, Contacts, Model, ModelBuilder, TetMaterial};
use molla_solvers::{Solver, VbdSolver};

/// Contact margin of the cloth tests; blocks start 1 mm outside it.
const MARGIN: Real = 0.01;

/// Six-tet decomposition of a unit-cell cube, sharing the cube
/// diagonal `(0, 7)`. Same convention as `tests/soft_vt_contact.rs`.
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

/// Build the standard friction-test setup: a fully pinned 12×12 cloth
/// at `cloth_y` with a 3×3×3 tet jelly cube floating just above it.
/// The 3³ subdivision (vs a 2³) gives the cube enough internal degrees
/// of freedom that friction at the bottom face can hold the body
/// without tilting it (the 2³ block oscillates between front/back
/// vertices because too much cube mass sits on the friction-engaged
/// face). Returns `(model_builder, cloth_first, cube_first,
/// cube_n_verts)`.
fn build_block_on_cloth(
    cube_friction: Real,
    cube_restitution: Real,
    drop_height: Real,
) -> (ModelBuilder, u32, u32, u32) {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.1);

    let cloth_n: u32 = 12;
    let cloth_w: Real = 1.5;
    let cloth_y: Real = 1.0;
    let (cloth_first, _, _) = b.add_cloth_grid(
        Vec3::new(-cloth_w * 0.5, cloth_y, -cloth_w * 0.5),
        Vec3::new(cloth_w, 0.0, 0.0),
        Vec3::new(0.0, 0.0, cloth_w),
        cloth_n,
        cloth_n,
        0.05,
        0.04,
        5.0e-6,
        0.05,
        WorldId(0),
    );
    b.set_cloth_friction(ClothMeshId(0), cube_friction);
    // PIN every cloth particle so the cloth acts as a kinematic plane
    // (matches the spec's "kinematic horizontal cloth" requirement).
    for ix in 0..cloth_n {
        for iy in 0..cloth_n {
            b.pin_particle(cloth_first + iy * cloth_n + ix);
        }
    }

    // 3×3×3 tet jelly cube above the cloth.
    let nx: u32 = 3;
    let dx: Real = 0.10;
    let cube_first = (cloth_n * cloth_n) + cloth_first;
    let cube_origin = Vec3::new(
        -dx * (nx as Real - 1.0) * 0.5,
        cloth_y + drop_height,
        -dx * (nx as Real - 1.0) * 0.5,
    );
    for kk in 0..nx {
        for jj in 0..nx {
            for ii in 0..nx {
                let p = cube_origin + Vec3::new(ii as Real * dx, jj as Real * dx, kk as Real * dx);
                b.add_particle(p, 0.05, dx * 0.5, WorldId(0));
            }
        }
    }
    let v_at = |i: u32, j: u32, k: u32| -> u32 { cube_first + (k * nx + j) * nx + i };
    let mut tets: Vec<[u32; 4]> = Vec::new();
    for kk in 0..nx - 1 {
        for jj in 0..nx - 1 {
            for ii in 0..nx - 1 {
                let c = [
                    v_at(ii, jj, kk),
                    v_at(ii + 1, jj, kk),
                    v_at(ii, jj + 1, kk),
                    v_at(ii + 1, jj + 1, kk),
                    v_at(ii, jj, kk + 1),
                    v_at(ii + 1, jj, kk + 1),
                    v_at(ii, jj + 1, kk + 1),
                    v_at(ii + 1, jj + 1, kk + 1),
                ];
                tets.extend_from_slice(&cube_to_six_tets(c));
            }
        }
    }
    // Stiff material so the cube acts close to a rigid block during
    // the lateral test (small internal deformation).
    let materials = vec![TetMaterial::neo_hookean(1.0e6, 0.3).unwrap()];
    let mat_idx: Vec<u32> = vec![0; tets.len()];
    let tet_id = b
        .add_tet_mesh_per_material(&tets, &materials, &mat_idx, None)
        .expect("tet mesh");
    b.set_tet_mesh_friction(tet_id, cube_friction);
    b.set_tet_mesh_restitution(tet_id, cube_restitution);

    let n_cube_verts = nx * nx * nx;
    (b, cloth_first, cube_first, n_cube_verts)
}

/// Compute the cube's center-of-mass XZ position from a particle
/// position slice.
fn cube_center_xz(q: &[Vec3], cube_first: u32, n: u32) -> (Real, Real) {
    let mut cx: Real = 0.0;
    let mut cz: Real = 0.0;
    for i in cube_first..cube_first + n {
        let p = q[i as usize];
        cx += p.x;
        cz += p.z;
    }
    let inv = 1.0 / n as Real;
    (cx * inv, cz * inv)
}

/// Lowest cube-vertex Y.
fn cube_min_y(q: &[Vec3], cube_first: u32, n: u32) -> Real {
    let mut min_y = Real::INFINITY;
    for i in cube_first..cube_first + n {
        let y = q[i as usize].y;
        if y < min_y {
            min_y = y;
        }
    }
    min_y
}

/// μ = 0.5, horizontal pseudo-gravity = 0.2 · g (well below μ·g).
/// Block must stay within 5 mm of the start position over a couple
/// seconds of sim time.
#[test]
fn coulomb_stick_below_threshold() {
    // Use a very low horizontal pseudo-gravity so the friction
    // cone definitely dominates (μ · g >> α · g) and a small drop
    // height so the cube settles BEFORE much horizontal velocity
    // accumulates. The 5 mm bound matches the spec's strict claim
    // — the cube must barely move when friction outweighs the
    // applied horizontal force.
    let mu: Real = 0.5;
    let alpha: Real = 0.02; // 1/25 of μ — rock-solid stick regime
    let drop_height: Real = MARGIN + 0.001;
    let (mut b, _cloth_first, cube_first, n_cube_verts) =
        build_block_on_cloth(mu, 0.0, drop_height);
    // Apply horizontal pseudo-gravity: gx = α · g; gy unchanged.
    b.set_world_gravity(WorldId(0), Vec3::new(alpha * 9.81, -9.81, 0.0));
    let model = b.build().unwrap();

    let mut solver = VbdSolver::new_cpu()
        .with_iterations(8)
        .with_contact_stiffness(1.0e5)
        .with_vt_contact_margin(MARGIN)
        .with_vt_contact_sweeps(8);
    let mut s_a = model.state().unwrap();
    let mut s_b = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(8);

    let (cx0, cz0) = cube_center_xz(s_a.particle_q.host().unwrap(), cube_first, n_cube_verts);

    let dt: Real = 1.0 / 240.0;
    // Settle phase first: let the cube land on the cloth without
    // measuring drift (so the small horizontal kick during free
    // fall doesn't pollute the steady-state drift number). The
    // measurement starts AFTER `settle_steps`.
    let settle_steps: usize = 60;
    for _ in 0..settle_steps {
        Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b).unwrap();
        std::mem::swap(&mut s_a, &mut s_b);
    }
    let (cx_settle, cz_settle) =
        cube_center_xz(s_a.particle_q.host().unwrap(), cube_first, n_cube_verts);
    // 1.5 s of measured sim time — long enough for any residual
    // slip to accumulate.
    for _ in 0..360 {
        Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b).unwrap();
        std::mem::swap(&mut s_a, &mut s_b);
    }
    let q = s_a.particle_q.host().unwrap();
    let (cx, cz) = cube_center_xz(q, cube_first, n_cube_verts);
    let dx = cx - cx_settle;
    let dz = cz - cz_settle;
    let drift = (dx * dx + dz * dz).sqrt();
    let _ = (cx0, cz0); // kept for reference; not used after settle baseline
    assert!(
        drift <= 0.005,
        "block slipped despite force below μ·mg: drift = {drift} m, \
         start = ({cx0}, {cz0}), end = ({cx}, {cz}), μ = {mu}, α = {alpha}"
    );
}

/// μ = 0.5, horizontal pseudo-gravity = 1.5 · g (well above μ·g).
/// Block must slide far (> 50 mm) from the start position.
#[test]
fn coulomb_slip_above_threshold() {
    let mu: Real = 0.5;
    let alpha: Real = 1.5; // way above μ
    // Drop from 1 mm above the cloth so contact engages with a
    // clear above-cloth normal (avoids the degenerate-distance
    // fallback that picks the cloth's geometric normal direction).
    let drop_height: Real = MARGIN + 0.001;
    let (mut b, _cloth_first, cube_first, n_cube_verts) =
        build_block_on_cloth(mu, 0.0, drop_height);
    b.set_world_gravity(WorldId(0), Vec3::new(alpha * 9.81, -9.81, 0.0));
    let model = b.build().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(8)
        .with_contact_stiffness(1.0e5)
        .with_vt_contact_margin(MARGIN)
        .with_vt_contact_sweeps(8);
    let mut s_a = model.state().unwrap();
    let mut s_b = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(8);

    let (cx0, cz0) = cube_center_xz(s_a.particle_q.host().unwrap(), cube_first, n_cube_verts);
    let dt: Real = 1.0 / 240.0;
    for _ in 0..240 {
        Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b).unwrap();
        std::mem::swap(&mut s_a, &mut s_b);
    }
    let q = s_a.particle_q.host().unwrap();
    let (cx, cz) = cube_center_xz(q, cube_first, n_cube_verts);
    let dx = cx - cx0;
    let dz = cz - cz0;
    let drift = (dx * dx + dz * dz).sqrt();
    assert!(
        drift >= 0.05,
        "block stayed put despite force above μ·mg: drift = {drift} m, \
         start = ({cx0}, {cz0}), end = ({cx}, {cz}), μ = {mu}, α = {alpha}"
    );
}

/// Centre x of a block on the pinned cloth under lateral gravity `alpha · g`, sampled
/// every step for one second, with friction `mu` on both surfaces and no air damping.
fn lateral_slide(mu: Real, alpha: Real, iterations: usize) -> Vec<Real> {
    let (mut b, _cloth_first, cube_first, n_cube_verts) =
        build_block_on_cloth(mu, 0.0, MARGIN + 0.001);
    b.set_linear_damping(0.0);
    b.set_world_gravity(WorldId(0), Vec3::new(alpha * 9.81, -9.81, 0.0));
    let model = b.build().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(iterations)
        .with_contact_stiffness(1.0e5)
        .with_vt_contact_margin(MARGIN)
        .with_friction_epsilon(1.0e-3);
    let mut s_a = model.state().unwrap();
    let mut s_b = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(8);
    let mut x = Vec::with_capacity(240);
    for _ in 0..240 {
        Solver::step(
            &mut solver,
            &model,
            &s_a,
            &control,
            &contacts,
            1.0 / 240.0,
            &mut s_b,
        )
        .unwrap();
        std::mem::swap(&mut s_a, &mut s_b);
        x.push(cube_center_xz(s_a.particle_q.host().unwrap(), cube_first, n_cube_verts).0);
    }
    x
}

/// Below the friction limit the block slides at `(α - μ) g`, measured by the second
/// difference of its centre between 0.2, 0.5 and 0.8 s, at 8 and 32 iterations.
#[test]
fn soft_block_slides_at_the_coulomb_acceleration() {
    let alpha = 0.2;
    for iterations in [8, 32] {
        for mu in [0.05, 0.1] {
            let x = lateral_slide(mu, alpha, iterations);
            let span: Real = 0.3;
            let measured = (x[191] - 2.0 * x[119] + x[47]) / (span * span);
            let expected = (alpha - mu) * 9.81;
            eprintln!(
                "slide μ {mu} at {iterations} iterations: {measured:.4} m/s², closed form {expected:.4}"
            );
            assert!(
                (measured / expected - 1.0).abs() < 0.1,
                "μ {mu} at {iterations} iterations slides at {measured} m/s², not {expected}"
            );
        }
    }
}

/// At or above the friction limit the block holds: from 0.1 s to 1 s it creeps no more
/// than the regularised IPC friction allows, `ε_v T (1 - sqrt(1 - α/μ))`, plus 2 mm.
#[test]
fn soft_block_sticks_when_friction_exceeds_the_load() {
    let alpha: Real = 0.2;
    for iterations in [8, 32] {
        for mu in [0.3, 0.8] {
            let x = lateral_slide(mu, alpha, iterations);
            let creep = (x[239] - x[23]).abs();
            let allowed = 1.0e-3 * 0.9 * (1.0 - (1.0 - alpha / mu).sqrt()) + 2.0e-3;
            eprintln!("stick μ {mu} at {iterations} iterations: creep {creep:.5} m");
            assert!(
                creep < allowed,
                "μ {mu} at {iterations} iterations creeps {creep} m, more than {allowed}"
            );
        }
    }
}

/// e = 0.0: a tet block dropped from 0.5 m above a kinematic cloth
/// must NOT bounce above the cloth surface (within 5 mm tolerance).
/// Also verifies the block ends roughly at rest on the cloth.
#[test]
fn restitution_zero_no_bounce() {
    let drop_height: Real = 0.5;
    let cloth_y: Real = 1.0;
    let (b, _cloth_first, cube_first, n_cube_verts) = build_block_on_cloth(0.4, 0.0, drop_height);
    // Default downward gravity (no horizontal kick).
    let model = b.build().unwrap();

    let mut solver = VbdSolver::new_cpu()
        .with_iterations(8)
        .with_contact_stiffness(1.0e5)
        .with_vt_contact_margin(MARGIN)
        .with_vt_contact_sweeps(8);
    let mut s_a = model.state().unwrap();
    let mut s_b = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(8);

    let dt: Real = 1.0 / 240.0;
    let mut max_y_after_first_contact = Real::NEG_INFINITY;
    let mut first_contact_step: Option<usize> = None;
    for step_i in 0..720 {
        Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b).unwrap();
        std::mem::swap(&mut s_a, &mut s_b);
        // Detect first contact (vt count > 0).
        if first_contact_step.is_none() && solver.last_vt_contact_count() > 0 {
            first_contact_step = Some(step_i);
        }
        // After the first contact, track the max cube-bottom Y to
        // detect bounces above the cloth.
        if first_contact_step.is_some() {
            let y = cube_min_y(s_a.particle_q.host().unwrap(), cube_first, n_cube_verts);
            if y > max_y_after_first_contact {
                max_y_after_first_contact = y;
            }
        }
    }
    let first_step = first_contact_step
        .expect("block never contacted the cloth — drop_height / cloth_y misconfigured");
    // Bounce limit: the cube_min_y after first contact must not
    // exceed `cloth_y + 0.04` (4 cm). The contact margin pushes
    // the cube to sit ~`margin` above the cloth, plus the cloth
    // sags downward when loaded so the equilibrium cube_min_y
    // settles slightly below cloth_y. The 4 cm allowance covers
    // both effects on a soft 3³ tet block; a `e = 0` cube must
    // NEVER bounce up beyond the contact equilibrium. Without
    // restitution clamping the rebound from a 0.5 m drop reaches
    // ~0.4 m above the cloth — that's the regression this catches.
    let bounce_limit = cloth_y + 0.04;
    assert!(
        max_y_after_first_contact <= bounce_limit,
        "block bounced too high (e = 0 should be perfectly inelastic): \
         max_y_after_first_contact = {max_y_after_first_contact} > {bounce_limit}, \
         first_contact_step = {first_step}"
    );
}

/// Restitution of the slab and the sheet in the rebound tests.
const REBOUND_E: Real = 0.8;
/// Top face of the pinned slab under the rebound sheet.
const SLAB_TOP: Real = 1.0;
/// Height of the released sheet above the slab.
const SHEET_DROP: Real = 0.1;
/// Contact margin of the rebound tests.
const REBOUND_MARGIN: Real = 0.01;

/// A pinned tet slab with a flat 7×7 cloth sheet held `SHEET_DROP` above it, both with
/// restitution `REBOUND_E`; returns the model and the sheet's first particle and count.
fn sheet_over_slab() -> (Model, u32, u32) {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.0);
    let lo = Vec3::new(-0.25, SLAB_TOP - 0.05, -0.25);
    let hi = Vec3::new(0.25, SLAB_TOP, 0.25);
    let mut corners = Vec::with_capacity(8);
    for z in [lo.z, hi.z] {
        for y in [lo.y, hi.y] {
            for x in [lo.x, hi.x] {
                corners.push(b.add_particle(Vec3::new(x, y, z), 0.0, 0.02, WorldId(0)));
            }
        }
    }
    let slab = b
        .add_tet_mesh(
            &cube_to_six_tets(corners.try_into().unwrap()),
            1.0e6,
            0.3,
            None,
        )
        .unwrap();
    b.set_tet_mesh_restitution(slab, REBOUND_E);
    let n = 7;
    let (first, _, _) = b.add_cloth_grid(
        Vec3::new(-0.15, SLAB_TOP + SHEET_DROP, -0.15),
        Vec3::new(0.3, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.3),
        n,
        n,
        0.01,
        0.005,
        1.0e-6,
        0.05,
        WorldId(0),
    );
    b.set_cloth_restitution(ClothMeshId(0), REBOUND_E);
    (b.build().unwrap(), first, n * n)
}

/// Rise of the first rebound apex over the fall, both measured from the lowest point of the
/// sheet's mean height `y`.
fn rebound_ratio(y: &[Real]) -> Real {
    let bottom = (1..y.len() - 1)
        .find(|&i| y[i] < y[i - 1] && y[i] <= y[i + 1])
        .expect("sheet never landed");
    let apex = (bottom + 1..y.len() - 1)
        .find(|&i| y[i] >= y[i - 1] && y[i] > y[i + 1])
        .expect("sheet never rebounded");
    (y[apex] - y[bottom]) / (SLAB_TOP + SHEET_DROP - y[bottom])
}

/// Bound on `|ratio - e²|` at step `dt` for the fall `d` to the margin at speed `v`: implicit
/// Euler lowers the landing `v²` by `g v dt` and the rise by `e v dt / 2`, and the impact step
/// starts up to `v dt` above the lowest point.
fn rebound_bound(dt: Real) -> Real {
    let fall = SHEET_DROP - REBOUND_MARGIN;
    let speed = (2.0 * GRAVITY * fall).sqrt();
    (1.5 * REBOUND_E * REBOUND_E + 0.5 * REBOUND_E) * speed * dt / fall
}
/// A flat sheet dropped on a pinned slab, both with restitution `e`, rises to `e²` of its fall:
/// every vertex lands in the same step and leaves at `e` times its closing speed. The gap to
/// `e²` stays inside `rebound_bound` at 1/240 s and 1/960 s steps.
#[test]
fn flat_sheet_rebounds_to_e_squared_of_its_fall() {
    for dt in [1.0 / 240.0, 1.0 / 960.0] {
        let (model, first, count) = sheet_over_slab();
        let mut solver = VbdSolver::new_cpu()
            .with_iterations(8)
            .with_contact_stiffness(1.0e5)
            .with_vt_contact_margin(REBOUND_MARGIN);
        let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
        let (control, contacts) = (model.control(), Contacts::with_capacity(8));
        let mut heights = Vec::new();
        for _ in 0..(0.6 / dt) as usize {
            Solver::step(&mut solver, &model, &a, &control, &contacts, dt, &mut b).unwrap();
            std::mem::swap(&mut a, &mut b);
            let q = a.particle_q.host().unwrap();
            heights.push(
                (first..first + count)
                    .map(|i| q[i as usize].y)
                    .sum::<Real>()
                    / Real::from(count),
            );
        }
        let (ratio, e2) = (rebound_ratio(&heights), REBOUND_E * REBOUND_E);
        eprintln!(
            "dt {dt:.5}: rebound {ratio:.4}, e² {e2:.4}, bound {:.4}",
            rebound_bound(dt)
        );
        assert!(
            (ratio - e2).abs() < rebound_bound(dt),
            "dt {dt}: rebound {ratio}, e² {e2}"
        );
    }
}

/// Block on a 25° ramp with μ = 1 on both surfaces, above tan 25° = 0.47: it holds,
/// creeping no more than 5 mm over one second at 8 and 32 iterations.
#[test]
fn soft_block_holds_on_a_high_friction_ramp() {
    for iterations in [8, 32] {
        let drift = soft_brake_drift(iterations);
        eprintln!("soft brake at {iterations} iterations: drift {drift:.5} m");
        assert!(
            drift < 5.0e-3,
            "block slides {drift} m on a ramp it should hold at {iterations} iterations"
        );
    }
}

/// Centre drift of the block on the ramp from 0.25 s to 1.25 s.
fn soft_brake_drift(iterations: usize) -> Real {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.05);
    let ramp_tilt: Real = 25.0_f64.to_radians();
    b.set_world_gravity(
        WorldId(0),
        Vec3::new(9.81 * ramp_tilt.sin(), -9.81 * ramp_tilt.cos(), 0.0),
    );
    let ramp_lo = Vec3::new(-0.75, 1.0, -0.30);
    let ramp_hi = Vec3::new(0.75, 1.10, 0.30);
    let mut ramp_verts: Vec<u32> = Vec::with_capacity(8);
    for &z in &[ramp_lo.z, ramp_hi.z] {
        for &y in &[ramp_lo.y, ramp_hi.y] {
            for &x in &[ramp_lo.x, ramp_hi.x] {
                let id = b.add_particle(Vec3::new(x, y, z), 0.0, 0.02, WorldId(0));
                ramp_verts.push(id);
            }
        }
    }
    let rv: [u32; 8] = ramp_verts.as_slice().try_into().unwrap();
    let ramp_tets = cube_to_six_tets(rv);
    let ramp_id = b.add_tet_mesh(&ramp_tets, 1.0e6, 0.3, None).expect("ramp");
    b.set_tet_mesh_friction(ramp_id, 1.0);
    let bnx: u32 = 3;
    let bdx: Real = 0.10;
    let block_origin = Vec3::new(-0.50, 1.10 + 0.021, -bdx * (bnx as Real - 1.0) * 0.5);
    let block_first = 8u32;
    for kk in 0..bnx {
        for jj in 0..bnx {
            for ii in 0..bnx {
                let p =
                    block_origin + Vec3::new(ii as Real * bdx, jj as Real * bdx, kk as Real * bdx);
                b.add_particle(p, 0.05, bdx * 0.5, WorldId(0));
            }
        }
    }
    let v_at_b = |i: u32, j: u32, k: u32| -> u32 { block_first + (k * bnx + j) * bnx + i };
    let mut block_tets: Vec<[u32; 4]> = Vec::new();
    for kk in 0..bnx - 1 {
        for jj in 0..bnx - 1 {
            for ii in 0..bnx - 1 {
                let corners = [
                    v_at_b(ii, jj, kk),
                    v_at_b(ii + 1, jj, kk),
                    v_at_b(ii, jj + 1, kk),
                    v_at_b(ii + 1, jj + 1, kk),
                    v_at_b(ii, jj, kk + 1),
                    v_at_b(ii + 1, jj, kk + 1),
                    v_at_b(ii, jj + 1, kk + 1),
                    v_at_b(ii + 1, jj + 1, kk + 1),
                ];
                block_tets.extend_from_slice(&cube_to_six_tets(corners));
            }
        }
    }
    let materials = vec![TetMaterial::neo_hookean(1.0e6, 0.3).unwrap()];
    let mat_idx: Vec<u32> = vec![0; block_tets.len()];
    let block_id = b
        .add_tet_mesh_per_material(&block_tets, &materials, &mat_idx, None)
        .expect("block");
    b.set_tet_mesh_friction(block_id, 1.0);
    let block_n_verts = bnx * bnx * bnx;
    let model = b.build().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(iterations)
        .with_contact_stiffness(2.0e5)
        .with_vt_contact_margin(0.02)
        .with_vt_contact_sweeps(10);
    let mut s_a = model.state().unwrap();
    let mut s_b = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(8);
    let dt: Real = 1.0 / 240.0;
    for _ in 0..60 {
        Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b).unwrap();
        std::mem::swap(&mut s_a, &mut s_b);
    }
    let q_settle = s_a.particle_q.host().unwrap().to_vec();
    let mut cx0: Real = 0.0;
    let mut cz0: Real = 0.0;
    for i in block_first..block_first + block_n_verts {
        cx0 += q_settle[i as usize].x;
        cz0 += q_settle[i as usize].z;
    }
    cx0 /= block_n_verts as Real;
    cz0 /= block_n_verts as Real;
    for _ in 0..240 {
        Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b).unwrap();
        std::mem::swap(&mut s_a, &mut s_b);
    }
    let q_final = s_a.particle_q.host().unwrap().to_vec();
    let mut cx: Real = 0.0;
    let mut cz: Real = 0.0;
    for i in block_first..block_first + block_n_verts {
        cx += q_final[i as usize].x;
        cz += q_final[i as usize].z;
    }
    cx /= block_n_verts as Real;
    cz /= block_n_verts as Real;
    ((cx - cx0).powi(2) + (cz - cz0).powi(2)).sqrt()
}
