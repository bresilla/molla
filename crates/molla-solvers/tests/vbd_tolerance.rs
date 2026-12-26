//! The VBD block-solve report and its opt-in residual stop: what every substep reports, where
//! a stopped cantilever settles, the energy a stopped substep adds, the weight a stopped cable
//! and a capped sheet carry, and a box landing on a net under a stop.

use molla_core::WorldId;
use molla_math::{GRAVITY, Mat3, Quat, Real, Transform, Vec3};
use molla_sim::{ClothMaterial, Contacts, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver, VbdStats};

const DT: Real = 1.0 / 240.0;
const PARTICLE_MASS: Real = 0.04;
const MAX_SPRING_STIFFNESS: Real = 1.0e10;

/// Panics when a substep that stopped before `iterations` ended at a residual over the
/// tolerance: a stop waits until no constraint force is still changing.
fn stopped_under(stats: &VbdStats, iterations: usize, tolerance: Real) {
    if (stats.iterations as usize) < iterations {
        assert!(
            stats.residual < tolerance,
            "a substep stopped at {} of {iterations} iterations with a residual of {} m/s^2",
            stats.iterations,
            stats.residual
        );
    }
}

/// An 8 x 8 sheet clamped along two columns, its bending springs at compliance 1e-8.
fn cantilever() -> Model {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(2.0);
    let (first, _, _) = b.add_cloth_grid_with_bending(
        Vec3::new(0.0, 1.5, -0.35),
        Vec3::X,
        Vec3::Z * 0.7,
        8,
        8,
        PARTICLE_MASS,
        0.02,
        5.0e-6,
        0.05,
        1.0e-8,
        WorldId(0),
    );
    for row in 0..8 {
        b.pin_particle(first + row * 8);
        b.pin_particle(first + row * 8 + 1);
    }
    b.build().unwrap()
}

/// Mean drop of the free edge.
fn sag(state: &State) -> Real {
    let q = state.particle_q.host().unwrap();
    1.5 - (0..8).map(|row| q[row * 8 + 7].y).sum::<Real>() / 8.0
}

/// Kinetic, gravity and spring energy, the springs at the solver's stiffness.
fn energy(model: &Model, state: &State) -> Real {
    let q = state.particle_q.host().unwrap();
    let v = state.particle_qd.host().unwrap();
    let inv_mass = model.particle_inv_mass.host().unwrap();
    let mut e = 0.0;
    for i in 0..q.len() {
        if inv_mass[i] > 0.0 {
            let m = 1.0 / inv_mass[i];
            e += 0.5 * m * v[i].length_squared() + m * GRAVITY * q[i].y;
        }
    }
    let (a, b) = (
        model.spring_a.host().unwrap(),
        model.spring_b.host().unwrap(),
    );
    let rest = model.spring_rest_length.host().unwrap();
    let compliance = model.spring_compliance.host().unwrap();
    for s in 0..a.len() {
        let k = (1.0 / compliance[s]).min(MAX_SPRING_STIFFNESS);
        let stretch = (q[a[s] as usize] - q[b[s] as usize]).length() - rest[s];
        e += 0.5 * k * stretch * stretch;
    }
    e
}

/// What 12 s of the cantilever at `iterations` and `tolerance` did.
struct Run {
    sag: Real,
    /// Iterations per substep over the last 6 s.
    settled_iterations: Real,
    /// Unconverged substeps over the last 6 s.
    settled_unconverged: u32,
    /// Largest energy rise of a converged substep over half the free mass times
    /// `tolerance² dt²`.
    rise_ratio: Real,
}

fn run(iterations: usize, tolerance: Real) -> Run {
    let model = cantilever();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(iterations)
        .with_tolerance(tolerance)
        .with_max_spring_stiffness(MAX_SPRING_STIFFNESS);
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    let free_mass = 48.0 * PARTICLE_MASS;
    let (steps, settle) = (2880, 1440);
    let (mut used, mut unconverged, mut rise_ratio) = (0u64, 0u32, 0.0 as Real);
    let mut last = energy(&model, &a);
    for step in 0..steps {
        Solver::step(&mut solver, &model, &a, &control, &contacts, DT, &mut b).unwrap();
        std::mem::swap(&mut a, &mut b);
        let stats = solver.read_stats().unwrap();
        assert_eq!(stats.substeps, 1);
        assert!(stats.iterations as usize <= iterations);
        stopped_under(&stats, iterations, tolerance);
        let e = energy(&model, &a);
        if tolerance > 0.0 && stats.unconverged == 0 {
            let bound = 0.5 * free_mass * tolerance * tolerance * DT * DT;
            rise_ratio = rise_ratio.max((e - last) / bound);
        }
        last = e;
        if step >= settle {
            used += u64::from(stats.iterations);
            unconverged += stats.unconverged;
        }
    }
    Run {
        sag: sag(&a),
        settled_iterations: used as Real / (steps - settle) as Real,
        settled_unconverged: unconverged,
        rise_ratio,
    }
}

/// Every substep reports its iterations and final residual; a read clears what it counts
/// since the last one. Without a tolerance every iteration runs and none is unconverged, and
/// more iterations end with a smaller residual.
#[test]
fn every_substep_reports_its_iterations_and_residual() {
    let model = cantilever();
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    let mut finals = Vec::new();
    for iterations in [8, 64] {
        let mut solver = VbdSolver::new_cpu()
            .with_iterations(iterations)
            .with_substeps(2)
            .with_max_spring_stiffness(MAX_SPRING_STIFFNESS);
        let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
        let mut stats = VbdStats::default();
        for _ in 0..240 {
            Solver::step(
                &mut solver,
                &model,
                &a,
                &control,
                &contacts,
                2.0 * DT,
                &mut b,
            )
            .unwrap();
            std::mem::swap(&mut a, &mut b);
            stats = solver.read_stats().unwrap();
            assert_eq!(stats.iterations as usize, iterations);
            assert_eq!((stats.substeps, stats.unconverged), (2, 0));
            assert!(stats.residual.is_finite() && stats.residual > 0.0);
            assert!(stats.max_residual >= stats.residual);
        }
        let again = solver.read_stats().unwrap();
        assert_eq!(again.substeps, 0);
        assert_eq!(again.max_residual, 0.0);
        assert_eq!(again.residual, stats.residual);
        finals.push(stats.residual);
    }
    eprintln!("final residual at 8 and 64 iterations: {finals:?} m/s^2");
    assert!(finals[1] < 0.5 * finals[0], "{finals:?}");
}

/// With a 10 m/s² tolerance at most 24, 48 or 96 iterations, the cantilever's sag after 12 s
/// is within 0.5% of the sag every one of 96 iterations reaches, while the settled substeps
/// stop well before the most; 24 iterations at 1 m/s² cannot reach it and say so.
#[test]
fn a_stopped_cantilever_settles_where_a_converged_one_does() {
    let reference = run(96, 0.0);
    assert_eq!(reference.settled_iterations, 96.0);
    for iterations in [24, 48, 96] {
        let stopped = run(iterations, 10.0);
        let error = stopped.sag / reference.sag - 1.0;
        eprintln!(
            "at most {iterations}: sag {:.5} against {:.5}, settled iterations {:.2}, \
             unconverged {}",
            stopped.sag, reference.sag, stopped.settled_iterations, stopped.settled_unconverged
        );
        assert!(error.abs() < 5.0e-3, "sag {error:e} off at {iterations}");
        assert!(
            stopped.settled_iterations < 0.75 * iterations as Real,
            "{} iterations per settled substep of at most {iterations}",
            stopped.settled_iterations
        );
    }
    assert_eq!(run(96, 10.0).settled_unconverged, 0);
    assert!(run(24, 1.0).settled_unconverged > 0);
}

/// A substep that converged to a residual acceleration under the tolerance `a` ends within
/// `½ Σm a² dt²` of the exact implicit step's incremental potential, which adds no energy: no
/// converged substep of the cantilever adds more.
#[test]
fn a_converged_substep_adds_at_most_its_residual_energy() {
    for tolerance in [30.0, 10.0, 3.0] {
        let ratio = run(96, tolerance).rise_ratio;
        eprintln!("tolerance {tolerance}: largest converged rise {ratio:.3e} of the bound");
        assert!(
            ratio <= 1.0,
            "a converged substep rose {ratio} times the bound"
        );
    }
}

/// Segment strains of a 48-particle cable hanging 4 s from its pinned top, its stretch held by
/// augmented-Lagrangian tensions, at most 72 iterations and a 1 m/s² tolerance.
fn hanging_cable_strains(tolerance: Real) -> (Vec<Real>, Real) {
    let (count, length, mass, stiffness) = (48usize, 2.6, 0.03, 5.0e5);
    let mut b = ModelBuilder::new();
    b.set_linear_damping(1.0);
    let (first, ..) = b.add_cable_polyline(
        Vec3::new(0.0, length, 0.0),
        Vec3::ZERO,
        count as u32,
        mass,
        0.02,
        stiffness,
        0.01,
        WorldId(0),
    );
    b.pin_particle(first);
    let model = b.build().unwrap();
    let rest = length / (count - 1) as Real;
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(72)
        .with_tolerance(tolerance);
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut used = 0u64;
    for _ in 0..960 {
        Solver::step(&mut solver, &model, &a, &control, &contacts, DT, &mut s).unwrap();
        std::mem::swap(&mut a, &mut s);
        let stats = solver.read_stats().unwrap();
        stopped_under(&stats, 72, tolerance);
        used += u64::from(stats.iterations);
    }
    let q = a.particle_q.host().unwrap();
    let strains = q
        .windows(2)
        .map(|w| (w[1] - w[0]).length() / rest - 1.0)
        .collect();
    let expected_top = (count - 1) as Real * mass * GRAVITY / (stiffness * rest);
    eprintln!(
        "cable at tolerance {tolerance}: {:.2} iterations per substep",
        used as Real / 960.0
    );
    (strains, expected_top)
}

/// Segment `i` from the top carries the weight of the `47 - i` particles below it: under a
/// stop, every segment ends within a tenth of the top strain of that profile.
#[test]
fn a_stopped_cable_carries_its_weight() {
    let (strains, top) = hanging_cable_strains(1.0);
    let worst = strains
        .iter()
        .enumerate()
        .map(|(i, s)| (s - (47 - i) as Real / 47.0 * top).abs())
        .fold(0.0, Real::max);
    eprintln!(
        "top strain {:.4}% against {:.4}%, worst error {:.4}%",
        100.0 * strains[0],
        100.0 * top,
        100.0 * worst
    );
    assert!(
        worst < 0.1 * top,
        "a segment is {worst} off the weight it carries"
    );
}

/// A 1 m sheet of a 100 N/m membrane capped at 5% stretch, hung 2.5 s by two corners at most 48
/// iterations and a 1 m/s² tolerance, stays within its cap over its last second.
#[test]
fn a_stopped_sheet_stays_within_its_stretch_cap() {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(1.0);
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 1.0e-3, 0.2)
        .unwrap()
        .with_bending(1.0e-5)
        .with_max_stretch(0.05);
    let grid = b
        .add_cloth_sheet(
            Vec3::new(-0.5, 1.0, -0.5),
            Vec3::X,
            Vec3::Z,
            16,
            16,
            material,
            0.005,
            WorldId(0),
        )
        .unwrap();
    b.pin_particle(grid.particle(0, 0));
    b.pin_particle(grid.particle(15, 0));
    let model = b.build().unwrap();
    let rest = model.initial_particle_q.host().unwrap().to_vec();
    let (ids, limit) = (model.stretch_limit_indices.host().unwrap().to_vec(), 0.05);
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(48)
        .with_tolerance(1.0)
        .with_stretch_limit_sweeps(0);
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let (mut used, mut worst) = (0u64, 0.0 as Real);
    for step in 0..600 {
        Solver::step(&mut solver, &model, &a, &control, &contacts, DT, &mut s).unwrap();
        std::mem::swap(&mut a, &mut s);
        let stats = solver.read_stats().unwrap();
        stopped_under(&stats, 48, 1.0);
        used += u64::from(stats.iterations);
        if step >= 360 {
            let q = a.particle_q.host().unwrap();
            for pair in ids.chunks_exact(2) {
                let (p, r) = (pair[0] as usize, pair[1] as usize);
                worst = worst.max(q[p].distance(q[r]) / rest[p].distance(rest[r]) - 1.0);
            }
        }
    }
    eprintln!(
        "capped sheet: {:.2} iterations per substep, worst stretch {:.3}%",
        used as Real / 600.0,
        100.0 * worst
    );
    assert!(worst <= 1.03 * limit, "the sheet stretches {worst}");
}

/// Height and speed (linear plus angular times half-width) of a tilted 1 kg box dropped 0.15 m
/// onto a pinned 16 x 16 net, every 1/60 s for 1 s, at four substeps of at most `iterations`.
fn box_on_net(iterations: usize, tolerance: Real) -> (Vec<(Real, Real)>, Real) {
    let (size, height, half, mass) = (0.6, 0.6, 0.1, 1.0);
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(2.5e4 / 8.0e-4, 0.35, 8.0e-4, 0.3)
        .unwrap()
        .with_bending(5.0e-5);
    let grid = b
        .add_cloth_sheet(
            Vec3::new(-size / 2.0, height, -size / 2.0),
            Vec3::X * size,
            Vec3::Z * size,
            16,
            16,
            material,
            0.012,
            WorldId(0),
        )
        .unwrap();
    for ix in 0..16 {
        for iy in 0..16 {
            b.pin_particle(grid.particle(ix, iy));
        }
    }
    let body = b.add_body(
        molla_sim::BodyParams::new()
            .with_mass(mass)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(
                mass * (2.0 * half) * (2.0 * half) / 6.0,
            )))
            .with_pose(Transform::new(
                Vec3::new(0.05, height + 0.15, 0.0),
                Quat::from_rotation_z(0.3) * Quat::from_rotation_x(0.2),
            )),
    );
    b.add_shape_box(body, Vec3::splat(half), Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(iterations)
        .with_substeps(4)
        .with_tolerance(tolerance)
        .with_contact_stiffness(5.0e4)
        .with_contact_damping(20.0);
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let (mut path, mut used) = (Vec::new(), 0u64);
    for _ in 0..60 {
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 60.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
        let stats = solver.read_stats().unwrap();
        stopped_under(&stats, iterations, tolerance);
        used += u64::from(stats.iterations) * u64::from(stats.substeps);
        let (q, v) = (
            a.body_q.host().unwrap()[body.index()],
            a.body_qd.host().unwrap()[body.index()],
        );
        path.push((q.position.y, v.linear.length() + v.angular.length() * half));
    }
    (path, used as Real / 240.0)
}

/// A box landing on a pinned net leaves every vertex residual at zero, so only the box's own
/// residual keeps a stopped substep iterating: at a 1 m/s² tolerance the landing stays within
/// 1.5 mm and 0.1 m/s of the one at 256 iterations.
#[test]
fn a_stop_waits_for_a_body_landing_on_a_net() {
    let (reference, _) = box_on_net(256, 0.0);
    let (path, used) = box_on_net(16, 1.0);
    let (height, speed) = path
        .iter()
        .zip(&reference)
        .fold((0.0, 0.0), |(h, v), (a, b)| {
            (
                Real::max(h, (a.0 - b.0).abs()),
                Real::max(v, (a.1 - b.1).abs()),
            )
        });
    eprintln!(
        "box on net: {used:.2} iterations per substep, {:.3} mm and {speed:.4} m/s off",
        1.0e3 * height
    );
    assert!(height < 1.5e-3, "the stopped box lands {height} m off");
    assert!(speed < 0.1, "the stopped box moves {speed} m/s off");
}
