//! Symplectic Euler of the articulated solver on frictionless trees: bounded energy,
//! exact cyclic and angular momenta, first-order agreement with RK4 and the Euler fallback.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State};
use molla_solvers::{FeatherstoneSolver, Integrator, Solver, SymplecticSettings};

const G: Real = 9.81;
/// Substep of the double_pendulum and cartpole example scenes: 1/30 s frames of 8 world steps of 8 substeps.
const H: Real = 1.0 / 1920.0;

fn settled(model: &Model, mut state: State) -> State {
    molla_sim::eval_fk(model, &mut state).unwrap();
    molla_sim::eval_body_velocities(model, &mut state).unwrap();
    state
}

fn box_inertia(mass: Real, half: Vec3) -> Mat3 {
    Mat3::from_diagonal(
        Vec3::new(
            half.y * half.y + half.z * half.z,
            half.x * half.x + half.z * half.z,
            half.x * half.x + half.y * half.y,
        ) * (mass / 3.0),
    )
}

/// double_pendulum scene: ball bobs at 120° and 150° from hanging, and the energy above rest.
fn double_pendulum() -> (Model, State, Real) {
    let pivot = Vec3::new(0.0, 2.2, 0.0);
    let lengths = [0.85, 0.75];
    let masses = [1.6, 1.0];
    let radii = [0.11, 0.09];
    let angles: [Real; 2] = [120.0_f64.to_radians(), 150.0_f64.to_radians()];
    let mut points = vec![pivot];
    for (angle, length) in angles.iter().zip(lengths) {
        let last = *points.last().unwrap();
        points.push(last + Vec3::new(angle.sin(), -angle.cos(), 0.0) * length);
    }
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
    let bodies: Vec<BodyId> = (0..2)
        .map(|i| {
            b.add_body(
                BodyParams::new()
                    .with_pose(Transform::from_translation(points[i + 1]))
                    .with_mass(masses[i])
                    .with_inertia(Mat3::from_diagonal(Vec3::splat(
                        0.4 * masses[i] * radii[i] * radii[i],
                    ))),
            )
        })
        .collect();
    for i in 0..2 {
        let anchor = Transform::from_translation(points[i]);
        let parent = if i == 0 { BodyId::NONE } else { bodies[i - 1] };
        let parent_frame = if i == 0 {
            anchor
        } else {
            Transform::from_translation(points[i])
                .inverse()
                .compose(&anchor)
        };
        let child_frame = Transform::from_translation(points[i + 1])
            .inverse()
            .compose(&anchor);
        b.add_joint_revolute(parent, bodies[i], parent_frame, child_frame, Vec3::Z)
            .unwrap();
    }
    let model = b.build().unwrap();
    let state = settled(&model, model.state().unwrap());
    let rest =
        G * (masses[0] * (pivot.y - lengths[0]) + masses[1] * (pivot.y - lengths[0] - lengths[1]));
    let available = energy(&model, &state) - rest;
    (model, state, available)
}

const CART_MASS: Real = 0.8;
const POLE_MASS: Real = 1.2;
const POLE_LENGTH: Real = 1.0;

/// cartpole scene: frictionless prismatic cart along x, pole 12° from upright.
fn cartpole() -> (Model, State) {
    let rail = Vec3::new(0.0, 0.9, 0.0);
    let half = 0.5 * POLE_LENGTH;
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
    let cart = b.add_body(
        BodyParams::new()
            .with_pose(Transform::from_translation(rail))
            .with_mass(CART_MASS)
            .with_inertia(box_inertia(CART_MASS, Vec3::new(0.2, 0.08, 0.15))),
    );
    let pole = b.add_body(
        BodyParams::new()
            .with_pose(Transform::from_translation(
                rail + Vec3::new(0.0, half, 0.0),
            ))
            .with_mass(POLE_MASS)
            .with_inertia(box_inertia(POLE_MASS, Vec3::new(0.02, half, 0.02))),
    );
    b.add_joint_prismatic(
        BodyId::NONE,
        cart,
        Transform::from_translation(rail),
        Transform::IDENTITY,
        Vec3::X,
    )
    .unwrap();
    b.add_joint_revolute(
        cart,
        pole,
        Transform::IDENTITY,
        Transform::from_translation(Vec3::new(0.0, -half, 0.0)),
        Vec3::Z,
    )
    .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    let hinge = model.joint_coord_offset.host().unwrap()[1] as usize;
    state.joint_q.host_mut().unwrap()[hinge] = 12.0_f64.to_radians();
    let state = settled(&model, state);
    (model, state)
}

/// Kinetic plus potential energy from body poses and COM velocities.
fn energy(model: &Model, state: &State) -> Real {
    let masses = model.body_mass.host().unwrap();
    let coms = model.body_com.host().unwrap();
    let inertias = model.body_inertia.host().unwrap();
    let poses = state.body_q.host().unwrap();
    let velocities = state.body_qd.host().unwrap();
    let gravity = model.gravity.host().unwrap()[0];
    (0..model.body_count)
        .map(|i| {
            let rotation = Mat3::from_quat(poses[i].rotation);
            let inertia = rotation * inertias[i] * rotation.transpose();
            let com = poses[i].transform_point(coms[i]);
            0.5 * masses[i] * velocities[i].linear.length_squared()
                + 0.5 * velocities[i].angular.dot(inertia * velocities[i].angular)
                - masses[i] * gravity.dot(com)
        })
        .sum()
}

/// World linear momentum and angular momentum about the world origin.
fn momenta(model: &Model, state: &State) -> (Vec3, Vec3) {
    let masses = model.body_mass.host().unwrap();
    let coms = model.body_com.host().unwrap();
    let inertias = model.body_inertia.host().unwrap();
    let poses = state.body_q.host().unwrap();
    let velocities = state.body_qd.host().unwrap();
    (0..model.body_count).fold((Vec3::ZERO, Vec3::ZERO), |(p, l), i| {
        let rotation = Mat3::from_quat(poses[i].rotation);
        let inertia = rotation * inertias[i] * rotation.transpose();
        let linear = velocities[i].linear * masses[i];
        let com = poses[i].transform_point(coms[i]);
        (
            p + linear,
            l + inertia * velocities[i].angular + com.cross(linear),
        )
    })
}

/// Steps `seconds` at `h`, calling `observe` with the time after every step.
fn simulate(
    model: &Model,
    start: &State,
    solver: &mut FeatherstoneSolver,
    h: Real,
    seconds: Real,
    mut observe: impl FnMut(Real, &State, &FeatherstoneSolver),
) -> State {
    let mut state = start.clone_host().unwrap();
    let mut next = state.clone_host().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    for k in 1..=(seconds / h).round() as usize {
        solver
            .step(model, &state, &control, &contacts, h, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
        observe(k as Real * h, &state, solver);
    }
    state
}

fn symplectic() -> FeatherstoneSolver {
    FeatherstoneSolver::new_cpu().with_integrator(Integrator::SymplecticEuler)
}

/// Largest |e| and least-squares slope of `e(t)`.
#[derive(Default)]
struct Drift {
    max: Real,
    sums: [Real; 5],
}

impl Drift {
    fn add(&mut self, t: Real, e: Real) {
        self.max = self.max.max(e.abs());
        for (sum, term) in self.sums.iter_mut().zip([1.0, t, e, t * t, t * e]) {
            *sum += term;
        }
    }

    fn slope(&self) -> Real {
        let [n, t, e, tt, te] = self.sums;
        (n * te - t * e) / (n * tt - t * t)
    }
}

/// Relative energy drift over `seconds` at the scene substep, with the quasi-Newton iteration
/// count of every substep.
fn energy_drift(model: &Model, start: &State, scale: Real, seconds: Real) -> (Drift, Vec<u32>) {
    let e0 = energy(model, start);
    let mut drift = Drift::default();
    let mut iterations = Vec::new();
    simulate(
        model,
        start,
        &mut symplectic(),
        H,
        seconds,
        |t, state, solver| {
            drift.add(t, (energy(model, state) - e0) / scale);
            iterations.push(solver.symplectic_stats().last_iterations);
        },
    );
    iterations.sort_unstable();
    (drift, iterations)
}

fn iteration_summary(iterations: &[u32]) -> String {
    format!(
        "iterations median {}, max {}",
        iterations[iterations.len() / 2],
        iterations.last().unwrap()
    )
}

#[test]
fn double_pendulum_energy_stays_bounded_over_100_s() {
    let (model, state, available) = double_pendulum();
    let (drift, iterations) = energy_drift(&model, &state, available, 100.0);
    eprintln!(
        "double pendulum: max {:.4e}, slope {:.3e} per s, {}",
        drift.max,
        drift.slope(),
        iteration_summary(&iterations)
    );
    assert!(drift.max < 3.5e-3, "relative energy error {}", drift.max);
    assert!(
        drift.slope().abs() < 1e-6,
        "relative energy slope {} per s",
        drift.slope()
    );
}

#[test]
fn cartpole_energy_stays_bounded_over_100_s() {
    let (model, state) = cartpole();
    let (drift, iterations) = energy_drift(&model, &state, POLE_MASS * G * POLE_LENGTH, 100.0);
    eprintln!(
        "cartpole: max {:.4e}, slope {:.3e} per s, {}",
        drift.max,
        drift.slope(),
        iteration_summary(&iterations)
    );
    assert!(drift.max < 8e-4, "relative energy error {}", drift.max);
    assert!(
        drift.slope().abs() < 1e-6,
        "relative energy slope {} per s",
        drift.slope()
    );
}

#[test]
fn cartpole_horizontal_momentum_is_exact_every_step() {
    let (model, state) = cartpole();
    let scale = (CART_MASS + POLE_MASS) * (G * POLE_LENGTH).sqrt();
    let start = momenta(&model, &state).0.x;
    let mut worst: Real = 0.0;
    simulate(
        &model,
        &state,
        &mut symplectic(),
        H,
        100.0,
        |t, state, _| {
            let error = (momenta(&model, state).0.x - start).abs() / scale;
            assert!(error < 1e-12, "momentum error {error} at {t} s");
            worst = worst.max(error);
        },
    );
    eprintln!("cartpole momentum: worst {worst:.3e}");
    assert!(worst.is_finite());
}

/// Free body of inertia diag(0.1, 0.2, 0.3) with its COM `com` off the joint origin.
fn spinning_body(omega: Vec3, com: Vec3, velocity: Vec3) -> (Model, State) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let body = b.add_body(
        BodyParams::new()
            .with_mass(2.0)
            .with_inertia(Mat3::from_diagonal(Vec3::new(0.1, 0.2, 0.3)))
            .with_com(com),
    );
    b.add_joint_free(
        BodyId::NONE,
        body,
        Transform::from_translation(Vec3::new(0.3, 1.0, -0.2)),
        Transform::IDENTITY,
    )
    .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state.joint_qd.host_mut().unwrap().copy_from_slice(&[
        velocity.x, velocity.y, velocity.z, omega.x, omega.y, omega.z,
    ]);
    let state = settled(&model, state);
    (model, state)
}

/// Largest change of world linear and angular momentum over `seconds` at 1/240 s, relative to
/// the largest momentum term: `|P|` and `|L₀| + |c|·|P|` for the COM position `c`; and the
/// largest relative change of kinetic energy.
fn momentum_error(model: &Model, state: &State, seconds: Real) -> (Real, Real, Real) {
    let (p0, l0) = momenta(model, state);
    let e0 = energy(model, state);
    let mut worst = (0.0, 0.0, 0.0);
    simulate(
        model,
        state,
        &mut symplectic(),
        1.0 / 240.0,
        seconds,
        |_, state, _| {
            let (p, l) = momenta(model, state);
            let pose = state.body_q.host().unwrap()[0];
            let arm = pose
                .transform_point(model.body_com.host().unwrap()[0])
                .length();
            let scale = l0.length() + arm * p0.length();
            worst.0 = Real::max(worst.0, (p - p0).length() / p0.length().max(1.0));
            worst.1 = Real::max(worst.1, (l - l0).length() / scale);
            worst.2 = Real::max(worst.2, (energy(model, state) - e0).abs() / e0);
        },
    );
    worst
}

#[test]
fn free_body_world_angular_momentum_is_exact() {
    let cases = [
        (
            "intermediate axis",
            Vec3::new(1e-3, 3.0, 1e-3),
            Vec3::ZERO,
            Vec3::ZERO,
            1e-5,
        ),
        (
            "major axis",
            Vec3::new(1e-3, 1e-3, 3.0),
            Vec3::ZERO,
            Vec3::ZERO,
            1e-10,
        ),
        (
            "intermediate axis, offset COM, drifting",
            Vec3::new(1e-3, 3.0, 1e-3),
            Vec3::new(0.15, -0.05, 0.1),
            Vec3::new(0.4, -0.2, 0.3),
            1e-2,
        ),
    ];
    for (name, omega, com, velocity, energy_bound) in cases {
        let (model, state) = spinning_body(omega, com, velocity);
        let (linear, angular, kinetic) = momentum_error(&model, &state, 100.0);
        eprintln!("{name}: linear {linear:.3e}, angular {angular:.3e}, energy {kinetic:.3e}");
        assert!(linear < 1e-12, "{name}: linear momentum error {linear}");
        assert!(angular < 1e-12, "{name}: angular momentum error {angular}");
        assert!(
            kinetic < energy_bound,
            "{name}: kinetic energy error {kinetic}"
        );
    }
}

/// Two asymmetric bodies on ball joints below a fixed pivot, launched out of plane.
fn spherical_double_pendulum() -> (Model, State, Vec3) {
    let pivot = Vec3::new(0.0, 2.0, 0.0);
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
    let upper = b.add_body(
        BodyParams::new()
            .with_pose(Transform::from_translation(
                pivot + Vec3::new(0.0, -0.6, 0.0),
            ))
            .with_mass(1.5)
            .with_inertia(Mat3::from_diagonal(Vec3::new(0.02, 0.05, 0.04))),
    );
    let lower = b.add_body(
        BodyParams::new()
            .with_pose(Transform::from_translation(
                pivot + Vec3::new(0.0, -1.1, 0.0),
            ))
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::new(0.01, 0.03, 0.02))),
    );
    b.add_joint_ball(
        BodyId::NONE,
        upper,
        Transform::from_translation(pivot),
        Transform::from_translation(Vec3::new(0.0, 0.6, 0.0)),
    )
    .unwrap();
    b.add_joint_ball(
        upper,
        lower,
        Transform::from_translation(Vec3::new(0.0, -0.2, 0.0)),
        Transform::from_translation(Vec3::new(0.0, 0.3, 0.0)),
    )
    .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state
        .joint_qd
        .host_mut()
        .unwrap()
        .copy_from_slice(&[2.0, 0.5, 1.0, -1.0, 3.0, 0.5]);
    let state = settled(&model, state);
    (model, state, pivot)
}

#[test]
fn ball_chain_energy_is_bounded_and_vertical_momentum_exact() {
    let (model, state, pivot) = spherical_double_pendulum();
    let vertical = |state: &State| {
        let (p, l) = momenta(&model, state);
        (l - pivot.cross(p)).y
    };
    let (_, l0) = momenta(&model, &state);
    let (e0, start) = (energy(&model, &state), vertical(&state));
    let mut rest = state.clone_host().unwrap();
    rest.joint_qd.host_mut().unwrap().fill(0.0);
    let kinetic = e0 - energy(&model, &settled(&model, rest));
    let mut drift = Drift::default();
    let mut worst: Real = 0.0;
    simulate(
        &model,
        &state,
        &mut symplectic(),
        H,
        100.0,
        |t, state, _| {
            drift.add(t, (energy(&model, state) - e0) / kinetic);
            worst = worst.max((vertical(state) - start).abs() / l0.length());
        },
    );
    eprintln!(
        "ball chain: energy max {:.4e}, slope {:.3e} per s, vertical momentum {worst:.3e}",
        drift.max,
        drift.slope()
    );
    assert!(worst < 1e-12, "vertical angular momentum error {worst}");
    assert!(drift.max < 1e-2, "relative energy error {}", drift.max);
    assert!(
        drift.slope().abs() < 1e-6,
        "relative energy slope {} per s",
        drift.slope()
    );
}

/// Pendulum swinging about world Z on a hinge, or on a ball joint with its X and Y axes locked.
fn z_pendulum(locked_ball: bool) -> (Model, State) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
    let bob = b.add_body(
        BodyParams::new()
            .with_pose(Transform::from_translation(Vec3::new(0.0, -0.8, 0.0)))
            .with_mass(1.3)
            .with_inertia(Mat3::from_diagonal(Vec3::new(0.02, 0.03, 0.04))),
    );
    let pivot = Transform::IDENTITY;
    let arm = Transform::from_translation(Vec3::new(0.0, 0.8, 0.0));
    let rates: &[Real] = if locked_ball {
        let joint = b.add_joint_ball(BodyId::NONE, bob, pivot, arm).unwrap();
        b.set_joint_limits(
            joint,
            &[0.0, 0.0, Real::NEG_INFINITY],
            &[0.0, 0.0, Real::INFINITY],
        )
        .unwrap();
        &[0.0, 0.0, 5.0]
    } else {
        b.add_joint_revolute(BodyId::NONE, bob, pivot, arm, Vec3::Z)
            .unwrap();
        &[5.0]
    };
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state.joint_qd.host_mut().unwrap().copy_from_slice(rates);
    let state = settled(&model, state);
    (model, state)
}

#[test]
fn locked_ball_axes_follow_the_hinge() {
    let (hinge_model, hinge_state) = z_pendulum(false);
    let (ball_model, ball_state) = z_pendulum(true);
    let hinge = simulate(
        &hinge_model,
        &hinge_state,
        &mut symplectic(),
        H,
        5.0,
        |_, _, _| {},
    );
    let mut solver = symplectic();
    let ball = simulate(&ball_model, &ball_state, &mut solver, H, 5.0, |_, _, _| {});
    let position = |s: &State| s.body_q.host().unwrap()[0].position;
    let gap = (position(&ball) - position(&hinge)).length();
    let stats = solver.symplectic_stats();
    eprintln!("locked ball: gap {gap:.3e}, {stats:?}");
    assert_eq!(stats.fallbacks, 0);
    assert!(gap < 1e-9, "bob position gap {gap}");
}

/// Joint coordinates of the double pendulum after `seconds` at step `h`.
fn pendulum_coordinates(solver: &mut FeatherstoneSolver, h: Real, seconds: Real) -> Vec<Real> {
    let (model, state, _) = double_pendulum();
    let end = simulate(&model, &state, solver, h, seconds, |_, _, _| {});
    end.joint_q.host().unwrap().to_vec()
}

#[test]
fn agrees_with_rk4_to_first_order() {
    let seconds = 0.25;
    let reference = pendulum_coordinates(
        &mut FeatherstoneSolver::new_cpu().with_integrator(Integrator::Rk4),
        1.0 / 3840.0,
        seconds,
    );
    let error = |h| {
        let q = pendulum_coordinates(&mut symplectic(), h, seconds);
        q.iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, Real::max)
    };
    let coarse = error(1.0 / 240.0);
    let fine = error(1.0 / 480.0);
    let ratio = coarse / fine;
    eprintln!("error against RK4: {coarse:.4e} at 1/240 s, {fine:.4e} at 1/480 s");
    assert!(
        (1.8..=2.2).contains(&ratio),
        "error ratio {ratio} ({coarse} / {fine})"
    );
}

#[test]
fn unconverged_substeps_fall_back_to_euler() {
    let (model, state) = cartpole();
    let mut solver = symplectic();
    solver.symplectic = SymplecticSettings {
        max_iterations: 1,
        tolerance: 1e-300,
        max_halvings: 3,
    };
    let steps = 50;
    let end = simulate(
        &model,
        &state,
        &mut solver,
        H,
        steps as Real * H,
        |_, _, _| {},
    );
    let stats = solver.symplectic_stats();
    assert_eq!(stats.fallbacks, steps);
    assert_eq!(stats.halvings, 3 * steps);
    assert_eq!(stats.solves, 4 * steps);
    assert!(stats.last_residual.is_finite() && stats.last_residual > 1e-300);
    let euler = simulate(
        &model,
        &state,
        &mut FeatherstoneSolver::new_cpu(),
        H,
        steps as Real * H,
        |_, _, _| {},
    );
    for (name, a, b) in [
        (
            "q",
            end.joint_q.host().unwrap(),
            euler.joint_q.host().unwrap(),
        ),
        (
            "qd",
            end.joint_qd.host().unwrap(),
            euler.joint_qd.host().unwrap(),
        ),
    ] {
        assert!(a.iter().all(|v| v.is_finite()), "{name} not finite");
        assert_eq!(a, b, "{name} differs from the Euler step");
    }
}

/// Hanging chain of 32 links 0.1 m long, hinge axes alternating z and x, every hinge at 0.2 rad.
fn long_chain() -> (Model, State) {
    let (links, length) = (32, 0.1);
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
    let top = Vec3::new(0.0, links as Real * length + 1.0, 0.0);
    let mut parent = BodyId::NONE;
    for i in 0..links {
        let body = b.add_body(
            BodyParams::new()
                .with_pose(Transform::from_translation(
                    top - Vec3::new(0.0, (i as Real + 0.5) * length, 0.0),
                ))
                .with_mass(0.5)
                .with_inertia(box_inertia(0.5, Vec3::new(0.02, 0.5 * length, 0.02))),
        );
        let x_p = if i == 0 {
            Transform::from_translation(top)
        } else {
            Transform::from_translation(Vec3::new(0.0, -0.5 * length, 0.0))
        };
        let axis = if i % 2 == 0 { Vec3::Z } else { Vec3::X };
        b.add_joint_revolute(
            parent,
            body,
            x_p,
            Transform::from_translation(Vec3::new(0.0, 0.5 * length, 0.0)),
            axis,
        )
        .unwrap();
        parent = body;
    }
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state.joint_q.host_mut().unwrap().fill(0.2);
    let state = settled(&model, state);
    (model, state)
}

#[test]
fn long_chain_converges_with_under_one_retry_per_step() {
    let (model, state) = long_chain();
    let scale = 0.5 * G * 32.0 * 0.1;
    let e0 = energy(&model, &state);
    let mut solver = symplectic();
    let mut worst: Real = 0.0;
    simulate(&model, &state, &mut solver, H, 0.5, |_, state, _| {
        worst = worst.max((energy(&model, state) - e0).abs() / scale);
    });
    let stats = solver.symplectic_stats();
    eprintln!("long chain: energy {worst:.3e}, {stats:?}");
    assert_eq!(stats.fallbacks, 0);
    assert!(worst < 2e-2, "relative energy error {worst}");
    assert!(
        stats.solves < 2 * 960,
        "{} solves for 960 substeps",
        stats.solves
    );
    assert!(
        stats.rejections > 0,
        "near-root check never rejected a solve"
    );
}

#[test]
fn non_finite_rates_take_the_euler_step() {
    for rate in [Real::NAN, 1e100, 1e155, 1e200] {
        let (model, mut state) = cartpole();
        state.joint_qd.host_mut().unwrap()[1] = rate;
        let mut solver = symplectic();
        let end = simulate(&model, &state, &mut solver, H, H, |_, _, _| {});
        let euler = simulate(
            &model,
            &state,
            &mut FeatherstoneSolver::new_cpu(),
            H,
            H,
            |_, _, _| {},
        );
        let stats = solver.symplectic_stats();
        eprintln!("hinge rate {rate:e}: {stats:?}");
        assert_eq!(stats.fallbacks, 1, "hinge rate {rate:e}");
        assert!(stats.last_residual.is_nan(), "hinge rate {rate:e}");
        let bits = |s: &State| -> Vec<u64> {
            let q = s.joint_q.host().unwrap();
            let qd = s.joint_qd.host().unwrap();
            q.iter().chain(qd.iter()).map(|v| v.to_bits()).collect()
        };
        assert_eq!(bits(&end), bits(&euler), "hinge rate {rate:e}");
    }
}
