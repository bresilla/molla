//! Loads on `BarrierSolver`: gravity of the model and forces of the state. An implicit step
//! under a constant acceleration `a` ends after `n` steps of `h` at `v = n h a`, moved by
//! `n (n + 1) / 2 h² a`.

use molla_core::{BodyId, WorldId};
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State};
use molla_solvers::{BarrierSolver, Solver};

const H: Real = 1.0 / 60.0;

fn step(solver: &mut BarrierSolver, m: &Model, a: &State, b: &mut State) -> molla_core::Result<()> {
    solver.step(m, a, &m.control(), &Contacts::with_capacity(0), H, b)
}

fn run(m: &Model, start: State, steps: usize) -> State {
    let mut solver = BarrierSolver::new();
    let (mut a, mut b) = (start, m.state().unwrap());
    for _ in 0..steps {
        step(&mut solver, m, &a, &mut b).unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a
}

fn close(value: Vec3, exact: Vec3, what: &str) {
    let scale = exact.length().max(1.0e-3);
    assert!(
        (value - exact).length() < 1.0e-6 * scale,
        "{what}: {value:?} against {exact:?}"
    );
}

/// A particle, a ball and a box, far apart, under `gravity`.
fn falling(gravity: Vec3) -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), gravity);
    b.add_particle(Vec3::ZERO, 0.02, 0.001, WorldId(0));
    let at = |x: Real| Transform::from_translation(Vec3::X * x);
    let ball = b.add_body(BodyParams::new().with_mass(0.5).with_pose(at(5.0)));
    b.add_shape_sphere(ball, 0.1, Transform::IDENTITY).unwrap();
    let cube = b.add_body(BodyParams::new().with_mass(0.5).with_pose(at(10.0)));
    b.add_shape_box(cube, Vec3::splat(0.1), Transform::IDENTITY)
        .unwrap();
    b.build().unwrap()
}

#[test]
fn everything_falls_with_the_gravity_of_the_model() {
    let moon = Vec3::new(0.3, -1.62, 0.1);
    let mut m = falling(moon);
    let n = 30;
    let fallen = (n * (n + 1) / 2) as Real * H * H;
    let start = m.state().unwrap();
    let end = run(&m, start, n);
    close(end.particle_q.host().unwrap()[0], moon * fallen, "particle");
    for (body, x) in [(0, 5.0), (1, 10.0)] {
        let moved = end.body_q.host().unwrap()[body].position - Vec3::X * x;
        close(moved, moon * fallen, "body");
    }
    m.gravity.host_mut().unwrap()[0] = Vec3::ZERO;
    let speed = end.particle_qd.host().unwrap()[0];
    let later = run(&m, end, 1);
    close(
        later.particle_qd.host().unwrap()[0],
        speed,
        "speed after gravity is turned off",
    );
}

#[test]
fn particle_forces_act_until_they_are_changed() {
    let g = Vec3::NEG_Y * molla_math::GRAVITY;
    let mut b = ModelBuilder::new();
    let masses = [0.02, 0.05, 0.01];
    for (i, m) in masses.into_iter().enumerate() {
        b.add_particle(Vec3::X * i as Real, m, 0.001, WorldId(0));
    }
    let held = b.add_particle(Vec3::X * 3.0, 0.01, 0.001, WorldId(0));
    b.pin_particle(held);
    let m = b.build().unwrap();
    let mut start = m.state().unwrap();
    let push = Vec3::new(0.2, 0.0, -0.1);
    start
        .particle_f
        .host_mut()
        .unwrap()
        .copy_from_slice(&[-g * masses[0], push, Vec3::ZERO, push]);
    let n = 30;
    let end = run(&m, start, n);
    let v = end.particle_qd.host().unwrap();
    let time = n as Real * H;
    assert!(
        v[0].length() < 1.0e-9,
        "carried particle moves at {:?}",
        v[0]
    );
    close(v[1], (g + push / masses[1]) * time, "pushed particle");
    close(v[2], g * time, "free particle");
    assert_eq!(v[3], Vec3::ZERO, "pinned particle");
}

/// A bob on a spring, pulled by a force: the step balances inertia, spring, weight and force.
#[test]
fn a_force_stretches_a_spring_with_the_weight() {
    let (mass, stiffness, pull) = (0.01, 200.0, 0.3);
    let mut b = ModelBuilder::new();
    let top = b.add_particle(Vec3::Y, 0.0, 0.001, WorldId(0));
    b.pin_particle(top);
    let bob = b.add_particle(Vec3::Y * 0.9, mass, 0.001, WorldId(0));
    b.add_distance_constraint(top, bob, 0.1, 1.0 / stiffness, 2.0);
    let m = b.build().unwrap();
    let mut start = m.state().unwrap();
    start.particle_f.host_mut().unwrap()[bob as usize] = Vec3::NEG_Y * pull;
    let end = run(&m, start, 1);
    let drop = 0.9 - end.particle_q.host().unwrap()[bob as usize].y;
    let load = mass * molla_math::GRAVITY + pull;
    let exact = load * H * H / (mass + stiffness * H * H);
    assert!(
        (drop / exact - 1.0).abs() < 1.0e-6,
        "{drop:e} m against {exact:e} m"
    );
}

fn refusal(m: &Model, start: &State) -> String {
    let mut out = m.state().unwrap();
    step(&mut BarrierSolver::new(), m, start, &mut out)
        .unwrap_err()
        .to_string()
}

#[test]
fn loads_that_are_not_integrated_are_refused_by_name() {
    let m = falling(Vec3::NEG_Y);
    let mut start = m.state().unwrap();
    start.body_f.host_mut().unwrap()[1] = SpatialVector::new(Vec3::X, Vec3::ZERO);
    let message = refusal(&m, &start);
    assert!(message.contains("body wrenches"), "{message}");

    let mut start = m.state().unwrap();
    start.particle_f.host_mut().unwrap()[0].y = Real::NAN;
    let message = refusal(&m, &start);
    assert!(message.contains("particle forces"), "{message}");

    let mut b = ModelBuilder::new();
    b.add_particle(Vec3::ZERO, 0.02, 0.001, WorldId(0));
    b.add_shape_plane(
        BodyId::NONE,
        Vec3::Y,
        Transform::from_translation(Vec3::NEG_Y),
    )
    .unwrap();
    b.set_world_gravity(WorldId(1), Vec3::X);
    let m = b.build().unwrap();
    let message = refusal(&m, &m.state().unwrap());
    assert!(message.contains("different gravity"), "{message}");
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires GPU; run via make test-ppf-gpu"]
fn the_gpu_falls_with_the_model_and_refuses_forces_and_air() {
    use molla_compute::Engine;
    use molla_solvers::vbd_air::Air;
    let engine = Engine::new_gpu().unwrap();
    let moon = Vec3::new(0.3, -1.62, 0.1);
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), moon);
    b.add_particle(Vec3::ZERO, 0.02, 0.001, WorldId(0));
    let m = b.build().unwrap();
    let (mut a, mut out) = (m.state().unwrap(), m.state().unwrap());
    let mut solver = BarrierSolver::new_gpu(&engine).unwrap();
    step(&mut solver, &m, &a, &mut out).unwrap();
    let v = out.particle_qd.host().unwrap()[0];
    assert!((v - moon * H).length() < 1.0e-5, "{v:?}");

    a.particle_f.host_mut().unwrap()[0] = Vec3::X;
    let message = step(&mut solver, &m, &a, &mut out).unwrap_err().to_string();
    assert!(message.contains("particle forces on the GPU"), "{message}");
    a.particle_f.host_mut().unwrap()[0] = Vec3::ZERO;
    solver.air = Air::new(Vec3::X);
    let message = step(&mut solver, &m, &a, &mut out).unwrap_err().to_string();
    assert!(message.contains("air on the GPU"), "{message}");
}
