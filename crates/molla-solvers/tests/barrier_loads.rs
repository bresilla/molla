//! Gravity of the model in `BarrierSolver`. An implicit step
//! under a constant acceleration `a` ends after `n` steps of `h` at `v = n h a`, moved by
//! `n (n + 1) / 2 h² a`.

use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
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

fn refusal(m: &Model, start: &State) -> String {
    let mut out = m.state().unwrap();
    step(&mut BarrierSolver::new(), m, start, &mut out)
        .unwrap_err()
        .to_string()
}

#[test]
fn worlds_with_different_gravity_are_refused() {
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
fn the_gpu_falls_with_the_gravity_of_the_model() {
    use molla_compute::Engine;
    let engine = Engine::new_gpu().unwrap();
    let moon = Vec3::new(0.3, -1.62, 0.1);
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), moon);
    b.add_particle(Vec3::ZERO, 0.02, 0.001, WorldId(0));
    let m = b.build().unwrap();
    let (a, mut out) = (m.state().unwrap(), m.state().unwrap());
    let mut solver = BarrierSolver::new_gpu(&engine).unwrap();
    step(&mut solver, &m, &a, &mut out).unwrap();
    let v = out.particle_qd.host().unwrap()[0];
    assert!((v - moon * H).length() < 1.0e-5, "{v:?}");
}
