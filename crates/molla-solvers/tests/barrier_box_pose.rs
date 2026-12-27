//! Box bodies in `BarrierSolver` keep the pose and the inertia the model gives them.

use molla_core::BodyId;
use molla_math::{GRAVITY, Mat3, Quat, Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State};
use molla_solvers::{BarrierSolver, Solver};

const HALF: Real = 0.1;
const MASS: Real = 2.0;

fn solid(half: Vec3) -> Vec3 {
    let s = half * half;
    Vec3::new(s.y + s.z, s.z + s.x, s.x + s.y) * (MASS / 3.0)
}

fn box_model(half: Vec3, inertia: Vec3, pose: Transform, local: Transform, floor: bool) -> Model {
    let mut b = ModelBuilder::new();
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass: MASS,
                com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            })
            .with_pose(pose),
    );
    let shape = b.add_shape_box(body, half, local).unwrap();
    b.set_shape_material(shape, 0.0, 0.0).unwrap();
    if floor {
        let ground = b
            .add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
            .unwrap();
        b.set_shape_material(ground, 0.0, 0.0).unwrap();
    }
    b.build().unwrap()
}

fn run(model: &Model, spin: Vec3, steps: usize, h: Real) -> State {
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    a.body_qd.host_mut().unwrap()[0].angular = spin;
    let mut solver = BarrierSolver::new();
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    for _ in 0..steps {
        solver
            .step(model, &a, &control, &contacts, h, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a
}

#[test]
fn a_box_that_starts_turned_keeps_its_turn_in_free_fall() {
    let turn = Quat::from_rotation_y(0.7) * Quat::from_rotation_z(0.4);
    let pose = Transform::new(Vec3::new(0.3, 2.0, -0.2), turn);
    let half = Vec3::new(0.1, 0.05, 0.08);
    let tilted = Transform::new(Vec3::ZERO, Quat::from_rotation_x(0.5));
    for local in [Transform::IDENTITY, tilted] {
        let model = box_model(half, solid(half), pose, local, false);
        let q = run(&model, Vec3::ZERO, 10, 0.01).body_q.host().unwrap()[0];
        assert!(q.rotation.dot(turn).abs() > 1.0 - 1.0e-9, "{q:?}");
        let fallen = Vec3::Y * (GRAVITY * 1.0e-4 * 55.0);
        assert!(
            q.position.distance(pose.position - fallen) < 1.0e-6,
            "{q:?}"
        );
    }
}

#[test]
fn a_turned_box_resting_on_the_floor_stays_as_it_lies() {
    let turn = Quat::from_rotation_y(0.7);
    let pose = Transform::new(Vec3::new(0.3, HALF + 1.0e-3, -0.2), turn);
    let half = Vec3::splat(HALF);
    let model = box_model(half, solid(half), pose, Transform::IDENTITY, true);
    let q = run(&model, Vec3::ZERO, 100, 0.01).body_q.host().unwrap()[0];
    assert!(q.rotation.dot(turn).abs() > 1.0 - 1.0e-9, "{q:?}");
    assert!((q.position.x - 0.3).abs() + (q.position.z + 0.2).abs() < 1.0e-6);
}

#[test]
fn a_spinning_box_tumbles_with_the_inertia_of_the_model() {
    let half = Vec3::new(0.12, 0.06, 0.03);
    let turn = Quat::from_rotation_y(0.7);
    let spin = Vec3::new(2.0, 6.0, 1.0);
    let (steps, h) = (500, 1.0e-3);
    for inertia in [solid(half), Vec3::new(0.02, 0.018, 0.012)] {
        // Torque-free motion: the angular momentum stays, the pose follows from it.
        let mut q = turn;
        let momentum = q * ((q.conjugate() * spin) * inertia);
        let n = 40_000;
        let dt = steps as Real * h / Real::from(n);
        for _ in 0..n {
            let rate = |q: Quat| q * ((q.conjugate() * momentum) / inertia);
            let mid = Quat::from_scaled_axis(rate(q) * (0.5 * dt)) * q;
            q = (Quat::from_scaled_axis(rate(mid) * dt) * q).normalize();
        }
        let pose = Transform::new(Vec3::Y * 5.0, turn);
        let model = box_model(half, inertia, pose, Transform::IDENTITY, false);
        let end = run(&model, spin, steps, h).body_q.host().unwrap()[0].rotation;
        let off = 2.0 * end.dot(q).abs().min(1.0).acos();
        let turned = 2.0 * q.dot(turn).abs().min(1.0).acos();
        println!("inertia {inertia:?}: {off:.4} rad off after {turned:.3} rad");
        assert!(off < 0.05, "{off}");
    }
}

#[test]
fn a_box_tips_off_its_edge_as_fast_as_a_solid_one() {
    // On an edge, 0.1 rad past the balance, on a frictionless floor: the centre falls with
    // (I + m d² sin²a) a'' = m g d sin a - m d² sin a cos a a'².
    let (d, start, time) = (HALF * (2.0 as Real).sqrt(), 0.1, 0.2);
    let half = Vec3::splat(HALF);
    let inertia = solid(half).z;
    let (mut a, mut w, n) = (start, 0.0, 20_000);
    for _ in 0..n {
        let (s, c) = (Real::sin(a), Real::cos(a));
        let turn = MASS * d * s * (GRAVITY - d * c * w * w) / (inertia + MASS * d * d * s * s);
        w += turn * time / Real::from(n);
        a += w * time / Real::from(n);
    }
    let lean = Quat::from_rotation_z(std::f64::consts::FRAC_PI_4 + start);
    let pose = Transform::new(Vec3::Y * (d * start.cos() + 1.0e-3), lean);
    let model = box_model(half, solid(half), pose, Transform::IDENTITY, true);
    let end = run(&model, Vec3::ZERO, 200, 1.0e-3);
    let q = end.body_q.host().unwrap()[0].rotation;
    let turned = 2.0 * q.dot(lean).abs().min(1.0).acos();
    println!("turned {turned:.4} rad, solid box {:.4} rad", a - start);
    assert!(
        (turned / (a - start) - 1.0).abs() < 0.05,
        "{turned} {}",
        a - start
    );
}

#[test]
fn a_motion_set_from_outside_needs_a_reset() {
    let half = Vec3::splat(HALF);
    let pose = Transform::new(Vec3::Y, Quat::from_rotation_y(0.7));
    let model = box_model(half, solid(half), pose, Transform::IDENTITY, false);
    let (start, mut a, mut b) = (
        model.state().unwrap(),
        model.state().unwrap(),
        model.state().unwrap(),
    );
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    let mut solver = BarrierSolver::new();
    solver
        .step(&model, &start, &control, &contacts, 0.01, &mut a)
        .unwrap();
    let kept = a.body_q.host().unwrap()[0];
    let edits: [fn(&mut State); 2] = [
        |s| s.body_q.host_mut().unwrap()[0].position.x += 0.1,
        |s| s.body_qd.host_mut().unwrap()[0].angular.y += 0.1,
    ];
    for edit in edits {
        let mut moved = a.clone_host().unwrap();
        edit(&mut moved);
        let refused = solver
            .step(&model, &moved, &control, &contacts, 0.01, &mut b)
            .unwrap_err();
        assert!(refused.to_string().contains("reset"), "{refused}");
    }
    solver
        .step(&model, &a, &control, &contacts, 0.01, &mut b)
        .unwrap();
    assert!(b.body_q.host().unwrap()[0].position.y < kept.position.y);

    a.body_q.host_mut().unwrap()[0].position.x += 0.1;
    solver.reset();
    solver
        .step(&model, &a, &control, &contacts, 0.01, &mut b)
        .unwrap();
    assert!((b.body_q.host().unwrap()[0].position.x - kept.position.x - 0.1).abs() < 1.0e-9);
}

#[test]
fn a_body_of_two_boxes_is_refused() {
    let mut b = ModelBuilder::new();
    let body = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
        mass: MASS,
        com: Vec3::ZERO,
        inertia: Mat3::from_diagonal(Vec3::splat(0.1)),
    }));
    for x in [-0.2, 0.2] {
        let place = Transform::new(Vec3::X * x, Quat::IDENTITY);
        b.add_shape_box(body, Vec3::splat(HALF), place).unwrap();
    }
    let model = b.build().unwrap();
    let (a, mut c) = (model.state().unwrap(), model.state().unwrap());
    let refused = BarrierSolver::new()
        .step(
            &model,
            &a,
            &model.control(),
            &Contacts::with_capacity(0),
            0.01,
            &mut c,
        )
        .unwrap_err();
    assert!(
        refused.to_string().contains("one box per body"),
        "{refused}"
    );
}
