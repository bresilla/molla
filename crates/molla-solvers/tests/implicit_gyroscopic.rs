//! Implicit gyroscopic Euler of the articulated solver: bounded kinetic energy of a struck,
//! limited ball joint and an error for its Euler divergence, agreement with a body-frame
//! implicit Euler solve, constant linear
//! momentum of a free body, exact world momentum of halved and fallen-back spins under
//! transport, the implicit step equation on a floating chain, heavy-top
//! precession and Dzhanibekov flips against their closed forms.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc, RigidScene,
};
use molla_sim::{
    BodyParams, ColliderMass, Contacts, JointType, MassProperties, Model, ModelBuilder, State,
};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, ImplicitStats, Integrator, Solver};

const G: Real = 9.81;

fn settled(model: &Model, mut state: State) -> State {
    molla_sim::eval_fk(model, &mut state).unwrap();
    molla_sim::eval_body_velocities(model, &mut state).unwrap();
    state
}

/// Steps `seconds` at `h`, calling `observe` with the time and state after every step, and
/// returns the solver's implicit counters.
fn simulate(
    model: &Model,
    start: &State,
    integrator: Integrator,
    h: Real,
    seconds: Real,
    mut observe: impl FnMut(Real, &State),
) -> ImplicitStats {
    let mut solver = FeatherstoneSolver::new_cpu().with_integrator(integrator);
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let mut state = start.clone_host().unwrap();
    let mut next = state.clone_host().unwrap();
    for k in 1..=(seconds / h).round() as usize {
        solver
            .step(model, &state, &control, &contacts, h, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
        observe(k as Real * h, &state);
    }
    solver.implicit_stats()
}

fn rotation(state: &State) -> Mat3 {
    Mat3::from_quat(state.body_q.host().unwrap()[0].rotation)
}

fn omega(state: &State) -> Vec3 {
    state.body_qd.host().unwrap()[0].angular
}

fn skew(a: Vec3) -> Mat3 {
    Mat3::from_cols(
        Vec3::new(0.0, a.z, -a.y),
        Vec3::new(-a.z, 0.0, a.x),
        Vec3::new(a.y, -a.x, 0.0),
    )
}

/// One body on a world free joint at the origin, in zero gravity, spinning at `omega`.
fn free_body(inertia: Mat3, omega: Vec3) -> (Model, State) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let body = b.add_body(BodyParams::new().with_mass(1.0).with_inertia(inertia));
    b.add_joint_free(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state
        .joint_qd
        .host_mut()
        .unwrap()
        .copy_from_slice(&[0.0, 0.0, 0.0, omega.x, omega.y, omega.z]);
    let state = settled(&model, state);
    (model, state)
}

/// A link on a world ball joint with rotation about y and z limited to ±0.5 rad, struck by a
/// 100 kg ball at 50 m/s, in zero gravity, with `transport` as the momentum transport.
/// Returns the world, the link and the ball.
fn struck_link(integrator: Integrator, transport: bool) -> (RigidWorld, BodyHandle, BodyHandle) {
    let diagonal = Vec3::new(1.0, 0.0, 1.0).normalize();
    let bob = Vec3::new(0.0, -1.0, 0.0);
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let link = scene
        .insert_body(BodyDesc {
            params: BodyParams::new(),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: bob,
                inertia: Mat3::from_diagonal(Vec3::new(0.01, 0.013, 0.007)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut collider = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
    collider.parent = Some(link);
    collider.mass = ColliderMass::Mass(0.0);
    collider.pose = Transform::from_translation(bob);
    scene.insert_collider(collider).unwrap();
    let joint = scene
        .insert_joint(JointDesc {
            parent: None,
            child: link,
            kind: JointType::Ball,
            axis: Vec3::X,
            frame_parent: Transform::IDENTITY,
            frame_child: Transform::IDENTITY,
        })
        .unwrap();
    for (axis, bounds) in [
        (JointAxis::AngX, None),
        (JointAxis::AngY, Some([-0.5, 0.5])),
        (JointAxis::AngZ, Some([-0.5, 0.5])),
    ] {
        scene.set_joint_limits(joint, axis, bounds).unwrap();
    }
    let shot = scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(bob - diagonal * 0.25),
            velocity: SpatialVector::new(diagonal * 50.0, Vec3::ZERO),
            additional_mass: Some(MassProperties {
                mass: 100.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * 0.4,
            }),
            ..Default::default()
        })
        .unwrap();
    let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
    ball.parent = Some(shot);
    ball.mass = ColliderMass::Mass(0.0);
    scene.insert_collider(ball).unwrap();
    let mut world = RigidWorld::from_scene(scene).unwrap();
    world.solver.substeps = 4;
    world.solver.integrator = integrator;
    world.solver.momentum_transport = transport;
    (world, link, shot)
}

fn kinetic(world: &RigidWorld, body: BodyHandle) -> Real {
    let mass = world.scene.body_mass_properties(body).unwrap();
    let v = world.scene.body_velocity(body).unwrap();
    let r = Mat3::from_quat(world.scene.body_pose(body).unwrap().rotation);
    0.5 * mass.mass * v.linear.length_squared()
        + 0.5 * v.angular.dot(r * mass.inertia * r.transpose() * v.angular)
}

#[test]
fn struck_limited_ball_joint_never_gains_kinetic_energy() {
    for transport in [false, true] {
        let (mut world, link, shot) = struck_link(Integrator::ImplicitGyroscopic, transport);
        let start = kinetic(&world, link) + kinetic(&world, shot);
        for step in 1..=1000 {
            if let Err(error) = world.step(0.01) {
                panic!("transport {transport}, step {step}: {error}");
            }
            let now = kinetic(&world, link) + kinetic(&world, shot);
            assert!(
                now <= start * (1.0 + 1e-9),
                "transport {transport}, step {step}: kinetic energy {now} above the starting {start}"
            );
        }
        let stats = world.solver.implicit_stats();
        assert!(
            stats.solves > 0 && stats.halvings == 0 && stats.fallbacks == 0,
            "transport {transport}: {stats:?}"
        );
    }
}

#[test]
fn struck_link_divergence_under_euler_is_an_error() {
    for integrator in Integrator::ALL {
        for transport in [false, true] {
            let (mut world, link, shot) = struck_link(integrator, transport);
            world.solver.refine_above = None;
            let start = kinetic(&world, link) + kinetic(&world, shot);
            let mut peak: Real = 0.0;
            let mut failure = None;
            for step in 1..=1000 {
                if let Err(error) = world.step(0.01) {
                    failure = Some((step, error.to_string()));
                    break;
                }
                let now = kinetic(&world, link) + kinetic(&world, shot);
                assert!(
                    now.is_finite(),
                    "{integrator:?}, transport {transport}, step {step}: kinetic energy {now}"
                );
                peak = peak.max(now);
            }
            match (integrator, failure) {
                (Integrator::Euler, Some((step, error))) => {
                    eprintln!("transport {transport}: step {step}, peak {peak:e} from {start}");
                    assert!(
                        step <= 82
                            && peak > 1e6 * start
                            && (error.contains("non-finite mixed joint limits at the incoming")
                                || error.contains("past the step's resolution at the incoming")),
                        "transport {transport}: step {step}, peak {peak} from {start}: {error}"
                    )
                }
                (Integrator::Euler, None) => {
                    panic!("transport {transport}: Euler ran 1000 steps, peak {peak} from {start}")
                }
                (_, failure) => assert!(
                    failure.is_none(),
                    "{integrator:?}, transport {transport}: {failure:?}"
                ),
            }
        }
    }
}

#[test]
fn struck_link_keeps_its_energy_when_refined() {
    for transport in [false, true] {
        let (mut world, link, shot) = struck_link(Integrator::Euler, transport);
        let start = kinetic(&world, link) + kinetic(&world, shot);
        for step in 1..=1000 {
            world.step(0.01).unwrap();
            let now = kinetic(&world, link) + kinetic(&world, shot);
            assert!(
                now <= start,
                "transport {transport}, step {step}: kinetic energy {now} above {start}"
            );
        }
        let stats = world.solver.refine_stats();
        assert!(
            stats.refined > 0 && stats.exhausted == 0,
            "transport {transport}: {stats:?}"
        );
    }
}

/// Body-frame implicit Euler step `I·(w⁺ − w) + h·w⁺ × I·w⁺ = 0` by Newton iteration.
fn body_frame_step(inertia: Mat3, w: Vec3, h: Real) -> Vec3 {
    let mut x = w;
    for _ in 0..50 {
        let residual = inertia * (x - w) + h * x.cross(inertia * x);
        let jacobian = inertia + h * (skew(x) * inertia - skew(inertia * x));
        let dx = jacobian.inverse() * residual;
        x -= dx;
        if dx.length() <= 1e-15 * x.length() {
            break;
        }
    }
    x
}

#[test]
fn free_body_step_matches_the_body_frame_implicit_euler_step() {
    let inertia = Mat3::from_diagonal(Vec3::new(0.01, 0.02, 0.025));
    let h = 1.0 / 240.0;
    let start = Vec3::new(3.0, 5.0, 8.0).normalize() * 72.0;
    let (model, state) = free_body(inertia, start);
    let mut solver = FeatherstoneSolver::new_cpu().with_integrator(Integrator::ImplicitGyroscopic);
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let mut state = state;
    let mut next = state.clone_host().unwrap();
    for step in 1..=60 {
        let (r, w) = (rotation(&state), omega(&state));
        solver
            .step(&model, &state, &control, &contacts, h, &mut next)
            .unwrap();
        let expected = r * body_frame_step(inertia, r.transpose() * w, h);
        let got = omega(&next);
        assert!(
            (got - expected).length() <= 1e-10 * expected.length(),
            "step {step}: rate {got:?}, body-frame implicit Euler {expected:?}"
        );
        let world_inertia = r * inertia * r.transpose();
        let (before, after) = (w.dot(world_inertia * w), got.dot(world_inertia * got));
        assert!(
            after <= before * (1.0 + 1e-12),
            "step {step}: kinetic energy at the start pose rose from {before} to {after}"
        );
        std::mem::swap(&mut state, &mut next);
    }
    assert!(!rotation(&state).abs_diff_eq(Mat3::IDENTITY, 0.1));
    let stats = solver.implicit_stats();
    assert!(
        stats.solves == 60
            && stats.max_iterations <= 7
            && stats.halvings == 0
            && stats.fallbacks == 0,
        "{stats:?}"
    );
}

/// A 1 kg free body in a runtime world with zero gravity, centre of mass at its origin,
/// central moments (0.01, 0.02, 0.025), moving at (0.3, 0, -0.2) m/s and tumbling at 72 rad/s,
/// stepped in 4 substeps of 1/240 s.
fn runtime_free_body(transport: bool) -> (RigidWorld, BodyHandle) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let body = scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(Vec3::new(0.0, 1.0, 0.0)),
            velocity: SpatialVector::new(
                Vec3::new(0.3, 0.0, -0.2),
                Vec3::new(3.0, 5.0, 8.0).normalize() * 72.0,
            ),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::new(0.01, 0.02, 0.025)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
    ball.parent = Some(body);
    ball.mass = ColliderMass::Mass(0.0);
    scene.insert_collider(ball).unwrap();
    let mut world = RigidWorld::from_scene(scene).unwrap();
    world.solver.substeps = 4;
    world.solver.integrator = Integrator::ImplicitGyroscopic;
    world.solver.momentum_transport = transport;
    (world, body)
}

#[test]
fn free_body_keeps_its_linear_momentum_with_and_without_transport() {
    for transport in [false, true] {
        let (mut world, body) = runtime_free_body(transport);
        let start = world.scene.body_pose(body).unwrap().position;
        let velocity = world.scene.body_velocity(body).unwrap().linear;
        let mut energy = kinetic(&world, body);
        for step in 1..=600 {
            world.step(1.0 / 60.0).unwrap();
            let now = world.scene.body_velocity(body).unwrap().linear;
            assert!(
                (now - velocity).length() <= 1e-14 * velocity.length(),
                "transport {transport}, step {step}: velocity {now:?} against {velocity:?}"
            );
            let place = world.scene.body_pose(body).unwrap().position;
            let expected = start + velocity * (step as Real / 60.0);
            assert!(
                (place - expected).length() <= 1e-12,
                "transport {transport}, step {step}: position {place:?} against {expected:?}"
            );
            if !transport {
                let next = kinetic(&world, body);
                assert!(
                    next <= energy * (1.0 + 1e-12),
                    "step {step}: kinetic energy rose from {energy} to {next}"
                );
                energy = next;
            }
        }
        let stats = world.solver.implicit_stats();
        assert!(
            stats.solves + stats.skips == 2400
                && stats.max_iterations <= 8
                && stats.halvings == 0
                && stats.fallbacks == 0,
            "transport {transport}: {stats:?}"
        );
    }
}

/// World linear momentum and angular momentum about the origin of `body`.
fn world_momentum(world: &RigidWorld, body: BodyHandle) -> (Vec3, Vec3) {
    let mass = world.scene.body_mass_properties(body).unwrap();
    let pose = world.scene.body_pose(body).unwrap();
    let v = world.scene.body_velocity(body).unwrap();
    let r = Mat3::from_quat(pose.rotation);
    let linear = v.linear * mass.mass;
    let com = pose.transform_point(mass.local_com);
    (
        linear,
        r * mass.inertia * r.transpose() * v.angular + com.cross(linear),
    )
}

#[test]
fn halved_and_fallen_back_spins_keep_world_momentum_under_transport() {
    // One 0.01 s step about (1, 1, 1) on central moments (1, 1.3, 0.7): 1e3 rad/s halves, 1e5
    // rad/s also falls back.
    let inertia = Vec3::new(1.0, 1.3, 0.7);
    for (speed, falls_back) in [(1e3, false), (1e5, true)] {
        let mut scene = RigidScene::new().unwrap();
        scene.set_gravity(Vec3::ZERO).unwrap();
        let body = scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_position(Vec3::new(0.0, 1.0, 0.0)),
                velocity: SpatialVector::new(
                    Vec3::new(0.3, 0.0, -0.2),
                    Vec3::ONE.normalize() * speed,
                ),
                additional_mass: Some(MassProperties {
                    mass: 1.0,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(inertia),
                }),
                ..Default::default()
            })
            .unwrap();
        let mut world = RigidWorld::from_scene(scene).unwrap();
        world.solver.substeps = 1;
        world.solver.integrator = Integrator::ImplicitGyroscopic;
        world.solver.momentum_transport = true;
        let (p0, l0) = world_momentum(&world, body);
        let spin = inertia * Vec3::ONE.normalize() * speed;
        world.step(0.01).unwrap();
        let stats = world.solver.implicit_stats();
        assert!(
            stats.halvings > 0 && (stats.fallbacks > 0) == falls_back,
            "{speed:e}: {stats:?}"
        );
        let (p, l) = world_momentum(&world, body);
        assert!(
            (p - p0).length() <= 1e-12 * p0.length(),
            "{speed:e}: {p:?} against {p0:?}"
        );
        assert!(
            (l - l0).length() <= 1e-12 * l0.length(),
            "{speed:e}: {l:?} against {l0:?}"
        );
        let bound =
            0.5 * p0.length_squared() + spin.length_squared() / (2.0 * inertia.min_element());
        let energy = kinetic(&world, body);
        assert!(
            energy <= bound * (1.0 + 1e-12),
            "{speed:e}: {energy} above {bound}"
        );
    }
}

/// A floating base on a free joint with its centre of mass off the joint, a hinge link and a
/// ball link, under gravity, with every rate set.
fn floating_chain() -> (Model, State) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
    let base = b.add_body(
        BodyParams::new()
            .with_mass(2.0)
            .with_inertia(Mat3::from_diagonal(Vec3::new(0.02, 0.03, 0.04)))
            .with_com(Vec3::new(0.1, 0.05, 0.0)),
    );
    let arm = b.add_body(
        BodyParams::new()
            .with_mass(0.5)
            .with_inertia(Mat3::from_diagonal(Vec3::new(0.004, 0.001, 0.004)))
            .with_com(Vec3::new(0.0, -0.2, 0.0)),
    );
    let hand = b.add_body(
        BodyParams::new()
            .with_mass(0.3)
            .with_inertia(Mat3::from_diagonal(Vec3::new(0.001, 0.002, 0.003)))
            .with_com(Vec3::new(0.05, -0.1, 0.02)),
    );
    b.add_joint_free(BodyId::NONE, base, Transform::IDENTITY, Transform::IDENTITY)
        .unwrap();
    b.add_joint_revolute(
        base,
        arm,
        Transform::from_translation(Vec3::new(0.2, 0.0, 0.0)),
        Transform::IDENTITY,
        Vec3::Z,
    )
    .unwrap();
    b.add_joint_ball(
        arm,
        hand,
        Transform::from_translation(Vec3::new(0.0, -0.4, 0.0)),
        Transform::IDENTITY,
    )
    .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state
        .joint_qd
        .host_mut()
        .unwrap()
        .copy_from_slice(&[0.4, -0.3, 0.2, 7.0, -11.0, 5.0, 9.0, -6.0, 13.0, 4.0]);
    let state = settled(&model, state);
    (model, state)
}

#[test]
fn floating_chain_rates_solve_the_implicit_step_on_the_rnea_bias() {
    let (model, mut state) = floating_chain();
    let h = 1.0 / 240.0;
    let mut solver = FeatherstoneSolver::new_cpu().with_integrator(Integrator::ImplicitGyroscopic);
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let mut next = state.clone_host().unwrap();
    for step in 1..=60 {
        solver
            .step(&model, &state, &control, &contacts, h, &mut next)
            .unwrap();
        let mass = molla_solvers::mass_matrix(&model, &state, 0).unwrap();
        let before = state.joint_qd.host().unwrap().to_vec();
        let after = next.joint_qd.host().unwrap().to_vec();
        let mut probe = state.clone_host().unwrap();
        probe.joint_qd.host_mut().unwrap().copy_from_slice(&after);
        let bias = molla_solvers::bias_torques(&model, &probe, 0).unwrap();
        let n = after.len();
        let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
        for row in 0..n {
            let inertial: Real = (0..n)
                .map(|col| mass[row * n + col] * (after[col] - before[col]))
                .sum();
            worst = worst.max((inertial + h * bias[row]).abs());
            scale = scale.max(inertial.abs()).max((h * bias[row]).abs());
        }
        assert!(
            worst <= 1e-10 * scale,
            "step {step}: implicit residual {worst:e} against {scale:e}"
        );
        std::mem::swap(&mut state, &mut next);
    }
    let stats = solver.implicit_stats();
    assert!(
        stats.solves == 60 && stats.halvings == 0 && stats.fallbacks == 0,
        "{stats:?}"
    );
}

/// A 1 kg body with central moments (1, 1.3, 0.7) on a world ball joint at its centre of mass,
/// in zero gravity, spinning at `speed` rad/s about (1, 1, 1).
fn fast_spin(speed: Real) -> (Model, State) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let inertia = Mat3::from_diagonal(Vec3::new(1.0, 1.3, 0.7));
    let body = b.add_body(BodyParams::new().with_mass(1.0).with_inertia(inertia));
    b.add_joint_ball(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    let w = Vec3::ONE.normalize() * speed;
    state
        .joint_qd
        .host_mut()
        .unwrap()
        .copy_from_slice(&[w.x, w.y, w.z]);
    let state = settled(&model, state);
    (model, state)
}

#[test]
fn very_fast_spins_halve_the_step_then_keep_the_rates_without_the_bias() {
    let inertia = Mat3::from_diagonal(Vec3::new(1.0, 1.3, 0.7));
    let energy = |state: &State| {
        let (r, w) = (rotation(state), omega(state));
        w.dot(r * inertia * r.transpose() * w)
    };
    let (model, start) = fast_spin(1e3);
    let mut end = None;
    let stats = simulate(
        &model,
        &start,
        Integrator::ImplicitGyroscopic,
        0.01,
        0.01,
        |_, s| {
            end = Some((omega(s), energy(s)));
        },
    );
    let (w, e) = end.unwrap();
    assert!(
        w.is_finite() && e <= energy(&start),
        "{w:?}, {e} against {}",
        energy(&start)
    );
    assert!(
        stats.halvings == 3 && stats.fallbacks == 0 && stats.solves == 7,
        "{stats:?}"
    );

    let (model, start) = fast_spin(1e5);
    let mut end = None;
    let stats = simulate(
        &model,
        &start,
        Integrator::ImplicitGyroscopic,
        0.01,
        0.01,
        |_, s| {
            end = Some(omega(s));
        },
    );
    let w = end.unwrap();
    assert!(
        (w - omega(&start)).length() <= 1e-12 * omega(&start).length(),
        "{w:?} against {:?}",
        omega(&start)
    );
    assert!(stats.halvings == 7 && stats.fallbacks == 8, "{stats:?}");
}

/// Heavy symmetric top on a fixed ball pivot: mass 1 kg, centre of mass 0.05 m up the axis,
/// central moments (5e-4, 5e-4, 1e-3) kg·m², axis 30° from vertical, spin 100 rad/s, started
/// on the slow steady precession.
struct Top {
    model: Model,
    state: State,
    axis: Vec3,
    steady_rate: Real,
}

fn heavy_top() -> Top {
    let (mass, arm, transverse, axial, tilt, spin): (Real, Real, Real, Real, Real, Real) =
        (1.0, 0.05, 0.0005, 0.001, 30.0_f64.to_radians(), 100.0);
    let pivot_transverse = transverse + mass * arm * arm;
    let a = pivot_transverse * tilt.cos();
    let steady_rate =
        (axial * spin - ((axial * spin).powi(2) - 4.0 * a * mass * G * arm).sqrt()) / (2.0 * a);
    let r = Mat3::from_quat(Quat::from_rotation_x(tilt));
    let axis = r * Vec3::Z;
    let inertia = r * Mat3::from_diagonal(Vec3::new(transverse, transverse, axial)) * r.transpose();
    let w = axis * spin + (Vec3::Z - axis * tilt.cos()) * steady_rate;
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -G));
    let body = b.add_body(
        BodyParams::new()
            .with_mass(mass)
            .with_inertia(inertia)
            .with_com(axis * arm),
    );
    b.add_joint_ball(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state
        .joint_qd
        .host_mut()
        .unwrap()
        .copy_from_slice(&[w.x, w.y, w.z]);
    let state = settled(&model, state);
    Top {
        model,
        state,
        axis,
        steady_rate,
    }
}

/// Least-squares precession rate of the top's axis azimuth and its mean tilt in degrees.
fn precession(top: &Top, integrator: Integrator, h: Real) -> (Real, Real, ImplicitStats) {
    let mut last = top.axis.y.atan2(top.axis.x);
    let (mut phase, mut tilt, mut n) = (0.0, 0.0, 0.0);
    let (mut st, mut stt, mut sp, mut stp) = (0.0, 0.0, 0.0, 0.0);
    let stats = simulate(&top.model, &top.state, integrator, h, 10.0, |t, state| {
        let axis = rotation(state) * top.axis;
        let azimuth = axis.y.atan2(axis.x);
        let step = azimuth - last;
        phase += step - (step / std::f64::consts::TAU).round() * std::f64::consts::TAU;
        last = azimuth;
        tilt += axis.z.clamp(-1.0, 1.0).acos().to_degrees();
        n += 1.0;
        st += t;
        stt += t * t;
        sp += phase;
        stp += t * phase;
    });
    let rate = (n * stp - st * sp) / (n * stt - st * st);
    (rate, tilt / n, stats)
}

#[test]
fn heavy_top_precesses_at_the_steady_rate_under_rk4_and_symplectic_euler() {
    let top = heavy_top();
    assert!(
        (top.steady_rate - 5.769964).abs() <= 1e-6,
        "{}",
        top.steady_rate
    );
    for integrator in [Integrator::Rk4, Integrator::SymplecticEuler] {
        let (rate, tilt, _) = precession(&top, integrator, 1.0 / 2000.0);
        let error = rate / top.steady_rate - 1.0;
        assert!(
            error.abs() <= 1e-4,
            "{integrator:?}: precession {rate} rad/s, relative error {error:e}, mean tilt {tilt}°"
        );
    }
}

#[test]
fn heavy_top_under_implicit_gyroscopic_precesses_slowly_and_falls() {
    let top = heavy_top();
    let (rate, tilt, stats) = precession(&top, Integrator::ImplicitGyroscopic, 1.0 / 2000.0);
    let error = rate / top.steady_rate - 1.0;
    assert!(
        (-0.162..=-0.152).contains(&error) && (85.0..=105.0).contains(&tilt),
        "precession {rate} rad/s, relative error {error}, mean tilt {tilt}°"
    );
    assert!(
        stats.solves == 20000
            && stats.max_iterations <= 3
            && stats.halvings == 0
            && stats.fallbacks == 0,
        "{stats:?}"
    );
}

fn elliptic_k(k: Real) -> Real {
    let (mut a, mut b) = (1.0, (1.0 - k * k).sqrt());
    for _ in 0..60 {
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    std::f64::consts::PI / (2.0 * a)
}

/// Interval between sign changes of the intermediate-axis rate of a torque-free body with
/// principal moments `i` and body rate `w`, from Landau and Lifshitz, *Mechanics*, §37.
fn flip_interval(i: Vec3, w: Vec3) -> Real {
    let e2 = i.dot(w * w);
    let l2 = (i * w).length_squared();
    let (i1, i2, i3) = if l2 > e2 * i.y {
        (i.x, i.y, i.z)
    } else {
        (i.z, i.y, i.x)
    };
    let lambda = ((i3 - i2) * (l2 - e2 * i1) / (i1 * i2 * i3)).abs().sqrt();
    let k2 = ((i2 - i1) * (e2 * i3 - l2) / ((i3 - i2) * (l2 - e2 * i1))).abs();
    2.0 * elliptic_k(k2.sqrt()) / lambda
}

/// T-handle with principal moments (1, 2, 3)e-3 kg·m² spun at (0.5, 10, 0.5) rad/s for 60 s at
/// h = 1/240: flips of the intermediate-axis rate, mean interval between them, kinetic energy
/// at the end over the start and the implicit counters.
fn t_handle(integrator: Integrator) -> (usize, Real, Real, ImplicitStats) {
    let moments = Vec3::new(0.001, 0.002, 0.003);
    let w0 = Vec3::new(0.5, 10.0, 0.5);
    let (model, state) = free_body(Mat3::from_diagonal(moments), w0);
    let (mut sign, mut flips, mut first, mut last) = (1.0, 0usize, None, 0.0);
    let mut energy = 0.0;
    let stats = simulate(&model, &state, integrator, 1.0 / 240.0, 60.0, |t, state| {
        let body = rotation(state).transpose() * omega(state);
        if body.y * sign < -0.5 * w0.y {
            sign = -sign;
            flips += 1;
            first.get_or_insert(t);
            last = t;
        }
        energy = moments.dot(body * body) / moments.dot(w0 * w0);
    });
    let mean = (last - first.unwrap_or(last)) / (flips.max(2) - 1) as Real;
    (flips, mean, energy, stats)
}

#[test]
fn t_handle_flips_at_the_closed_form_interval_under_symplectic_euler() {
    let exact = flip_interval(Vec3::new(0.001, 0.002, 0.003), Vec3::new(0.5, 10.0, 0.5));
    assert!((exact - 1.3953).abs() <= 1e-4, "{exact}");
    let (flips, mean, energy, _) = t_handle(Integrator::SymplecticEuler);
    assert!(
        flips == 43 && (mean / exact - 1.0).abs() <= 2e-4 && (energy - 1.0).abs() <= 1e-6,
        "{flips} flips {mean} s apart against {exact} s, energy ratio {energy}"
    );
}

#[test]
fn t_handle_under_implicit_gyroscopic_flips_slower_as_it_loses_energy() {
    let exact = flip_interval(Vec3::new(0.001, 0.002, 0.003), Vec3::new(0.5, 10.0, 0.5));
    let (flips, mean, energy, stats) = t_handle(Integrator::ImplicitGyroscopic);
    let error = mean / exact - 1.0;
    assert!(
        flips == 37 && (0.0066..=0.0126).contains(&error) && (0.223..=0.263).contains(&energy),
        "{flips} flips {mean} s apart against {exact} s, energy ratio {energy}"
    );
    assert!(
        stats.solves == 14400
            && stats.max_iterations <= 5
            && stats.halvings == 0
            && stats.fallbacks == 0,
        "{stats:?}"
    );
}

/// A body spinning about a principal axis turns by its rate times the time, whatever the step.
#[test]
fn steady_spin_under_rk4_turns_by_its_rate() {
    let (model, state) = free_body(
        Mat3::from_diagonal(Vec3::new(0.001, 0.002, 0.003)),
        Vec3::new(0.0, 0.0, 20.0),
    );
    let mut off: Real = 0.0;
    simulate(
        &model,
        &state,
        Integrator::Rk4,
        1.0 / 60.0,
        5.0,
        |t, state| {
            let exact = Vec3::new((20.0 * t).cos(), (20.0 * t).sin(), 0.0);
            off = off.max((rotation(state).x_axis - exact).length());
        },
    );
    assert!(off <= 1e-9, "axis {off} off");
}

/// A body spun `tilt` off its intermediate axis for 30 s at h = 1/240: flips, and their mean
/// interval over the exact one, less one.
fn slight_tilt(tilt: Real) -> (usize, Real) {
    let moments = Vec3::new(0.0359, 0.1117, 0.1326);
    let w0 = Vec3::new(tilt * moments.y / moments.x, 1.0, 0.0) * 3.5;
    let (model, state) = free_body(Mat3::from_diagonal(moments), w0);
    let (mut before, mut flips, mut first, mut last) = (w0.y, 0usize, None, 0.0);
    let h = 1.0 / 240.0;
    simulate(&model, &state, Integrator::Rk4, h, 30.0, |t, state| {
        let rate = (rotation(state).transpose() * omega(state)).y;
        if rate * before < 0.0 {
            last = t - h * rate.abs() / (rate - before).abs();
            first.get_or_insert(last);
            flips += 1;
        }
        before = rate;
    });
    let mean = (last - first.unwrap_or(last)) / (flips.max(2) - 1) as Real;
    (flips, mean / flip_interval(moments, w0) - 1.0)
}

#[test]
fn slightly_tilted_bodies_flip_at_the_closed_form_interval_under_rk4() {
    for (tilt, expected) in [(2.6e-2, 8), (1.3e-3, 5), (6.4e-5, 3)] {
        let (flips, error) = slight_tilt(tilt);
        assert!(
            flips == expected && error.abs() <= 1e-3,
            "tilt {tilt}: {flips} flips, interval off by {error:e}"
        );
    }
}

/// Halving the step cuts the rotation error of a free symmetric body to a sixteenth. Its motion
/// is a turn about the angular momentum after a turn about its own axis.
#[test]
fn rotations_under_rk4_are_fourth_order() {
    let (across, axial) = (0.002, 0.003);
    let w = Vec3::new(6.0, 0.0, 12.0);
    let moments = Vec3::new(across, across, axial);
    let (model, state) = free_body(Mat3::from_diagonal(moments), w);
    let error = |rate: Real| {
        let mut worst: Real = 0.0;
        simulate(
            &model,
            &state,
            Integrator::Rk4,
            1.0 / rate,
            2.0,
            |t, state| {
                let own = Quat::from_rotation_z(w.z * (1.0 - axial / across) * t);
                let exact = Mat3::from_quat(Quat::from_scaled_axis(moments * w / across * t) * own);
                let off = rotation(state) - exact;
                worst = worst.max(off.x_axis.length().max(off.z_axis.length()));
            },
        );
        worst
    };
    let errors = [60.0, 120.0, 240.0].map(error);
    for pair in errors.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!((13.0..=19.0).contains(&ratio), "errors {errors:?}");
    }
}
