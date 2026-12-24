//! Scenarios for the convex constraint solver: friction cones, contact
//! dimensionality, solref dynamics, solver agreement, stacking, implicit
//! damping and loop closures.

use molla_core::{BodyId, WorldId};
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::{
    BodyParams, ContactConeDim, ContactMaterial, Contacts, Control, JointTargetMode, Model,
    ModelBuilder, SolImp, SolRef, State,
};
use molla_solvers::Solver;
use molla_solvers::convex_constraints::{
    ConstraintSolverKind, ConvexConstraintSolver, ConvexSolverConfig, FrictionCone, Integrator,
};

const G: Real = 9.81;
const CONES: [FrictionCone; 2] = [FrictionCone::Pyramidal, FrictionCone::Elliptic];

struct Sim {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    pipeline: CollisionPipeline,
    solver: ConvexConstraintSolver,
}

impl Sim {
    fn new(model: Model, config: ConvexSolverConfig) -> Self {
        let state = model.state().unwrap();
        let next = model.state().unwrap();
        let control = model.control();
        Self {
            model,
            state,
            next,
            control,
            contacts: Contacts::with_capacity(64),
            pipeline: CollisionPipeline::new(),
            solver: ConvexConstraintSolver::new(config),
        }
    }

    fn step(&mut self, dt: Real) {
        self.contacts.clear();
        self.pipeline
            .collide(&self.model, &self.state, &mut self.contacts)
            .unwrap();
        self.solver
            .step(
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                dt,
                &mut self.next,
            )
            .unwrap();
        std::mem::swap(&mut self.state, &mut self.next);
    }

    fn pose(&self, body: BodyId) -> Transform {
        self.state.body_q.host().unwrap()[body.index()]
    }

    fn velocity(&self, body: BodyId) -> SpatialVector {
        self.state.body_qd.host().unwrap()[body.index()]
    }

    fn set_velocity(&mut self, body: BodyId, velocity: SpatialVector) {
        self.state.body_qd.host_mut().unwrap()[body.index()] = velocity;
    }
}

fn config(cone: FrictionCone) -> ConvexSolverConfig {
    ConvexSolverConfig {
        cone,
        ..ConvexSolverConfig::default()
    }
}

fn builder(gravity: Vec3) -> ModelBuilder {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), gravity);
    b.set_angular_damping(0.0);
    b
}

fn ground(b: &mut ModelBuilder, friction: Real, material: ContactMaterial) {
    let shape = b
        .add_shape_plane(BodyId::NONE, Vec3::Z, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, friction, 0.0).unwrap();
    b.set_shape_contact_material(shape, material).unwrap();
}

fn add_box(
    b: &mut ModelBuilder,
    center: Vec3,
    half: Vec3,
    mass: Real,
    friction: Real,
    material: ContactMaterial,
) -> BodyId {
    let inertia = Mat3::from_diagonal(Vec3::new(
        half.y * half.y + half.z * half.z,
        half.x * half.x + half.z * half.z,
        half.x * half.x + half.y * half.y,
    )) * (mass / 3.0);
    let body = b.add_body(
        BodyParams::new()
            .with_mass(mass)
            .with_inertia(inertia)
            .with_pose(Transform::from_translation(center)),
    );
    let shape = b.add_shape_box(body, half, Transform::IDENTITY).unwrap();
    b.set_shape_material(shape, friction, 0.0).unwrap();
    b.set_shape_contact_material(shape, material).unwrap();
    body
}

fn add_sphere(
    b: &mut ModelBuilder,
    center: Vec3,
    radius: Real,
    mass: Real,
    friction: Real,
    material: ContactMaterial,
) -> BodyId {
    let body = b.add_body(
        BodyParams::new()
            .with_mass(mass)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(
                0.4 * mass * radius * radius,
            )))
            .with_pose(Transform::from_translation(center)),
    );
    let shape = b
        .add_shape_sphere(body, radius, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, friction, 0.0).unwrap();
    b.set_shape_contact_material(shape, material).unwrap();
    body
}

fn incline(theta: Real, mu: Real, cone: FrictionCone, noslip: usize) -> (Sim, BodyId) {
    let mut b = builder(Vec3::new(theta.sin(), 0.0, -theta.cos()) * G);
    ground(&mut b, mu, ContactMaterial::default());
    let block = add_box(
        &mut b,
        Vec3::new(0.0, 0.0, 0.1),
        Vec3::splat(0.1),
        1.0,
        mu,
        ContactMaterial::default(),
    );
    let mut cfg = config(cone);
    cfg.noslip_iterations = noslip;
    cfg.noslip_tolerance = 1.0e-14;
    (Sim::new(b.build().unwrap(), cfg), block)
}

#[test]
fn incline_block_sticks_below_friction_angle() {
    for cone in CONES {
        let (mut sim, block) = incline(0.3, 0.8, cone, 100);
        for _ in 0..250 {
            sim.step(0.002);
        }
        let start = sim.pose(block).position;
        let mut drift: Real = 0.0;
        for _ in 0..1000 {
            sim.step(0.002);
            let p = sim.pose(block).position - start;
            drift = drift.max(Vec3::new(p.x, p.y, 0.0).length());
        }
        assert!(drift < 1.0e-6, "{cone:?}: tangential drift {drift:e} m");
    }
}

#[test]
fn incline_block_slides_at_coulomb_rate() {
    let (theta, mu): (Real, Real) = (0.5, 0.3);
    for cone in CONES {
        let (mut sim, block) = incline(theta, mu, cone, 0);
        let (dt, window) = (0.002, 1.0);
        let mut v_early = Vec3::ZERO;
        for i in 1..=750 {
            sim.step(dt);
            if i == 250 {
                v_early = sim.velocity(block).linear;
            }
        }
        let dv = sim.velocity(block).linear - v_early;
        let friction = G * theta.sin() * window - dv.x;
        let normal = G * theta.cos() * window + dv.z;
        let ratio = friction / normal;
        assert!(
            (ratio / mu - 1.0).abs() < 0.01,
            "{cone:?}: friction / normal impulse {ratio}, mu {mu} (a = {} m/s^2)",
            dv.x / window
        );
    }
}

fn spinning_puck(cone_dim: ContactConeDim, cone: FrictionCone) -> (Sim, BodyId) {
    let mut b = builder(Vec3::new(0.0, 0.0, -G));
    ground(&mut b, 0.5, ContactMaterial::default());
    let material = ContactMaterial {
        cone_dim,
        torsional_friction: 0.01,
        ..ContactMaterial::default()
    };
    let puck = add_sphere(&mut b, Vec3::new(0.0, 0.0, 0.1), 0.1, 1.0, 0.5, material);
    let mut sim = Sim::new(b.build().unwrap(), config(cone));
    sim.set_velocity(
        puck,
        SpatialVector::new(Vec3::ZERO, Vec3::new(0.0, 0.0, 10.0)),
    );
    (sim, puck)
}

#[test]
fn torsional_friction_stops_spin_only_with_condim_four() {
    let rate = 0.01 * G / (0.4 * 0.1 * 0.1);
    for cone in CONES {
        let (mut sim, puck) = spinning_puck(ContactConeDim::Torsional4D, cone);
        let dt = 0.001;
        let mut spin = Vec::new();
        for _ in 0..1000 {
            sim.step(dt);
            spin.push(sim.velocity(puck).angular.z);
        }
        let measured = (spin[49] - spin[249]) / 0.2;
        assert!(
            (measured / rate - 1.0).abs() < 0.05,
            "{cone:?}: spin decay {measured} rad/s^2, expected {rate}"
        );
        assert!(
            spin[999].abs() < 1.0e-3,
            "{cone:?}: still spinning at {}",
            spin[999]
        );

        let (mut sim, puck) = spinning_puck(ContactConeDim::Sliding3D, cone);
        for _ in 0..1000 {
            sim.step(dt);
        }
        let left = sim.velocity(puck).angular.z;
        assert!(left > 9.99, "{cone:?}: condim 3 spin fell to {left}");
    }
}

fn rolling_ball(cone_dim: ContactConeDim, cone: FrictionCone) -> (Sim, BodyId) {
    let mut b = builder(Vec3::new(0.0, 0.0, -G));
    ground(&mut b, 0.8, ContactMaterial::default());
    let material = ContactMaterial {
        cone_dim,
        rolling_friction: 0.002,
        ..ContactMaterial::default()
    };
    let ball = add_sphere(&mut b, Vec3::new(0.0, 0.0, 0.1), 0.1, 1.0, 0.8, material);
    let mut sim = Sim::new(b.build().unwrap(), config(cone));
    sim.set_velocity(
        ball,
        SpatialVector::new(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 10.0, 0.0)),
    );
    (sim, ball)
}

#[test]
fn rolling_friction_slows_ball_only_with_condim_six() {
    let rate = 0.002 * G / (1.4 * 0.1);
    for cone in CONES {
        let (mut sim, ball) = rolling_ball(ContactConeDim::Rolling6D, cone);
        let dt = 0.002;
        let mut speed = Vec::new();
        for _ in 0..1000 {
            sim.step(dt);
            speed.push(sim.velocity(ball).linear.x);
        }
        let measured = (speed[99] - speed[599]) / 1.0;
        let low = match cone {
            FrictionCone::Elliptic => 0.95,
            FrictionCone::Pyramidal => 0.5,
        };
        assert!(
            measured > low * rate && measured < 1.05 * rate,
            "{cone:?}: rolling deceleration {measured} m/s^2, expected {rate}"
        );

        let (mut sim, ball) = rolling_ball(ContactConeDim::Sliding3D, cone);
        for _ in 0..1000 {
            sim.step(dt);
        }
        let v = sim.velocity(ball).linear.x;
        assert!(
            (v - 1.0).abs() < 1.0e-3,
            "{cone:?}: condim 3 ball speed {v}"
        );
    }
}

#[test]
fn solref_sets_penetration_time_constant() {
    let timeconst = 0.02;
    let material = ContactMaterial {
        cone_dim: ContactConeDim::Frictionless1D,
        solref: SolRef::new(timeconst, 1.0),
        solimp: SolImp {
            dmin: 0.95,
            dmax: 0.95,
            ..SolImp::default()
        },
        ..ContactMaterial::default()
    };
    let mut b = builder(Vec3::ZERO);
    ground(&mut b, 0.0, material);
    let depth0 = 0.01;
    let ball = add_sphere(
        &mut b,
        Vec3::new(0.0, 0.0, 0.1 - depth0),
        0.1,
        1.0,
        0.0,
        material,
    );
    let mut sim = Sim::new(b.build().unwrap(), config(FrictionCone::Pyramidal));
    let dt = 1.0e-4;
    let target = depth0 * 2.0 / std::f64::consts::E;
    let mut crossing = None;
    for i in 1..=1000 {
        sim.step(dt);
        if 0.1 - sim.pose(ball).position.z <= target {
            crossing = Some(i as Real * dt);
            break;
        }
    }
    let t = crossing.expect("penetration never recovered");
    assert!(
        (t / timeconst - 1.0).abs() < 0.05,
        "critically damped recovery reached 2/e of the depth at {t} s, timeconst {timeconst} s"
    );
}

fn box_stack(count: usize, material: ContactMaterial) -> (Model, Vec<BodyId>) {
    let mut b = builder(Vec3::new(0.0, 0.0, -G));
    ground(&mut b, 0.8, material);
    let boxes = (0..count)
        .map(|i| {
            add_box(
                &mut b,
                Vec3::new(0.0, 0.0, 0.1 + 0.2 * i as Real),
                Vec3::splat(0.1),
                1.0,
                0.8,
                material,
            )
        })
        .collect();
    (b.build().unwrap(), boxes)
}

#[test]
fn pgs_cg_and_newton_agree_on_a_box_stack() {
    let (model, _) = box_stack(10, ContactMaterial::default());
    let mut sim = Sim::new(model, ConvexSolverConfig::default());
    for _ in 0..250 {
        sim.step(0.002);
    }
    sim.contacts.clear();
    sim.pipeline
        .collide(&sim.model, &sim.state, &mut sim.contacts)
        .unwrap();
    let solve = |solver: ConstraintSolverKind, tolerance: Real, iterations: usize| {
        let mut s = ConvexConstraintSolver::new(ConvexSolverConfig {
            solver,
            tolerance,
            iterations,
            ..ConvexSolverConfig::default()
        });
        let mut out = sim.model.state().unwrap();
        s.step(
            &sim.model,
            &sim.state,
            &sim.control,
            &sim.contacts,
            0.002,
            &mut out,
        )
        .unwrap();
        (s.solution().qacc.clone(), s.stats().iterations)
    };
    let (newton, _) = solve(ConstraintSolverKind::Newton, 0.0, 200);
    for kind in [ConstraintSolverKind::Cg, ConstraintSolverKind::Pgs] {
        let (qacc, _) = solve(kind, 0.0, 20_000);
        let gap = qacc
            .iter()
            .zip(&newton)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, Real::max);
        assert!(gap < 1.0e-6, "{kind:?} differs from Newton by {gap:e}");
    }
    let (_, newton_iters) = solve(ConstraintSolverKind::Newton, 1.0e-10, 20_000);
    for kind in [ConstraintSolverKind::Cg, ConstraintSolverKind::Pgs] {
        let (_, iters) = solve(kind, 1.0e-10, 20_000);
        assert!(
            newton_iters < iters,
            "Newton took {newton_iters} iterations, {kind:?} {iters}"
        );
    }
}

fn assert_standing(sim: &Sim, bodies: &[BodyId], start: &[Vec3], label: &str) {
    for (i, &body) in bodies.iter().enumerate() {
        let pose = sim.pose(body);
        let shift = pose.position - start[i];
        let tilt = pose.rotation.angle_between(Quat::IDENTITY);
        let speed = sim.velocity(body).linear.length();
        assert!(
            Vec3::new(shift.x, shift.y, 0.0).length() < 1.0e-3 && shift.z.abs() < 0.05,
            "{label}: box {i} moved by {shift:?}"
        );
        assert!(tilt < 1.0e-2, "{label}: box {i} tilted by {tilt} rad");
        assert!(
            speed < 1.0e-2,
            "{label}: box {i} still moving at {speed} m/s"
        );
    }
}

#[test]
fn twenty_box_stack_stands_for_twenty_seconds() {
    let dt = 0.005;
    let stiff = ContactMaterial {
        solref: SolRef::new(2.0 * dt, 1.0),
        ..ContactMaterial::default()
    };
    let (model, boxes) = box_stack(20, stiff);
    let mut sim = Sim::new(model, ConvexSolverConfig::default());
    let start: Vec<Vec3> = boxes.iter().map(|&b| sim.pose(b).position).collect();
    for _ in 0..4000 {
        sim.step(dt);
    }
    assert_standing(&sim, &boxes, &start, "stack");
}

#[test]
fn fifty_five_box_pyramid_stands_for_twenty_seconds() {
    const SINK: Real = 1.0e-5;
    let mut b = builder(Vec3::new(0.0, 0.0, -G));
    ground(&mut b, 0.8, ContactMaterial::default());
    let mut boxes = Vec::new();
    for row in 0..10 {
        let n = 10 - row;
        for j in 0..n {
            let x = (j as Real - (n - 1) as Real * 0.5) * 0.22;
            boxes.push(add_box(
                &mut b,
                Vec3::new(x, 0.0, 0.1 - SINK + (0.2 - SINK) * row as Real),
                Vec3::splat(0.1),
                1.0,
                0.8,
                ContactMaterial::default(),
            ));
        }
    }
    assert_eq!(boxes.len(), 55);
    let mut sim = Sim::new(b.build().unwrap(), ConvexSolverConfig::default());
    let start: Vec<Vec3> = boxes.iter().map(|&b| sim.pose(b).position).collect();
    let clock = std::time::Instant::now();
    for _ in 0..4000 {
        sim.step(0.005);
    }
    eprintln!(
        "pyramid: {:.3} ms per 5 ms step",
        clock.elapsed().as_secs_f64() * 1.0e3 / 4000.0
    );
    assert_standing(&sim, &boxes, &start, "pyramid");
}

fn damped_pendulum(integrator: Integrator) -> Sim {
    let mut b = builder(Vec3::ZERO);
    let body = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.01)))
            .with_pose(Transform::from_translation(Vec3::new(0.5, 0.0, 0.0))),
    );
    let joint = b
        .add_joint_revolute(
            BodyId::NONE,
            body,
            Transform::IDENTITY,
            Transform::from_translation(Vec3::new(-0.5, 0.0, 0.0)),
            Vec3::Z,
        )
        .unwrap();
    b.set_joint_friction(joint, &[1.0e4]).unwrap();
    let mut sim = Sim::new(
        b.build().unwrap(),
        ConvexSolverConfig {
            integrator,
            ..ConvexSolverConfig::default()
        },
    );
    sim.state.joint_qd.host_mut().unwrap()[0] = 1.0;
    sim
}

#[test]
fn stiff_joint_damping_is_stable_only_when_implicit() {
    for integrator in [Integrator::Euler, Integrator::ImplicitFast] {
        let mut sim = damped_pendulum(integrator);
        for _ in 0..20 {
            sim.step(0.01);
            let v = sim.state.joint_qd.host().unwrap()[0];
            assert!(v.abs() <= 1.0, "{integrator:?}: speed grew to {v}");
        }
        let v = sim.state.joint_qd.host().unwrap()[0];
        assert!(v.abs() < 1.0e-3, "{integrator:?}: speed {v} after 0.2 s");
    }
    let mut sim = damped_pendulum(Integrator::Explicit);
    for _ in 0..20 {
        sim.step(0.01);
    }
    let v = sim.state.joint_qd.host().unwrap()[0];
    assert!(
        v.abs() >= 1.0e6 || v.is_nan(),
        "explicit damping stayed bounded at {v}"
    );
}

fn bar(b: &mut ModelBuilder, from: Vec3, to: Vec3, mass: Real) -> (BodyId, Transform) {
    let length = (to - from).length();
    let rotation = Quat::from_rotation_arc(Vec3::X, (to - from) / length);
    let pose = Transform::new((from + to) * 0.5, rotation);
    let half = Vec3::new(length * 0.5, 0.03, 0.02);
    let inertia = Mat3::from_diagonal(Vec3::new(
        half.y * half.y + half.z * half.z,
        half.x * half.x + half.z * half.z,
        half.x * half.x + half.y * half.y,
    )) * (mass / 3.0);
    let body = b.add_body(
        BodyParams::new()
            .with_mass(mass)
            .with_inertia(inertia)
            .with_pose(pose),
    );
    (body, pose)
}

fn hinge(
    b: &mut ModelBuilder,
    parent: Option<(BodyId, Transform)>,
    child: (BodyId, Transform),
    at: Vec3,
) {
    let anchor = Transform::from_translation(at);
    let (parent_id, x_p) = match parent {
        Some((id, pose)) => (id, pose.inverse().compose(&anchor)),
        None => (BodyId::NONE, anchor),
    };
    let x_c = child.1.inverse().compose(&anchor);
    b.add_joint_revolute(parent_id, child.0, x_p, x_c, Vec3::Z)
        .unwrap();
}

fn four_bar(cfg: ConvexSolverConfig, dt: Real) -> (Real, Real) {
    let ground_a = Vec3::new(-0.5, 1.2, 0.0);
    let ground_d = Vec3::new(0.5, 1.2, 0.0);
    let (crank_len, coupler_len, rocker_len) = (0.3, 0.9, 0.7);
    let pin_b = ground_a + Vec3::Y * crank_len;
    let d = (ground_d - pin_b).length();
    let along = (coupler_len * coupler_len - rocker_len * rocker_len + d * d) / (2.0 * d);
    let height = (coupler_len * coupler_len - along * along).sqrt();
    let u = (ground_d - pin_b) / d;
    let pin_c = pin_b + u * along + Vec3::new(-u.y, u.x, 0.0) * height;

    let mut b = builder(Vec3::new(0.0, -G, 0.0));
    let crank = bar(&mut b, ground_a, pin_b, 0.6);
    let coupler = bar(&mut b, pin_b, pin_c, 1.2);
    let rocker = bar(&mut b, ground_d, pin_c, 1.0);
    hinge(&mut b, None, crank, ground_a);
    hinge(&mut b, Some(crank), coupler, pin_b);
    hinge(&mut b, None, rocker, ground_d);
    let pins = [pin_c, pin_c + Vec3::Z * 0.1];
    for p in pins {
        b.add_equality_connect(
            coupler.0,
            rocker.0,
            coupler.1.inverse().transform_point(p),
            rocker.1.inverse().transform_point(p),
        );
    }
    let mut sim = Sim::new(b.build().unwrap(), cfg);
    let speed = std::f64::consts::TAU / 3.0;
    sim.control.joint_target_mode.host_mut().unwrap()[0] = JointTargetMode::Velocity as u32;
    sim.control.joint_target_vel.host_mut().unwrap()[0] = speed;
    sim.control.joint_target_kd.host_mut().unwrap()[0] = 20.0;
    sim.control.joint_motor_max_force.host_mut().unwrap()[0] = 40.0;

    let mut gap: Real = 0.0;
    let mut turned = 0.0;
    for _ in 0..(10.0 / dt).round() as usize {
        sim.step(dt);
        let (pc, pr) = (sim.pose(coupler.0), sim.pose(rocker.0));
        for p in pins {
            let a = pc.transform_point(coupler.1.inverse().transform_point(p));
            let r = pr.transform_point(rocker.1.inverse().transform_point(p));
            gap = gap.max((a - r).length());
        }
        turned += sim.state.joint_qd.host().unwrap()[0] * dt;
    }
    (gap, turned / (speed * 10.0))
}

#[test]
fn four_bar_with_revolute_closure_keeps_its_loop_closed() {
    let cfg = ConvexSolverConfig {
        equality_solref: SolRef::new(0.001, 1.0),
        equality_solimp: SolImp {
            dmin: 0.9999,
            dmax: 0.9999,
            ..SolImp::default()
        },
        ..ConvexSolverConfig::default()
    };
    let (gap, turned) = four_bar(cfg, 1.0 / 1920.0);
    assert!(gap < 1.0e-6, "loop gap reached {gap:e} m");
    assert!(
        (turned - 1.0).abs() < 0.05,
        "crank turned {turned} of its command"
    );

    let (gap, _) = four_bar(ConvexSolverConfig::default(), 1.0 / 1920.0);
    assert!(gap < 2.0e-4, "default soft closure gap reached {gap:e} m");
}

/// A capsule lying along world y on the ground: a two-point contact patch.
fn lying_capsule(gravity: Vec3, mu: Real, cfg: ConvexSolverConfig) -> (Sim, BodyId) {
    let (half, radius, mass): (Real, Real, Real) = (0.2, 0.05, 1.0);
    let length = 2.0 * half;
    let across = mass * (3.0 * radius * radius + length * length) / 12.0;
    let mut b = builder(gravity);
    ground(&mut b, mu, ContactMaterial::default());
    let body = b.add_body(
        BodyParams::new()
            .with_mass(mass)
            .with_inertia(Mat3::from_diagonal(Vec3::new(
                across,
                0.5 * mass * radius * radius,
                across,
            )))
            .with_pose(Transform::from_translation(Vec3::new(
                0.0,
                0.0,
                radius - 1.0e-3,
            ))),
    );
    let shape = b
        .add_shape_capsule(body, half, radius, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, mu, 0.0).unwrap();
    (Sim::new(b.build().unwrap(), cfg), body)
}

/// One step that must keep finite accelerations and, for the primal solvers,
/// a converged solve; returns the number of contact points.
fn patch_step(sim: &mut Sim, dt: Real, label: &str) -> u32 {
    sim.step(dt);
    let stats = sim.solver.stats();
    assert!(
        sim.solver.solution().qacc.iter().all(|a| a.is_finite()),
        "{label}: non-finite qacc"
    );
    if stats.solver != ConstraintSolverKind::Pgs {
        assert!(stats.converged, "{label}: not converged: {stats:?}");
    }
    sim.contacts.count
}

#[test]
fn redundant_contact_patches_converge() {
    let dt = 0.005;
    let solvers = [
        ConstraintSolverKind::Newton,
        ConstraintSolverKind::Cg,
        ConstraintSolverKind::Pgs,
    ];
    for cone in CONES {
        for solver in solvers {
            let label = format!("{cone:?} {solver:?}");
            let cfg = ConvexSolverConfig {
                solver,
                noslip_iterations: 100,
                noslip_tolerance: 1.0e-14,
                ..config(cone)
            };
            let (mut sim, capsule) = lying_capsule(Vec3::new(0.0, 0.3 * G, -G), 0.8, cfg);
            let sticking = format!("{label} sticking capsule");
            let mut start = Vec3::ZERO;
            for i in 0..250 {
                assert_eq!(patch_step(&mut sim, dt, &sticking), 2, "{sticking}");
                if i == 49 {
                    start = sim.pose(capsule).position;
                }
            }
            let drift = sim.pose(capsule).position - start;
            assert!(
                Vec3::new(drift.x, drift.y, 0.0).length() < 1.0e-4,
                "{sticking}: drifted {drift:?}"
            );

            let (mu, push) = (0.3, 0.5);
            let sliding = ConvexSolverConfig {
                solver,
                ..config(cone)
            };
            let (mut sim, capsule) = lying_capsule(Vec3::new(0.0, push * G, -G), mu, sliding);
            let label_sliding = format!("{label} sliding capsule");
            let (mut v_early, mut full) = (0.0, 0);
            for i in 1..=300 {
                let points = patch_step(&mut sim, dt, &label_sliding);
                assert!(points <= 2, "{label_sliding}: {points} points");
                full += usize::from(points == 2);
                if i == 100 {
                    v_early = sim.velocity(capsule).linear.y;
                }
            }
            assert!(
                full >= 20,
                "{label_sliding}: two-point patch in {full} of 300 steps"
            );
            let rate = (sim.velocity(capsule).linear.y - v_early) / (200.0 * dt);
            let expected = G * (push - mu);
            assert!(
                (rate / expected - 1.0).abs() < 0.08,
                "{label_sliding}: {rate} m/s^2, Coulomb {expected} m/s^2"
            );

            let (model, boxes) = box_stack(3, ContactMaterial::default());
            let mut sim = Sim::new(
                model,
                ConvexSolverConfig {
                    solver,
                    ..config(cone)
                },
            );
            let start: Vec<Vec3> = boxes.iter().map(|&b| sim.pose(b).position).collect();
            let stack = format!("{label} three-box stack");
            for i in 0..400 {
                let points = patch_step(&mut sim, dt, &stack);
                assert!(i < 50 || points == 12, "{stack}: {points} points");
            }
            assert_standing(&sim, &boxes, &start, &stack);
        }
    }
}
