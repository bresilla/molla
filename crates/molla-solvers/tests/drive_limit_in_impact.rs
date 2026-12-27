//! A leg of two masses and a position motor dropped hard on the ground: the
//! force that moves the upper mass never passes the motor's limit. On many legs, each motor
//! follows its law or is held at the limit the law is past.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::{
    BodyParams, ContactMaterial, Contacts, Control, JointTargetMode, Model, ModelBuilder, State,
};
use molla_solvers::convex_constraints::{ConvexConstraintSolver, ConvexSolverConfig};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, Solver};

const G: Real = 9.81;
const UPPER: Real = 10.0;
const FOOT: Real = 1.0;
const RADIUS: Real = 0.1;
const DT: Real = 1.0 / 240.0;
const KP: Real = 4000.0;
const KD: Real = 100.0;

/// The world finds its contacts itself.
struct Own(RigidWorld);

impl Solver for Own {
    fn step(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        _: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> molla_core::Result<()> {
        Solver::step(
            &mut self.0,
            model,
            state_in,
            control,
            &Contacts::with_capacity(0),
            dt,
            state_out,
        )
    }
}

type Build = fn(&Model) -> Box<dyn Solver>;

/// Largest force of the motor on the upper mass in a fall at 4 m/s, from the
/// change of the upper mass's speed, and the height of the foot at the end.
fn landing(solver: Build, motor: Real, effort: Real) -> (Real, Real) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
    let body = |b: &mut ModelBuilder, mass: Real, y: Real| {
        b.add_body(
            BodyParams::new()
                .with_mass(mass)
                .with_inertia(Mat3::IDENTITY * (0.01 * mass))
                .with_position(Vec3::new(0.0, y, 0.0)),
        )
    };
    let upper = body(&mut b, UPPER, 0.6);
    let foot = body(&mut b, FOOT, 0.1);
    b.add_joint_prismatic(
        BodyId::NONE,
        upper,
        Transform::IDENTITY,
        Transform::IDENTITY,
        Vec3::Y,
    )
    .unwrap();
    let knee = b
        .add_joint_prismatic(
            upper,
            foot,
            Transform::from_translation(Vec3::new(0.0, -0.5, 0.0)),
            Transform::IDENTITY,
            Vec3::Y,
        )
        .unwrap();
    if effort.is_finite() {
        b.set_joint_effort_limit(knee, &[effort]).unwrap();
    }
    let shape = b
        .add_shape_sphere(foot, RADIUS, Transform::IDENTITY)
        .unwrap();
    b.set_shape_contact_material(
        shape,
        ContactMaterial {
            stiffness: 1.0e5,
            damping: 200.0,
            ..ContactMaterial::default()
        },
    )
    .unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut solver = solver(&model);
    let mut control = model.control();
    control.joint_target_mode.host_mut().unwrap()[1] = JointTargetMode::Position as u32;
    control.joint_target_kp.host_mut().unwrap()[1] = KP;
    control.joint_target_kd.host_mut().unwrap()[1] = KD;
    control.joint_motor_max_force.host_mut().unwrap()[1] = motor;
    let mut state = model.state().unwrap();
    let mut next = model.state().unwrap();
    {
        let q = state.joint_q.host_mut().unwrap();
        (q[0], q[1]) = (0.61, 0.0);
        let qd = state.joint_qd.host_mut().unwrap();
        (qd[0], qd[1]) = (-4.0, 0.0);
    }
    molla_sim::eval_fk(&model, &mut state).unwrap();
    molla_sim::eval_body_velocities(&model, &mut state).unwrap();
    let mut contacts = Contacts::with_capacity(4);
    let (mut most, mut before): (Real, Real) = (0.0, -4.0);
    for _ in 0..48 {
        contacts.clear();
        let y = state.body_q.host().unwrap()[foot.index()].position.y;
        if y < RADIUS {
            contacts.count = 1;
            contacts.a_index.host_mut().unwrap()[0] = u32::MAX;
            contacts.b_index.host_mut().unwrap()[0] = foot.0;
            contacts.b_shape.host_mut().unwrap()[0] = shape.0;
            contacts.point.host_mut().unwrap()[0] = Vec3::new(0.0, 0.5 * (y - RADIUS), 0.0);
            contacts.normal.host_mut().unwrap()[0] = Vec3::Y;
            contacts.depth.host_mut().unwrap()[0] = RADIUS - y;
        }
        solver
            .step(&model, &state, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
        let after = state.joint_qd.host().unwrap()[0];
        most = most.max((UPPER * ((after - before) / DT + G)).abs());
        before = after;
    }
    let end = state.body_q.host().unwrap()[foot.index()].position.y;
    (most, end)
}

fn hold(solver: Build, motor: Real, effort: Real) {
    let limit = motor.min(effort);
    let (most, end) = landing(solver, motor, effort);
    assert!(
        most > 0.9 * limit && most < limit * (1.0 + 1.0e-6),
        "{most} N of {limit} N (motor {motor}, effort {effort})"
    );
    assert!(end > 0.0 && end < 0.2, "foot at {end} m");
}

fn hold_both(solver: Build) {
    for limit in [100.0, 250.0] {
        hold(solver, limit, Real::INFINITY);
        hold(solver, Real::INFINITY, limit);
    }
}

#[test]
fn convex_motors_stay_within_their_limit_in_a_hard_landing() {
    hold_both(|_| Box::new(ConvexConstraintSolver::new(ConvexSolverConfig::default())));
}

#[test]
fn featherstone_motors_stay_within_their_limit_in_a_hard_landing() {
    hold_both(|_| Box::new(FeatherstoneSolver::new_cpu()));
}

#[test]
fn featherstone_implicit_motors_stay_within_their_limit_in_a_hard_landing() {
    hold_both(|_| Box::new(FeatherstoneSolver::new_cpu().with_stable_motor_feedback(true)));
}

#[test]
fn rigid_world_motors_stay_within_their_limit_in_a_hard_landing() {
    for limit in [100.0, 250.0] {
        hold(
            |model| Box::new(Own(RigidWorld::from_model(model).unwrap())),
            limit,
            Real::INFINITY,
        );
    }
}

/// One step of a mass on four legs of one motor each, from random speeds, aims and limits.
#[test]
fn every_motor_follows_its_law_or_is_held_at_its_limit() {
    const LEGS: usize = 4;
    let mut seed: u64 = 7;
    let mut unit = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) as Real / (1u64 << 31) as Real
    };
    let mut kinds = [0usize; 2];
    let (mut mixed, mut unsettled) = (0, 0);
    for _ in 0..400 {
        let mut b = ModelBuilder::new();
        b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
        let body = |mass: Real| {
            BodyParams::new()
                .with_mass(mass)
                .with_inertia(Mat3::IDENTITY * (0.01 * mass))
        };
        let upper = b.add_body(body(UPPER));
        let slide = |b: &mut ModelBuilder, parent, child| {
            b.add_joint_prismatic(
                parent,
                child,
                Transform::IDENTITY,
                Transform::IDENTITY,
                Vec3::Y,
            )
            .unwrap()
        };
        slide(&mut b, BodyId::NONE, upper);
        let feet: Vec<_> = (0..LEGS)
            .map(|_| {
                let foot = b.add_body(body(FOOT));
                slide(&mut b, upper, foot);
                foot
            })
            .collect();
        let shape = b
            .add_shape_sphere(feet[0], RADIUS, Transform::IDENTITY)
            .unwrap();
        let model = b.build().unwrap();
        let mut control = model.control();
        let mut state = model.state().unwrap();
        let mut next = model.state().unwrap();
        let limits: Vec<Real> = (0..LEGS).map(|_| 20.0 + 300.0 * unit()).collect();
        let aims: Vec<Real> = (0..LEGS).map(|_| 0.1 * unit() - 0.05).collect();
        for k in 0..LEGS {
            let d = k + 1;
            control.joint_target_mode.host_mut().unwrap()[d] = JointTargetMode::Position as u32;
            control.joint_target_pos.host_mut().unwrap()[d] = aims[k];
            control.joint_target_kp.host_mut().unwrap()[d] = KP;
            control.joint_target_kd.host_mut().unwrap()[d] = KD;
            control.joint_motor_max_force.host_mut().unwrap()[d] = limits[k];
            state.joint_qd.host_mut().unwrap()[d] = 2.0 * unit() - 1.0;
        }
        state.joint_qd.host_mut().unwrap()[0] = -4.0 * unit();
        molla_sim::eval_fk(&model, &mut state).unwrap();
        molla_sim::eval_body_velocities(&model, &mut state).unwrap();
        let mut contacts = Contacts::with_capacity(LEGS);
        contacts.count = LEGS as u32;
        for (k, foot) in feet.iter().enumerate() {
            contacts.a_index.host_mut().unwrap()[k] = u32::MAX;
            contacts.b_index.host_mut().unwrap()[k] = foot.0;
            contacts.a_shape.host_mut().unwrap()[k] = shape.0;
            contacts.b_shape.host_mut().unwrap()[k] = shape.0;
            contacts.normal.host_mut().unwrap()[k] = Vec3::Y;
            contacts.depth.host_mut().unwrap()[k] = 0.002 * unit();
        }
        let mut solver = ConvexConstraintSolver::new(ConvexSolverConfig::default());
        solver
            .step(&model, &state, &control, &contacts, DT, &mut next)
            .unwrap();
        unsettled += usize::from(!solver.drives_settled());
        let rates = next.joint_qd.host().unwrap();
        let mut held = 0;
        for k in 0..LEGS {
            let rate = rates[k + 1];
            let law = KP * (aims[k] - DT * rate) - KD * rate;
            let force = solver.drive_force(k + 1).unwrap();
            let wanted = law.clamp(-limits[k], limits[k]);
            assert!(
                (force - wanted).abs() < 1.0e-6 * limits[k],
                "{force} N for {law} N, {unsettled} unsettled"
            );
            held += usize::from(law.abs() > limits[k]);
        }
        kinds[0] += held;
        kinds[1] += LEGS - held;
        mixed += usize::from(held > 0 && held < LEGS);
    }
    assert_eq!(unsettled, 0);
    assert!(
        kinds.iter().all(|&n| n > 100) && mixed > 100,
        "{kinds:?} {mixed}"
    );
}
