use molla_core::{BodyId, JointId, WorldId};
use molla_math::{Mat3, Quat, Real, SpatialInertia, SpatialVector, Transform, Vec3};
use molla_sim::kinematics::joint_type;
use molla_sim::{
    BodyParams, Contacts, FixedTendon, GeneralActuator, JointType, Model, ModelBuilder, State,
    Transmission, eval_body_velocities, eval_fk, glob_match, rotvec,
};
use molla_solvers::analysis::{
    ArticulationView, bias_forces, body_com_jacobian, body_jacobian, differentiate_coords,
    full_mass_matrix, integrate_coords, inverse, point_jacobian, point_jacobian_dot, site_jacobian,
    site_jacobian_dot,
};
use molla_solvers::{FeatherstoneSolver, Solver, passive_forces};

/// Deterministic pseudo-random value in `[-1, 1]`.
fn noise(seed: usize) -> Real {
    ((seed as Real * 12.9898).sin() * 43_758.545_3).fract() * 2.0 - 1.0
}

fn inertia(seed: usize, mass: Real) -> SpatialInertia {
    let d = Vec3::new(0.02, 0.03, 0.025) * mass * (1.0 + 0.3 * noise(seed));
    let r = Mat3::from_quat(Quat::from_euler(
        glam::EulerRot::XYZ,
        noise(seed + 1),
        noise(seed + 2),
        noise(seed + 3),
    ));
    SpatialInertia {
        mass,
        com: Vec3::new(noise(seed + 4), noise(seed + 5), noise(seed + 6)) * 0.05,
        inertia: r * Mat3::from_diagonal(d) * r.transpose(),
    }
}

fn link(b: &mut ModelBuilder, world: u32, seed: usize, mass: Real) -> BodyId {
    b.add_body(
        BodyParams::new()
            .with_world(WorldId(world))
            .with_spatial_inertia(inertia(seed, mass)),
    )
}

const ARM_AXES: [Vec3; 7] = [
    Vec3::Z,
    Vec3::Y,
    Vec3::Y,
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
    Vec3::X,
];

/// Seven revolute joints with offset links, armature and damping, named `{prefix}j{k}`.
fn add_arm(b: &mut ModelBuilder, world: u32, prefix: &str) -> (Vec<BodyId>, Vec<JointId>) {
    b.begin_articulation();
    let (mut bodies, mut joints) = (Vec::new(), Vec::new());
    let mut parent = BodyId::NONE;
    for (k, axis) in ARM_AXES.into_iter().enumerate() {
        let body = link(b, world, 10 * k + 1, 2.0 - 0.2 * k as Real);
        let offset = if k == 0 {
            Vec3::new(0.1 * world as Real, 0.0, 0.3)
        } else {
            Vec3::new(0.05, 0.02, 0.25)
        };
        let at = Transform::new(offset, Quat::from_rotation_x(0.1 * k as Real));
        let j = b
            .add_joint_revolute(parent, body, at, Transform::IDENTITY, axis)
            .unwrap();
        b.set_joint_armature(j, &[0.01 * (k + 1) as Real]).unwrap();
        b.set_joint_friction(j, &[0.05 * k as Real]).unwrap();
        b.set_joint_name(j, &format!("{prefix}j{k}")).unwrap();
        b.set_body_name(body, &format!("{prefix}link{k}")).unwrap();
        bodies.push(body);
        joints.push(j);
        parent = body;
    }
    (bodies, joints)
}

fn arm() -> (Model, Vec<BodyId>) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    let (bodies, joints) = add_arm(&mut b, 0, "arm/");
    b.set_joint_stiffness(joints[2], 3.0).unwrap();
    let tool = b
        .add_site(
            "tool",
            bodies[6],
            Transform::from_translation(Vec3::X * 0.1),
        )
        .unwrap();
    let _ = tool;
    (b.build().unwrap(), bodies)
}

/// Floating torso with four three-joint legs and a ball-jointed head.
fn quadruped() -> (Model, Vec<BodyId>) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    b.begin_articulation();
    let torso = link(&mut b, 0, 100, 8.0);
    let at = Transform::new(Vec3::new(0.1, -0.2, 0.6), Quat::from_rotation_z(0.3));
    b.add_joint_free(BodyId::NONE, torso, at, Transform::IDENTITY)
        .unwrap();
    let mut bodies = vec![torso];
    for (leg, (x, y)) in [(0.3, 0.15), (0.3, -0.15), (-0.3, 0.15), (-0.3, -0.15)]
        .into_iter()
        .enumerate()
    {
        let mut parent = torso;
        let mut offset = Vec3::new(x, y, 0.0);
        for (k, axis) in [Vec3::X, Vec3::Y, Vec3::Y].into_iter().enumerate() {
            let body = link(&mut b, 0, 200 + 10 * leg + k, 1.0 - 0.2 * k as Real);
            let j = b
                .add_joint_revolute(
                    parent,
                    body,
                    Transform::from_translation(offset),
                    Transform::IDENTITY,
                    axis,
                )
                .unwrap();
            b.set_joint_armature(j, &[0.02]).unwrap();
            b.set_joint_friction(j, &[0.1]).unwrap();
            bodies.push(body);
            parent = body;
            offset = Vec3::new(0.0, 0.0, -0.2);
        }
    }
    let head = link(&mut b, 0, 400, 1.5);
    b.add_joint_ball(
        torso,
        head,
        Transform::from_translation(Vec3::new(0.4, 0.0, 0.1)),
        Transform::from_translation(Vec3::new(-0.05, 0.0, 0.0)),
    )
    .unwrap();
    bodies.push(head);
    (b.build().unwrap(), bodies)
}

/// Slide, ball, D6, reversed hinge and cable joints in two articulations.
fn mixed() -> (Model, Vec<BodyId>) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -9.81, 0.0));
    b.begin_articulation();
    let cart = link(&mut b, 0, 500, 3.0);
    b.add_joint_prismatic(
        BodyId::NONE,
        cart,
        Transform::new(Vec3::new(0.0, 0.5, 0.0), Quat::from_rotation_y(0.4)),
        Transform::IDENTITY,
        Vec3::X,
    )
    .unwrap();
    let pole = link(&mut b, 0, 510, 1.0);
    let ball = b
        .add_joint_ball(
            cart,
            pole,
            Transform::from_translation(Vec3::new(0.1, 0.2, 0.0)),
            Transform::from_translation(Vec3::new(0.0, -0.3, 0.0)),
        )
        .unwrap();
    b.set_joint_reversed(ball, true).unwrap();
    let tip = link(&mut b, 0, 520, 0.5);
    let hinge = b
        .add_joint_revolute(
            pole,
            tip,
            Transform::from_translation(Vec3::new(0.0, 0.3, 0.05)),
            Transform::from_translation(Vec3::new(0.0, -0.1, 0.0)),
            Vec3::new(0.3, 0.0, 1.0).normalize(),
        )
        .unwrap();
    b.set_joint_reversed(hinge, true).unwrap();
    b.begin_articulation();
    let float = link(&mut b, 0, 530, 2.0);
    b.add_joint_d6(
        BodyId::NONE,
        float,
        Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)),
        Transform::IDENTITY,
    )
    .unwrap();
    let rope = link(&mut b, 0, 540, 0.4);
    b.add_joint_cable(
        float,
        rope,
        Transform::from_translation(Vec3::new(0.0, 0.1, 0.0)),
        Transform::IDENTITY,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    .unwrap();
    (b.build().unwrap(), vec![cart, pole, tip, float, rope])
}

/// State at pseudo-random coordinates and velocities, with fresh poses and twists.
fn excite(model: &Model, seed: usize) -> State {
    let mut state = model.state().unwrap();
    let mut q = state.joint_q.host().unwrap().to_vec();
    let qd: Vec<Real> = (0..model.joint_dof_total)
        .map(|k| 0.8 * noise(seed + 31 * k))
        .collect();
    let push: Vec<Real> = (0..model.joint_dof_total)
        .map(|k| 0.6 * noise(seed + 17 * k + 5))
        .collect();
    integrate_coords(model, &mut q, &push, 1.0).unwrap();
    state.joint_q.host_mut().unwrap().copy_from_slice(&q);
    state.joint_qd.host_mut().unwrap().copy_from_slice(&qd);
    eval_fk(model, &mut state).unwrap();
    eval_body_velocities(model, &mut state).unwrap();
    state
}

fn moved(model: &Model, state: &State, direction: &[Real], h: Real) -> State {
    let mut out = state.clone_host().unwrap();
    let mut q = state.joint_q.host().unwrap().to_vec();
    integrate_coords(model, &mut q, direction, h).unwrap();
    out.joint_q.host_mut().unwrap().copy_from_slice(&q);
    eval_fk(model, &mut out).unwrap();
    eval_body_velocities(model, &mut out).unwrap();
    out
}

/// `state` with every cable joint at zero stretch.
fn unstretched(model: &Model, mut state: State) -> State {
    let coord = model.joint_coord_offset.host().unwrap().to_vec();
    for j in 0..model.joint_count {
        if matches!(joint_type(model, j).unwrap(), JointType::Cable) {
            state.joint_q.host_mut().unwrap()[coord[j] as usize] = 0.0;
        }
    }
    eval_fk(model, &mut state).unwrap();
    eval_body_velocities(model, &mut state).unwrap();
    state
}

fn pose(state: &State, body: BodyId) -> Transform {
    state.body_q.host().unwrap()[body.index()]
}

fn models() -> Vec<(&'static str, Model, Vec<BodyId>)> {
    let (a, ab) = arm();
    let (q, qb) = quadruped();
    let (m, mb) = mixed();
    vec![("arm", a, ab), ("quadruped", q, qb), ("mixed", m, mb)]
}

#[test]
fn jacobians_match_finite_differences_of_forward_kinematics() {
    let h = 1e-6;
    for (name, model, bodies) in models() {
        let n = model.joint_dof_total;
        let state = excite(&model, 7);
        for (i, &body) in bodies.iter().enumerate() {
            let local = Vec3::new(noise(i), noise(i + 1), noise(i + 2)) * 0.2;
            let point = pose(&state, body).transform_point(local);
            let jac = point_jacobian(&model, &state, body, point).unwrap();
            for k in 0..n {
                let mut e = vec![0.0; n];
                e[k] = 1.0;
                let (up, down) = (moved(&model, &state, &e, h), moved(&model, &state, &e, -h));
                let lin = (pose(&up, body).transform_point(local)
                    - pose(&down, body).transform_point(local))
                    / (2.0 * h);
                let turn = rotvec(pose(&up, body).rotation * pose(&down, body).rotation.inverse());
                let ang = turn / (2.0 * h);
                let (gl, ga) = (jac.linear_column(k), jac.angular_column(k));
                assert!(
                    (gl - lin).length() < 1e-7 && (ga - ang).length() < 1e-7,
                    "{name} body {i} dof {k}: J ({gl}, {ga}) vs fd ({lin}, {ang})"
                );
            }
        }
    }
}

#[test]
fn jacobian_rates_match_finite_differences_along_the_velocity() {
    let h = 1e-6;
    for (name, model, bodies) in models() {
        let state = excite(&model, 11);
        let qd = state.joint_qd.host().unwrap().to_vec();
        let (up, down) = (
            moved(&model, &state, &qd, h),
            moved(&model, &state, &qd, -h),
        );
        for (i, &body) in bodies.iter().enumerate() {
            let local = Vec3::new(noise(i + 3), noise(i + 4), noise(i + 5)) * 0.2;
            let at = |s: &State| pose(s, body).transform_point(local);
            let rate = point_jacobian_dot(&model, &state, body, at(&state)).unwrap();
            let jp = point_jacobian(&model, &up, body, at(&up)).unwrap();
            let jm = point_jacobian(&model, &down, body, at(&down)).unwrap();
            for k in 0..model.joint_dof_total {
                let lin = (jp.linear_column(k) - jm.linear_column(k)) / (2.0 * h);
                let ang = (jp.angular_column(k) - jm.angular_column(k)) / (2.0 * h);
                let (gl, ga) = (rate.linear_column(k), rate.angular_column(k));
                assert!(
                    (gl - lin).length() < 1e-6 && (ga - ang).length() < 1e-6,
                    "{name} body {i} dof {k}: Jdot ({gl}, {ga}) vs fd ({lin}, {ang})"
                );
            }
        }
    }
}

#[test]
fn body_site_and_com_jacobians_are_point_jacobians() {
    let (model, bodies) = arm();
    let state = excite(&model, 3);
    let tool = model.site_id("tool").unwrap();
    let at = model.site_world_pose(tool, &state).unwrap().position;
    assert_eq!(
        site_jacobian(&model, &state, tool).unwrap(),
        point_jacobian(&model, &state, bodies[6], at).unwrap()
    );
    assert_eq!(
        site_jacobian_dot(&model, &state, tool).unwrap(),
        point_jacobian_dot(&model, &state, bodies[6], at).unwrap()
    );
    let b = bodies[4];
    let origin = pose(&state, b).position;
    let com = pose(&state, b).transform_point(model.body_com.host().unwrap()[b.index()]);
    assert_eq!(
        body_jacobian(&model, &state, b).unwrap(),
        point_jacobian(&model, &state, b, origin).unwrap()
    );
    assert_eq!(
        body_com_jacobian(&model, &state, b).unwrap(),
        point_jacobian(&model, &state, b, com).unwrap()
    );
    let qd = state.joint_qd.host().unwrap();
    let (v, w) = body_com_jacobian(&model, &state, b).unwrap().mul(qd);
    let twist = state.body_qd.host().unwrap()[b.index()];
    assert!((v - twist.linear).length() < 1e-12 && (w - twist.angular).length() < 1e-12);
    let force = Vec3::new(1.0, -2.0, 0.5);
    let torque = Vec3::new(0.3, 0.1, -0.7);
    let jac = point_jacobian(&model, &state, b, com).unwrap();
    let tau = jac.transpose_mul(force, torque);
    let power: Real = tau.iter().zip(qd).map(|(t, q)| t * q).sum();
    assert!((power - (force.dot(v) + torque.dot(w))).abs() < 1e-12);
    assert!(point_jacobian(&model, &state, BodyId(99), Vec3::ZERO).is_err());
    assert!(
        point_jacobian(&model, &state, BodyId::NONE, Vec3::ZERO)
            .unwrap()
            .linear
            .iter()
            .all(|v| *v == 0.0)
    );
}

#[test]
fn mass_matrix_reproduces_the_kinetic_energy_of_the_bodies() {
    for (name, model, _) in models() {
        let n = model.joint_dof_total;
        let state = unstretched(&model, excite(&model, 23));
        let qd = state.joint_qd.host().unwrap();
        let m = full_mass_matrix(&model, &state).unwrap();
        let mut quad = 0.0;
        for r in 0..n {
            for c in 0..n {
                quad += qd[r] * m[r * n + c] * qd[c];
                assert!(
                    (m[r * n + c] - m[c * n + r]).abs() < 1e-12,
                    "{name} M not symmetric"
                );
            }
        }
        let (mass, body_inertia) = (
            model.body_mass.host().unwrap(),
            model.body_inertia.host().unwrap(),
        );
        let twists = state.body_qd.host().unwrap();
        let mut energy = 0.0;
        for b in 0..model.body_count {
            let r = Mat3::from_quat(pose(&state, BodyId::from_index(b)).rotation);
            let w = twists[b].angular;
            energy += 0.5 * mass[b] * twists[b].linear.length_squared()
                + 0.5 * w.dot(r * body_inertia[b] * r.transpose() * w);
        }
        let armature = model.joint_armature.host().unwrap();
        energy += (0..n)
            .map(|k| 0.5 * armature[k] * qd[k] * qd[k])
            .sum::<Real>();
        assert!(
            (0.5 * quad - energy).abs() < 1e-10 * energy.max(1.0),
            "{name}: 1/2 qd M qd = {} vs kinetic energy {energy}",
            0.5 * quad
        );
    }
}

#[test]
fn mass_matrix_is_block_diagonal_over_articulations() {
    let (model, _) = mixed();
    let state = excite(&model, 5);
    let n = model.joint_dof_total;
    let m = full_mass_matrix(&model, &state).unwrap();
    let split = model.joint_dof_offset.host().unwrap()
        [model.articulation_start.host().unwrap()[1] as usize] as usize;
    assert!(split > 0 && split < n);
    for r in 0..split {
        for c in split..n {
            assert_eq!(m[r * n + c], 0.0);
            assert_eq!(m[c * n + r], 0.0);
        }
    }
    assert!(m[(n - 1) * n + n - 1] > 0.0 && m[0] > 0.0);

    let (mut flat, _) = arm();
    assert_eq!(flat.articulation_count, 1);
    let state = excite(&flat, 5);
    let blocked = full_mass_matrix(&flat, &state).unwrap();
    flat.articulation_count = 0;
    assert_eq!(full_mass_matrix(&flat, &state).unwrap(), blocked);
}

#[test]
fn bias_forces_split_into_gravity_and_velocity_squared_terms() {
    for (name, model, _) in models() {
        let state = excite(&model, 41);
        let qd = state.joint_qd.host().unwrap().to_vec();
        let at = |scale: Real| {
            let mut s = state.clone_host().unwrap();
            let v: Vec<Real> = qd.iter().map(|v| v * scale).collect();
            s.joint_qd.host_mut().unwrap().copy_from_slice(&v);
            eval_body_velocities(&model, &mut s).unwrap();
            bias_forces(&model, &s).unwrap()
        };
        let (g, c1, c2) = (at(0.0), at(1.0), at(2.0));
        for k in 0..model.joint_dof_total {
            let (a, b) = (c1[k] - g[k], c2[k] - g[k]);
            assert!(
                (b - 4.0 * a).abs() < 1e-9 * (1.0 + a.abs()),
                "{name} dof {k}"
            );
        }
        assert!(g.iter().any(|v| v.abs() > 1e-3), "{name}: no gravity load");
        let control = model.control();
        let qdd: Vec<Real> = (0..model.joint_dof_total).map(|k| noise(k + 9)).collect();
        let m = full_mass_matrix(&model, &state).unwrap();
        let inv = inverse(&model, &state, &control, &qdd).unwrap();
        let n = model.joint_dof_total;
        for r in 0..n {
            let mq: Real = (0..n).map(|c| m[r * n + c] * qdd[c]).sum();
            let want = mq + c1[r] - inv.passive[r];
            assert!((inv.total[r] - want).abs() < 1e-9, "{name} dof {r}");
        }
    }
}

/// Joint accelerations of one Featherstone step from `state` with efforts `tau`.
fn forward(model: &Model, state: &State, tau: &[Real], wrench: SpatialVector) -> Vec<Real> {
    let mut control = model.control();
    let passive = passive_forces(model, state).unwrap().joint;
    let effort: Vec<Real> = tau.iter().zip(&passive).map(|(t, p)| t + p).collect();
    control
        .joint_force
        .host_mut()
        .unwrap()
        .copy_from_slice(&effort);
    control.body_external_f.host_mut().unwrap()[1] = wrench;
    let mut out = model.state().unwrap();
    let dt = 1e-4;
    FeatherstoneSolver::new_cpu()
        .with_rigorous_d_solve(true)
        .step(
            model,
            state,
            &control,
            &Contacts::with_capacity(0),
            dt,
            &mut out,
        )
        .unwrap();
    let (before, after) = (state.joint_qd.host().unwrap(), out.joint_qd.host().unwrap());
    before
        .iter()
        .zip(after)
        .map(|(a, b)| (b - a) / dt)
        .collect()
}

#[test]
fn inverse_dynamics_inverts_featherstone_forward_dynamics() {
    let (a, _) = arm();
    let (q, _) = quadruped();
    for (name, model) in [("arm", a), ("quadruped", q)] {
        let mut state = excite(&model, 59);
        let push = SpatialVector::new(Vec3::new(4.0, -3.0, 2.0), Vec3::new(0.5, 0.2, -0.4));
        state.body_f.host_mut().unwrap()[2] =
            SpatialVector::new(Vec3::new(-1.0, 2.0, 5.0), Vec3::new(0.1, -0.3, 0.2));
        let tau: Vec<Real> = (0..model.joint_dof_total)
            .map(|k| 3.0 * noise(k + 70))
            .collect();
        let qdd = forward(&model, &state, &tau, push);
        let mut control = model.control();
        control.body_external_f.host_mut().unwrap()[1] = push;
        let inv = inverse(&model, &state, &control, &qdd).unwrap();
        let effort = inv.actuation();
        assert!(
            inv.applied.iter().any(|v| v.abs() > 0.1),
            "{name}: wrenches unused"
        );
        assert!(
            inv.passive.iter().any(|v| v.abs() > 1e-3),
            "{name}: no passive force"
        );
        for k in 0..model.joint_dof_total {
            assert!(
                (effort[k] - tau[k]).abs() < 1e-9,
                "{name} dof {k}: inverse {} vs applied {}",
                effort[k],
                tau[k]
            );
        }

        assert!(inverse(&model, &state, &control, &qdd[1..]).is_err());
        let brake: Vec<Real> = (0..model.joint_dof_total)
            .map(|k| 0.2 + 0.1 * k as Real)
            .collect();
        control
            .joint_damping
            .host_mut()
            .unwrap()
            .copy_from_slice(&brake);
        let braked = inverse(&model, &state, &control, &qdd).unwrap();
        let qd = state.joint_qd.host().unwrap();
        for k in 0..model.joint_dof_total {
            let drop = inv.passive[k] - braked.passive[k];
            assert!(
                (drop - brake[k] * qd[k]).abs() < 1e-12,
                "{name} brake dof {k}"
            );
        }
    }
}

#[test]
fn coordinates_integrate_and_differentiate_back() {
    for (name, model, _) in models() {
        let state = excite(&model, 83);
        let q = state.joint_q.host().unwrap().to_vec();
        let qd = state.joint_qd.host().unwrap().to_vec();
        let mut next = q.clone();
        integrate_coords(&model, &mut next, &qd, 0.3).unwrap();
        let back = differentiate_coords(&model, &q, &next, 0.3).unwrap();
        for k in 0..model.joint_dof_total {
            assert!((back[k] - qd[k]).abs() < 1e-12, "{name} dof {k}");
        }
        assert!(differentiate_coords(&model, &q, &next, 0.0).is_err());
        assert!(differentiate_coords(&model, &q, &next, Real::NAN).is_err());
        assert!(differentiate_coords(&model, &q, &next[1..], 0.3).is_err());
        assert!(integrate_coords(&model, &mut next, &qd[1..], 0.1).is_err());

        let dt = 1e-3;
        let mut out = model.state().unwrap();
        FeatherstoneSolver::new_cpu()
            .with_rigorous_d_solve(true)
            .step(
                &model,
                &state,
                &model.control(),
                &Contacts::with_capacity(0),
                dt,
                &mut out,
            )
            .unwrap();
        let mut ours = q.clone();
        integrate_coords(&model, &mut ours, out.joint_qd.host().unwrap(), dt).unwrap();
        for (k, (a, b)) in ours.iter().zip(out.joint_q.host().unwrap()).enumerate() {
            assert!(
                (a - b).abs() < 1e-2 * dt * dt,
                "{name} coord {k}: {a} vs {b}"
            );
        }
    }
}

/// Three copies of the arm in worlds 0 to 2, added out of world order, and a one-joint stub.
fn fleet() -> Model {
    let mut b = ModelBuilder::new();
    for w in 0..4u32 {
        b.set_world_gravity(WorldId(w), Vec3::new(0.0, 0.0, -9.81));
    }
    for w in [2u32, 0, 1] {
        let (_, joints) = add_arm(&mut b, w, &format!("w{w}/arm/"));
        for k in [5, 6] {
            let name = format!("w{w}/arm/motor{k}");
            b.add_actuator(GeneralActuator::motor(
                &name,
                Transmission::Joint(joints[k]),
            ))
            .unwrap();
        }
    }
    b.begin_articulation();
    let stub = link(&mut b, 3, 900, 1.0);
    let j = b
        .add_joint_revolute(
            BodyId::NONE,
            stub,
            Transform::IDENTITY,
            Transform::IDENTITY,
            Vec3::Z,
        )
        .unwrap();
    b.set_joint_name(j, "w3/stub/j0").unwrap();
    b.build().unwrap()
}

#[test]
fn articulation_view_batches_joints_bodies_and_actuators_across_worlds() {
    let model = fleet();
    assert!(
        ArticulationView::new(&model, "w*/*/j*").is_err(),
        "the stub row differs"
    );
    assert!(ArticulationView::new(&model, "nothing*").is_err());
    let view = ArticulationView::new(&model, "*/arm/j*")
        .unwrap()
        .with_bodies(&model, "*/arm/link6")
        .unwrap()
        .with_actuators(&model, "*/arm/motor*")
        .unwrap();
    assert_eq!(view.count(), 3);
    assert_eq!((view.coord_count(), view.dof_count()), (7, 7));
    for (r, row) in view.rows().iter().enumerate() {
        assert_eq!(row.world, r);
        for (k, j) in row.joints.iter().enumerate() {
            assert_eq!(model.joint_name(*j), format!("w{r}/arm/j{k}"));
        }
        assert_eq!(model.body_name(row.bodies[0]), format!("w{r}/arm/link6"));
        let names: Vec<&str> = row
            .actuators
            .iter()
            .map(|a| model.actuators()[*a].name.as_str())
            .collect();
        assert_eq!(
            names,
            [format!("w{r}/arm/motor5"), format!("w{r}/arm/motor6")]
        );
    }

    let mut state = model.state().unwrap();
    let q: Vec<Real> = (0..7).map(|k| 0.3 * noise(k)).collect();
    let rows: Vec<Real> = q.iter().cycle().take(21).copied().collect();
    view.set_joint_q(&mut state, &rows).unwrap();
    let rates: Vec<Real> = (0..21).map(|i| 0.01 * i as Real).collect();
    view.set_joint_qd(&mut state, &rates).unwrap();
    assert_eq!(view.joint_q(&state).unwrap(), rows);
    assert_eq!(view.joint_qd(&state).unwrap(), rates);
    let j = model.joint_id("w1/arm/j3").unwrap();
    let dof = model.joint_dof_offset.host().unwrap()[j.index()] as usize;
    assert_eq!(state.joint_qd.host().unwrap()[dof], rates[7 + 3]);
    let stub = model.joint_id("w3/stub/j0").unwrap();
    let dof = model.joint_dof_offset.host().unwrap()[stub.index()] as usize;
    assert_eq!(state.joint_qd.host().unwrap()[dof], 0.0);
    assert!(view.set_joint_q(&mut state, &rows[1..]).is_err());

    eval_fk(&model, &mut state).unwrap();
    let hands = view.body_poses(&state).unwrap();
    for (r, hand) in hands.iter().enumerate() {
        let shift = hand.position - hands[0].position;
        assert!((shift - Vec3::X * 0.1 * r as Real).length() < 1e-12);
        assert!(hand.rotation.dot(hands[0].rotation).abs() > 1.0 - 1e-12);
    }
    assert_eq!(view.body_twists(&state).unwrap().len(), 3);

    let mut control = model.control();
    view.set_joint_force(&mut control, &rates).unwrap();
    assert_eq!(view.joint_force(&control).unwrap(), rates);
    view.set_joint_targets(&mut control, &rows, &rates).unwrap();
    assert_eq!(
        view.gather_dofs(control.joint_target_pos.host().unwrap())
            .unwrap(),
        rows
    );
    assert_eq!(
        view.gather_dofs(control.joint_target_vel.host().unwrap())
            .unwrap(),
        rates
    );
    let wrenches: Vec<SpatialVector> = (0..3)
        .map(|r| SpatialVector::new(Vec3::X * r as Real, Vec3::Z))
        .collect();
    view.set_body_wrenches(&mut control, &wrenches).unwrap();
    let hand = model.body_id("w2/arm/link6").unwrap();
    assert_eq!(
        control.body_external_f.host().unwrap()[hand.index()],
        wrenches[2]
    );

    let mut ctrl = vec![0.0; model.actuators().len()];
    view.scatter_ctrl(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut ctrl)
        .unwrap();
    let motor = |name: &str| {
        model
            .actuators()
            .iter()
            .position(|a| a.name == name)
            .unwrap()
    };
    assert_eq!(ctrl[motor("w0/arm/motor5")], 1.0);
    assert_eq!(ctrl[motor("w1/arm/motor6")], 4.0);
    assert_eq!(ctrl[motor("w2/arm/motor5")], 5.0);
    assert_eq!(
        view.gather_ctrl(&ctrl).unwrap(),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    let arms = || ArticulationView::new(&model, "*/arm/j*").unwrap();
    assert!(arms().with_bodies(&model, "w0/arm/link6").is_err());
    assert!(arms().with_actuators(&model, "w1/*").is_err());

    let mut b = ModelBuilder::new();
    let (_, left) = add_arm(&mut b, 0, "left/");
    let (_, right) = add_arm(&mut b, 0, "right/");
    for (k, coupling) in [
        vec![(left[0], 1.0), (right[0], -1.0)],
        vec![(right[1], 1.0), (left[1], -1.0)],
    ]
    .into_iter()
    .enumerate()
    {
        let tie = b
            .add_fixed_tendon(FixedTendon::new(&format!("tie{k}"), coupling, WorldId(0)))
            .unwrap();
        let motor = GeneralActuator::motor(&format!("tie{k}_motor"), Transmission::Tendon(tie));
        b.add_actuator(motor).unwrap();
    }
    let pair = b.build().unwrap();
    let view = ArticulationView::new(&pair, "*j0").unwrap();
    assert_eq!(view.count(), 2);
    assert!(view.with_actuators(&pair, "tie*").is_err());
}

#[test]
fn names_are_unique_and_glob_patterns_match_them() {
    assert!(glob_match("w*/arm/j?", "w12/arm/j3"));
    assert!(!glob_match("w*/arm/j?", "w12/arm/j31"));
    assert!(glob_match("a*b*c", "aXbYbZc"));
    assert!(!glob_match("a*b*c", "aXbY"));
    assert!(glob_match("*", "") && glob_match("", "") && !glob_match("", "x"));
    assert!(glob_match("?", "é") && !glob_match("?", "ab"));

    let mut b = ModelBuilder::new();
    let (one, two) = (
        b.add_body(BodyParams::new().with_mass(1.0)),
        b.add_body(BodyParams::new().with_mass(1.0)),
    );
    b.set_body_name(one, "old").unwrap();
    b.set_body_name(one, "base").unwrap();
    b.set_body_name(two, "old").unwrap();
    assert_eq!(b.build().unwrap().body_id("old"), Some(two));

    let mut b = ModelBuilder::new();
    let (one, two) = (
        b.add_body(BodyParams::new().with_mass(1.0)),
        b.add_body(BodyParams::new().with_mass(1.0)),
    );
    let j = b
        .add_joint_revolute(
            BodyId::NONE,
            one,
            Transform::IDENTITY,
            Transform::IDENTITY,
            Vec3::Z,
        )
        .unwrap();
    let k = b
        .add_joint_revolute(one, two, Transform::IDENTITY, Transform::IDENTITY, Vec3::X)
        .unwrap();
    b.set_body_name(one, "base").unwrap();
    b.set_body_name(one, "base").unwrap();
    assert!(b.set_body_name(two, "base").is_err());
    assert!(b.set_body_name(two, "").is_err());
    assert!(b.set_body_name(BodyId(7), "ghost").is_err());
    b.set_joint_name(j, "spare").unwrap();
    b.set_joint_name(j, "hinge").unwrap();
    b.set_joint_name(k, "spare").unwrap();
    assert!(b.set_joint_name(k, "hinge").is_err());
    let model = b.build().unwrap();
    assert_eq!(model.body_id("base"), Some(one));
    assert_eq!(model.body_name(two), "");
    assert_eq!(model.body_id(""), None);
    assert_eq!(model.joint_id("hinge"), Some(j));
    assert_eq!(model.joint_id("spare"), Some(k));
    assert_eq!(model.joint_name(j), "hinge");
    assert_eq!(model.bodies_matching("*"), [one]);

    let mut b = ModelBuilder::new();
    b.add_body(BodyParams::new().with_mass(1.0));
    b.set_joint_name(JointId(3), "ghost").unwrap();
    assert!(b.build().is_err());
}
