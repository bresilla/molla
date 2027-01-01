//! Tests for RNEA gravity compensation and Cartesian ArmController (CPU + GPU).

#![cfg_attr(not(feature = "gpu"), allow(unused_imports))]

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, eval_fk};
use molla_solvers::{
    ArmController, ArmPdConfig, BatchIkConfig, FeatherstoneSolver, IkTarget, Solver,
    gravity_compensation_torques,
};

fn build_arms(n_worlds: usize) -> (Model, Vec<BodyId>) {
    let mut b = ModelBuilder::new();
    let lengths = [0.28, 0.30, 0.25, 0.25, 0.20, 0.16, 0.12];
    let axes = [
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
    ];
    let mut ee_bodies = Vec::with_capacity(n_worlds);
    for w in 0..n_worlds {
        b.set_world_gravity(WorldId(w as u32), Vec3::new(0.0, 0.0, -9.81));
        b.begin_articulation();
        let mut parent = BodyId::NONE;
        for d in 0..7 {
            let len = lengths[d];
            let mass = 2.5 - 0.25 * (d as Real);
            let body = b.add_body(
                BodyParams::new()
                    .with_world(WorldId(w as u32))
                    .with_mass(mass)
                    .with_com(Vec3::new(0.5 * len, 0.0, 0.0))
                    .with_inertia(Mat3::from_diagonal(Vec3::splat(0.02 * mass))),
            );
            let x_p = if d == 0 {
                Transform::from_translation(Vec3::new(0.0, 0.0, 0.5))
            } else {
                Transform::from_translation(Vec3::new(lengths[d - 1], 0.0, 0.0))
            };
            let j = b
                .add_joint_revolute(parent, body, x_p, Transform::IDENTITY, axes[d])
                .unwrap();
            b.set_joint_limits(j, &[-2.8], &[2.8]).unwrap();
            b.set_joint_armature(j, &[0.08]).unwrap();
            parent = body;
        }
        ee_bodies.push(parent);
    }
    (b.build().unwrap(), ee_bodies)
}

#[test]
fn gravity_compensation_eliminates_horizontal_arm_sag_cpu() {
    let (model, ee_bodies) = build_arms(1);

    let run = |grav_comp: bool| -> Real {
        let mut s0 = model.state().unwrap();
        let mut s1 = model.state().unwrap();
        eval_fk(&model, &mut s0).unwrap();

        let mut pd = ArmPdConfig::uniform(7, 15.0, 4.0, 200.0);
        pd.gravity_compensation = grav_comp;
        let ctrl_arm = ArmController::new_cpu(
            &model,
            vec![0],
            ee_bodies[0],
            BatchIkConfig::realtime_rl(),
            pd,
        )
        .unwrap();
        let mut control = model.control();
        ctrl_arm.configure_drives(&mut control).unwrap();
        ctrl_arm.set_joint_targets(&[0.0; 7], &mut control).unwrap();

        let mut solver = FeatherstoneSolver::new_cpu();
        let contacts = Contacts::with_capacity(0);
        for _ in 0..120 {
            ctrl_arm
                .apply_feedforward_cpu(&model, &s0, &mut control)
                .unwrap();
            solver
                .step(&model, &s0, &control, &contacts, 1.0 / 240.0, &mut s1)
                .unwrap();
            std::mem::swap(&mut s0, &mut s1);
        }
        s0.joint_q
            .host()
            .unwrap()
            .iter()
            .map(|q| q.abs())
            .fold(0.0_f64, Real::max)
    };

    let sag_without = run(false);
    let sag_with = run(true);
    assert!(
        sag_without > 0.15,
        "uncompensated horizontal arm should sag substantially, got {sag_without}"
    );
    assert!(
        sag_with < 1.0e-3,
        "gravity-compensated arm should hold horizontal pose, got max_err={sag_with}"
    );
}

#[test]
fn stable_motor_feedback_does_not_double_count_gravity_feedforward() {
    let (model, ee_bodies) = build_arms(1);
    let mut s0 = model.state().unwrap();
    let mut s1 = model.state().unwrap();
    eval_fk(&model, &mut s0).unwrap();

    let pd = ArmPdConfig::uniform(7, 15.0, 4.0, 200.0);
    let ctrl_arm = ArmController::new_cpu(
        &model,
        vec![0],
        ee_bodies[0],
        BatchIkConfig::realtime_rl(),
        pd,
    )
    .unwrap();
    let mut control = model.control();
    ctrl_arm.configure_drives(&mut control).unwrap();
    ctrl_arm.set_joint_targets(&[0.0; 7], &mut control).unwrap();

    let mut solver = FeatherstoneSolver::new_cpu().with_stable_motor_feedback(true);
    let contacts = Contacts::with_capacity(0);
    for _ in 0..120 {
        ctrl_arm
            .apply_feedforward_cpu(&model, &s0, &mut control)
            .unwrap();
        solver
            .step(&model, &s0, &control, &contacts, 1.0 / 240.0, &mut s1)
            .unwrap();
        std::mem::swap(&mut s0, &mut s1);
    }
    let max_err = s0
        .joint_q
        .host()
        .unwrap()
        .iter()
        .map(|q| q.abs())
        .fold(0.0_f64, Real::max);
    assert!(
        max_err < 1.0e-3,
        "stable_motor_feedback with RNEA feedforward should not drift, got max_err={max_err}"
    );
}

#[test]
fn arm_controller_tracks_cartesian_pose_waypoints_under_gravity_cpu() {
    let (model, ee_bodies) = build_arms(1);
    let mut s0 = model.state().unwrap();
    let mut s1 = model.state().unwrap();
    let q_init = [0.1, -0.3, 0.2, 0.5, -0.2, 0.3, 0.0];
    s0.joint_q.host_mut().unwrap().copy_from_slice(&q_init);
    eval_fk(&model, &mut s0).unwrap();

    let pd = ArmPdConfig::uniform(7, 250.0, 35.0, 300.0);
    let mut ctrl_arm = ArmController::new_cpu(
        &model,
        vec![0],
        ee_bodies[0],
        BatchIkConfig::global_multi_seed(8),
        pd,
    )
    .unwrap();
    let mut control = model.control();
    ctrl_arm.configure_drives(&mut control).unwrap();

    // Reachable target computed via compiled chain FK at a distinct joint pose.
    let q_goal = [0.55, -0.65, 0.35, 0.95, -0.45, 0.50, 0.30];
    let ee_goal = ctrl_arm
        .chain()
        .fk(Transform::IDENTITY, Vec3::ZERO, &q_goal);
    let target = IkTarget::pose(ee_goal.position, ee_goal.rotation);

    let ik_res = ctrl_arm
        .set_cartesian_targets(&s0, &[target], &mut control)
        .unwrap();
    assert!(
        ik_res[0].converged && ik_res[0].residual < 5.0e-3,
        "IK should converge tightly: converged={} residual={}",
        ik_res[0].converged,
        ik_res[0].residual
    );

    let mut solver = FeatherstoneSolver::new_cpu();
    let contacts = Contacts::with_capacity(0);
    for _ in 0..720 {
        ctrl_arm
            .apply_feedforward_cpu(&model, &s0, &mut control)
            .unwrap();
        solver
            .step(&model, &s0, &control, &contacts, 1.0 / 240.0, &mut s1)
            .unwrap();
        std::mem::swap(&mut s0, &mut s1);
    }

    let ee_final = s0.body_q.host().unwrap()[ee_bodies[0].0 as usize];
    let pos_err = (ee_final.position - ee_goal.position).length();
    let dot = ee_final
        .rotation
        .dot(ee_goal.rotation)
        .abs()
        .clamp(0.0, 1.0);
    let rot_err = 2.0 * dot.acos();
    println!(
        "Cartesian tracking settled: pos_err={:.3} mm, rot_err={:.4} rad",
        pos_err * 1e3,
        rot_err
    );
    assert!(
        pos_err < 3.0e-3,
        "dynamic arm should settle within 3 mm of Cartesian goal, got {:.2} mm",
        pos_err * 1e3
    );
    assert!(
        rot_err < 0.02,
        "dynamic arm should settle within 0.02 rad of orientation goal, got {rot_err:.4} rad"
    );
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_gravity_comp_and_arm_controller_16_arms() {
    use molla_compute::Engine;
    use molla_kernels::{FeatherstoneExecution, FeatherstoneRounding};

    let engine = Engine::new_gpu().expect("GPU adapter");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();

    let n_arms = 16usize;
    let (mut model, ee_bodies) = build_arms(n_arms);
    model.upload_to_device(&device, &queue).unwrap();

    let mut s0 = model.state().unwrap();
    let mut s1 = model.state().unwrap();
    eval_fk(&model, &mut s0).unwrap();
    s0.upload_to_device(&device, &queue).unwrap();
    s1.upload_to_device(&device, &queue).unwrap();

    // Verify zero-readback GPU gravity comp matches CPU static G(q) at rest.
    let tau_cpu0 = gravity_compensation_torques(&model, &s0, 0).unwrap();
    let mut pd = ArmPdConfig::uniform(7, 20.0, 6.0, 200.0);
    pd.gravity_compensation = true;
    let arts: Vec<usize> = (0..n_arms).collect();
    let ctrl_arm = ArmController::new_gpu(
        &engine,
        &model,
        arts,
        ee_bodies[0],
        BatchIkConfig::realtime_rl(),
        pd,
    )
    .unwrap();

    let mut control = model.control();
    ctrl_arm.configure_drives(&mut control).unwrap();
    ctrl_arm
        .set_joint_targets(&vec![0.0; n_arms * 7], &mut control)
        .unwrap();
    control.upload_to_device(&device, &queue).unwrap();

    ctrl_arm
        .apply_feedforward_gpu(&engine, &model, &s0, &control)
        .unwrap();
    control.joint_force.download(&device, &queue).unwrap();
    let tau_gpu = control.joint_force.host().unwrap();
    for d in 0..7 {
        assert!(
            (tau_gpu[d] - tau_cpu0[d]).abs() < 1.0e-3,
            "dof {d}: gpu={} cpu={}",
            tau_gpu[d],
            tau_cpu0[d]
        );
    }

    // Step 16 horizontal arms under gravity on GPU with zero-readback RNEA feedforward.
    let mut solver = FeatherstoneSolver::new_gpu_with_options(
        &engine,
        &model,
        FeatherstoneRounding::Storage,
        FeatherstoneExecution::FlatScratch,
    )
    .unwrap();
    let contacts = Contacts::with_capacity(0);
    for _ in 0..120 {
        ctrl_arm
            .apply_feedforward_gpu(&engine, &model, &s0, &control)
            .unwrap();
        solver
            .step(&model, &s0, &control, &contacts, 1.0 / 240.0, &mut s1)
            .unwrap();
        std::mem::swap(&mut s0, &mut s1);
    }

    s0.joint_q.download(&device, &queue).unwrap();
    let max_sag = s0
        .joint_q
        .host()
        .unwrap()
        .iter()
        .map(|q| q.abs())
        .fold(0.0_f64, Real::max);
    assert!(
        max_sag < 2.0e-3,
        "16 GPU arms with zero-readback RNEA gravity comp should not sag, got max_sag={max_sag}"
    );
    let _ = Quat::IDENTITY;
}
