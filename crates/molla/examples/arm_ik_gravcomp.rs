//! 7-DOF robot arm example: per-joint armature, batched HJCD-LM IK, and RNEA
//! gravity compensation under full Featherstone dynamics.
//!
//! Run:
//!   cargo run --release --manifest-path vendor/molla/Cargo.toml -p molla --example arm_ik_gravcomp

use std::time::Instant;

use molla::core::{BodyId, WorldId};
use molla::math::{Mat3, Real, Transform, Vec3};
use molla::sim::{BodyParams, Contacts, ModelBuilder, eval_fk};
use molla::solvers::{
    ArmController, ArmPdConfig, BatchIkConfig, FeatherstoneSolver, IkTarget, Solver,
    gravity_compensation_torques,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lengths = [0.28, 0.30, 0.25, 0.25, 0.20, 0.16, 0.12];
    let axes = [Vec3::Z, Vec3::Y, Vec3::Z, Vec3::Y, Vec3::Z, Vec3::Y, Vec3::Z];

    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    b.begin_articulation();
    let mut parent = BodyId::NONE;
    for d in 0..7 {
        let len = lengths[d];
        let mass = 2.5 - 0.25 * d as Real;
        let body = b.add_body(
            BodyParams::new()
                .with_world(WorldId(0))
                .with_mass(mass)
                .with_com(Vec3::new(0.5 * len, 0.0, 0.0))
                .with_inertia(Mat3::from_diagonal(Vec3::splat(0.02 * mass))),
        );
        let x_p = if d == 0 {
            Transform::from_translation(Vec3::new(0.0, 0.0, 0.5))
        } else {
            Transform::from_translation(Vec3::new(lengths[d - 1], 0.0, 0.0))
        };
        let j = b.add_joint_revolute(parent, body, x_p, Transform::IDENTITY, axes[d])?;
        b.set_joint_limits(j, &[-2.8], &[2.8])?;
        b.set_joint_armature(j, &[0.08])?;
        parent = body;
    }
    let ee_body = parent;
    let model = b.build()?;

    println!("=== 1. Gravity Compensation Comparison (horizontal arm, kp=15, kd=4) ===");
    for grav_comp in [false, true] {
        let mut s0 = model.state()?;
        let mut s1 = model.state()?;
        eval_fk(&model, &mut s0)?;
        let mut pd = ArmPdConfig::uniform(7, 15.0, 4.0, 200.0);
        pd.gravity_compensation = grav_comp;
        let ctrl_arm = ArmController::new_cpu(
            &model,
            vec![0],
            ee_body,
            BatchIkConfig::realtime_rl(),
            pd,
        )?;
        let mut control = model.control();
        ctrl_arm.configure_drives(&mut control)?;
        ctrl_arm.set_joint_targets(&[0.0; 7], &mut control)?;

        let tau_g = gravity_compensation_torques(&model, &s0, 0)?;
        let mut solver = FeatherstoneSolver::new_cpu().with_stable_motor_feedback(true);
        let contacts = Contacts::with_capacity(0);
        for _ in 0..120 {
            ctrl_arm.apply_feedforward_cpu(&model, &s0, &mut control)?;
            solver.step(&model, &s0, &control, &contacts, 1.0 / 240.0, &mut s1)?;
            std::mem::swap(&mut s0, &mut s1);
        }
        let max_sag = s0
            .joint_q
            .host()?
            .iter()
            .map(|q| q.abs())
            .fold(0.0_f64, Real::max);
        println!(
            "  gravity_comp={grav_comp:<5} | max_sag = {:>7.3} deg | shoulder tau_g = {:.2} N*m",
            max_sag.to_degrees(),
            tau_g[1]
        );
    }

    println!("\n=== 2. 6-DOF Cartesian Pose Tracking under Gravity ===");
    let mut s0 = model.state()?;
    let mut s1 = model.state()?;
    s0.joint_q
        .host_mut()?
        .copy_from_slice(&[0.0, -0.45, 0.0, 1.05, 0.0, 0.55, 0.0]);
    eval_fk(&model, &mut s0)?;

    let pd = ArmPdConfig::uniform(7, 250.0, 35.0, 300.0);
    let mut ctrl_arm = ArmController::new_cpu(
        &model,
        vec![0],
        ee_body,
        BatchIkConfig::global_multi_seed(8),
        pd,
    )?;
    let mut control = model.control();
    ctrl_arm.configure_drives(&mut control)?;

    let waypoints = [
        [0.45, -0.55, 0.30, 0.90, -0.40, 0.50, 0.25],
        [-0.50, -0.35, -0.25, 1.25, 0.35, 0.30, -0.40],
        [0.15, -0.70, 0.10, 0.65, -0.15, 0.85, 0.10],
    ];
    let mut solver = FeatherstoneSolver::new_cpu().with_stable_motor_feedback(true);
    let contacts = Contacts::with_capacity(0);

    for (idx, q_goal) in waypoints.iter().enumerate() {
        let goal = ctrl_arm.chain().fk(Transform::IDENTITY, Vec3::ZERO, q_goal);
        let t0 = Instant::now();
        let res = ctrl_arm.set_cartesian_targets(
            &s0,
            &[IkTarget::pose(goal.position, goal.rotation)],
            &mut control,
        )?;
        let ik_us = t0.elapsed().as_secs_f64() * 1e6;

        for _ in 0..480 {
            ctrl_arm.apply_feedforward_cpu(&model, &s0, &mut control)?;
            solver.step(&model, &s0, &control, &contacts, 1.0 / 240.0, &mut s1)?;
            std::mem::swap(&mut s0, &mut s1);
        }
        let ee = s0.body_q.host()?[ee_body.0 as usize];
        let pos_mm = (ee.position - goal.position).length() * 1e3;
        let rot_deg = (2.0 * ee.rotation.dot(goal.rotation).abs().clamp(0.0, 1.0).acos()).to_degrees();
        println!(
            "  waypoint {}: IK {:>6.1} us ({} iters) | settled pos_err = {:.2} mm, rot_err = {:.3} deg",
            idx + 1,
            ik_us,
            res[0].iters,
            pos_mm,
            rot_deg
        );
    }

    Ok(())
}
