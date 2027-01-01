//! Batched HJCD-LM IK accuracy and 100 / 1,000-arm RL throughput tests (CPU + GPU).

use molla_core::BodyId;
use molla_math::{Mat3, Quat, Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, ModelBuilder, eval_fk};
use molla_solvers::{
    BatchIkConfig, BatchIkSolver, IkObjective, IkSolver, IkSphereObstacle, IkTarget, halton_seeds,
};

fn build_franka_7dof() -> (molla_sim::Model, usize, [Real; 7], [Real; 7]) {
    let mut b = ModelBuilder::new();
    let inertia = Mat3::from_diagonal(Vec3::splat(0.01));
    b.begin_articulation();
    let axes = [
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
    ];
    let link_lens = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.107];
    let lo = [
        -2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973,
    ];
    let hi = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973];
    let mut prev = BodyId::NONE;
    let mut ee_body = 0usize;
    for i in 0..7 {
        let body = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: Vec3::ZERO,
            inertia,
        }));
        ee_body = body.index();
        let x_p = if i == 0 {
            Transform::IDENTITY
        } else {
            Transform::from_translation(Vec3::new(0.0, 0.0, link_lens[i - 1]))
        };
        let jid = b
            .add_joint_revolute(prev, body, x_p, Transform::IDENTITY, axes[i])
            .unwrap();
        b.set_joint_limits(jid, &[lo[i]], &[hi[i]]).unwrap();
        prev = body;
    }
    (b.build().unwrap(), ee_body, lo, hi)
}

fn fk_pose(model: &molla_sim::Model, ee_body: usize, q: &[Real]) -> (Vec3, Quat) {
    let mut st = model.state().unwrap();
    {
        let dst = st.joint_q.host_mut().unwrap();
        for (i, &v) in q.iter().enumerate() {
            dst[i] = v;
        }
    }
    eval_fk(model, &mut st).unwrap();
    let t = st.body_q.host().unwrap()[ee_body];
    (t.position, t.rotation)
}

fn quat_angle_rad(a: Quat, b: Quat) -> Real {
    let dot = a.normalize().dot(b.normalize()).abs().clamp(0.0, 1.0);
    2.0 * dot.acos()
}

#[test]
fn ik_6dof_pose_cpu_reaches_position_and_orientation() {
    let (model, ee_body, _lo, _hi) = build_franka_7dof();
    let q_gt = [0.45, 0.55, -0.35, -1.65, 0.4, 1.45, -0.5];
    let (target_pos, target_rot) = fk_pose(&model, ee_body, &q_gt);

    // Test both IkSolver::Pose and BatchIkSolver.
    let q_init = [0.2, 0.25, -0.1, -1.2, 0.1, 1.1, -0.2];
    let mut state = model.state().unwrap();
    let solver = IkSolver::new(vec![IkObjective::Pose {
        body: ee_body,
        point_local: Vec3::ZERO,
        target_pos,
        target_rot,
        pos_weight: 1.0,
        rot_weight: 0.5,
    }]);
    let res = solver.solve(&model, &mut state, &q_init).unwrap();
    let (p_ach, r_ach) = fk_pose(&model, ee_body, &res.q);
    let pos_err = (p_ach - target_pos).length();
    let rot_err = quat_angle_rad(r_ach, target_rot);
    assert!(pos_err < 1.0e-3, "IkSolver::Pose pos_err={pos_err:.6} m");
    assert!(rot_err < 5.0e-3, "IkSolver::Pose rot_err={rot_err:.6} rad");

    let mut batch = BatchIkSolver::new(&model, 0, ee_body)
        .unwrap()
        .with_config(BatchIkConfig::default());
    let target = IkTarget::pose(target_pos, target_rot);
    let bres = batch.solve_batch(&[target], &[q_init]).unwrap();
    let (bp, br) = fk_pose(&model, ee_body, &bres[0].q);
    let b_pos_err = (bp - target_pos).length();
    let b_rot_err = quat_angle_rad(br, target_rot);
    assert!(b_pos_err < 5.0e-4, "BatchIkSolver pos_err={b_pos_err:.6} m");
    assert!(
        b_rot_err < 5.0e-3,
        "BatchIkSolver rot_err={b_rot_err:.6} rad"
    );
}

#[test]
fn ik_batch_joint_limits_and_sphere_avoid_cpu() {
    let (model, ee_body, lo, hi) = build_franka_7dof();
    let q_gt = [0.6, 0.5, -0.4, -1.8, 0.3, 1.5, 0.2];
    let (target_pos, target_rot) = fk_pose(&model, ee_body, &q_gt);

    let batch = BatchIkSolver::new(&model, 0, ee_body)
        .unwrap()
        .with_config(BatchIkConfig::global_multi_seed(8));
    let target = IkTarget::pose(target_pos, target_rot).with_spheres(vec![IkSphereObstacle {
        link_index: 6,
        point_local: Vec3::ZERO,
        center: target_pos + Vec3::new(0.02, 0.0, 0.0),
        radius: 0.05,
        margin: 0.02,
    }]);
    let res = batch.solve_batch_cpu(&[target], &[[0.0; 7]]).unwrap();
    let q = &res[0].q;
    for i in 0..7 {
        assert!(
            q[i] >= lo[i] - 1.0e-6 && q[i] <= hi[i] + 1.0e-6,
            "joint {i} violated hard limit: {} not in [{}, {}]",
            q[i],
            lo[i],
            hi[i]
        );
    }
    let (p, _) = fk_pose(&model, ee_body, q);
    let dist = (p - (target_pos + Vec3::new(0.02, 0.0, 0.0))).length();
    assert!(
        dist > 0.06,
        "EE stayed inside obstacle sphere: dist={dist:.4} m"
    );
}

#[test]
fn ik_batch_100_arms_rl_tracking_cpu() {
    let (model, ee_body, lo, hi) = build_franka_7dof();
    let n_arms = 100usize;
    let q_samples = halton_seeds(&lo, &hi, n_arms, 11);

    let mut targets = Vec::with_capacity(n_arms);
    let mut q0s = Vec::with_capacity(n_arms);
    for (i, q_gt) in q_samples.iter().enumerate() {
        // Place each arm at a distinct world base pose on a 10x10 RL grid.
        let base_pose = Transform::from_translation(Vec3::new(
            (i % 10) as Real * 2.0,
            0.0,
            (i / 10) as Real * 2.0,
        ));
        let (p_loc, r_loc) = fk_pose(&model, ee_body, q_gt);
        let target_pos = base_pose.position + base_pose.rotation * p_loc;
        let target_rot = base_pose.rotation * r_loc;
        targets.push(IkTarget::pose(target_pos, target_rot).with_base_pose(base_pose));

        // Warm-start from previous RL step (~0.08 rad away per joint).
        let mut q0 = vec![0.0; 7];
        for j in 0..7 {
            let delta = if (i + j) % 2 == 0 { 0.06 } else { -0.06 };
            q0[j] = (q_gt[j] + delta).clamp(lo[j], hi[j]);
        }
        q0s.push(q0);
    }

    let solver = BatchIkSolver::new(&model, 0, ee_body)
        .unwrap()
        .with_config(BatchIkConfig::realtime_rl());

    // Warmup + timed solve of 100 parallel 6-DOF arms.
    let _ = solver.solve_batch_cpu(&targets, &q0s).unwrap();
    let t0 = std::time::Instant::now();
    let results = solver.solve_batch_cpu(&targets, &q0s).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1.0e3;

    let mut solved = 0usize;
    let mut max_pos_err = 0.0_f64;
    let mut max_rot_err = 0.0_f64;
    for (i, res) in results.iter().enumerate() {
        let (p_loc, r_loc) = fk_pose(&model, ee_body, &res.q);
        let bp = targets[i].base_pose;
        let p = bp.position + bp.rotation * p_loc;
        let r = bp.rotation * r_loc;
        let pe = (p - targets[i].target_pos).length();
        let re = quat_angle_rad(r, targets[i].target_rot.unwrap());
        max_pos_err = max_pos_err.max(pe);
        max_rot_err = max_rot_err.max(re);
        if pe < 2.0e-3 && re < 1.5e-2 {
            solved += 1;
        }
    }
    eprintln!(
        "CPU 100-arm 6-DOF RL IK: {solved}/{n_arms} solved, max_pos={:.3} mm, max_rot={:.3} deg, took {ms:.3} ms ({:.0} Hz)",
        max_pos_err * 1000.0,
        max_rot_err.to_degrees(),
        1000.0 / ms.max(1e-6),
    );
    assert!(
        solved >= 99,
        "expected >= 99/100 solved on CPU RL batch, got {solved}/{n_arms}"
    );
}

#[test]
fn ik_hjcd_halton_cold_start_global_solve_rate_cpu() {
    let (model, ee_body, lo, hi) = build_franka_7dof();
    let n_targets = 40usize;
    let q_gts = halton_seeds(&lo, &hi, n_targets, 100);
    let q_zero = vec![[0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0]; n_targets];
    let targets: Vec<IkTarget> = q_gts
        .iter()
        .map(|q| {
            let (p, r) = fk_pose(&model, ee_body, q);
            IkTarget::pose(p, r)
        })
        .collect();

    let solver = BatchIkSolver::new(&model, 0, ee_body)
        .unwrap()
        .with_config(BatchIkConfig::global_multi_seed(16));
    let t0 = std::time::Instant::now();
    let results = solver.solve_batch_cpu(&targets, &q_zero).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1.0e3;

    let mut solved = 0usize;
    for (i, res) in results.iter().enumerate() {
        let (p, r) = fk_pose(&model, ee_body, &res.q);
        let pe = (p - targets[i].target_pos).length();
        let re = quat_angle_rad(r, targets[i].target_rot.unwrap());
        if pe < 2.0e-3 && re < 2.0e-2 {
            solved += 1;
        }
    }
    eprintln!(
        "CPU 40-target cold-start 6-DOF HJCD-LM (16 seeds): {solved}/{n_targets} solved in {ms:.2} ms"
    );
    assert!(
        solved >= 38,
        "expected >= 38/40 cold-start solves, got {solved}/{n_targets}"
    );
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_ik_batch_100_and_1000_arms_rl_benchmark() {
    let engine = molla_compute::Engine::new_gpu().expect("GPU adapter required");
    let (model, ee_body, lo, hi) = build_franka_7dof();

    // 1) 100-arm RL warm-start tracking (6-DOF SE(3) pose).
    for &n_arms in &[100usize, 1000usize] {
        let q_samples = halton_seeds(&lo, &hi, n_arms, 7);
        let mut targets = Vec::with_capacity(n_arms);
        let mut q0s = Vec::with_capacity(n_arms);
        for (i, q_gt) in q_samples.iter().enumerate() {
            let base_pose = Transform::from_translation(Vec3::new(
                (i % 32) as Real * 2.0,
                0.0,
                (i / 32) as Real * 2.0,
            ));
            let (p_loc, r_loc) = fk_pose(&model, ee_body, q_gt);
            targets.push(
                IkTarget::pose(
                    base_pose.position + base_pose.rotation * p_loc,
                    base_pose.rotation * r_loc,
                )
                .with_base_pose(base_pose),
            );
            let mut q0 = vec![0.0; 7];
            for j in 0..7 {
                let delta = if (i + j) % 2 == 0 { 0.06 } else { -0.06 };
                q0[j] = (q_gt[j] + delta).clamp(lo[j], hi[j]);
            }
            q0s.push(q0);
        }

        let mut solver = BatchIkSolver::new_gpu(&engine, &model, 0, ee_body)
            .unwrap()
            .with_config(BatchIkConfig::realtime_rl());

        // Warmup pipeline + buffer allocation.
        let _ = solver.solve_batch_gpu(&targets, &q0s).unwrap();

        let runs = 20usize;
        let t0 = std::time::Instant::now();
        let mut last = Vec::new();
        for _ in 0..runs {
            last = solver.solve_batch_gpu(&targets, &q0s).unwrap();
        }
        let avg_ms = (t0.elapsed().as_secs_f64() * 1.0e3) / runs as f64;

        let mut solved = 0usize;
        let mut max_pos_err = 0.0_f64;
        let mut max_rot_err = 0.0_f64;
        for (i, res) in last.iter().enumerate() {
            let (p_loc, r_loc) = fk_pose(&model, ee_body, &res.q);
            let bp = targets[i].base_pose;
            let pe = ((bp.position + bp.rotation * p_loc) - targets[i].target_pos).length();
            let re = quat_angle_rad(bp.rotation * r_loc, targets[i].target_rot.unwrap());
            max_pos_err = max_pos_err.max(pe);
            max_rot_err = max_rot_err.max(re);
            if pe < 2.0e-3 && re < 1.5e-2 {
                solved += 1;
            }
        }
        eprintln!(
            "GPU {n_arms}-arm 6-DOF RL IK (warm-start): {solved}/{n_arms} solved, max_pos={:.3} mm, max_rot={:.3} deg, avg={avg_ms:.3} ms ({:.0} Hz)",
            max_pos_err * 1000.0,
            max_rot_err.to_degrees(),
            1000.0 / avg_ms.max(1e-6),
        );
        assert!(
            solved * 100 >= n_arms * 99,
            "expected >= 99% solved for {n_arms} GPU RL arms, got {solved}/{n_arms}"
        );
    }

    // 2) 100-arm cold-start global 6-DOF IK with 16 Halton seeds per arm (1,600 concurrent threads).
    let n_global = 100usize;
    let q_gts = halton_seeds(&lo, &hi, n_global, 500);
    let q_zero = vec![[0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0]; n_global];
    let targets: Vec<IkTarget> = q_gts
        .iter()
        .map(|q| {
            let (p, r) = fk_pose(&model, ee_body, q);
            IkTarget::pose(p, r)
        })
        .collect();
    let mut global_solver = BatchIkSolver::new_gpu(&engine, &model, 0, ee_body)
        .unwrap()
        .with_config(BatchIkConfig::global_multi_seed(16));
    let _ = global_solver.solve_batch_gpu(&targets, &q_zero).unwrap();
    let t0 = std::time::Instant::now();
    let res_global = global_solver.solve_batch_gpu(&targets, &q_zero).unwrap();
    let global_ms = t0.elapsed().as_secs_f64() * 1.0e3;
    let mut solved_global = 0usize;
    for (i, res) in res_global.iter().enumerate() {
        let (p, r) = fk_pose(&model, ee_body, &res.q);
        let pe = (p - targets[i].target_pos).length();
        let re = quat_angle_rad(r, targets[i].target_rot.unwrap());
        if pe < 2.0e-3 && re < 2.0e-2 {
            solved_global += 1;
        }
    }
    eprintln!(
        "GPU 100-arm cold-start 6-DOF HJCD-LM (16 Halton seeds = 1,600 threads): {solved_global}/{n_global} solved in {global_ms:.3} ms ({:.0} Hz)",
        1000.0 / global_ms.max(1e-6),
    );
    assert!(
        solved_global >= 96,
        "expected >= 96/100 cold-start GPU solves, got {solved_global}/{n_global}"
    );
}
