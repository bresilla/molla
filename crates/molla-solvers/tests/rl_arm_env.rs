//! Pure-Rust 100-arm vectorized RL environment tests and throughput benchmarks
//! (CPU + GPU) exercising armature, batched IK, RNEA gravity compensation, and
//! masked asynchronous episode resets.

use std::time::Instant;

use molla_math::Real;
use molla_solvers::{ArmActionMode, ArmEnvConfig, VectorizedArmEnv};

/// Proportional Cartesian reaching policy: moves each arm toward its goal.
fn proportional_cartesian_policy(env: &VectorizedArmEnv, max_delta: Real) -> Vec<f32> {
    let obs = env.observe().unwrap();
    let obs_dim = env.obs_dim();
    let mut actions = Vec::with_capacity(env.num_envs() * 3);
    for w in 0..env.num_envs() {
        let base = w * obs_dim;
        let dx = obs[base + 20] as Real;
        let dy = obs[base + 21] as Real;
        let dz = obs[base + 22] as Real;
        actions.push((dx / max_delta).clamp(-1.0, 1.0) as f32);
        actions.push((dy / max_delta).clamp(-1.0, 1.0) as f32);
        actions.push((dz / max_delta).clamp(-1.0, 1.0) as f32);
    }
    actions
}

#[test]
fn vectorized_100_arms_cpu_reaches_goals_and_masked_reset_preserves_peers() {
    let max_pos_delta = 0.06;
    let cfg = ArmEnvConfig {
        num_envs: 100,
        control_decimation: 4,
        action_mode: ArmActionMode::CartesianDeltaPose {
            max_pos_delta,
            max_rot_delta: 0.15,
            control_orientation: false,
        },
        ..Default::default()
    };
    let mut env = VectorizedArmEnv::new_cpu(cfg).unwrap();
    assert_eq!(env.obs_dim(), 23);
    assert_eq!(env.action_dim(), 3);

    // Measure initial mean distance across all 100 arms.
    let init_obs = env.observe().unwrap();
    let mean_dist = |obs: &[f32]| -> f64 {
        let od = env.obs_dim();
        let sum: f64 = (0..env.num_envs())
            .map(|w| {
                let b = w * od;
                let (dx, dy, dz) = (obs[b + 20] as f64, obs[b + 21] as f64, obs[b + 22] as f64);
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .sum();
        sum / env.num_envs() as f64
    };
    let d0 = mean_dist(&init_obs);

    let t0 = Instant::now();
    let steps = 100;
    let mut last = None;
    for _ in 0..steps {
        let actions = proportional_cartesian_policy(&env, max_pos_delta);
        last = Some(env.step(&actions).unwrap());
    }
    let elapsed = t0.elapsed();
    let out = last.unwrap();
    let d1: f64 = out.ee_err.iter().map(|&e| e as f64).sum::<f64>() / env.num_envs() as f64;
    let env_steps_per_sec = (env.num_envs() * steps) as f64 / elapsed.as_secs_f64();
    println!(
        "CPU 100-arm RL (Cartesian IK + RNEA grav comp + 4 substeps): \
         mean_err {:.1} mm -> {:.1} mm | {:.0} env-steps/sec ({:.2} ms/step)",
        d0 * 1e3,
        d1 * 1e3,
        env_steps_per_sec,
        elapsed.as_secs_f64() * 1e3 / steps as f64
    );
    assert!(
        d1 < 0.35 * d0,
        "100 arms should strongly converge toward goals: d0={d0:.4}, d1={d1:.4}"
    );

    // Asynchronous masked reset of odd environments must preserve even environments bit-for-bit.
    let q_before = env.state().joint_q.host().unwrap().to_vec();
    let goals_before = env.goals().to_vec();
    let mask: Vec<bool> = (0..100).map(|w| w % 2 == 1).collect();
    env.reset_masked(&mask).unwrap();
    let q_after = env.state().joint_q.host().unwrap();
    let goals_after = env.goals();
    for w in 0..100 {
        let base = w * 7;
        if w % 2 == 0 {
            assert_eq!(&q_after[base..base + 7], &q_before[base..base + 7]);
            assert_eq!(goals_after[w], goals_before[w]);
        } else {
            // Reset to home pose.
            assert!((q_after[base + 1] - (-0.45)).abs() < 1e-12);
            assert!((q_after[base + 3] - 1.05).abs() < 1e-12);
            assert_ne!(goals_after[w], goals_before[w]);
        }
    }
}

#[test]
fn vectorized_joint_position_auto_reset_cpu() {
    let cfg = ArmEnvConfig {
        num_envs: 16,
        max_episode_steps: 5,
        control_decimation: 2,
        action_mode: ArmActionMode::JointPosition { max_delta: 0.1 },
        ..Default::default()
    };
    let mut env = VectorizedArmEnv::new_cpu(cfg).unwrap();
    assert_eq!(env.action_dim(), 7);
    let actions = vec![0.25_f32; 16 * 7];
    let mut saw_done = false;
    for _ in 0..6 {
        let out = env.step_auto_reset(&actions).unwrap();
        assert_eq!(out.obs.len(), 16 * 23);
        assert!(out.obs.iter().all(|v| v.is_finite()));
        if out.dones.iter().any(|&d| d) {
            saw_done = true;
        }
    }
    assert!(
        saw_done,
        "episodes should truncate and auto-reset at max_episode_steps"
    );
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a real wgpu adapter"]
fn vectorized_100_arms_gpu_full_rl_loop_and_benchmark() {
    use molla_compute::Engine;

    let engine = Engine::new_gpu().expect("GPU adapter");
    let max_pos_delta = 0.06;
    let cfg = ArmEnvConfig {
        num_envs: 100,
        control_decimation: 4,
        action_mode: ArmActionMode::CartesianDeltaPose {
            max_pos_delta,
            max_rot_delta: 0.15,
            control_orientation: false,
        },
        ..Default::default()
    };
    let mut env = VectorizedArmEnv::new_gpu(engine, cfg).unwrap();

    let init_obs = env.observe().unwrap();
    let od = env.obs_dim();
    let d0: f64 = (0..100)
        .map(|w| {
            let b = w * od;
            let (dx, dy, dz) = (
                init_obs[b + 20] as f64,
                init_obs[b + 21] as f64,
                init_obs[b + 22] as f64,
            );
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .sum::<f64>()
        / 100.0;

    // Warm up one step before timing.
    let warmup_act = proportional_cartesian_policy(&env, max_pos_delta);
    let _ = env.step(&warmup_act).unwrap();

    let t0 = Instant::now();
    let steps = 100;
    let mut last = None;
    for _ in 0..steps {
        let actions = proportional_cartesian_policy(&env, max_pos_delta);
        last = Some(env.step(&actions).unwrap());
    }
    let elapsed = t0.elapsed();
    let out = last.unwrap();
    let d1: f64 = out.ee_err.iter().map(|&e| e as f64).sum::<f64>() / 100.0;
    let env_steps_per_sec = (100 * steps) as f64 / elapsed.as_secs_f64();
    let phys_steps_per_sec = env_steps_per_sec * 4.0;
    println!(
        "GPU 100-arm RL (Cartesian GPU IK + GPU RNEA grav comp + 4 GPU Featherstone substeps): \
         mean_err {:.1} mm -> {:.1} mm | {:.0} env-steps/sec ({:.0} phys-steps/sec, {:.2} ms/RL-step)",
        d0 * 1e3,
        d1 * 1e3,
        env_steps_per_sec,
        phys_steps_per_sec,
        elapsed.as_secs_f64() * 1e3 / steps as f64
    );
    assert!(
        d1 < 0.35 * d0,
        "100 GPU arms should converge toward goals: d0={d0:.4}, d1={d1:.4}"
    );

    // Verify asynchronous masked GPU reset preserves even worlds and resets odd worlds.
    let q_before = env.state().joint_q.host().unwrap().to_vec();
    let mask: Vec<bool> = (0..100).map(|w| w % 2 == 1).collect();
    env.reset_masked(&mask).unwrap();
    let q_after = env.state().joint_q.host().unwrap();
    for w in 0..100 {
        let base = w * 7;
        if w % 2 == 0 {
            for d in 0..7 {
                assert!(
                    (q_after[base + d] - q_before[base + d]).abs() < 1e-5,
                    "even world {w} dof {d} perturbed by masked GPU reset"
                );
            }
        } else {
            assert!((q_after[base + 1] - (-0.45)).abs() < 1e-4);
            assert!((q_after[base + 3] - 1.05).abs() < 1e-4);
        }
    }
}
