//! 100-arm pure-Rust vectorized RL example on GPU (with CPU fallback).
//!
//! Run:
//!   cargo run --release --manifest-path vendor/molla/Cargo.toml -p molla --example arm_100_rl

use std::time::Instant;

use molla::math::Real;
use molla::solvers::{ArmActionMode, ArmEnvConfig, VectorizedArmEnv};

fn proportional_policy(env: &VectorizedArmEnv, max_delta: Real) -> Vec<f32> {
    let obs = env.observe().unwrap();
    let od = env.obs_dim();
    let mut actions = Vec::with_capacity(env.num_envs() * 3);
    for w in 0..env.num_envs() {
        let b = w * od;
        actions.push(((obs[b + 20] as Real) / max_delta).clamp(-1.0, 1.0) as f32);
        actions.push(((obs[b + 21] as Real) / max_delta).clamp(-1.0, 1.0) as f32);
        actions.push(((obs[b + 22] as Real) / max_delta).clamp(-1.0, 1.0) as f32);
    }
    actions
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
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

    #[cfg(feature = "gpu")]
    let (mut env, backend_label) = match molla::compute::Engine::new_gpu() {
        Ok(engine) => {
            let name = engine
                .adapter_info()
                .map(|i| i.name.clone())
                .unwrap_or_else(|| "GPU".into());
            (VectorizedArmEnv::new_gpu(engine, cfg)?, format!("GPU ({name})"))
        }
        Err(_) => (VectorizedArmEnv::new_cpu(cfg)?, "CPU".into()),
    };
    #[cfg(not(feature = "gpu"))]
    let (mut env, backend_label) = (VectorizedArmEnv::new_cpu(cfg)?, "CPU".to_string());

    println!("molla 100-arm vectorized RL demo on {backend_label}");
    println!(
        "  envs = {}, obs_dim = {}, action_dim = {}, decimation = 4",
        env.num_envs(),
        env.obs_dim(),
        env.action_dim()
    );

    // Warm up one step before timing.
    let warmup = proportional_policy(&env, max_pos_delta);
    let first = env.step(&warmup)?;
    let init_mm = first.ee_err.iter().map(|&e| e as f64).sum::<f64>() * 1e3 / env.num_envs() as f64;
    println!("  step   1: mean EE error = {init_mm:.1} mm");

    let steps = 100;
    let t0 = Instant::now();
    for s in 1..=steps {
        let actions = proportional_policy(&env, max_pos_delta);
        let last = env.step(&actions)?;
        if s == 50 {
            let mask: Vec<bool> = (0..env.num_envs()).map(|w| w % 2 == 1).collect();
            let tr = Instant::now();
            env.reset_masked(&mask)?;
            println!(
                "  step  50: masked reset 50/100 odd arms in {:.3} ms (even arms untouched)",
                tr.elapsed().as_secs_f64() * 1e3
            );
        }
        if s % 25 == 0 {
            let even_mm = (0..env.num_envs())
                .filter(|w| w % 2 == 0)
                .map(|w| last.ee_err[w] as f64)
                .sum::<f64>()
                * 1e3
                / (env.num_envs() / 2) as f64;
            let odd_mm = (0..env.num_envs())
                .filter(|w| w % 2 == 1)
                .map(|w| last.ee_err[w] as f64)
                .sum::<f64>()
                * 1e3
                / (env.num_envs() / 2) as f64;
            println!("  step {s:>3}: even mean_err = {even_mm:>5.1} mm | odd mean_err = {odd_mm:>5.1} mm");
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let env_sps = (env.num_envs() * steps) as f64 / elapsed;
    println!(
        "\nthroughput: {:.0} env-steps/sec ({:.0} phys-steps/sec, {:.2} ms per 100-arm RL step)",
        env_sps,
        env_sps * 4.0,
        elapsed * 1e3 / steps as f64
    );
    Ok(())
}
