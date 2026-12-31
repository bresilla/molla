//! Card memory of engines that are built, stepped and dropped one after another.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_solvers::{ArmActionMode, ArmEnvConfig, VectorizedArmEnv};

const ARMS: usize = 16;

/// Card memory of this process (MB) as the driver counts it.
fn card_memory() -> f64 {
    let table = std::process::Command::new("nvidia-smi").output().unwrap();
    let table = String::from_utf8_lossy(&table.stdout).into_owned();
    let pid = std::process::id().to_string();
    let rows = table.lines().filter_map(|line| {
        let words: Vec<&str> = line.split_whitespace().collect();
        let size = words.iter().find_map(|w| w.strip_suffix("MiB"))?;
        words
            .contains(&pid.as_str())
            .then(|| size.parse::<f64>().ok())?
    });
    rows.sum()
}

#[test]
#[ignore = "needs an NVIDIA card; run it alone under the GPU lock"]
fn dropped_engines_give_their_memory_back() {
    for with_compiler_cache in [false, true] {
        for _ in 0..2 {
            let mut engine = Engine::new_gpu().unwrap();
            if with_compiler_cache {
                // SAFETY: an empty cache carries no bytes.
                assert!(unsafe { engine.load_pipeline_cache(None) }.unwrap());
            }
            let config = ArmEnvConfig {
                num_envs: ARMS,
                action_mode: ArmActionMode::JointPosition { max_delta: 0.1 },
                ..Default::default()
            };
            let mut env = VectorizedArmEnv::new_gpu(engine, config).unwrap();
            env.step(&vec![0.2; ARMS * env.action_dim()]).unwrap();
            let full = card_memory();
            drop(env);
            let left = card_memory();
            println!("compiler cache {with_compiler_cache}: {full} MB, {left} MB after the drop");
            assert!(full > 0.0, "no reading from nvidia-smi");
            assert!(left < 0.1 * full, "{left} of {full} MB left");
        }
    }
}
