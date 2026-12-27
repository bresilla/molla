//! Targets of a world of `VectorizedArmEnv` beside other worlds.

use molla_math::Vec3;
use molla_solvers::{ArmEnvConfig, VectorizedArmEnv};

fn config(num_envs: usize, seed: u64) -> ArmEnvConfig {
    ArmEnvConfig {
        num_envs,
        seed,
        ..Default::default()
    }
}

/// Restart one world.
fn restart(env: &mut VectorizedArmEnv, world: usize) {
    let mask: Vec<bool> = (0..env.num_envs()).map(|w| w == world).collect();
    env.reset_masked(&mask).unwrap();
}

/// Targets of world 0 over nine episodes; with `busy` the last world restarts between them.
fn targets_of_the_first_world(mut env: VectorizedArmEnv, busy: bool) -> Vec<Vec3> {
    let last = env.num_envs() - 1;
    let mut targets = vec![env.goals()[0]];
    for _ in 0..8 {
        if busy {
            restart(&mut env, last);
        }
        restart(&mut env, 0);
        targets.push(env.goals()[0]);
    }
    targets
}

fn on_cpu(count: usize, seed: u64, busy: bool) -> Vec<Vec3> {
    let env = VectorizedArmEnv::new_cpu(config(count, seed)).unwrap();
    targets_of_the_first_world(env, busy)
}

#[test]
fn a_world_keeps_its_targets_beside_quiet_worlds() {
    let alone = on_cpu(1, 0, false);
    assert_eq!(alone, on_cpu(64, 0, false));
    assert_eq!(alone, on_cpu(10_000, 0, false));
}

#[test]
fn a_world_keeps_its_targets_when_a_neighbour_restarts() {
    let alone = on_cpu(1, 0, false);
    assert_eq!(alone, on_cpu(64, 0, true));
    assert_eq!(alone, on_cpu(10_000, 0, true));
}

#[test]
fn another_seed_gives_other_targets() {
    let (one, other) = (on_cpu(1, 0, false), on_cpu(1, 1, false));
    assert!(one.iter().zip(&other).all(|(a, b)| a != b));
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a real wgpu adapter"]
fn the_gpu_gives_the_targets_of_the_cpu() {
    use molla_compute::Engine;

    let engine = Engine::new_gpu().expect("GPU adapter");
    let mut cpu = VectorizedArmEnv::new_cpu(config(64, 7)).unwrap();
    let mut gpu = VectorizedArmEnv::new_gpu(engine, config(64, 7)).unwrap();
    for world in [0, 63, 0, 5] {
        assert_eq!(cpu.goals(), gpu.goals());
        restart(&mut cpu, world);
        restart(&mut gpu, world);
    }
    assert_eq!(cpu.goals(), gpu.goals());
}
