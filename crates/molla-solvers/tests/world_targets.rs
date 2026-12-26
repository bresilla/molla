//! Targets of a world of `VectorizedArmEnv` beside other worlds.

use molla_solvers::{ArmEnvConfig, VectorizedArmEnv};

fn worlds(count: usize) -> VectorizedArmEnv {
    VectorizedArmEnv::new_cpu(ArmEnvConfig {
        num_envs: count,
        ..Default::default()
    })
    .unwrap()
}

/// Restart one world.
fn restart(env: &mut VectorizedArmEnv, world: usize) {
    let mask: Vec<bool> = (0..env.num_envs()).map(|w| w == world).collect();
    env.reset_masked(&mask).unwrap();
}

/// Bits of the first three targets of world 0, and of the first target of the last world.
const RECORDED: [(usize, [[u64; 3]; 4]); 3] = [
    (
        1,
        [
            [0x3ff27fadddbcf008, 0x3fd8bafc7cab5a84, 0x3feac0a71f2876e9],
            [0x3fee8f82eace9063, 0xbfb0a7ba835aea5a, 0xbf5778825ba14080],
            [0x3ff2ad750cd964aa, 0x3fe5c6875428cabf, 0x3fe16abdeee10255],
            [0x3ff27fadddbcf008, 0x3fd8bafc7cab5a84, 0x3feac0a71f2876e9],
        ],
    ),
    (
        3,
        [
            [0x3fee8f82eace9063, 0xbfb0a7ba835aea5a, 0xbf5778825ba14080],
            [0x3ff08fc43d48195a, 0x3fdd14200d4718ce, 0x3fe9d44b3bac3c72],
            [0x3ff169e8bc6b25b9, 0x3fcc3dd032471ad7, 0x3fd1c65595a300d3],
            [0x3ff2ad750cd964aa, 0x3fe5c6875428cabf, 0x3fe16abdeee10255],
        ],
    ),
    (
        64,
        [
            [0x3feefc0313105b28, 0xbfe5e9336805e4ee, 0x3fe7227272e78c8c],
            [0x3fecb6240cfb988a, 0x3fd9c27628fbe0f1, 0xbf8de88cbbb80d90],
            [0x3ff379b2a53c973d, 0xbfe3e4bda544db3f, 0x3fe366bd89665675],
            [0x3ff12946c137dd50, 0x3fce7b84f692d2fc, 0x3fe1d393e1ddd3c4],
        ],
    ),
];

#[test]
fn targets_match_the_recorded_bits() {
    for (count, [first, second, third, last]) in RECORDED {
        let mut env = worlds(count);
        let bits = |env: &VectorizedArmEnv, w: usize| env.goals()[w].to_array().map(f64::to_bits);
        assert_eq!(bits(&env, count - 1), last, "{count} worlds, last");
        for (episode, recorded) in [first, second, third].into_iter().enumerate() {
            assert_eq!(bits(&env, 0), recorded, "{count} worlds, episode {episode}");
            restart(&mut env, 0);
        }
    }
}
