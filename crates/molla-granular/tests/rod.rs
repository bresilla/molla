//! A round-tipped rod pushed into dry sand: its resistance against the penetration law of Kang et
//! al. 2018 (Nat. Commun. 9:1101), and whether it feels a buried pipe before touching it.
//!
//! Run with `make test-granular-rod`.

use molla_granular::{
    Body, BodyId, Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld,
    MaterialId, Particle,
};

const CELL: f32 = 0.005;
/// Width of the box across the pipe, its length along the pipe and the depth of the sand (m).
const WIDE: f32 = 0.32;
const SIDE: f32 = 0.24;
const DEPTH: f32 = 0.16;
/// Rod radius (m): five cells across.
const ROD: f32 = 0.0125;
/// Speed of a push, and of a slow one that shows whether speed matters (m/s).
const SPEED: f32 = 0.1;
const SLOW: f32 = 0.05;
/// Radius of the pipe and depth of its axis under the surface (m).
const PIPE: f32 = 0.025;
const AXIS: f32 = 0.12;
/// The rod stops with its tip this far above the top of the pipe (m).
const GAP: f32 = 0.02;

/// Uniform number in `[-0.5, 0.5)` from a counter and a seed.
fn noise(i: u64, seed: u64) -> f32 {
    let mut z = (i ^ (seed << 40)).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

/// Tip depth (m) and upward force (N) over one push at `aside` from the pipe's axis; `pipe` leaves
/// it out when false. Every seed shakes the grains and the rod's place differently.
fn push(
    engine: &molla_compute::Engine,
    aside: f32,
    pipe: bool,
    speed: f32,
    seed: u64,
) -> Vec<(f32, f32)> {
    let mut cfg = GranularConfig::new([0.0; 3], [WIDE, DEPTH + 0.3, SIDE]);
    cfg.cell_size = CELL;
    cfg.max_particles = 1 << 20;
    let mut world = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let (centre, middle) = (0.5 * WIDE, 0.5 * SIDE);
    let axis = DEPTH - AXIS;
    if pipe {
        let turn = std::f32::consts::FRAC_1_SQRT_2;
        let shape = ColliderShape::Capsule {
            radius: PIPE,
            half_height: SIDE,
        };
        let pipe =
            Collider::new(shape, [centre, axis, middle]).with_rotation([turn, 0.0, 0.0, turn]);
        world.set_colliders(&[pipe]).unwrap();
    }
    let gap = world.config().particle_spacing();
    let count = |length: f32| (length / gap).round() as u64;
    let mut grains = Vec::new();
    for i in 0..count(WIDE) * count(SIDE) * count(DEPTH) {
        let (nx, ny) = (count(WIDE), count(DEPTH));
        let cell = [i % nx, i / nx % ny, i / nx / ny];
        let at: [f32; 3] = std::array::from_fn(|k| {
            (cell[k] as f32 + 0.5 + 0.5 * noise(3 * i + k as u64, seed)) * gap
        });
        let inside = pipe && (at[0] - centre).hypot(at[1] - axis) < PIPE + 0.5 * gap;
        if !inside {
            grains.push(Particle {
                position: at,
                velocity: [0.0; 3],
                material: MaterialId(0),
                tag: 0,
                id: 0,
            });
        }
    }
    world.spawn_particles(&grains).unwrap();
    for _ in 0..24 {
        world.step(1.0 / 60.0).unwrap();
    }
    let place = |k: u64| CELL * noise(k, seed ^ 0xabcd);
    let (x, z) = (centre + aside + place(1), middle + place(2));
    let near = |p: &[f32; 3]| (p[0] - x).hypot(p[2] - z) < 0.03;
    let mut tops: Vec<f32> = world
        .read_positions()
        .unwrap()
        .iter()
        .filter(|p| near(p))
        .map(|p| p[1])
        .collect();
    tops.sort_by(|a, b| b.total_cmp(a));
    tops.truncate((tops.len() / 60).max(1));
    let surface = tops.iter().sum::<f32>() / tops.len() as f32 + 0.5 * gap;
    let half = 0.12;
    let rod = Collider::new(
        ColliderShape::Capsule {
            radius: ROD,
            half_height: half,
        },
        [x, surface + 0.005 + ROD + half, z],
    )
    .with_velocity([0.0, -speed, 0.0], [0.0; 3])
    .with_friction(0.3);
    let rod = Body::new(rod, 1.0, [1.0; 3])
        .unconfined()
        .with_free_axes([false; 3], [false; 3]);
    let id: BodyId = world.add_body(rod).unwrap();
    assert!(world.thin_colliders().is_empty());
    let mut out = Vec::new();
    loop {
        world.step(SPEED / speed / 120.0).unwrap();
        let tip = world.body(id).unwrap().collider.position[1] - half - ROD;
        let depth = surface - tip;
        out.push((depth, world.body_load(id).unwrap().force[1]));
        if depth >= AXIS - PIPE - GAP {
            return out;
        }
    }
}

/// Mean force over the last centimetre before the tip reaches `depth`.
fn force_at(curve: &[(f32, f32)], depth: f32) -> f32 {
    let near: Vec<f32> = curve
        .iter()
        .filter(|(d, _)| (depth - 0.01..=depth + 1e-4).contains(d))
        .map(|c| c.1)
        .collect();
    near.iter().sum::<f32>() / near.len() as f32
}

fn mean_and_spread(values: &[f32]) -> (f32, f32) {
    let n = values.len() as f32;
    let mean = values.iter().sum::<f32>() / n;
    let square = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>();
    (mean, (square / (n - 1.0)).sqrt())
}

/// Fixed before the first run: the mean force above the pipe exceeds the one far beside it by five
/// times the spread between pushes, and the weakest push above beats the strongest beside.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_rod_feels_a_pipe_before_touching_it() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let end = AXIS - PIPE - GAP;
    let law = |k: f32, depth: f32| {
        k * 1600.0 * 9.81 * std::f32::consts::PI * ROD * ROD * (depth - ROD / 3.0)
    };
    let mut results = Vec::new();
    for (name, aside, pipe, speed, pushes) in [
        ("no pipe", 0.0, false, SPEED, 6),
        ("above", 0.0, true, SPEED, 6),
        ("20 mm aside", 0.02, true, SPEED, 3),
        ("40 mm aside", 0.04, true, SPEED, 3),
        ("70 mm aside", 0.07, true, SPEED, 6),
        ("70 mm, no pipe", 0.07, false, SPEED, 6),
        ("slow, no pipe", 0.0, false, SLOW, 3),
    ] {
        let curves: Vec<_> = (0..pushes)
            .map(|s| push(&engine, aside, pipe, speed, 1 + s))
            .collect();
        let row: Vec<String> = [0.03, 0.045, 0.06, end]
            .map(|d| {
                let all: Vec<f32> = curves.iter().map(|c| force_at(c, d)).collect();
                let (mean, spread) = mean_and_spread(&all);
                format!(
                    "{:.0} mm {mean:6.2} +/- {spread:.2} N (law {:.2})",
                    1e3 * d,
                    law(60.0, d - 0.005)
                )
            })
            .to_vec();
        println!("{name:14} {}", row.join(" | "));
        results.push(curves.iter().map(|c| force_at(c, end)).collect::<Vec<_>>());
    }
    let (above, beside) = (&results[1], &results[4]);
    let ((a, sa), (b, sb)) = (mean_and_spread(above), mean_and_spread(beside));
    let spread = (0.5 * (sa * sa + sb * sb)).sqrt();
    let least = above.iter().copied().fold(f32::MAX, f32::min);
    let most = beside.iter().copied().fold(f32::MIN, f32::max);
    println!(
        "above {a:.2} N, beside {b:.2} N, {:.1} spreads apart; {least:.2} against {most:.2}",
        (a - b) / spread
    );
    assert!(a - b > 5.0 * spread, "{} spreads", (a - b) / spread);
    assert!(least > most, "{least} N above, {most} N beside");
}
