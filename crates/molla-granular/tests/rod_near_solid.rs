//! A rod pushed down onto something solid in dry sand: the force must rise before contact as it
//! does in the experiments of Stone et al. 2004 (Phys. Rev. E 70, 041301; cond-mat/0404587).
//!
//! They pushed a flat plate of 12.7 mm radius towards the bottom of a vessel of glass beads and
//! compared it with a push at the same depth far from any bottom. Read from their figures 4 and 5,
//! as a share of the undisturbed force of 13 N there: over a smooth bottom 5 % less at 25 to 30 mm,
//! 10 % more from 14 to 16 mm, 35 % more at 10 mm and 125 % more at 5 mm; over a bottom that holds
//! the grains 10 % more from 22 mm and 14 % more at 20 mm. Heights scale with `sqrt(force/radius)`,
//! 1.4 times here.
//!
//! Run with `make test-granular-rod-near-solid`.

use molla_granular::{
    Body, Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
    Particle,
};

/// Sand above the solid and total sand without one (m).
const COVER: f32 = 0.095;
const DEEP: f32 = 0.16;
/// Rod radius, half its length and its speed (m, m/s).
const ROD: f32 = 0.0125;
const HALF: f32 = 0.12;
const SPEED: f32 = 0.1;
const PIPE: f32 = 0.025;
/// Friction that lets sand slide freely, and one that holds it.
const SMOOTH: f32 = 0.0;
const ROUGH: f32 = 2.0;
const PUSHES: u64 = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Solid {
    None,
    /// The lower face of the domain.
    Floor(f32),
    /// A thick board filling the box, as a collider.
    Board(f32),
    Pipe(f32),
}

#[derive(Clone, Copy)]
struct Setup {
    solid: Solid,
    flat: bool,
    cell: f32,
    /// Box across and along the pipe (m).
    size: [f32; 2],
}

#[derive(Clone, Copy)]
struct Sample {
    depth: f32,
    /// Tip above the top of the solid, or above where it would be (m).
    clear: f32,
    force: f32,
}

/// Packing against the seeded one and downward stress over the sand's weight, in layers of 10 mm
/// above the top of the solid, before the push.
type Layers = Vec<[f32; 2]>;

/// Uniform number in `[-0.5, 0.5)` from a counter and a seed.
fn noise(i: u64, seed: u64) -> f32 {
    let mut z = (i ^ (seed << 40)).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

fn push(engine: &molla_compute::Engine, setup: Setup, seed: u64) -> (Vec<Sample>, Layers) {
    let [wide, side] = setup.size;
    let deep = if matches!(setup.solid, Solid::Floor(_)) {
        COVER
    } else {
        DEEP
    };
    let top = deep - COVER;
    let (centre, middle) = (0.5 * wide, 0.5 * side);
    let mut cfg = GranularConfig::new([0.0; 3], [wide, deep + 0.3, side]);
    cfg.cell_size = setup.cell;
    cfg.max_particles = 1 << 22;
    if let Solid::Floor(friction) = setup.solid {
        cfg.floor_friction = friction;
    }
    let mut world = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let axis = top - PIPE;
    match setup.solid {
        Solid::Pipe(friction) => {
            let turn = std::f32::consts::FRAC_1_SQRT_2;
            let shape = ColliderShape::Capsule {
                radius: PIPE,
                half_height: side,
            };
            let pipe = Collider::new(shape, [centre, axis, middle])
                .with_rotation([turn, 0.0, 0.0, turn])
                .with_friction(friction);
            world.set_colliders(&[pipe]).unwrap();
        }
        Solid::Board(friction) => {
            let shape = ColliderShape::Box {
                half_extents: [wide, 0.1, side],
            };
            let board = Collider::new(shape, [centre, top - 0.1, middle]).with_friction(friction);
            world.set_colliders(&[board]).unwrap();
        }
        Solid::None | Solid::Floor(_) => {}
    }
    let gap = world.config().particle_spacing();
    let count = |length: f32| (length / gap).round() as u64;
    let (nx, ny) = (count(wide), count(deep));
    let mut grains = Vec::new();
    for i in 0..nx * ny * count(side) {
        let cell = [i % nx, i / nx % ny, i / nx / ny];
        let at: [f32; 3] = std::array::from_fn(|k| {
            (cell[k] as f32 + 0.5 + 0.5 * noise(3 * i + k as u64, seed)) * gap
        });
        let solid = match setup.solid {
            Solid::Pipe(_) => (at[0] - centre).hypot(at[1] - axis) < PIPE + 0.5 * gap,
            Solid::Board(_) => (cell[1] as f32 + 0.5) * gap < top,
            Solid::None | Solid::Floor(_) => false,
        };
        if !solid {
            grains.push(Particle {
                position: at,
                velocity: [0.0; 3],
                material: MaterialId(0),
                tag: 0,
                id: 0,
            });
        }
    }
    assert_eq!(
        world.spawn_particles(&grains).unwrap() as usize,
        grains.len()
    );
    for _ in 0..24 {
        world.step(1.0 / 60.0).unwrap();
    }
    let places = world.read_positions().unwrap();
    let stresses = world.read_stresses().unwrap();
    let place = |k: u64| 0.005 * noise(k, seed ^ 0xabcd);
    let (x, z) = (centre + place(1), middle + place(2));
    let mut tops: Vec<f32> = places
        .iter()
        .filter(|p| (p[0] - x).hypot(p[2] - z) < 0.03)
        .map(|p| p[1])
        .collect();
    tops.sort_by(|a, b| b.total_cmp(a));
    tops.truncate((tops.len() / 60).max(1));
    let surface = tops.iter().sum::<f32>() / tops.len() as f32 + 0.5 * gap;
    let layers = (0..4)
        .map(|k| {
            let low = top + 0.01 * k as f32;
            let (mut found, mut down) = (0u32, 0.0);
            for (p, s) in places.iter().zip(&stresses) {
                let beside = (p[0] - centre).abs() < 0.01 && (p[2] - middle).abs() < 0.05;
                if beside && (low..low + 0.01).contains(&p[1]) {
                    found += 1;
                    down -= s[1];
                }
            }
            let weight = 1600.0 * 9.81 * (surface - low - 0.005);
            let volume = 0.02 * 0.1 * 0.01;
            [
                found as f32 * gap.powi(3) / volume,
                down / found as f32 / weight,
            ]
        })
        .collect();
    let (radius, half_height) = (ROD, HALF);
    let (shape, reach) = if setup.flat {
        let shape = ColliderShape::Cylinder {
            radius,
            half_height,
        };
        (shape, HALF)
    } else {
        let shape = ColliderShape::Capsule {
            radius,
            half_height,
        };
        (shape, HALF + ROD)
    };
    let rod = Collider::new(shape, [x, surface + 0.005 + reach, z])
        .with_velocity([0.0, -SPEED, 0.0], [0.0; 3])
        .with_friction(0.3);
    let rod = Body::new(rod, 1.0, [1.0; 3])
        .unconfined()
        .with_free_axes([false; 3], [false; 3]);
    let id = world.add_body(rod).unwrap();
    let mut out = Vec::new();
    loop {
        world.step(1.0 / 120.0).unwrap();
        let tip = world.body(id).unwrap().collider.position[1] - reach;
        out.push(Sample {
            depth: surface - tip,
            clear: tip - top,
            force: world.body_load(id).unwrap().force[1],
        });
        if tip - top <= 5e-4 {
            return (out, layers);
        }
    }
}

/// Mean depth and force of the samples within 1.5 mm of `at`, measured by `key`.
fn around(curve: &[Sample], key: impl Fn(&Sample) -> f32, at: f32) -> (f32, f32) {
    let near: Vec<&Sample> = curve
        .iter()
        .filter(|s| (key(s) - at).abs() <= 1.5e-3)
        .collect();
    assert!(!near.is_empty(), "no sample at {at} m");
    let n = near.len() as f32;
    (
        near.iter().map(|s| s.depth).sum::<f32>() / n,
        near.iter().map(|s| s.force).sum::<f32>() / n,
    )
}

/// Force over the undisturbed one at the same depth, minus one, per push at `clear` above the solid.
fn excess(near: &[Vec<Sample>], bulk: &[Vec<Sample>], clear: f32) -> Vec<f32> {
    near.iter()
        .map(|curve| {
            let (depth, force) = around(curve, |s| s.clear, clear);
            let far = bulk
                .iter()
                .map(|b| around(b, |s| s.depth, depth.min(COVER - 2.5e-3)).1)
                .sum::<f32>()
                / bulk.len() as f32;
            force / far - 1.0
        })
        .collect()
}

fn mean(values: &[f32]) -> f32 {
    values.iter().sum::<f32>() / values.len() as f32
}

/// Greatest height (m) from which the mean force stays at least a tenth above the undisturbed one.
fn onset(near: &[Vec<Sample>], bulk: &[Vec<Sample>]) -> f32 {
    (2..=60)
        .map(|mm| 1e-3 * mm as f32)
        .take_while(|&c| mean(&excess(near, bulk, c)) >= 0.1)
        .last()
        .unwrap_or(0.0)
}

/// One curve per push.
type Row = Vec<Vec<Sample>>;

fn measure(engine: &molla_compute::Engine, name: &str, setup: Setup, pushes: u64) -> Row {
    let mut curves = Vec::new();
    let mut before: Vec<Layers> = Vec::new();
    for seed in 1..=pushes {
        let (curve, layers) = push(engine, setup, seed);
        curves.push(curve);
        before.push(layers);
    }
    let layers: Vec<String> = (0..4)
        .map(|k| {
            let packing = mean(&before.iter().map(|b| b[k][0]).collect::<Vec<_>>());
            let stress = mean(&before.iter().map(|b| b[k][1]).collect::<Vec<_>>());
            format!("{packing:.3}/{stress:.2}")
        })
        .collect();
    println!(
        "{name:24} before, packing/stress over weight in 10 mm layers up from the solid: {}",
        layers.join("  ")
    );
    curves
}

fn report(name: &str, row: &Row, bulk: &Row) {
    let cells: Vec<String> = [40, 30, 25, 20, 15, 10, 5, 2]
        .map(|mm| {
            let all = excess(row, bulk, 1e-3 * mm as f32);
            let (low, high) = all
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
            format!(
                "{mm} mm {:+.0} % ({:+.0} to {:+.0})",
                100.0 * mean(&all),
                100.0 * low,
                100.0 * high
            )
        })
        .to_vec();
    println!(
        "{name:24} {} | a tenth more from {:.0} mm",
        cells.join(", "),
        1e3 * onset(row, bulk)
    );
}

/// Fixed before the first run, for the flat rod over the floor and over the board: half the
/// smallest to twice the largest published rise at 10 and 5 mm over a smooth surface, heights
/// within a factor of 1.5 of the published ones with and without their scaling, and half the
/// published difference between the two surfaces.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_rod_feels_a_flat_solid_as_measured() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let run = |name: &str, solid: Solid, flat: bool| {
        let setup = Setup {
            solid,
            flat,
            cell: 0.005,
            size: [0.32, 0.24],
        };
        measure(&engine, name, setup, PUSHES)
    };
    let mut faults = Vec::new();
    let bulk = run("flat, nothing", Solid::None, true);
    for (name, make) in [
        ("floor", Solid::Floor as fn(f32) -> Solid),
        ("board", Solid::Board as fn(f32) -> Solid),
        ("pipe", Solid::Pipe as fn(f32) -> Solid),
    ] {
        let smooth = run(&format!("flat, {name} smooth"), make(SMOOTH), true);
        let rough = run(&format!("flat, {name} rough"), make(ROUGH), true);
        report(&format!("flat, {name} smooth"), &smooth, &bulk);
        report(&format!("flat, {name} rough"), &rough, &bulk);
        if name == "pipe" {
            continue;
        }
        let at = |row: &Row, clear: f32| mean(&excess(row, &bulk, clear));
        let mut check = |what: &str, value: f32, low: f32, high: f32| {
            if !(low..=high).contains(&value) {
                faults.push(format!("{name}: {what} {value:.3}, not {low} to {high}"));
            }
        };
        check("smooth rise at 10 mm", at(&smooth, 0.01), 0.17, 1.3);
        check("smooth rise at 5 mm", at(&smooth, 0.005), 0.6, 3.2);
        let from = |row: &Row| 1e3 * onset(row, &bulk);
        check("smooth, a tenth more from (mm)", from(&smooth), 9.0, 34.0);
        check("rough, a tenth more from (mm)", from(&rough), 14.0, 47.0);
        let apart = at(&rough, 0.02) - at(&smooth, 0.02);
        check("rough minus smooth at 20 mm", apart, 0.07, f32::MAX);
    }
    let bulk = run("round, nothing", Solid::None, false);
    for (name, solid) in [
        ("round, floor smooth", Solid::Floor(SMOOTH)),
        ("round, floor rough", Solid::Floor(ROUGH)),
        ("round, pipe smooth", Solid::Pipe(SMOOTH)),
        ("round, pipe 0.5", Solid::Pipe(0.5)),
        ("round, pipe rough", Solid::Pipe(ROUGH)),
    ] {
        report(name, &run(name, solid, false), &bulk);
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// Fixed before the first run: in a smaller box, half the cell size changes the rise above a rough
/// board and above the pipe by at most 0.1 of the undisturbed force from 30 mm down to 15 mm.
#[test]
#[ignore = "needs a GPU adapter"]
fn the_rise_near_a_solid_keeps_with_finer_cells() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let run = |solid: Solid, cell: f32| {
        let setup = Setup {
            solid,
            flat: false,
            cell,
            size: [0.16, 0.16],
        };
        let name = format!("{solid:?}, {:.1} mm cells", 1e3 * cell);
        let pushes = if cell < 0.004 { 1 } else { PUSHES };
        (measure(&engine, &name, setup, pushes), name)
    };
    let (coarse, fine) = (run(Solid::None, 0.005), run(Solid::None, 0.0025));
    let mut most = 0.0f32;
    for solid in [Solid::Board(ROUGH), Solid::Pipe(0.5)] {
        let (a, b) = (run(solid, 0.005), run(solid, 0.0025));
        report(&a.1, &a.0, &coarse.0);
        report(&b.1, &b.0, &fine.0);
        for clear in [0.03, 0.025, 0.02, 0.015] {
            let rough = mean(&excess(&a.0, &coarse.0, clear));
            let finer = mean(&excess(&b.0, &fine.0, clear));
            most = most.max((rough - finer).abs());
        }
    }
    println!("largest change {most:.3} of the undisturbed force");
    assert!(most <= 0.1, "{most}");
}
