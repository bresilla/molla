//! Ground whose grains lie at a spacing of their own: 2 to 5 grains in a cell of 1.5 cm, 3.4 of them in
//! the tractor films, and 4 in one of 2 cm, beside the usual 8 in one of 3 cm, all with tiles of 24 cm.

use glam::Vec3;
use molla_granular::cpu::CpuGranular;
use molla_granular::ground::{
    Disturber, GivenGround, GivenSurface, GroundLayer, Living, LivingConfig, TileKey,
};
use molla_granular::{GranularConfig, GranularMaterial, MaterialId};
use std::collections::HashMap;

const TILE: f32 = 0.24;
/// Cell, m, and grains along the side of a tile.
const SETTINGS: [(f32, u32); 6] = [
    (0.03, 16),
    (0.015, 24),
    (0.02, 19),
    (0.015, 20),
    (0.015, 23),
    (0.015, 25),
];

fn soil() -> GranularMaterial {
    GranularMaterial {
        density: 1700.0,
        youngs: 15e6,
        cohesion: 12e3,
        tensile_strength: 3.6e3,
        ..GranularMaterial::dry_sand()
    }
}

fn ground(columns: u32, depth: f32) -> GivenGround {
    let spacing = TILE / columns as f32;
    GivenGround {
        surface: GivenSurface::Flat(0.0),
        layers: vec![GroundLayer {
            thickness: 0.03,
            material: MaterialId(0),
            tag: 0,
        }],
        spacing,
        columns,
        grains: (depth / spacing).round() as u32,
        seed: 3,
    }
}

fn config(cell: f32, columns: u32) -> GranularConfig {
    let mut cfg = GranularConfig::new([-0.96, -0.36, -0.96], [0.96, 0.2, 0.96]);
    cfg.cell_size = cell;
    cfg.with_grain_spacing(TILE / columns as f32)
}

/// Smallest distance between two of `places`.
fn closest(places: &[Vec3], spacing: f32) -> f32 {
    let key = |p: Vec3| (p / spacing).floor().as_ivec3();
    let mut near: HashMap<glam::IVec3, Vec<Vec3>> = HashMap::new();
    for &p in places {
        near.entry(key(p)).or_default().push(p);
    }
    let mut best = f32::INFINITY;
    for (k, own) in &near {
        for i in 0..27 {
            let beside = *k + glam::IVec3::new(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1);
            for a in near.get(&beside).into_iter().flatten() {
                let apart = own.iter().map(|b| a.distance(*b)).filter(|d| *d > 0.0);
                best = apart.fold(best, f32::min);
            }
        }
    }
    best
}

#[test]
fn laid_ground_keeps_its_weight_and_has_no_seam() {
    for (cell, columns) in SETTINGS {
        let cfg = config(cell, columns);
        let ground = ground(columns, 0.5);
        let (s, deep) = (ground.spacing, ground.grains as f32 * ground.spacing);
        assert!((cfg.particle_spacing() - s).abs() < 1e-7);
        let mut all = Vec::new();
        for x in [0, 1] {
            let corner = Vec3::new(x as f32 * TILE, 0.0, 0.0);
            let grains = ground.tile(TileKey { z: 0, x }, 0, &[soil()], 9.81);
            all.extend(grains.iter().map(|g| g.position + corner));
        }
        let mass = all.len() as f32 * cfg.particle_volume() * soil().density;
        let dense = mass / (2.0 * TILE * TILE * deep);
        // grains of each layer of columns across the way, those beside the seam apart
        let mut rows = vec![0i32; 2 * columns as usize];
        for p in &all {
            rows[((p.x / s) as usize).min(2 * columns as usize - 1)] += 1;
        }
        let full = (columns * ground.grains) as f32;
        let off = |n: &i32| (*n as f32 / full - 1.0).abs();
        let seam = &rows[columns as usize - 1..=columns as usize];
        let worst = [seam, &rows[..]].map(|r| r.iter().map(off).fold(0.0, f32::max));
        let near = closest(&all, s);
        println!(
            "cell {:.1} cm: {:.2} grains a cell, {:.3} mm apart, ground {:.2} cm deep, {dense:.2} kg/m3, rows off by {:.2} % at the seam and {:.2} % anywhere, closest two {:.3} mm or {:.3} spacings",
            100.0 * cell,
            cfg.particles_per_cell(),
            1e3 * s,
            100.0 * deep,
            100.0 * worst[0],
            100.0 * worst[1],
            1e3 * near,
            near / s
        );
        assert!((dense / 1700.0 - 1.0).abs() < 1e-3, "{dense} kg/m3");
        assert!(worst[1] < 0.02, "rows off by {worst:?}");
        assert!(near > 0.0);
    }
}

#[test]
fn a_tile_that_does_not_come_out_even_is_refused() {
    let try_out = |cell: f32, columns: u32, spacing: f32| {
        let mut ground = ground(16, 0.12);
        (ground.columns, ground.spacing) = (columns, spacing);
        Living::new(LivingConfig::new(ground, cell), &[soil()]).map(|_| ())
    };
    for (cell, columns) in SETTINGS {
        assert!(try_out(cell, columns, TILE / columns as f32).is_ok());
    }
    for (cell, columns, spacing) in [(0.015, 20, 0.0119), (0.02, 19, 0.0126), (0.02, 10, 0.024)] {
        let error = try_out(cell, columns, spacing).unwrap_err().to_string();
        println!("{error}");
        assert!(error.contains("whole number of cells"), "{error}");
    }
}

/// Two tiles beside a seam, awake without having been touched.
struct Seam {
    living: Living,
    sim: CpuGranular,
    dt: f32,
}

impl Seam {
    fn new(cell: f32, columns: u32) -> Self {
        let mut setup = LivingConfig::new(ground(columns, 0.24), cell);
        (setup.wake_margin, setup.rest_margin, setup.look_ahead) = (0.05, 0.0, 0.0);
        let mut seam = Self {
            living: Living::new(setup, &[soil()]).unwrap(),
            sim: CpuGranular::new(config(cell, columns), soil()),
            dt: 1.0e-4 * cell / 0.03,
        };
        seam.wake();
        seam
    }

    fn wake(&mut self) {
        let over_seam = Disturber {
            min: [-0.02, 0.001, 0.10],
            max: [0.02, 0.05, 0.14],
            velocity: [0.0; 3],
            load: 0.0,
            load_rate: 0.0,
        };
        self.living.wake(&mut self.sim, &[over_seam]).unwrap();
    }

    /// Weight of the grains that move, and of these and the frozen ones at their edge, N.
    fn weights(&self) -> [f32; 2] {
        let grain = self.sim.config.particle_volume() * soil().density * 9.81;
        let moving = self.sim.particles.len();
        [moving, moving + self.sim.edge.len()].map(|n| n as f32 * grain)
    }
}

/// The solid ground carries the weight of all grains, frozen ones included, less what sets them moving. The
/// usual 8 grains in a cell of 3 cm miss that by 0.1 %.
const CARRIED: f32 = 0.005;

#[test]
#[ignore = "runs in release"]
fn border_carries_the_weight_of_the_grains() {
    let mut off = Vec::new();
    for (cell, columns) in SETTINGS {
        let mut seam = Seam::new(cell, columns);
        let [moving, all] = seam.weights();
        const STEPS: usize = 60;
        let time = STEPS as f32 * seam.dt;
        let mut carried = 0.0;
        for _ in 0..STEPS {
            seam.sim.substep(seam.dt, 0.0);
            carried -= seam.sim.held_impulse.y / time;
        }
        let mean =
            seam.sim.particles.iter().map(|p| p.v.y).sum::<f32>() / seam.sim.particles.len() as f32;
        let sets_moving = -mean / (9.81 * time) * moving;
        println!(
            "cell {:.1} cm, {columns} a side: border carries {:.4} of the moving weight, {:.4} of all with the frozen, {:.4} more went into {:.4} mm/s downwards",
            100.0 * cell,
            carried / moving,
            carried / all,
            sets_moving / all,
            -1e3 * mean
        );
        off.push(((carried + sets_moving) / all - 1.0).abs());
    }
    assert!(off.iter().all(|o| *o < CARRIED), "off by {off:?}");
}

/// Wakes the two tiles beside a seam without touching them and lets them rest again, twice.
#[test]
#[ignore = "runs in release"]
fn untouched_ground_wakes_and_rests_without_a_kick() {
    for (cell, columns) in [SETTINGS[1], SETTINGS[0]] {
        let mut seam = Seam::new(cell, columns);
        for round in 0..2 {
            if round > 0 {
                seam.wake();
            }
            let all = seam.weights()[1];
            let Seam { living, sim, dt } = &mut seam;
            let start: HashMap<u32, Vec3> = sim.particles.iter().map(|p| (p.id, p.x)).collect();
            assert_eq!(start.len(), sim.particles.len(), "ids are not single");
            let awake = living.awake().count();
            let (mut kick, mut carried, mut steps) = (0.0f32, 0.0f32, 0);
            while living.awake().next().is_some() {
                sim.substep(*dt, 0.0);
                for p in &sim.particles {
                    kick = kick.max(p.x.distance(start[&p.id]));
                }
                carried -= sim.held_impulse.y;
                living.rest(sim, &[], *dt).unwrap();
                living.wake(sim, &[]).unwrap();
                steps += 1;
                assert!(steps as f32 * *dt < 3.0, "does not come to rest");
            }
            let back: usize = [-1, 0]
                .map(|x| {
                    living
                        .resting_grains(TileKey { z: 0, x }, &sim.materials)
                        .len()
                })
                .iter()
                .sum();
            let border = carried / (steps as f32 * *dt * all);
            println!(
                "cell {:.1} cm, {columns} a side, round {round}: {awake} tiles, {} grains, farthest grain {:.4} cells, rests after {:.3} s, border carries {border:.4} of all the weight",
                100.0 * cell,
                start.len(),
                kick / cell,
                steps as f32 * *dt
            );
            assert_eq!(awake, 2);
            assert_eq!(back, start.len(), "grains lost or doubled");
            assert!(kick < 0.1 * cell, "a grain moved {} cells", kick / cell);
            assert!((border - 1.0).abs() < CARRIED, "border carries {border}");
        }
    }
}
