//! A plate on a settled bed whose load grows fivefold while the ground beside
//! it is at rest, compared with the same bed kept as grains throughout.
//!
//! The bed is a slice 64 cells long, 12 deep and 2 wide between mirror planes.
//! At the start of the window the outer tiles rest; the load grows; later the
//! tiles wake with their stored stress, with the stress of their own weight,
//! or with none. In one variant the border starts close to the plate and the
//! reach of the load decides when tiles wake.
//!
//! Five beds with different grain positions give the scatter between runs of
//! grains alone, and with it the limit, before any variant runs.
//!
//! Run with `make test-granular-ground A=plate`.

use std::ops::Range;

use glam::{Mat3, Vec3};
use molla_granular::cpu::{CpuGranular, CpuParticle};
use molla_granular::ground::{
    GivenGround, GivenSurface, Grain, GroundLayer, HeldGround, KeptScale, TileKey, line_load_radius,
};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId};

const CELL: f32 = 0.01;
const COLUMNS: usize = 64;
const LENGTH: f32 = 0.64;
const DEPTH: f32 = 0.12;
const WIDTH: f32 = 0.02;
const TILE: f32 = 0.08;
const TILES: usize = 8;
const HALF_PLATE: f32 = 0.04;
/// Pressure under the plate at first, Pa, and how many times that is added.
const PRESSURE: f32 = 900.0;
const GROWTH: f32 = 4.0;
const DT: f32 = 2.0e-4;
const SETTLE: u32 = 12_500;
const GROW: [u32; 2] = [500, 1000];
const WAKE: u32 = 1750;
const END: u32 = 2500;
/// Steps of a short mean, of one bounce of the plate, and of one frame.
const SHORT: usize = 25;
const BOUNCE: usize = 125;
const FRAME: u32 = 83;
/// Frames ahead for which the load is foreseen.
const AHEAD: f32 = 2.0;
/// Tiles that stay grains: beside the plate, and out to the reach of the load.
const NEAR: Range<usize> = 3..5;
const FAR: Range<usize> = 1..7;

/// Largest plate shift against the all-grain run, in cells.
const SHIFT: f32 = 0.02;
/// Largest change of its load over one bounce; the scatter of all-grain runs
/// takes its place when that is larger.
const LOAD: f32 = 0.02;
/// Largest mean movement of woken ground, beyond that of the same ground kept as
/// grains, in cells.
const SINK: f32 = 0.005;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wake {
    Never,
    Stored,
    OwnWeight,
    Unstressed,
    /// Stored stress, but no frozen grains behind the border.
    Bare,
    /// Stored stress, tiles wake when the load is about to reach them.
    Rule,
}

#[derive(Clone)]
struct Bed {
    sim: CpuGranular,
    mass: f32,
    /// Extra force on the plate, N.
    push: f32,
    /// Grains of each tile at rest.
    rest: Vec<Option<Vec<Grain>>>,
}

struct Trace {
    height: Vec<f32>,
    force: Vec<f32>,
    /// Force of the grains on the ground at rest, N.
    held: Vec<f32>,
    /// Step and tile of every waking by the rule.
    woken: Vec<(u32, usize)>,
    /// Grains in the one-cell strips on both sides of the near and far borders.
    strips: Vec<usize>,
    /// Mean height change of the outermost tiles from waking to the end, in cells.
    sink: f32,
    /// Mean movement along the bed of the grains two cells inside the far
    /// borders towards them, from the start to waking, in cells.
    drift: f32,
}

fn sand() -> GranularMaterial {
    GranularMaterial::dry_sand()
}

fn tile_of(x: f32) -> usize {
    ((x / TILE) as usize).min(TILES - 1)
}

/// Grains of given ground in the tiles `tiles` with its surface at `top`.
fn given(top: f32, tiles: Range<usize>, seed: u32) -> Vec<Grain> {
    let ground = GivenGround {
        surface: GivenSurface::Flat(f64::from(top)),
        layers: vec![GroundLayer {
            thickness: DEPTH,
            material: MaterialId(0),
            tag: 0,
        }],
        spacing: 0.5 * CELL,
        columns: 4,
        grains: 24,
        seed,
    };
    let mut out = Vec::new();
    for i in 4 * tiles.start..4 * tiles.end {
        let key = TileKey { z: 0, x: i as i32 };
        for g in ground.tile(key, 0, &[sand()], 9.81) {
            let p = g.position + Vec3::X * (i as f32 * WIDTH);
            let position = Vec3::new(p.x, p.y.max(0.0), p.z);
            out.push(Grain { position, ..g });
        }
    }
    out
}

impl Bed {
    /// Fresh bed without anything on it.
    fn laid(seed: u32) -> Self {
        let mut cfg = GranularConfig::new([0.0; 3], [LENGTH, DEPTH + 0.06, WIDTH])
            .with_mirror(2, 0)
            .with_mirror(2, 1);
        cfg.cell_size = CELL;
        cfg.wall_friction = 0.0;
        let mut sim = CpuGranular::new(cfg, sand());
        let grains = given(DEPTH, 0..TILES, seed);
        sim.particles = grains.iter().map(|g| sim.grain_particle(g)).collect();
        Self {
            sim,
            mass: PRESSURE * 2.0 * HALF_PLATE * WIDTH / 9.81,
            push: 0.0,
            rest: vec![None; TILES],
        }
    }

    /// Settled bed with the plate standing on it.
    fn new(seed: u32) -> Self {
        let mut bed = Self::laid(seed);
        let half_extents = [HALF_PLATE, 0.02, WIDTH];
        let at = [0.5 * LENGTH, DEPTH + 0.02, 0.5 * WIDTH];
        bed.sim.colliders = vec![Collider::new(ColliderShape::Box { half_extents }, at)];
        for _ in 0..SETTLE {
            bed.step();
        }
        bed
    }

    fn step(&mut self) -> f32 {
        self.sim.substep(DT, 0.0);
        let force = self.sim.impulses[0].y / DT;
        let plate = &mut self.sim.colliders[0];
        plate.linear_velocity[1] += ((force - self.push) / self.mass - 9.81) * DT;
        plate.position[1] += plate.linear_velocity[1] * DT;
        force
    }

    fn weight(&self) -> f32 {
        self.mass * 9.81
    }

    fn strips(&self) -> Vec<usize> {
        [NEAR.start, NEAR.end, FAR.start, FAR.end]
            .iter()
            .flat_map(|&t| {
                let x = t as f32 * TILE;
                [[x - CELL, x], [x, x + CELL]]
            })
            .map(|[a, b]| {
                let all = self.sim.particles.iter();
                all.filter(|p| p.x.x >= a && p.x.x < b).count()
            })
            .collect()
    }

    /// Takes every tile outside `awake` out of the solver.
    fn put_to_rest(&mut self, awake: Range<usize>, how: Wake) {
        for t in (0..TILES).filter(|t| !awake.contains(t)) {
            self.rest[t] = Some(Vec::new());
        }
        let rest = &mut self.rest;
        self.sim.particles.retain(|p| {
            let tile = &mut rest[tile_of(p.x.x)];
            if let Some(t) = tile {
                t.push(p.grain());
            }
            tile.is_none()
        });
        for t in self.rest.iter_mut().flatten() {
            let scale = KeptScale::of(t);
            for g in t {
                *g = scale.unpack(&scale.pack(g, 0), g.material, g.tag);
            }
        }
        self.border(how);
    }

    fn border(&mut self, how: Wake) {
        let mut held = HeldGround::new([0.0; 2], CELL, [COLUMNS, 2]);
        for g in self.rest.iter().flatten().flatten() {
            let i = ((g.position.x / CELL) as usize).min(COLUMNS - 1);
            let k = ((g.position.z / CELL) as usize).min(1);
            let t = &mut held.tops[k * COLUMNS + i];
            *t = t.max(g.position.y);
        }
        let grains = |x: f32| x > 0.0 && x < LENGTH && self.rest[tile_of(x)].is_none();
        let edge: Vec<CpuParticle> = self
            .rest
            .iter()
            .flatten()
            .flatten()
            .filter(|g| grains(g.position.x - 1.5 * CELL) || grains(g.position.x + 1.5 * CELL))
            .map(|g| self.sim.grain_particle(g))
            .collect();
        self.sim.edge = if how == Wake::Bare { Vec::new() } else { edge };
        self.sim.held = Some(held);
    }

    fn wake(&mut self, tile: usize, how: Wake) {
        let Some(grains) = self.rest[tile].take() else {
            return;
        };
        let woken = match how {
            Wake::OwnWeight => {
                let heights: f32 = grains.iter().map(|g| g.position.y).sum();
                given(2.0 * heights / grains.len() as f32, tile..tile + 1, 1)
            }
            Wake::Unstressed => grains
                .iter()
                .map(|g| Grain {
                    stress: Mat3::ZERO,
                    ..*g
                })
                .collect(),
            _ => grains,
        };
        let woken: Vec<_> = woken.iter().map(|g| self.sim.grain_particle(g)).collect();
        self.sim.particles.extend(woken);
        self.border(how);
    }

    /// Wakes the tiles that a load of `force` on the plate would reach.
    fn follow_load(&mut self, force: f32) -> Vec<usize> {
        let m = sand();
        let reach = line_load_radius(force / WIDTH, m.density * 9.81, DEPTH, 0.1);
        let middle = 0.5 * LENGTH;
        let reached: Vec<usize> = (0..TILES)
            .filter(|&t| {
                let near = (t as f32 * TILE - middle).max(middle - (t + 1) as f32 * TILE);
                self.rest[t].is_some() && near < reach
            })
            .collect();
        for &t in &reached {
            self.wake(t, Wake::Rule);
        }
        reached
    }

    fn run(mut self, how: Wake, awake: Range<usize>) -> Trace {
        let mut t = Trace {
            height: Vec::new(),
            force: Vec::new(),
            held: Vec::new(),
            woken: Vec::new(),
            strips: Vec::new(),
            sink: 0.0,
            drift: 0.0,
        };
        if how != Wake::Never {
            self.put_to_rest(awake, how);
        }
        let [left, right] = [FAR.start, FAR.end].map(|t| t as f32 * TILE);
        let towards = |x: f32| {
            if x >= left && x < left + 2.0 * CELL {
                -1.0
            } else if x >= right - 2.0 * CELL && x < right {
                1.0
            } else {
                0.0
            }
        };
        let beside: Vec<(usize, f32, f32)> = self
            .sim
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.x.x, towards(p.x.x)))
            .filter(|(_, _, s)| *s != 0.0)
            .collect();
        let mut outer: Vec<(usize, f32)> = Vec::new();
        let (mut frame, mut before) = (0.0, self.weight());
        for n in 0..END {
            if n == WAKE {
                let moved = beside
                    .iter()
                    .map(|(i, x, s)| (self.sim.particles[*i].x.x - x) * s);
                t.drift = moved.sum::<f32>() / beside.len() as f32 / CELL;
                for tile in 0..TILES {
                    self.wake(tile, how);
                }
                let all = self.sim.particles.iter().enumerate();
                outer = all
                    .filter(|(_, p)| !FAR.contains(&tile_of(p.x.x)))
                    .map(|(i, p)| (i, p.x.y))
                    .collect();
            }
            if n > 0 && n % FRAME == 0 && how == Wake::Rule {
                let mean = frame / FRAME as f32;
                let foreseen = mean + AHEAD * (mean - before).max(0.0);
                let tiles = self.follow_load(foreseen);
                t.woken.extend(tiles.iter().map(|&i| (n, i)));
                (frame, before) = (0.0, mean);
            }
            let grown = n.saturating_sub(GROW[0]) as f32 / (GROW[1] - GROW[0]) as f32;
            self.push = GROWTH * self.weight() * grown.min(1.0);
            let f = self.step();
            frame += f;
            t.force.push(f);
            t.held.push(self.sim.held_impulse.y / DT);
            t.height.push(self.sim.colliders[0].position[1]);
        }
        t.strips = self.strips();
        let moved = outer.iter().map(|(i, y)| self.sim.particles[*i].x.y - y);
        t.sink = moved.sum::<f32>() / outer.len() as f32 / CELL;
        t
    }
}

fn means(v: &[f32], n: usize) -> Vec<f32> {
    v.chunks_exact(n)
        .map(|c| c.iter().sum::<f32>() / n as f32)
        .collect()
}

/// Phases of the window and the load on the ground at the end of each, as a
/// multiple of the plate's weight.
fn phases() -> [(&'static str, Range<usize>, f32); 3] {
    let [a, b, c] = [GROW[0], WAKE, END].map(|n| n as usize);
    [
        ("at rest", 0..a, 1.0),
        ("load grows", a..b, 1.0 + GROWTH),
        ("after waking", b..c, 1.0 + GROWTH),
    ]
}

/// Largest difference of the plate between two runs over a phase: its movement
/// in cells, and its load over a bounce and over a short time, as shares of
/// the load.
fn apart(a: &Trace, b: &Trace, phase: &(&str, Range<usize>, f32), weight: f32) -> [f32; 3] {
    let (_, span, times) = phase;
    let moved = |t: &Trace, n: usize| t.height[n] - t.height[0];
    let shift = span
        .clone()
        .map(|n| (moved(a, n) - moved(b, n)).abs() / CELL)
        .fold(0.0, f32::max);
    let load = |n: usize| {
        let fa = means(&a.force[span.clone()], n);
        let fb = means(&b.force[span.clone()], n);
        let apart = fa.iter().zip(&fb).map(|(p, q)| (p - q).abs());
        apart.fold(0.0, f32::max) / (weight * times)
    };
    [shift, load(BOUNCE), load(SHORT)]
}

fn most(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| a[i].max(b[i]))
}

fn all_at_once(runs: Vec<(Bed, Wake, Range<usize>)>) -> Vec<Trace> {
    std::thread::scope(|s| {
        let start = |(b, how, awake): (Bed, Wake, Range<usize>)| s.spawn(move || b.run(how, awake));
        let all: Vec<_> = runs.into_iter().map(start).collect();
        all.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

#[test]
#[ignore = "minutes on the CPU"]
fn plate_does_not_feel_tiles_rest_and_wake() {
    let beds: Vec<Bed> = std::thread::scope(|s| {
        let all: Vec<_> = (1..=5)
            .map(|seed| s.spawn(move || Bed::new(seed)))
            .collect();
        all.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let weight = beds[0].weight();
    for b in &beds {
        let speed = b.sim.particles.iter().map(|p| p.v.length());
        println!(
            "settled {:.1} s: fastest grain {:.1e} m/s, plate {:.3} mm above the bed line",
            SETTLE as f32 * DT,
            speed.fold(0.0, f32::max),
            1e3 * (b.sim.colliders[0].position[1] - 0.02 - DEPTH),
        );
    }
    let alone = beds.iter().map(|b| (b.clone(), Wake::Never, 0..TILES));
    let grains = all_at_once(alone.collect());
    let mut scatter = [[0.0f32; 3]; 3];
    for a in 0..5 {
        for b in 0..a {
            for (s, phase) in scatter.iter_mut().zip(&phases()) {
                *s = most(*s, apart(&grains[a], &grains[b], phase, weight));
            }
        }
    }
    let sunk = |t: &Trace| (t.height[0] - t.height[END as usize - 1]) / CELL;
    println!(
        "all grains: the plate sinks {:?} cells in the window",
        grains.iter().map(sunk).collect::<Vec<_>>()
    );
    println!("run | phase | plate shift, cells | load over a bounce, % | over 5 ms, %");
    let show = |name: &str, phase: &str, d: [f32; 3]| {
        println!(
            "{name} | {phase} | {:.4} | {:.2} | {:.2}",
            d[0],
            1e2 * d[1],
            1e2 * d[2]
        );
    };
    for (s, (phase, ..)) in scatter.iter().zip(&phases()) {
        show("largest of ten pairs", phase, *s);
    }
    let widest = scatter.iter().fold([0.0; 3], |m, s| most(m, *s));
    let limit = [SHIFT, LOAD.max(widest[1])];
    println!("limits: {:.4} cells, {:.2} %", limit[0], 1e2 * limit[1]);

    let variants = [
        ("stored", Wake::Stored, FAR),
        ("own weight", Wake::OwnWeight, FAR),
        ("unstressed", Wake::Unstressed, FAR),
        ("no edge grains", Wake::Bare, FAR),
        ("stored, border near", Wake::Stored, NEAR),
        ("rule, border near at first", Wake::Rule, NEAR),
    ];
    let runs = variants
        .iter()
        .map(|(_, how, awake)| (beds[0].clone(), *how, awake.clone()));
    let traces = all_at_once(runs.collect());
    let mut worst = Vec::new();
    for ((name, ..), t) in variants.iter().zip(&traces) {
        let mut all = [0.0f32; 3];
        for phase in &phases() {
            let d = apart(&grains[0], t, phase, weight);
            show(name, phase.0, d);
            all = most(all, d);
        }
        worst.push(all);
    }
    for (name, t) in [
        ("all grains", &grains[0]),
        ("stored", &traces[0]),
        ("rule", &traces[5]),
    ] {
        println!(
            "grains beside the near and far borders, {name}: {:?}",
            t.strips
        );
    }
    println!(
        "force on the ground at rest over a bounce, stored: {:.3?} N",
        means(&traces[0].held[..WAKE as usize], BOUNCE)
    );
    let times: Vec<String> = traces[5]
        .woken
        .iter()
        .map(|(n, i)| format!("tile {i} at {:.3} s", *n as f32 * DT))
        .collect();
    println!("the rule wakes {}", times.join(", "));
    let own = |f: fn(&Trace) -> f32| grains.iter().map(f).collect::<Vec<_>>();
    println!(
        "all grains: outer tiles sink {:.5?} cells after waking time, grains beside the far borders drift {:.5?}",
        own(|t| t.sink),
        own(|t| t.drift)
    );
    let sinks: Vec<f32> = traces
        .iter()
        .map(|t| (t.sink - grains[0].sink).abs())
        .collect();
    for ((name, ..), (t, s)) in variants.iter().zip(traces.iter().zip(&sinks)) {
        println!(
            "{name}: woken ground moves {s:.5} cells more, grains beside the border drift {:.5} cells more",
            (t.drift - grains[0].drift).abs()
        );
    }
    let holds = |i: usize| worst[i][0] < limit[0] && worst[i][1] < limit[1] && sinks[i] < SINK;
    for i in [0, 1, 5] {
        assert!(
            holds(i),
            "{}: {:?}, sinks {}",
            variants[i].0,
            worst[i],
            sinks[i]
        );
    }
    assert!(
        !holds(2),
        "unstressed grains pass: {:?}, {}",
        worst[2],
        sinks[2]
    );
    assert!(!holds(4), "a border inside the reach of the load passes");
}

/// Wheel that settles on the bed and then rolls to within three cells of the
/// far border.
const ROLL_RADIUS: f32 = 0.06;
const ROLL_SPEED: f32 = 0.2;
const ROLL_STEPS: u32 = 5250;

struct Rolled {
    height: Vec<f32>,
    /// Place of the grains two cells inside the border before and after.
    beside: Vec<(Vec3, Vec3)>,
}

impl Bed {
    fn with_wheel(seed: u32) -> Self {
        let mut bed = Self::laid(seed);
        let turn = glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let shape = ColliderShape::Cylinder {
            radius: ROLL_RADIUS,
            half_height: WIDTH,
        };
        let at = [0.5 * LENGTH, DEPTH + ROLL_RADIUS, 0.5 * WIDTH];
        bed.sim.colliders = vec![Collider::new(shape, at).with_rotation(turn.to_array())];
        for _ in 0..SETTLE {
            bed.step();
        }
        bed
    }

    fn roll(mut self, how: Wake) -> Rolled {
        if how != Wake::Never {
            self.put_to_rest(FAR, how);
        }
        let border = FAR.end as f32 * TILE;
        let near = |p: &CpuParticle| p.x.x < border && p.x.x >= border - 2.0 * CELL;
        let all = self.sim.particles.iter().enumerate();
        let start: Vec<(usize, Vec3)> = all
            .filter(|(_, p)| near(p))
            .map(|(i, p)| (i, p.x))
            .collect();
        let wheel = &mut self.sim.colliders[0];
        wheel.linear_velocity[0] = ROLL_SPEED;
        wheel.angular_velocity[2] = -ROLL_SPEED / ROLL_RADIUS;
        let mut height = Vec::new();
        for _ in 0..ROLL_STEPS {
            self.step();
            self.sim.colliders[0].position[0] += ROLL_SPEED * DT;
            height.push(self.sim.colliders[0].position[1]);
        }
        let beside = start.iter().map(|(i, x)| (*x, self.sim.particles[*i].x));
        Rolled {
            height,
            beside: beside.collect(),
        }
    }
}

/// Largest height difference of the wheel, and the mean distance between the
/// ends of the same grains beside the border, in cells.
fn rolled_apart(a: &Rolled, b: &Rolled) -> [f32; 2] {
    let height = a.height.iter().zip(&b.height).map(|(p, q)| (p - q).abs());
    let ends = a
        .beside
        .iter()
        .zip(&b.beside)
        .map(|(p, q)| p.1.distance(q.1));
    [
        height.fold(0.0, f32::max) / CELL,
        ends.sum::<f32>() / a.beside.len() as f32 / CELL,
    ]
}

/// Every bed is compared with itself kept as grains. The edge grains earn their
/// place if the wheel is off by more than 0.05 cells without them, or by more
/// than twice as much as with them.
#[test]
#[ignore = "minutes on the CPU"]
fn edge_grains_help_a_wheel_beside_the_border() {
    let beds: Vec<Bed> = std::thread::scope(|s| {
        let all: Vec<_> = (1..=5)
            .map(|seed| s.spawn(move || Bed::with_wheel(seed)))
            .collect();
        all.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let runs: Vec<Rolled> = std::thread::scope(|s| {
        let ways = [Wake::Never, Wake::Stored, Wake::Bare];
        let each = beds.iter().flat_map(|b| ways.map(|how| (b.clone(), how)));
        let all: Vec<_> = each.map(|(b, how)| s.spawn(move || b.roll(how))).collect();
        all.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("bed | with edge grains: wheel, grains beside the border, cells | without");
    let mut pairs = [Vec::new(), Vec::new()];
    for (seed, r) in runs.chunks_exact(3).enumerate() {
        let d = [rolled_apart(&r[0], &r[1]), rolled_apart(&r[0], &r[2])];
        println!(
            "{} | {:.4}, {:.4} | {:.4}, {:.4}",
            seed + 1,
            d[0][0],
            d[0][1],
            d[1][0],
            d[1][1]
        );
        for (p, d) in pairs.iter_mut().zip(d) {
            p.push(d[0]);
        }
    }
    let [with, without] = pairs.map(|p| {
        let mean = p.iter().sum::<f32>() / p.len() as f32;
        let spread = p.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (p.len() - 1) as f32;
        (mean, spread.sqrt())
    });
    println!("wheel, mean and scatter: {with:.4?} with edge grains, {without:.4?} without");
    assert!(without.0 > 0.05 || without.0 > 2.0 * with.0);
}

#[test]
fn held_nodes_carry_a_bed_like_a_floor() {
    let mut cfg = GranularConfig::new([0.0; 3], [0.08, 0.12, 0.02]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    let mut sim = CpuGranular::new(cfg, sand());
    sim.spawn_box([0.0, 0.04, 0.0], [0.08, 0.08, 0.02], [0.0; 3]);
    let mut held = HeldGround::new([0.0; 2], CELL, [8, 2]);
    held.tops.fill(0.04);
    sim.held = Some(held);
    let mut force = 0.0;
    for n in 0..2000 {
        sim.substep(DT, 0.0);
        if n >= 1500 {
            force -= sim.held_impulse.y / DT / 500.0;
        }
    }
    let weight = sim.particles.len() as f32 * cfg.particle_volume() * sand().density * 9.81;
    assert!(
        (force / weight - 1.0).abs() < 0.02,
        "{force} N against {weight} N"
    );
    let low = sim.particles.iter().map(|p| p.x.y).fold(f32::MAX, f32::min);
    assert!(low > 0.035, "a grain sank to {low}");
}
