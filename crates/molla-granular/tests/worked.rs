//! A field whose columns turn into grains and back.

use molla_granular::cpu::CpuGranular;
use molla_granular::ground::{Disturber, Worked, WorkedConfig};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial};
use molla_terrain::{Column, Field, Ground, Layer, Surface};

const WIDE: f64 = 0.05;
const CELL: f32 = 0.025;
const SPACING: f32 = 0.0125;
const FLOOR: f64 = -0.2;
const DT: f32 = 2.5e-4;

fn field(size: [usize; 2]) -> Field {
    let layer = Layer {
        thickness: 0.6,
        density: 1600.0,
        loose_density: 1450.0,
        kind: 0,
    };
    let ground = Ground {
        surface: Surface::Flat(0.0),
        layers: vec![layer],
    };
    Field::new([0.5 * WIDE; 2], WIDE, size, ground).unwrap()
}

fn worked(field: Field, change: impl Fn(&mut WorkedConfig)) -> (Worked, CpuGranular) {
    let [nx, nz] = field.size().map(|n| (n as f64 * WIDE) as f32);
    let sand = GranularMaterial::dry_sand();
    let mut config = WorkedConfig::new(CELL, SPACING, FLOOR);
    config.block = 4;
    config.margin = 0.1;
    change(&mut config);
    let mut solver = GranularConfig::new([0.0, -0.3, 0.0], [nx, 0.4, nz])
        .with_grain_spacing(SPACING)
        .with_mirror(2, 0)
        .with_mirror(2, 1);
    solver.cell_size = CELL;
    solver.max_particles = 1_000_000;
    (
        Worked::new(field, config, &sand).unwrap(),
        CpuGranular::new(solver, sand),
    )
}

fn tool(x: f32, z: f32) -> Disturber {
    Disturber {
        min: [x - 0.05, -0.05, z - 0.05],
        max: [x + 0.05, 0.1, z + 0.05],
        velocity: [0.0; 3],
        load: 0.0,
        load_rate: 0.0,
    }
}

fn columns(f: &Field) -> Vec<[f64; 6]> {
    let all = (0..(f.size()[0] * f.size()[1]) as u32).map(Column);
    all.map(|c| {
        let p = f.footing(c);
        let units = f.units(c) as f64;
        [units, f.surface(c), f.cover(c), p.level, p.plastic, p.creep]
    })
    .collect()
}

/// Presses a lane into the field and heaps loose soil beside it.
fn rutted() -> Field {
    let mut f = field([24, 12]);
    for c in 0..24 * 12u32 {
        match c / 24 {
            5 | 6 => f.press(Column(c), 0.03).unwrap(),
            4 | 7 => f.add(Column(c), 190_000, 0).unwrap(),
            _ => {}
        }
    }
    f
}

#[test]
fn soil_that_no_tool_moves_rests_as_it_was() {
    let (mut w, mut sim) = worked(field([24, 12]), |_| {});
    let before = columns(w.field());
    let total = w.total();
    let near = [tool(0.6, 0.3)];
    for step in 0..60 {
        let tools = if step < 30 { &near[..] } else { &[] };
        w.wake(&mut sim, tools).unwrap();
        assert_eq!(w.total(), total);
        for _ in 0..40 {
            sim.substep(DT, 0.0);
        }
        w.rest(&mut sim, tools, 40.0 * DT).unwrap();
        assert_eq!(w.total(), total);
    }
    let counts = w.counts();
    assert!(counts.woken > 0, "{counts:?}");
    assert_eq!(counts.untouched, counts.woken, "{counts:?}");
    assert_eq!(w.awake().count(), 0);
    assert!(columns(w.field()) == before);
}

#[test]
fn packing_anew_keeps_heights_and_mass() {
    for (name, f) in [("flat", field([24, 12])), ("rutted", rutted())] {
        let (mut w, mut sim) = worked(f, |_| {});
        let before = columns(w.field());
        let total = w.total();
        for round in 1..=10 {
            w.wake(&mut sim, &[tool(0.6, 0.3)]).unwrap();
            for _ in 0..40 {
                sim.substep(DT, 0.0);
            }
            w.rest_all(&mut sim, true).unwrap();
            assert_eq!(w.total(), total);
            if round != 1 && round != 10 {
                continue;
            }
            let after = columns(w.field());
            let off: Vec<f64> = before
                .iter()
                .zip(&after)
                .map(|(a, b)| (b[1] - a[1]).abs() / f64::from(SPACING))
                .collect();
            let worst = off.iter().copied().fold(0.0, f64::max);
            let mean = off.iter().sum::<f64>() / (w.counts().packed * 16 / round) as f64;
            println!("{name}, {round} times: mean {mean:.4}, worst {worst:.4} spacings");
            assert!(mean < 0.05 && worst < 0.25, "{name}: {mean} {worst}");
        }
    }
}

#[test]
fn pressed_soil_stays_pressed() {
    let (mut w, mut sim) = worked(rutted(), |_| {});
    w.wake(&mut sim, &[tool(0.6, 0.3)]).unwrap();
    let lane = Column(5 * 24 + 12);
    assert!(w.is_awake(0.625, 0.275));
    w.rest_all(&mut sim, true).unwrap();
    let plastic = w.field().footing(lane).plastic;
    println!("pressed by {:.3} mm after, 30 mm before", 1e3 * plastic);
    assert!((plastic - 0.03).abs() < 0.25 * f64::from(SPACING));
}

/// What a blade did that went through a strip.
struct Pass {
    /// Mean push along x over every look, N.
    draught: Vec<f64>,
    /// Looks at which blocks woke or rested.
    changes: Vec<usize>,
    field: Field,
    most: usize,
}

const SPEED: f32 = 0.6;
const DEPTH: f32 = 0.08;
const START: f32 = 0.6;
const LOOK: usize = 40;
const LOOKS: usize = 250;

/// Draws a plain blade, 8 cm deep, through a strip 3 m long and a block wide.
fn plough(change: impl Fn(&mut WorkedConfig)) -> Pass {
    let (mut w, mut sim) = worked(field([60, 4]), |c| {
        c.walls = [true; 2];
        c.margin = 10.0 * CELL;
        change(c);
    });
    let total = w.total();
    let half = [0.03, 0.15, 0.2];
    let mut blade = Collider::new(
        ColliderShape::Box { half_extents: half },
        [START, 0.17, 0.1],
    );
    let mut pass = Pass {
        draught: Vec::new(),
        changes: Vec::new(),
        field: w.field().clone(),
        most: 0,
    };
    let dt = LOOK as f32 * DT;
    for look in 0..LOOKS {
        // It goes down while it drives on.
        let down = blade.position[1] > half[1] - DEPTH;
        blade.linear_velocity = [SPEED, if down { -0.8 } else { 0.0 }, 0.0];
        let at = blade.position;
        let tools = [Disturber {
            min: std::array::from_fn(|a| at[a] - half[a]),
            max: std::array::from_fn(|a| at[a] + half[a]),
            velocity: blade.linear_velocity,
            load: 0.0,
            load_rate: 0.0,
        }];
        let before = w.counts();
        w.wake(&mut sim, &tools).unwrap();
        assert_eq!(w.total(), total, "after waking, look {look}");
        pass.most = pass.most.max(sim.particles.len());
        if look % 25 == 0 {
            println!("look {look}: {} grains", sim.particles.len());
        }
        sim.colliders = vec![blade];
        let mut push = 0.0;
        for k in 0..LOOK {
            sim.substep(DT, k as f32 * DT);
            push -= f64::from(sim.impulses[0].x);
        }
        pass.draught.push(push / f64::from(dt));
        for a in 0..3 {
            blade.position[a] += blade.linear_velocity[a] * dt;
        }
        w.rest(&mut sim, &tools, dt).unwrap();
        assert_eq!(w.total(), total, "after resting, look {look}");
        if w.counts() != before {
            pass.changes.push(look);
        }
    }
    println!(
        "{:?}, {} awake at the end, at most {} grains",
        w.counts(),
        w.awake().count(),
        pass.most
    );
    w.rest_all(&mut sim, true).unwrap();
    assert_eq!(w.total(), total);
    pass.field = w.field().clone();
    pass
}

#[test]
#[ignore = "minutes"]
fn a_blade_feels_no_seam() {
    let margin = std::env::var("MARGIN").map_or(10.0, |v| v.parse().unwrap());
    let (all, some) = std::thread::scope(|s| {
        let all = s.spawn(|| plough(|c| c.margin = 10.0));
        let some = plough(|c| c.margin = margin * CELL);
        (all.join().unwrap(), some)
    });
    let steady = 80..LOOKS;
    let mean = |p: &Pass| p.draught[steady.clone()].iter().sum::<f64>() / steady.len() as f64;
    let (a, b) = (mean(&all), mean(&some));
    println!(
        "draught {a:.2} N all grains, {b:.2} N with columns: {:.2} %",
        100.0 * (b / a - 1.0)
    );
    let pair = |p: &Pass, k: usize| 0.5 * (p.draught[k] + p.draught[k + 1]);
    let (mut worst, mut calm) = (0.0f64, 0.0f64);
    for k in steady.start..LOOKS - 1 {
        let off = (pair(&some, k) - pair(&all, k)).abs() / a;
        if some.changes.iter().any(|c| (k..=k + 2).contains(&(c + 1))) {
            worst = worst.max(off);
        } else {
            calm = calm.max(off);
        }
    }
    println!("20 ms means off by {worst:.4} at most at a change, {calm:.4} elsewhere");
    let end = START + SPEED * LOOKS as f32 * LOOK as f32 * DT;
    let (mut sum, mut n, mut high) = (0.0, 0, 0.0f64);
    for c in (0..240).map(Column) {
        let x = all.field.position(c)[0] as f32;
        if (x - end).abs() < 0.15 {
            continue;
        }
        let off = (some.field.surface(c) - all.field.surface(c)) / f64::from(SPACING);
        sum += off * off;
        high = high.max(off.abs());
        n += 1;
    }
    let off = (sum / f64::from(n)).sqrt();
    println!("ground off by {off:.3} spacings, {high:.3} at most");
    assert!((b / a - 1.0).abs() < 0.03 && worst < 0.1);
    assert!(off < 0.25);
}

#[test]
#[ignore = "draft"]
fn draft_pass() {
    let var = |n: &str, d: f32| std::env::var(n).map_or(d, |v| v.parse().unwrap());
    let p = plough(|c| {
        c.margin = var("MARGIN", 10.0) * CELL;
        c.seed = var("SEED", 1.0) as u32;
        c.rest_time = var("REST", 0.25);
        c.reserve = var("RESERVE", 2.0) * CELL;
        c.push_share = Some(var("SHARE", 0.1));
    });
    let mut out = format!("{:?}\n{:?}\n", p.draught, p.changes);
    let h: Vec<f64> = (0..240).map(|c| p.field.surface(Column(c))).collect();
    out += &format!("{h:?}\n");
    std::fs::write(std::env::var("OUT").unwrap(), out).unwrap();
}

/// A plate stands still against the side of freshly woken ground, 8 cm high.
#[test]
#[ignore = "draft"]
fn draft_stand() {
    let f = field([24, 4]);
    let layer = f.density(Column(0));
    let heights = (0..96).map(|c| if c % 24 < 8 { -0.08 } else { 0.0 });
    let ground = Ground {
        surface: Surface::Every(heights.collect()),
        layers: vec![Layer { thickness: 0.6, density: layer, loose_density: 1450.0, kind: 0 }],
    };
    let f = Field::new([0.5 * WIDE; 2], WIDE, [24, 4], ground).unwrap();
    let (mut w, mut sim) = worked(f, |c| {
        c.walls = [true; 2];
        c.margin = 10.0;
    });
    let shape = ColliderShape::Box { half_extents: [0.1, 0.15, 0.2] };
    let plate = Collider::new(shape, [0.3, 0.0701, 0.1]);
    w.wake(&mut sim, &[tool(0.6, 0.1)]).unwrap();
    sim.colliders = vec![plate];
    for look in 0..100 {
        let mut push = 0.0;
        for _ in 0..LOOK {
            sim.substep(DT, 0.0);
            push -= sim.impulses[0].x;
        }
        if look < 10 || look % 10 == 9 {
            println!("{:.2} s: {:.2} N", (look + 1) as f32 * 0.01, push / (LOOK as f32 * DT));
        }
    }
}
