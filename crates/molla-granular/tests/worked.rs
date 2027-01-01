//! A field whose columns turn into grains and back.

use molla_granular::cpu::CpuGranular;
use molla_granular::ground::{Disturber, Freeze, Worked, WorkedConfig};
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

fn worked(field: Field, change: impl Fn(&mut WorkedConfig)) -> (Worked, Field, CpuGranular) {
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
        Worked::new(&field, config, &sand).unwrap(),
        field,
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
    let (mut w, mut f, mut sim) = worked(field([24, 12]), |_| {});
    let before = columns(&f);
    let total = w.total(&f);
    let near = [tool(0.6, 0.3)];
    for step in 0..60 {
        let tools = if step < 30 { &near[..] } else { &[] };
        w.wake(&mut f, &mut sim, tools).unwrap();
        assert_eq!(w.total(&f), total);
        for _ in 0..40 {
            sim.substep(DT, 0.0);
        }
        w.rest(&mut f, &mut sim, tools, 40.0 * DT).unwrap();
        assert_eq!(w.total(&f), total);
    }
    let counts = w.counts();
    assert!(counts.woken > 0, "{counts:?}");
    assert_eq!(counts.untouched, counts.woken, "{counts:?}");
    assert_eq!(w.awake().count(), 0);
    assert!(columns(&f) == before);
}

#[test]
fn packing_anew_keeps_heights_and_mass() {
    for (name, f) in [("flat", field([24, 12])), ("rutted", rutted())] {
        let (mut w, mut f, mut sim) = worked(f, |_| {});
        let before = columns(&f);
        let total = w.total(&f);
        for round in 1..=10 {
            w.wake(&mut f, &mut sim, &[tool(0.6, 0.3)]).unwrap();
            for _ in 0..40 {
                sim.substep(DT, 0.0);
            }
            w.rest_all(&mut f, &mut sim, true).unwrap();
            assert_eq!(w.total(&f), total);
            if round != 1 && round != 10 {
                continue;
            }
            let after = columns(&f);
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
    let (mut w, mut f, mut sim) = worked(rutted(), |_| {});
    w.wake(&mut f, &mut sim, &[tool(0.6, 0.3)]).unwrap();
    let lane = Column(5 * 24 + 12);
    assert!(w.is_awake(0.625, 0.275));
    w.rest_all(&mut f, &mut sim, true).unwrap();
    let plastic = f.footing(lane).plastic;
    println!("pressed by {:.3} mm after, 30 mm before", 1e3 * plastic);
    assert!((plastic - 0.03).abs() < 0.25 * f64::from(SPACING));
}

/// What a blade did that went through a strip.
struct Pass {
    /// Mean push against its way over every look, N.
    draught: Vec<f64>,
    /// Looks at which blocks woke or rested.
    changes: Vec<usize>,
    field: Field,
    /// Grains held in all looks together.
    held: usize,
    /// Grains that went through the blade higher than a cell above its lower edge.
    through: usize,
}

/// A plain blade drawn through a strip 3 m long and a block wide.
#[derive(Clone, Copy)]
struct Blade {
    speed: f32,
    depth: f32,
    looks: usize,
}

const START: f32 = 0.6;
const LOOK: usize = 40;
/// Look from which on the blade is down and has soil before it.
const STEADY: usize = 80;

fn plough(blade: Blade, seed: u32, everywhere: bool) -> Pass {
    let (mut w, mut f, mut sim) = worked(field([60, 4]), |c| {
        c.walls = [true; 2];
        c.seed = seed;
        c.margin = if everywhere { 10.0 } else { 10.0 * CELL };
    });
    let total = w.total(&f);
    // Five cells thick: grains go through thinner ones.
    let half = [2.5 * CELL, 0.15, 0.2];
    // Side of the blade that a grain within its outline was last on.
    let mut sides = std::collections::HashMap::new();
    let shape = ColliderShape::Box { half_extents: half };
    let mut plate = Collider::new(shape, [START, 0.17, 0.1]);
    let mut pass = Pass {
        draught: Vec::new(),
        changes: Vec::new(),
        field: f.clone(),
        held: 0,
        through: 0,
    };
    let dt = LOOK as f32 * DT;
    for look in 0..blade.looks {
        // It goes down while it drives on.
        let down = plate.position[1] > half[1] - blade.depth;
        plate.linear_velocity = [blade.speed, if down { -0.8 } else { 0.0 }, 0.0];
        let at = plate.position;
        let tools = [Disturber {
            min: std::array::from_fn(|a| at[a] - half[a]),
            max: std::array::from_fn(|a| at[a] + half[a]),
            velocity: plate.linear_velocity,
            load: 0.0,
            load_rate: 0.0,
        }];
        let before = w.counts();
        w.wake(&mut f, &mut sim, &tools).unwrap();
        assert_eq!(w.total(&f), total, "after waking, look {look}");
        pass.held += sim.particles.len();
        sim.colliders = vec![plate];
        let mut push = 0.0;
        for k in 0..LOOK {
            sim.substep(DT, k as f32 * DT);
            push -= f64::from(sim.impulses[0].x);
        }
        pass.draught.push(push / f64::from(dt));
        for a in 0..3 {
            plate.position[a] += plate.linear_velocity[a] * dt;
        }
        for p in &sim.particles {
            let at: [f32; 3] = std::array::from_fn(|a| p.x[a] - plate.position[a]);
            // The grid rounds the lower edge off by a cell.
            if at[1] < CELL - half[1] || at[1] > half[1] || at[2].abs() > half[2] {
                sides.remove(&p.id);
            } else if at[0].abs() > half[0] {
                let ahead = at[0] > 0.0;
                let was = sides.insert(p.id, ahead);
                pass.through += usize::from(was == Some(true) && !ahead);
            }
        }
        w.rest(&mut f, &mut sim, &tools, dt).unwrap();
        assert_eq!(w.total(&f), total, "after resting, look {look}");
        if w.counts() != before {
            pass.changes.push(look);
        }
    }
    println!("{:?}", w.counts());
    w.rest_all(&mut f, &mut sim, true).unwrap();
    assert_eq!(w.total(&f), total);
    pass.field = f.clone();
    pass
}

/// Push and ground of a blade with columns around it against grains everywhere.
fn compare(blade: Blade, seed: u32) {
    let (all, some) = std::thread::scope(|s| {
        let all = s.spawn(|| plough(blade, seed, true));
        let some = plough(blade, seed, false);
        (all.join().unwrap(), some)
    });
    let steady = (blade.looks - STEADY) as f64;
    let mean = |p: &Pass| p.draught[STEADY..].iter().sum::<f64>() / steady;
    let (a, b) = (mean(&all), mean(&some));
    let off = b / a - 1.0;
    let pair = |p: &Pass, k: usize| 0.5 * (p.draught[k] + p.draught[k + 1]);
    let worst = (STEADY..blade.looks - 1)
        .filter(|k| some.changes.iter().any(|c| (*k..=k + 2).contains(&(c + 1))))
        .map(|k| (pair(&some, k) - pair(&all, k)).abs() / a)
        .fold(0.0, f64::max);
    let end = START + blade.speed * (blade.looks * LOOK) as f32 * DT;
    // behind the blade, before it, and both
    let mut ground = [(0.0, 0); 3];
    for c in (0..240).map(Column) {
        let x = all.field.position(c)[0] as f32;
        if (x - end).abs() < 0.15 {
            continue;
        }
        let d = (some.field.surface(c) - all.field.surface(c)) / f64::from(SPACING);
        for part in [usize::from(x > end), 2] {
            ground[part].0 += d * d;
            ground[part].1 += 1;
        }
    }
    let [behind, ahead, ground] = ground.map(|(sum, n)| (sum / f64::from(n)).sqrt());
    let held = some.held as f64 / all.held as f64;
    println!(
        "push {a:.1} N with grains everywhere, {b:.1} N with columns: {:+.2} %",
        100.0 * off
    );
    println!(
        "20 ms means at a change off by {:.2} % of it at most",
        100.0 * worst
    );
    println!("ground off by {behind:.3} spacings behind, {ahead:.3} ahead, {ground:.3} in all");
    println!("{:.0} % of the grains", 100.0 * held);
    assert!(off.abs() < 0.03, "{off}");
    assert!(worst < 0.1, "{worst}");
    assert!(ground < 0.25, "{ground}");
    assert!(held < 0.8, "{held}");
    assert_eq!((all.through, some.through), (0, 0), "through the blade");
}

#[test]
#[ignore = "minutes"]
fn a_blade_feels_no_seam() {
    let blade = Blade {
        speed: 0.6,
        depth: 0.08,
        looks: 250,
    };
    compare(blade, 1);
}

#[test]
#[ignore = "minutes"]
fn a_fast_shallow_blade_feels_no_seam() {
    let blade = Blade {
        speed: 1.0,
        depth: 0.05,
        looks: 150,
    };
    compare(blade, 3);
}

/// Presses a plate 10 mm into woken ground and lifts it, twice; in between the ground turns into
/// columns and back. Returns the depths at which the push reached 600 N.
fn press_twice() -> [f32; 2] {
    let (mut w, mut f, mut sim) = worked(field([24, 4]), |c| {
        c.walls = [true; 2];
        c.margin = 10.0;
    });
    let half = [0.1, 0.1, 0.2];
    let shape = ColliderShape::Box { half_extents: half };
    let near = [tool(0.6, 0.1)];
    let (speed, limit) = (0.05, 600.0);
    let mut out = [0.0; 2];
    for out in &mut out {
        w.wake(&mut f, &mut sim, &near).unwrap();
        let (mut low, mut before) = (0.0, [0.0; 2]);
        for (way, until) in [(-1.0, -0.01), (1.0, 0.03)] {
            while (until - low) * way > 0.0 {
                let mut plate = Collider::new(shape, [0.6, low + half[1], 0.1]);
                plate.linear_velocity = [0.0, way * speed, 0.0];
                sim.colliders = vec![plate];
                let mut push = 0.0;
                for k in 0..LOOK {
                    sim.substep(DT, k as f32 * DT);
                    push += sim.impulses[0].y;
                }
                push /= LOOK as f32 * DT;
                low += way * speed * LOOK as f32 * DT;
                if *out == 0.0 && push > limit {
                    let share = (limit - before[1]) / (push - before[1]);
                    *out = -(before[0] + share * (low - before[0]));
                }
                before = [low, push];
            }
        }
        w.rest_all(&mut f, &mut sim, true).unwrap();
    }
    out
}

#[test]
#[ignore = "minutes"]
fn woken_ground_carries_a_plate_as_given_ground_does() {
    let [given, woken] = press_twice();
    let [a, b] = [given, woken].map(|d| 1e3 * d);
    println!("600 N at {a:.2} mm in given ground, at {b:.2} mm in ground that was packed");
    assert!((woken / given - 1.0).abs() < 0.05, "{given} {woken}");
}

/// Soil that has crumbled takes its density from the grid, also right beside columns at rest.
#[test]
fn crumbled_soil_beside_columns_stands_still() {
    let (mut w, mut f, mut sim) = worked(field([24, 12]), |_| {});
    sim.materials[0] = GranularMaterial {
        cohesion: 2000.0,
        tensile_strength: 500.0,
        tear_strain: Some(0.5),
        loose_density: Some(0.8),
        ..sim.materials[0]
    };
    w.wake(&mut f, &mut sim, &[tool(0.6, 0.3)]).unwrap();
    for p in &mut sim.particles {
        p.plastic = 1.0;
    }
    let places: Vec<_> = sim.particles.iter().map(|p| p.x).collect();
    for _ in 0..2000 {
        sim.substep(DT, 0.0);
    }
    let ways = sim.particles.iter().zip(&places);
    let way = ways.map(|(p, x)| p.x.distance(*x)).fold(0.0, f32::max);
    println!("farthest way of a grain {:.4} cells", way / CELL);
    assert!(way < w.config().still * CELL, "{} cells", way / CELL);
}

/// Firm soil with 3 kPa of cohesion, which crumbles.
fn firm() -> GranularMaterial {
    GranularMaterial {
        youngs: 2e6,
        cohesion: 3000.0,
        tensile_strength: 1000.0,
        tear_strain: Some(0.5),
        loose_density: Some(0.8),
        ..GranularMaterial::dry_sand()
    }
}

/// Firm soil in a short strip, crumbled or not, that turned into columns and back `times` times.
/// Returns its mean push on a blade, N, and the heights of its columns before that.
fn shear(crumbled: bool, times: usize) -> (f64, Vec<f64>) {
    let (mut w, mut f, mut sim) = worked(field([24, 4]), |c| {
        c.walls = [true; 2];
        c.margin = 10.0;
    });
    sim.materials[0] = firm();
    let near = [tool(0.6, 0.1)];
    w.wake(&mut f, &mut sim, &near).unwrap();
    if crumbled {
        for p in &mut sim.particles {
            p.plastic = 1.0;
        }
    }
    let mut heights = Vec::new();
    for _ in 0..times {
        for _ in 0..LOOK {
            sim.substep(DT, 0.0);
        }
        w.rest_all(&mut f, &mut sim, true).unwrap();
        heights = (0..96).map(|c| f.surface(Column(c))).collect();
        w.wake(&mut f, &mut sim, &near).unwrap();
    }
    let half = [2.5 * CELL, 0.15, 0.2];
    let shape = ColliderShape::Box { half_extents: half };
    let mut plate = Collider::new(shape, [0.3, 0.17, 0.1]);
    let (mut push, mut n) = (0.0, 0);
    for look in 0..80 {
        let down = plate.position[1] > half[1] - 0.08;
        plate.linear_velocity = [0.5, if down { -0.8 } else { 0.0 }, 0.0];
        sim.colliders = vec![plate];
        for k in 0..LOOK {
            sim.substep(DT, k as f32 * DT);
            if look >= 30 {
                push -= f64::from(sim.impulses[0].x);
                n += 1;
            }
        }
        for a in 0..3 {
            plate.position[a] += plate.linear_velocity[a] * LOOK as f32 * DT;
        }
    }
    (push / (f64::from(n) * f64::from(DT)), heights)
}

#[test]
#[ignore = "minutes"]
fn crumbled_and_firm_soil_stay_what_they_are() {
    let (loose, _) = shear(true, 0);
    let (firm, _) = shear(false, 0);
    println!("push {firm:.0} N in firm soil, {loose:.0} N once it has crumbled");
    assert!(firm > 1.3 * loose);
    for (crumbled, given) in [(true, loose), (false, firm)] {
        let (push, heights) = shear(crumbled, 10);
        let off = heights.iter().map(|h| h.abs() / f64::from(SPACING));
        let (sum, worst) = off.fold((0.0, 0.0f64), |(s, w), h| (s + h, w.max(h)));
        let mean = sum / heights.len() as f64;
        println!("crumbled {crumbled}: {push:.0} N after ten times as columns");
        println!("height off by {mean:.3} spacings, {worst:.3} at most");
        assert!((push / given - 1.0).abs() < 0.05, "{push} {given}");
        assert!(mean < 0.05 && worst < 0.25, "{mean} {worst}");
    }
}

/// Needs the frozen grains under the floor.
#[test]
fn crumbled_soil_keeps_its_height() {
    for alone in [false, true] {
        let (mut w, mut f, mut sim) = worked(field([24, if alone { 4 } else { 12 }]), |c| {
            if alone {
                c.walls = [true; 2];
                c.margin = 10.0;
            }
        });
        sim.materials[0] = firm();
        let near = [tool(0.6, if alone { 0.1 } else { 0.3 })];
        w.wake(&mut f, &mut sim, &near).unwrap();
        w.rest_all(&mut f, &mut sim, true).unwrap();
        w.wake(&mut f, &mut sim, &near).unwrap();
        assert!(sim.particles.iter().all(|p| p.plastic == 0.0));
        for p in &mut sim.particles {
            p.plastic = 1.0;
        }
        let all = (0..(f.size()[0] * f.size()[1]) as u32).map(Column);
        let woken: Vec<Column> = all.filter(|c| f.is_dug(*c)).collect();
        for _ in 0..10 {
            for _ in 0..LOOK {
                sim.substep(DT, 0.0);
            }
            w.rest_all(&mut f, &mut sim, true).unwrap();
            w.wake(&mut f, &mut sim, &near).unwrap();
            assert!(sim.particles.iter().all(|p| p.plastic > 0.0));
        }
        w.rest_all(&mut f, &mut sim, true).unwrap();
        let off = woken
            .iter()
            .map(|c| f.surface(*c).abs() / f64::from(SPACING));
        let (sum, worst) = off.fold((0.0, 0.0f64), |(s, w), h| (s + h, w.max(h)));
        let mean = sum / woken.len() as f64;
        println!("height off by {mean:.3} spacings, {worst:.3} at most");
        assert!(mean < 0.05 && worst < 0.25, "{mean} {worst}");
    }
}

#[test]
fn a_grain_that_rolled_onto_ground_at_rest_comes_back() {
    let (mut w, mut f, mut sim) = worked(field([24, 12]), |_| {});
    let total = f.total();
    w.wake(&mut f, &mut sim, &[tool(0.6, 0.3)]).unwrap();
    let far = f.nearest(0.12, 0.32).unwrap();
    assert!(!f.is_dug(far));
    let before = f.units(far);
    sim.particles[0].x = glam::Vec3::new(0.12, 0.01, 0.32);
    assert_eq!(w.total(&f), total);
    w.rest_all(&mut f, &mut sim, false).unwrap();
    assert!(sim.particles.is_empty());
    assert_eq!(f.total(), total);
    assert_eq!(f.units(far), before + u64::from(w.grain_units()));
    assert_eq!(f.crumbled(far), u64::from(w.grain_units()));
}

/// Blocks that are still grains one frame after all of them were set off at `speed`.
fn awake_after_a_frame(freeze: Option<Freeze>, speed: f32, beside: bool) -> usize {
    let (mut w, mut f, mut sim) = worked(field([24, 12]), |c| c.freeze = freeze);
    let total = w.total(&f);
    let near = [tool(0.6, 0.3)];
    w.wake(&mut f, &mut sim, &near).unwrap();
    for p in &mut sim.particles {
        p.v = glam::Vec3::X * speed;
    }
    sim.substep(DT, 0.0);
    let tools = if beside { &near[..] } else { &[] };
    w.rest(&mut f, &mut sim, tools, 1.0 / 60.0).unwrap();
    assert_eq!(w.total(&f), total);
    w.awake().count()
}

#[test]
fn slow_soil_away_from_the_tool_freezes() {
    let freeze = Some(Freeze {
        distance: 0.1,
        speed: 0.05,
    });
    assert_eq!(awake_after_a_frame(freeze, 0.02, false), 0);
    assert!(awake_after_a_frame(None, 0.02, false) > 0);
    assert!(awake_after_a_frame(freeze, 0.5, false) > 0);
    assert!(awake_after_a_frame(freeze, 0.02, true) > 0);
}

/// Drops a grain at 3 m/s on ground at rest 0.6 m from the tool. Returns how many blocks it wakes.
fn woken_by_a_grain(reach: f32) -> usize {
    let (mut w, mut f, mut sim) = worked(field([24, 12]), |c| c.reach = reach);
    let near = [tool(0.3, 0.3)];
    w.wake(&mut f, &mut sim, &near).unwrap();
    let before = w.awake().count();
    sim.particles[0].x = glam::Vec3::new(0.92, 0.01, 0.32);
    sim.particles[0].v = glam::Vec3::NEG_Y * 3.0;
    for _ in 0..30 {
        for _ in 0..8 {
            sim.substep(DT, 0.0);
        }
        w.rest(&mut f, &mut sim, &near, 8.0 * DT).unwrap();
        w.wake(&mut f, &mut sim, &near).unwrap();
    }
    w.awake().count() - before
}

#[test]
fn grains_wake_no_ground_beyond_the_reach_of_a_tool() {
    assert!(woken_by_a_grain(f32::INFINITY) > 0);
    assert_eq!(woken_by_a_grain(0.2), 0);
}

#[test]
fn a_grain_that_lies_out_of_reach_becomes_part_of_its_column() {
    let (mut w, mut f, mut sim) = worked(field([24, 12]), |c| {
        c.reach = 0.2;
        c.freeze = Some(Freeze {
            distance: 0.2,
            speed: 0.05,
        });
    });
    let near = [tool(0.3, 0.3)];
    w.wake(&mut f, &mut sim, &near).unwrap();
    let total = w.total(&f);
    let far = f.nearest(0.92, 0.32).unwrap();
    let (units, grains) = (f.units(far), sim.particles.len());
    sim.particles[0].x = glam::Vec3::new(0.92, 0.01, 0.32);
    sim.particles[0].v = glam::Vec3::ZERO;
    for _ in 0..20 {
        w.rest(&mut f, &mut sim, &near, 1.0 / 60.0).unwrap();
        assert_eq!(w.total(&f), total);
    }
    assert_eq!(sim.particles.len(), grains - 1);
    assert_eq!(f.units(far), units + u64::from(w.grain_units()));
}

/// The solver is given only the ground near the grains, and all of it once one flew farther.
#[test]
fn a_grain_that_flies_far_lands_on_the_ground() {
    let (mut w, mut f, mut sim) = worked(field([120, 12]), |c| c.reach = 0.2);
    let near = [tool(0.6, 0.3)];
    w.wake(&mut f, &mut sim, &near).unwrap();
    let known = sim.held.as_ref().unwrap().size[0];
    assert!(known < 240, "{known} cells");
    sim.particles[0].x = glam::Vec3::new(5.0, 0.06, 0.32);
    sim.particles[0].v = glam::Vec3::ZERO;
    for round in 0..100 {
        w.wake(&mut f, &mut sim, &near).unwrap();
        if round > 0 {
            assert_eq!(sim.held.as_ref().unwrap().size[0], 240, "round {round}");
        }
        for _ in 0..20 {
            sim.substep(DT, 0.0);
        }
        w.rest(&mut f, &mut sim, &near, 20.0 * DT).unwrap();
    }
    let there: Vec<f32> = sim
        .particles
        .iter()
        .filter(|p| p.x.x > 4.0)
        .map(|p| p.x.y)
        .collect();
    assert_eq!(there.len(), 1);
    println!("the grain lies at {:.4} m", there[0]);
    assert!(there[0] > -0.01, "{} m", there[0]);
}
