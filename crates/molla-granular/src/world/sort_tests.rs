//! The sort moves every property of a grain to its new place, bit for bit.

use super::*;
use crate::ground::{GivenGround, GivenSurface, Grain, GroundLayer, LivingConfig, LivingGround};

const NAMES: [&str; 6] = ["x", "v", "C", "F", "stress", "id"];
/// 32-bit words of each property in a grain.
const WORDS: [usize; 6] = [4, 4, 12, 12, 8, 1];

/// Numbers that look random and are the same in every run.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as u32
    }

    /// Any bits but those of infinity and of what is not a number.
    fn finite(&mut self) -> u32 {
        loop {
            let bits = self.next();
            if f32::from_bits(bits).is_finite() {
                return bits;
            }
        }
    }

    fn within(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() as f32 / u32::MAX as f32)
    }
}

fn read(world: &GranularWorld) -> [Vec<u32>; 6] {
    let n = u64::from(world.count);
    let buffers = world.grains.buffers();
    std::array::from_fn(|i| {
        let raw = world.read_buffer(buffers[i], n * 4 * WORDS[i] as u64);
        bytemuck::pod_collect_to_vec(&raw.unwrap())
    })
}

/// The first word that is not where `order` puts it, or else a number for all of them.
fn compare(
    before: &[Vec<u32>; 6],
    after: &[Vec<u32>; 6],
    order: &[u32],
) -> std::result::Result<u64, String> {
    let mut print = 0xcbf2_9ce4_8422_2325u64;
    for (p, w) in WORDS.into_iter().enumerate() {
        for (to, &from) in order.iter().enumerate() {
            for k in 0..w {
                let (is, was) = (after[p][w * to + k], before[p][w * from as usize + k]);
                if is != was {
                    return Err(format!("{} word {k} of grain {from}", NAMES[p]));
                }
                print = (print ^ u64::from(is)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    Ok(print)
}

/// Sorts once and returns the grains before and after and the order.
fn sort(world: &mut GranularWorld, leaving: bool, name: &str) -> [[Vec<u32>; 6]; 2] {
    let before = read(world);
    let sort_len = write_params(world);
    let mut encoder = encoder(world);
    let keys = match leaving {
        true => world.pipelines.leaving.clone(),
        false => world.pipelines.keys.clone(),
    };
    world
        .encode_sort_by(&mut encoder, 0, sort_len, None, &keys)
        .unwrap();
    world.queue.submit(Some(encoder.finish()));
    let keys = words(world, &world.sorter.keys);
    assert!(keys.is_sorted(), "{name}: keys out of order");
    [before, read(world)]
}

fn words(world: &GranularWorld, buffer: &wgpu::Buffer) -> Vec<u32> {
    let raw = world.read_buffer(buffer, 4 * u64::from(world.count));
    bytemuck::pod_collect_to_vec(&raw.unwrap())
}

/// The order the last sort gave, with every grain in it once.
fn order(world: &GranularWorld, name: &str) -> Vec<u32> {
    let order = words(world, &world.sorter.ids);
    let mut seen = vec![false; order.len()];
    for &i in &order {
        assert!(
            !std::mem::replace(&mut seen[i as usize], true),
            "{name}: {i} twice"
        );
    }
    order
}

/// Sorts once, checks every grain and prints a number for all of them.
fn sort_and_check(world: &mut GranularWorld, leaving: bool, name: &str) {
    let [before, after] = sort(world, leaving, name);
    match compare(&before, &after, &order(world, name)) {
        Ok(print) => println!("PRINT {name}: {print:016x}"),
        Err(what) => panic!("{name}: {what}"),
    }
}

fn write(world: &GranularWorld, property: usize, words: &[u32]) {
    let buffer = world.grains.buffers()[property];
    molla_core::gpu_write_buffer!(world.queue, buffer, 0, bytemuck::cast_slice(words));
}

fn places(world: &GranularWorld, draw: &mut Draw) -> Vec<u32> {
    let c = world.config();
    let (lo, hi) = (c.domain_min, c.domain_max);
    (0..world.count)
        .flat_map(|_| {
            let [x, y, z] = std::array::from_fn(|a| draw.within(lo[a], hi[a]).to_bits());
            [x, y, z, draw.finite()]
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn sorting_keeps_every_bit_of_every_grain() {
    let engine = crate::engine().expect("needs a GPU adapter");
    // One grain, fewer and more than a workgroup, a number that fills no workgroup, and worlds
    // without a free place, one of them longer than a bucket of the sort.
    let cases = [
        (1, 64),
        (2, 64),
        (127, 256),
        (128, 256),
        (129, 256),
        (5003, 8192),
        (4099, 4099),
        (40_001, 40_001),
    ];
    for (count, room) in cases {
        let mut cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.6, 0.5]);
        cfg.cell_size = 0.02;
        cfg.max_particles = room;
        let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
        world.count = count;
        let mut draw = Draw(u64::from(count));
        for (p, w) in WORDS.into_iter().enumerate().skip(1) {
            let words: Vec<u32> = (0..w * count as usize).map(|_| draw.finite()).collect();
            write(&world, p, &words);
        }
        // Seven times, so that every buffer has been the spare at least twice.
        for round in 0..7 {
            write(&world, 0, &places(&world, &mut draw));
            let name = format!("{count} of {room}, round {round}");
            sort_and_check(&mut world, false, &name);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn sorting_keeps_frozen_grains_whole_and_puts_them_last() {
    let engine = crate::engine().expect("needs a GPU adapter");
    let cell = 0.02;
    let mut cfg = GranularConfig::new([-0.9, -0.3, -0.9], [0.9, 0.5, 0.9]);
    cfg.cell_size = cell;
    cfg.max_particles = 1 << 19;
    let given = GivenGround {
        surface: GivenSurface::Flat(0.0),
        layers: vec![GroundLayer {
            thickness: 0.05,
            material: MaterialId(0),
            tag: 1,
        }],
        spacing: 0.5 * cell,
        columns: 16,
        grains: 20,
        seed: 7,
    };
    let living = LivingConfig::new(given, cell);
    let mut ground =
        LivingGround::new(&engine, cfg, living, &[GranularMaterial::dry_sand()]).unwrap();
    let ball = ColliderShape::Sphere { radius: 0.05 };
    ground
        .world_mut()
        .set_colliders(&[Collider::new(ball, [0.0, 0.05, 0.0])])
        .unwrap();
    ground.wake().unwrap();
    let world = ground.world_mut();
    let frozen = |world: &GranularWorld| -> Vec<bool> {
        let stress = &read(world)[4];
        let marked = |s: &[u32]| f32::from_bits(s[3]) < 0.0;
        stress.chunks(8).map(marked).collect()
    };
    let before = frozen(world).iter().filter(|f| **f).count();
    assert!(before > 0, "nothing is frozen");
    for round in 0..4 {
        let name = format!("{before} frozen of {}, round {round}", world.count);
        sort_and_check(world, true, &name);
        let now = frozen(world);
        let (move_on, stay) = now.split_at(now.len() - before);
        assert!(
            stay.iter().all(|f| *f) && !move_on.contains(&true),
            "{name}"
        );
        // Turned round, so that the next sort has something to do.
        let grains = read(world);
        for (p, w) in WORDS.into_iter().enumerate() {
            let turned: Vec<u32> = grains[p].chunks(w).rev().flatten().copied().collect();
            write(world, p, &turned);
        }
    }
}

/// Two grains that change places in one property on the card are found, whichever it is.
#[test]
#[ignore = "needs a GPU"]
fn the_check_finds_two_grains_that_changed_places() {
    let engine = crate::engine().expect("needs a GPU adapter");
    let mut cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.6, 0.5]);
    cfg.cell_size = 0.02;
    cfg.max_particles = 8192;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    world.count = 5003;
    let mut draw = Draw(1);
    for (p, w) in WORDS.into_iter().enumerate().skip(1) {
        let words: Vec<u32> = (0..w * 5003).map(|_| draw.finite()).collect();
        write(&world, p, &words);
    }
    write(&world, 0, &places(&world, &mut draw));
    let [before, after] = sort(&mut world, false, "swap");
    let order = order(&world, "swap");
    let right = compare(&before, &after, &order).unwrap();
    for (p, w) in WORDS.into_iter().enumerate() {
        let mut wrong = after[p].clone();
        for k in 0..w {
            wrong.swap(w * 1234 + k, w * 4321 + k);
        }
        write(&world, p, &wrong);
        let now = read(&world);
        let found = compare(&before, &now, &order).expect_err(NAMES[p]);
        assert!(found.starts_with(NAMES[p]), "{found}");
        // The number for a sort is another one too: here each word is taken as right.
        let same: Vec<u32> = (0..5003).collect();
        assert_ne!(compare(&now, &now, &same).unwrap(), right, "{}", NAMES[p]);
        write(&world, p, &after[p]);
        assert_eq!(compare(&before, &read(&world), &order).unwrap(), right);
        println!("FOUND {found}");
    }
}

/// After any number of sorts the grains read back, are drawn, copied and added to in the buffers
/// that hold them then.
#[test]
#[ignore = "needs a GPU"]
fn every_use_finds_the_grains_after_any_number_of_sorts() {
    let engine = crate::engine().expect("needs a GPU adapter");
    for sorts in 0..7 {
        let name = format!("{sorts} sorts");
        let mut cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.6, 0.5]);
        cfg.cell_size = 0.02;
        cfg.max_particles = 8192;
        let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
        let mut draw = Draw(77);
        let mut batch = |n: u32| -> Vec<Particle> {
            (0..n)
                .map(|i| Particle {
                    variation: 0,
                    position: [
                        draw.within(-0.4, 0.4),
                        draw.within(0.1, 0.5),
                        draw.within(-0.4, 0.4),
                    ],
                    velocity: [draw.within(-1.0, 1.0), draw.within(-1.0, 1.0), 0.25],
                    material: MaterialId(0),
                    tag: i % 5,
                    id: 0,
                })
                .collect()
        };
        let (first, second) = (batch(3001), batch(777));
        assert_eq!(world.spawn_particles(&first).unwrap(), 3001);
        for _ in 0..sorts {
            // Turned round, so that every sort moves the grains.
            let grains = read(&world);
            for (p, w) in WORDS.into_iter().enumerate() {
                let turned: Vec<u32> = grains[p].chunks(w).rev().flatten().copied().collect();
                write(&world, p, &turned);
            }
            sort_and_check(&mut world, false, &name);
        }
        assert_eq!(world.spawn_particles(&second).unwrap(), 777, "{name}");

        let all: Vec<&Particle> = first.iter().chain(&second).collect();
        let check = |world: &GranularWorld, when: &str| {
            let there = world.read_particles().unwrap();
            assert_eq!(there.len(), all.len(), "{name}, {when}");
            let places = world.read_positions().unwrap();
            let strain = world.read_strain().unwrap();
            let drawn = world
                .read_buffer(world.position_buffer(), 16 * 3778)
                .unwrap();
            let drawn: &[[f32; 4]] = bytemuck::cast_slice(&drawn);
            let speeds = world
                .read_buffer(world.velocity_buffer(), 16 * 3778)
                .unwrap();
            let speeds: &[[f32; 4]] = bytemuck::cast_slice(&speeds);
            let ids = words(world, world.id_buffer());
            for (i, g) in there.iter().enumerate() {
                let was = all[g.id as usize];
                let same = (g.position, g.velocity, g.tag) == (was.position, was.velocity, was.tag);
                assert!(same, "{name}, {when}: {g:?} was {was:?}");
                assert_eq!(places[i], was.position, "{name}, {when}");
                assert_eq!(drawn[i][..3], was.position, "{name}, {when}");
                assert_eq!(speeds[i][..3], was.velocity, "{name}, {when}");
                assert_eq!(ids[i], g.id, "{name}, {when}");
                assert_eq!((strain[i].plastic, strain[i].volume), (0.0, 1.0), "{name}");
            }
        };
        check(&world, "read back");

        // The copy a step keeps, taken after so many sorts and put back after one more.
        let saved = world.checkpoint();
        keep_copy(&world, saved.count);
        sort(&mut world, false, &name);
        for (p, w) in WORDS.into_iter().enumerate() {
            write(&world, p, &vec![0; w * 3778]);
        }
        world.rewind(saved);
        check(&world, "restored");
    }
}

/// Copies the grains as a step does before it starts.
fn keep_copy(world: &GranularWorld, count: u32) {
    let mut encoder = encoder(world);
    let copy = world.backup.as_ref().expect("a copy");
    encode_copy(&mut encoder, world.grains.buffers(), copy.buffers(), count);
    world.queue.submit(Some(encoder.finish()));
}

fn encoder(world: &GranularWorld) -> wgpu::CommandEncoder {
    let label = Some("granular sort test");
    let what = wgpu::CommandEncoderDescriptor { label };
    world.device.create_command_encoder(&what)
}

/// Sends the parameters of a sort to the card and returns how many places it sorts.
fn write_params(world: &GranularWorld) -> u32 {
    let sort_len = world.count.div_ceil(SORT_BUCKET).max(1) * SORT_BUCKET;
    let sort_len = sort_len.min(world.config.max_particles);
    let p = world.params_at(world.config.max_substep, 0.0, sort_len);
    molla_core::gpu_write_buffer!(world.queue, &world.params, 0, bytemuck::bytes_of(&p));
    sort_len
}

/// Grains taken off the card and put back are the same in every bit, after any number of sorts,
/// and the sort goes on with them.
#[test]
#[ignore = "needs a GPU"]
fn grains_come_back_to_the_card_as_they_left() {
    let engine = crate::engine().expect("needs a GPU adapter");
    for (count, room) in [(1, 64), (5003, 8192), (40_001, 40_001)] {
        let mut cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.6, 0.5]);
        cfg.cell_size = 0.02;
        cfg.max_particles = room;
        let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
        world.count = count;
        let mut draw = Draw(u64::from(count));
        for (p, w) in WORDS.into_iter().enumerate().skip(1) {
            let words: Vec<u32> = (0..w * count as usize).map(|_| draw.finite()).collect();
            write(&world, p, &words);
        }
        let usage = world.grid_usage();
        for round in 0..5 {
            let name = format!("{count} of {room}, away after {round} sorts");
            let before = read(&world);
            let mut calls = 0;
            world
                .off_card(|| {
                    calls += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(calls, 1, "{name}");
            assert_eq!(world.grid_usage(), usage, "{name}");
            for (p, (is, was)) in read(&world).iter().zip(&before).enumerate() {
                assert_eq!(is, was, "{name}: {}", NAMES[p]);
            }
            write(&world, 0, &places(&world, &mut draw));
            sort_and_check(&mut world, false, &name);
        }
        let error = world.off_card(|| Err(Error::Solver("enough".into())));
        assert!(error.unwrap_err().to_string().contains("enough"));
        let after = world.step(1e-3).unwrap_err().to_string();
        assert!(after.contains("not put back"), "{after}");
    }
}

/// One step from the same start, with the grains away before it and without. Where the card
/// repeats itself in every bit, so must the step after a pause; else it lies as close.
#[test]
#[ignore = "needs a GPU"]
fn a_step_after_a_pause_is_the_step_without_one() {
    let engine = crate::engine().expect("needs a GPU adapter");
    let mut cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.6, 0.5]);
    cfg.cell_size = 0.02;
    cfg.max_particles = 1 << 17;
    let make = || GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    // A block of sand in the middle of its fall apart.
    let mut start = make();
    let (low, high) = ([-0.2, 0.0, -0.2], [0.2, 0.3, 0.2]);
    start
        .spawn_box(low, high, MaterialId(0), 0, [0.4, 0.0, 0.1])
        .unwrap();
    start.step(0.1).unwrap();
    let state = read(&start);
    let dt = start.stable_substep();
    for substeps in [1, 40] {
        let run = |pause: bool| {
            let mut world = make();
            world.count = start.count;
            for (p, words) in state.iter().enumerate() {
                write(&world, p, words);
            }
            if pause {
                world.off_card(|| Ok(())).unwrap();
            }
            world.step_substeps(dt, substeps).unwrap();
            let grains = read(&world);
            let ids = &grains[5];
            let mut order: Vec<usize> = (0..ids.len()).collect();
            order.sort_by_key(|&i| ids[i]);
            order
                .into_iter()
                .map(|i| [0, 1, 2].map(|a| f32::from_bits(grains[0][4 * i + a])))
                .collect::<Vec<_>>()
        };
        let gap = |a: &[[f32; 3]], b: &[[f32; 3]]| {
            let far = |(p, q): (&[f32; 3], &[f32; 3])| Vec3::from(*p).distance(Vec3::from(*q));
            a.iter().zip(b).map(far).fold(0.0, f32::max)
        };
        let plain = [run(false), run(false), run(false)];
        let paused = run(true);
        let scatter = gap(&plain[0], &plain[1])
            .max(gap(&plain[0], &plain[2]))
            .max(gap(&plain[1], &plain[2]));
        let away = plain.iter().map(|p| gap(p, &paused)).fold(0.0, f32::max);
        println!(
            "STEP {substeps} substeps, {} grains: without a pause {scatter:.3e} m apart, with one {away:.3e} m from them",
            start.count
        );
        assert!(away <= 2.0 * scatter, "{away} m against {scatter} m");
    }
}

/// A pause that is broken off leaves no room for the grains. A saved state makes it again and goes
/// on as in a new world, bit by bit, also when the pause was broken off twice.
#[test]
#[ignore = "needs a GPU"]
fn a_saved_state_goes_on_after_a_pause_broken_off() {
    let engine = crate::engine().expect("needs a GPU adapter");
    let mut cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.6, 0.5]);
    cfg.cell_size = 0.02;
    cfg.max_particles = 1 << 17;
    let make = || GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    // The active blocks belong to the last step, which a new world has not taken.
    let room = |w: &GranularWorld| GridUsage {
        peak_blocks: 0,
        ..w.grid_usage()
    };
    let mut world = make();
    let (low, high) = ([-0.2, 0.0, -0.2], [0.2, 0.3, 0.2]);
    world
        .spawn_box(low, high, MaterialId(0), 0, [0.4, 0.0, 0.1])
        .unwrap();
    world.step(0.05).unwrap();
    let saved = world.save().unwrap();
    let mut fresh = make();
    fresh.restore(&saved).unwrap();
    let grains = read(&fresh);
    for round in 0..2 {
        world
            .off_card(|| Err(Error::Solver("enough".into())))
            .unwrap_err();
        assert!(world.save().is_err());
        world.restore(&saved).unwrap();
        assert!(read(&world) == grains, "round {round}");
        assert_eq!(world.position_buffer().size(), 16 << 17);
        assert_eq!(room(&world), room(&fresh), "round {round}");
        world.step(0.01).unwrap();
        let places = world.read_positions().unwrap();
        assert_eq!(places.len(), grains[5].len());
        assert!(places.iter().flatten().all(|x| x.is_finite()));
        assert!(read(&world)[0] != grains[0], "round {round}: nothing moved");
    }
}

/// Grains that are put in or wake take up places where others lay before, and none of the
/// movement that those had still to make up for.
#[test]
#[ignore = "needs a GPU"]
fn a_grain_that_wakes_has_nothing_to_make_up_for() {
    let engine = crate::engine().expect("needs a GPU adapter");
    let mut cfg = GranularConfig::new([28.5, 0.0, -0.5], [29.5, 0.6, 0.5]);
    cfg.cell_size = 0.02;
    cfg.max_particles = 64;
    cfg.exact_places = true;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    world.count = 64;
    write(&world, 3, &[1.0e-6f32.to_bits(); 12 * 64]);
    world.count = 0;
    let grain = |id: u32| Grain {
        position: Vec3::new(29.0, 0.3, 0.02 * id as f32),
        stress: glam::Mat3::from_diagonal(Vec3::splat(-500.0)),
        volume_gain: 0.0,
        plastic: 0.0,
        material: 0,
        variation: 0,
        tag: 0,
        id,
    };
    let woken: Vec<_> = (0..20).map(grain).collect();
    world.append_grains(&woken[..10], false).unwrap();
    world.append_grains(&woken[10..], true).unwrap();
    let put_in = Particle {
        position: [29.0, 0.4, 0.0],
        velocity: [0.0; 3],
        material: MaterialId(0),
        variation: 0,
        tag: 0,
        id: 0,
    };
    assert_eq!(world.spawn_particles(&[put_in; 5]).unwrap(), 5);
    let f = &read(&world)[3];
    assert_eq!(f.len(), 12 * 25);
    assert!(f.chunks(4).all(|column| column[3] == 0), "{f:?}");
}
