//! A thin blade in sand on the reference solver: nothing passes it, its two faces do not feel each
//! other, and the force on it is the momentum the sand lost.
use glam::Vec3;
use molla_granular::cpu::{CpuGranular, CpuParticle};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial};

const CELL: f32 = 0.02;
/// Half the thickness of the blades: 8 mm in cells of 20 mm.
const HALF: f32 = 0.004;

/// A column four cells wide and deep with mirror planes on all sides, `size` along x and y.
fn sim(size: [f32; 2], mirror_x: bool, material: GranularMaterial) -> CpuGranular {
    let mut cfg = GranularConfig::new([0.0; 3], [size[0], size[1], 4.0 * CELL])
        .with_mirror(2, 0)
        .with_mirror(2, 1);
    if mirror_x {
        cfg = cfg.with_mirror(0, 0).with_mirror(0, 1);
    }
    cfg.cell_size = CELL;
    CpuGranular::new(cfg, material)
}

/// A thin box with its short side along `axis`, wider than every tube.
fn blade(axis: usize, at: [f32; 3]) -> Collider {
    let mut half = [2.0; 3];
    half[axis] = HALF;
    Collider::new(ColliderShape::Box { half_extents: half }, at).with_thin(true)
}

/// Run for `seconds` with the colliders moving at their speeds; the mean force the sand puts on
/// each over the part after `from`.
fn run(sim: &mut CpuGranular, seconds: f32, from: f32) -> Vec<Vec3> {
    let speed = sim
        .colliders
        .iter()
        .map(|c| Vec3::from(c.linear_velocity).length())
        .fold(1.0, f32::max);
    let cell = sim.config.cell_size;
    let dt = sim.config.cfl * cell / (sim.materials[0].wave_speed() + speed);
    let n = (seconds / dt).ceil() as usize;
    let dt = seconds / n as f32;
    let mut total = vec![Vec3::ZERO; sim.colliders.len()];
    let mut time = 0.0;
    for k in 0..n {
        sim.substep(dt, 0.0);
        for c in &mut sim.colliders {
            c.position = (Vec3::from(c.position) + Vec3::from(c.linear_velocity) * dt).to_array();
        }
        if k as f32 * dt >= from {
            time += dt;
            for (t, i) in total.iter_mut().zip(&sim.impulses) {
                *t += *i;
            }
        }
    }
    total.iter().map(|t| *t / time).collect()
}

fn grain_mass(sim: &CpuGranular) -> f32 {
    sim.materials[0].density * sim.config.particle_volume()
}

fn momentum(sim: &CpuGranular) -> Vec3 {
    let v: Vec3 = sim.particles.iter().map(|p| p.v).sum();
    v * grain_mass(sim)
}

/// Sand six cells deep at rest on a thin plate, `friction` against it, dragged at `drag` in its
/// own plane; the mean force on the plate and the weight of the sand.
fn pile_on_a_plate(friction: f32, drag: f32) -> (Vec3, f32) {
    let mut s = sim(
        [4.0 * CELL, 24.0 * CELL],
        true,
        GranularMaterial::dry_sand(),
    );
    let y = 5.3 * CELL;
    s.spawn_box(
        [0.0, y + HALF, 0.0],
        [4.0 * CELL, y + HALF + 6.0 * CELL, 4.0 * CELL],
        [0.0; 3],
    );
    s.colliders = vec![
        blade(1, [0.0, y, 0.0])
            .with_friction(friction)
            .with_velocity([drag, 0.0, 0.0], [0.0; 3]),
    ];
    let weight = s.particles.len() as f32 * grain_mass(&s) * 9.81;
    let mut force = Vec3::ZERO;
    for part in 0..20 {
        let before = s.returned;
        let mean = run(&mut s, 0.1, 0.0)[0];
        let dt = s.config.cfl * CELL / (s.materials[0].wave_speed() + 1.0);
        let back = (s.returned - before) as f32 * dt / 0.1;
        let fastest = s.particles.iter().map(|p| p.v.length()).fold(0.0, f32::max);
        println!(
            "PILE mu {friction} drag {drag} t {:.1} force/weight {:.4} {:.4} fastest {fastest:.2e} m/s put back per step {back:.2} of {}",
            0.1 * (part + 1) as f32,
            mean.x / weight,
            mean.y / weight,
            s.particles.len()
        );
        if part >= 10 {
            force += 0.1 * mean;
        }
    }
    assert!(s.particles.iter().all(|p| p.x.y > y));
    (force, weight)
}

/// Angular momentum of the grains about the world origin along z, with the spin each carries.
fn spin(sim: &CpuGranular) -> f32 {
    let d = 0.25 * CELL * CELL;
    let l = |p: &CpuParticle| p.x.cross(p.v).z + d * (p.c.x_axis.y - p.c.y_axis.x);
    sim.particles.iter().map(l).sum::<f32>() * grain_mass(sim)
}

#[test]
fn a_thin_plate_carries_the_weight_of_the_sand_on_it() {
    let (force, weight) = pile_on_a_plate(0.5, 0.0);
    let ratio = -force.y / weight;
    assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
}

#[test]
fn a_dragged_plate_feels_its_own_friction_once() {
    let (smooth, _) = pile_on_a_plate(0.0, 0.5);
    let ratio = smooth.x.abs() / -smooth.y;
    assert!(ratio < 0.01, "smooth {ratio}");
    let mu = 0.3;
    let (rough, weight) = pile_on_a_plate(mu, 0.5);
    let ratio = -rough.x / -rough.y;
    let load = -rough.y / weight;
    assert!((load - 1.0).abs() < 0.01, "rough {load} of the weight");
    assert!((ratio / mu - 1.0).abs() < 0.05, "rough {ratio}");
}

#[test]
fn a_blade_lifted_off_cohesive_soil_is_not_held() {
    let mut soil = GranularMaterial::dry_sand();
    soil.cohesion = 2e3;
    soil.tensile_strength = 1e3;
    let mut s = sim([4.0 * CELL, 10.0 * CELL], true, soil);
    let top = 4.0 * CELL;
    s.spawn_box([0.0; 3], [4.0 * CELL, top, 4.0 * CELL], [0.0; 3]);
    s.colliders = vec![blade(1, [0.0, top + HALF, 0.0]).with_velocity([0.0, 0.1, 0.0], [0.0; 3])];
    let area = 16.0 * CELL * CELL;
    for _ in 0..50 {
        let pull = -run(&mut s, 1e-3, 0.0)[0].y;
        assert!(pull < 0.01 * 2e3 * area, "{pull}");
    }
}

/// Change of the mean velocity of the sand on each face of an upright blade that both sides press
/// on and slide along in opposite directions, with one side or both filled.
fn slides(left: bool, right: bool) -> [Vec3; 2] {
    let mut s = sim(
        [12.0 * CELL, 12.0 * CELL],
        false,
        GranularMaterial::dry_sand(),
    );
    s.config.gravity = [0.0; 3];
    let x = 6.2 * CELL;
    s.colliders = vec![blade(0, [x, 0.0, 0.0]).with_friction(0.3)];
    let (lo, hi, deep) = (3.0 * CELL, 9.0 * CELL, 4.0 * CELL);
    let side = 3.0 * CELL;
    let speeds = [Vec3::new(0.4, 1.0, 0.0), Vec3::new(-0.4, -1.0, 0.0)];
    if left {
        let (a, b) = (x - HALF - side, x - HALF);
        s.spawn_box([a, lo, 0.0], [b, hi, deep], speeds[0].to_array());
    }
    let first = s.particles.len();
    if right {
        let (a, b) = (x + HALF, x + HALF + side);
        s.spawn_box([a, lo, 0.0], [b, hi, deep], speeds[1].to_array());
    }
    run(&mut s, 0.02, 0.0);
    let mean = |r: &[CpuParticle]| r.iter().map(|p| p.v).sum::<Vec3>() / r.len().max(1) as f32;
    [
        mean(&s.particles[..first]) - speeds[0],
        mean(&s.particles[first..]) - speeds[1],
    ]
}

#[test]
fn sand_on_one_face_does_not_feel_the_other() {
    let both = slides(true, true);
    for (alone, together) in [
        (slides(true, false)[0], both[0]),
        (slides(false, true)[1], both[1]),
    ] {
        let off = (alone - together).length() / alone.length();
        assert!(alone.length() > 0.1 && off < 0.01, "{alone} {together}");
    }
}

#[test]
fn no_grain_passes_a_blade_at_six_metres_a_second() {
    let mut s = sim(
        [24.0 * CELL, 8.0 * CELL],
        false,
        GranularMaterial::dry_sand(),
    );
    let from = 3.4 * CELL;
    s.spawn_box(
        [from + HALF, 0.0, 0.0],
        [14.0 * CELL, 6.0 * CELL, 4.0 * CELL],
        [0.0; 3],
    );
    s.colliders = vec![blade(0, [from, 0.0, 0.0]).with_velocity([6.0, 0.0, 0.0], [0.0; 3])];
    run(&mut s, 0.03, 0.0);
    let x = s.colliders[0].position[0];
    let behind = s.particles.iter().filter(|p| p.x.x < x).count();
    assert_eq!(behind, 0, "of {}", s.particles.len());
}

#[test]
fn a_plate_of_any_thickness_holds_falling_sand() {
    for cells in [0.02, 0.1, 0.4, 1.0, 2.0] {
        for phase in [0.0, 0.25, 0.5, 0.75] {
            let mut s = sim(
                [4.0 * CELL, 16.0 * CELL],
                true,
                GranularMaterial::dry_sand(),
            );
            let y = (5.0 + phase) * CELL;
            let half = 0.5 * cells * CELL;
            let mut plate = blade(1, [0.0, y, 0.0]);
            plate.shape = ColliderShape::Box {
                half_extents: [2.0, half, 2.0],
            };
            s.colliders = vec![plate];
            s.spawn_box(
                [0.0, 9.0 * CELL, 0.0],
                [4.0 * CELL, 12.0 * CELL, 4.0 * CELL],
                [0.0, -2.4, 0.0],
            );
            run(&mut s, 0.08, 0.0);
            let through = s.particles.iter().filter(|p| p.x.y < y).count();
            assert_eq!(through, 0, "{cells} cells at {phase}");
        }
    }
}

#[test]
fn grains_and_blade_keep_their_momentum() {
    let mut s = sim(
        [16.0 * CELL, 16.0 * CELL],
        false,
        GranularMaterial::dry_sand(),
    );
    let mut cutter = blade(0, [8.3 * CELL, 8.0 * CELL, 2.0 * CELL]);
    cutter.shape = ColliderShape::Box {
        half_extents: [HALF, 1.5 * CELL, 2.0],
    };
    s.colliders = vec![cutter.with_rotation(glam::Quat::from_rotation_z(0.4).to_array())];
    s.spawn_box(
        [3.0 * CELL, 6.0 * CELL, 0.0],
        [6.0 * CELL, 11.0 * CELL, 4.0 * CELL],
        [2.0, 0.0, 0.0],
    );
    let before = momentum(&s);
    let time = 0.03;
    let blow = run(&mut s, time, 0.0)[0] * time;
    let fall = Vec3::NEG_Y * 9.81 * time * grain_mass(&s) * s.particles.len() as f32;
    let off = momentum(&s) - before - fall + blow;
    assert!(blow.length() > 0.1 * before.length(), "{blow}");
    let off = Vec3::new(off.x, off.y, 0.0).length() / blow.length();
    assert!(off < 1e-3, "{off}");
}

#[test]
fn a_blade_out_of_reach_changes_no_bit() {
    let states = [false, true].map(|with| {
        let mut s = sim(
            [8.0 * CELL, 12.0 * CELL],
            false,
            GranularMaterial::dry_sand(),
        );
        if with {
            s.colliders = vec![blade(0, [40.0, 0.0, 0.0])];
        }
        s.spawn_box(
            [2.0 * CELL, 0.0, 0.0],
            [5.0 * CELL, 5.0 * CELL, 4.0 * CELL],
            [0.0; 3],
        );
        run(&mut s, 0.05, 0.0);
        let bits = |v: Vec3| v.to_array().map(f32::to_bits);
        s.particles
            .iter()
            .map(|p| (bits(p.x), bits(p.v)))
            .collect::<Vec<_>>()
    });
    assert_eq!(states[0], states[1]);
}

/// What a smooth plate does to six cells of sand on it in half a second.
#[derive(Debug)]
struct Face {
    /// Grains within a cell of the face.
    near: usize,
    /// Mean height of the lowest layer above the face, cells.
    lowest: f32,
    /// Grains put back per step in each quarter of the time.
    back: [f32; 4],
}

/// A smooth plate with its face `phase` of a cell above a grid node, dragged along.
fn at_the_face(thin: bool, phase: f32) -> Face {
    let deep = 4.0 * CELL;
    let mut s = sim([deep, 14.0 * CELL], true, GranularMaterial::dry_sand());
    let face = (5.0 + phase) * CELL;
    let half = if thin { HALF } else { 2.0 * CELL };
    s.spawn_box([0.0, face, 0.0], [deep, face + 6.0 * CELL, deep], [0.0; 3]);
    let mut plate = blade(1, [0.0, face - half, 0.0])
        .with_thin(thin)
        .with_friction(0.0)
        .with_velocity([0.5, 0.0, 0.0], [0.0; 3]);
    plate.shape = ColliderShape::Box {
        half_extents: [2.0, half, 2.0],
    };
    s.colliders = vec![plate];
    let dt = s.config.cfl * CELL / (s.materials[0].wave_speed() + 1.0);
    let back = [0; 4].map(|_: u32| {
        let before = s.returned;
        run(&mut s, 0.125, 0.0);
        (s.returned - before) as f32 * dt / 0.125
    });
    let mut up: Vec<f32> = s.particles.iter().map(|p| (p.x.y - face) / CELL).collect();
    up.sort_by(f32::total_cmp);
    Face {
        near: up.iter().filter(|&&h| h < 1.0).count(),
        lowest: up[..64].iter().sum::<f32>() / 64.0,
        back,
    }
}

#[test]
fn sand_does_not_gather_on_a_smooth_plate() {
    let mut wrong = Vec::new();
    for phase in [0.0, 0.25, 0.5, 0.75] {
        let (thick, thin) = (at_the_face(false, phase), at_the_face(true, phase));
        println!("FACE phase {phase} thick {thick:?} thin {thin:?}");
        let off = thin.near as f32 / thick.near as f32 - 1.0;
        let level = thin.back[3] <= (1.5 * thin.back[0]).max(4.0);
        if off.abs() >= 0.05 || !level || (thin.lowest - thick.lowest).abs() >= 0.1 {
            wrong.push(phase);
        }
    }
    assert!(wrong.is_empty(), "phases {wrong:?}");
}

/// Mean upward speed of a pile at every substep for two seconds after it is set down without
/// pressure on a plate, and the substep.
fn swing(thin: bool) -> (Vec<f32>, f32) {
    let deep = 4.0 * CELL;
    let mut s = sim([deep, 14.0 * CELL], true, GranularMaterial::dry_sand());
    let face = 5.5 * CELL;
    let half = if thin { HALF } else { 2.0 * CELL };
    s.spawn_box([0.0, face, 0.0], [deep, face + 6.0 * CELL, deep], [0.0; 3]);
    let mut plate = blade(1, [0.0, face - half, 0.0]).with_thin(thin);
    plate.shape = ColliderShape::Box {
        half_extents: [2.0, half, 2.0],
    };
    s.colliders = vec![plate];
    let dt = s.config.cfl * CELL / s.materials[0].wave_speed();
    let mut speeds = Vec::new();
    for _ in 0..(2.0 / dt) as usize {
        s.substep(dt, 0.0);
        speeds.push(momentum(&s).y / (s.particles.len() as f32 * grain_mass(&s)));
    }
    (speeds, dt)
}

/// Period of a swing (s) over its first five rounds, and the part of its size it keeps per round
/// from the first half of the time to the second.
fn period_and_rest(speeds: &[f32], dt: f32) -> (f32, f32) {
    let ups: Vec<usize> = (1..speeds.len())
        .filter(|&i| speeds[i - 1] < 0.0 && speeds[i] >= 0.0)
        .collect();
    let period = (ups[5] - ups[0]) as f32 * dt / 5.0;
    let size = |s: &[f32]| (s.iter().map(|v| v * v).sum::<f32>() / s.len() as f32).sqrt();
    let (a, b) = speeds.split_at(speeds.len() / 2);
    let rounds = a.len() as f32 * dt / period;
    (period, (size(b) / size(a)).powf(1.0 / rounds))
}

/// A column that is held at its foot and free at its top swings with a period of four times its
/// height over the speed of sound in it.
#[test]
fn a_pile_on_a_thin_plate_swings_like_a_held_column() {
    let [(_, kept_thick), (period, kept)] = [false, true].map(|thin| {
        let (speeds, dt) = swing(thin);
        let (period, kept) = period_and_rest(&speeds, dt);
        println!("SWING thin {thin} period {period:.4} s kept per round {kept:.4}");
        (period, kept)
    });
    let held = 4.0 * 6.0 * CELL / GranularMaterial::dry_sand().wave_speed();
    assert!(
        (period / held - 1.0).abs() < 0.1,
        "{period} s, column {held} s"
    );
    let (lost, lost_thick) = (1.0 - kept, 1.0 - kept_thick);
    assert!((lost / lost_thick - 1.0).abs() < 0.2, "{lost} {lost_thick}");
}

#[test]
fn a_blow_beside_the_middle_of_a_tilted_blade_keeps_the_angular_momentum() {
    for friction in [0.0, 0.5] {
        let wide = 16.0 * CELL;
        let mut s = sim([wide, wide], false, GranularMaterial::dry_sand());
        s.config.gravity = [0.0; 3];
        let mut cutter = blade(0, [8.3 * CELL, 8.0 * CELL, 2.0 * CELL]).with_friction(friction);
        cutter.shape = ColliderShape::Box {
            half_extents: [HALF, 3.0 * CELL, 2.0],
        };
        s.colliders =
            vec![cutter.with_rotation(glam::Quat::from_rotation_z(30f32.to_radians()).to_array())];
        s.spawn_box(
            [3.0 * CELL, 8.0 * CELL, 0.0],
            [6.0 * CELL, 11.0 * CELL, 4.0 * CELL],
            [2.0, 0.0, 0.0],
        );
        let before = spin(&s);
        let dt = s.config.cfl * CELL / (s.materials[0].wave_speed() + 2.0);
        let mut turn = 0.0;
        for _ in 0..(0.03 / dt) as usize {
            s.substep(dt, 0.0);
            turn += s.turns[0].z;
        }
        let off = (spin(&s) - before + turn).abs() / turn.abs();
        println!("TURN friction {friction} grains {before:.4} blade {turn:.4} off {off:.2e}");
        assert!(turn.abs() > 0.1 * before.abs() && off < 1e-3, "{off}");
    }
}

/// Sheared sand on both faces of a tilted blade, let go for one step: what the grains gain in
/// momentum and spin the blade loses, measured by the momentum of all grains a cell away. No
/// grain reaches the walls.
#[test]
fn stress_against_a_tilted_blade_makes_no_momentum_of_its_own() {
    let wide = 16.0 * CELL;
    let mut s = sim([wide, wide], false, GranularMaterial::dry_sand());
    s.config.gravity = [0.0; 3];
    let turn = glam::Quat::from_rotation_z(30f32.to_radians());
    let cutter = blade(0, [8.3 * CELL, 8.0 * CELL, 2.0 * CELL]).with_rotation(turn.to_array());
    s.colliders = vec![cutter.with_friction(0.3)];
    s.spawn_box(
        [5.0 * CELL, 5.0 * CELL, 1.5 * CELL],
        [11.0 * CELL, 11.0 * CELL, 2.5 * CELL],
        [0.0; 3],
    );
    let stress = Vec3::new(-2e3, -6e3, -3e3);
    for p in &mut s.particles {
        p.tau = glam::Mat3::from_diagonal(stress);
    }
    let dt = s.config.cfl * CELL / (s.materials[0].wave_speed() + 1.0);
    s.substep(dt, 0.0);
    let mass = grain_mass(&s);
    let sum: Vec3 = s.particles.iter().map(|p| p.v * mass).sum();
    let size = s.particles.iter().map(|p| p.v.length() * mass).sum::<f32>();
    let off = (sum + s.impulses[0]).length() / size;
    let off_spin = (spin(&s) + s.turns[0].z).abs() / (size * CELL);
    println!(
        "STRESS momentum off {off:.2e} spin off {off_spin:.2e} blade {:.3e}",
        s.turns[0].z
    );
    assert!(off < 1e-3 && off_spin < 1e-3, "{off} {off_spin}");
}

/// As [`at_the_face`] with everything, gravity too, tilted by 30 degrees to the grid: sand in a
/// tank with smooth thick walls that stand on the plate.
fn at_the_tilted_face(thin: bool) -> (usize, [f32; 4]) {
    let wide = 24.0 * CELL;
    let mut s = sim([wide, wide], false, GranularMaterial::dry_sand());
    let turn = glam::Quat::from_rotation_z(30f32.to_radians());
    let c = Vec3::new(12.1 * CELL, 9.3 * CELL, 0.0);
    let half = if thin { HALF } else { 2.0 * CELL };
    let slab = |x: f32, y: f32, hx: f32, hy: f32| {
        let shape = ColliderShape::Box {
            half_extents: [hx, hy, 2.0],
        };
        let at = c + turn * Vec3::new(x, y, 0.0);
        Collider::new(shape, at.to_array())
            .with_rotation(turn.to_array())
            .with_friction(0.0)
    };
    s.config.gravity = (turn * Vec3::NEG_Y * 9.81).to_array();
    let side = 3.0 * CELL;
    s.colliders = vec![
        slab(0.0, -half, 2.0, half).with_thin(thin),
        slab(-side - 2.0 * CELL, 5.0 * CELL, 2.0 * CELL, 7.0 * CELL),
        slab(side + 2.0 * CELL, 5.0 * CELL, 2.0 * CELL, 7.0 * CELL),
    ];
    s.spawn_box(
        [c.x - side, c.y, 0.0],
        [c.x + side, c.y + 6.0 * CELL, 4.0 * CELL],
        [0.0; 3],
    );
    for p in &mut s.particles {
        let z = p.x.z;
        p.x = c + turn * (p.x - c);
        p.x.z = z;
    }
    let dt = s.config.cfl * CELL / (s.materials[0].wave_speed() + 1.0);
    let back = [0; 4].map(|_: u32| {
        let before = s.returned;
        run(&mut s, 0.125, 0.0);
        (s.returned - before) as f32 * dt / 0.125
    });
    let up = turn * Vec3::Y;
    let near = s.particles.iter().filter(|p| (p.x - c).dot(up) < CELL);
    (near.count(), back)
}

#[test]
fn sand_does_not_gather_on_a_tilted_plate() {
    let (thick, _) = at_the_tilted_face(false);
    let (thin, back) = at_the_tilted_face(true);
    println!("TILTED thick {thick} thin {thin} put back per step {back:?}");
    let off = thin as f32 / thick as f32 - 1.0;
    assert!(off.abs() < 0.05, "{thin} against {thick}");
    assert!(back[3] <= (1.5 * back[0]).max(6.0), "{back:?}");
}
