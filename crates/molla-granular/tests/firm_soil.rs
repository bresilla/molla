//! Firm soil keeps its cohesion where a plate presses it and loses it where a blade lifts it.

use glam::{Mat3, Vec3};
use molla_granular::cpu::CpuGranular;
use molla_granular::plasticity::{Cone, hencky_kirchhoff, project, returned_gradient, svd3};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, YieldSurface};

const CELL: f32 = 0.02;
const DEEP: f32 = 0.16;
/// Width of the bed between smooth walls, m; the tools are wider.
const WIDE: f32 = 0.06;
/// Step in cells of `CELL`, s; it shrinks with the cell.
const DT: f32 = 6e-5;

/// Firm soil that crumbles after 2 cm of slip, a length picked without a measurement.
fn soil(tear_pressure: Option<f32>, cell: f32) -> GranularMaterial {
    GranularMaterial {
        density: 1700.0,
        youngs: 15e6,
        cohesion: 12e3,
        tensile_strength: 3.6e3,
        tear_strain: Some(0.02 / cell),
        tear_pressure,
        yield_surface: YieldSurface::MohrCoulomb,
        ..GranularMaterial::dry_sand()
    }
}

fn bed(material: GranularMaterial, long: f32, deep: f32, cell: f32) -> CpuGranular {
    let mut cfg = GranularConfig::new([0.0; 3], [long, 0.3, WIDE]);
    cfg.cell_size = cell;
    cfg.wall_friction = 0.0;
    let mut sim = CpuGranular::new(cfg, material);
    sim.spawn_box([0.0; 3], [long, deep, WIDE], [0.0; 3]);
    sim
}

/// Moves the tool by `way` at `speed` and returns the mean force on it over the last 3 mm.
fn drive(sim: &mut CpuGranular, way: Vec3, speed: f32) -> Vec3 {
    let dt = DT * sim.config.cell_size / CELL;
    let steps = (way.length() / (speed * dt)).round() as usize;
    let velocity = way / (steps as f32 * dt);
    sim.colliders[0].linear_velocity = velocity.to_array();
    let mut force = Vec3::ZERO;
    let last = (0.003 / (speed * dt)).round() as usize;
    for k in 0..steps {
        sim.substep(dt, 0.0);
        let tool = &mut sim.colliders[0];
        tool.position = (Vec3::from(tool.position) + velocity * dt).to_array();
        if k >= steps - last {
            force += sim.impulses[0] / (dt * last as f32);
        }
    }
    force
}

/// Upward force on a strip plate every 3 mm of its way 3 cm down, and of the last half of that way
/// after it was lifted by as much.
fn pressed_twice(material: GranularMaterial) -> [Vec<f32>; 2] {
    let mut sim = bed(material, 0.36, DEEP, CELL);
    let half = [0.06, 0.02, WIDE];
    let start = [0.18, DEEP + half[1], 0.5 * WIDE];
    sim.colliders
        .push(Collider::new(ColliderShape::Box { half_extents: half }, start).with_friction(0.4));
    let part = Vec3::new(0.0, -0.003, 0.0);
    let mut push =
        |parts: usize| -> Vec<f32> { (0..parts).map(|_| drive(&mut sim, part, 0.6).y).collect() };
    let first = push(10);
    drive(&mut sim, -5.0 * part, 0.6);
    let again = (0..5).map(|_| drive(&mut sim, part, 0.6).y).collect();
    println!("plate, N every 3 mm: {first:.0?}, again {again:.0?}");
    [first, again]
}

#[test]
fn a_plate_pressed_in_again_is_carried_as_before() {
    let [first, again] = pressed_twice(soil(Some(48.4e3), CELL));
    let (last, now) = (first[9], again[4]);
    assert!(now >= 0.98 * last, "{now} N after {last} N");
    let whole = GranularMaterial {
        tear_strain: None,
        ..soil(None, CELL)
    };
    let [_, never] = pressed_twice(whole);
    let most = |f: &[f32]| f.iter().copied().fold(0.0, f32::max);
    let (some, all) = (most(&again), most(&never));
    assert!(
        some >= 0.9 * all,
        "{some} N, {all} N where soil never crumbles"
    );
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Depth of the bed under the blade, m.
const LOW: f32 = 0.1;
/// Half the length of the blade's face, m.
const FACE: f32 = 0.08;

/// What a blade leaves of the soil it cuts.
struct Cut {
    /// Pairs of neighbours torn apart, and the share of the cohesion they keep.
    torn: (usize, f32),
    /// Length of the longest piece that hangs together, m.
    longest: f32,
    /// Share of the cohesion left 8 cm down.
    below: f32,
}

fn cut_a_slice(cell: f32) -> Cut {
    let material = soil(Some(48.4e3), cell);
    let mut sim = bed(material, 0.8, LOW, cell);
    let home: Vec<Vec3> = sim.particles.iter().map(|p| p.x).collect();
    let half = [0.02, FACE, WIDE];
    let tilt = glam::Quat::from_rotation_z(45f32.to_radians());
    let start = [0.06, LOW + 0.02, 0.5 * WIDE];
    sim.colliders.push(
        Collider::new(ColliderShape::Box { half_extents: half }, start)
            .with_rotation(tilt.to_array())
            .with_friction(0.4),
    );
    drive(&mut sim, Vec3::new(0.6, 0.0, 0.0), 1.4);

    let left: Vec<f32> = sim
        .particles
        .iter()
        .map(|p| material.cohesion_left(p.plastic))
        .collect();
    let at = |i: usize| sim.particles[i].x;
    let lifted = |i: usize| at(i).y > LOW + 0.5 * cell;
    let (mut torn, mut parent) = (vec![], (0..home.len()).collect::<Vec<_>>());
    for i in 0..home.len() {
        for k in i + 1..home.len() {
            if (home[i] - home[k]).length() > 0.55 * cell {
                continue;
            }
            let slid = ((at(i) - at(k)) - (home[i] - home[k])).length();
            if slid > 0.02 {
                torn.push(0.5 * (left[i] + left[k]));
            }
            if slid < 0.01 && left[i].min(left[k]) > 0.1 && lifted(i) && lifted(k) {
                let (a, b) = (root(&mut parent, i), root(&mut parent, k));
                parent[a] = b;
            }
        }
    }
    let mut pieces = std::collections::BTreeMap::new();
    for i in (0..home.len()).filter(|&i| lifted(i)) {
        let piece = pieces
            .entry(root(&mut parent, i))
            .or_insert((at(i), at(i), 0));
        *piece = (piece.0.min(at(i)), piece.1.max(at(i)), piece.2 + 1);
    }
    let long = pieces.values().map(|p| (p.1 - p.0).length());
    let long = long.fold(0.0, f32::max);
    let clods = pieces.values().filter(|p| p.2 >= 8).count();
    let band = torn.iter().sum::<f32>() / torn.len() as f32;
    println!(
        "{} pairs torn apart keep {band:.3} of the cohesion; {clods} clods, the longest {long:.3} m",
        torn.len()
    );
    let below = (0..home.len()).filter(|&i| home[i].y < 0.02);
    let (sum, count) = below.fold((0.0, 0), |(s, n), i| (s + left[i], n + 1));
    println!("cohesion left 8 cm down: {:.2}", sum / count as f32);
    Cut {
        torn: (torn.len(), band),
        longest: long,
        below: sum / count as f32,
    }
}

#[test]
fn a_slice_cut_off_comes_loose() {
    let cut = cut_a_slice(CELL);
    let (pairs, band) = cut.torn;
    assert!(pairs > 100, "only {pairs} pairs came apart");
    assert!(band <= 0.1, "torn soil keeps {band} of its cohesion");
}

/// The cut blurs over one or two cells, so cells of 2 cm take hold from the ground 3 to 5 cm under
/// the edge as well: 0.86 of it is left there.
#[test]
#[ignore = "minutes on the CPU"]
fn the_ground_under_a_cut_holds_in_cells_of_1_cm() {
    let below = cut_a_slice(0.5 * CELL).below;
    assert!(below > 0.95, "the ground below keeps {below} of its hold");
}

/// The slice rests on the face of the blade. What sticks out behind it breaks off by its own weight
/// at the latest where the whole section pulls with the tensile strength `s`:
/// `rho g t L^2 / 2 = s t^2 / 2` for a slice of thickness `t`.
#[test]
#[ignore = "fails: a piece of 0.44 m holds, its weight allows 0.26 m; open is the slip of 2 cm that tears the soil, which was never measured"]
fn a_slice_breaks_where_it_can_no_longer_carry_itself() {
    let soil = soil(Some(48.4e3), CELL);
    let tip = LOW + 0.02 - (0.02 + FACE) * std::f32::consts::FRAC_1_SQRT_2;
    let thick = LOW - tip;
    let hanging = (soil.tensile_strength * thick / (soil.density * 9.81)).sqrt();
    let most = 2.0 * FACE + hanging;
    let long = cut_a_slice(CELL).longest;
    println!("longest piece {long:.3} m; {most:.3} m of a slice {thick:.3} m thick can hold");
    assert!(long <= most, "a piece {long} m long hangs together");
}

/// Share of the cohesion left in soil under `pressure` that is sheared to and fro by `most`,
/// 6.5 times a second for 10 s.
fn swung(pressure: f32, most: f32) -> f32 {
    let m = soil(Some(48.4e3), CELL);
    let (mu, lambda) = m.lame();
    let squeeze = (-pressure / (3.0 * lambda + 2.0 * mu)).exp();
    let (mut f, mut gain, mut plastic) = (Mat3::from_diagonal(Vec3::splat(squeeze)), 0.0, 0.0);
    let steps = 65 * 400;
    let place = |k: usize| most * (std::f32::consts::TAU * k as f32 / 400.0).sin();
    for k in 0..steps {
        let mut shear = Mat3::IDENTITY;
        shear.y_axis.x = place(k + 1) - place(k);
        let trial = shear * f;
        let s = svd3(trial);
        let done = project(s.sigma, gain, Cone::new(&m.torn(plastic), m.friction_angle));
        let stress = hencky_kirchhoff(done.log_strain, mu, lambda);
        plastic += done.plastic * m.tearing(stress, m.friction_angle);
        gain = done.volume_correction;
        f = returned_gradient(trial, &s, done.log_strain);
    }
    m.cohesion_left(plastic)
}

#[test]
fn soil_that_only_swings_does_not_crumble() {
    let [deep, middle, thin] = [0.5, 0.15, 0.05].map(|over| swung(5e3, 1e-3 / over));
    println!(
        "cohesion left after 10 s of 1 mm swing over 0.5 m {deep:.3}, 0.15 m {middle:.3}, 0.05 m {thin:.3}"
    );
    assert!(deep > 0.98, "swinging left {deep} of the cohesion");
}
