//! Probe, never committed: how much of the soil that a board displaces lies inside it or comes out
//! behind it.
use glam::Vec3;
use molla_granular::cpu::CpuGranular;
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, SdfGrid, SdfId, YieldSurface,
};

const SPEED: f32 = 1.8;
const DEPTH: f32 = 0.19;
const PLATE: f32 = 0.12;
const HIGH: f32 = 0.42;

/// The soil of the plough film.
fn firm(cell: f32) -> GranularMaterial {
    let cohesion = 12e3;
    GranularMaterial {
        density: 1700.0,
        youngs: 15e6,
        cohesion,
        tensile_strength: 0.3 * cohesion,
        tear_strain: Some(0.02 / cell),
        tear_pressure: Some(0.5 * 96.8e3),
        yield_surface: YieldSurface::MohrCoulomb,
        ..GranularMaterial::dry_sand()
    }
}

fn back(y: f32, z: f32) -> f32 {
    (1.0 - 2.2 * z.clamp(0.0, 0.6)) * y - 1.1 * y * y
}
fn wing(y: f32) -> f32 {
    0.35 + 0.8 * (y - 0.05).clamp(0.0, 0.3)
}
fn stretch(y: f32, z: f32) -> f32 {
    let steep = 1.0 - 2.2 * z.clamp(0.0, 0.6) - 2.2 * y;
    let swept = 1.4 - 2.2 * y;
    (1.0 + swept * swept + steep * steep).sqrt()
}
/// Distance ahead of the face of the film's share, whose tip is the origin.
fn face(p: Vec3) -> f32 {
    let y = p.y.clamp(0.0, HIGH);
    (p.x + 1.4 * p.z.max(0.0) + back(y, p.z)) / stretch(y, p.z)
}
/// Distance to the film's share: the board and the plate behind it.
fn share(p: Vec3) -> f32 {
    let y = p.y.clamp(0.0, HIGH);
    let face = face(p);
    let under = -0.12 * (p.x + 1.4 * p.z.max(0.0)) - p.y;
    let slab = [under, p.y - HIGH, -p.z, (p.z - wing(y)) / 1.28];
    let slab = slab.into_iter().fold(f32::MIN, f32::max);
    let board = slab.max(face).max(-face - PLATE);
    let plate = slab
        .max(face + 0.5 * PLATE)
        .max(-p.x - 0.85)
        .max(p.z - PLATE);
    board.min(plate)
}

/// Where a grain was when it last lay outside the board.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    Away,
    Ahead,
    Behind,
}

/// What differs between the runs.
#[derive(Clone, Copy)]
struct Case {
    /// The film's share instead of a straight board.
    real: bool,
    cell: f32,
    /// The board reaches the floor of the bed, so that nothing passes below it.
    floor: bool,
    /// Grains that got in through the face are put back onto it, by position only.
    kept: bool,
    /// Friction of the board.
    friction: f32,
    /// Underside that rises behind the lower edge at this angle, instead of a level one.
    rise: Option<f32>,
    /// Half the width of a board that has soil beside it; the bed is mirrored at its middle.
    half: Option<f32>,
    /// More soil below the lower edge, m.
    deeper: f32,
    /// About 3 grains in a cell, laid as the plough has them, instead of 8.
    sparse: bool,
}

const BOARD: Case = Case {
    real: false,
    cell: 0.03,
    floor: false,
    kept: false,
    friction: 0.4,
    rise: None,
    half: None,
    deeper: 0.0,
    sparse: false,
};

fn count(name: &str, soil: GranularMaterial, case: Case, way: f32) {
    let Case {
        real,
        cell,
        floor,
        kept,
        friction,
        rise,
        half,
        deeper,
        sparse,
    } = case;
    let cells = (way / cell).round() as usize;
    let low = if floor { 0.0 } else { 0.12 + deeper };
    let bed = low + DEPTH;
    // the share needs room beside it; the straight board fills a narrow strip
    let (start, size) = if real {
        (1.35, Vec3::new(2.04 + way, 0.96 + deeper, 1.26))
    } else {
        (
            0.3,
            Vec3::new(2.7, 1.08 + deeper, half.map_or(4.0 * cell, |_| 0.78)),
        )
    };
    let mut cfg = GranularConfig::new([0.0; 3], size.to_array())
        .with_mirror(2, 0)
        .with_mirror(2, 1);
    cfg.cell_size = cell;
    let mut s = CpuGranular::new(cfg, soil);
    let edge = Vec3::new(start, low, 0.0);
    let wide = half.unwrap_or(1.0);
    let tip = if real {
        Vec3::new(start, low, 0.33)
    } else if rise.is_some() {
        edge
    } else {
        Vec3::new(start - 0.5 * PLATE, low + 0.42, 0.0)
    };
    let shape = if real {
        s.grids.push(SdfGrid::from_fn(
            [-1.2, -0.09, -0.09],
            [0.09, HIGH + 0.09, 0.71],
            0.015,
            share,
        ));
        ColliderShape::Grid { sdf: SdfId(0) }
    } else if let Some(angle) = rise {
        let (sin, cos) = angle.sin_cos();
        s.grids.push(SdfGrid::from_fn(
            [-0.18, -0.06, -0.12],
            [0.06, 0.9, 0.24],
            0.01,
            |p| {
                p.x.max(-p.x - PLATE)
                    .max(-p.x * sin - p.y * cos)
                    .max(p.y - 0.84)
            },
        ));
        ColliderShape::Grid { sdf: SdfId(0) }
    } else {
        ColliderShape::Box {
            half_extents: [0.5 * PLATE, if floor { 0.6 } else { 0.42 }, wide],
        }
    };
    let ahead_of = |local: Vec3| {
        if real {
            face(local)
        } else if rise.is_some() {
            local.x
        } else {
            local.x - 0.5 * PLATE
        }
    };
    s.spawn_box([0.0; 3], [size.x, bed, size.z], [0.0; 3]);
    if sparse {
        let model = s.particles[0].clone();
        let gap = Vec3::new(0.24 / 23.0, bed / (bed / 0.0104).round(), 0.01);
        let count = [size.x, bed, size.z].map(|l| l + 1e-4);
        let count = [0, 1, 2].map(|a| (count[a] / gap[a]) as u32);
        s.particles.clear();
        for i in 0..count[0] * count[1] * count[2] {
            let at = [
                i % count[0],
                i / count[0] % count[1],
                i / (count[0] * count[1]),
            ];
            let mut p = model.clone();
            p.x = (Vec3::from(at.map(|n| n as f32)) + 0.5) * gap;
            p.id = i;
            s.particles.push(p);
        }
        s.grain = Some(gap.x * gap.y * gap.z);
    }
    s.colliders = vec![
        Collider::new(shape, tip.to_array())
            .with_friction(friction)
            .with_velocity([SPEED, 0.0, 0.0], [0.0; 3]),
    ];
    let (body, grids) = (s.colliders[0].clone(), s.grids.clone());
    s.particles
        .retain(|p| body.distance_in(&grids, p.x).0 > 0.0);

    // soil the board sweeps for each cell of way: its cross-section below the surface
    let fine = 0.005;
    let mut section = 0.0;
    for j in 0..(DEPTH / fine) as usize {
        for k in 0..(size.z / fine) as usize {
            let (y, z) = (low + (j as f32 + 0.5) * fine, (k as f32 + 0.5) * fine);
            let met = (0..(size.x / 0.01) as usize).any(|i| {
                let x = Vec3::new((i as f32 + 0.5) * 0.01, y, z);
                body.distance_in(&grids, x).0 < 0.0
            });
            section += if met { fine * fine } else { 0.0 };
        }
    }
    let grain = s.grain.unwrap_or(cfg.particle_volume());
    let dt = cfg.cfl * cell / (s.materials[0].wave_speed() + SPEED);
    let n = (cell / SPEED / dt).ceil() as usize;
    let dt = cell / SPEED / n as f32;
    println!(
        "COUNT {name} grains {} steps a cell {n} section {section:.4} m2 grain {:.5} % of a cell of way",
        s.particles.len(),
        100.0 * grain / (section * cell)
    );
    let top = s.particles.iter().map(|p| p.id).max().unwrap() as usize + 1;
    let mut side = vec![Side::Away; top];
    let mut sunk = vec![false; top];
    let mut through = 0usize;
    let mut put = 0usize;
    // lowest point above the lower edge and greatest depth on the way through, and those of each kind
    let mut path = vec![(f32::MAX, 0.0f32); top];
    let mut ways = [0usize; 3];
    // part of the board a grain lay nearest to when it was last seen inside, and grains by that part:
    // underside, outer edge, inner side, back, front
    let mut last = vec![0u8; top];
    let mut exits = [0usize; 7];
    for gone in 1..=cells {
        let (mut pull, mut lift) = (0.0, 0.0);
        for i in 0..n {
            s.substep(dt, 0.0);
            pull -= s.impulses[0].x / dt / n as f32;
            lift += s.impulses[0].y / dt / n as f32;
            s.colliders[0].position[0] += SPEED * dt;
            if kept {
                let c = s.colliders[0].clone();
                for p in &mut s.particles {
                    let (d, normal) = c.distance_in(&s.grids, p.x);
                    if d < 0.0 && normal.x > 0.5 {
                        p.x -= d * normal;
                        put += 1;
                    }
                }
            }
            if (i + 1) % (n / 34).max(1) != 0 {
                continue;
            }
            let c = s.colliders[0].clone();
            for p in &s.particles {
                let id = p.id as usize;
                let (d, normal) = c.distance_in(&s.grids, p.x);
                if d < 0.0 {
                    last[id] = if normal.y < -0.7 {
                        0
                    } else if normal.z > 0.5
                        && ahead_of(p.x - Vec3::from(c.position)) < -0.25 * cell
                    {
                        1
                    } else if normal.z < -0.7 {
                        2
                    } else if ahead_of(p.x - Vec3::from(c.position)) < -0.5 * PLATE {
                        3
                    } else {
                        4
                    };
                    let was = if sunk[id] { path[id] } else { (f32::MAX, 0.0) };
                    path[id] = (was.0.min(p.x.y - low), was.1.max(-d));
                    sunk[id] = true;
                    continue;
                }
                let now = if d > 2.0 * cell {
                    Side::Away
                } else if ahead_of(p.x - Vec3::from(c.position)) > 0.0 {
                    Side::Ahead
                } else {
                    Side::Behind
                };
                if sunk[id] && side[id] == Side::Ahead && now == Side::Behind {
                    through += 1;
                    // the last look may miss the way out, so the place outside decides where it can
                    let local = p.x - Vec3::from(c.position);
                    let way = if real && local.y > HIGH {
                        5
                    } else if real && local.y < -0.12 * (local.x + 1.4 * local.z.max(0.0)) {
                        6
                    } else if local.y < 0.0 {
                        0
                    } else if real && local.z > wing(local.y.clamp(0.0, HIGH)) {
                        1
                    } else if real && local.z < 0.0 {
                        2
                    } else {
                        last[id] as usize
                    };
                    exits[way] += 1;
                    // under the lower edge, along the skin elsewhere, or through the middle
                    let way = if path[id].1 > cell {
                        2
                    } else if path[id].0 < cell {
                        0
                    } else {
                        1
                    };
                    ways[way] += 1;
                }
                sunk[id] = false;
                side[id] = now;
            }
        }
        // density in the first half and first whole cell ahead of a straight board, below the old surface
        let front = s.colliders[0].position[0] + if rise.is_some() { 0.0 } else { 0.5 * PLATE };
        // highest soil within 12 cm ahead of the board and across it, above the old surface
        let heap = s
            .particles
            .iter()
            .filter(|p| p.x.x > front && p.x.x < front + 0.12 && p.x.z < wide)
            .fold(0.0f32, |h, p| h.max(p.x.y - bed));
        let across = half.unwrap_or(size.z);
        let near = |deep: f32| {
            let there = |p: &&molla_granular::cpu::CpuParticle| {
                p.x.x > front && p.x.x < front + deep && p.x.y > low && p.x.y < bed && p.x.z < wide
            };
            s.particles.iter().filter(there).count() as f32 * grain / (deep * DEPTH * across)
        };
        let dense = [near(0.5 * cell), near(cell), near(2.0 * cell)];
        // density in the layers up to half a cell and one to two cells off the face, and in the outer
        // half cell inside it, below the old surface and between the edges
        let c = s.colliders[0].clone();
        let layer = |x: Vec3| {
            let local = x - Vec3::from(c.position);
            let beside = real && (local.z < 0.0 || local.z > wing(local.y.clamp(0.0, HIGH)));
            if x.y < low + cell || x.y > bed || beside || ahead_of(local) < -0.4 * PLATE {
                return None;
            }
            match c.distance_in(&s.grids, x).0 / cell {
                d if (-0.5..0.0).contains(&d) => Some(0),
                d if (0.0..0.5).contains(&d) => Some(1),
                d if (0.5..1.0).contains(&d) => Some(2),
                d if (1.0..2.0).contains(&d) => Some(3),
                _ => None,
            }
        };
        let (mut room, mut held) = ([0.0f32; 4], [0.0f32; 4]);
        let step = 0.2 * cell;
        let dims = (size / step).round().as_uvec3();
        for i in 0..dims.x {
            let x = (i as f32 + 0.5) * step;
            if (x - c.position[0]).abs() > 1.3 {
                continue;
            }
            for j in 0..dims.y {
                let y = (j as f32 + 0.5) * step;
                if y < low || y > bed {
                    continue;
                }
                for k in 0..dims.z {
                    if let Some(l) = layer(Vec3::new(x, y, (k as f32 + 0.5) * step)) {
                        room[l] += step.powi(3);
                    }
                }
            }
        }
        for p in &s.particles {
            if let Some(l) = layer(p.x) {
                held[l] += grain;
            }
        }
        let layers: [f32; 4] = std::array::from_fn(|l| held[l] / room[l]);
        // grains inside by depth in halves of a cell, and those of them that came in from ahead
        let c = &s.colliders[0];
        let (mut inside, mut from_ahead) = ([0usize; 4], 0usize);
        // nearest to the face below and above the old surface, to the lower edge, and to the rest
        let mut place = [0usize; 4];
        for p in &s.particles {
            let (d, normal) = c.distance_in(&s.grids, p.x);
            if d < 0.0 {
                let local = p.x - Vec3::from(c.position);
                let at = if normal.y < -0.7 {
                    2
                } else if ahead_of(local) > -0.5 * PLATE {
                    usize::from(p.x.y > bed)
                } else {
                    3
                };
                place[at] += 1;
                inside[((-d / (0.5 * cell)) as usize).min(3)] += 1;
                from_ahead += usize::from(side[p.id as usize] == Side::Ahead);
            }
        }
        let swept = section * cell * gone as f32;
        let part = |n: usize| 100.0 * n as f32 * grain / swept;
        println!(
            "COUNT {name} gone {gone} pull {pull:.0} N inside % {:.2} by half cells {:.2?} from ahead {:.2} came through % {:.2} both % {:.2} | in cells of way inside {:.3} through {:.3} | inside at face, above old surface, under edge, rest % {:.2?} | through under edge, skin, middle % {:.2?} | ahead {dense:.3?} put back {put} | kN per m of width {:.2} upward {:.2} heap {heap:.3} m | out by underside, outer edge, inner side, back, front, over the top, below the rising underside % {:.2?} | density inside, to 0.5, to 1, to 2 cells off the face {layers:.3?}",
            part(inside.iter().sum()),
            inside.map(part),
            part(from_ahead),
            part(through),
            part(inside.iter().sum::<usize>() + through),
            inside.iter().sum::<usize>() as f32 * grain / (section * cell),
            through as f32 * grain / (section * cell),
            place.map(part),
            ways.map(part),
            pull / (section / DEPTH) / 1000.0,
            lift / (section / DEPTH) / 1000.0,
            exits.map(part),
        );
    }
}

#[test]
fn the_share_is_that_of_the_film() {
    // points on the face, in the board and behind it, worked out by hand from the film's formulas
    assert!((share(Vec3::new(0.1, 0.1, 0.1)) - 0.307 / 1.645).abs() < 2e-3);
    assert!(share(Vec3::new(-0.2, 0.1, 0.05)) < 0.0);
    assert!(share(Vec3::new(-0.2, 0.1, -0.05)) > 0.0);
}

#[test]
#[ignore]
fn firm_board() {
    count("firm board", firm(0.03), BOARD, 1.2);
}
#[test]
#[ignore]
fn firm_floor() {
    let case = Case {
        floor: true,
        ..BOARD
    };
    count("firm floor", firm(0.03), case, 1.2);
}
#[test]
#[ignore]
fn firm_fine() {
    let case = Case {
        cell: 0.02,
        ..BOARD
    };
    count("firm fine", firm(0.02), case, 1.2);
}
#[test]
#[ignore]
fn firm_kept() {
    let case = Case {
        kept: true,
        ..BOARD
    };
    count("firm kept", firm(0.03), case, 1.2);
}
#[test]
#[ignore]
fn firm_share() {
    let case = Case {
        real: true,
        ..BOARD
    };
    count("firm share", firm(0.03), case, 1.2);
}
#[test]
#[ignore]
fn dry_board() {
    count("dry board", GranularMaterial::dry_sand(), BOARD, 1.2);
}

fn soft() -> GranularMaterial {
    GranularMaterial {
        cohesion: 6e3,
        tensile_strength: 0.3 * 6e3,
        ..firm(0.03)
    }
}

#[test]
#[ignore]
fn cause_floor() {
    let case = Case {
        floor: true,
        ..BOARD
    };
    count("floor", firm(0.03), case, 1.2);
}
#[test]
#[ignore]
fn cause_cohesion() {
    count("6 kPa", soft(), BOARD, 1.2);
}
#[test]
#[ignore]
fn cause_sharp() {
    let case = Case {
        rise: Some(0.52),
        ..BOARD
    };
    count("sharp", firm(0.03), case, 1.2);
}
#[test]
#[ignore]
fn cause_crumbles() {
    let soil = GranularMaterial {
        tear_pressure: None,
        ..firm(0.03)
    };
    count("crumbles", soil, BOARD, 1.2);
}
#[test]
#[ignore]
fn cause_friction() {
    let case = Case {
        friction: 0.2,
        ..BOARD
    };
    count("friction 0.2", firm(0.03), case, 1.2);
}
#[test]
#[ignore]
fn cause_width() {
    let case = Case {
        half: Some(0.175),
        ..BOARD
    };
    count("35 cm wide", firm(0.03), case, 1.2);
}
#[test]
#[ignore]
fn cause_deep() {
    let case = Case {
        deeper: 0.24,
        ..BOARD
    };
    count("deeper bed", firm(0.03), case, 1.2);
}
#[test]
#[ignore]
fn share_exits() {
    let case = Case {
        real: true,
        ..BOARD
    };
    count("share exits", firm(0.03), case, 1.65);
}
#[test]
#[ignore]
fn share_10() {
    let case = Case {
        real: true,
        ..BOARD
    };
    let soil = GranularMaterial {
        tear_strain: Some(0.010 / case.cell),
        ..firm(case.cell)
    };
    count("share 10mm", soil, case, 1.65);
}

/// The straight board in soil that loses its cohesion over another length of slip.
fn slip(name: &str, length: f32) {
    let soil = GranularMaterial {
        tear_strain: Some(length / BOARD.cell),
        ..firm(BOARD.cell)
    };
    count(name, soil, BOARD, 1.2);
}
#[test]
#[ignore]
fn slip_10() {
    slip("10 mm", 0.010);
}
#[test]
#[ignore]
fn slip_05() {
    slip("5 mm", 0.005);
}
#[test]
#[ignore]
fn slip_02() {
    slip("2.5 mm", 0.0025);
}
#[test]
#[ignore]
fn cells_15_dense() {
    let case = Case {
        cell: 0.015,
        ..BOARD
    };
    count("1.5 cm, 8", firm(0.015), case, 1.2);
}
#[test]
#[ignore]
fn cells_15_sparse() {
    let case = Case {
        cell: 0.015,
        sparse: true,
        ..BOARD
    };
    count("1.5 cm, 3", firm(0.015), case, 1.2);
}
