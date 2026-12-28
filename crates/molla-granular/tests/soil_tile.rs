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
    Beside,
    Behind,
}

/// What is known of a grain on its way past the board.
#[derive(Clone, Copy)]
struct Track {
    side: Side,
    sunk: bool,
    /// Part of the board it lay nearest to when last seen inside.
    last: usize,
    /// Where it was first seen beside the board after it lay inside.
    route: Option<usize>,
    /// Seen outside, beside the board, since it was last inside.
    beside: bool,
}

impl Track {
    const NEW: Self = Self {
        side: Side::Away,
        sunk: false,
        last: 4,
        route: None,
        beside: false,
    };

    /// Takes one look at a grain at `p` in the frame of the board, `d` from its surface. Returns the
    /// way out of one that came in from ahead and is now behind: underside, outer edge, inner side,
    /// back, front or doubtful, over the top at least, below the rising underside.
    fn look(
        &mut self,
        p: Vec3,
        d: f32,
        normal: Vec3,
        ahead: f32,
        real: bool,
        cell: f32,
    ) -> Option<usize> {
        if d < 0.0 {
            self.last = if normal.y < -0.7 {
                0
            } else if normal.z > 0.5 && ahead < -0.25 * cell {
                1
            } else if normal.z < -0.7 {
                2
            } else if ahead < -0.5 * PLATE {
                3
            } else {
                4
            };
            self.sunk = true;
            self.route = None;
            self.beside = false;
            return None;
        }
        let place = if real && p.y > HIGH {
            Some(5)
        } else if real && p.y < -0.12 * (p.x + 1.4 * p.z.max(0.0)) {
            Some(6)
        } else if p.y < 0.0 {
            Some(0)
        } else if real && p.z > wing(p.y.clamp(0.0, HIGH)) {
            Some(1)
        } else if real && p.z < 0.0 {
            Some(2)
        } else {
            None
        };
        let far = d > 2.0 * cell;
        if ahead <= 0.0 && ahead > -0.9 * PLATE && !far {
            // beside the board, or on its face where grid and formula differ
            if self.sunk {
                self.route = self.route.or(place);
                self.beside = true;
            } else if place.is_some() {
                self.side = Side::Beside;
            }
            return None;
        }
        let out = self.sunk && self.side == Side::Ahead && ahead <= 0.0;
        let way = self.route.or(place).unwrap_or(self.last);
        self.side = if far {
            Side::Away
        } else if ahead > 0.0 {
            Side::Ahead
        } else {
            Side::Behind
        };
        self.sunk = false;
        self.route = None;
        self.beside = false;
        out.then_some(way)
    }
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
    /// Grains along the side of a tile of 24 cm, each at a random place in its own cube, as the
    /// ground of the films is laid.
    tile: Option<u32>,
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
    tile: None,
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
        tile,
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
            Vec3::new(
                if way < 0.7 { 2.1 } else { 2.7 },
                1.08 + deeper,
                half.map_or(
                    if tile == Some(26) || (tile.is_some() && cell > 0.016 && cell < 0.018) {
                        0.12
                    } else {
                        4.0 * cell
                    },
                    |_| 0.78,
                ),
            ),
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
    if let Some(side) = tile {
        let model = s.particles[0].clone();
        let gap = 0.24 / side as f32;
        let count = [size.x + 1e-4, bed + 0.5 * gap, size.z + 1e-4].map(|l| (l / gap) as u32);
        s.particles.clear();
        for n in 0..count[0] * count[1] * count[2] {
            let [i, j, k] = [
                n % count[0],
                n / count[0] % count[1],
                n / (count[0] * count[1]),
            ];
            let h = hash3(i, j, k);
            let at = Vec3::new(i as f32, j as f32, k as f32) + 0.5;
            let at = (at + Vec3::new(unit(h), unit(h >> 8), unit(h >> 16))) * gap;
            let mut p = model.clone();
            p.x = Vec3::new(at.x, bed - at.y, at.z);
            p.id = n;
            if p.x.y > 0.0 {
                s.particles.push(p);
            }
        }
        s.grain = Some(gap.powi(3));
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
    let mut tracks = vec![Track::NEW; top];
    let mut home = vec![Vec3::ZERO; top];
    for p in &s.particles {
        home[p.id as usize] = p.x;
    }
    // last completed way of each grain, so that one that goes back and forth counts once
    let mut gone_by: Vec<Option<(usize, usize)>> = vec![None; top];
    let mut put = 0usize;
    // lowest point above the lower edge and greatest depth on the way through, and those of each kind
    let mut path = vec![(f32::MAX, 0.0f32); top];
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
                let local = p.x - Vec3::from(c.position);
                if d < 0.0 {
                    let was = if tracks[id].sunk {
                        path[id]
                    } else {
                        (f32::MAX, 0.0)
                    };
                    path[id] = (was.0.min(p.x.y - low), was.1.max(-d));
                }
                if let Some(way) = tracks[id].look(local, d, normal, ahead_of(local), real, cell) {
                    // under the lower edge, along the skin elsewhere, or through the middle
                    let path_way = if path[id].1 > cell {
                        2
                    } else if path[id].0 < cell {
                        0
                    } else {
                        1
                    };
                    gone_by[id] = Some((way, path_way));
                }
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
                from_ahead += usize::from(tracks[p.id as usize].side == Side::Ahead);
            }
        }
        let (mut exits, mut ways) = ([0usize; 7], [0usize; 3]);
        for (way, path_way) in gone_by.iter().flatten() {
            exits[*way] += 1;
            ways[*path_way] += 1;
        }
        let through = exits.iter().sum::<usize>();
        let beside = tracks
            .iter()
            .filter(|t| t.beside && t.side == Side::Ahead)
            .count();
        // where the soil is that lay in the board's way: its ways out, inside, beside, behind without
        // having lain in the skin, and still ahead
        let mut whole = 0usize;
        let mut found = [0usize; 11];
        for p in &s.particles {
            let id = p.id as usize;
            let from = home[id] - Vec3::from(c.position);
            let across = !real || (0.0..wing(from.y.clamp(0.0, HIGH))).contains(&from.z);
            if home[id].y < low || !across || ahead_of(from) > 0.0 || home[id].x < tip.x - 1.2 {
                continue;
            }
            if real && ahead_of(home[id] - tip) <= 0.0 {
                continue;
            }
            whole += 1;
            let bin = if let Some((way, _)) = gone_by[id] {
                way
            } else if c.distance_in(&s.grids, p.x).0 < 0.0 {
                7
            } else if tracks[id].beside {
                8
            } else if ahead_of(p.x - Vec3::from(c.position)) <= 0.0 {
                9
            } else {
                10
            };
            found[bin] += 1;
        }
        let found = found.map(|n| 100.0 * n as f32 / whole.max(1) as f32);
        // starting height above the lower edge of the grains that came out under the board: below it,
        // up to half a cell, one, two cells, and higher
        let mut starts = [0usize; 5];
        for (id, way) in gone_by.iter().enumerate() {
            if matches!(way, Some((0 | 6, _))) {
                let bin = match (home[id].y - low) / cell {
                    h if h < 0.0 => 0,
                    h if h < 0.5 => 1,
                    h if h < 1.0 => 2,
                    h if h < 2.0 => 3,
                    _ => 4,
                };
                starts[bin] += 1;
            }
        }
        let swept = section * cell * gone as f32;
        let part = |n: usize| 100.0 * n as f32 * grain / swept;
        // density in the first two cells ahead by height: lowest, middle and top third of the depth,
        // and in the heap up to 6 cm above the old surface
        let face_x = s.colliders[0].position[0] + 0.5 * PLATE;
        let heights = [0.0, DEPTH / 3.0, 2.0 * DEPTH / 3.0, DEPTH, DEPTH + 0.06];
        let by_height: [f32; 4] = std::array::from_fn(|b| {
            let there = s.particles.iter().filter(|p| {
                p.x.x > face_x
                    && p.x.x < face_x + 2.0 * cell
                    && p.x.y - low >= heights[b]
                    && p.x.y - low < heights[b + 1]
            });
            let room = 2.0 * cell * (heights[b + 1] - heights[b]) * size.z;
            there.count() as f32 * grain / room
        });
        if !real {
            println!("HEIGHTS {name} gone {gone} lowest, middle, top third, heap {by_height:.2?}");
        }
        // places of the grains for a picture, every 10 cells and at the end: start and place in the
        // frame of the board, way out
        if let Ok(folder) = std::env::var("SOIL_CUT") {
            if gone % 10 == 0 || gone == cells {
                use std::io::Write;
                let path = format!(
                    "{folder}/{}_{gone:02}.csv",
                    name.replace([' ', ',', '.'], "_")
                );
                let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
                let at = Vec3::from(s.colliders[0].position);
                for p in &s.particles {
                    let id = p.id as usize;
                    let (now, from) = (p.x - at, home[id] - at);
                    if now.x < -1.3 || now.x > 0.6 {
                        continue;
                    }
                    let way = gone_by[id].map_or(-1, |(w, _)| w as i32);
                    let line = [
                        from.x,
                        home[id].y - low,
                        home[id].z,
                        now.x,
                        p.x.y - low,
                        p.x.z,
                    ];
                    let line = line.map(|v| format!("{v:.4}")).join(",");
                    writeln!(file, "{line},{way}").unwrap();
                }
            }
        }
        println!(
            "COUNT {name} gone {gone} pull {pull:.0} N inside % {:.2} by half cells {:.2?} from ahead {:.2} came through % {:.2} both % {:.2} | in cells of way inside {:.3} through {:.3} | inside at face, above old surface, under edge, rest % {:.2?} | through under edge, skin, middle % {:.2?} | ahead {dense:.3?} put back {put} | kN per m of width {:.2} upward {:.2} heap {heap:.3} m | out by underside, outer edge, inner side, back, front, over the top, below the rising underside % {:.2?} | still beside % {:.2} | out below, by start height below edge, to 0.5, to 1, to 2 cells, higher % {:.2?} | soil in the way, % of {whole}: seven ways, inside, beside, behind without a way, ahead {found:.2?} | density inside, to 0.5, to 1, to 2 cells off the face {layers:.3?}",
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
            part(beside),
            starts.map(part),
        );
    }
    if real {
        return;
    }
    // the board is taken away: does soil that got too dense ahead of it come apart again?
    let edge = s.colliders[0].position[0] + 0.5 * PLATE;
    let near = |p: &molla_granular::cpu::CpuParticle| {
        p.x.x > edge + 1.5 * cell && p.x.x < edge + 3.5 * cell && p.x.y > low + cell && p.x.y < bed
    };
    let chosen: std::collections::HashSet<u32> = s
        .particles
        .iter()
        .filter(|p| near(p))
        .map(|p| p.id)
        .collect();
    // mean density in cubes of two cells around the chosen grains, the mirrors in z folded back
    let around = |s: &CpuGranular| {
        let (mut sum, mut n) = (0.0f64, 0usize);
        for p in s
            .particles
            .iter()
            .filter(|p| chosen.contains(&p.id))
            .step_by(5)
        {
            let mut inside = 0usize;
            for q in &s.particles {
                let d = (q.x - p.x).abs();
                if d.x < cell && d.y < cell {
                    for z in [q.x.z, -q.x.z, 2.0 * size.z - q.x.z] {
                        inside += usize::from((z - p.x.z).abs() < cell);
                    }
                }
            }
            sum += f64::from(inside as f32 * grain / (2.0 * cell).powi(3));
            n += 1;
        }
        sum / n.max(1) as f64
    };
    println!("SETTLE {name} with the board {:.3}", around(&s));
    s.colliders.clear();
    for i in 1..=4 {
        for _ in 0..(0.1 / dt) as usize {
            s.substep(dt, 0.0);
        }
        println!(
            "SETTLE {name} {:.1} s after {:.3}",
            0.1 * i as f32,
            around(&s)
        );
    }
}

/// The two functions that place the grains of the ground in the films.
fn hash3(a: u32, b: u32, c: u32) -> u32 {
    let mut h =
        a.wrapping_mul(0x8da6_b343) ^ b.wrapping_mul(0xd816_3841) ^ c.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}
fn unit(h: u32) -> f32 {
    (h & 0xff) as f32 / 255.0 - 0.5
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

/// Grid of the film's share, as the contact uses it.
fn film_grid() -> SdfGrid {
    SdfGrid::from_fn(
        [-1.2, -0.09, -0.09],
        [0.09, HIGH + 0.09, 0.71],
        0.015,
        share,
    )
}

/// Ways out of a grain led along `points`, 1 mm at a time.
fn walk(grid: &SdfGrid, points: &[Vec3]) -> Vec<usize> {
    let mut track = Track::NEW;
    let mut out = Vec::new();
    for w in points.windows(2) {
        let n = ((w[1] - w[0]).length() / 0.001).ceil().max(1.0) as usize;
        for i in 0..=n {
            let p = w[0].lerp(w[1], i as f32 / n as f32);
            let (d, normal) = grid.distance(p);
            out.extend(track.look(p, d, normal, face(p), true, 0.03));
        }
    }
    out
}

/// Point at height `y` and `z` across, `f` ahead of the face.
fn at_face(y: f32, z: f32, f: f32) -> Vec3 {
    let level = y.min(HIGH);
    let x = f * stretch(level, z) - 1.4 * z.max(0.0) - back(level, z);
    Vec3::new(x, y, z)
}

#[test]
fn a_grain_that_rubs_on_the_face_does_not_come_out() {
    let grid = film_grid();
    for j in 1..40 {
        for k in 0..40 {
            let y = 0.01 * j as f32;
            let z = wing(y) * (k as f32 + 0.5) / 40.0;
            let mut points = Vec::new();
            for i in 0..12 {
                points.push(at_face(y, z, if i % 2 == 0 { 0.004 } else { -0.004 }));
            }
            assert_eq!(walk(&grid, &points), [], "y {y} z {z}");
        }
    }
}

#[test]
fn every_way_past_the_share_is_told_apart() {
    let grid = film_grid();
    let start = at_face(0.2, 0.25, 0.02);
    let inside = at_face(0.2, 0.25, -0.01);
    assert_eq!(walk(&grid, &[start, inside, at_face(0.2, 0.25, -0.2)]), [3]);
    let top = [at_face(0.40, 0.25, 0.01), at_face(0.40, 0.25, -0.005)];
    let over = [at_face(0.44, 0.25, -0.005), at_face(0.44, 0.25, -0.2)];
    assert_eq!(walk(&grid, &[top[0], top[1], over[0], over[1]]), [5]);
    let z = wing(0.2);
    let edge = [at_face(0.2, z - 0.01, 0.01), at_face(0.2, z - 0.01, -0.005)];
    let round = at_face(0.2, z + 0.03, -0.005);
    let past = at_face(0.2, z + 0.03, -0.14);
    assert_eq!(walk(&grid, &[edge[0], edge[1], round, past]), [1]);
    let low = [at_face(0.01, 0.2, 0.01), at_face(0.01, 0.2, -0.005)];
    let under = [low[1] - Vec3::Y * 0.03, low[1] - Vec3::new(0.4, 0.03, 0.0)];
    let ways = walk(&grid, &[low[0], low[1], under[0], under[1]]);
    assert!(ways == [0] || ways == [6], "{ways:?}");
}
#[test]
#[ignore]
fn cells_20_dense() {
    let case = Case {
        cell: 0.02,
        ..BOARD
    };
    count("2 cm, 8", firm(0.02), case, 1.2);
}

fn tiles(name: &str, side: u32, cells: u32) {
    let cell = 0.24 / cells as f32;
    let case = Case {
        cell,
        tile: Some(side),
        ..BOARD
    };
    count(name, firm(cell), case, 0.6);
}
#[test]
#[ignore]
fn tile_24() {
    tiles("tile 24", 24, 16);
}
#[test]
#[ignore]
fn tile_26() {
    tiles("tile 26", 26, 16);
}
#[test]
#[ignore]
fn tile_24_cells_14() {
    tiles("tile 24, 1.71 cm", 24, 14);
}
#[test]
#[ignore]
fn tile_24_cells_12() {
    tiles("tile 24, 2 cm", 24, 12);
}
#[test]
#[ignore]
fn share_cut() {
    let case = Case {
        real: true,
        ..BOARD
    };
    count("share cut", firm(0.03), case, 0.9);
}
/// The films' ground over the whole 1.2 m.
#[test]
#[ignore]
fn tile_24_long() {
    let case = Case {
        cell: 0.015,
        tile: Some(24),
        ..BOARD
    };
    count("tile 24 long", firm(0.015), case, 1.2);
}
