//! Probe, not committed: where and when the volume the grains record drifts from the space they
//! take ahead of a pushed board.
use glam::{Mat3, Vec3};
use molla_granular::cpu::CpuGranular;
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial};

/// Length all sizes of the scene are given in, m.
const UNIT: f32 = 0.02;
const SPEED: f32 = 1.4;
/// Borders of the layers ahead of the face, in units.
const LAYERS: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];

fn bspline(f: f32) -> [f32; 3] {
    [
        0.5 * (1.5 - f) * (1.5 - f),
        0.75 - (f - 1.0) * (f - 1.0),
        0.5 * (f - 0.5) * (f - 0.5),
    ]
}

/// Brings the recorded volume of grains well inside the sand towards the space they take.
fn correct(s: &mut CpuGranular, front: f32, share: f32) {
    let dx = s.config.cell_size;
    let own = s.config.particle_volume();
    let hi = Vec3::from(s.config.domain_max);
    let n = (hi / dx).round().as_ivec3() + 3;
    let at = |c: glam::IVec3| ((c.z * n.y + c.y) * n.x + c.x) as usize;
    let mut told = vec![0.0f32; (n.x * n.y * n.z) as usize];
    let nodes = |x: Vec3| {
        let p = x / dx + 1.0;
        let base = (p - 0.5).floor();
        let f = p - base;
        let w = [bspline(f.x), bspline(f.y), bspline(f.z)];
        (0..27).map(move |i| {
            let o = [i / 9, (i / 3) % 3, i % 3];
            let c = base.as_ivec3() + glam::IVec3::new(o[0] as i32, o[1] as i32, o[2] as i32);
            (c, w[0][o[0]] * w[1][o[1]] * w[2][o[2]])
        })
    };
    for p in &s.particles {
        let v = own * p.f.determinant() * p.volume_correction.exp() / dx.powi(3);
        for (c, w) in nodes(p.x) {
            // the mirrors in z fold the share of the nodes beyond them back
            let z = if c.z < 1 {
                2 - c.z
            } else if c.z > n.z - 2 {
                2 * (n.z - 2) - c.z
            } else {
                c.z
            };
            let half = if z == 1 || z == n.z - 2 { 2.0 } else { 1.0 };
            told[at(glam::IVec3::new(c.x, c.y, z))] += half * w * v;
        }
    }
    for p in &mut s.particles {
        if p.x.x < front + 2.0 * dx || p.x.y < 2.0 * dx {
            continue;
        }
        let near: Vec<(f32, f32)> = nodes(p.x)
            .filter(|(c, _)| c.z >= 1 && c.z <= n.z - 2)
            .map(|(c, w)| (told[at(c)], w))
            .collect();
        // at a free surface the space is not filled
        if near.iter().any(|t| t.0 < 0.8) {
            continue;
        }
        let sum: f32 = near.iter().map(|t| t.1).sum();
        let mean = near.iter().map(|t| t.0 * t.1).sum::<f32>() / sum;
        let much = share * mean.ln();
        let gain = (p.volume_correction - much).max(0.0);
        p.f *= ((p.volume_correction - gain - much) / 3.0).exp();
        p.volume_correction = gain;
    }
}

fn push(name: &str, cell: f32, thin: bool, corrected: bool, units: f32) {
    let size = Vec3::new(88.0 * UNIT, 20.0 * UNIT, 4.0 * cell);
    let mut cfg = GranularConfig::new([0.0; 3], size.to_array())
        .with_mirror(2, 0)
        .with_mirror(2, 1);
    cfg.cell_size = cell;
    cfg.wall_friction = 0.0;
    let mut s = CpuGranular::new(cfg, GranularMaterial::dry_sand());
    let (face, bed) = (8.0 * UNIT, 8.0 * UNIT);
    let back = face - 4.0 * UNIT;
    s.spawn_box([face, 0.0, 0.0], [size.x, bed, size.z], [0.0; 3]);
    s.spawn_box([0.0; 3], [back, bed, size.z], [0.0; 3]);
    s.spawn_box([back, 0.0, 0.0], [face, 3.0 * UNIT, size.z], [0.0; 3]);
    let half = if thin { 0.004 } else { 2.0 * UNIT };
    let shape = ColliderShape::Box {
        half_extents: [half, 6.0 * UNIT, 1.0],
    };
    s.colliders = vec![
        Collider::new(shape, [face - half, 9.0 * UNIT, 0.0])
            .with_friction(0.4)
            .with_thin(thin)
            .with_velocity([SPEED, 0.0, 0.0], [0.0; 3]),
    ];
    let time = 0.5 * UNIT / SPEED;
    let dt = cfg.cfl * cell / (s.materials[0].wave_speed() + SPEED);
    let n = (time / dt).ceil() as usize;
    let own = cfg.particle_volume();
    for part in 0..=(2.0 * units) as usize {
        let front = s.colliders[0].position[0] + half;
        let (mut fill, mut told) = ([0.0f32; 7], [0.0f32; 7]);
        let mut high = 0.0f32;
        for p in &s.particles {
            let ahead = (p.x.x - front) / UNIT;
            if (0.0..4.0).contains(&ahead) {
                high = high.max(p.x.y / UNIT);
            }
            if !(3.0..6.0).contains(&(p.x.y / UNIT)) || ahead < 0.0 {
                continue;
            }
            if let Some(i) = (0..7).find(|&i| ahead < LAYERS[i + 1]) {
                let v = own / ((LAYERS[i + 1] - LAYERS[i]) * 3.0 * UNIT * UNIT * size.z);
                fill[i] += v;
                told[i] += v * p.f.determinant() * p.volume_correction.exp();
            }
        }
        let mut force = 0.0;
        for k in 0..n {
            s.substep(time / n as f32, 0.0);
            s.colliders[0].position[0] += SPEED * time / n as f32;
            force += s.impulses[0].x;
            if corrected && k % 10 == 9 {
                let front = s.colliders[0].position[0] + half;
                correct(&mut s, front, 0.1);
            }
        }
        println!(
            "DRIFT {name} gone {:.1} force {:.1} N/m high {high:.2} fill {fill:.3?} told {told:.3?}",
            0.5 * part as f32,
            force / time / size.z
        );
    }
}

#[test]
#[ignore]
fn drift_thick() {
    push("thick", UNIT, false, false, 40.0);
}
#[test]
#[ignore]
fn drift_thin() {
    push("thin", UNIT, true, false, 40.0);
}
#[test]
#[ignore]
fn drift_fine() {
    push("fine", 0.5 * UNIT, false, false, 40.0);
}
#[test]
#[ignore]
fn drift_corrected() {
    push("corrected", UNIT, false, true, 40.0);
}
#[test]
fn the_correction_leaves_a_true_bed_alone() {
    let mut cfg = GranularConfig::new([0.0; 3], [0.4, 0.4, 4.0 * UNIT]);
    cfg.cell_size = UNIT;
    let mut s = CpuGranular::new(cfg, GranularMaterial::dry_sand());
    s.spawn_box([0.0; 3], [0.4, 0.3, 4.0 * UNIT], [0.0; 3]);
    let inner = |s: &CpuGranular| {
        let deep: Vec<f32> = s
            .particles
            .iter()
            .filter(|p| (p.x - Vec3::new(0.2, 0.15, 0.04)).abs().max_element() < 0.05)
            .map(|p| p.f.determinant() * p.volume_correction.exp())
            .collect();
        deep.iter().sum::<f32>() / deep.len() as f32
    };
    for _ in 0..20 {
        correct(&mut s, -1.0, 0.1);
    }
    let still = inner(&s);
    for p in &mut s.particles {
        p.f = Mat3::from_diagonal(Vec3::splat(1.02));
    }
    for _ in 0..60 {
        correct(&mut s, -1.0, 0.1);
    }
    println!(
        "CORRECTION bed {still:.4} after 6 % too much {:.4}",
        inner(&s)
    );
    assert!((still - 1.0).abs() < 0.01 && (inner(&s) - 1.0).abs() < 0.01);
}

/// Counts, with no change to the solver, what leaves the sand ahead of a pushed board unrecorded:
/// the way grains are moved back onto the face of a thin blade, and the grains that lie inside a
/// thick board. All in cells of soil per cell of depth and width.
fn account(name: &str, thin: bool, record: bool, firm: bool, units: f32) {
    let speed = SPEED;
    let size = Vec3::new(88.0 * UNIT, 36.0 * UNIT, 4.0 * UNIT);
    let mut cfg = GranularConfig::new([0.0; 3], size.to_array())
        .with_mirror(2, 0)
        .with_mirror(2, 1);
    cfg.cell_size = UNIT;
    cfg.wall_friction = 0.0;
    let mut sand = GranularMaterial::dry_sand();
    if firm {
        sand.cohesion = 12e3;
        sand.tensile_strength = 3.6e3;
        sand.density = 1700.0;
        sand.youngs = 15e6;
        sand.yield_surface = molla_granular::YieldSurface::MohrCoulomb;
    }
    let mut s = CpuGranular::new(cfg, sand);
    s.record = record;
    let (face, bed) = (8.0 * UNIT, 8.0 * UNIT);
    let back = face - 4.0 * UNIT;
    s.spawn_box([face, 0.0, 0.0], [size.x, bed, size.z], [0.0; 3]);
    s.spawn_box([back, 0.0, 0.0], [face, 3.0 * UNIT, size.z], [0.0; 3]);
    let half = if thin { 0.004 } else { 2.0 * UNIT };
    let shape = ColliderShape::Box {
        half_extents: [half, 14.0 * UNIT, 1.0],
    };
    s.colliders = vec![
        Collider::new(shape, [face - half, 17.0 * UNIT, 0.0])
            .with_friction(0.4)
            .with_thin(thin)
            .with_velocity([speed, 0.0, 0.0], [0.0; 3]),
    ];
    let time = UNIT / speed;
    let dt = cfg.cfl * UNIT / (s.materials[0].wave_speed() + speed);
    let n = (time / dt).ceil() as usize;
    let dt = time / n as f32;
    // volume of a grain as a part of one cell of travel over the 5 cells of depth and the width
    let part = cfg.particle_volume() / (5.0 * UNIT * UNIT * size.z);
    let ahead: std::collections::HashSet<u32> = s
        .particles
        .iter()
        .filter(|p| p.x.x > face && p.x.y > 3.0 * UNIT)
        .map(|p| p.id)
        .collect();
    let mut moved_back = 0.0;
    let mut passed = std::collections::HashSet::new();
    for gone in 1..=units as usize {
        let mut force = 0.0;
        for _ in 0..n {
            let before: Vec<Vec3> = s.particles.iter().map(|p| p.x).collect();
            s.substep(dt, 0.0);
            force -= s.impulses[0].x / dt / n as f32 / size.z;
            s.colliders[0].position[0] += speed * dt;
            let front = s.colliders[0].position[0] + half;
            for (p, x) in s.particles.iter().zip(&before) {
                let shift = p.x.x - (x.x + dt * p.v.x);
                if thin && (p.x.x - front).abs() < 1e-3 * UNIT && shift > 1e-7 {
                    moved_back += part * shift / UNIT;
                }
            }
        }
        let front = s.colliders[0].position[0] + half;
        let (mut layers, mut first) = ([0.0f32; 4], [0.0f32; 4]);
        for p in s.particles.iter().filter(|p| p.x.y > 3.0 * UNIT) {
            let deep = (front - p.x.x) / UNIT;
            // grains on the face belong to the first cell even where rounding puts them behind it
            if deep < 0.01 && deep >= -2.0 && p.x.y < 8.0 * UNIT {
                let own = part * (p.volume_correction + p.f.determinant().ln()).exp();
                let i = usize::from(deep < -1.0);
                first[i] += part;
                first[2 + i] += own;
            }
            if !ahead.contains(&p.id) || deep <= 0.0 {
                continue;
            }
            if deep < 2.0 * half / UNIT {
                layers[(deep as usize).min(3)] += part;
            } else {
                passed.insert(p.id);
            }
        }
        println!(
            "ACCOUNT {name} gone {gone} force {force:.0} N/m cells 1, 2 and as recorded {first:.3?} inside by cell {layers:.4?} behind {:.4} moved back {moved_back:.4} returned {}",
            passed.len() as f32 * part,
            s.returned
        );
    }
}

#[test]
#[ignore]
fn account_thick() {
    account("thick", false, false, false, 40.0);
}
#[test]
#[ignore]
fn account_thin() {
    account("thin", true, false, false, 40.0);
}
#[test]
#[ignore]
fn account_record() {
    account("record", true, true, false, 40.0);
}
#[test]
#[ignore]
fn account_thick_firm() {
    account("thick-firm", false, false, true, 40.0);
}
#[test]
#[ignore]
fn account_record_firm() {
    account("record-firm", true, true, true, 40.0);
}
