//! Tight bodies on the reference solver: a pushed blade lets no sand through beside its edges and
//! takes up no more than a thin layer of it, sand and body together keep their momentum, and sand
//! at rest presses on them as on any other.

use glam::{DVec3, Quat, Vec3};
use molla_granular::cpu::{CpuGranular, CpuParticle};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, SdfGrid, SdfId};

const CELL: f32 = 0.02;

/// A box of half extents `half`, as its own shape or as a distance grid.
fn body(s: &mut CpuGranular, half: Vec3, at: Vec3, sampled: bool) -> Collider {
    let shape = if sampled {
        let pad = Vec3::splat(2.0 * CELL);
        let (lo, hi) = ((-half - pad).to_array(), (half + pad).to_array());
        s.grids = vec![SdfGrid::from_fn(lo, hi, 0.25 * CELL, |p| {
            let q = p.abs() - half;
            q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
        })];
        ColliderShape::Grid { sdf: SdfId(0) }
    } else {
        ColliderShape::Box {
            half_extents: half.to_array(),
        }
    };
    Collider::new(shape, at.to_array()).with_friction(0.4)
}

/// Share of the moved sand that goes in at the front of a blade 2.8 cells thick and out at its
/// back, when it is pushed for 10 cells with its lower edge and one side edge in the sand. Then the
/// sand in the blade, as the thickness in cells of a layer over its face.
fn through(tight: bool, sampled: bool) -> (f32, f32) {
    let size = Vec3::new(25.0, 11.0, 9.0) * CELL;
    let mut cfg = GranularConfig::new([0.0; 3], size.to_array()).with_mirror(2, 0);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    let mut s = CpuGranular::new(cfg, GranularMaterial::dry_sand());
    let (bed, low, speed) = (7.0 * CELL, 3.4 * CELL, 1.0);
    let half = Vec3::new(1.4, 4.0, 4.3) * CELL;
    let centre = Vec3::new(7.0 * CELL, low + half.y, 0.0);
    s.spawn_box([0.0; 3], [size.x, bed, size.z], [0.0; 3]);
    s.particles
        .retain(|p| !(p.x - centre).abs().cmplt(half).all());
    let blade = body(&mut s, half, centre, sampled);
    s.colliders = vec![
        blade
            .with_tight(tight)
            .with_velocity([speed, 0.0, 0.0], [0.0; 3]),
    ];
    let home: Vec<Vec3> = s.particles.iter().map(|p| p.x).collect();
    let mut from = vec![0; home.len()];
    let mut passed = vec![false; home.len()];
    let dt = cfg.cfl * CELL / (s.materials[0].wave_speed() + speed);
    for _ in 0..(10.0 * CELL / speed / dt) as usize {
        s.substep(dt, 0.0);
        s.colliders[0].position[0] += speed * dt;
        let at = Vec3::from(s.colliders[0].position);
        for (i, p) in s.particles.iter().enumerate() {
            let q = p.x - at;
            let now = match q.x {
                _ if q.y.abs() >= half.y || q.z.abs() >= half.z => 0,
                x if x >= half.x => 1,
                x if x <= -half.x => -1,
                _ => from[i],
            };
            passed[i] |= from[i] == 1 && now == -1;
            from[i] = now;
        }
    }
    let moved = |i: &usize| (s.particles[*i].x - home[*i]).length() > CELL;
    let all = (0..home.len()).filter(moved).count();
    let out = (0..home.len()).filter(moved).filter(|i| passed[*i]).count();
    let share = out as f32 / all as f32;
    let at = Vec3::from(s.colliders[0].position);
    let inside = |p: &&CpuParticle| (p.x - at).abs().cmplt(half).all();
    let held = s.particles.iter().filter(inside).count() as f32 * cfg.particle_volume();
    let layer = held / ((bed - low) * half.z * CELL);
    println!(
        "THROUGH tight {tight} sampled {sampled}: {out} of {all} = {share:.4}, layer {layer:.2}"
    );
    (share, layer)
}

#[test]
fn a_pushed_blade_lets_nothing_through_beside_its_edges() {
    for sampled in [false, true] {
        assert!(through(false, sampled).0 > 0.03, "nothing to hold");
        let (share, layer) = through(true, sampled);
        assert!(share <= 0.001, "{share}");
        assert!(layer < 1.0, "{layer}");
    }
}

/// Momentum of the grains and their angular momentum about the world origin, with the spin each
/// carries.
fn momentum(s: &CpuGranular) -> (DVec3, DVec3) {
    let m = f64::from(s.materials[0].density * s.config.particle_volume());
    let d = 0.25 * CELL * CELL;
    let spin = |p: &CpuParticle| {
        let c = p.c;
        let turn = Vec3::new(
            c.y_axis.z - c.z_axis.y,
            c.z_axis.x - c.x_axis.z,
            c.x_axis.y - c.y_axis.x,
        );
        p.x.as_dvec3().cross(p.v.as_dvec3()) + (d * turn).as_dvec3()
    };
    (
        m * s.particles.iter().map(|p| p.v.as_dvec3()).sum::<DVec3>(),
        m * s.particles.iter().map(spin).sum::<DVec3>(),
    )
}

#[test]
fn sand_and_a_tight_body_keep_their_momentum() {
    for sampled in [false, true] {
        let size = Vec3::splat(16.0 * CELL);
        let mut cfg = GranularConfig::new([0.0; 3], size.to_array());
        cfg.cell_size = CELL;
        cfg.gravity = [0.0; 3];
        let mut s = CpuGranular::new(cfg, GranularMaterial::dry_sand());
        let (lo, hi) = (Vec3::new(4.0, 3.0, 3.0), Vec3::new(8.0, 13.0, 13.0));
        s.spawn_box(
            (lo * CELL).to_array(),
            (hi * CELL).to_array(),
            [0.3, 0.1, 0.0],
        );
        let half = Vec3::new(1.3, 3.0, 3.0) * CELL;
        let bar = body(&mut s, half, Vec3::new(10.3, 8.0, 8.0) * CELL, sampled);
        s.colliders = vec![
            bar.with_tight(true)
                .with_rotation(Quat::from_rotation_z(0.3).to_array())
                .with_velocity([-1.5, 0.0, 0.1], [0.5, 0.0, 2.0]),
        ];
        let (p0, l0) = momentum(&s);
        let (dt, mut given, mut turned) = (2e-4, DVec3::ZERO, DVec3::ZERO);
        let mut most = 0;
        for k in 0..250 {
            s.substep(dt, k as f32 * dt);
            given += s.impulses[0].as_dvec3();
            turned += s.turns[0].as_dvec3();
            most += s.particles.iter().filter(|p| p.sunk.is_some()).count();
        }
        let (p1, l1) = momentum(&s);
        let off = (p1 + given - p0).length() / given.length();
        let turned_off = (l1 + turned - l0).length() / turned.length();
        println!(
            "MOMENTUM sampled {sampled}: given {given}, off {off:.2e}, turn off {turned_off:.2e}, {most} times a grain inside"
        );
        assert!(most > 1000, "{most}");
        assert!(off < 2e-5 && turned_off < 2e-5, "{off} {turned_off}");
    }
}

/// Mean pushes on a wall and on a floor of sand at rest, N.
fn pushes(tight: bool) -> [f32; 2] {
    let size = Vec3::new(14.0, 20.0, 4.0) * CELL;
    let mut cfg = GranularConfig::new([0.0; 3], size.to_array())
        .with_mirror(2, 0)
        .with_mirror(2, 1);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    let mut s = CpuGranular::new(cfg, GranularMaterial::dry_sand());
    let (wall, floor) = (5.0 * CELL, 5.3 * CELL);
    let high = floor + 8.0 * CELL;
    s.spawn_box([wall, floor, 0.0], [size.x, high, size.z], [0.0; 3]);
    let back = 4.0 * CELL;
    let solid = |half_extents: [f32; 3], at: [f32; 3]| {
        Collider::new(ColliderShape::Box { half_extents }, at)
            .with_friction(0.0)
            .with_tight(tight)
    };
    s.colliders = vec![
        solid([back, 1.0, 1.0], [wall - back, 0.0, 0.0]),
        solid([1.0, back, 1.0], [0.0, floor - back, 0.0]),
    ];
    let dt = cfg.cfl * CELL / s.materials[0].wave_speed();
    let n = (0.4 / dt) as usize;
    let mut sum = [0.0; 2];
    for _ in 0..n {
        s.substep(dt, 0.0);
        sum[0] -= s.impulses[0].x / (n as f32 * dt);
        sum[1] -= s.impulses[1].y / (n as f32 * dt);
    }
    sum
}

#[test]
fn sand_at_rest_presses_on_a_tight_wall_as_on_any_other() {
    let (plain, tight) = (pushes(false), pushes(true));
    println!("REST plain {plain:?} N, tight {tight:?} N");
    for (a, b) in plain.into_iter().zip(tight) {
        assert!(a > 1.0 && (b / a - 1.0).abs() < 0.01, "{a} {b}");
    }
}
