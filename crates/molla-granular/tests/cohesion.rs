//! Damp sand: Drucker-Prager with Mohr-Coulomb cohesion and a mean-stress
//! tension cap. A vertical cut in cohesive soil stands up to the Rankine
//! height h_c = 4 c / (rho g) tan(45 + phi / 2) (Terzaghi 1943), so a block
//! of damp sand keeps its face where dry sand slumps.
//!
//! Blocks are half-columns in plane strain against the frictionless back
//! wall of a thin frictionless channel with a rough floor. In plane strain
//! with radial return the out-of-plane deviator vanishes, so the cone
//! `|dev tau| <= alpha (-tr tau) + k` acts as Mohr-Coulomb with
//! `sin(phi_e) = 3 alpha / sqrt(2)` and `c_e cos(phi_e) = k / sqrt(2)`; the
//! critical height is checked against Rankine with those values. A cut
//! with full tension stands to at most 3.83 / 4 of it (Chen 1975, limit
//! analysis) and with tension cracks to about 2.67 / 4.
//!
//! Run with `make test-granular-cohesion`.

use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
    drucker_prager_alpha, drucker_prager_intercept,
};

const CELL: f32 = 0.0025;
const LAYERS: f32 = 4.0;
const PHI: f32 = 30.0;
const G: f32 = 9.81;

struct Cut {
    height: f32,
    /// Slope of the face between 10% and 90% of the height, degrees.
    face_angle: f32,
    /// Advance of the toe at 10% of the height, as a fraction of the height.
    toe_advance: f32,
    speed: f32,
}

impl Cut {
    fn stands(&self) -> bool {
        self.face_angle > 80.0
    }
}

fn soil(cohesion: f32) -> GranularMaterial {
    GranularMaterial {
        friction_angle: PHI,
        cohesion,
        tensile_strength: cohesion,
        ..GranularMaterial::damp_sand()
    }
}

/// Rankine height of the Mohr-Coulomb surface the cone of `m` acts as in
/// plane strain.
fn plane_strain_rankine(m: &GranularMaterial) -> f32 {
    let alpha = drucker_prager_alpha(m.friction_angle);
    let k = drucker_prager_intercept(m.friction_angle, m.cohesion);
    let phi = (3.0 * alpha / 2.0f32.sqrt()).asin();
    let c = k / 2.0f32.sqrt() / phi.cos();
    4.0 * c / (m.density * G) * (std::f32::consts::FRAC_PI_4 + phi / 2.0).tan()
}

/// Release a block `height` tall and as wide against the back wall and let
/// it settle.
fn cut(engine: &molla_compute::Engine, material: GranularMaterial, height: f32) -> Cut {
    let width = height;
    let thickness = LAYERS * CELL;
    let mut cfg = GranularConfig::new(
        [0.0, 0.0, 0.0],
        [width + 3.0 * height, 1.05 * height + 0.02, thickness],
    );
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 18;
    let mut world = GranularWorld::new(engine, cfg, material).unwrap();
    world
        .spawn_box(
            [0.0, 0.0, 0.0],
            [width, height, thickness],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let duration = 0.4 + 6.0 * (height / G).sqrt();
    for _ in 0..(duration * 60.0).ceil() as u32 {
        world.step(1.0 / 60.0).unwrap();
    }
    let ps = world.read_particles().unwrap();
    let face_at = |y: f32| {
        ps.iter()
            .filter(|p| (p.position[1] - y).abs() < 0.05 * height)
            .map(|p| p.position[0])
            .fold(0.0f32, f32::max)
    };
    let (toe, top) = (face_at(0.1 * height), face_at(0.9 * height));
    let face_angle = (0.8 * height).atan2((toe - top).max(0.0)).to_degrees();
    let speed = ps
        .iter()
        .map(|p| glam::Vec3::from(p.velocity).length())
        .fold(0.0f32, f32::max);
    Cut {
        height,
        face_angle,
        toe_advance: (toe - width) / height,
        speed,
    }
}

fn report(name: &str, c: &Cut) {
    println!(
        "{name}: {:.1} mm block, face {:.1} deg, toe advance {:.1}%, max speed {:.4} m/s",
        1e3 * c.height,
        c.face_angle,
        1e2 * c.toe_advance,
        c.speed
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn damp_cut_stands_where_dry_sand_slumps() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let height = 0.06;
    let dry = cut(&engine, soil(0.0), height);
    let damp_soil = soil(400.0);
    let damp = cut(&engine, damp_soil, height);
    report("dry", &dry);
    report("damp", &damp);
    println!(
        "damp plane-strain Rankine height {:.1} mm",
        1e3 * plane_strain_rankine(&damp_soil)
    );
    assert!(
        dry.face_angle < 60.0,
        "dry sand kept a {} deg face",
        dry.face_angle
    );
    assert!(
        dry.toe_advance > 0.2,
        "dry toe advanced only {}",
        dry.toe_advance
    );
    assert!(
        damp.stands(),
        "damp sand slumped to {} deg",
        damp.face_angle
    );
    assert!(
        damp.toe_advance.abs() < 0.05,
        "damp toe moved {}",
        damp.toe_advance
    );
    assert!(
        damp.speed < 0.02,
        "damp block still moving at {} m/s",
        damp.speed
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn critical_height_grows_with_cohesion_as_rankine() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let factors = [0.4f32, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2];
    let mut measured = Vec::new();
    for cohesion in [100.0f32, 200.0] {
        let material = soil(cohesion);
        let theory = plane_strain_rankine(&material);
        let mut last_standing = None;
        let mut first_failing = None;
        for &f in &factors {
            let c = cut(&engine, material, f * theory);
            report(&format!("c {cohesion:.0} Pa, {f:.2} h_c"), &c);
            if c.stands() {
                last_standing = Some(f);
            } else {
                first_failing = Some(f);
                break;
            }
        }
        let (Some(mut lo), Some(mut hi)) = (last_standing, first_failing) else {
            panic!("c {cohesion}: no stand/fail bracket in {factors:?}");
        };
        for _ in 0..3 {
            let mid = 0.5 * (lo + hi);
            let c = cut(&engine, material, mid * theory);
            report(&format!("c {cohesion:.0} Pa, {mid:.3} h_c"), &c);
            if c.stands() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let h = 0.5 * (lo + hi) * theory;
        println!(
            "c {cohesion:.0} Pa: stands to {:.1} mm, fails by {:.1} mm; plane-strain Rankine {:.1} mm, Mohr-Coulomb Rankine {:.1} mm",
            1e3 * lo * theory,
            1e3 * hi * theory,
            1e3 * theory,
            1e3 * material.critical_height(G)
        );
        measured.push((h, theory));
    }
    let ratio = measured[1].0 / measured[0].0;
    println!("critical height ratio for twice the cohesion {ratio:.2}");
    for (h, theory) in &measured {
        assert!(
            (0.6..1.0).contains(&(h / theory)),
            "critical height {h} m against plane-strain Rankine {theory} m"
        );
    }
    assert!((1.6..2.4).contains(&ratio), "ratio {ratio}");
}

/// Press a wide flat punch `DEPTH` into a plane-strain bed ten times
/// stiffer than `material`, lift it and let the bed settle. Returns the
/// slope in degrees of the imprint wall between 10% and 60% of the imprint
/// depth, and that depth.
fn stamp(engine: &molla_compute::Engine, material: GranularMaterial) -> (f32, f32) {
    const BED: f32 = 0.06;
    const HALF: f32 = 0.02;
    const DEPTH: f32 = 0.02;
    const SPEED: f32 = 0.1;
    const FRAME: f32 = 1.0 / 60.0;
    let thickness = LAYERS * CELL;
    const LEN: f32 = 0.16;
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [LEN, BED + 0.04, thickness]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 17;
    let stiff = GranularMaterial {
        youngs: 10.0 * material.youngs,
        ..material
    };
    let mut world = GranularWorld::new(engine, cfg, stiff).unwrap();
    world
        .spawn_box(
            [0.0, 0.0, 0.0],
            [LEN, BED, thickness],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    for _ in 0..18 {
        world.step(FRAME).unwrap();
    }
    let half_height = 0.05;
    let shape = ColliderShape::Box {
        half_extents: [HALF, half_height, 0.1],
    };
    let mut punch = Collider::new(shape, [0.0, BED + half_height + 0.003, 0.0]).with_friction(0.5);
    let press = ((0.003 + DEPTH) / SPEED / FRAME).round() as u32;
    for (frames, speed) in [(press, -SPEED), (6, 0.0), (30, SPEED), (60, 0.0)] {
        punch.linear_velocity = [0.0, speed, 0.0];
        world.set_colliders(&[punch]).unwrap();
        for _ in 0..frames {
            world.step(FRAME).unwrap();
        }
        punch = world.colliders()[0];
    }
    let bin = 0.5 * CELL;
    let n = (LEN / bin) as usize;
    let mut top = vec![0.0f32; n];
    for p in world.read_positions().unwrap() {
        let i = ((p[0] / bin) as usize).min(n - 1);
        top[i] = top[i].max(p[1]);
    }
    let x = |i: usize| (i as f32 + 0.5) * bin;
    let floor = mean(&top[..((HALF - 2.0 * CELL) / bin) as usize]);
    let far = mean(&top[(0.13 / bin) as usize..]);
    let depth = far - floor;
    let crossing = |level: f32| {
        let i = top.iter().position(|&h| h > level).unwrap();
        let (h0, h1) = (top[i - 1], top[i]);
        x(i - 1) + bin * (level - h0) / (h1 - h0)
    };
    let rise = 0.5 * depth;
    let run = crossing(floor + 0.6 * depth) - crossing(floor + 0.1 * depth);
    (rise.atan2(run.max(0.0)).to_degrees(), depth)
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

#[test]
#[ignore = "needs a GPU adapter"]
fn damp_stamp_keeps_steeper_walls_than_dry() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (dry, dry_depth) = stamp(&engine, soil(0.0));
    let (damp, damp_depth) = stamp(&engine, soil(150.0));
    println!(
        "imprint wall: dry {dry:.1} deg ({:.1} mm deep), damp {damp:.1} deg ({:.1} mm deep)",
        1e3 * dry_depth,
        1e3 * damp_depth
    );
    assert!(damp_depth > 0.008, "damp imprint only {damp_depth} m deep");
    assert!(dry_depth > 0.003, "dry imprint only {dry_depth} m deep");
    assert!(damp > 60.0, "damp wall {damp} deg");
    assert!(damp > dry + 20.0, "damp {damp} deg against dry {dry} deg");
}
