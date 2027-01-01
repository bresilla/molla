//! Forced-slip rigid wheel in a plane-strain dry-sand bed against the
//! Wong-Reece model; the wheel is wheel A of arXiv:1901.10667: radius 0.1 m,
//! width 0.05 m, 20 N. Towed resistance is compared with Wong-Reece on Bekker
//! parameters measured by a plate pushed into the same bed, driven pull and
//! torque with the published dry-sand set of arXiv:2606.06790 (table 2).
//!
//! Run with `make test-granular-wheel`.

mod wong_reece;

use molla_granular::{
    Collider, ColliderShape, DrivenWheel, GranularConfig, GranularMaterial, GranularWorld,
    MaterialId, WheelReport,
};
use wong_reece::{WongReeceSoil, WongReeceWheel};

const CELL: f32 = 0.005;
const RADIUS: f32 = 0.1;
const WIDTH: f32 = 0.05;
const LOAD: f32 = 20.0;
const SPEED: f32 = 0.2;
const LENGTH: f32 = 0.8;
const BED: f32 = 0.12;
const START: f32 = 0.15;
const TRAVEL: f32 = 0.45;
const AVERAGE: f32 = 1.0;
const FRAME: f32 = 1.0 / 60.0;
const PLATE: f32 = 0.05;
const PLATE_SPEED: f32 = 0.05;

/// Settled plane-strain bed and the height of its top grains.
fn bed(engine: &molla_compute::Engine) -> (GranularWorld, f32) {
    let top = BED + 2.0 * RADIUS + 0.02;
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [LENGTH, top, WIDTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 19;
    let mut world = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box(
            [0.0, 0.0, 0.0],
            [LENGTH, BED, WIDTH],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    for _ in 0..18 {
        world.step(FRAME).unwrap();
    }
    let mut heights: Vec<f32> = world
        .read_positions()
        .unwrap()
        .iter()
        .map(|p| p[1])
        .collect();
    heights.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let top = heights.len() / 100;
    let surface = heights[..top].iter().sum::<f32>() / top as f32;
    (world, surface)
}

/// Bekker `(k, n)` of `p = k z^n` from a plate `PLATE` long pushed down at constant speed.
fn plate_sinkage(engine: &molla_compute::Engine) -> (f64, f64) {
    let (mut world, surface) = bed(engine);
    let half = [0.5 * PLATE, 0.02, WIDTH];
    let start = [0.5 * LENGTH, surface + half[1], 0.5 * WIDTH];
    let plate = Collider::new(ColliderShape::Box { half_extents: half }, start)
        .with_velocity([0.0, -PLATE_SPEED, 0.0], [0.0; 3]);
    world.set_colliders(&[plate]).unwrap();
    let (mut zs, mut ps) = (Vec::new(), Vec::new());
    for _ in 0..(0.03 / PLATE_SPEED / FRAME) as u32 {
        world.step(FRAME).unwrap();
        let depth = surface - (world.colliders()[0].position[1] - half[1]);
        let pressure = world.read_wrenches().unwrap()[0].force[1] / (PLATE * WIDTH);
        if depth > 0.004 && pressure > 0.0 {
            zs.push(f64::from(depth).ln());
            ps.push(f64::from(pressure).ln());
        }
    }
    let n = zs.len() as f64;
    let (mz, mp) = (zs.iter().sum::<f64>() / n, ps.iter().sum::<f64>() / n);
    let szp: f64 = zs.iter().zip(&ps).map(|(z, p)| (z - mz) * (p - mp)).sum();
    let szz: f64 = zs.iter().map(|z| (z - mz) * (z - mz)).sum();
    let exponent = szp / szz;
    ((mp - exponent * mz).exp(), exponent)
}

/// Mean report over the last `AVERAGE` seconds of a run at `slip`.
fn drive(engine: &molla_compute::Engine, slip: f32) -> WheelReport {
    let (mut world, surface) = bed(engine);
    let wheel = DrivenWheel {
        radius: RADIUS,
        width: WIDTH + 4.0 * CELL,
        load: LOAD,
        forward_speed: SPEED,
        slip,
        friction: 0.6,
    };
    let gravity = world.config().gravity[1];
    let id = world
        .add_body(wheel.body([START, surface, 0.5 * WIDTH], gravity))
        .unwrap();
    let frames = (TRAVEL / SPEED / FRAME).round() as u32;
    let window = (AVERAGE / FRAME).round() as u32;
    let mut sum = WheelReport::default();
    for frame in 0..frames {
        world.step(FRAME).unwrap();
        if frame + window >= frames {
            let r = wheel.report(
                world.body(id).unwrap(),
                &world.body_load(id).unwrap(),
                surface,
            );
            let w = window as f32;
            sum.drawbar_pull += r.drawbar_pull / w;
            sum.driving_torque += r.driving_torque / w;
            sum.normal_load += r.normal_load / w;
            sum.sinkage += r.sinkage / w;
            sum.slip = r.slip;
        }
    }
    sum
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wheel_loads_follow_wong_reece_in_sign_and_size() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (k, n) = plate_sinkage(&engine);
    let material = GranularMaterial::dry_sand();
    let calibrated = WongReeceSoil {
        density: f64::from(material.density),
        exponent: n,
        cohesive_modulus: 0.0,
        frictional_modulus: k,
        cohesion: 0.0,
        friction_angle: f64::from(material.friction_angle),
        ..WongReeceSoil::dry_sand()
    };
    println!(
        "plate sinkage: p = {:.3e} z^{n:.2} Pa ({:.1} kPa at 1 cm)",
        k,
        1e-3 * k * 0.01f64.powf(n)
    );
    let model = WongReeceWheel::new(f64::from(RADIUS), f64::from(WIDTH));
    let published = WongReeceSoil::dry_sand();
    println!(
        "slip | MPM pull N, torque N m, sinkage mm | Wong-Reece calibrated | published dry sand"
    );
    let mut runs = Vec::new();
    for s in [0.0f32, 0.2, 0.4, 0.6] {
        let r = drive(&engine, s);
        let c = model
            .settle(&calibrated, f64::from(LOAD), f64::from(s))
            .unwrap();
        let p = model
            .settle(&published, f64::from(LOAD), f64::from(s))
            .unwrap();
        println!(
            "{s:.1}  | {:+6.2} {:6.3} {:5.1} | {:+6.2} {:6.3} {:5.1} | {:+6.2} {:6.3} {:5.1}  (load {:.2} N)",
            r.drawbar_pull,
            r.driving_torque,
            1e3 * r.sinkage,
            c.drawbar_pull,
            c.driving_torque,
            1e3 * c.sinkage,
            p.drawbar_pull,
            p.driving_torque,
            1e3 * p.sinkage,
            r.normal_load
        );
        runs.push((s, r, c, p));
    }
    let ratio = |a: f32, b: f64| f64::from(a) / b;
    let order = 1.0 / 3.0..3.0;
    for (s, r, c, p) in &runs {
        assert!(
            (r.normal_load / LOAD - 1.0).abs() < 0.05,
            "wheel not carried: {r:?}"
        );
        if *s == 0.0 {
            assert!(
                r.drawbar_pull < 0.0 && order.contains(&ratio(r.drawbar_pull, c.drawbar_pull)),
                "towed resistance {r:?} vs calibrated {c:?}"
            );
        } else {
            assert!(
                order.contains(&ratio(r.drawbar_pull, p.drawbar_pull)),
                "slip {s}: pull {r:?} vs published {p:?}"
            );
            assert!(
                order.contains(&ratio(r.driving_torque, p.driving_torque)),
                "slip {s}: torque {r:?} vs published {p:?}"
            );
        }
    }
    for pair in runs.windows(2) {
        let (a, b) = (&pair[0].1, &pair[1].1);
        assert!(
            b.drawbar_pull > a.drawbar_pull,
            "pull does not rise with slip"
        );
        assert!(
            b.driving_torque > a.driving_torque,
            "torque does not rise with slip"
        );
        assert!(b.sinkage > a.sinkage, "sinkage does not rise with slip");
    }
}
