//! A shoe sole sampled into an SDF grid is pressed into dry sand and lifted.
//! The imprint keeps the stamp depth under both pads, the gap under the arch
//! stays shallow and the displaced sand heaves into a rim around the outline.
//! The bed is cut in half along the frictionless z = 0 wall; the sand is ten
//! times stiffer than the preset to keep the elastic rebound on lifting small.
//!
//! Run with `make test-granular-footprint`.

use glam::{Vec2, Vec3};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId, SdfGrid,
};

const CELL: f32 = 0.004;
const BED: f32 = 0.06;
const HALF_THICK: f32 = 0.015;
const DEPTH: f32 = 0.015;
const SPEED: f32 = 0.1;
const FRAME: f32 = 1.0 / 60.0;
const COLUMN: f32 = 0.005;
const PADS: [(Vec2, Vec2); 2] = [
    (Vec2::new(0.05, 0.0), Vec2::new(0.045, 0.035)),
    (Vec2::new(-0.06, 0.0), Vec2::new(0.03, 0.028)),
];

fn rounded_rect(p: Vec2, center: Vec2, half: Vec2, r: f32) -> f32 {
    let q = (p - center).abs() - (half - Vec2::splat(r));
    q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0) - r
}

/// Signed distance to the sole outline in the ground plane.
fn outline(x: f32, z: f32) -> f32 {
    let p = Vec2::new(x, z);
    PADS.iter()
        .map(|&(c, h)| rounded_rect(p, c, h, 0.015))
        .fold(f32::INFINITY, f32::min)
}

fn sole() -> SdfGrid {
    SdfGrid::from_fn(
        [-0.1, -0.025, -0.045],
        [0.105, 0.025, 0.045],
        0.0025,
        |p: Vec3| {
            let w = Vec2::new(outline(p.x, p.z), p.y.abs() - HALF_THICK);
            w.max(Vec2::ZERO).length() + w.x.max(w.y).min(0.0)
        },
    )
}

/// Top grain height per `COLUMN` square over the half bed.
struct Heights {
    min: [f32; 2],
    n: [usize; 2],
    top: Vec<f32>,
}

impl Heights {
    fn of(world: &GranularWorld, cfg: &GranularConfig) -> Self {
        let min = [cfg.domain_min[0], cfg.domain_min[2]];
        let n = [
            ((cfg.domain_max[0] - min[0]) / COLUMN) as usize,
            ((cfg.domain_max[2] - min[1]) / COLUMN) as usize,
        ];
        let mut top = vec![f32::NEG_INFINITY; n[0] * n[1]];
        for p in world.read_positions().unwrap() {
            let i = (((p[0] - min[0]) / COLUMN) as usize).min(n[0] - 1);
            let k = (((p[2] - min[1]) / COLUMN) as usize).min(n[1] - 1);
            top[i * n[1] + k] = top[i * n[1] + k].max(p[1]);
        }
        Self { min, n, top }
    }

    /// Column centres and heights where `keep(x, z)` holds.
    fn columns(&self, keep: impl Fn(f32, f32) -> bool) -> Vec<f32> {
        let mut out = Vec::new();
        for i in 0..self.n[0] {
            for k in 0..self.n[1] {
                let x = self.min[0] + (i as f32 + 0.5) * COLUMN;
                let z = self.min[1] + (k as f32 + 0.5) * COLUMN;
                if keep(x, z) {
                    out.push(self.top[i * self.n[1] + k]);
                }
            }
        }
        out
    }
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

#[test]
#[ignore = "needs a GPU adapter"]
fn footprint_keeps_the_sole_and_heaves_a_rim() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let mut cfg = GranularConfig::new([-0.16, 0.0, 0.0], [0.16, 0.15, 0.09]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 19;
    let sand = GranularMaterial {
        youngs: 10.0 * GranularMaterial::dry_sand().youngs,
        ..GranularMaterial::dry_sand()
    };
    let mut world = GranularWorld::new(&engine, cfg, sand).unwrap();
    world
        .spawn_box(
            [-0.16, 0.0, 0.0],
            [0.16, BED, 0.09],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    for _ in 0..18 {
        world.step(FRAME).unwrap();
    }
    let flat = Heights::of(&world, &cfg);
    let surface = mean(&flat.columns(|x, z| x.abs() < 0.14 && z < 0.08));
    let sdf = world.add_sdf(sole()).unwrap();
    let start = surface + HALF_THICK + 0.005;
    let mut stamp =
        Collider::new(ColliderShape::Grid { sdf }, [0.0, start, 0.0]).with_friction(0.5);
    let press = ((0.005 + DEPTH) / SPEED / FRAME).round() as u32;
    let phases = [(press, -SPEED), (6, 0.0), (18, SPEED), (12, 0.0)];
    let mut deepest = f32::INFINITY;
    let mut held = None;
    for (phase, (frames, speed)) in phases.into_iter().enumerate() {
        stamp.linear_velocity = [0.0, speed, 0.0];
        world.set_colliders(&[stamp]).unwrap();
        for _ in 0..frames {
            world.step(FRAME).unwrap();
        }
        stamp = world.colliders()[0];
        deepest = deepest.min(stamp.position[1] - HALF_THICK);
        if phase == 1 {
            held = Some(Heights::of(&world, &cfg));
        }
    }
    let pressed = surface - deepest;
    let held = held.unwrap();
    let after = Heights::of(&world, &cfg);
    let fore = |x: f32, z: f32| (x - 0.05).abs() < 0.015 && z < 0.015;
    let heel = |x: f32, z: f32| (x + 0.06).abs() < 0.01 && z < 0.012;
    let depth = |h: &Heights, keep: &dyn Fn(f32, f32) -> bool| surface - mean(&h.columns(keep));
    let held_fore = depth(&held, &fore);
    let pads = [
        ("forefoot", depth(&after, &fore)),
        ("heel", depth(&after, &heel)),
    ];
    let arch = depth(&after, &|x, z| (x + 0.0125).abs() < 0.006 && z < 0.015);
    let ring = after.columns(|x, z| (0.004..0.02).contains(&outline(x, z)) && x.abs() < 0.14);
    let rim = ring.iter().map(|h| h - surface).fold(f32::MIN, f32::max);
    let heave = mean(&ring) - surface;
    let far_field = |x: f32, z: f32| x.abs() > 0.13 && z > 0.07;
    let far = mean(&after.columns(far_field)) - mean(&flat.columns(far_field));
    println!(
        "stamp pressed {:.1} mm, forefoot {:.1} mm under it; after lift forefoot {:.1} mm, heel {:.1} mm, arch {:.1} mm deep; rim peak +{:.1} mm, ring mean {:+.2} mm; far field rise {:+.2} mm",
        1e3 * pressed,
        1e3 * held_fore,
        1e3 * pads[0].1,
        1e3 * pads[1].1,
        1e3 * arch,
        1e3 * rim,
        1e3 * heave,
        1e3 * far
    );
    assert!(
        (pressed / DEPTH - 1.0).abs() < 0.1,
        "stamp went {pressed} m deep"
    );
    assert!(
        (held_fore / pressed - 1.0).abs() < 0.1,
        "sand under the held stamp sits {held_fore} m deep"
    );
    for (name, d) in pads {
        assert!(
            (d / pressed - 1.0).abs() < 0.2,
            "{name} imprint {d} m for a {pressed} m press"
        );
    }
    assert!(arch < 0.5 * pressed, "arch imprint {arch} m");
    assert!(
        heave > 0.0 && rim > 0.2 * pressed,
        "no rim: peak {rim} m, mean {heave} m"
    );
}
