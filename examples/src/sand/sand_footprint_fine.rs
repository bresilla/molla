use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand, draw_tray};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId, Particle, SdfGrid,
};

pub const SPEC: Spec = Spec {
    name: "sand_footprint_fine",
    about: "A shoe sole presses 18 mm into banded sand and lifts away, cut open and shown at half speed.",
    look_for: "the press, hold and lift in 2x slow motion; both pads leave an imprint near the press depth, the arch between them stays shallow and a rim rises around the outline.",
    view: View::Orbit {
        start: camera([0.0, 0.063, 0.02], 0.48, 3.6, 0.3),
        rate: 0.06,
    },
    seconds: 8.7,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.003;
const HALF_LENGTH: f32 = 0.16;
const DEPTH: f32 = 0.12;
const BED: f32 = 0.06;
const BANDS: u32 = 6;
const HALF_THICK: f32 = 0.015;
const CORNER: f32 = 0.015;
const HOVER: f32 = 0.01;
const PRESS: f32 = 0.018;
const SPEED: f32 = 0.05;
/// Hold at full depth, then the lift height (s, m).
const HOLD: f64 = 0.3;
const LIFT: f32 = 0.1;
/// The press, hold and lift are shown slowed by this factor.
const SLOW: f64 = 2.0;
/// Pads as centre x, centre z, half length and half width.
const PADS: [[f32; 4]; 2] = [[0.05, 0.0, 0.045, 0.035], [-0.06, 0.0, 0.03, 0.028]];

/// Distance of a box from its corner offsets `a`, `b`.
fn corner(a: f32, b: f32) -> f32 {
    a.max(0.0).hypot(b.max(0.0)) + a.max(b).min(0.0)
}

/// Signed distance to the sole outline in the ground plane.
fn outline(x: f32, z: f32) -> f32 {
    PADS.iter()
        .map(|&[cx, cz, hx, hz]| {
            corner(
                (x - cx).abs() - (hx - CORNER),
                (z - cz).abs() - (hz - CORNER),
            ) - CORNER
        })
        .fold(f32::INFINITY, f32::min)
}

fn sole() -> SdfGrid {
    SdfGrid::from_fn([-0.1, -0.025, -0.045], [0.105, 0.025, 0.045], 0.0025, |p| {
        corner(outline(p.x, p.z), p.y.abs() - HALF_THICK)
    })
}

/// Ends of the press, hold and lift in simulated time (s).
fn phases() -> [f64; 3] {
    let press = f64::from((HOVER + PRESS) / SPEED);
    let hold = press + HOLD;
    [press, hold, hold + f64::from(LIFT / SPEED)]
}

struct FootprintFine {
    sand: Sand,
    /// Highest grain before the press, which the sole hovers above (m).
    surface: f32,
    /// Mean column top before the press (m).
    level: f32,
    deepest: f32,
    time: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([-HALF_LENGTH, 0.0, 0.0], [HALF_LENGTH, 0.25, DEPTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 21;
    let material = GranularMaterial {
        youngs: 10.0 * GranularMaterial::dry_sand().youngs,
        ..GranularMaterial::dry_sand()
    };
    let mut sand = Sand::new(cfg, material)?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        sand.world.spawn_box(
            [-HALF_LENGTH, y, 0.0],
            [HALF_LENGTH, y + band, DEPTH],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    for _ in 0..20 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let surface = sand
        .grains
        .iter()
        .map(|g| g.position[1])
        .fold(0.0, f32::max);
    let tops = heights(&sand.grains, |x, z| x.abs() < 0.14 && z < 0.1);
    let level = tops.iter().sum::<f32>() / tops.len().max(1) as f32;
    let sdf = sand.world.add_sdf(sole())?;
    let stamp = Collider::new(
        ColliderShape::Grid { sdf },
        [0.0, surface + HALF_THICK + HOVER, 0.0],
    )
    .with_friction(0.5);
    sand.world.set_colliders(&[stamp])?;
    Ok(Box::new(FootprintFine {
        sand,
        surface,
        level,
        deepest: f32::INFINITY,
        time: 0.0,
    }))
}

/// Top grain height of each 5 mm column where `keep(x, z)` holds.
fn heights(grains: &[Particle], keep: impl Fn(f32, f32) -> bool) -> Vec<f32> {
    let column = 0.005;
    let mut top = std::collections::HashMap::new();
    for g in grains {
        let key = (
            (g.position[0] / column).floor() as i32,
            (g.position[2] / column).floor() as i32,
        );
        let h = top.entry(key).or_insert(f32::NEG_INFINITY);
        *h = h.max(g.position[1]);
    }
    top.into_iter()
        .filter(|&((i, k), _)| keep((i as f32 + 0.5) * column, (k as f32 + 0.5) * column))
        .map(|(_, h)| h)
        .collect()
}

impl FootprintFine {
    fn stamp(&self) -> Collider {
        self.sand.world.colliders()[0]
    }

    fn pressed(&self) -> f32 {
        self.surface - self.deepest
    }

    fn depth(&self, keep: impl Fn(f32, f32) -> bool) -> f32 {
        let h = heights(&self.sand.grains, keep);
        self.level - h.iter().sum::<f32>() / h.len().max(1) as f32
    }

    fn forefoot(&self) -> f32 {
        self.depth(|x, z| (x - 0.05).abs() < 0.012 && z < 0.01)
    }

    fn arch(&self) -> f32 {
        self.depth(|x, z| (x + 0.0125).abs() < 0.005 && z < 0.012)
    }

    fn rim(&self) -> f32 {
        let ring = heights(&self.sand.grains, |x, z| {
            (0.004..0.016).contains(&outline(x, z)) && x.abs() < 0.14
        });
        ring.iter().sum::<f32>() / ring.len().max(1) as f32 - self.level
    }
}

impl Scene for FootprintFine {
    fn slowdown(&self) -> f64 {
        if self.time < phases()[2] { SLOW } else { 1.0 }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let [press, hold, lift] = phases();
        let speed = match self.time {
            t if t < press => -SPEED,
            t if t < hold => 0.0,
            t if t < lift => SPEED,
            _ => 0.0,
        };
        let mut stamp = self.stamp();
        stamp.linear_velocity = [0.0, speed, 0.0];
        self.sand.world.set_colliders(&[stamp])?;
        self.sand.step(dt)?;
        self.time += dt;
        self.deepest = self.deepest.min(self.stamp().position[1] - HALF_THICK);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (x, z) = (f64::from(HALF_LENGTH), f64::from(DEPTH));
        draw_tray(
            canvas,
            (-x, x),
            (0.0, z),
            f64::from(BED),
            true,
            palette::TEAL,
        );
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                detail: 8,
                ..Default::default()
            },
        );
        let y = f64::from(self.stamp().position[1]);
        let t = f64::from(HALF_THICK);
        for [cx, _, hx, hz] in PADS {
            let r = f64::from(CORNER.min(0.5 * hz));
            let (cx, hx, hz) = (f64::from(cx), f64::from(hx), f64::from(hz));
            canvas.cuboid(
                Transform::from_translation(Vec3::new(cx, y, 0.5 * (hz - r))),
                Vec3::new(hx, t, 0.5 * (hz - r)),
                palette::VIOLET,
            );
            canvas.cuboid(
                Transform::from_translation(Vec3::new(cx, y, hz - 0.5 * r)),
                Vec3::new(hx - r, t, 0.5 * r),
                palette::VIOLET,
            );
            for side in [-1.0, 1.0] {
                let a = Vec3::new(cx + side * (hx - r), y - t, hz - r);
                canvas.cylinder(a, a + Vec3::Y * 2.0 * t, r, palette::VIOLET);
            }
        }
        if self.time < phases()[2] {
            canvas.text(format!("slow motion x{SLOW}"));
        }
        if self.deepest.is_finite() {
            canvas.text(format!(
                "pressed {:4.1} mm  forefoot imprint {:4.1} mm  rim {:+4.1} mm",
                1e3 * self.pressed(),
                1e3 * self.forefoot(),
                1e3 * self.rim()
            ));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let pressed = f64::from(self.pressed());
        vec![
            Check::at_most(
                "press depth error",
                100.0 * (pressed / f64::from(PRESS) - 1.0).abs(),
                10.0,
                "%",
            ),
            Check::at_most(
                "forefoot imprint error vs press",
                100.0 * (f64::from(self.forefoot()) / pressed - 1.0).abs(),
                25.0,
                "%",
            ),
            Check::at_most(
                "arch imprint over press",
                f64::from(self.arch()) / pressed,
                0.5,
                "",
            ),
            Check::at_least("rim rise", 1e3 * f64::from(self.rim()), 0.5, "mm"),
            Check::at_most("fastest grain at the end", self.sand.fastest(), 0.05, "m/s"),
        ]
    }
}
