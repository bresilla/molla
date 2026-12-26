use crate::harness::prelude::*;
use crate::harness::sand::{Sand, draw_tray};
use molla_granular::{
    Body, BodyId, Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId,
};
use std::collections::VecDeque;

pub const SPEC: Spec = Spec {
    name: "sand_mound",
    about: "Steel balls are driven through a dry and a damp mound of sand, cut open to show the inside.",
    look_for: "both balls bore down to the floor; the dry crater flank stands near 38 deg, and the damp flank more than 15 deg steeper. The bore is a short ring of sand that arches like a small pit wall, so it stands steeper than the free 31 deg heap (38 deg at 3 mm cells, 35.5 at 2 mm).",
    view: View::Orbit {
        start: camera([-0.02, 0.035, 0.05], 0.62, 3.3, 0.2),
        rate: 0.02,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.003;
const CENTRES: [f32; 2] = [-0.16, 0.16];
const RADIUS: f32 = 0.13;
const SLOPE_DEG: f32 = 30.0;
const BANDS: u32 = 6;
const BALL: f32 = 0.028;
const DENSITY: f32 = 7800.0;
const SPEED: f32 = 3.5;
/// Horizontal reach from a ball's axis that counts as its mound (m).
const REACH: f32 = 0.12;
/// Scene times: held still, settling, then the impact slowed by `SLOW` (s).
const STILL: f64 = 0.5;
const SETTLE: f64 = 0.5;
const SLOW_FOR: f64 = 5.0;
const SLOW: f64 = 4.0;
/// Frames, one second, over which the craters and grains must have settled at the end.
const SETTLED: usize = 30;
const COLORS: [Color32; 4] = [
    Color32::from_rgb(230, 201, 148),
    Color32::from_rgb(184, 143, 97),
    Color32::from_rgb(143, 110, 74),
    Color32::from_rgb(102, 74, 48),
];

/// Jittered lattice points of spacing `s` inside the half cone at `cx`.
fn mound(cx: f32, s: f32) -> Vec<[f32; 3]> {
    let height = apex();
    let n = (RADIUS / s).ceil() as i32;
    let mut out = Vec::new();
    let mut h = 0x9e37_79b9u32;
    let mut jitter = || {
        h ^= h << 13;
        h ^= h >> 17;
        h ^= h << 5;
        (h & 0xffff) as f32 / 65535.0
    };
    for i in -n..n {
        for j in 0..(height / s).ceil() as i32 {
            for k in 0..n {
                let p = [
                    (i as f32 + jitter()) * s,
                    (j as f32 + jitter()) * s,
                    (k as f32 + jitter()) * s,
                ];
                let r = (p[0] * p[0] + p[2] * p[2]).sqrt();
                if p[1] < height * (1.0 - r / RADIUS) {
                    out.push([cx + p[0], p[1], p[2]]);
                }
            }
        }
    }
    out
}

/// Energy of both half balls at launch, counted from the start so the launch adds none (J).
fn launch_energy() -> f64 {
    let mass =
        0.5 * f64::from(DENSITY) * 4.0 / 3.0 * std::f64::consts::PI * f64::from(BALL).powi(3);
    let height = f64::from(apex() + BALL + 0.004);
    2.0 * mass * (0.5 * f64::from(SPEED).powi(2) + 9.81 * height)
}

fn apex() -> f32 {
    RADIUS * SLOPE_DEG.to_radians().tan()
}

struct Mounds {
    sand: Sand,
    balls: Vec<BodyId>,
    clock: f64,
    energy0: f64,
    /// Dry flank, damp flank (deg) and fastest grain (m/s) of the last [`SETTLED`] frames.
    recent: VecDeque<[f64; 3]>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([-0.32, 0.0, 0.0], [0.32, 0.2, 0.16]).with_mirror(2, 0);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 20;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    let damp = sand.world.add_material(GranularMaterial::damp_sand())?;
    let band = apex() / BANDS as f32;
    for (cx, material, base) in [(CENTRES[0], MaterialId(0), 0), (CENTRES[1], damp, 2)] {
        let points = mound(cx, cfg.particle_spacing());
        for b in 0..BANDS {
            let layer: Vec<[f32; 3]> = points
                .iter()
                .copied()
                .filter(|p| ((p[1] / band) as u32).min(BANDS - 1) == b)
                .collect();
            sand.world.spawn(&layer, [0.0; 3], material, base + b % 2)?;
        }
    }
    sand.read()?;
    let energy0 = sand.energy() + launch_energy();
    Ok(Box::new(Mounds {
        sand,
        balls: Vec::new(),
        clock: 0.0,
        energy0,
        recent: VecDeque::new(),
    }))
}

impl Mounds {
    fn launch(&mut self) -> Result<()> {
        for cx in CENTRES {
            let mut c = Collider::new(
                ColliderShape::Sphere { radius: BALL },
                [cx, apex() + BALL + 0.004, 0.0],
            );
            c.linear_velocity = [0.0, -SPEED, 0.0];
            let full = Body::solid(c, DENSITY).ok_or("sphere has a solid mass")?;
            let half = Body {
                mass: 0.5 * full.mass,
                ..full
            }
            .with_free_axes([true, true, false], [false, false, true]);
            self.balls.push(self.sand.world.add_body(half)?);
        }
        Ok(())
    }

    fn ball(&self, k: usize) -> Option<Collider> {
        let id = *self.balls.get(k)?;
        self.sand.world.body(id).map(|b| b.collider)
    }

    /// Depth of the ball bottom below the initial apex of mound `k` (m).
    fn bore(&self, k: usize) -> f64 {
        self.ball(k)
            .map_or(f64::NAN, |c| f64::from(apex() - (c.position[1] - BALL)))
    }

    /// Nearest grain distance from ball `k`'s vertical axis in each height slice one particle
    /// spacing thick, over the grains of its mound (m); `None` for empty slices.
    fn profile(&self, k: usize) -> Option<(Collider, Vec<Option<f32>>)> {
        let c = self.ball(k)?;
        let s = self.sand.world.config().particle_spacing();
        let mut r: Vec<Option<f32>> = Vec::new();
        for g in &self.sand.grains {
            let dx = g.position[0] - c.position[0];
            let dz = g.position[2] - c.position[2];
            let d = dx.hypot(dz);
            if d >= REACH || g.position[1] < 0.0 {
                continue;
            }
            let j = (g.position[1] / s) as usize;
            if j >= r.len() {
                r.resize(j + 1, None);
            }
            r[j] = Some(r[j].map_or(d, |x| x.min(d)));
        }
        Some((c, r))
    }

    /// Wall slope of mound `k` between the slices at height `lo` and at 90 % of its sand top,
    /// from the slice centres (deg); `lo` is given as `f(top, ball centre)`. 90 deg when the
    /// wall does not widen upward.
    fn wall(&self, k: usize, lo: impl Fn(f32, f32) -> f32) -> f64 {
        let Some((c, r)) = self.profile(k) else {
            return f64::NAN;
        };
        let s = self.sand.world.config().particle_spacing();
        let Some(top) = r.iter().rposition(Option::is_some) else {
            return f64::NAN;
        };
        let y = |j: usize| (j as f32 + 0.5) * s;
        let top = y(top);
        let (a, b) = (
            (lo(top, c.position[1]) / s) as usize,
            (0.9 * top / s) as usize,
        );
        match (r.get(a).copied().flatten(), r.get(b).copied().flatten()) {
            (Some(ra), Some(rb)) if rb > ra => f64::from((y(b) - y(a)).atan2(rb - ra)).to_degrees(),
            (Some(_), Some(_)) => 90.0,
            _ => f64::NAN,
        }
    }

    /// Crater flank of mound `k` from 10 % to 90 % of its sand top (deg).
    fn flank(&self, k: usize) -> f64 {
        self.wall(k, |top, _| 0.1 * top)
    }

    /// Bore wall of mound `k` from the ball centre (at least 10 % of the top) to 90 % (deg).
    fn upper(&self, k: usize) -> f64 {
        self.wall(k, |top, yc| yc.max(0.1 * top))
    }

    fn ball_energy(&self) -> f64 {
        self.balls
            .iter()
            .filter_map(|&id| self.sand.world.body(id))
            .map(|b| {
                let v = b.collider.linear_velocity.map(f64::from);
                let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                f64::from(b.mass) * (0.5 * v2 + 9.81 * f64::from(b.collider.position[1]))
            })
            .sum()
    }
}

impl Scene for Mounds {
    fn step(&mut self, dt: f64) -> Result<()> {
        let held = self.clock < STILL;
        let impact = STILL + SETTLE;
        if self.balls.is_empty() && self.clock + 1e-9 >= impact {
            self.launch()?;
        }
        let slow = (impact..impact + SLOW_FOR).contains(&self.clock);
        self.clock += dt;
        if held {
            return Ok(());
        }
        self.sand.step(if slow { dt / SLOW } else { dt })?;
        if !self.balls.is_empty() {
            if self.recent.len() == SETTLED {
                self.recent.pop_front();
            }
            let fastest = self.sand.fastest();
            self.recent
                .push_back([self.flank(0), self.flank(1), fastest]);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        draw_tray(
            canvas,
            (-0.32, 0.32),
            (0.0, 0.16),
            0.012,
            true,
            palette::AMBER,
        );
        self.sand.draw(canvas, f64::from(CELL), &COLORS);
        for (k, name) in ["dry ", "damp"].iter().enumerate() {
            if let Some(c) = self.ball(k) {
                canvas.ball(
                    Vec3::from(c.position.map(f64::from)),
                    f64::from(BALL),
                    palette::cycle(3 * (k + 1)),
                );
                canvas.text(format!(
                    "{name} bore {:5.1} mm  ball {:+5.2} m/s  flank {:4.1} deg  wall above centre {:4.1} deg",
                    1e3 * self.bore(k),
                    c.linear_velocity[1],
                    self.flank(k),
                    self.upper(k)
                ));
            }
        }
        let impact = STILL + SETTLE;
        if (impact..impact + SLOW_FOR).contains(&self.clock) {
            canvas.text(format!("slow motion x{SLOW}"));
        }
    }

    fn sample(&self) -> Result<Sample> {
        let balls = if self.balls.is_empty() {
            launch_energy()
        } else {
            self.ball_energy()
        };
        Ok(Sample {
            finite: self.sand.finite() && balls.is_finite(),
            energy: Some(Energy {
                total: balls + self.sand.energy(),
                scale: self.energy0,
            }),
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let speed = (0..2)
            .filter_map(|k| self.ball(k))
            .map(|c| f64::from(c.linear_velocity[1].abs()))
            .fold(f64::NAN, f64::max);
        let bottoms: Vec<f64> = (0..2)
            .filter_map(|k| self.ball(k))
            .map(|c| f64::from(c.position[1] - BALL))
            .collect();
        let floor = bottoms.iter().copied().fold(f64::NAN, f64::min);
        let reach = bottoms.iter().copied().fold(f64::NAN, f64::max);
        let (dry, damp) = (self.flank(0), self.flank(1));
        let spread = |i: usize| {
            let (lo, hi) = self
                .recent
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), r| {
                    (lo.min(r[i]), hi.max(r[i]))
                });
            if self.recent.len() < SETTLED {
                f64::NAN
            } else {
                hi - lo
            }
        };
        let fastest = self.recent.iter().map(|r| r[2]).fold(f64::NAN, f64::max);
        vec![
            Check::at_least("dry crater flank slope", dry, 33.0, "deg"),
            Check::at_most("dry crater flank slope", dry, 40.0, "deg"),
            Check::at_least("damp flank over the dry flank", damp - dry, 15.0, "deg"),
            Check::at_most(
                "dry flank change over the last second",
                spread(0),
                0.5,
                "deg",
            ),
            Check::at_most(
                "damp flank change over the last second",
                spread(1),
                0.5,
                "deg",
            ),
            Check::at_least("ball bottom above the floor", 1e3 * floor, -1.0, "mm"),
            Check::at_most("highest ball bottom over the floor", 1e3 * reach, 1.0, "mm"),
            Check::at_most("ball speed at the end", speed, 0.05, "m/s"),
            Check::at_most("fastest grain over the last second", fastest, 0.05, "m/s"),
        ]
    }
}
