use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand, draw_tray};
use molla_granular::{
    Body, BodyId, Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId,
};

pub const SPEC: Spec = Spec {
    name: "sand_impact_large",
    about: "Steel balls drop from three heights into layered sand, cut open and shown eight times slower.",
    look_for: "the impacts in 8x slow motion, deeper craters for higher drops near the Ambroso et al. 2005 depth law d ~ H^(1/3), and the balls coming to rest.",
    view: View::Orbit {
        start: camera([0.0, 0.11, 0.03], 0.7, 3.3, 0.32),
        rate: 0.05,
    },
    seconds: 6.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.004;
const HALF_WIDTH: f32 = 0.3;
const DEPTH: f32 = 0.15;
const BED: f32 = 0.1;
const BANDS: u32 = 5;
const RADIUS: f32 = 0.03;
const DENSITY: f32 = 7800.0;
const DROPS: [(f32, f32); 3] = [(-0.19, 0.04), (0.0, 0.15), (0.19, 0.4)];
/// Scene time held before the drop, then shown slowed by `SLOW` (s).
const HOLD: f64 = 0.5;
const SLOW_FOR: f64 = 4.0;
const SLOW: f64 = 8.0;

struct ImpactLarge {
    sand: Sand,
    balls: Vec<BodyId>,
    surface: f32,
    clock: f64,
    energy0: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([-HALF_WIDTH, 0.0, 0.0], [HALF_WIDTH, 0.6, DEPTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 21;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        sand.world.spawn_box(
            [-HALF_WIDTH, y, 0.0],
            [HALF_WIDTH, y + band, DEPTH],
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
    let mut scene = ImpactLarge {
        sand,
        balls: Vec::new(),
        surface,
        clock: 0.0,
        energy0: 0.0,
    };
    scene.energy0 = scene.energy() + drop_energy(surface);
    Ok(Box::new(scene))
}

/// Energy of the three half balls hanging at their drop heights (J).
fn drop_energy(surface: f32) -> f64 {
    let mass =
        0.5 * f64::from(DENSITY) * 4.0 / 3.0 * std::f64::consts::PI * f64::from(RADIUS).powi(3);
    DROPS
        .iter()
        .map(|&(_, h)| mass * 9.81 * f64::from(surface + h + RADIUS))
        .sum()
}

impl ImpactLarge {
    fn drop_balls(&mut self) -> Result<()> {
        for (x, h) in DROPS {
            let at = [x, self.surface + h + RADIUS, 0.0];
            let full = Body::solid(
                Collider::new(ColliderShape::Sphere { radius: RADIUS }, at),
                DENSITY,
            )
            .ok_or("sphere has a solid mass")?;
            let half = Body {
                mass: 0.5 * full.mass,
                ..full
            }
            .with_free_axes([true, true, false], [false, false, true]);
            self.balls.push(self.sand.world.add_body(half)?);
        }
        Ok(())
    }

    fn ball(&self, id: BodyId) -> Collider {
        self.sand.world.body(id).map_or_else(
            || Collider::new(ColliderShape::Sphere { radius: RADIUS }, [f32::NAN; 3]),
            |b| b.collider,
        )
    }

    fn depth(&self, id: BodyId) -> f64 {
        f64::from(self.surface - (self.ball(id).position[1] - RADIUS))
    }

    fn energy(&self) -> f64 {
        let balls: f64 = if self.balls.is_empty() {
            drop_energy(self.surface)
        } else {
            self.balls
                .iter()
                .filter_map(|&id| self.sand.world.body(id))
                .map(|b| {
                    let v = b.collider.linear_velocity.map(f64::from);
                    let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    f64::from(b.mass) * (0.5 * v2 + 9.81 * f64::from(b.collider.position[1]))
                })
                .sum()
        };
        balls + self.sand.energy()
    }
}

/// Ambroso et al. 2005 eq. 2: d = 0.14 / mu (rho_b / rho_g)^(1/2) D^(2/3) H^(1/3).
fn ambroso(drop: f64, depth: f64) -> f64 {
    let mu = 33.0f64.to_radians().tan();
    let ratio = (f64::from(DENSITY) / f64::from(GranularMaterial::dry_sand().density)).sqrt();
    0.14 / mu * ratio * (2.0 * f64::from(RADIUS)).powf(2.0 / 3.0) * (drop + depth).powf(1.0 / 3.0)
}

impl Scene for ImpactLarge {
    fn slowdown(&self) -> f64 {
        if (HOLD..HOLD + SLOW_FOR).contains(&(self.clock + 1e-9)) {
            SLOW
        } else {
            1.0
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        if self.balls.is_empty() && self.clock + 1e-9 >= HOLD {
            self.drop_balls()?;
        }
        self.clock += dt * self.slowdown();
        self.sand.step(dt)
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (x, z) = (f64::from(HALF_WIDTH), f64::from(DEPTH));
        let rim = f64::from(BED);
        draw_tray(canvas, (-x, x), (0.0, z), rim, true, palette::TEAL);
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                ..Default::default()
            },
        );
        let colors = [palette::CORAL, palette::VIOLET, palette::LIME];
        for ((&id, (_, h)), color) in self.balls.iter().zip(DROPS).zip(colors) {
            let c = self.ball(id);
            canvas.ball(
                Vec3::from(c.position.map(f64::from)),
                f64::from(RADIUS),
                color,
            );
            let d = self.depth(id);
            let state = if d < 0.0 {
                "in the air".to_string()
            } else {
                format!("depth {:5.1} mm", 1e3 * d)
            };
            canvas.text(format!(
                "drop {h:4.2} m  {state:<14}  expected {:5.1} mm",
                1e3 * ambroso(f64::from(h), d.max(0.0))
            ));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: Some(Energy {
                total: self.energy(),
                scale: self.energy0,
            }),
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let depths: Vec<f64> = self.balls.iter().map(|&id| self.depth(id)).collect();
        let mut checks = vec![Check::at_least(
            "balls dropped",
            self.balls.len() as f64,
            DROPS.len() as f64,
            "",
        )];
        for (d, (_, h)) in depths.iter().zip(DROPS) {
            checks.push(Check::at_most(
                format!("depth error vs Ambroso, {h} m drop"),
                100.0 * (d / ambroso(f64::from(h), *d) - 1.0).abs(),
                50.0,
                "%",
            ));
        }
        let rising = depths.windows(2).filter(|p| p[1] <= p[0]).count();
        checks.push(Check::at_most(
            "depth not rising with drop",
            rising as f64,
            0.0,
            "",
        ));
        let speed = self
            .balls
            .iter()
            .map(|&id| f64::from(self.ball(id).linear_velocity[1].abs()))
            .fold(0.0, f64::max);
        checks.push(Check::at_most("ball speed at the end", speed, 0.05, "m/s"));
        checks
    }
}
