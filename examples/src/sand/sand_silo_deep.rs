use crate::harness::prelude::*;
use crate::harness::sand::{LAYERS, Sand, slope};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId};

pub const SPEC: Spec = Spec {
    name: "sand_silo_deep",
    about: "A seven-band silo 0.4 m wide, filled 0.35 m deep in a 60 mm slab, draining through a 60 mm slot when its gate drops, the geometry of tests/silo.rs (molla-granular).",
    look_for: "funnel flow above the slot in 2x slow motion, a heap growing on the floor and a steady discharge rate near the Beverloo law W = C rho sqrt(g) D^(3/2).",
    view: View::Orbit {
        start: camera([0.0, 0.3, 0.03], 1.05, 0.2, 0.12),
        rate: 0.05,
    },
    seconds: 11.5,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: true,
    build,
};

const CELL: f32 = 0.004;
const HALF_WIDTH: f32 = 0.2;
const PLATE: f32 = 0.25;
const PLATE_THICKNESS: f32 = 0.012;
const FILL: f32 = 0.35;
const DEPTH: f32 = 0.06;
const SLOT: f32 = 0.06;
const BANDS: u32 = 7;
/// Scene time held before the gate drops, then shown slowed by `SLOW` (s).
const HOLD: f64 = 1.0;
const SLOW_FOR: f64 = 9.0;
const SLOW: f64 = 2.0;
/// Simulated window after the gate drops over which the discharge rate is fitted (s).
const WINDOW: (f64, f64) = (0.3, 1.5);

struct SiloDeep {
    sand: Sand,
    plates: [Collider; 2],
    clock: f64,
    /// Simulated time since the gate dropped (s), negative before.
    since: f64,
    discharged: Vec<(f64, f64)>,
}

fn build() -> Result<Box<dyn Scene>> {
    let top = PLATE + PLATE_THICKNESS + FILL + 0.02;
    let mut cfg = GranularConfig::new([-HALF_WIDTH, 0.0, 0.0], [HALF_WIDTH, top, DEPTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 21;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    let floor = PLATE + PLATE_THICKNESS;
    let band = FILL / BANDS as f32;
    for b in 0..BANDS {
        let y = floor + b as f32 * band;
        sand.world.spawn_box(
            [-HALF_WIDTH, y, 0.0],
            [HALF_WIDTH, y + band, DEPTH],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    let half = 0.5 * (HALF_WIDTH - 0.5 * SLOT) + 0.02;
    let plate = |side: f32| {
        Collider::new(
            ColliderShape::Box {
                half_extents: [half, 0.5 * PLATE_THICKNESS, DEPTH],
            },
            [
                side * (0.5 * SLOT + half),
                PLATE + 0.5 * PLATE_THICKNESS,
                0.5 * DEPTH,
            ],
        )
        .with_friction(0.5)
    };
    let gate = Collider::new(
        ColliderShape::Box {
            half_extents: [0.5 * SLOT + 0.004, 0.5 * PLATE_THICKNESS, DEPTH],
        },
        [0.0, PLATE + 0.5 * PLATE_THICKNESS, 0.5 * DEPTH],
    )
    .with_friction(0.5);
    let plates = [plate(-1.0), plate(1.0)];
    sand.world.set_colliders(&[plates[0], plates[1], gate])?;
    sand.read()?;
    Ok(Box::new(SiloDeep {
        sand,
        plates,
        clock: 0.0,
        since: f64::NEG_INFINITY,
        discharged: Vec::new(),
    }))
}

impl SiloDeep {
    fn below(&self) -> f64 {
        let n = self
            .sand
            .grains
            .iter()
            .filter(|g| g.position[1] < PLATE - 2.0 * CELL)
            .count();
        n as f64 * self.sand.grain_mass()
    }

    /// Discharge rate per unit depth over the window after the gate drops (kg/s/m).
    fn rate(&self) -> f64 {
        let (t, m): (Vec<f64>, Vec<f64>) = self
            .discharged
            .iter()
            .filter(|(t, _)| (WINDOW.0..=WINDOW.1).contains(t))
            .copied()
            .unzip();
        if t.len() < 3 {
            return f64::NAN;
        }
        slope(&t, &m) / f64::from(DEPTH)
    }

    fn beverloo(&self) -> f64 {
        let rho = f64::from(GranularMaterial::dry_sand().density);
        self.rate() / (rho * 9.81f64.sqrt() * f64::from(SLOT).powf(1.5))
    }
}

impl Scene for SiloDeep {
    fn step(&mut self, dt: f64) -> Result<()> {
        let slow = (HOLD..HOLD + SLOW_FOR).contains(&self.clock);
        let colliders = self.sand.world.colliders().to_vec();
        if self.clock + 1e-9 >= HOLD
            && colliders.len() == 3
            && colliders[2].linear_velocity[1] == 0.0
        {
            let opening = Collider {
                linear_velocity: [0.0, -2.0, 0.0],
                ..colliders[2]
            };
            self.sand
                .world
                .set_colliders(&[self.plates[0], self.plates[1], opening])?;
            self.since = 0.0;
        }
        if colliders.len() == 3 && colliders[2].position[1] < PLATE - 0.08 {
            self.sand.world.set_colliders(&self.plates)?;
        }
        let dt_sim = if slow { dt / SLOW } else { dt };
        self.clock += dt;
        self.sand.step(dt_sim)?;
        if self.since.is_finite() {
            self.since += dt_sim;
            self.discharged.push((self.since, self.below()));
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let d = 0.5 * f64::from(DEPTH);
        for c in self.sand.world.colliders() {
            if let ColliderShape::Box { half_extents: h } = c.shape {
                let p = c.position.map(f64::from);
                canvas.cuboid(
                    Transform::from_translation(Vec3::new(p[0], p[1], d)),
                    Vec3::new(f64::from(h[0]), f64::from(h[1]), d),
                    palette::STEEL,
                );
            }
        }
        let h = 0.5 * f64::from(PLATE + PLATE_THICKNESS + FILL + 0.02);
        for x in [-1.0, 1.0] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x * (f64::from(HALF_WIDTH) + 0.006), h, d)),
                Vec3::new(0.006, h, d + 0.006),
                palette::GRAPHITE,
            );
        }
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, h, -0.006)),
            Vec3::new(f64::from(HALF_WIDTH) + 0.012, h, 0.006),
            palette::GRAPHITE,
        );
        self.sand.draw(canvas, f64::from(CELL), &LAYERS);
        if (HOLD..HOLD + SLOW_FOR).contains(&self.clock) {
            canvas.text(format!("slow motion x{SLOW}"));
        }
        canvas.text(format!("discharged {:7.3} kg", self.below()));
        let c = self.beverloo();
        if c.is_finite() {
            canvas.text(format!("W / (rho sqrt(g) D^1.5) {c:5.2}"));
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
        let c = self.beverloo();
        vec![
            Check::at_least(
                "gate dropped clear",
                f64::from(u8::from(self.sand.world.colliders().len() == 2)),
                1.0,
                "",
            ),
            Check::at_least("Beverloo coefficient", c, 0.6, ""),
            Check::at_most("Beverloo coefficient", c, 1.6, ""),
        ]
    }
}
