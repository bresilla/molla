use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand};
use molla_granular::measure::deposit_front;
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId};

pub const SPEC: Spec = Spec {
    name: "sand_collapse_gate",
    about: "A gate lifts and sand slumps into a wedge, 4x slower.",
    look_for: "the gate lifts clear, the column slumps into a wedge in 4x slow motion and the runout lands near Lube et al. 2005, 1.9 a^(2/3) column widths.",
    view: View::Orbit {
        start: camera([0.22, 0.13, 0.06], 0.88, 0.35, 0.26),
        rate: 0.05,
    },
    seconds: 9.4,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.004;
const WIDTH: f32 = 0.1;
const HEIGHT: f32 = 0.3;
const DEPTH: f32 = 0.12;
const BANDS: u32 = 10;
const GATE_SPEED: f32 = 3.0;
const GATE_HALF: [f32; 3] = [0.005, 0.22, 0.5 * DEPTH + 0.01];
/// Scene time held before the gate lifts, then shown slowed by `SLOW` (s).
const HOLD: f64 = 1.0;
const SLOW_FOR: f64 = 6.4;
const SLOW: f64 = 4.0;

struct CollapseGate {
    sand: Sand,
    clock: f64,
    lifted: bool,
    cleared: bool,
    energy0: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [0.65, HEIGHT + 0.04, DEPTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 600_000;
    let material = GranularMaterial {
        friction_angle: 28.0,
        ..GranularMaterial::dry_sand()
    };
    let mut sand = Sand::new(cfg, material)?;
    let band = HEIGHT / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        sand.world.spawn_box(
            [0.0, y, 0.0],
            [WIDTH, y + band, DEPTH],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    let gate = Collider::new(
        ColliderShape::Box {
            half_extents: GATE_HALF,
        },
        [WIDTH + GATE_HALF[0], GATE_HALF[1], 0.5 * DEPTH],
    )
    .with_friction(0.0);
    sand.world.set_colliders(&[gate])?;
    sand.read()?;
    let energy0 = sand.energy();
    Ok(Box::new(CollapseGate {
        sand,
        clock: 0.0,
        lifted: false,
        cleared: false,
        energy0,
    }))
}

impl CollapseGate {
    /// Runout `(front - width) / width` of the deposit.
    fn runout(&self) -> f64 {
        let s = self.sand.world.config().particle_spacing();
        let per_column = (DEPTH / s).round() as usize * (CELL / s).round() as usize;
        let front = deposit_front(&self.sand.points(), 0.0, CELL, per_column / 2);
        f64::from((front - WIDTH) / WIDTH)
    }
}

fn lube() -> f64 {
    1.9 * f64::from(HEIGHT / WIDTH).powf(2.0 / 3.0)
}

impl Scene for CollapseGate {
    fn slowdown(&self) -> f64 {
        if (HOLD..HOLD + SLOW_FOR).contains(&(self.clock + 1e-9)) {
            SLOW
        } else {
            1.0
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        if !self.lifted && self.clock + 1e-9 >= HOLD {
            let gate = Collider {
                linear_velocity: [0.0, GATE_SPEED, 0.0],
                ..self.sand.world.colliders()[0]
            };
            self.sand.world.set_colliders(&[gate])?;
            self.lifted = true;
        }
        let open = self
            .sand
            .world
            .colliders()
            .first()
            .is_some_and(|c| c.position[1] - GATE_HALF[1] > HEIGHT + 0.05);
        if open {
            self.sand.world.set_colliders(&[])?;
            self.cleared = true;
        }
        self.clock += dt * self.slowdown();
        self.sand.step(dt)
    }

    fn draw(&self, canvas: &mut Canvas) {
        let half_height = 0.5 * f64::from(HEIGHT) + 0.02;
        let d = 0.5 * f64::from(DEPTH);
        canvas.cuboid(
            Transform::from_translation(Vec3::new(-0.006, half_height, d)),
            Vec3::new(0.006, half_height, d + 0.01),
            palette::VIOLET,
        );
        for c in self.sand.world.colliders() {
            canvas.cuboid(
                Transform::from_translation(Vec3::from(c.position.map(f64::from))),
                Vec3::from(GATE_HALF.map(f64::from)),
                palette::CORAL,
            );
        }
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.325, 0.0, d)),
            Vec3::new(0.325, 0.001, d + 0.01),
            palette::TEAL,
        );
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                ..Default::default()
            },
        );
        canvas.text(format!("runout / width {:6.2}", self.runout()));
        let expected = format!("expected       {:6.2}", lube());
        let slowed = format!("{expected}   slow motion x{SLOW}");
        canvas.reserve([&*slowed]);
        canvas.text(if self.slowdown() > 1.0 {
            slowed
        } else {
            expected
        });
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: Some(Energy {
                total: self.sand.energy(),
                scale: self.energy0,
            }),
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_least(
                "gate cleared the column",
                f64::from(u8::from(self.cleared)),
                1.0,
                "",
            ),
            Check::within(
                "runout error vs Lube 2005",
                100.0 * (self.runout() / lube() - 1.0),
                25.0,
                "%",
            ),
            Check::at_most("fastest grain at the end", self.sand.fastest(), 0.05, "m/s"),
        ]
    }
}
