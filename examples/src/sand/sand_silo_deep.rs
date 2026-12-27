use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand, slope};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId};

pub const SPEC: Spec = Spec {
    name: "sand_silo_deep",
    about: "Banded sand drains through a floor slot until the heap closes it, at half speed.",
    look_for: "funnel flow above the slot in 2x slow motion at a steady rate near the Beverloo law W = C rho sqrt(g) D^(3/2), until the heap on the floor grows up to the slot and stops the flow.",
    view: View::Orbit {
        start: camera([-0.2, 0.31, 0.03], 1.17, 0.2, 0.12),
        rate: 0.05,
    },
    seconds: 5.5,
    limits: Limits::DEFAULT,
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
/// Simulated time the flow gets to develop before the discharge rate is fitted (s). The fit
/// ends once the heap's tip is less than one slot width below the slot.
const START_UP: f64 = 0.3;

struct SiloDeep {
    sand: Sand,
    plates: [Collider; 2],
    clock: f64,
    /// Simulated time since the gate dropped (s), negative before.
    since: f64,
    discharged: Vec<(f64, f64)>,
    /// The heap's tip is still more than a slot width below the slot.
    clear: bool,
}

/// The two plates of the floor and the gate that closes the slot between them. The gate reaches
/// a plate thickness past the slot, so that one of them holds the sand up at every node.
fn closed_floor() -> [Collider; 3] {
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
            half_extents: [0.5 * SLOT + PLATE_THICKNESS, 0.5 * PLATE_THICKNESS, DEPTH],
        },
        [0.0, PLATE + 0.5 * PLATE_THICKNESS, 0.5 * DEPTH],
    )
    .with_friction(0.5);
    [plate(-1.0), plate(1.0), gate]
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
    let [left, right, gate] = closed_floor();
    sand.world.set_colliders(&[left, right, gate])?;
    sand.read()?;
    Ok(Box::new(SiloDeep {
        sand,
        plates: [left, right],
        clock: 0.0,
        since: f64::NEG_INFINITY,
        discharged: Vec::new(),
        clear: true,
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

    /// Whether the sand a slot width below the slot has lost more than half the speed of a
    /// free fall from there, as it does where it lands on the heap.
    fn backed_up(&self) -> bool {
        let below = PLATE - SLOT;
        let falls: Vec<f64> = self
            .sand
            .grains
            .iter()
            .filter(|g| g.position[0].abs() < 0.5 * SLOT)
            .filter(|g| (below - 0.25 * SLOT..below).contains(&g.position[1]))
            .map(|g| f64::from(-g.velocity[1]))
            .collect();
        let free = (2.0 * 9.81 * f64::from(SLOT)).sqrt();
        !falls.is_empty() && falls.iter().sum::<f64>() < 0.5 * free * falls.len() as f64
    }

    /// Discharge rate per unit depth while the slot is clear of the heap (kg/s/m).
    fn rate(&self) -> f64 {
        let (t, m): (Vec<f64>, Vec<f64>) = self
            .discharged
            .iter()
            .filter(|(t, _)| *t >= START_UP)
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
    fn slowdown(&self) -> f64 {
        if (HOLD..HOLD + SLOW_FOR).contains(&(self.clock + 1e-9)) {
            SLOW
        } else {
            1.0
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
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
        self.clock += dt * self.slowdown();
        self.sand.step(dt)?;
        if self.since.is_finite() {
            self.since += dt;
            self.clear &= self.since < START_UP || !self.backed_up();
            if self.clear {
                self.discharged.push((self.since, self.below()));
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let d = 0.5 * f64::from(DEPTH);
        let mut solid = Vec::new();
        for c in self.sand.world.colliders() {
            if let ColliderShape::Box { half_extents: h } = c.shape {
                let p = c.position.map(f64::from);
                let pose = Transform::from_translation(Vec3::new(p[0], p[1], d));
                let half = Vec3::new(f64::from(h[0]), f64::from(h[1]), d);
                canvas.cuboid(pose, half, palette::AMBER);
                solid.push((pose, half));
            }
        }
        let h = 0.5 * f64::from(PLATE + PLATE_THICKNESS + FILL + 0.02);
        for x in [-1.0, 1.0] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x * (f64::from(HALF_WIDTH) + 0.006), h, d)),
                Vec3::new(0.006, h, d + 0.006),
                palette::VIOLET,
            );
        }
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, h, -0.006)),
            Vec3::new(f64::from(HALF_WIDTH) + 0.012, h, 0.006),
            palette::mix(palette::STEEL, palette::SKY, 0.35),
        );
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                solid: &solid,
                ..Default::default()
            },
        );
        let drained = format!("sand drained {:6.2} kg", self.below());
        let slowed = format!("{drained}   slow motion x{SLOW}");
        canvas.reserve([&*slowed]);
        canvas.text(if self.slowdown() > 1.0 {
            slowed
        } else {
            drained
        });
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
            Check::at_least(
                "rate fitted before the heap reached the slot",
                self.discharged.last().map_or(0.0, |d| d.0) - START_UP,
                0.5,
                "s",
            ),
            Check::at_least("Beverloo coefficient", c, 0.6, ""),
            Check::at_most("Beverloo coefficient", c, 1.6, ""),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::sand::holds;

    #[test]
    fn the_closed_floor_holds_the_sand_up_at_every_node() {
        let top = PLATE + PLATE_THICKNESS;
        let floor = closed_floor();
        let columns = (HALF_WIDTH / CELL).round() as i32;
        for i in -columns..=columns {
            for depth in [0.25, 0.5, 0.75] {
                let at = [i as f32 * CELL, top - depth * CELL, 0.5 * DEPTH];
                assert!(holds(&floor, at, [0.0, 1.0, 0.0]), "{at:?}");
            }
        }
    }
}
