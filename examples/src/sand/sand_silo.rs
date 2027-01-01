use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand, slope};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId};

pub const SPEC: Spec = Spec {
    name: "sand_silo",
    about: "Layered sand drains through a slot in the floor of a silo.",
    look_for: "funnel flow above the slot and a steady discharge rate near the Beverloo law W = C rho sqrt(g) D^(3/2).",
    view: View::Orbit {
        start: camera([-0.04, 0.185, 0.015], 0.68, 0.25, 0.12),
        rate: 0.03,
    },
    seconds: 6.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.005;
const HALF_WIDTH: f32 = 0.15;
const PLATE: f32 = 0.15;
const PLATE_THICKNESS: f32 = 0.01;
const FILL: f32 = 0.2;
const DEPTH: f32 = 0.03;
const SLOT: f32 = 0.045;
const BANDS: u32 = 5;
const OPEN: f64 = 0.5;
const WINDOW: (f64, f64) = (0.3, 1.1);

struct Silo {
    sand: Sand,
    plates: [Collider; 2],
    time: f64,
    discharged: Vec<(f64, f64)>,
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
    cfg.max_particles = 1 << 17;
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
    Ok(Box::new(Silo {
        sand,
        plates: [left, right],
        time: 0.0,
        discharged: Vec::new(),
    }))
}

impl Silo {
    fn below(&self) -> f64 {
        let n = self
            .sand
            .grains
            .iter()
            .filter(|g| g.position[1] < PLATE - 2.0 * CELL)
            .count();
        n as f64 * self.sand.grain_mass()
    }

    /// Discharge rate per unit depth over the window after opening (kg/s/m).
    fn rate(&self) -> f64 {
        let (t, m): (Vec<f64>, Vec<f64>) = self
            .discharged
            .iter()
            .filter(|(t, _)| (OPEN + WINDOW.0..=OPEN + WINDOW.1).contains(t))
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

impl Scene for Silo {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        let colliders = self.sand.world.colliders().to_vec();
        if self.time >= OPEN && colliders.len() == 3 && colliders[2].linear_velocity[1] == 0.0 {
            let opening = Collider {
                linear_velocity: [0.0, -2.0, 0.0],
                ..colliders[2]
            };
            self.sand
                .world
                .set_colliders(&[self.plates[0], self.plates[1], opening])?;
        }
        if colliders.len() == 3 && colliders[2].position[1] < PLATE - 0.06 {
            self.sand.world.set_colliders(&self.plates)?;
        }
        self.sand.step(dt)?;
        self.discharged.push((self.time, self.below()));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let mut solid = Vec::new();
        for c in self.sand.world.colliders() {
            if let ColliderShape::Box { half_extents: h } = c.shape {
                let p = c.position.map(f64::from);
                let pose =
                    Transform::from_translation(Vec3::new(p[0], p[1], 0.5 * f64::from(DEPTH)));
                let half = Vec3::new(f64::from(h[0]), f64::from(h[1]), 0.5 * f64::from(DEPTH));
                canvas.cuboid(pose, half, palette::AMBER);
                solid.push((pose, half));
            }
        }
        let h = 0.5 * f64::from(PLATE + PLATE_THICKNESS + FILL + 0.02);
        for x in [-1.0, 1.0] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(
                    x * (f64::from(HALF_WIDTH) + 0.004),
                    h,
                    0.5 * f64::from(DEPTH),
                )),
                Vec3::new(0.004, h, 0.5 * f64::from(DEPTH) + 0.004),
                palette::VIOLET,
            );
        }
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, h, -0.004)),
            Vec3::new(f64::from(HALF_WIDTH) + 0.008, h, 0.004),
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
        canvas.text(format!("sand drained {:6.2} kg", self.below()));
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
