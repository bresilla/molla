use crate::harness::outdoor;
use crate::harness::prelude::*;
use molla_geometry::convex_cut::{CellFace, ConvexCell, FaceOrigin};
use molla_solvers::strands::{Bond, BondMaterial, Fiber, Pin, StepConfig, StrandModel, step_cpu};

pub const SPEC: Spec = Spec {
    name: "rope_bridge",
    about: "A plank bridge drops from a V shape, sways and settles into a smooth hanging curve.",
    look_for: "the deck swings down from the V, sways, and settles into a smooth hanging curve whose sag matches the catenary of the same length.",
    view: View::Orbit {
        start: camera([0.0, 1.7, 0.0], 7.6, 0.05, 0.14),
        rate: 0.03,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const PLANKS: usize = 20;
const PITCH: f64 = 0.27;
const THICK: f64 = 0.025;
const WIDTH: f64 = 0.5;
const SPAN: f64 = 4.2;
const DECK_Y: f64 = 2.6;
const DECK_LEN: f64 = 1.0;
const DENSITY: f64 = 500.0;
const DT: f64 = 1.0 / 240.0;

struct RopeBridge {
    model: StrandModel,
    config: StepConfig,
    catenary_sag: f64,
    chain_sag: f64,
    broken: usize,
    max_gap: f64,
    deck_drift: f64,
    decks: [Transform; 2],
}

/// Closed box cell with outward counter-clockwise faces.
fn box_cell(half: Vec3) -> Result<ConvexCell> {
    let vertices = (0..8)
        .map(|i| {
            Vec3::new(
                if i & 1 == 0 { -half.x } else { half.x },
                if i & 2 == 0 { -half.y } else { half.y },
                if i & 4 == 0 { -half.z } else { half.z },
            )
        })
        .collect();
    let faces = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ]
    .into_iter()
    .map(|v| CellFace {
        vertices: v.to_vec(),
        origin: FaceOrigin::Exterior,
    })
    .collect();
    Ok(ConvexCell::new(vertices, faces)?)
}

/// Sag of the uniform catenary of length `length` hung between level points `span` apart.
pub fn catenary_sag(span: f64, length: f64) -> f64 {
    let (mut lo, mut hi) = (1e-6 * span, 1e6 * span);
    for _ in 0..200 {
        let a = (lo * hi).sqrt();
        if 2.0 * a * (span / (2.0 * a)).sinh() > length {
            lo = a;
        } else {
            hi = a;
        }
    }
    let a = (lo * hi).sqrt();
    a * ((span / (2.0 * a)).cosh() - 1.0)
}

/// Sag of `links` equal rigid links of length `pitch` hung on frictionless hinges between
/// level points `span` apart (link weight shared equally by its two hinges).
pub fn chain_sag(links: usize, pitch: f64, span: f64) -> f64 {
    let slope = |k: usize, h: f64| ((links as f64 - 1.0) * 0.5 - k as f64) / h;
    let width = |h: f64| {
        (0..links)
            .map(|k| pitch / (1.0 + slope(k, h).powi(2)).sqrt())
            .sum::<f64>()
    };
    let (mut lo, mut hi) = (1e-6_f64, 1e6_f64);
    for _ in 0..200 {
        let h = (lo * hi).sqrt();
        if width(h) > span {
            hi = h;
        } else {
            lo = h;
        }
    }
    let h = (lo * hi).sqrt();
    (0..links / 2)
        .map(|k| pitch * slope(k, h) / (1.0 + slope(k, h).powi(2)).sqrt())
        .sum()
}

fn build() -> Result<Box<dyn Scene>> {
    let length = PLANKS as f64 * PITCH;
    let half_span = SPAN * 0.5;
    let drop = ((length * 0.5).powi(2) - half_span.powi(2)).sqrt();
    let left = Vec3::new(-half_span, DECK_Y, 0.0);
    let right = Vec3::new(half_span, DECK_Y, 0.0);
    let bottom = Vec3::new(0.0, DECK_Y - drop, 0.0);
    let mut points = Vec::with_capacity(PLANKS + 1);
    for k in 0..=PLANKS {
        let t = k as f64 / PLANKS as f64;
        points.push(if t <= 0.5 {
            left.lerp(bottom, 2.0 * t)
        } else {
            bottom.lerp(right, 2.0 * t - 1.0)
        });
    }
    let plank = box_cell(Vec3::new(PITCH * 0.5, THICK, WIDTH))?;
    let deck = box_cell(Vec3::new(DECK_LEN * 0.5, THICK, WIDTH))?;
    let decks = [
        Transform::from_translation(left - Vec3::X * DECK_LEN * 0.5),
        Transform::from_translation(right + Vec3::X * DECK_LEN * 0.5),
    ];
    let mut fibers = Vec::new();
    for (i, pose) in decks.iter().enumerate() {
        let mut fiber = Fiber::new(i as u64, deck.clone(), DENSITY, *pose)?;
        fiber.pin = Some(Pin {
            local_point: Vec3::ZERO,
            pose: *pose,
        });
        fibers.push(fiber);
    }
    for k in 0..PLANKS {
        let d = points[k + 1] - points[k];
        let pose = Transform::new(
            (points[k] + points[k + 1]) * 0.5,
            Quat::from_rotation_arc(Vec3::X, d.normalize()),
        );
        fibers.push(Fiber::new(2 + k as u64, plank.clone(), DENSITY, pose)?);
    }
    let material = BondMaterial {
        translation: Vec3::splat(1e-8),
        rotation: Vec3::new(1e-4, 1e-4, 1.0),
        force_limit: Vec3::splat(1e7),
        torque_limit: Vec3::splat(1e7),
        damage_rate: 0.0,
        damping: 1.5,
    };
    let chain: Vec<usize> = std::iter::once(0)
        .chain(2..2 + PLANKS)
        .chain(std::iter::once(1))
        .collect();
    let mut bonds = Vec::new();
    for (n, pair) in chain.windows(2).enumerate() {
        let (a, b) = (&fibers[pair[0]], &fibers[pair[1]]);
        let joint = if n == 0 {
            left
        } else if n == PLANKS {
            right
        } else {
            points[n]
        };
        let anchors = [
            a.rest.inverse_transform_point(joint),
            b.rest.inverse_transform_point(joint),
        ];
        bonds.push(Bond::new(n as u64, [a, b], anchors, material)?);
    }
    let model = StrandModel::new(fibers, bonds)?;
    Ok(Box::new(RopeBridge {
        model,
        config: StepConfig {
            dt: DT,
            iterations: 32,
            air_damping: 1.0,
            ground_height: None,
            ..StepConfig::default()
        },
        catenary_sag: catenary_sag(SPAN, length),
        chain_sag: chain_sag(PLANKS, PITCH, SPAN),
        broken: 0,
        max_gap: 0.0,
        deck_drift: 0.0,
        decks,
    }))
}

impl RopeBridge {
    fn hinges(&self) -> Vec<(Vec3, Vec3)> {
        self.model
            .bonds()
            .iter()
            .filter_map(|bond| {
                let a = self.model.fiber(bond.fibers[0])?;
                let b = self.model.fiber(bond.fibers[1])?;
                Some((
                    a.motion.pose.transform_point(bond.anchors[0]),
                    b.motion.pose.transform_point(bond.anchors[1]),
                ))
            })
            .collect()
    }

    fn sag(&self) -> f64 {
        let hinges = self.hinges();
        let lowest = hinges
            .iter()
            .map(|(a, _)| a.y)
            .fold(f64::INFINITY, f64::min);
        DECK_Y - lowest
    }

    fn fastest(&self) -> f64 {
        self.model
            .fibers()
            .iter()
            .map(|f| f.motion.linear_velocity.length())
            .fold(0.0, f64::max)
    }
}

impl Scene for RopeBridge {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let report = step_cpu(&mut self.model, self.config)?;
            self.broken += report.broken_bonds.len();
        }
        for (a, b) in self.hinges() {
            self.max_gap = self.max_gap.max((a - b).length());
        }
        for (i, pose) in self.decks.iter().enumerate() {
            let now = self.model.fibers()[i].motion.pose.position;
            self.deck_drift = self.deck_drift.max((now - pose.position).length());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (side, pose) in [-1.0, 1.0].into_iter().zip(self.decks) {
            let block = pose.position + Vec3::new(side * 0.6, -DECK_Y * 0.5 - THICK, 0.0);
            let half = Vec3::new(DECK_LEN * 0.5 + 0.6, DECK_Y * 0.5, WIDTH + 0.4);
            outdoor::tiled(canvas, |canvas| {
                canvas.cuboid(Transform::from_translation(block), half, outdoor::TILE);
            });
            for z in [-1.0, 1.0] {
                let post = pose.position
                    + Vec3::new(-side * (DECK_LEN * 0.5 - 0.06), 0.0, z * (WIDTH + 0.05));
                canvas.cylinder(post, post + Vec3::Y * 0.9, 0.05, palette::TEAL);
            }
        }
        for (i, fiber) in self.model.fibers().iter().enumerate() {
            let half = if i < 2 {
                Vec3::new(DECK_LEN * 0.5, THICK, WIDTH)
            } else {
                Vec3::new(PITCH * 0.5 - 0.012, THICK, WIDTH)
            };
            let colour = if i < 2 {
                palette::SAND
            } else {
                palette::mix(palette::AMBER, palette::BRICK, (i % 3) as f64 * 0.25)
            };
            canvas.cuboid(fiber.motion.pose, half, colour);
        }
        let hinges = self.hinges();
        for z in [-1.0, 1.0] {
            let rope: Vec<Vec3> = hinges
                .iter()
                .map(|(a, _)| *a + Vec3::new(0.0, THICK, z * (WIDTH + 0.02)))
                .collect();
            for pair in rope.windows(2) {
                canvas.capsule(pair[0], pair[1], 0.018, palette::IVORY);
            }
        }
        canvas.text(format!("sag now           {:7.4} m", self.sag()));
        canvas.text(format!("catenary sag      {:7.4} m", self.catenary_sag));
        canvas.text(format!("hinged-chain sag  {:7.4} m", self.chain_sag));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.model.fibers().iter().all(|f| {
            f.motion.pose.position.is_finite()
                && f.motion.linear_velocity.is_finite()
                && f.motion.angular_velocity.is_finite()
        });
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let sag = self.sag();
        vec![
            Check::at_most(
                "sag error vs catenary",
                100.0 * (sag / self.catenary_sag - 1.0).abs(),
                2.0,
                "%",
            ),
            Check::at_most(
                "sag error vs hinged chain",
                100.0 * (sag / self.chain_sag - 1.0).abs(),
                0.5,
                "%",
            ),
            Check::at_most("max hinge gap", self.max_gap * 1e3, 1.0, "mm"),
            Check::at_most("broken bonds", self.broken as f64, 0.0, ""),
            Check::at_most("deck drift", self.deck_drift * 1e3, 1e-6, "mm"),
            Check::at_most("fastest plank at the end", self.fastest(), 0.05, "m/s"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hanging_shapes_match_reference_values() {
        let sag = catenary_sag(2.0, 2.0 * 1.0f64.sinh());
        assert!((sag - (1.0f64.cosh() - 1.0)).abs() < 1e-9, "{sag}");
        let fine = chain_sag(400, 5.4 / 400.0, 4.2);
        assert!((fine / catenary_sag(4.2, 5.4) - 1.0).abs() < 1e-3, "{fine}");
        let two = chain_sag(2, 1.0, 1.2);
        assert!((two - 0.8).abs() < 1e-9, "{two}");
    }
}
