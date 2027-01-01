use crate::harness::prelude::*;
use crate::harness::soft;
use molla_compute::Engine;
use molla_solvers::coupling::{self, StrandRigid, box_cell};
use molla_solvers::strands::{
    Bond, BondMaterial, Fiber, GpuStrands, Pin, StepConfig, StrandModel, step_cpu,
};

pub const SPEC: Spec = Spec {
    name: "cargo_bridge",
    about: "A 5 kg crate drops on a hanging plank bridge, then a ball rolls down from either side.",
    look_for: "the deck dips under the crate and swings; a ball rolls off the left deck at about 2.5 s and one off the right deck at about 5 s, strikes the crate and rocks in the sag without sinking through; the strand impulse on the bodies matches their weight plus their momentum change.",
    view: View::Orbit {
        start: camera([0.0, 1.6, 0.0], 9.8, 0.3, 0.18),
        rate: -0.03,
    },
    seconds: 9.5,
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
const DECK_LEN: f64 = 2.2;
const DENSITY: f64 = 500.0;
const DT: f64 = 1.0 / 240.0;
const SETTLE_STEPS: usize = 120;
const CURB_HEIGHT: f64 = 0.06;
const CURB_THICK: f64 = 0.02;
const CURB_GAP: f64 = 0.025;
const CRATE_HALF: Vec3 = Vec3::new(0.15, 0.12, 0.12);
const CRATE_MASS: f64 = 5.0;
const BALL_RADIUS: f64 = 0.12;
const BALL_MASS: f64 = 3.0;
/// Start and rolling speed along the deck of each ball (m, m/s).
const BALLS: [(f64, f64); 2] = [(-2.9, 0.32), (4.15, -0.41)];

struct CargoBridge {
    world: RigidWorld,
    model: StrandModel,
    coupled: StrandRigid,
    /// The strands resident on the GPU, stepped there instead of `model`.
    gpu: Option<(Engine, GpuStrands)>,
    config: StepConfig,
    cargo: Vec<BodyHandle>,
    weight: f64,
    held: Vec<f64>,
    momentum: Vec<f64>,
    broken: usize,
    max_gap: f64,
    lowest_cargo: f64,
    decks: [Transform; 2],
}

/// Half extents of fiber `i`: two decks, the planks, then a pair of side boards per deck and plank.
fn half_extents(i: usize) -> Vec3 {
    let first_curb = 2 + PLANKS;
    if i < 2 {
        Vec3::new(DECK_LEN * 0.5, THICK, WIDTH)
    } else if i < first_curb {
        Vec3::new(PITCH * 0.5, THICK, WIDTH)
    } else {
        let length = if (i - first_curb) / 2 < 2 {
            DECK_LEN * 0.5
        } else {
            PITCH * 0.5
        };
        Vec3::new(length - CURB_GAP, CURB_HEIGHT, CURB_THICK)
    }
}

/// Hinge points of the hanging plank chain: link `k` leaves at slope `c (k + 1/2 - n/2)`,
/// with `c` the weight-to-tension ratio that makes the links span the gap.
fn catenary_hinges() -> Vec<Vec3> {
    let slope = |k: usize| k as f64 + 0.5 - PLANKS as f64 * 0.5;
    let span = |c: f64| {
        (0..PLANKS)
            .map(|k| PITCH / (1.0 + (c * slope(k)).powi(2)).sqrt())
            .sum::<f64>()
    };
    let (mut lo, mut hi) = (0.0, 100.0);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if span(mid) > SPAN {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c = 0.5 * (lo + hi);
    let mut points = vec![Vec3::new(-SPAN * 0.5, DECK_Y, 0.0)];
    for k in 0..PLANKS {
        let t = c * slope(k);
        points.push(points[k] + Vec3::new(1.0, t, 0.0) * (PITCH / (1.0 + t * t).sqrt()));
    }
    points
}

/// Plank chain between two pinned decks, placed on its hanging shape and settled briefly.
fn bridge() -> Result<(StrandModel, [Transform; 2])> {
    let left = Vec3::new(-SPAN * 0.5, DECK_Y, 0.0);
    let right = Vec3::new(SPAN * 0.5, DECK_Y, 0.0);
    let points = catenary_hinges();
    let deck = box_cell(half_extents(0))?;
    let plank = box_cell(half_extents(2))?;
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
        rotation: Vec3::new(1e-6, 1e-4, 1.0),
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
        let anchors = [
            a.rest.inverse_transform_point(points[n]),
            b.rest.inverse_transform_point(points[n]),
        ];
        bonds.push(Bond::new(n as u64, [a, b], anchors, material)?);
    }
    let weld = BondMaterial {
        translation: Vec3::splat(1e-9),
        rotation: Vec3::splat(1e-9),
        ..material
    };
    for owner in 0..2 + PLANKS {
        let rest = fibers[owner].rest;
        for side in [-1.0, 1.0] {
            let i = fibers.len();
            let half = half_extents(i);
            let base = rest.transform_point(Vec3::new(0.0, THICK, side * (WIDTH - half.z)));
            let pose = Transform::new(base + rest.rotation * Vec3::Y * half.y, rest.rotation);
            let mut curb = Fiber::new(i as u64, box_cell(half)?, DENSITY, pose)?;
            if owner < 2 {
                curb.pin = Some(Pin {
                    local_point: Vec3::ZERO,
                    pose,
                });
                fibers.push(curb);
                continue;
            }
            fibers.push(curb);
            let (a, b) = (&fibers[owner], &fibers[i]);
            let anchors = [
                a.rest.inverse_transform_point(base),
                b.rest.inverse_transform_point(base),
            ];
            bonds.push(Bond::new(bonds.len() as u64, [a, b], anchors, weld)?);
        }
    }
    let mut model = StrandModel::new(fibers, bonds)?;
    let config = settle_config();
    for _ in 0..SETTLE_STEPS {
        step_cpu(&mut model, config)?;
    }
    Ok((model, decks))
}

fn settle_config() -> StepConfig {
    StepConfig {
        dt: DT,
        iterations: 32,
        air_damping: 1.0,
        ground_height: None,
        ..StepConfig::default()
    }
}

/// Dynamic body with one collider.
fn cargo(
    world: &mut RigidWorld,
    pose: Transform,
    mass: f64,
    inertia: Vec3,
    geometry: ColliderGeometry,
) -> Result<BodyHandle> {
    let body = rigid::body(world, pose, mass, inertia)?;
    rigid::collider(world, body, geometry, 0.8, 0.0)?;
    Ok(body)
}

fn build() -> Result<Box<dyn Scene>> {
    build_on(false)
}

/// The scene with its strands on the CPU, or resident on the GPU when `gpu`.
pub(crate) fn build_on(gpu: bool) -> Result<Box<dyn Scene>> {
    let (model, decks) = bridge()?;
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.8)?;
    let top = DECK_Y + THICK;
    let lowest = model
        .fibers()
        .iter()
        .map(|f| f.motion.pose.position.y)
        .fold(f64::INFINITY, f64::min);
    let crate_pose = Transform::new(
        Vec3::new(0.15, lowest + THICK + CRATE_HALF.y + 0.9, 0.0),
        Quat::IDENTITY,
    );
    let crate_body = cargo(
        &mut world,
        crate_pose,
        CRATE_MASS,
        rigid::box_inertia(CRATE_MASS, CRATE_HALF),
        ColliderGeometry::Cuboid {
            half_extents: CRATE_HALF,
        },
    )?;
    let mut cargo_bodies = vec![crate_body];
    for (x, speed) in BALLS {
        let centre = Vec3::new(x, top + BALL_RADIUS + 0.002, 0.0);
        let body = cargo(
            &mut world,
            Transform::from_translation(centre),
            BALL_MASS,
            rigid::ball_inertia(BALL_MASS, BALL_RADIUS),
            ColliderGeometry::Ball {
                radius: BALL_RADIUS,
            },
        )?;
        world.scene.set_body_velocity(
            body,
            SpatialVector::new(Vec3::X * speed, Vec3::Z * (-speed / BALL_RADIUS)),
        )?;
        cargo_bodies.push(body);
    }
    let weight = 9.81 * (CRATE_MASS + BALLS.len() as f64 * BALL_MASS);
    let coupled = StrandRigid {
        bodies: cargo_bodies.clone(),
        pins: Vec::new(),
        contact_margin: 0.005,
        static_colliders: false,
    };
    let gpu = if gpu {
        let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
        let strands = GpuStrands::new(&engine, model.clone())?;
        Some((engine, strands))
    } else {
        None
    };
    Ok(Box::new(CargoBridge {
        world,
        model,
        coupled,
        gpu,
        config: settle_config(),
        cargo: cargo_bodies,
        weight,
        held: Vec::new(),
        momentum: Vec::new(),
        broken: 0,
        max_gap: 0.0,
        lowest_cargo: f64::INFINITY,
        decks,
    }))
}

impl CargoBridge {
    fn hinges(&self) -> Vec<(Vec3, Vec3)> {
        self.model
            .bonds()
            .iter()
            .take(PLANKS + 1)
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
        let lowest = self
            .hinges()
            .iter()
            .map(|(a, _)| a.y)
            .fold(f64::INFINITY, f64::min);
        DECK_Y - lowest
    }

    /// Mean vertical support over the last `window` seconds (N).
    fn support(&self, window: f64) -> f64 {
        let n = ((window / DT) as usize).min(self.held.len());
        if n == 0 {
            return 0.0;
        }
        self.held[self.held.len() - n..].iter().sum::<f64>() / n as f64
    }

    /// Support the bodies need over the last `window` seconds: weight plus momentum change rate (N).
    fn needed(&self, window: f64) -> f64 {
        let n = ((window / DT) as usize).min(self.momentum.len().saturating_sub(1));
        if n == 0 {
            return self.weight;
        }
        let last = self.momentum.len() - 1;
        self.weight + (self.momentum[last] - self.momentum[last - n]) / (n as f64 * DT)
    }

    fn vertical_momentum(&self) -> Result<f64> {
        let mut total = 0.0;
        for &body in &self.cargo {
            let state = coupling::body_state(&self.world, body)?;
            total += state.mass * state.linear_velocity.y;
        }
        Ok(total)
    }
}

impl Scene for CargoBridge {
    fn step(&mut self, dt: f64) -> Result<()> {
        if self.momentum.is_empty() {
            let start = self.vertical_momentum()?;
            self.momentum.push(start);
        }
        for _ in 0..(dt / DT).round() as usize {
            let report = match &mut self.gpu {
                Some((engine, strands)) => {
                    self.coupled
                        .step_gpu(&mut self.world, strands, engine, self.config)?
                }
                None => self
                    .coupled
                    .step(&mut self.world, &mut self.model, self.config)?,
            };
            self.broken += report.step.broken_bonds.len();
            let lift: f64 = report.bodies.iter().map(|b| b.linear_impulse.y).sum();
            self.held.push(lift / DT);
            let momentum = self.vertical_momentum()?;
            self.momentum.push(momentum);
        }
        if let Some((engine, strands)) = &mut self.gpu {
            self.model = strands.snapshot(engine)?;
        }
        for (a, b) in self.hinges() {
            self.max_gap = self.max_gap.max((a - b).length());
        }
        for &body in &self.cargo {
            let y = coupling::body_state(&self.world, body)?.com().y;
            self.lowest_cargo = self.lowest_cargo.min(y);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (side, pose) in [-1.0, 1.0].into_iter().zip(self.decks) {
            let block = pose.position + Vec3::new(side * 0.3, -DECK_Y * 0.5 - THICK, 0.0);
            let half = Vec3::new(DECK_LEN * 0.5 + 0.3, DECK_Y * 0.5, WIDTH + 0.4);
            soft::block(canvas, block, half, palette::SKY);
            for z in [-1.0, 1.0] {
                let post = pose.position
                    + Vec3::new(-side * (DECK_LEN * 0.5 - 0.06), 0.0, z * (WIDTH + 0.05));
                canvas.cylinder(post, post + Vec3::Y * 0.9, 0.05, palette::TEAL);
            }
        }
        for (i, fiber) in self.model.fibers().iter().enumerate() {
            let mut half = half_extents(i);
            let colour = if i < 2 {
                palette::SAND
            } else if i < 2 + PLANKS {
                half.x -= 0.012;
                palette::mix(palette::AMBER, palette::BRICK, (i % 3) as f64 * 0.25)
            } else {
                palette::mix(palette::BRICK, palette::SAND, 0.35)
            };
            canvas.cuboid(fiber.motion.pose, half, colour);
        }
        let hinges = self.hinges();
        for z in [-1.0, 1.0] {
            let rope: Vec<Vec3> = hinges
                .iter()
                .map(|(a, _)| *a + Vec3::new(0.0, THICK, z * (WIDTH + 0.02)))
                .collect();
            canvas.polyline(&rope, 0.018, palette::IVORY);
        }
        let colours = [palette::TEAL, palette::CORAL, palette::VIOLET];
        rigid::draw_colliders(&self.world, canvas, |body| {
            self.cargo
                .iter()
                .position(|&b| b == body)
                .map(|k| colours[k % colours.len()])
        });
        canvas.text(format!("sag               {:7.3} m", self.sag()));
        canvas.text(format!(
            "deck holds        {:7.1} N of {:.1} N cargo",
            self.support(0.5),
            self.weight
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        let finite = rigid::finite(&self.world)
            && self.model.fibers().iter().all(|f| {
                f.motion.pose.position.is_finite() && f.motion.linear_velocity.is_finite()
            });
        Ok(Sample {
            finite,
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let held = self.support(2.0);
        vec![
            Check::at_most(
                "support error vs weight + momentum change, last 2 s",
                (held - self.needed(2.0)).abs() / self.weight * 100.0,
                5.0,
                "%",
            ),
            Check::at_least("lowest cargo centre", self.lowest_cargo, 0.8, "m"),
            Check::at_most("broken bonds", self.broken as f64, 0.0, ""),
            Check::at_most("widest hinge gap", self.max_gap * 1000.0, 5.0, "mm"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hanging_chain_spans_the_gap_with_equal_links() {
        let points = catenary_hinges();
        let end = points[PLANKS] - Vec3::new(SPAN * 0.5, DECK_Y, 0.0);
        assert!(end.length() < 1e-9, "chain ends {end:?} from the deck");
        for pair in points.windows(2) {
            assert!(((pair[1] - pair[0]).length() - PITCH).abs() < 1e-12);
        }
    }

    #[test]
    fn settled_bridge_stays_on_its_hanging_shape() {
        let (mut model, _) = bridge().unwrap();
        for _ in 0..60 {
            step_cpu(&mut model, settle_config()).unwrap();
        }
        let points = catenary_hinges();
        let worst = model
            .bonds()
            .iter()
            .take(PLANKS + 1)
            .enumerate()
            .map(|(n, bond)| {
                let a = model.fiber(bond.fibers[0]).unwrap();
                (a.motion.pose.transform_point(bond.anchors[0]) - points[n]).length()
            })
            .fold(0.0, f64::max);
        assert!(
            worst < 5e-3,
            "hinges moved {:.2} mm off the catenary",
            worst * 1e3
        );
    }
}
