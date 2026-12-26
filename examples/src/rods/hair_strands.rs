use crate::harness::prelude::*;
use crate::harness::soft::SoftWorld;
use molla_core::{BodyId, WorldId};
use molla_sim::ModelBuilder;
use molla_solvers::VbdSolver;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "hair_strands",
    about: "A fringe of 90 VBD cords is shaken from its rail; half of it sweeps over a ball.",
    look_for: "the fringe swings as one curtain, parts around the ball, and settles; the free cords swing at the period of a hanging chain and no cord gets longer.",
    view: View::Orbit {
        start: camera([0.0, 1.0, 0.0], 3.1, 0.62, 0.12),
        rate: 0.03,
    },
    seconds: 14.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const STRANDS: usize = 90;
const SEGMENTS: usize = 24;
const LENGTH: f64 = 0.9;
const RAIL: f64 = 1.55;
const SPAN: f64 = 1.9;
const NODE_MASS: f64 = 1.0e-3;
const STIFFNESS: f64 = 1.0e4;
const CAP: f64 = 2.0e-3;
const CORD: f64 = 0.005;
/// Clear of the resting fringe, on the side of the first stroke.
const BALL: Vec3 = Vec3::new(0.32, 0.92, -0.5);
const BALL_RADIUS: f64 = 0.24;
const STROKE: f64 = 0.085;
const STROKES: f64 = 3.0;
const FREE_FROM: f64 = 9.0;
const DT: f64 = 1.0 / 480.0;

/// First angular frequency of a hanging chain: half the first zero of J0 times sqrt(g / L).
fn chain_rate() -> f64 {
    0.5 * 2.404_825_557_695_773 * (9.81 / LENGTH).sqrt()
}

/// Sideways place and speed of the rail: whole strokes at the chain's own rate, eased in.
fn rail(time: f64) -> (f64, f64) {
    let rate = chain_rate();
    let end = STROKES * TAU / rate;
    if time >= end {
        return (0.0, 0.0);
    }
    let (s, c) = (rate * time).sin_cos();
    (STROKE * s, STROKE * rate * c)
}

struct Hair {
    world: SoftWorld,
    strands: Vec<Vec<usize>>,
    worst_stretch: f64,
    deepest: f64,
    previous: f64,
    crossings: Vec<f64>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.5);
    let step = LENGTH / SEGMENTS as f64;
    let mut strands = Vec::new();
    for s in 0..STRANDS {
        let z = SPAN * (s as f64 / (STRANDS - 1) as f64 - 0.5);
        let ids: Vec<u32> = (0..=SEGMENTS)
            .map(|i| {
                let share = if i == SEGMENTS { 0.5 } else { 1.0 };
                b.add_particle(
                    Vec3::new(0.0, RAIL - step * i as f64, z),
                    NODE_MASS * share,
                    CORD,
                    WorldId(0),
                )
            })
            .collect();
        b.pin_particle(ids[0]);
        b.add_cable(&ids, STIFFNESS, CAP);
        strands.push(ids.iter().map(|&i| i as usize).collect());
    }
    let ball = b.add_shape_sphere(BodyId::NONE, BALL_RADIUS, Transform::from_translation(BALL))?;
    b.set_shape_material(ball, 0.2, 0.0)?;
    let solver = VbdSolver::new_cpu()
        .with_iterations(16)
        .with_contact_stiffness(2.0e3)
        .with_contact_damping(0.2);
    Ok(Box::new(Hair {
        world: SoftWorld::new(b.build()?, solver)?,
        strands,
        worst_stretch: 0.0,
        deepest: f64::INFINITY,
        previous: 0.0,
        crossings: Vec::new(),
    }))
}

impl Hair {
    fn length_error(&self) -> f64 {
        let q = self.world.points();
        self.strands
            .iter()
            .map(|s| {
                let length: f64 = s.windows(2).map(|w| (q[w[1]] - q[w[0]]).length()).sum();
                (length / LENGTH - 1.0).abs()
            })
            .fold(0.0, f64::max)
    }

    /// Mean sideways place of the tips of the cords that never reach the ball.
    fn free_tips(&self) -> f64 {
        let q = self.world.points();
        let free: Vec<f64> = self
            .strands
            .iter()
            .map(|s| q[s[SEGMENTS]])
            .zip(&self.strands)
            .filter(|(_, s)| q[s[0]].z > BALL.z + 2.0 * BALL_RADIUS)
            .map(|(tip, _)| tip.x)
            .collect();
        free.iter().sum::<f64>() / free.len() as f64
    }

    fn period(&self) -> Option<f64> {
        let n = self.crossings.len();
        (n >= 2).then(|| (self.crossings[n - 1] - self.crossings[0]) / (n - 1) as f64)
    }
}

impl Scene for Hair {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let (x, speed) = rail(self.world.time + DT);
            for s in 0..self.strands.len() {
                let top = self.strands[s][0];
                self.world.points_mut()?[top].x = x;
                self.world.velocities_mut()?[top] = Vec3::X * speed;
            }
            self.world.step(DT)?;
            let tips = self.free_tips();
            if self.world.time > FREE_FROM && self.previous < 0.0 && tips >= 0.0 {
                self.crossings
                    .push(self.world.time - DT * tips / (tips - self.previous));
            }
            self.previous = tips;
            self.worst_stretch = self.worst_stretch.max(self.length_error());
        }
        let gap = self
            .world
            .points()
            .iter()
            .map(|p| (*p - BALL).length() - BALL_RADIUS)
            .fold(f64::INFINITY, f64::min);
        self.deepest = self.deepest.min(gap);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let q = self.world.points();
        for (s, strand) in self.strands.iter().enumerate() {
            let line: Vec<Vec3> = strand.iter().map(|&i| q[i]).collect();
            let share = s as f64 / (STRANDS - 1) as f64;
            let base = palette::mix(palette::AMBER, palette::CORAL, share);
            let shade = if s % 3 == 0 {
                palette::mix(base, palette::IVORY, 0.35)
            } else {
                base
            };
            canvas.rope(&line, CORD, 2, 7, shade);
        }
        let x = rail(self.world.time).0;
        let end = 0.5 * SPAN + 0.06;
        canvas.cylinder(
            Vec3::new(x, RAIL + 0.01, -end),
            Vec3::new(x, RAIL + 0.01, end),
            0.018,
            palette::STEEL,
        );
        for side in [-1.0, 1.0] {
            let z = side * (end + 0.05);
            canvas.cylinder(
                Vec3::new(0.0, 0.0, z),
                Vec3::new(0.0, RAIL - 0.02, z),
                0.022,
                palette::GRAPHITE,
            );
            canvas.cylinder(
                Vec3::new(-0.2, RAIL - 0.02, z),
                Vec3::new(0.2, RAIL - 0.02, z),
                0.022,
                palette::GRAPHITE,
            );
            canvas.cylinder(
                Vec3::new(x, RAIL + 0.01, side * end),
                Vec3::new(x, RAIL + 0.01, z),
                0.012,
                palette::STEEL,
            );
        }
        canvas.ball(BALL, BALL_RADIUS, palette::SKY);
        canvas.cylinder(
            Vec3::new(BALL.x, 0.0, BALL.z),
            BALL - Vec3::Y * (BALL_RADIUS - 0.01),
            0.03,
            palette::GRAPHITE,
        );
        canvas.text(format!(
            "largest length error {:7.4} %",
            1e2 * self.length_error()
        ));
        canvas.text(format!("hanging-chain period {:7.3} s", TAU / chain_rate()));
        canvas.text(match self.period() {
            Some(t) => format!("measured period      {t:7.3} s"),
            None => "measured period      waiting for free swing".into(),
        });
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.world.finite(),
            energy: None,
            clearance: Some(self.world.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let theory = TAU / chain_rate();
        vec![
            Check::at_most(
                "largest cord length error",
                1e2 * self.worst_stretch,
                1e2 * CAP,
                "%",
            ),
            Check::at_least(
                "full free periods measured",
                (self.crossings.len().max(1) - 1) as f64,
                2.0,
                "",
            ),
            Check::at_most(
                "free period off the hanging chain",
                1e2 * (self.period().unwrap_or(f64::NAN) / theory - 1.0).abs(),
                3.0,
                "%",
            ),
            Check::at_least("smallest gap to the ball", 1e3 * self.deepest, 0.0, "mm"),
        ]
    }
}
