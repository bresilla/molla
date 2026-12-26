use crate::harness::prelude::*;
use crate::harness::soft::{SoftWorld, elastica};
use molla_core::WorldId;
use molla_sim::ModelBuilder;
use molla_solvers::VbdSolver;

pub const SPEC: Spec = Spec {
    name: "cantilever_beams",
    about: "Five clamped beams, 2 to 40 MPa, fall under their own weight. Dots: the exact curve of a heavy beam.",
    look_for: "all five drop and bob, the softest slowest and deepest; each comes to rest along its own dotted curve.",
    view: View::Orbit {
        start: camera([0.3, 0.84, 0.05], 1.75, 0.62, 0.3),
        rate: 0.025,
    },
    seconds: 12.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const LENGTH: f64 = 0.66;
const DEPTH: f64 = 0.05;
const WIDTH: f64 = 0.1;
const SEGMENTS: usize = 24;
const DENSITY: f64 = 1000.0;
const YOUNG: [f64; 5] = [2.0e6, 4.0e6, 8.0e6, 1.6e7, 4.0e7];
const HEIGHT: f64 = 1.05;
const SPACING: f64 = 0.24;
const DAMPING: f64 = 1.2;
const SETTLED_FROM: f64 = 10.5;
/// A tip faster than this (m/s) within the last `QUIET` seconds counts as swinging.
const STILL: f64 = 0.01;
const QUIET: f64 = 0.7;
const DT: f64 = 1.0 / 240.0;
const SUBSTEPS: usize = 8;

struct Beams {
    world: SoftWorld,
    beams: Vec<Vec<usize>>,
    curves: Vec<Vec<[f64; 2]>>,
    settled: Vec<f64>,
    samples: usize,
    last_moved: Vec<f64>,
    rising: bool,
    lows: Vec<f64>,
}

fn lane(k: usize) -> f64 {
    (2.0 - k as f64) * SPACING
}

/// Rod segment: the wall face lies halfway between the two clamped nodes.
fn segment() -> f64 {
    LENGTH / (SEGMENTS as f64 - 0.5)
}

fn bending(young: f64) -> f64 {
    young * WIDTH * DEPTH.powi(3) / 12.0
}

/// Period of the first bending mode of a clamped-free beam, `2 pi L^2 / 3.516 sqrt(rho A / E I)`.
fn first_period(young: f64) -> f64 {
    let line = DENSITY * WIDTH * DEPTH;
    std::f64::consts::TAU * LENGTH * LENGTH / 3.516 * (line / bending(young)).sqrt()
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(DAMPING);
    let h = segment();
    let line = DENSITY * WIDTH * DEPTH;
    let mut beams = Vec::new();
    let mut curves = Vec::new();
    for (k, &young) in YOUNG.iter().enumerate() {
        let ids: Vec<u32> = (0..=SEGMENTS)
            .map(|i| {
                let share = if i == SEGMENTS { 0.5 } else { 1.0 };
                let at = Vec3::new((i as f64 - 0.5) * h, HEIGHT, lane(k));
                b.add_particle(at, line * h * share, 0.002, WorldId(0))
            })
            .collect();
        b.pin_particle(ids[0]);
        b.pin_particle(ids[1]);
        let cable = b.add_cable(&ids, young * WIDTH * DEPTH / h, 0.01);
        b.set_cable_bending_stiffness(cable, bending(young) / h.powi(3));
        beams.push(ids.iter().map(|&i| i as usize).collect());
        curves.push(elastica(line * 9.81, bending(young), LENGTH));
    }
    let solver = VbdSolver::new_cpu()
        .with_iterations(40)
        .with_substeps(SUBSTEPS);
    Ok(Box::new(Beams {
        world: SoftWorld::new(b.build()?, solver)?,
        settled: vec![0.0; beams.len()],
        samples: 0,
        last_moved: vec![0.0; beams.len()],
        beams,
        curves,
        rising: false,
        lows: Vec::new(),
    }))
}

impl Beams {
    /// Drop of the beam's end below the clamp.
    fn droop(&self, k: usize) -> f64 {
        HEIGHT - self.world.points()[self.beams[k][SEGMENTS]].y
    }

    fn theory(&self, k: usize) -> f64 {
        self.curves[k].last().map_or(f64::NAN, |tip| tip[1])
    }

    /// Mean time between the first four low points of the stiffest beam's tip.
    fn period(&self) -> Option<f64> {
        (self.lows.len() >= 4).then(|| (self.lows[3] - self.lows[0]) / 3.0)
    }
}

impl Scene for Beams {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.world.step(DT)?;
            let speed = self.world.velocities()[self.beams[YOUNG.len() - 1][SEGMENTS]].y;
            if !self.rising && speed > 0.0 {
                self.lows.push(self.world.time);
            }
            self.rising = speed > 0.0;
            for (beam, last) in self.beams.iter().zip(&mut self.last_moved) {
                if self.world.velocities()[beam[SEGMENTS]].length() > STILL {
                    *last = self.world.time;
                }
            }
        }
        if self.world.time > SETTLED_FROM {
            for k in 0..self.beams.len() {
                self.settled[k] += self.droop(k);
            }
            self.samples += 1;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let q = self.world.points();
        canvas.cuboid(
            Transform::from_translation(Vec3::new(-0.06, 0.5 * HEIGHT + 0.12, 0.0)),
            Vec3::new(0.06, 0.5 * HEIGHT + 0.12, 2.5 * SPACING + 0.02),
            palette::VIOLET,
        );
        for (k, beam) in self.beams.iter().enumerate() {
            let colour = palette::mix(palette::CORAL, palette::SKY, k as f64 / 4.0);
            let band = palette::mix(colour, palette::IVORY, 0.45);
            let line: Vec<Vec3> = beam.iter().map(|&i| q[i]).collect();
            canvas.swept_beam(&line, [DEPTH, WIDTH], Vec3::Z, |s| {
                if (s * 12.0).fract() < 0.1 {
                    band
                } else {
                    colour
                }
            });
            let dots = 34;
            for d in 1..=dots {
                let [out, drop] = self.curves[k][d * (self.curves[k].len() - 1) / dots];
                let at = Vec3::new(out, HEIGHT - drop, lane(k) + 0.5 * WIDTH + 0.02);
                canvas.ball(at, 0.006, palette::IVORY);
            }
            let theory = if self.world.time - self.last_moved[k] < QUIET {
                "still swinging".to_string()
            } else {
                format!("exact {:6.1} mm", 1e3 * self.theory(k))
            };
            canvas.text(format!(
                "E {:3.0} MPa   tip drop {:6.1} mm   {theory:<15}",
                YOUNG[k] / 1e6,
                1e3 * self.droop(k),
            ));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.world.finite(),
            energy: None,
            clearance: Some(self.world.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let samples = self.samples.max(1) as f64;
        let mut checks: Vec<Check> = (0..self.beams.len())
            .map(|k| {
                Check::at_most(
                    format!("{:.0} MPa: tip drop off the elastica", YOUNG[k] / 1e6),
                    1e2 * (self.settled[k] / samples / self.theory(k) - 1.0).abs(),
                    2.0,
                    "%",
                )
            })
            .collect();
        checks.push(Check::at_most(
            "stiffest beam's period off beam theory",
            1e2 * (self.period().unwrap_or(f64::NAN) / first_period(YOUNG[4]) - 1.0).abs(),
            3.0,
            "%",
        ));
        checks.push(Check::at_most(
            "fastest node at the end",
            self.world.fastest(),
            0.05,
            "m/s",
        ));
        checks
    }
}
