use crate::harness::prelude::*;
use crate::harness::water::{self, Fluid, Look, Particles};
use molla_solvers::{SphConfig, box_tank_walls};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "slosh_tank",
    about: "Water swings in two closed tanks, one twice as high as the other.",
    look_for: "both tanks swing in step whatever the height, along the amber line of wave theory.",
    view: View::Orbit {
        start: camera([0.5, 0.5, 0.06], 2.1, 0.3, 0.12),
        rate: -0.015,
    },
    seconds: 11.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const S: f32 = 0.01;
/// Inner size of each tank, and how far the upper one stands above the lower (m).
const TANK: [f32; 3] = [1.0, 0.42, 0.12];
const RAISED: f64 = 0.55;
const DEPTH: f64 = 0.3;
/// Height of the first swing at the end wall, lower and upper tank (m).
const SWING: [f64; 2] = [0.025, 0.05];
/// Wavenumber of the slowest mode: half a wave along the tank (1/m).
const K: f64 = PI / TANK[0] as f64;
/// Kinematic viscosity of water (m^2/s).
const NU: f64 = 1.0e-6;
/// Time the swing left is given for (s).
const AFTER: f64 = 10.0;
const SUBSTEPS: u32 = 20;
const LOOK: Look = Look {
    spacing: S as f64,
    min: Vec3::ZERO,
    max: Vec3::new(1.0, RAISED + TANK[1] as f64, TANK[2] as f64),
    foam: [0.6, 1.5],
};

struct SloshTank {
    fluid: Fluid,
    time: f64,
    /// Time and swing of the slowest mode in both tanks.
    swing: Vec<(f64, [f64; 2])>,
    level: [f64; 2],
    leaked: usize,
}

/// Angular frequency of the slowest mode on depth [`DEPTH`].
fn frequency() -> f64 {
    (9.81 * K * (K * DEPTH).tanh()).sqrt()
}

/// Still water at `p` carried along the mode's own velocity field to a swing of `a`.
fn raised(p: Vec3, a: f64) -> Vec3 {
    let steps = 64;
    let part = a / f64::from(steps) / (K * DEPTH).sinh();
    let flow = |p: Vec3| {
        let (sin, cos) = (K * p.x).sin_cos();
        Vec3::new(-(K * p.y).cosh() * sin, (K * p.y).sinh() * cos, 0.0) * part
    };
    (0..steps).fold(p, |p, _| p + flow(p + 0.5 * flow(p)))
}

/// Floor of tank `i` (m).
fn floor(i: usize) -> f64 {
    RAISED * i as f64
}

fn build() -> Result<Box<dyn Scene>> {
    let mut walls = Vec::new();
    let mut still = Vec::new();
    for (i, a) in SWING.into_iter().enumerate() {
        let up = floor(i) as f32;
        let top = [TANK[0], up + TANK[1], TANK[2]];
        walls.extend(box_tank_walls([0.0, up, 0.0], top, S));
        let lid = water::tank_lid(TANK, S);
        walls.extend(lid.into_iter().map(|p| [p[0], p[1] + up, p[2]]));
        let water = water::lattice([0.0; 3], TANK, S, |p| p.y < DEPTH);
        let placed = water.into_iter().map(|p| {
            let p = raised(water::point(p), a) + Vec3::Y * floor(i);
            p.to_array().map(|x| x as f32)
        });
        still.extend(placed);
    }
    let base = SphConfig {
        boundary_viscosity: 0.0,
        ..SphConfig::water()
    };
    let max = LOOK.max.to_array().map(|x| x as f32);
    let fluid = Fluid::tuned(base, S, [[0.0; 3], max], still, &walls, Vec::new())?;
    let mut scene = SloshTank {
        fluid,
        time: 0.0,
        swing: Vec::new(),
        level: [DEPTH; 2],
        leaked: 0,
    };
    scene.record();
    Ok(Box::new(scene))
}

/// Swing of the slowest mode in one tank, from where its `water` lies along the tank.
fn swing(water: &Particles) -> f64 {
    let along = water.positions.iter().map(|p| f64::from(p[0]));
    let sum: f64 = along.map(|x| (K * x).cos()).sum();
    2.0 * DEPTH * sum / water.positions.len().max(1) as f64
}

/// Period of `(t, a)` from its zero crossings, and the share of the swing left after
/// [`AFTER`] from a line through the logarithm of its turning points.
fn ring(record: &[(f64, f64)]) -> Option<(f64, f64)> {
    let crossings: Vec<f64> = record
        .windows(2)
        .filter(|w| w[0].1 * w[1].1 < 0.0)
        .map(|w| w[0].0 + (w[1].0 - w[0].0) * w[0].1 / (w[0].1 - w[1].1))
        .collect();
    let halves = crossings.len().checked_sub(1).filter(|&n| n > 0)? as f64;
    let period = 2.0 * (crossings.last()? - crossings[0]) / halves;
    let peaks: Vec<(f64, f64)> = record
        .windows(3)
        .map(|w| {
            (
                w[1].0,
                [w[0].1, w[1].1, w[2].1].map(|a| a * w[1].1.signum()),
            )
        })
        .filter(|(_, a)| a[1] > a[0] && a[1] >= a[2])
        .map(|(t, a)| {
            let bend = a[0] - 2.0 * a[1] + a[2];
            (t, (a[1] - (a[2] - a[0]).powi(2) / (8.0 * bend)).ln())
        })
        .collect();
    let n = peaks.len() as f64;
    let (t, l) = peaks
        .iter()
        .fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
    let (top, bottom) = peaks.iter().fold((0.0, 0.0), |s, p| {
        (s.0 + (p.0 - t) * (p.1 - l), s.1 + (p.0 - t).powi(2))
    });
    Some((period, (top / bottom * AFTER).exp()))
}

impl SloshTank {
    /// Read swing, level and escaped particles of both tanks.
    fn record(&mut self) {
        let cut = (0.5 * (floor(1) + f64::from(TANK[1]))) as f32;
        let mut tanks = [Particles::default(), Particles::default()];
        for p in &self.fluid.water.positions {
            let i = usize::from(p[1] > cut);
            let p = [p[0], p[1] - floor(i) as f32, p[2]];
            tanks[i].positions.push(p);
        }
        let leaked = tanks.iter().map(|t| t.outside([0.0; 3], TANK, S)).sum();
        self.leaked = self.leaked.max(leaked);
        let (x, z) = ([0.0, f64::from(TANK[0])], [0.0, f64::from(TANK[2])]);
        self.level = tanks.each_ref().map(|t| t.level(x, z, f64::from(S)));
        self.swing.push((self.time, tanks.each_ref().map(swing)));
    }

    /// Period and swing left of each tank.
    fn rings(&self) -> [Option<(f64, f64)>; 2] {
        [0, 1].map(|i| {
            let record: Vec<_> = self.swing.iter().map(|(t, a)| (*t, a[i])).collect();
            ring(&record)
        })
    }

    fn draw_works(&self, canvas: &mut Canvas) {
        let [x, y, z] = TANK.map(f64::from);
        let glass = palette::mix(palette::STEEL, palette::SKY, 0.35);
        for i in 0..2 {
            let at =
                |x: f64, y: f64, z: f64| Transform::from_translation(Vec3::new(x, y + floor(i), z));
            let base = Vec3::new(0.5 * x + 0.05, 0.015, 0.5 * z + 0.03);
            canvas.cuboid(at(0.5 * x, -0.015, 0.5 * z), base, palette::cycle(3 - i));
            let back = Vec3::new(0.5 * x + 0.02, 0.5 * y, 0.01);
            canvas.cuboid(at(0.5 * x, 0.5 * y, -0.01), back, glass);
            for end in [-0.01, x + 0.01] {
                let pane = Vec3::new(0.01, 0.5 * y, 0.5 * z);
                canvas.cuboid(at(end, 0.5 * y, 0.5 * z), pane, glass);
            }
        }
        for x in [-0.035, x + 0.035] {
            let foot = Vec3::new(x, 0.0, -0.01);
            canvas.cylinder(foot, foot + Vec3::Y * floor(1), 0.012, palette::STEEL);
        }
    }

    /// Water line of linear theory, damped by the water's own viscosity, before each tank.
    fn draw_theory(&self, canvas: &mut Canvas) {
        let now = (frequency() * self.time).cos() * (-2.0 * NU * K * K * self.time).exp();
        for (i, a) in SWING.into_iter().enumerate() {
            let line: Vec<Vec3> = (0..=40)
                .map(|n| {
                    let x = f64::from(TANK[0]) * f64::from(n) / 40.0;
                    let y = floor(i) + DEPTH + a * now * (K * x).cos();
                    Vec3::new(x, y, f64::from(TANK[2]) + 0.006)
                })
                .collect();
            canvas.polyline(&line, 0.0035, palette::AMBER);
        }
    }
}

impl Scene for SloshTank {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = (dt / f64::from(SUBSTEPS)) as f32;
        self.fluid.sim.step_fsi(&self.fluid.engine, h, SUBSTEPS)?;
        self.time += dt;
        self.fluid.read()?;
        self.record();
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.draw_works(canvas);
        let water = &self.fluid.water;
        water::draw_water(canvas, &LOOK, &water.positions, &water.velocities);
        self.draw_theory(canvas);
        canvas.text(format!("period in theory  {:5.2} s", TAU / frequency()));
        for (name, ring) in ["upper", "lower"]
            .into_iter()
            .zip(self.rings().iter().rev())
        {
            let Some((period, left)) = ring else { continue };
            canvas.text(format!("{name} tank        {period:5.2} s"));
            if self.time > 0.6 * AFTER {
                canvas.text(format!("  swing left after 10 s {:3.0} %", 100.0 * left));
            }
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.fluid.water.finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let theory = TAU / frequency();
        let mut checks = Vec::new();
        for ((name, ring), level) in ["lower", "upper"]
            .into_iter()
            .zip(self.rings())
            .zip(self.level)
        {
            let period = ring.map_or(f64::NAN, |r| r.0);
            checks.push(Check::within(
                format!("{name} tank period off wave theory"),
                100.0 * (period / theory - 1.0),
                3.0,
                "%",
            ));
            checks.push(Check::within(
                format!("{name} tank level off the fill"),
                100.0 * (level / DEPTH - 1.0),
                3.0,
                "%",
            ));
        }
        checks.push(Check::at_most(
            "particles outside the tanks",
            self.leaked as f64,
            0.0,
            "",
        ));
        checks.push(self.fluid.check());
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_decaying_swing_gives_back_its_period_and_loss() {
        let record: Vec<_> = (0..330)
            .map(|i| {
                let t = f64::from(i) / 30.0;
                (t, 0.05 * (-0.06 * t).exp() * (TAU * t / 1.3).cos())
            })
            .collect();
        let (period, left) = ring(&record).unwrap();
        assert!((period - 1.3).abs() < 2e-3, "{period}");
        assert!((left - (-0.06 * AFTER).exp()).abs() < 5e-3, "{left}");
    }

    #[test]
    fn the_raised_water_keeps_its_volume_and_swings_as_asked() {
        let water = water::lattice([0.0; 3], TANK, S, |p| p.y < DEPTH);
        let placed = water.into_iter().map(|p| {
            let p = raised(water::point(p), 0.05);
            p.to_array().map(|x| x as f32)
        });
        let water = Particles::at_rest(placed.collect());
        assert_eq!(water.outside([0.0; 3], TANK, 0.0), 0);
        assert!((swing(&water) - 0.05).abs() < 1e-3, "{}", swing(&water));
        let e = 1e-4;
        for p in [Vec3::new(0.2, 0.28, 0.05), Vec3::new(0.7, 0.1, 0.05)] {
            let d = |a: Vec3| (raised(p + a * e, 0.05) - raised(p - a * e, 0.05)) / (2.0 * e);
            let area = d(Vec3::X).cross(d(Vec3::Y)).z;
            assert!((area - 1.0).abs() < 1e-3, "{area}");
        }
    }
}
