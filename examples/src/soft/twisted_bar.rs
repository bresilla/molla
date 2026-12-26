//! Long scene: a full run takes about 17 minutes of CPU time.

use crate::harness::prelude::*;
use crate::harness::soft::{SoftWorld, SolidBlock};
use molla_sim::{ModelBuilder, TetMaterial, TetViscosity};
use molla_solvers::VbdSolver;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "twisted_bar",
    about: "A soft rubber bar is stretched, wound two and a half turns and let go in slow motion.",
    look_for: "the bar winds up like a screw, snaps back when released, shown up to eight times slower for the first 0.8 s, overshoots and rocks to rest without losing volume.",
    view: View::Orbit {
        start: camera([0.0, 1.0, 0.0], 3.6, 0.5, 0.12),
        rate: 0.03,
    },
    seconds: 16.0,
    limits: Limits {
        budget: 1500.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const LENGTH: f64 = 1.48;
const WIDTH: f64 = 0.16;
const CELLS: [u32; 3] = [7, 74, 7];
const DENSITY: f64 = 1000.0;
const YOUNG: f64 = 2.0e5;
const POISSON: f64 = 0.45;
const SHEAR_VISCOSITY: f64 = 150.0;
const DAMPING: f64 = 1.8;
const TOP: f64 = 1.95;
const TURNS: f64 = 2.5;
const STRETCH: f64 = 0.15;
const TURNED: f64 = 1.2;
const PAUSE_END: f64 = 2.2;
const WOUND: f64 = 6.2;
const RELEASE: f64 = 6.5;
/// Slow motion after the release: until this long after it (s), so many times slower.
const SLOW: [(f64, f64); 2] = [(0.4, 8.0), (0.8, 4.0)];
/// Twist at which the torque on the upper clamp is compared with torsion theory (rad).
const PROBE: f64 = 0.25 * TAU;
const DT: f64 = 1.0 / 480.0;

struct TwistedBar {
    world: SoftWorld,
    bar: SolidBlock,
    clamp: Vec<usize>,
    top: Vec<usize>,
    rest: Vec<Vec3>,
    masses: Vec<f64>,
    gravity_energy: f64,
    probe: Vec<f64>,
    volume_error: f64,
    worst_element: f64,
    released: Option<f64>,
    lowest_energy: f64,
    largest_gain: f64,
    energy: f64,
    /// Elastic energy of the bar now (J).
    stored: f64,
    peak_untwist: f64,
}

/// Twist (rad) and downward stretch of the lower clamp at `time`: a quarter turn, a pause, then the
/// rest of the winding.
fn drive(time: f64) -> (f64, f64) {
    let ease = |from: f64, to: f64| {
        let s = ((time - from) / (to - from)).clamp(0.0, 1.0);
        s * s * (3.0 - 2.0 * s)
    };
    let winding = ease(PAUSE_END, WOUND);
    (
        PROBE * ease(0.0, TURNED) + (TURNS * TAU - PROBE) * winding,
        STRETCH * LENGTH * winding,
    )
}

fn build() -> Result<Box<dyn Scene>> {
    let cells = [CELLS[0], CELLS[1], CELLS[0]];
    let mut b = ModelBuilder::new();
    b.set_linear_damping(DAMPING);
    let material = TetMaterial::neo_hookean(YOUNG, POISSON)?.with_viscosity(TetViscosity {
        shear: SHEAR_VISCOSITY,
        bulk: 0.0,
    });
    let bar = SolidBlock::add(
        &mut b,
        Transform::from_translation(Vec3::Y * (TOP - 0.5 * LENGTH)),
        Vec3::new(WIDTH, LENGTH, WIDTH),
        cells,
        DENSITY,
        material,
        0.005,
    )?;
    let model = b.build()?;
    let masses = model.particle_mass.host()?.to_vec();
    let solver = VbdSolver::new_cpu().with_iterations(5).with_substeps(2);
    let mut world = SoftWorld::new(model, solver)?;
    let layer = |j: u32| -> Vec<usize> {
        (0..=cells[2])
            .flat_map(|k| (0..=cells[0]).map(move |i| (i, k)))
            .map(|(i, k)| bar.node(i, j, k))
            .collect()
    };
    let (clamp, top) = (layer(0), layer(cells[1]));
    let inverse = world.model.particle_inv_mass.host_mut()?;
    for i in clamp.iter().chain(&top).copied() {
        inverse[i] = 0.0;
    }
    let rest = world.points().to_vec();
    Ok(Box::new(TwistedBar {
        world,
        bar,
        clamp,
        top,
        rest,
        masses,
        gravity_energy: 0.0,
        probe: Vec::new(),
        volume_error: 0.0,
        worst_element: 1.0,
        released: None,
        lowest_energy: f64::INFINITY,
        largest_gain: 0.0,
        energy: 0.0,
        stored: 0.0,
        peak_untwist: 0.0,
    }))
}

/// Saint-Venant torque `G J twist / L` of a square bar, J = 0.1406 w^4.
fn torque(twist: f64) -> f64 {
    2.0 * torsion_energy(twist) / twist
}

/// Saint-Venant torsion energy `G J twist^2 / 2 L` of a square bar, J = 0.1406 w^4.
fn torsion_energy(twist: f64) -> f64 {
    let shear = YOUNG / (2.0 * (1.0 + POISSON));
    shear * 0.1406 * WIDTH.powi(4) * twist * twist / (2.0 * LENGTH)
}

impl TwistedBar {
    /// Move the lower clamp along its programme, or free it.
    fn clamp(&mut self) -> Result<()> {
        let time = self.world.time;
        if time >= RELEASE {
            if self.released.is_none() {
                self.released = Some(time);
                let inverse = self.world.model.particle_inv_mass.host_mut()?;
                for &i in &self.clamp {
                    inverse[i] = 1.0 / self.masses[i];
                }
            }
            return Ok(());
        }
        let (twist, drop) = drive(time);
        let (next_twist, next_drop) = drive(time + DT);
        let (spin, sink) = ((next_twist - twist) / DT, (next_drop - drop) / DT);
        let turn = Quat::from_rotation_y(twist);
        for &i in &self.clamp {
            let arm = turn * Vec3::new(self.rest[i].x, 0.0, self.rest[i].z);
            self.world.points_mut()?[i] = arm + Vec3::Y * (self.rest[i].y - drop);
            self.world.velocities_mut()?[i] = Vec3::Y.cross(arm) * spin - Vec3::Y * sink;
        }
        Ok(())
    }

    /// Mean torque on the upper clamp over the pause (N m).
    fn torque(&self) -> f64 {
        self.probe.iter().sum::<f64>() / self.probe.len() as f64
    }

    /// Twist of the lower face about the bar's axis within one turn (rad).
    fn end_twist(&self) -> f64 {
        let q = self.world.points();
        let centre = self.clamp.iter().map(|&i| q[i]).sum::<Vec3>() / self.clamp.len() as f64;
        let (mut c, mut s) = (0.0, 0.0);
        for &i in &self.clamp {
            let (a, b) = (self.rest[i], q[i] - centre);
            c += a.x * b.x + a.z * b.z;
            s += a.z * b.x - a.x * b.z;
        }
        s.atan2(c)
    }

    fn kinetic(&self) -> f64 {
        self.world
            .velocities()
            .iter()
            .zip(&self.masses)
            .map(|(v, m)| 0.5 * m * v.length_squared())
            .sum()
    }

    fn potential(&self) -> f64 {
        let q = self.world.points();
        q.iter()
            .zip(&self.rest)
            .zip(&self.masses)
            .map(|((q, r), m)| 9.81 * m * (q.y - r.y))
            .sum()
    }
}

impl Scene for TwistedBar {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.clamp()?;
            self.world.step(DT)?;
            let (elastic, volume, worst) =
                self.bar.elastic(&self.world.model, self.world.points())?;
            self.volume_error = self.volume_error.max((volume - 1.0).abs());
            self.worst_element = self.worst_element.min(worst);
            self.stored = elastic;
            self.gravity_energy = self.potential();
            self.energy = elastic + self.gravity_energy + self.kinetic();
            if self.released.is_some() {
                self.largest_gain = self.largest_gain.max(self.energy - self.lowest_energy);
                self.lowest_energy = self.lowest_energy.min(self.energy);
                self.peak_untwist = self.peak_untwist.min(self.end_twist());
            }
        }
        if (TURNED..PAUSE_END).contains(&self.world.time) {
            let load = self
                .bar
                .elastic_load(&self.world.model, self.world.points(), &self.top)?;
            self.probe.push(load.angular.y.abs());
        }
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        let since = self.world.time - RELEASE;
        SLOW.iter()
            .find(|(until, _)| (0.0..*until).contains(&since))
            .map_or(1.0, |(_, slower)| *slower)
    }

    fn draw(&self, canvas: &mut Canvas) {
        let q = self.world.points();
        canvas.block(&self.bar, q, 2, |axis, at| {
            let across = if axis == 1 { at[2] } else { at[2 - axis] };
            let stripe = (at[1] * 12.0).floor() as i64 + i64::from(across > 0.5);
            if stripe % 2 == 0 {
                palette::CORAL
            } else {
                palette::IVORY
            }
        });
        let plate = Vec3::new(0.5 * WIDTH + 0.03, 0.03, 0.5 * WIDTH + 0.03);
        canvas.cuboid(
            Transform::from_translation(Vec3::Y * (TOP + 0.028)),
            plate,
            palette::TEAL,
        );
        for side in [-1.0, 1.0] {
            let x = side * 0.45;
            canvas.cylinder(
                Vec3::new(x, 0.0, 0.0),
                Vec3::new(x, TOP + 0.03, 0.0),
                0.025,
                palette::VIOLET,
            );
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.012, 0.0)),
                Vec3::new(0.08, 0.012, 0.2),
                palette::VIOLET,
            );
        }
        canvas.cylinder(
            Vec3::new(-0.45, TOP + 0.03, 0.0),
            Vec3::new(0.45, TOP + 0.03, 0.0),
            0.022,
            palette::VIOLET,
        );
        let time = self.world.time;
        let (twist, drop) = drive(time.min(RELEASE));
        let away = ((time - RELEASE) / 0.8).clamp(0.0, 1.0);
        let base = TOP - LENGTH - drop - 0.028;
        let y = base - (base - 0.06) * away * away * (3.0 - 2.0 * away);
        canvas.cuboid(
            Transform::new(Vec3::Y * y, Quat::from_rotation_y(twist)),
            plate,
            palette::TEAL,
        );
        canvas.cylinder(Vec3::ZERO, Vec3::Y * y, 0.03, palette::VIOLET);
        canvas.text(match self.released {
            None => format!("wound            {:6.2} turns", twist / TAU),
            Some(_) => format!("released, twist  {:6.1} deg", self.end_twist().to_degrees()),
        });
        canvas.text(format!("slow motion      x{:.0}", self.slowdown()));
        canvas.text(format!("stored in the rubber {:4.0} J", self.stored));
        canvas.text(format!(
            "largest volume change {:5.2} %",
            1e2 * self.volume_error
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.world.finite(),
            energy: None,
            clearance: Some(self.world.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let theory = torque(PROBE);
        let peak = self.energy_scale();
        vec![
            Check::at_most(
                "torque at a quarter turn off Saint-Venant torsion",
                1e2 * (self.torque() / theory - 1.0).abs(),
                15.0,
                "%",
            ),
            Check::at_most("largest volume change", 1e2 * self.volume_error, 3.0, "%"),
            Check::at_least("smallest element volume ratio", self.worst_element, 0.2, ""),
            Check::at_most(
                "energy gain after release",
                1e2 * self.largest_gain / peak,
                0.1,
                "%",
            ),
            Check::at_most("fastest node at the end", self.world.fastest(), 0.05, "m/s"),
        ]
    }
}

impl TwistedBar {
    /// Energy the linear theory stores in the full winding (J).
    fn energy_scale(&self) -> f64 {
        torsion_energy(TURNS * TAU)
    }
}
