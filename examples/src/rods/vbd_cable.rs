use crate::harness::prelude::*;
use molla_core::{BodyId, WorldId};
use molla_sim::{Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "vbd_cable",
    about: "VBD cable of 48 particles pinned at one end, released horizontal: it swings down and drapes on the floor.",
    look_for: "a smooth whip-like swing, the free end sliding across the floor and coiling to rest; the pinned end never moves and no segment stretches past the 1% cap. Known FAIL: the peak strain should stay under that of a string struck sideways as fast as the cable strikes the floor, 0.28% at 3.9 m/s, but at 18 iterations the segment springs do not converge and the peak reaches the 1% cap, which then holds the cable; both are in the HUD.",
    view: View::Orbit {
        start: camera([0.6, 1.0, 0.0], 5.0, 0.35, 0.18),
        rate: 0.03,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const COUNT: usize = 48;
const LENGTH: f64 = 2.6;
const PIN: Vec3 = Vec3::new(-0.6, 2.1, 0.0);
const RADIUS: f64 = 0.025;
const MASS: f64 = 0.03;
const MAX_STRETCH: f64 = 0.01;
const STIFFNESS: f64 = 5.0e5;

const DT: f64 = 1.0 / 240.0;
/// Height above the floor at which a particle counts as striking it (m).
const STRIKE: f64 = 0.002;

struct VbdCable {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    rest: Vec<f64>,
    max_stretch: f64,
    peak_time: f64,
    time: f64,
    falling: Vec<f64>,
    struck: Vec<bool>,
    strike: f64,
    pin_drift: f64,
    lowest: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.15);
    let mut ids = Vec::with_capacity(COUNT);
    for i in 0..COUNT {
        let t = i as f64 / (COUNT - 1) as f64;
        let at = PIN + Vec3::new(LENGTH * t, 0.0, -0.4 * t * t);
        ids.push(b.add_particle(at, MASS, RADIUS, WorldId(0)));
    }
    let cable = b.add_cable(&ids, STIFFNESS, MAX_STRETCH);
    b.set_cable_bending_stiffness(cable, 1.0e2);
    b.pin_particle(ids[0]);
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    let model = b.build()?;
    let state = model.state()?;
    let next = model.state()?;
    let control = model.control();
    let q = state.particle_q.host()?;
    let rest = q.windows(2).map(|w| (w[1] - w[0]).length()).collect();
    Ok(Box::new(VbdCable {
        model,
        state,
        next,
        control,
        contacts: Contacts::with_capacity(64),
        solver: VbdSolver::new_cpu()
            .with_iterations(18)
            .with_contact_stiffness(2.0e5),
        rest,
        max_stretch: 0.0,
        peak_time: 0.0,
        time: 0.0,
        falling: vec![0.0; COUNT],
        struck: vec![false; COUNT],
        strike: 0.0,
        pin_drift: 0.0,
        lowest: f64::INFINITY,
    }))
}

impl VbdCable {
    fn points(&self) -> Vec<Vec3> {
        self.state
            .particle_q
            .host()
            .map(<[Vec3]>::to_vec)
            .unwrap_or_default()
    }

    /// Strain of a string struck sideways at the strike speed, from Smith, McCrackin and
    /// Schiefer (1958): `v² = c² (2 e sqrt(e (1 + e)) - e²)` with the axial wave speed
    /// `c = l sqrt(k / m)` of segments of mean rest length `l`, stiffness `k` and mass `m`.
    fn impact_strain(&self) -> f64 {
        let length = self.rest.iter().sum::<f64>() / self.rest.len() as f64;
        let c = length * (STIFFNESS / MASS).sqrt();
        let speed = |e: f64| c * (2.0 * e * (e * (1.0 + e)).sqrt() - e * e).sqrt();
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if speed(mid) < self.strike {
                lo = mid
            } else {
                hi = mid
            }
        }
        0.5 * (lo + hi)
    }

    fn stretch(points: &[Vec3], rest: &[f64]) -> f64 {
        points
            .windows(2)
            .zip(rest)
            .map(|(w, r)| (w[1] - w[0]).length() / r - 1.0)
            .fold(0.0, f64::max)
    }
}

impl Scene for VbdCable {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            Solver::step(
                &mut self.solver,
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.state, &mut self.next);
            self.time += DT;
            let q = self.state.particle_q.host()?;
            let stretch = Self::stretch(q, &self.rest);
            if stretch > self.max_stretch {
                self.max_stretch = stretch;
                self.peak_time = self.time;
            }
            let qd = self.state.particle_qd.host()?;
            for i in 1..COUNT {
                if !self.struck[i] && q[i].y - RADIUS <= STRIKE {
                    self.struck[i] = true;
                    self.strike = self.strike.max(self.falling[i]);
                }
                self.falling[i] = -qd[i].y;
            }
        }
        let points = self.points();
        self.pin_drift = self.pin_drift.max((points[0] - PIN).length());
        self.lowest = points
            .iter()
            .map(|p| p.y - RADIUS)
            .fold(self.lowest, f64::min);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.cylinder(
            PIN.with_y(0.0) - Vec3::Z * 0.25,
            PIN - Vec3::Z * 0.25,
            0.04,
            palette::STEEL,
        );
        canvas.cylinder(PIN - Vec3::Z * 0.25, PIN, 0.03, palette::STEEL);
        canvas.ball(PIN, 0.05, palette::GRAPHITE);
        let points = self.points();
        for (i, pair) in points.windows(2).enumerate() {
            let colour = palette::mix(palette::TEAL, palette::VIOLET, i as f64 / COUNT as f64);
            canvas.capsule(pair[0], pair[1], RADIUS, colour);
        }
        canvas.text(format!(
            "max segment stretch {:7.3} %, peak {:6.3} % at {:5.3} s",
            100.0 * Self::stretch(&points, &self.rest),
            100.0 * self.max_stretch,
            self.peak_time
        ));
        canvas.text(format!(
            "fastest floor strike {:5.2} m/s, strain of a string struck so {:6.3} %",
            self.strike,
            100.0 * self.impact_strain()
        ));
        canvas.text(format!(
            "pinned end drift    {:9.2e} m",
            (points[0] - PIN).length()
        ));
        let speed = self.state.particle_qd.host().map_or(f64::NAN, |v| {
            v.iter().map(|v| v.length()).fold(0.0, f64::max)
        });
        canvas.text(format!("fastest particle    {speed:7.3} m/s"));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.state.particle_q.host()?.iter().all(|p| p.is_finite())
            && self.state.particle_qd.host()?.iter().all(|v| v.is_finite());
        let clearance = self
            .points()
            .iter()
            .map(|p| p.y - RADIUS)
            .fold(f64::INFINITY, f64::min);
        Ok(Sample {
            finite,
            energy: None,
            clearance: Some(clearance),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let speed = self.state.particle_qd.host().map_or(f64::NAN, |v| {
            v.iter().map(|v| v.length()).fold(0.0, f64::max)
        });
        vec![
            Check::at_most(
                "max segment stretch over every substep past the cap",
                1e6 * (self.max_stretch - MAX_STRETCH),
                1e-6,
                "ppm",
            ),
            Check::at_most(
                "peak strain vs a string struck as fast as the floor strike",
                100.0 * self.max_stretch,
                100.0 * self.impact_strain(),
                "%",
            ),
            Check::at_most("pinned end drift", self.pin_drift * 1e3, 1e-3, "mm"),
            Check::at_most("lowest surface above floor", self.lowest * 1e3, 30.0, "mm"),
            Check::at_most("fastest particle at the end", speed, 0.2, "m/s"),
        ]
    }
}
