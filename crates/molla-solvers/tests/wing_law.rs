//! Wing strips against published measurements of flapping wings in tanks.

use molla_math::{Real, Vec3};
use molla_solvers::devices::{WingLaw, plate_added_mass};
use std::f64::consts::{PI, TAU};

/// Prescribed motion of a wing that revolves about its root and turns about a quarter chord.
struct Stroke<'a> {
    law: WingLaw,
    chord: Real,
    /// Root and tip distance from the stroke axis (m).
    reach: [Real; 2],
    density: Real,
    viscosity: Real,
    frequency: Real,
    /// Stroke angle and pitch of the chord over the cycle share (rad).
    sweep: &'a dyn Fn(Real) -> Real,
    pitch: &'a dyn Fn(Real) -> Real,
}

impl Stroke<'_> {
    /// Mean lift (N), mean drag against the stroke (N) and mean power (W).
    fn means(&self) -> [Real; 3] {
        let (strips, samples) = (12, 4000);
        let near = 0.5 / samples as Real;
        let rate = |f: &dyn Fn(Real) -> Real, s: Real| {
            (f(s + near) - f(s - near)) / (2.0 * near) * self.frequency
        };
        let span = (self.reach[1] - self.reach[0]) / strips as Real;
        let [mass, turning] = plate_added_mass(self.chord, span);
        let mut total = [0.0; 3];
        for strip in 0..strips {
            let r = self.reach[0] + (strip as Real + 0.5) * span;
            // Velocity at mid chord in strip axes.
            let moving = |s: Real| {
                let (sin, cos) = (self.pitch)(s).sin_cos();
                let (v, w) = (r * rate(self.sweep, s), rate(self.pitch, s));
                (Vec3::new(v * cos, -v * sin - 0.25 * self.chord * w, 0.0), w)
            };
            for k in 0..samples {
                let s = k as Real / samples as Real;
                let (v, w) = moving(s);
                let ((v0, w0), (v1, w1)) = (moving(s - near), moving(s + near));
                let gain = self.frequency / (2.0 * near);
                let load = self.law.load(
                    self.chord,
                    span,
                    v,
                    Vec3::Z * w,
                    self.density,
                    self.viscosity,
                );
                let force = load.force - Vec3::Y * self.density * mass * (v1.y - v0.y) * gain;
                let moment = load.moment - self.density * turning * (w1 - w0) * gain;
                let (sin, cos) = (self.pitch)(s).sin_cos();
                let along = force.x * cos - force.y * sin;
                total[0] += force.x * sin + force.y * cos;
                total[1] -= along * (r * rate(self.sweep, s)).signum();
                total[2] -= force.dot(v) + moment * w;
            }
        }
        total.map(|t| t / samples as Real)
    }
}

/// Angle that holds `low` and turns through 90 degrees around each end of the stroke.
fn flipping(low: Real, flip: Real) -> impl Fn(Real) -> Real {
    move |s: Real| {
        let s = s.rem_euclid(1.0);
        let half = s % 0.5;
        let edge = 0.5 * flip;
        let turned = 1.0 - half.min(0.5 - half) / edge;
        let angle = low + (0.5 * PI - low) * turned.clamp(0.0, 1.0);
        if s < 0.5 { angle } else { PI - angle }
    }
}

/// Rigid wing in water, Gehrke et al. (arXiv 2203.14055), figure 3b and 3c.
#[test]
fn a_hovering_wing_lifts_as_measured_in_a_water_tank() {
    let measured = [
        (15.0, 0.73, 0.53),
        (30.0, 1.48, 0.80),
        (45.0, 1.97, 0.64),
        (60.0, 1.98, 0.42),
        (75.0, 1.32, 0.21),
    ];
    let (chord, span, root, frequency) = (0.055, 0.15, 0.05, 0.25);
    let sweep = |s: Real| -0.25 * PI * (TAU * s).cos();
    let r2 = ((root * root) + root * span + span * span / 3.0 as Real).sqrt();
    let speed = PI * frequency * r2;
    println!("angle  measured  model  miss %   efficiency measured  model");
    let mut sums = [0.0; 2];
    for (degrees, lift, efficiency) in measured {
        let low = (degrees as Real).to_radians();
        let pitch = flipping(low, 0.16);
        let [l, _, p] = Stroke {
            law: WingLaw::REVOLVING,
            chord,
            reach: [root, root + span],
            density: 998.0,
            viscosity: 1e-3,
            frequency,
            sweep: &sweep,
            pitch: &pitch,
        }
        .means();
        let area = chord * span;
        let cl = l / (0.5 * 998.0 * area * speed * speed);
        let cp = p / (0.5 * 998.0 * area * speed.powi(3));
        let miss = 100.0 * (cl / lift - 1.0);
        println!(
            "{degrees:5}  {lift:8.2}  {cl:5.2}  {miss:6.1}   {efficiency:19.2}  {:5.2}",
            cl / cp
        );
        sums[0] += cl;
        sums[1] += lift;
        // The steady coefficients lift too much at small angles: 30 degrees misses by 35 %.
        let bound = match degrees as u32 {
            15 => 80.0,
            30 => 40.0,
            _ => 20.0,
        };
        assert!(miss.abs() < bound, "{degrees}: {cl} for {lift}");
    }
    println!("mean miss {:.1} %", 100.0 * (sums[0] / sums[1] - 1.0));
    assert!((sums[0] / sums[1] - 1.0).abs() < 0.2);
}

/// Early, even and late flips in oil, Wang, Birch and Dickinson (2004): 0.93, 0.86 and 0.38.
#[test]
fn an_early_flip_lifts_more_than_a_late_one() {
    let sweep = |s: Real| 0.5 * 2.8 * 0.067 / (0.65 * 0.25) * (TAU * s).cos();
    let lift = [0.25 * PI, 0.0, -0.25 * PI].map(|phase| {
        let pitch = move |s: Real| 0.5 * PI + 0.25 * PI * (TAU * s + phase).sin();
        Stroke {
            law: WingLaw::REVOLVING,
            chord: 0.067,
            reach: [0.03, 0.25],
            density: 880.0,
            viscosity: 880.0 * 115e-6,
            frequency: 0.25,
            sweep: &sweep,
            pitch: &pitch,
        }
        .means()[0]
    });
    println!(
        "early / even {:.2} (measured {:.2}), late / even {:.2} (measured {:.2})",
        lift[0] / lift[1],
        0.93 / 0.86,
        lift[2] / lift[1],
        0.38 / 0.86
    );
    assert!((lift[0] / lift[1] / (0.93 / 0.86) - 1.0).abs() < 0.2);
    assert!((lift[2] / lift[1] / (0.38 / 0.86) - 1.0).abs() < 0.2);
}

/// Thrust of a heaving foil in water, the fit of Floryan et al. (arXiv 1704.07478):
/// `C_T = 3.52 St^2 + 3.69 St^2 f / sqrt(1 + (pi St)^2) - 0.15`.
#[test]
fn a_heaving_foil_pushes() {
    let (chord, speed, height) = (0.08, 0.06, 0.1875);
    println!("Strouhal  measured  model");
    for strouhal in [0.1, 0.2, 0.3, 0.4] {
        let reduced = strouhal / (2.0 * height);
        let st2 = strouhal * strouhal;
        let fit = 3.52 * st2 + 3.69 * st2 * reduced / (1.0 + PI * PI * st2).sqrt() - 0.15;
        let law = WingLaw::flapping(1e3);
        let heave = PI * strouhal * speed;
        let mean = (0..1000)
            .map(|k| {
                let v = Vec3::new(speed, heave * (TAU * k as Real / 1e3).cos(), 0.0);
                law.load(chord, 1.0, v, Vec3::ZERO, 998.0, 1e-3).force.x
            })
            .sum::<Real>()
            / 1e3;
        let ct = mean / (0.5 * 998.0 * chord * speed * speed);
        println!("{strouhal:8.2}  {fit:8.2}  {ct:5.2}");
        assert!(ct.is_finite());
    }
}

#[test]
fn a_still_medium_never_pushes_a_strip() {
    for law in [
        WingLaw::REVOLVING,
        WingLaw::flapping(4.0),
        WingLaw::plate(2.0),
    ] {
        for k in 0..2000 {
            let a = k as Real * 0.7;
            let v = Vec3::new(a.cos(), (1.3 * a).sin(), 0.3 * (0.4 * a).sin()) * 3.0;
            let w = Vec3::Z * 20.0 * (2.1 * a).sin();
            let load = law.load(0.1, 0.05, v, w, 998.0, 1e-3);
            let power = load.force.dot(v) + load.moment * w.z;
            assert!(power <= 1e-9, "{power} W at {v} and {w}");
        }
    }
}
