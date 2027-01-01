//! Paths and temperatures of single particles against exact solutions.

use molla_gas::{
    ConstantDrag, Drag, Heat, Particle, Particles, Slip, SphereDrag, Surface, Uniform, burst_time,
};
use molla_math::{Real, Vec3};

const G: Real = 9.81;

fn nowhere(_: Vec3, _: Real) -> Option<Surface> {
    None
}

/// Drag in proportion to the speed.
struct Linear(Real);

impl Drag for Linear {
    fn rate(&self, _: &Slip) -> Real {
        self.0
    }
}

#[test]
fn linear_drag_in_wind_is_exact() {
    let wind = Vec3::new(3.0, 0.5, -1.0);
    let gas = Uniform {
        velocity: wind,
        density: 1.2,
    };
    for rate in [1e-6, 0.7, 40.0, 3000.0] {
        let mut sparks = Particles::with_drag(Linear(rate));
        let (x, v) = (Vec3::new(0.1, 2.0, 0.3), Vec3::new(20.0, 9.0, 4.0));
        sparks.list.push(Particle::new(x, v, 1e-4, 7800.0));
        for _ in 0..50 {
            sparks.step(0.01, &gas, nowhere).unwrap();
        }
        let t: Real = 0.5;
        let weight = Vec3::new(0.0, -G * (1.0 - 1.2 / 7800.0), 0.0);
        let p = sparks.list[0];
        let (position, velocity) = if rate < 1e-3 {
            // Too slow for the closed form in floating point: its series.
            let pull = weight + (wind - v) * rate;
            let slower = weight * rate;
            (
                x + v * t + pull * (t * t / 2.0) - slower * (t * t * t / 6.0),
                v + pull * t - slower * (t * t / 2.0),
            )
        } else {
            let end = wind + weight / rate;
            let left = (-rate * t).exp();
            (
                x + end * t + (v - end) * ((1.0 - left) / rate),
                end + (v - end) * left,
            )
        };
        let error = p.position.distance(position) / position.length();
        println!("rate {rate}: path error {error:.2e}");
        assert!(error <= 1e-10);
        assert!(p.velocity.distance(velocity) <= 1e-10 * v.length());
    }
}

#[test]
fn quadratic_drag_converges_to_the_exact_path() {
    let gas = Uniform {
        velocity: Vec3::ZERO,
        density: 1.2,
    };
    // Flight without weight: v = v0 / (1 + k v0 t), x = ln(1 + k v0 t) / k.
    let (diameter, density, v0, t): (Real, Real, Real, Real) = (1e-3, 7800.0, 60.0, 0.5);
    let k = 0.75 * 0.44 * 1.2 / (density * diameter);
    let flight = |substep: Real| {
        let mut sparks = Particles::with_drag(ConstantDrag(0.44));
        sparks.gravity = Vec3::ZERO;
        sparks.substep = substep;
        sparks
            .list
            .push(Particle::new(Vec3::ZERO, Vec3::X * v0, diameter, density));
        sparks.step(t, &gas, nowhere).unwrap();
        let exact = (k * v0 * t).ln_1p() / k;
        (sparks.list[0].position.x / exact - 1.0).abs()
    };
    // Fall from rest: x = ln(cosh(sqrt(g k) t)) / k.
    let fall = |substep: Real| {
        let mut sparks = Particles::with_drag(ConstantDrag(0.44));
        sparks.substep = substep;
        sparks
            .list
            .push(Particle::new(Vec3::ZERO, Vec3::ZERO, diameter, density));
        sparks.step(2.0, &gas, nowhere).unwrap();
        let g = G * (1.0 - 1.2 / density);
        let exact = ((g * k).sqrt() * 2.0).cosh().ln() / k;
        (-sparks.list[0].position.y / exact - 1.0).abs()
    };
    let runs: [(&str, &dyn Fn(Real) -> Real); 2] = [("flight", &flight), ("fall", &fall)];
    for (name, run) in runs {
        assert!(run(1e-3) <= 1e-3, "{name} at 1 ms");
        let errors = [0.1, 0.05, 0.025].map(run);
        let orders = [0, 1].map(|i| (errors[i] / errors[i + 1]).log2());
        println!("{name}: errors {errors:?}, orders {orders:.2?}");
        assert!(orders.iter().all(|o| *o >= 1.8));
    }
}

#[test]
fn hot_particles_cool_at_the_exact_rate() {
    let run = |heat: Heat, density: Real| {
        let gas = Uniform {
            velocity: Vec3::ZERO,
            density,
        };
        let mut sparks = Particles::with_drag(SphereDrag);
        sparks.heat = Some(heat);
        sparks.gravity = Vec3::ZERO;
        let p = Particle::new(Vec3::ZERO, Vec3::ZERO, 1e-4, 7900.0);
        sparks.list.push(p.with_temperature(2000.0));
        sparks.step(0.05, &gas, nowhere).unwrap();
        sparks.list[0].temperature
    };
    let steel = Heat {
        oxidation: None,
        ..Heat::STEEL
    };
    let capacity: Real = 7900.0 * 440.0 * 1e-4 / 6.0;
    // At rest in air without glow: Nusselt number 2.
    let loss: Real = 2.0 * 0.026 / 1e-4;
    let exact = 293.15 + (2000.0 - 293.15) * (-loss / capacity * 0.05_f64).exp();
    let air = run(
        Heat {
            emissivity: 0.0,
            ..steel
        },
        1.2,
    );
    println!("in air {air:.4} K, exact {exact:.4} K");
    assert!((air / exact - 1.0).abs() <= 1e-3);
    // Glow alone in empty space, far hotter than its surroundings, whose own glow adds little.
    let rate = 3.0 * 0.89 * 5.670_374e-8 / capacity;
    let exact = (2000.0_f64.powi(-3) + rate * 0.05).powf(-1.0 / 3.0);
    let space = run(steel, 0.0);
    println!("in empty space {space:.4} K, exact {exact:.4} K");
    assert!((space / exact - 1.0).abs() <= 1e-3);
}

/// Kimura et al. (2022) measured sparks of radius 1e-5 m that burst after about 1e-2 s, in the
/// liquid state (over 1800 K), on a flight of about 1 m.
#[test]
fn steel_sparks_burn_as_measured() {
    let gas = Uniform {
        velocity: Vec3::ZERO,
        density: 1.2,
    };
    for diameter in [16e-6, 20e-6, 30e-6] {
        let mut sparks = Particles::with_drag(SphereDrag);
        sparks.heat = Some(Heat::STEEL);
        sparks.substep = 1e-4;
        let p = Particle::new(Vec3::ZERO, Vec3::X * 30.0, diameter, 7900.0);
        sparks.list.push(p.with_temperature(500.0));
        let (mut hottest, mut at_burst): (Real, Option<Particle>) = (0.0, None);
        let mut dark = None;
        for _ in 0..2000 {
            sparks.step(1e-4, &gas, nowhere).unwrap();
            let p = sparks.list[0];
            hottest = hottest.max(p.temperature);
            if p.age >= burst_time(diameter) && at_burst.is_none() {
                at_burst = Some(p);
            }
            if p.age > 1e-3 && p.temperature < 900.0 && dark.is_none() {
                dark = Some(p.age);
            }
        }
        let b = at_burst.unwrap();
        println!(
            "{:.0} um: bursts after {:.1} ms at {:.2} m with {:.0} K, {:.0} % burnt; \
             hottest {hottest:.0} K; dark after {dark:?} s",
            diameter * 1e6,
            burst_time(diameter) * 1e3,
            b.position.x,
            b.temperature,
            b.burnt * 100.0,
        );
        if diameter == 20e-6 {
            assert!((1800.0..2900.0).contains(&b.temperature));
            assert!((0.1..1.0).contains(&b.position.x));
        }
    }
}

#[test]
fn particles_bounce_slide_and_come_to_rest() {
    let floor = |p: Vec3, _: Real| {
        Some(Surface {
            distance: p.y,
            normal: Vec3::Y,
            velocity: Vec3::ZERO,
        })
    };
    let mut sparks = Particles::with_drag(SphereDrag);
    let start = Particle::new(Vec3::Y, Vec3::X * 5.0, 1e-3, 7800.0);
    sparks.list.push(start);
    let mut top: Real = 0.0;
    let mut landed = false;
    for _ in 0..4000 {
        sparks.step(1e-3, &Uniform::VACUUM, floor).unwrap();
        let p = sparks.list[0];
        assert!(p.position.y >= 0.0);
        landed |= p.velocity.y > 0.0;
        if landed {
            top = top.max(p.position.y);
        }
    }
    println!("height after the bounce {top:.4} m");
    assert!((top - 0.16).abs() < 0.01);
    let p = sparks.list[0];
    assert!(p.velocity.length() < 1e-3 && p.position.x > 1.0);
}

#[test]
fn wrong_input_is_refused() {
    let mut sparks = Particles::default();
    assert!(sparks.step(0.0, &Uniform::VACUUM, nowhere).is_err());
    let bad = Particle::new(Vec3::splat(Real::NAN), Vec3::ZERO, 1e-4, 7800.0);
    sparks.list.push(bad);
    assert!(sparks.step(0.01, &Uniform::VACUUM, nowhere).is_err());
}
