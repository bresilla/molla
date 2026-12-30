//! Light particles in any gas: dust, sparks, drops.
//!
//! They feel their weight and the drag of the gas around them; the gas does not feel them. That
//! holds while they weigh little against the gas they fly in.

use crate::invalid;
use molla_core::Result;
use molla_math::{Real, Vec3};
use rayon::prelude::*;

const ROOM_TEMPERATURE: Real = 293.15;
const STEFAN_BOLTZMANN: Real = 5.670_374e-8;

/// A gas or wind that particles fly in.
pub trait Gas: Sync {
    /// Velocity at a place and time (m/s).
    fn velocity(&self, point: Vec3, time: Real) -> Vec3;
    /// Density at a place and time (kg/m^3).
    fn density(&self, point: Vec3, time: Real) -> Real;
    /// Temperature at a place and time (K).
    fn temperature(&self, _point: Vec3, _time: Real) -> Real {
        ROOM_TEMPERATURE
    }
    /// Dynamic viscosity at a temperature (Pa s); that of air by Sutherland's law.
    fn viscosity(&self, temperature: Real) -> Real {
        1.458e-6 * temperature.powf(1.5) / (temperature + 110.4)
    }
}

/// The same velocity and density everywhere. A density of zero is empty space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Uniform {
    pub velocity: Vec3,
    pub density: Real,
}

impl Uniform {
    pub const VACUUM: Self = Self {
        velocity: Vec3::ZERO,
        density: 0.0,
    };
}

impl Gas for Uniform {
    fn velocity(&self, _: Vec3, _: Real) -> Vec3 {
        self.velocity
    }
    fn density(&self, _: Vec3, _: Real) -> Real {
        self.density
    }
}

/// A particle against the gas around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slip {
    /// Speed relative to the gas (m/s).
    pub speed: Real,
    /// Diameter (m) and density (kg/m^3) of the particle.
    pub diameter: Real,
    pub density: Real,
    /// Density (kg/m^3), temperature (K) and dynamic viscosity (Pa s) of the gas.
    pub gas_density: Real,
    pub gas_temperature: Real,
    pub viscosity: Real,
}

impl Slip {
    pub fn reynolds(&self) -> Real {
        self.gas_density * self.speed * self.diameter / self.viscosity
    }

    /// Rate at which a drag coefficient takes the speed away (1/s).
    pub fn rate(&self, coefficient: Real) -> Real {
        0.75 * coefficient * self.gas_density * self.speed / (self.density * self.diameter)
    }
}

/// A law of drag.
pub trait Drag: Sync {
    /// Deceleration over the speed relative to the gas (1/s).
    fn rate(&self, slip: &Slip) -> Real;
}

/// Sphere in a dense gas well below the speed of sound: Schiller and Naumann up to a Reynolds
/// number of 1000, then a constant coefficient of 0.44.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SphereDrag;

impl Drag for SphereDrag {
    fn rate(&self, slip: &Slip) -> Real {
        if slip.gas_density <= 0.0 {
            return 0.0;
        }
        let re = slip.reynolds();
        // Coefficient times Reynolds number, which stays finite at rest.
        let c = if re < 1000.0 {
            24.0 * (1.0 + 0.15 * re.powf(0.687))
        } else {
            0.44 * re
        };
        0.75 * c * slip.viscosity / (slip.density * slip.diameter * slip.diameter)
    }
}

/// The same drag coefficient at every speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantDrag(pub Real);

impl Drag for ConstantDrag {
    fn rate(&self, slip: &Slip) -> Real {
        slip.rate(self.0)
    }
}

/// Nearest solid surface to a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    /// Distance to the surface, negative within the solid (m).
    pub distance: Real,
    /// Unit vector out of the solid.
    pub normal: Vec3,
    /// Velocity of the surface (m/s).
    pub velocity: Vec3,
}

/// Heat balance of a hot metal particle: Kimura et al. (2022), "Analysis on bursting mechanism
/// of carbon steel sparks", equations 5 to 8.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heat {
    /// Specific heat (J/(kg K)).
    pub capacity: Real,
    pub emissivity: Real,
    /// Thermal conductivity of the gas (W/(m K)).
    pub conductivity: Real,
    pub prandtl: Real,
    /// Heat of oxidation, if the metal burns.
    pub oxidation: Option<Oxidation>,
}

/// Oxidation at the rate at which oxygen reaches the surface through the gas around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oxidation {
    /// Diffusion coefficient of oxygen in the gas (m^2/s).
    pub diffusion: Real,
    /// Oxygen per mass of gas (mol/kg).
    pub oxygen: Real,
    /// Heat per oxygen (J/mol).
    pub heat: Real,
    /// Oxygen that a unit mass of metal takes up (mol/kg).
    pub demand: Real,
}

impl Heat {
    /// Steel sparks in air with the values of Kimura et al. All iron ends as magnetite.
    pub const STEEL: Self = Self {
        capacity: 440.0,
        emissivity: 0.89,
        conductivity: 0.026,
        prandtl: 0.71,
        oxidation: Some(Oxidation {
            diffusion: 1.8e-5,
            oxygen: 8.9 / 1.2,
            heat: 550e3,
            demand: 2.0 / 3.0 / 0.055_845,
        }),
    };
}

/// Diffusion coefficient of oxygen in hot steel (m^2/s), from the same paper.
const OXYGEN_IN_STEEL: Real = 1e-8;

/// Time after which a carbon steel spark of this diameter bursts (s): oxygen has then reached
/// its middle.
pub fn burst_time(diameter: Real) -> Real {
    0.25 * diameter * diameter / OXYGEN_IN_STEEL
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    pub position: Vec3,
    pub velocity: Vec3,
    /// Diameter (m).
    pub diameter: Real,
    /// Density (kg/m^3).
    pub density: Real,
    /// Temperature (K).
    pub temperature: Real,
    /// Share of the metal that has oxidised.
    pub burnt: Real,
    /// Time since the particle came to be (s).
    pub age: Real,
}

impl Particle {
    /// A particle at room temperature.
    pub fn new(position: Vec3, velocity: Vec3, diameter: Real, density: Real) -> Self {
        Self {
            position,
            velocity,
            diameter,
            density,
            temperature: ROOM_TEMPERATURE,
            burnt: 0.0,
            age: 0.0,
        }
    }

    pub fn with_temperature(mut self, kelvin: Real) -> Self {
        self.temperature = kelvin;
        self
    }

    fn sound(&self) -> bool {
        self.position.is_finite()
            && self.velocity.is_finite()
            && [self.diameter, self.density, self.temperature]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
    }
}

/// Particles that move and bounce by the same laws.
#[derive(Clone, Debug)]
pub struct Particles<D = SphereDrag> {
    pub list: Vec<Particle>,
    pub gravity: Vec3,
    pub drag: D,
    /// Heat balance; without it the temperature stays.
    pub heat: Option<Heat>,
    /// Speed after over speed before a bounce, across the surface.
    pub restitution: Real,
    pub friction: Real,
    /// Longest time that forces are held (s).
    pub substep: Real,
    time: Real,
}

impl Default for Particles {
    fn default() -> Self {
        Self::with_drag(SphereDrag)
    }
}

/// `(1 - exp(-z)) / z` and `(z - 1 + exp(-z)) / z^2`.
fn decay(z: Real) -> (Real, Real) {
    if z < 1e-3 {
        (
            1.0 - z / 2.0 + z * z / 6.0 - z.powi(3) / 24.0,
            0.5 - z / 6.0 + z * z / 24.0 - z.powi(3) / 120.0,
        )
    } else {
        let first = -(-z).exp_m1() / z;
        (first, (1.0 - first) / z)
    }
}

impl<D: Drag> Particles<D> {
    pub fn with_drag(drag: D) -> Self {
        Self {
            list: Vec::new(),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            drag,
            heat: None,
            restitution: 0.4,
            friction: 0.4,
            substep: 1e-3,
            time: 0.0,
        }
    }

    pub fn time(&self) -> Real {
        self.time
    }

    /// Advance by `dt` (s) in the `gas`, bouncing off the nearest `surface`.
    pub fn step(
        &mut self,
        dt: Real,
        gas: &impl Gas,
        surface: impl Fn(Vec3, Real) -> Option<Surface> + Sync,
    ) -> Result<()> {
        let settings = [self.restitution, self.friction];
        if !(dt.is_finite() && dt > 0.0 && self.substep > 0.0)
            || settings.iter().any(|v| !(v.is_finite() && *v >= 0.0))
        {
            return Err(invalid("particle step out of range"));
        }
        let steps = (dt / self.substep).ceil().max(1.0);
        let h = dt / steps;
        let begin = self.time;
        let mut list = std::mem::take(&mut self.list);
        let this = &*self;
        list.par_iter_mut().with_min_len(64).for_each(|p| {
            for s in 0..steps as usize {
                this.advance(p, begin + s as Real * h, h, gas, &surface);
            }
        });
        self.list = list;
        self.time += dt;
        if self.list.iter().all(Particle::sound) {
            Ok(())
        } else {
            Err(invalid("a particle left the range of numbers"))
        }
    }

    /// Drag rate and the acceleration without the particle's own speed.
    fn forces(&self, p: &Particle, time: Real, gas: &impl Gas) -> (Slip, Real, Vec3) {
        let air = gas.velocity(p.position, time);
        let temperature = gas.temperature(p.position, time);
        let slip = Slip {
            speed: (p.velocity - air).length(),
            diameter: p.diameter,
            density: p.density,
            gas_density: gas.density(p.position, time),
            gas_temperature: temperature,
            viscosity: gas.viscosity(temperature),
        };
        let rate = self.drag.rate(&slip);
        let weight = self.gravity * (1.0 - slip.gas_density / p.density);
        (slip, rate, weight + air * rate)
    }

    fn advance(
        &self,
        p: &mut Particle,
        time: Real,
        h: Real,
        gas: &impl Gas,
        surface: &impl Fn(Vec3, Real) -> Option<Surface>,
    ) {
        // The forces halfway act over the whole step, exactly for a constant rate.
        let fly = |rate: Real, push: Vec3, h: Real| {
            let (first, second) = decay(rate * h);
            let gain = push - p.velocity * rate;
            (
                p.position + p.velocity * h + gain * (h * h * second),
                p.velocity + gain * (h * first),
            )
        };
        let (_, rate, push) = self.forces(p, time, gas);
        let mut middle = *p;
        (middle.position, middle.velocity) = fly(rate, push, 0.5 * h);
        let (slip, rate, push) = self.forces(&middle, time + 0.5 * h, gas);
        (p.position, p.velocity) = fly(rate, push, h);
        p.age += h;
        if let Some(heat) = &self.heat {
            heat.advance(p, &slip, h);
        }
        if let Some(s) = surface(p.position, time + h) {
            self.bounce(p, &s, h);
        }
    }

    fn bounce(&self, p: &mut Particle, s: &Surface, h: Real) {
        let depth = 0.5 * p.diameter - s.distance;
        let relative = p.velocity - s.velocity;
        let into = -relative.dot(s.normal);
        if depth <= 0.0 {
            return;
        }
        // Slower than gravity makes it within two steps is rest.
        let rests = into < 2.0 * h * self.gravity.length();
        let restitution = if rests { 0.0 } else { self.restitution };
        p.position += s.normal * (depth * (1.0 + restitution));
        if into > 0.0 {
            let along = relative + s.normal * into;
            let grip = self.friction * (1.0 + restitution) * into;
            let speed = along.length();
            let kept = if speed > grip {
                1.0 - grip / speed
            } else {
                0.0
            };
            p.velocity = s.velocity + along * kept + s.normal * (restitution * into);
        }
    }
}

impl Heat {
    fn advance(&self, p: &mut Particle, slip: &Slip, h: Real) {
        let nusselt = if slip.gas_density > 0.0 {
            2.0 + 0.57 * slip.reynolds().sqrt() * self.prandtl.cbrt()
        } else {
            0.0
        };
        // Per area: loss to the gas per kelvin, and heat and uptake of oxygen.
        let loss = self.conductivity * nusselt / p.diameter;
        let volume = p.density * p.diameter / 6.0;
        let mut gain = 0.0;
        if let Some(o) = self.oxidation.filter(|_| p.burnt < 1.0) {
            let flow = o.diffusion * o.oxygen * slip.gas_density * nusselt / p.diameter;
            let share = (flow * h / (volume * o.demand)).min(1.0 - p.burnt);
            p.burnt += share;
            gain = share * volume * o.demand * o.heat / h;
        }
        let glow = self.emissivity * STEFAN_BOLTZMANN;
        let around = slip.gas_temperature;
        let capacity = volume * self.capacity;
        let rate =
            |t: Real| (gain - loss * (t - around) - glow * (t.powi(4) - around.powi(4))) / capacity;
        let slope = |t: Real| (loss + 4.0 * glow * t.powi(3)) / capacity;
        // Exact for the loss to the gas, second order for the glow.
        let t = p.temperature;
        let half = t + rate(t) * 0.5 * h * decay(slope(t) * 0.5 * h).0;
        let k = slope(half);
        let push = rate(half) + k * half;
        p.temperature = t + (push - k * t) * h * decay(k * h).0;
    }
}
