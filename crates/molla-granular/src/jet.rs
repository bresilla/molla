//! Gas of a rocket jet that hits flat ground in a vacuum.
//!
//! The flow is Roberts' model of a hypersonic jet striking a surface, as printed in Hutton
//! (1968), NASA CR-66704, appendix B. The exhaust turns at the ground and leaves as a thin layer
//! along it. The ground is the plane y = 0 and the nozzle axis is the y axis.

use glam::DVec3;
use std::f64::consts::{FRAC_PI_8, PI, TAU};

/// Exhaust gas in the combustion chamber.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exhaust {
    /// Ratio of the specific heats.
    pub heat_ratio: f64,
    /// Specific gas constant, J/(kg K).
    pub gas_constant: f64,
    /// Chamber temperature, K.
    pub temperature: f64,
    /// Viscosity at the chamber temperature, Pa s.
    pub viscosity: f64,
}

impl Exhaust {
    /// Storable propellants, molar mass 21 g/mol.
    pub const STORABLE: Self = Self {
        heat_ratio: 1.3,
        gas_constant: 396.0,
        temperature: 3000.0,
        viscosity: 7.5e-5,
    };
}

/// Gas at one place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Gas {
    pub velocity: DVec3,
    /// Density, kg/m³.
    pub density: f64,
    /// Mean speed of the molecules, m/s.
    pub thermal_speed: f64,
    /// Viscosity, Pa s.
    pub viscosity: f64,
}

/// A nozzle that points straight down at the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet {
    pub exhaust: Exhaust,
    /// Radius of the nozzle exit, m.
    pub exit_radius: f64,
    /// Mach number at the nozzle exit.
    pub exit_mach: f64,
    /// Thrust in a vacuum, N.
    pub thrust: f64,
    /// Height of the nozzle exit over the ground, m.
    pub height: f64,
}

impl Jet {
    /// Roberts' exponent for how narrow the jet is.
    fn focus(&self) -> f64 {
        let g = self.exhaust.heat_ratio;
        g * (g - 1.0) * self.exit_mach * self.exit_mach
    }

    /// Exhaust that the nozzle burns, kg/s.
    pub fn mass_flow(&self) -> f64 {
        let g = self.exhaust.heat_ratio;
        let square = self.exit_mach * self.exit_mach;
        let cooled = self.exhaust.temperature / (1.0 + 0.5 * (g - 1.0) * square);
        let speed = (g * self.exhaust.gas_constant * cooled * square).sqrt();
        self.thrust / (speed * (1.0 + 1.0 / (g * square)))
    }

    /// Exhaust that flows outward along the ground through the circle of `radius`, kg/s: the
    /// share of the jet that struck the ground inside it.
    pub fn flow_through(&self, radius: f64) -> f64 {
        let share = (self.focus() + 2.0) / (self.focus() + 4.0);
        -self.mass_flow() * (share * self.falloff(radius).ln()).exp_m1()
    }

    /// Outward momentum that the clean gas carries through the circle of `radius`, N. It grows
    /// outward while the gas still expands, up to the mass flow times the speed in a vacuum.
    pub fn push_through(&self, radius: f64) -> f64 {
        self.flow_through(radius) * self.speed(radius)
    }

    /// Pressure on the ground under the nozzle, Pa.
    pub fn centre_pressure(&self) -> f64 {
        let spread = 0.5 * (self.focus() + 2.0) / (self.height * self.height);
        let exit = 1.0 / (self.exit_radius * self.exit_radius);
        self.thrust / PI * spread.min(exit)
    }

    /// Pressure at `radius` over the pressure at the centre.
    fn falloff(&self, radius: f64) -> f64 {
        let slope = radius / self.height;
        (1.0 + slope * slope).powf(-0.5 * (self.focus() + 4.0))
    }

    /// Pressure on the ground at `radius` from the axis, Pa.
    pub fn pressure(&self, radius: f64) -> f64 {
        self.centre_pressure() * self.falloff(radius)
    }

    /// Outward speed of the gas along the ground at `radius`, m/s.
    pub fn speed(&self, radius: f64) -> f64 {
        let Exhaust {
            heat_ratio: g,
            gas_constant,
            temperature,
            ..
        } = self.exhaust;
        let drop = -((g - 1.0) / g * self.falloff(radius).ln()).exp_m1();
        (2.0 * g / (g - 1.0) * gas_constant * temperature * drop).sqrt()
    }

    /// Gas at a place, given from the point on the ground under the nozzle.
    pub fn at(&self, place: DVec3) -> Gas {
        let out = DVec3::new(place.x, 0.0, place.z);
        let radius = out.length();
        let Exhaust {
            heat_ratio: g,
            gas_constant,
            temperature,
            viscosity,
        } = self.exhaust;
        let falloff = self.falloff(radius);
        let cooling = falloff.powf((g - 1.0) / g);
        let warmth = gas_constant * temperature * cooling;
        Gas {
            velocity: out.normalize_or_zero() * self.speed(radius),
            density: self.centre_pressure() * falloff / warmth,
            thermal_speed: (warmth / FRAC_PI_8).sqrt(),
            viscosity: viscosity * cooling.sqrt(),
        }
    }

    /// Drag of the gas on the ground at `radius`, Pa: a laminar boundary layer that grows from
    /// the centre and thins as it spreads over the circle (Mangler's factor √3).
    pub fn shear(&self, radius: f64) -> f64 {
        let gas = self.at(DVec3::X * radius);
        let speed = self.speed(radius);
        let growth = gas.density * gas.viscosity * speed / radius;
        if growth > 0.0 {
            0.332 * 3f64.sqrt() * speed * growth.sqrt()
        } else {
            0.0
        }
    }

    /// Energy that the gas brings down to `height` over the ground at `radius`, W/m². The gas
    /// there lies deep in the boundary layer, where the speed grows evenly from zero.
    pub fn energy_flux(&self, radius: f64, height: f64) -> f64 {
        let shear = self.shear(radius);
        let viscosity = self.at(DVec3::X * radius).viscosity;
        0.5 * shear * shear * height / viscosity
    }
}

/// A single round grain in a gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightGrain {
    /// Diameter, m.
    pub diameter: f64,
    /// Density of the solid, kg/m³.
    pub density: f64,
}

impl LightGrain {
    /// Rate at which the gas takes up the speed difference `slip`, 1/s. A dense gas flows around
    /// the grain (Schiller and Naumann); in a thin one single molecules hit it (Epstein, with
    /// Kwok's bridge to fast grains). The smaller drag of the two holds.
    pub fn drag_rate(&self, gas: &Gas, slip: f64) -> f64 {
        if gas.density <= 0.0 {
            return 0.0;
        }
        let thin = (4.0 / 3.0 * gas.thermal_speed).hypot(slip);
        let reynolds = gas.density * slip * self.diameter / gas.viscosity;
        let creeping = 12.0 * gas.viscosity / (gas.density * self.diameter);
        let dense = (creeping * (1.0 + 0.15 * reynolds.powf(0.687))).max(0.22 * slip);
        1.5 * gas.density * thin.min(dense) / (self.density * self.diameter)
    }
}

/// A grain that the gas carries, standing for `mass` of the same grains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dust {
    pub position: DVec3,
    pub velocity: DVec3,
    pub grain: LightGrain,
    /// Mass that travels with this grain, kg.
    pub mass: f64,
    /// Angle over the ground at which the gas carries it off, rad.
    pub rise: f64,
}

impl Dust {
    /// Direction in which the gas pushes the grain.
    fn course(&self) -> DVec3 {
        let out = self.position.with_y(0.0).normalize_or_zero();
        let (sin, cos) = self.rise.sin_cos();
        out * cos + DVec3::Y * sin
    }

    /// Move for `dt` while the gas takes up `share` of the speed difference to `wind`.
    fn advance(&mut self, wind: DVec3, share: f64, gravity: DVec3, dt: f64) {
        let before = self.velocity;
        self.velocity += (wind - before) * share + gravity * dt;
        self.position += (before + self.velocity) * (0.5 * dt);
    }
}

/// Least share of its speed for which the density of laden gas is worked out, against a division by zero.
const NEARLY_STILL: f64 = 1e-5;

/// The gas along the ground, slowed by the dust in it. The area around the nozzle axis is cut
/// into sectors and rings; in each sector the gas runs outward from ring to ring, and what it
/// gives to the dust it has lost. Every grain keeps its own drag in the gas of its cell.
#[derive(Clone, Debug)]
pub struct GasLayer {
    sectors: usize,
    ring: f64,
    /// Share of the clean speed that the gas keeps, sector by sector from the centre outward.
    kept: Vec<f64>,
    nearly_still: f64,
}

impl GasLayer {
    /// A layer of `sectors` times `rings` cells out to `reach`.
    pub fn new(sectors: usize, rings: usize, reach: f64) -> Self {
        Self {
            sectors,
            ring: reach / rings as f64,
            kept: vec![1.0; sectors * rings],
            nearly_still: NEARLY_STILL,
        }
    }

    fn rings(&self) -> usize {
        self.kept.len() / self.sectors
    }

    fn cell(&self, place: DVec3) -> usize {
        let turn = (place.z.atan2(place.x) / TAU).rem_euclid(1.0);
        let sector = ((turn * self.sectors as f64) as usize).min(self.sectors - 1);
        let ring = (place.x.hypot(place.z) / self.ring) as usize;
        sector * self.rings() + ring.min(self.rings() - 1)
    }

    /// Gas of `jet` at a place: slower than the clean gas and denser by as much.
    pub fn at(&self, jet: &Jet, place: DVec3) -> Gas {
        let clean = jet.at(place);
        let kept = self.kept[self.cell(place)];
        Gas {
            velocity: clean.velocity * kept,
            density: clean.density / kept.max(self.nearly_still),
            ..clean
        }
    }

    /// Move the `dust` for `dt` in the gas of `jet` and slow the gas by what it gives away.
    /// Returns the push that the gas still has when it leaves the last ring, N.
    pub fn blow(&mut self, jet: &Jet, gravity: DVec3, dust: &mut [Dust], dt: f64) -> f64 {
        let mut pull = vec![[0.0; 2]; self.kept.len()];
        let shares: Vec<(usize, f64)> = dust
            .iter()
            .map(|d| {
                let cell = self.cell(d.position);
                let gas = self.at(jet, d.position);
                let course = d.course();
                let slip = (course * gas.velocity.length() - d.velocity).length();
                let share = -(-d.grain.drag_rate(&gas, slip) * dt).exp_m1();
                let taken = d.mass * share / dt;
                pull[cell][0] += taken;
                pull[cell][1] += taken * d.velocity.dot(course);
                (cell, share)
            })
            .collect();
        let rings = self.rings();
        let edges: Vec<[f64; 2]> = (0..=rings)
            .map(|i| {
                let radius = i as f64 * self.ring;
                [jet.flow_through(radius), jet.push_through(radius)]
                    .map(|whole| whole / self.sectors as f64)
            })
            .collect();
        let mut winds = vec![0.0; self.kept.len()];
        let mut left = 0.0;
        for sector in 0..self.sectors {
            let mut push = 0.0;
            for ring in 0..rings {
                let cell = sector * rings + ring;
                let [flow, clean] = edges[ring + 1];
                let [taken, brought] = pull[cell];
                let gained = clean - edges[ring][1];
                winds[cell] = (push + gained + brought) / (flow + taken).max(f64::MIN_POSITIVE);
                push = flow * winds[cell];
                self.kept[cell] = if clean > 0.0 {
                    (push / clean).clamp(0.0, 1.0)
                } else {
                    1.0
                };
            }
            left += push;
        }
        for (d, (cell, share)) in dust.iter_mut().zip(shares) {
            let wind = d.course() * winds[cell];
            d.advance(wind, share, gravity, dt);
        }
        left
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Middle speed of grains that leave a circle of 10 m, fed at `rate` (kg/s) into the jet of a
    /// 7.5 t lander on the Moon 3 m over the ground.
    fn leaving_speed(rate: f64, nearly_still: f64) -> f64 {
        let jet = Jet {
            exhaust: Exhaust::STORABLE,
            exit_radius: 0.8,
            exit_mach: 5.0,
            thrust: 12_150.0,
            height: 3.0,
        };
        let mut layer = GasLayer {
            nearly_still,
            ..GasLayer::new(16, 40, 10.0)
        };
        let dt = 1.0 / 600.0;
        let each = 0.1 * rate * dt;
        let mut dust = Vec::new();
        let mut speeds = Vec::new();
        for i in 0..18_000_u32 {
            let turn = 2.399_963 * f64::from(i);
            let radius = 2.0 + 4.0 * (0.618_034 * f64::from(i)).fract();
            dust.push(Dust {
                position: DVec3::new(turn.cos(), 0.0, turn.sin()) * radius,
                velocity: DVec3::ZERO,
                grain: LightGrain {
                    diameter: 7e-5,
                    density: 3100.0,
                },
                mass: each,
                rise: 0.04,
            });
            if i % 10 == 9 {
                layer.blow(&jet, DVec3::ZERO, &mut dust, dt);
                dust.retain(|d| {
                    let inside = d.position.x.hypot(d.position.z) < 10.0;
                    if !inside {
                        speeds.push(d.velocity.length());
                    }
                    inside
                });
            }
        }
        assert!(speeds.len() > 1000, "only {} grains left", speeds.len());
        let half = speeds.len() / 2;
        *speeds.select_nth_unstable_by(half, f64::total_cmp).1
    }

    /// The least share only guards a division: a smaller one must not change the dust, as it did
    /// after one of 1 % in a landing. So much dust all but stops the gas.
    #[test]
    fn dust_speed_does_not_hang_on_the_least_share() {
        let speed = [NEARLY_STILL, 0.1 * NEARLY_STILL].map(|least| leaving_speed(4800.0, least));
        println!("the dust leaves at {speed:.3?} m/s");
        assert!((speed[0] / speed[1] - 1.0).abs() < 0.01, "{speed:?}");
    }
}
