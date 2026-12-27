//! A three-phase synchronous motor with magnets inside its rotor.

use crate::flux::{FluxMap, cross};
use molla_math::Real;
use std::f64::consts::PI;

/// Loss in the laminations at a frequency `f` and a flux linkage: `(hysteresis f + eddy f^2)`
/// times its square, W.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Iron {
    pub hysteresis: Real,
    pub eddy: Real,
}

/// Two bodies that take up heat, the windings and the iron around them, and the coolant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorHeat {
    /// Heat capacities of windings and iron, J/K.
    pub capacity: [Real; 2],
    /// Heat flow from the windings to the iron, and from the iron to the coolant, W/K.
    pub flow: [Real; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motor {
    /// Pairs of magnetic poles.
    pub pairs: usize,
    pub flux: FluxMap,
    /// Resistance of a phase at `reference`, ohm.
    pub resistance: Real,
    pub reference: Real,
    pub iron: Iron,
    /// Torque that friction and everything else that does not grow with speed takes, N m.
    pub drag: Real,
    /// Inertia of the rotor, kg m2.
    pub inertia: Real,
    pub heat: MotorHeat,
    /// Largest peak current of a phase, A, and largest speed, rad/s.
    pub most: Real,
    pub fastest: Real,
}

/// Growth of the resistance of copper with temperature, 1/K.
const COPPER: Real = 0.00393;

impl Motor {
    /// Traction motor of 60 kW from published measurements of a production car (ORNL/TM-2010/253).
    /// Magnets, resistance and size are measured; the inductances are fitted to its torque at
    /// standstill and to two points of its power curve; iron loss and drag to its efficiency at
    /// 20 N m; the heat to its times to 100 and 150 degrees C. The inertia follows from the mass and
    /// size of the rotor.
    pub fn traction_60kw() -> Self {
        Self {
            pairs: 4,
            flux: FluxMap {
                magnets: 0.12498,
                inductance: [1.527e-3, 4.177e-3],
                scale: 0.2,
                saturation: 41.06,
                cross: 99.0,
            },
            resistance: 0.077,
            reference: 294.15,
            iron: Iron {
                hysteresis: 4.35,
                eddy: 0.01818,
            },
            drag: 1.1,
            inertia: 0.0237,
            heat: MotorHeat {
                capacity: [2600.0, 4000.0],
                flow: [60.0, 16.0],
            },
            most: 250.0,
            fastest: 13500.0 * PI / 30.0,
        }
    }

    pub fn from_rpm(rpm: Real) -> Real {
        rpm * PI / 30.0
    }

    /// Resistance of a phase at this temperature, ohm.
    pub fn resistance_at(&self, temperature: Real) -> Real {
        self.resistance * (1.0 + COPPER * (temperature - self.reference))
    }

    /// Torque between the field and the currents, N m.
    pub fn torque(&self, flux: [Real; 2]) -> Real {
        1.5 * self.pairs as Real * cross(flux, self.flux.current(flux))
    }

    /// Energy of the field that the currents built up, J.
    pub fn field_energy(&self, flux: [Real; 2]) -> Real {
        1.5 * self.flux.energy(flux)
    }

    /// Torques that iron loss and drag take from the shaft at a speed, both positive forwards, N m.
    pub fn losses(&self, flux: [Real; 2], speed: Real) -> [Real; 2] {
        let turns = self.pairs as Real / (2.0 * PI);
        let frequency = turns * speed.abs();
        let square = flux[0] * flux[0] + flux[1] * flux[1];
        // Loss over speed stays finite at rest; both brakes fade in over the first rad/s.
        let iron = turns * (self.iron.hysteresis + self.iron.eddy * frequency) * square;
        let way = speed.tanh();
        [iron * way, self.drag * way]
    }

    /// Voltage that keeps a flux linkage at an electrical speed, V.
    pub fn voltage(&self, flux: [Real; 2], electrical: Real, resistance: Real) -> [Real; 2] {
        let i = self.flux.current(flux);
        [
            resistance * i[0] - electrical * flux[1],
            resistance * i[1] + electrical * flux[0],
        ]
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        self.flux.validate()?;
        let positive = [
            self.pairs as Real,
            self.resistance,
            self.reference,
            self.inertia,
            self.most,
            self.fastest,
            self.heat.capacity[0],
            self.heat.capacity[1],
        ];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("motor values must be positive");
        }
        let losses = [
            self.iron.hysteresis,
            self.iron.eddy,
            self.drag,
            self.heat.flow[0],
            self.heat.flow[1],
        ];
        if losses.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
            return Err("motor losses must not be negative");
        }
        Ok(())
    }
}

/// Finds the flux linkage that gives a torque with the least current that the voltage allows.
#[derive(Clone, Debug, PartialEq)]
pub struct Aim {
    /// Torque and flux linkage of the least current, in even steps of the current.
    best: Vec<[Real; 3]>,
}

fn hypot(v: [Real; 2]) -> Real {
    v[0].hypot(v[1])
}

/// Place of the largest value of `f` between `low` and `high`.
fn peak(mut low: Real, mut high: Real, f: impl Fn(Real) -> Real) -> Real {
    let golden = 0.5 * (5.0_f64.sqrt() - 1.0);
    let (mut a, mut b) = (high - golden * (high - low), low + golden * (high - low));
    let (mut fa, mut fb) = (f(a), f(b));
    for _ in 0..40 {
        if fa > fb {
            (high, b, fb) = (b, a, fa);
            a = high - golden * (high - low);
            fa = f(a);
        } else {
            (low, a, fa) = (a, b, fb);
            b = low + golden * (high - low);
            fb = f(b);
        }
    }
    0.5 * (low + high)
}

/// Zero of a rising `f` between `low` and `high`.
fn crossing(mut low: Real, mut high: Real, f: impl Fn(Real) -> Real) -> Real {
    for _ in 0..45 {
        let middle = 0.5 * (low + high);
        if f(middle) < 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

impl Aim {
    pub fn new(motor: &Motor) -> Self {
        const STEPS: usize = 100;
        let best = (0..=STEPS).map(|k| {
            let i = motor.most * k as Real / STEPS as Real;
            let at = |angle: Real| motor.flux.flux([-i * angle.sin(), i * angle.cos()]);
            let angle = peak(0.0, 0.5 * PI, |a| motor.torque(at(a)));
            let flux = if k == 0 {
                [motor.flux.magnets, 0.0]
            } else {
                at(angle)
            };
            [motor.torque(flux), flux[0], flux[1]]
        });
        Self {
            best: best.collect(),
        }
    }

    /// Largest torque without a limit of the voltage, N m.
    pub fn strongest(&self) -> Real {
        self.best[self.best.len() - 1][0]
    }

    fn free(&self, torque: Real) -> [Real; 2] {
        let i = (self.best.partition_point(|b| b[0] <= torque)).clamp(1, self.best.len() - 1);
        let ([t0, d0, q0], [t1, d1, q1]) = (self.best[i - 1], self.best[i]);
        let u = ((torque - t0) / (t1 - t0)).clamp(0.0, 1.0);
        [d0 + u * (d1 - d0), q0 + u * (q1 - q0)]
    }

    /// Flux linkage for a torque at a speed when a phase gets at most this peak voltage. Beyond
    /// the reach of voltage or current it is that of the largest torque possible.
    pub fn flux(
        &self,
        motor: &Motor,
        torque: Real,
        speed: Real,
        voltage: Real,
        resistance: Real,
    ) -> [Real; 2] {
        let way = torque.signum();
        let wanted = torque.abs();
        let electrical = motor.pairs as Real * speed;
        let mirror = |f: [Real; 2]| [f[0], way * f[1]];
        let needs = |f: [Real; 2]| hypot(motor.voltage(mirror(f), electrical, resistance));
        let free = self.free(wanted);
        if needs(free) <= voltage {
            return mirror(free);
        }
        let mut size = voltage / electrical.abs();
        let mut flux = free;
        // The circle of the flux shrinks until resistance and motion together fit the voltage.
        for _ in 0..6 {
            let on = |angle: Real| [size * angle.cos(), size * angle.sin()];
            let current = |angle: Real| hypot(motor.flux.current(on(angle)));
            let mut top = peak(0.0, 0.9 * PI, |a| motor.torque(on(a)));
            let least = peak(0.0, top, |a| -current(a));
            if current(top) > motor.most {
                top = crossing(least, top, |a| current(a) - motor.most);
            }
            let angle = if motor.torque(on(top)) <= wanted {
                top
            } else {
                crossing(0.0, top, |a| motor.torque(on(a)) - wanted)
            };
            flux = on(angle);
            let needed = needs(flux);
            size *= voltage / needed;
            if (needed / voltage - 1.0).abs() < 1e-6 {
                break;
            }
        }
        mirror(flux)
    }
}

/// Heats windings and iron over a step and returns the heat that went to the coolant, J.
pub(crate) fn warm(
    heat: &MotorHeat,
    temperatures: &mut [Real; 2],
    coolant: Real,
    made: [Real; 2],
    dt: Real,
) -> Real {
    let [windings, iron] = *temperatures;
    let inside = heat.flow[0] * (windings - iron) * dt;
    let out = heat.flow[1] * (iron - coolant) * dt;
    temperatures[0] += (made[0] - inside) / heat.capacity[0];
    temperatures[1] += (made[1] + inside - out) / heat.capacity[1];
    out
}
