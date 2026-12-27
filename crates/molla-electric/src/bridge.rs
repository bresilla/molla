//! The motor behind switches that are fully on or off: every pulse of the voltage and the
//! ripple it leaves in the currents.

use crate::flux::cross;
use crate::inverter::{Inverter, duties, to_phases, turned};
use crate::motor::Motor;
use molla_math::Real;

/// Longest step of the integration, s.
const STEP: Real = 1e-5;

/// Energies since the start, J. `supplied = copper + shaft + inverter + change of the field`,
/// where the shaft work is that of the field, ahead of iron loss and drag.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BridgeTally {
    pub supplied: Real,
    pub copper: Real,
    pub shaft: Real,
    /// Lost by conducting and by switching.
    pub conducting: Real,
    pub switching: Real,
}

/// Motor and switches in the middle of a switching cycle.
#[derive(Clone, Debug, PartialEq)]
pub struct Bridge {
    /// Flux linkage in the frame of the stator, Wb.
    pub flux: [Real; 2],
    /// Electrical angle of the magnets.
    pub angle: Real,
    /// Which phases are on the positive side.
    pub legs: [bool; 3],
    /// Share of the running switching cycle that is over, and the duties of its phases.
    clock: Real,
    shares: [Real; 3],
    pub tally: BridgeTally,
}

/// What a step of constant switches did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    /// Length, s.
    pub time: Real,
    /// Currents of the phases at its end, A.
    pub currents: [Real; 3],
    /// Mean torque of the field, N m.
    pub torque: Real,
}

/// Rates of the flux and of the energies of copper, supply and shaft.
type Rates = [Real; 5];

impl Bridge {
    /// Rotor at an electrical angle with this flux linkage in its own frame.
    pub fn at(flux: [Real; 2], angle: Real) -> Self {
        Self {
            flux: turned(flux, angle),
            angle,
            legs: [false; 3],
            clock: 0.0,
            shares: [0.5; 3],
            tally: BridgeTally::default(),
        }
    }

    /// Flux linkage in the frame of the rotor, Wb.
    pub fn rotor_flux(&self) -> [Real; 2] {
        turned(self.flux, -self.angle)
    }

    /// Currents of the three phases, A.
    pub fn currents(&self, motor: &Motor) -> [Real; 3] {
        to_phases(turned(motor.flux.current(self.rotor_flux()), self.angle))
    }

    /// Voltage that the switches put on the motor, V.
    pub fn voltage(&self, supply: Real) -> [Real; 2] {
        crate::inverter::from_phases(self.legs.map(|on| if on { supply } else { 0.0 }))
    }

    fn rates(
        motor: &Motor,
        flux: [Real; 2],
        angle: Real,
        voltage: [Real; 2],
        resistance: Real,
        speed: Real,
    ) -> Rates {
        let i = turned(motor.flux.current(turned(flux, -angle)), angle);
        [
            voltage[0] - resistance * i[0],
            voltage[1] - resistance * i[1],
            1.5 * resistance * (i[0] * i[0] + i[1] * i[1]),
            1.5 * (voltage[0] * i[0] + voltage[1] * i[1]),
            1.5 * motor.pairs as Real * speed * cross(flux, i),
        ]
    }

    /// Runs over `dt` at a shaft speed. At the start of each switching cycle the pulses are set
    /// so that the flux nears `aim`, given in the frame of the rotor, by the share `follow`.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        motor: &Motor,
        inverter: &Inverter,
        supply: Real,
        aim: [Real; 2],
        follow: Real,
        resistance: Real,
        speed: Real,
        dt: Real,
        mut see: impl FnMut(&Self, Pulse),
    ) {
        let electrical = motor.pairs as Real * speed;
        let cycle = 1.0 / inverter.carrier;
        let mut left = dt;
        while left > 1e-12 {
            if self.clock <= 0.0 {
                self.plan(motor, supply, aim, follow, resistance, electrical, cycle);
            }
            // Each phase is high in the middle of the cycle, for its share.
            let legs = self.shares.map(|d| (self.clock - 0.5).abs() < 0.5 * d);
            self.switch(motor, inverter, supply, legs);
            let edges = self
                .shares
                .iter()
                .flat_map(|d| [0.5 - 0.5 * d, 0.5 + 0.5 * d]);
            let next = edges
                .filter(|e| *e > self.clock + 1e-9)
                .fold(1.0, Real::min);
            let whole = (next - self.clock) * cycle;
            let h = whole.min(left).min(STEP);
            self.push(motor, inverter, supply, resistance, speed, h, &mut see);
            left -= h;
            self.clock = if h == whole {
                next + 1e-12
            } else {
                self.clock + h / cycle
            };
            if self.clock >= 1.0 {
                self.clock = 0.0;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        &mut self,
        motor: &Motor,
        supply: Real,
        aim: [Real; 2],
        follow: Real,
        resistance: Real,
        electrical: Real,
        cycle: Real,
    ) {
        let now = self.rotor_flux();
        let goal = [0, 1].map(|i| now[i] + follow * (aim[i] - now[i]));
        let end = turned(goal, self.angle + electrical * cycle);
        let i = turned(
            motor.flux.current(now),
            self.angle + 0.5 * electrical * cycle,
        );
        let mut wanted = [0, 1].map(|k| resistance * i[k] + (end[k] - self.flux[k]) / cycle);
        let size = wanted[0].hypot(wanted[1]);
        let share = (Inverter::reach(supply) / size.max(1e-9)).min(1.0);
        wanted = wanted.map(|v| share * v);
        self.shares = duties(wanted, supply);
    }

    fn switch(&mut self, motor: &Motor, inverter: &Inverter, supply: Real, legs: [bool; 3]) {
        if legs == self.legs {
            return;
        }
        let currents = self.currents(motor);
        for k in 0..3 {
            if legs[k] != self.legs[k] {
                let energy = 0.5 * inverter.switching * supply * currents[k].abs();
                self.tally.switching += energy;
                self.tally.supplied += energy;
            }
        }
        self.legs = legs;
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        motor: &Motor,
        inverter: &Inverter,
        supply: Real,
        resistance: Real,
        speed: Real,
        h: Real,
        see: &mut impl FnMut(&Self, Pulse),
    ) {
        let electrical = motor.pairs as Real * speed;
        let voltage = self.voltage(supply);
        let start = self.flux;
        let rates = |k: &Rates, t: Real| {
            let flux = [start[0] + t * k[0], start[1] + t * k[1]];
            let angle = self.angle + electrical * t;
            Self::rates(motor, flux, angle, voltage, resistance, speed)
        };
        let k1 = rates(&[0.0; 5], 0.0);
        let k2 = rates(&k1, 0.5 * h);
        let k3 = rates(&k2, 0.5 * h);
        let k4 = rates(&k3, h);
        let mean: Vec<Real> = (0..5)
            .map(|i| (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0)
            .collect();
        self.flux = [start[0] + h * mean[0], start[1] + h * mean[1]];
        self.angle += electrical * h;
        let currents = self.currents(motor);
        let drop: Real = currents
            .iter()
            .map(|i| inverter.threshold * i.abs() + inverter.resistance * i * i)
            .sum();
        let t = &mut self.tally;
        t.copper += h * mean[2];
        t.shaft += h * mean[4];
        t.conducting += h * drop;
        t.supplied += h * (mean[3] + drop);
        let torque = if speed == 0.0 {
            motor.torque(self.rotor_flux())
        } else {
            mean[4] / speed
        };
        let pulse = Pulse {
            time: h,
            currents,
            torque,
        };
        see(self, pulse);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motor::Aim;

    const SUPPLY: Real = 600.0;

    /// Runs a motor steadily and returns the bridge, the torque of the aim, the mean torque and
    /// the largest ripple of a phase current.
    fn steady(torque: Real, rpm: Real, seconds: Real) -> (Bridge, Motor, [Real; 3]) {
        let (motor, inverter) = (Motor::traction_60kw(), Inverter::traction_60kw());
        let r = motor.resistance_at(350.0);
        let speed = Motor::from_rpm(rpm);
        let aim = Aim::new(&motor).flux(&motor, torque, speed, 0.95 * Inverter::reach(SUPPLY), r);
        let mut bridge = Bridge::at(aim, 0.3);
        let (mut sum, mut ripple) = (0.0, 0.0_f64);
        let field = motor.field_energy(aim);
        bridge.advance(
            &motor,
            &inverter,
            SUPPLY,
            aim,
            1.0,
            r,
            speed,
            seconds,
            |b, p| {
                sum += p.torque * p.time;
                let ideal = to_phases(turned(motor.flux.current(aim), b.angle));
                ripple = ripple.max((p.currents[0] - ideal[0]).abs());
            },
        );
        let t = bridge.tally;
        let kept = motor.field_energy(bridge.rotor_flux()) - field;
        let gap = t.supplied - t.copper - t.shaft - t.conducting - t.switching - kept;
        assert!(
            gap.abs() < 1e-6 * t.supplied.abs(),
            "{gap} of {}",
            t.supplied
        );
        (bridge, motor, [motor.torque(aim), sum / seconds, ripple])
    }

    #[test]
    fn pulses_give_the_torque_and_close_the_books() {
        for (torque, rpm) in [
            (60.0, 1200.0),
            (150.0, 2500.0),
            (40.0, 6000.0),
            (-50.0, 3000.0),
        ] {
            let (_, _, [want, mean, ripple]) = steady(torque, rpm, 0.05);
            println!("{torque} N m, {rpm} rpm: mean {mean:.2} of {want:.2}, ripple {ripple:.1} A");
            assert!((mean - want).abs() < 0.02 * want.abs());
            assert!(ripple > 1.0 && ripple < 40.0);
        }
    }

    #[test]
    fn pulses_lose_as_much_as_the_averaged_inverter() {
        // Whole turns of the currents: 1500 rpm are 100 of them a second.
        let (bridge, motor, _) = steady(80.0, 1500.0, 0.1);
        let i = motor.flux.current(bridge.rotor_flux());
        let [conducting, switching, _] = Inverter::traction_60kw().losses(SUPPLY, i[0].hypot(i[1]));
        let t = bridge.tally;
        println!(
            "conducting {:.1} W, averaged {conducting:.1}; switching {:.1} W, averaged {switching:.1}",
            10.0 * t.conducting,
            10.0 * t.switching
        );
        assert!((10.0 * t.conducting / conducting - 1.0).abs() < 0.03);
        assert!((10.0 * t.switching / switching - 1.0).abs() < 0.03);
    }

    #[test]
    fn the_ripple_follows_from_voltage_and_inductance() {
        // At rest with half of the supply on phase A, the flux swings by the voltage left over.
        let (motor, inverter) = (Motor::traction_60kw(), Inverter::traction_60kw());
        let mut bridge = Bridge::at([motor.flux.magnets, 0.0], 0.0);
        bridge.shares = [0.75, 0.25, 0.25];
        bridge.clock = 1e-9;
        let cycle = 1.0 / inverter.carrier;
        let aim = [motor.flux.magnets, 0.0];
        bridge.advance(
            &motor,
            &inverter,
            SUPPLY,
            aim,
            1.0,
            1e-9,
            0.0,
            0.375 * cycle,
            |_, _| {},
        );
        // The pulses lie in the middle of the cycle: half of the way is done when B and C join in.
        let half = 1.0 / 6.0 * SUPPLY * cycle;
        let gained = bridge.flux[0] - motor.flux.magnets;
        assert!((gained / half - 1.0).abs() < 1e-6, "{gained} {half}");
        bridge.advance(
            &motor,
            &inverter,
            SUPPLY,
            aim,
            1.0,
            1e-9,
            0.0,
            0.624 * cycle,
            |_, _| {},
        );
        // Phase A is alone on the positive side for half of the cycle: two thirds of the supply.
        let want = 2.0 / 3.0 * SUPPLY * 0.5 * cycle;
        let gained = bridge.flux[0] - motor.flux.magnets;
        assert!((gained / want - 1.0).abs() < 1e-6, "{gained} {want}");
    }
}
