//! Motor and inverter without a battery of their own, for lines that several machines share.

use crate::drive::{BrakeSplit, DriveTally};
use crate::inverter::Inverter;
use crate::motor::{Aim, Motor, warm};
use molla_math::Real;

/// Longest internal step, s.
pub(crate) const STEP: Real = 1e-3;

/// What the electrical side offers a machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Supply {
    /// Voltage at the inverter, V.
    pub voltage: Real,
    /// Least and most power that may be drawn, W; the least is negative or zero.
    pub power: [Real; 2],
}

/// Motor and inverter: a pedal in, a torque out, and electrical power both ways. Turned by its
/// shaft with a negative pedal it is a generator.
#[derive(Clone, Debug, PartialEq)]
pub struct Machine {
    pub inverter: Inverter,
    pub motor: Motor,
    /// Time in which the flux follows its aim, s.
    pub response: Real,
    /// Speed below which braking by the motor fades out, rad/s.
    pub crawl: Real,
    aim: Aim,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MachineState {
    /// Flux linkage in the frame of the rotor, Wb.
    pub flux: [Real; 2],
    /// Electrical angle of the rotor.
    pub angle: Real,
    /// Temperatures of windings and iron, K.
    pub warmth: [Real; 2],
    /// Temperature of the coolant, K.
    pub coolant: Real,
    /// Torque of the magnets and currents before the losses at the end of the last step, N m.
    pub torque: Real,
    pub tally: DriveTally,
}

/// Means over a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MachineStep {
    /// On the shaft, N m.
    pub torque: Real,
    /// Drawn from the line, negative when the machine feeds it, W.
    pub power: Real,
}

impl Machine {
    pub fn new(inverter: Inverter, motor: Motor) -> Result<Self, &'static str> {
        inverter.validate()?;
        motor.validate()?;
        Ok(Self {
            aim: Aim::new(&motor),
            inverter,
            motor,
            response: 2e-3,
            crawl: 20.0,
        })
    }

    pub fn resting(&self, temperature: Real) -> MachineState {
        MachineState {
            flux: [self.motor.flux.magnets, 0.0],
            angle: 0.0,
            warmth: [temperature; 2],
            coolant: temperature,
            torque: 0.0,
            tally: DriveTally::default(),
        }
    }

    fn core(&self) -> Core<'_> {
        Core {
            inverter: &self.inverter,
            motor: &self.motor,
            aim: &self.aim,
            response: self.response,
            crawl: self.crawl,
        }
    }

    /// Torque of the field at full braking and at full drive that motor and supply allow at a
    /// speed, N m. Braking works against the motion.
    pub fn range(&self, state: &MachineState, supply: Supply, speed: Real) -> [Real; 2] {
        self.core().range(state, supply, 0.0, speed)
    }

    /// Pedal for a torque that drives the shaft, N m; the losses of the iron come on top.
    pub fn pedal(&self, state: &MachineState, speed: Real, torque: Real) -> Real {
        let lost: Real = self.motor.losses(state.flux, speed).iter().sum();
        ((torque + lost) / self.aim.strongest()).clamp(0.0, 1.0)
    }

    /// Shares a braking torque on the shaft, given as a positive value, between the machine and
    /// other brakes.
    pub fn split_braking(
        &self,
        state: &MachineState,
        supply: Supply,
        speed: Real,
        wanted: Real,
    ) -> BrakeSplit {
        self.core().split_braking(state, supply, 0.0, speed, wanted)
    }

    /// Runs the machine over `dt` at a shaft speed with a pedal from -1, full braking, to 1.
    pub fn advance(
        &self,
        state: &mut MachineState,
        supply: Supply,
        pedal: Real,
        speed: Real,
        dt: Real,
    ) -> MachineStep {
        let parts = (dt / STEP).ceil().max(1.0);
        let h = dt / parts;
        let (mut torque, mut energy) = (0.0, 0.0);
        for _ in 0..parts as usize {
            let pedal = pedal.clamp(-1.0, 1.0);
            let part = self.core().turn(state, supply, 0.0, pedal, speed, h);
            torque += part.torque / parts;
            energy += part.power * h;
        }
        state.tally.supplied += energy;
        MachineStep {
            torque,
            power: energy / dt,
        }
    }
}

/// The parts that a [`Machine`] and an electric drive have in common.
pub(crate) struct Core<'a> {
    pub inverter: &'a Inverter,
    pub motor: &'a Motor,
    pub aim: &'a Aim,
    pub response: Real,
    pub crawl: Real,
}

impl Core<'_> {
    /// Torque that the supply can feed or take at a speed. `refill` is power that the capacitor
    /// at the inverter needs.
    fn affordable(
        &self,
        state: &MachineState,
        supply: Supply,
        refill: Real,
        speed: Real,
        wanted: Real,
    ) -> Real {
        let [into, out] = supply.power;
        let current = self.motor.flux.current(state.flux);
        let peak = current[0].hypot(current[1]);
        let inverter: Real = self.inverter.losses(supply.voltage, peak).iter().sum();
        let copper = 1.5 * self.motor.resistance_at(state.warmth[0]) * peak * peak;
        let lost = inverter + copper + refill;
        let turn = speed.abs().max(1.0);
        // A reserve of two percent keeps the capacitor from having to help out for long.
        let most = ((0.98 * out - lost) / turn).max(0.0);
        let least = ((0.98 * into - lost) / turn).min(0.0);
        // The iron helps to brake, so its loss never reaches the battery.
        wanted.clamp(least, most)
    }

    /// Share of the braking torque that is left near standstill.
    fn fade(&self, speed: Real) -> Real {
        (speed.abs() / self.crawl).min(1.0)
    }

    /// Torque of the field that is asked of the motor for a pedal: braking works against the
    /// motion and fades out near standstill, driving fades out at the highest speed, and the
    /// supply has to go along.
    fn allowed(
        &self,
        state: &MachineState,
        supply: Supply,
        refill: Real,
        speed: Real,
        pedal: Real,
    ) -> Real {
        let fastest = self.motor.fastest;
        let mut wanted = pedal * self.aim.strongest();
        if pedal < 0.0 {
            wanted *= speed.signum() * self.fade(speed);
        }
        if wanted * speed > 0.0 {
            wanted *= ((fastest - speed.abs()) / (0.03 * fastest)).clamp(0.0, 1.0);
        }
        self.affordable(state, supply, refill, speed, wanted)
    }

    pub fn range(
        &self,
        state: &MachineState,
        supply: Supply,
        refill: Real,
        speed: Real,
    ) -> [Real; 2] {
        let motor = self.motor;
        let reach = Inverter::reach(supply.voltage);
        let r = motor.resistance_at(state.warmth[0]);
        [-1.0, 1.0].map(|pedal| {
            let wanted = self.allowed(state, supply, refill, speed, pedal);
            motor.torque(self.aim.flux(motor, wanted, speed, reach, r))
        })
    }

    pub fn split_braking(
        &self,
        state: &MachineState,
        supply: Supply,
        refill: Real,
        speed: Real,
        wanted: Real,
    ) -> BrakeSplit {
        let most = self.range(state, supply, refill, speed)[0].abs();
        let lost: Real = self.motor.losses(state.flux, speed).iter().sum();
        let field = (wanted - lost.abs()).max(0.0);
        let given = field.min(most);
        let full = self.aim.strongest() * self.fade(speed);
        BrakeSplit {
            pedal: if full > 0.0 {
                -(given / full).min(1.0)
            } else {
                0.0
            },
            rest: field - given,
        }
    }

    /// One internal step: turns the machine and books its losses.
    pub fn turn(
        &self,
        state: &mut MachineState,
        supply: Supply,
        refill: Real,
        pedal: Real,
        speed: Real,
        h: Real,
    ) -> MachineStep {
        let motor = self.motor;
        let resistance = motor.resistance_at(state.warmth[0]);
        let wanted = self.allowed(state, supply, refill, speed, pedal);
        let reach = Inverter::reach(supply.voltage);
        let target = self.aim.flux(motor, wanted, speed, reach, resistance);

        // The flux nears its aim along an exponential; loss and torque are integrated along it.
        let start = state.flux;
        let at = |t: Real| {
            let left = (-t / self.response).exp();
            [0, 1].map(|i| target[i] + left * (start[i] - target[i]))
        };
        let (mut square, mut torque) = (0.0, 0.0);
        for (t, weight) in [(0.0, 1.0 / 6.0), (0.5 * h, 4.0 / 6.0), (h, 1.0 / 6.0)] {
            let flux = at(t);
            let current = motor.flux.current(flux);
            square += weight * (current[0].powi(2) + current[1].powi(2));
            torque += weight * motor.torque(flux);
        }
        state.flux = at(h);
        state.torque = motor.torque(state.flux);
        let field = motor.field_energy(state.flux) - motor.field_energy(start);
        let copper = 1.5 * resistance * square * h;
        let [iron, drag] = motor.losses(at(0.5 * h), speed);
        let shaft = torque - iron - drag;

        let taken = torque * speed * h + copper + field;
        let lost: Real = (self.inverter.losses(supply.voltage, square.sqrt()))
            .iter()
            .sum();
        let t = &mut state.tally;
        t.inverter += lost * h;
        t.copper += copper;
        t.iron += iron * speed * h;
        t.drag += drag * speed * h;
        t.driven += (shaft * speed * h).max(0.0);
        t.regained -= (shaft * speed * h).min(0.0);
        let made = [copper, (iron + drag) * speed * h];
        warm(&motor.heat, &mut state.warmth, state.coolant, made, h);
        state.angle += motor.pairs as Real * speed * h;
        MachineStep {
            torque: shaft,
            power: taken / h + lost,
        }
    }
}
