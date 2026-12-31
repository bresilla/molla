//! Battery, inverter and motor as one engine: a pedal in, a torque out, and energy both ways.

use crate::battery::{Battery, BatteryState, Demand, Limits};
use crate::inverter::Inverter;
use crate::machine::{Core, MachineState, STEP, Supply};
use crate::motor::{Aim, Motor};
use molla_math::Real;

/// Time in which the motor makes up for a gap between capacitor and battery, s.
const REFILL: Real = 5e-3;

#[derive(Clone, Debug, PartialEq)]
pub struct ElectricDrive {
    pub battery: Battery,
    pub inverter: Inverter,
    pub motor: Motor,
    /// Time in which the flux follows its aim, s.
    pub response: Real,
    /// Speed below which braking by the motor fades out, rad/s.
    pub crawl: Real,
    aim: Aim,
}

/// Energies since the start, J. The battery keeps its own.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DriveTally {
    /// Out of the battery less into it.
    pub supplied: Real,
    pub inverter: Real,
    pub copper: Real,
    pub iron: Real,
    pub drag: Real,
    /// Work on the shaft, and work of the shaft on the motor.
    pub driven: Real,
    pub regained: Real,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DriveState {
    pub battery: BatteryState,
    /// Flux linkage in the frame of the rotor, Wb.
    pub flux: [Real; 2],
    /// Electrical angle of the rotor.
    pub angle: Real,
    /// Temperatures of windings and iron, K.
    pub warmth: [Real; 2],
    /// Voltage of the capacitor between battery and inverter, V.
    pub link: Real,
    /// Torque of the magnets and currents before the losses at the end of the last step, N m.
    pub torque: Real,
    pub tally: DriveTally,
    pub(crate) limits: Limits,
}

impl DriveState {
    fn machine(&self) -> MachineState {
        MachineState {
            flux: self.flux,
            angle: self.angle,
            warmth: self.warmth,
            coolant: self.battery.coolant,
            torque: self.torque,
            tally: self.tally,
        }
    }

    fn supply(&self) -> Supply {
        Supply {
            voltage: self.link,
            power: self.limits.power,
        }
    }
}

/// Mean shaft torque of a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriveStep {
    pub torque: Real,
    pub inertia: Real,
}

/// How a vehicle shares a braking torque between its motor and its friction brakes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BrakeSplit {
    /// Pedal for [`ElectricDrive::advance`].
    pub pedal: Real,
    /// Torque that the motor cannot give, for the friction brakes, on the motor shaft, N m.
    pub rest: Real,
}

impl ElectricDrive {
    pub fn new(battery: Battery, inverter: Inverter, motor: Motor) -> Result<Self, &'static str> {
        motor.validate()?;
        let drive = Self {
            aim: Aim::new(&motor),
            battery,
            inverter,
            motor,
            response: 2e-3,
            crawl: 20.0,
        };
        drive.validate()?;
        Ok(drive)
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        self.battery.validate()?;
        self.inverter.validate()?;
        self.motor.validate()?;
        if !(self.response > 0.0 && self.crawl > 0.0) {
            return Err("the response and the crawl speed of a drive must be positive");
        }
        Ok(())
    }

    /// Everything at rest, with this charge fraction, as warm as the coolant.
    pub fn resting(&self, fraction: Real, temperature: Real) -> DriveState {
        let battery = self.battery.resting(fraction, temperature);
        DriveState {
            limits: self.battery.limits(&battery, STEP),
            link: self.battery.voltage_at_rest(&battery),
            battery,
            flux: [self.motor.flux.magnets, 0.0],
            angle: 0.0,
            warmth: [temperature; 2],
            torque: 0.0,
            tally: DriveTally::default(),
        }
    }

    pub fn aim(&self) -> &Aim {
        &self.aim
    }

    /// Energy in chemistry, capacitor and magnetic field, J.
    pub fn stored(&self, state: &DriveState) -> Real {
        self.battery.stored(&state.battery)
            + 0.5 * self.inverter.capacitor * state.link.powi(2)
            + self.motor.field_energy(state.flux)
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

    /// Power that the capacitor needs. Once the battery is at its limit the voltage of the
    /// capacitor parts from it; the motor then gives way until they meet again.
    fn refill(&self, state: &DriveState) -> Real {
        let rest: Real = state.battery.groups.iter().sum();
        0.5 * self.inverter.capacitor * (rest * rest - state.link.powi(2)) / REFILL
    }

    /// Torque of the field at full braking and at full drive that motor, voltage, battery and
    /// temperature allow at a speed, N m. Braking works against the motion.
    pub fn range(&self, state: &DriveState, speed: Real) -> [Real; 2] {
        let refill = self.refill(state);
        self.core()
            .range(&state.machine(), state.supply(), refill, speed)
    }

    /// Shares a braking torque on the shaft, given as a positive value: as much as possible goes
    /// through the motor back into the battery, the rest to the friction brakes.
    pub fn split_braking(&self, state: &DriveState, speed: Real, wanted: Real) -> BrakeSplit {
        let refill = self.refill(state);
        self.core()
            .split_braking(&state.machine(), state.supply(), refill, speed, wanted)
    }

    /// Runs the drive over `dt` at a shaft speed. The pedal goes from -1, full braking by the
    /// motor in either direction of its motion, over 0, no torque, to 1, all the torque that motor, voltage and battery allow.
    pub fn advance(&self, state: &mut DriveState, pedal: Real, speed: Real, dt: Real) -> DriveStep {
        let parts = (dt / STEP).ceil().max(1.0);
        let h = dt / parts;
        let mut sum = 0.0;
        for _ in 0..parts as usize {
            sum += self.part(state, pedal.clamp(-1.0, 1.0), speed, h);
        }
        DriveStep {
            torque: sum / parts,
            inertia: self.motor.inertia,
        }
    }

    fn part(&self, state: &mut DriveState, pedal: Real, speed: Real, h: Real) -> Real {
        let (supply, refill) = (state.supply(), self.refill(state));
        let mut machine = state.machine();
        let step = (self.core()).turn(&mut machine, supply, refill, pedal, speed, h);
        state.flux = machine.flux;
        state.angle = machine.angle;
        state.warmth = machine.warmth;
        state.torque = machine.torque;
        state.tally = machine.tally;
        self.feed(state, step.power * h, h);
        step.torque
    }

    /// Takes energy from the capacitor. It lies across the battery, so the current of the battery
    /// is the one at which both have the same voltage at the end of the step.
    fn feed(&self, state: &mut DriveState, energy: Real, h: Real) {
        let capacitor = self.inverter.capacitor;
        let [open, r] = self.battery.terminals(&state.battery, h);
        // capacitor / 2 (v^2 - link^2) = h v i - energy, with v = open - r i.
        let a = r * (0.5 * capacitor * r + h);
        let b = open * (capacitor * r + h);
        let c = 0.5 * capacitor * (open * open - state.link.powi(2)) + energy;
        let current = 2.0 * c / (b + (b * b - 4.0 * a * c).max(0.0).sqrt());
        let step = self
            .battery
            .step(&mut state.battery, Demand::Current(current), h);
        state.limits = self.battery.limits(&state.battery, h);
        state.tally.supplied += step.power * h;
        let held = 0.5 * capacitor * state.link.powi(2) - energy + step.power * h;
        state.link = (2.0 * held.max(0.0) / capacitor).sqrt();
    }
}
