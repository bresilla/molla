//! Battery, inverter and motor as one engine: a pedal in, a torque out, and energy both ways.

use crate::battery::{Battery, BatteryState, Demand, Limits};
use crate::inverter::Inverter;
use crate::motor::{Aim, Motor, warm};
use molla_math::Real;

/// Longest internal step, s.
const STEP: Real = 1e-3;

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
    limits: Limits,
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

    /// Torque that the battery can feed or take at a speed.
    fn affordable(&self, state: &DriveState, speed: Real, wanted: Real) -> Real {
        let [into, out] = state.limits.power;
        let current = self.motor.flux.current(state.flux);
        let peak = current[0].hypot(current[1]);
        let inverter: Real = self.inverter.losses(state.link, peak).iter().sum();
        let copper = 1.5 * self.motor.resistance_at(state.warmth[0]) * peak * peak;
        // Once the battery is at its limit the voltage of the capacitor parts from it; the motor
        // then gives way until they meet again.
        let rest: Real = state.battery.groups.iter().sum();
        let refill = 0.5 * self.inverter.capacitor * (rest * rest - state.link.powi(2)) / REFILL;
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
    /// battery has to go along.
    fn allowed(&self, state: &DriveState, speed: Real, pedal: Real) -> Real {
        let fastest = self.motor.fastest;
        let mut wanted = pedal * self.aim.strongest();
        if pedal < 0.0 {
            wanted *= speed.signum() * self.fade(speed);
        }
        if wanted * speed > 0.0 {
            wanted *= ((fastest - speed.abs()) / (0.03 * fastest)).clamp(0.0, 1.0);
        }
        self.affordable(state, speed, wanted)
    }

    /// Torque of the field at full braking and at full drive that motor, voltage, battery and
    /// temperature allow at a speed, N m. Braking works against the motion.
    pub fn range(&self, state: &DriveState, speed: Real) -> [Real; 2] {
        let motor = &self.motor;
        let (reach, r) = (
            Inverter::reach(state.link),
            motor.resistance_at(state.warmth[0]),
        );
        [-1.0, 1.0].map(|pedal| {
            let wanted = self.allowed(state, speed, pedal);
            motor.torque(self.aim.flux(motor, wanted, speed, reach, r))
        })
    }

    /// Shares a braking torque on the shaft, given as a positive value: as much as possible goes
    /// through the motor back into the battery, the rest to the friction brakes.
    pub fn split_braking(&self, state: &DriveState, speed: Real, wanted: Real) -> BrakeSplit {
        let most = self.range(state, speed)[0].abs();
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
        let motor = &self.motor;
        let resistance = motor.resistance_at(state.warmth[0]);
        let wanted = self.allowed(state, speed, pedal);
        let reach = Inverter::reach(state.link);
        let target = (self.aim).flux(motor, wanted, speed, reach, resistance);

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
        let lost: Real = self.inverter.losses(state.link, square.sqrt()).iter().sum();
        self.feed(state, taken + lost * h, h);
        let t = &mut state.tally;
        t.inverter += lost * h;
        t.copper += copper;
        t.iron += iron * speed * h;
        t.drag += drag * speed * h;
        t.driven += (shaft * speed * h).max(0.0);
        t.regained -= (shaft * speed * h).min(0.0);
        let made = [copper, (iron + drag) * speed * h];
        warm(
            &motor.heat,
            &mut state.warmth,
            state.battery.coolant,
            made,
            h,
        );
        state.angle += motor.pairs as Real * speed * h;
        shaft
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
