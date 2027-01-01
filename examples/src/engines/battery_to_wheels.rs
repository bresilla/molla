use super::cutaway::Frame;
use super::fuel_to_wheels::{self as petrol, draw_frame, draw_road, draw_spokes, mf_tyre};
use super::motor_cut::{self, Shown, two_way};
use crate::harness::car::{self, Machine, MachineSpec};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::vehicles::car_slalom::car_spec;
use molla_electric::gap::{Gap, Winding};
use molla_electric::inverter::{to_phases, turned};
use molla_electric::{Battery, Cell, DriveState, ElectricDrive, Inverter, Motor};
use molla_solvers::vehicle::{BRAKE_SLIP_SPEED, Powertrain, VehicleInput};
use molla_vehicle::{
    Clutch, Coupling, DiffNode, Differential, Driveline, EngineRun, Gear, Gearbox,
};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "battery_to_wheels",
    about: "An electric car drives off and then brakes with its motor, which charges the battery.",
    look_for: "in the floor lie 2240 cells, each simulated with its own charge and warmth; they turn orange when they give current and green when they take it, and the stripes in the cables run with the power, towards the motor when driving and back when braking. The motor has no clutch and no gears to change: it pulls from standstill, and to brake it runs as a generator. Beside it the power now at battery, motor and wheels, and below where the energy of the cells went: what comes back when braking is what the car had in its motion, less the losses. Simulated: cells, currents, losses, tyres and car. Cell and motor follow published measurements of real ones; the air drag is a published formula; the efficiency of the gears, 97 %, is assumed. The stripes and the frame are only drawn. The whole film runs at real speed.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 5.7, YAW, PITCH)),
    seconds: 21.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const YAW: f64 = 2.35;
const PITCH: f64 = 0.62;
/// Aim of the camera along the car and above the ground, and its distance, m: at the motor
/// first, then the whole car.
const CLOSE: [f64; 3] = [-0.75, 0.42, 3.0];
const WIDE: [f64; 3] = [0.05, 0.45, 5.6];
/// Longest step of the bodies, s.
const STEP: f64 = 1.0 / 480.0;
/// Cruising speed, m/s, and the times at which the car drives off and brakes, s.
const CRUISE: f64 = 20.0;
const OFF: f64 = 0.8;
const BRAKE: f64 = 11.0;
/// Braking torque that the driver asks for, on the shaft of the motor, N m.
const BRAKING: f64 = 140.0;
/// Cells one after the other and side by side.
const SERIES: usize = 160;
const PARALLEL: usize = 14;
const RATIO: f64 = 8.0;
const GEARS: f64 = 0.97;
const CHARGE: f64 = 0.8;
const WARMTH: f64 = 298.15;
/// Current of a cell at full colour, A.
const FULL: f64 = 5.0;

const STATIONS: [(&str, Color32); 3] = [
    ("battery", palette::AMBER),
    ("motor shaft", palette::LIME),
    ("wheels", palette::TEAL),
];
const SHARES: [(&str, Color32); 10] = [
    ("back into the cells", palette::LIME),
    ("heat in the cells", palette::AMBER),
    ("inverter", palette::VIOLET),
    ("motor", palette::CORAL),
    ("gears", palette::BRICK),
    ("tyres", palette::GRAPHITE),
    ("brakes of the wheels", palette::ROSE),
    ("air drag", palette::STEEL),
    ("spinning parts", palette::TEAL),
    ("motion of the car", palette::SKY),
];

/// Energy since the start, J.
#[derive(Clone, Copy, Default)]
struct Passed {
    /// Out of the chemistry of the cells and back into it.
    out: f64,
    back: f64,
    wheels: f64,
    road: f64,
    brakes: f64,
    air: f64,
}

struct BatteryToWheels {
    world: RigidWorld,
    car: Machine,
    gap: Gap,
    time: f64,
    passed: Passed,
    /// Energy of the spinning parts, and in capacitor and field, at the start.
    spinning: f64,
    stored: f64,
    begun: f64,
    /// Mean power at the stations, W.
    power: [f64; 3],
    /// How far the stripes in the cables have run, m.
    flowed: f64,
    top: f64,
    regained: f64,
    /// Shares, energy out of the cells, energy at the wheels and motion of the car when it starts
    /// to brake.
    braked: Option<([f64; 10], f64, f64, f64)>,
    /// Largest gap between the shares and the energy from the cells, J.
    gap_seen: f64,
    slip: f64,
}

fn spec() -> MachineSpec {
    MachineSpec {
        chassis_mass: 1450.0,
        com_ahead: 1.3,
        ..car_spec(mf_tyre)
    }
}

fn driveline() -> Result<Driveline> {
    let battery = Battery::new(Cell::energy_21700(), SERIES, PARALLEL).scattered(0.005, 0.02, 11);
    let drive = ElectricDrive::new(battery, Inverter::traction_60kw(), Motor::traction_60kw())?;
    Ok(Driveline {
        engine: drive.into(),
        // The shaft is always joined: the coupling grips at every speed.
        coupling: Coupling::Clutch(Clutch {
            stiffness: 150.0,
            capacity: 1000.0,
            engage: [-2.0e4, -1.9e4],
        }),
        gearbox: Gearbox {
            forward: vec![RATIO],
            reverse: RATIO,
            final_drive: 1.0,
            efficiency: GEARS,
            shift_up: 1e4,
            shift_down: 1.0,
            shift_time: 1.0,
        },
        diff: DiffNode::axle(Differential::Open, 2, 3),
        pto: None,
    })
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(700.0, 0.0, 100.0), 1.0, None)?;
    let mut car = car::build(&mut world, spec(), Vec3::new(-200.0, 0.0, 0.0))?;
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(driveline()?, Gear::Forward(1), false)?;
    car.settle(&mut world, 1.0)?;
    let motor = Motor::traction_60kw();
    let mut scene = BatteryToWheels {
        world,
        car,
        gap: Gap::new(&motor, Winding::traction_60kw()),
        time: 0.0,
        passed: Passed::default(),
        spinning: 0.0,
        stored: 0.0,
        begun: 0.0,
        power: [0.0; 3],
        flowed: 0.0,
        top: 0.0,
        regained: 0.0,
        braked: None,
        gap_seen: 0.0,
        slip: 0.0,
    };
    if let Some(p) = &mut scene.car.vehicle.powertrain {
        p.state.engine_speed = 0.0;
        if let Some(drive) = p.driveline.engine.electric() {
            p.state.engine = EngineRun::Electric(Box::new(drive.resting(CHARGE, WARMTH)));
        }
    }
    scene.spinning = scene.spin_energy();
    scene.stored = scene.buffered()?;
    scene.begun = scene.motion();
    Ok(Box::new(scene))
}

/// Sum of the values and each of them as whole numbers that add up: the largest remainders are
/// rounded up.
pub fn whole_parts<const N: usize>(values: [f64; N]) -> (i64, [i64; N]) {
    let sum = values.iter().sum::<f64>().round() as i64;
    let mut parts = values.map(|v| v.floor() as i64);
    let mut order: Vec<usize> = (0..N).collect();
    order.sort_by(|a, b| {
        let rest = |i: usize| values[i] - values[i].floor();
        rest(*b).total_cmp(&rest(*a))
    });
    let missing = (sum - parts.iter().sum::<i64>()).max(0) as usize;
    for i in order.into_iter().take(missing) {
        parts[i] += 1;
    }
    (sum, parts)
}

impl BatteryToWheels {
    fn train(&self) -> Result<&Powertrain> {
        let train = self.car.vehicle.powertrain.as_ref();
        Ok(train.ok_or("the car has no motor")?)
    }

    fn drive(&self) -> Result<(&ElectricDrive, &DriveState)> {
        let train = self.train()?;
        let drive = train.driveline.engine.electric();
        let both = drive.zip(train.state.engine.electric());
        Ok(both.ok_or("the engine is not electric")?)
    }

    fn motor_speed(&self) -> f64 {
        self.train().map_or(0.0, |t| t.state.engine_speed)
    }

    /// Energy in the capacitor and the field of the motor, J.
    fn buffered(&self) -> Result<f64> {
        let (drive, state) = self.drive()?;
        Ok(drive.stored(state) - drive.battery.stored(&state.battery))
    }

    /// Speeds of the wheels about their axles.
    fn spins(&self) -> [f64; 4] {
        let own = |i: usize| {
            let body = self.car.vehicle.wheels[i].body;
            let scene = &self.world.scene;
            let axle = scene.body_pose(body).map(|p| p.rotation * -Vec3::Z);
            let twist = scene.body_velocity(body).map(|v| v.angular);
            let frame = self.car.velocity(&self.world).angular;
            axle.ok()
                .zip(twist.ok())
                .map_or(f64::NAN, |(a, w)| (w - frame).dot(a))
        };
        [0, 1, 2, 3].map(own)
    }

    /// Kinetic energy of the rotor and of the wheels about their axles.
    fn spin_energy(&self) -> f64 {
        let wheels = self.car.vehicle.wheels.iter().map(|w| {
            let twist = self.world.scene.body_velocity(w.body);
            twist.map_or(f64::NAN, |v| v.angular.length_squared())
        });
        let rotor = self.drive().map_or(0.0, |(d, _)| d.motor.inertia);
        let rotor = rotor * self.motor_speed().powi(2);
        0.5 * (self.car.spec.wheel_inertia * wheels.sum::<f64>() + rotor)
    }

    fn motion(&self) -> f64 {
        let v = self.car.velocity(&self.world).linear.length();
        0.5 * self.car.spec.total_mass() * v * v
    }

    fn speed(&self) -> f64 {
        let v = self.car.velocity(&self.world).linear;
        v.dot(self.car.heading(&self.world))
    }

    /// Where the energy of the cells went, in the order of [`SHARES`], J.
    fn shares(&self) -> Result<[f64; 10]> {
        let (_, state) = self.drive()?;
        let (t, p) = (state.tally, self.passed);
        let spinning = self.spin_energy() - self.spinning;
        let rotor = 0.5 * self.drive()?.0.motor.inertia * self.motor_speed().powi(2);
        let wheels = spinning - rotor;
        Ok([
            p.back,
            state.battery.tally.heat,
            t.inverter + self.buffered()? - self.stored,
            t.copper + t.iron + t.drag,
            t.driven - t.regained - rotor - p.wheels,
            p.wheels - p.road - wheels - p.brakes,
            p.brakes,
            p.air,
            spinning,
            self.motion() - self.begun,
        ])
    }

    /// Pedal of the driver from -1 to 1, and the pressure on the brakes of the wheels.
    fn driver(&self) -> [f64; 2] {
        let v = self.speed();
        if self.time < OFF {
            return [0.0, 0.0];
        }
        if self.time < BRAKE {
            let press = ((self.time - OFF) / 1.5).min(1.0);
            let hold = 0.06 + 0.5 * (CRUISE - v);
            return [press.min(hold).max(-0.1), 0.0];
        }
        let wanted = BRAKING * ((self.time - BRAKE) / 0.8).min(1.0);
        // The motor takes what it can; near standstill the brakes of the wheels take over.
        self.drive().map_or([0.0; 2], |(drive, state)| {
            let split = drive.split_braking(state, self.motor_speed(), wanted);
            let wheel = split.rest * RATIO / (4.0 * self.car.spec.brake_torque);
            [split.pedal, wheel.min(1.0)]
        })
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let area = Area(250, 50, 632, 176);
        let axes = Axes {
            x: (-60.0, 80.0),
            y: (0.0, 1.0),
            x_ticks: &[-40.0, -20.0, 0.0, 20.0, 40.0, 60.0],
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        for (i, ((name, colour), power)) in STATIONS.into_iter().zip(self.power).enumerate() {
            let y = area.1 + 12 + 54 * i;
            let to = |kw: f64| map(kw.clamp(-60.0, 80.0), 0.0).0 as usize;
            let kw = 1e-3 * power;
            let (start, end) = (to(kw.min(0.0)), to(kw.max(0.0)));
            sheet.fill(Area(start, y, end - start, 40), colour);
            sheet.text(24, y + 10, name, tone::INK);
            let at = (end + 12).min(area.0 + area.2 - 90);
            sheet.text(at, y + 10, format!("{:.0} kW", kw.round() + 0.0), tone::INK);
        }
        sheet.text(24, 18, "power now, kW; below zero it flows back", tone::INK);
        sheet.text(
            24,
            258,
            "cells: orange when they give, green when they take",
            tone::INK,
        );

        let shares = self.shares().unwrap_or([f64::NAN; 10]).map(|e| 1e-3 * e);
        let (out, whole) = whole_parts(shares);
        let top = 340;
        sheet.text(
            24,
            top - 40,
            format!("the cells gave {out} kJ; of it went, kJ"),
            tone::INK,
        );
        let area = Area(250, top, 632, 556);
        let axes = Axes {
            x: (0.0, 460.0),
            y: (0.0, 1.0),
            x_ticks: &[0.0, 100.0, 200.0, 300.0, 400.0],
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        for (i, ((name, colour), energy)) in SHARES.into_iter().zip(shares).enumerate() {
            let y = area.1 + 8 + 55 * i;
            let end = map(energy.clamp(0.0, 460.0), 0.0).0 as usize;
            sheet.fill(Area(area.0, y, end.saturating_sub(area.0), 44), colour);
            sheet.text(24, y + 12, name, tone::INK);
            let at = (end + 12).min(area.0 + area.2 - 90);
            sheet.text(at, y + 12, whole[i].to_string(), tone::INK);
        }
        sheet.into_panel("From the battery to the road and back")
    }

    /// Cable with stripes that run along it as the power does.
    fn cable(&self, canvas: &mut Canvas, corners: &[Vec3], radius: f64, colour: Color32) {
        const EACH: f64 = 0.16;
        let mut start = 0.0;
        for w in corners.windows(2) {
            let long = (w[1] - w[0]).length();
            let along = (w[1] - w[0]) / long;
            canvas.rod(w[0], w[1], radius, 12, colour);
            canvas.ball(w[1], radius, colour);
            let first = ((start - self.flowed) / EACH).ceil() as i64;
            let last = ((start + long - self.flowed) / EACH).floor() as i64;
            for k in first..=last {
                let at = EACH * k as f64 + self.flowed - start;
                let (a, b) = ((at - 0.03).max(0.0), (at + 0.03).min(long));
                if b > a {
                    let ends = [a, b].map(|d| w[0] + along * d);
                    canvas.rod(ends[0], ends[1], 1.25 * radius, 12, palette::IVORY);
                }
            }
            start += long;
        }
    }

    /// Every cell of the battery, in the colour of its current.
    fn draw_cells(&self, canvas: &mut Canvas, pose: &Transform, state: &DriveState) {
        const ROWS: usize = 32;
        const PITCH: f64 = 0.0238;
        let count = SERIES * PARALLEL;
        let columns = count / ROWS;
        let base = Vec3::new(-0.80, 0.205 - 0.5, -0.5 * PITCH * (ROWS as f64 - 1.0));
        let up = pose.rotation * Vec3::Y * 0.07;
        let rim: Vec<Vec3> = (0..6)
            .map(|k| {
                let (s, c) = (TAU * k as f64 / 6.0).sin_cos();
                pose.rotation * Vec3::new(0.0108 * c, 0.0, 0.0108 * s)
            })
            .collect();
        for (i, current) in state.battery.currents.iter().enumerate() {
            let (column, row) = (i / ROWS, i % ROWS);
            debug_assert!(column < columns);
            let shift = 0.5 * PITCH * (column % 2) as f64;
            let foot = base + Vec3::new(PITCH * column as f64, 0.0, PITCH * row as f64 + shift);
            let foot = pose.position + pose.rotation * foot;
            let colour = two_way(current / FULL, [palette::LIME, palette::AMBER]);
            for k in 0..6 {
                let (a, b) = (rim[k], rim[(k + 1) % 6]);
                let side = palette::mix(colour, palette::STEEL, 0.4);
                canvas.quad(
                    [foot + a, foot + b, foot + b + up, foot + a + up],
                    foot + up * 0.5,
                    side,
                );
                let top = foot + up;
                canvas.smooth([top, top + a, top + b], [up; 3], colour);
            }
        }
    }

    fn draw_power(&self, canvas: &mut Canvas, pose: &Transform) -> Result<()> {
        let (drive, state) = self.drive()?;
        let at = |x: f64, y: f64, z: f64| pose.position + pose.rotation * Vec3::new(x, y - 0.5, z);
        let block = |canvas: &mut Canvas, middle: [f64; 3], half: [f64; 3], colour| {
            let [x, y, z] = middle;
            let half = Vec3::new(half[0], half[1], half[2]);
            canvas.cuboid(Transform::new(at(x, y, z), pose.rotation), half, colour);
        };
        // Tray of the battery.
        block(
            canvas,
            [0.03, 0.195, 0.0],
            [0.87, 0.008, 0.42],
            palette::GRAPHITE,
        );
        for side in [-1.0, 1.0] {
            block(
                canvas,
                [0.03, 0.24, 0.42 * side],
                [0.87, 0.045, 0.012],
                palette::GRAPHITE,
            );
        }
        for x in [-0.84, 0.90] {
            block(
                canvas,
                [x, 0.24, 0.0],
                [0.012, 0.045, 0.42],
                palette::GRAPHITE,
            );
        }
        self.draw_cells(canvas, pose, state);

        const AXLE: f64 = 0.31;
        const REAR: f64 = -1.3;
        const HIGH: f64 = 0.56;
        const MOTOR: f64 = -0.98;
        const FACE: f64 = -0.16;
        let scale = 1.35;
        let frame = Frame {
            origin: at(MOTOR, HIGH, FACE),
            across: pose.rotation * -Vec3::X,
            up: pose.rotation * Vec3::Y,
            front: pose.rotation * -Vec3::Z,
            scale,
        };
        let current = to_phases(turned(drive.motor.flux.current(state.flux), state.angle));
        let field = self.gap.field(state.flux, state.angle);
        let shown = Shown {
            turned: state.angle / drive.motor.pairs as f64,
            currents: current.map(|i| i / 150.0),
            pulled: (state.angle + state.flux[1].atan2(state.flux[0])) / drive.motor.pairs as f64,
            field: &field,
            housing: palette::CORAL,
        };
        motor_cut::motor(canvas, &frame, &self.gap.winding, drive.motor.pairs, &shown);

        // Gears in a closed box between motor and axle.
        block(
            canvas,
            [-1.14, 0.44, 0.10],
            [0.27, 0.19, 0.05],
            palette::BRICK,
        );
        canvas.ball(at(REAR, AXLE, 0.10), 0.11, palette::TEAL);
        for side in [-1.0, 1.0] {
            canvas.rod(
                at(REAR, AXLE, 0.10),
                at(REAR, AXLE, 0.66 * side),
                0.03,
                24,
                palette::TEAL,
            );
            canvas.rod(
                at(1.3, AXLE, 0.60 * side),
                at(1.3, AXLE, 0.66 * side),
                0.03,
                24,
                palette::SKY,
            );
        }
        // Inverter with its two cables from the battery and three to the motor.
        block(
            canvas,
            [-0.45, 0.50, -0.02],
            [0.14, 0.06, 0.17],
            palette::VIOLET,
        );
        for z in [-0.10, 0.06] {
            let line = [at(-0.10, 0.30, z), at(-0.10, 0.50, z), at(-0.31, 0.50, z)];
            self.cable(canvas, &line, 0.014, palette::AMBER);
        }
        for (k, z) in [-0.12, -0.03, 0.06].into_iter().enumerate() {
            let colour = motor_cut::coil(k, current[k] / 150.0);
            let line = [at(-0.59, 0.50, z), at(-0.72, 0.56, z), at(-0.80, 0.56, z)];
            self.cable(canvas, &line, 0.012, colour);
        }
        Ok(())
    }
}

impl Scene for BatteryToWheels {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP).ceil().max(1.0);
        let h = dt / steps;
        let chassis = petrol::index(&self.world, &self.car)?;
        let shaft = |t: &DriveState| [t.tally.supplied, t.tally.driven - t.tally.regained];
        let before = (shaft(self.drive()?.1), self.passed.wheels);
        if self.braked.is_none() && self.time >= BRAKE {
            self.braked = Some((
                self.shares()?,
                self.passed.out,
                self.passed.wheels,
                self.motion(),
            ));
        }
        for _ in 0..steps as usize {
            let [pedal, brake] = self.driver();
            let input = VehicleInput {
                throttle: pedal,
                brake,
                ..Default::default()
            };
            self.car.vehicle.apply(&mut self.world, input, h)?;
            let was = (self.spins(), self.drive()?.1.battery.tally.chemical);
            let (vehicle, passed) = (&mut self.car.vehicle, &mut self.passed);
            self.world.step_with_forces(
                h,
                |_, _| false,
                |_, state, h, wrenches| {
                    vehicle.drive(state, h, wrenches)?;
                    let velocity = state.body_qd.host()?[chassis].linear;
                    let push = petrol::drag(velocity);
                    wrenches[chassis].linear += push;
                    passed.air -= h * push.dot(velocity);
                    Ok(())
                },
            )?;
            let spins = self.spins();
            for (i, wheel) in self.car.vehicle.readout().iter().enumerate() {
                let spin = 0.5 * (was.0[i] + spins[i]);
                self.passed.wheels += h * wheel.drive_torque * spin;
                // Below its slip speed a brake holds like a damper.
                let held = wheel.brake_torque * (spin.abs() / BRAKE_SLIP_SPEED).min(1.0);
                self.passed.brakes += h * held * spin.abs();
            }
            let gave = self.drive()?.1.battery.tally.chemical - was.1;
            self.passed.out += gave.max(0.0);
            self.passed.back -= gave.min(0.0);
            let v = self.speed();
            let heading = self.car.heading(&self.world);
            for s in self.world.wheels.samples(&self.world.scene) {
                self.passed.road += s.dt * s.output.force.dot(heading) * v;
            }
            self.time += h;
        }
        let after = (shaft(self.drive()?.1), self.passed.wheels);
        let now = [
            after.0[0] - before.0[0],
            after.0[1] - before.0[1],
            after.1 - before.1,
        ];
        let blend = 1.0 - (-dt / 0.1).exp();
        for (mean, energy) in self.power.iter_mut().zip(now) {
            *mean += blend * (energy / dt - *mean);
        }
        // A stripe runs one metre a second for each 40 kW.
        self.flowed += dt * self.power[0] / 4.0e4;
        self.top = self.top.max(self.speed());
        let sum: f64 = self.shares()?.iter().sum();
        self.gap_seen = self.gap_seen.max((sum - self.passed.out).abs());
        self.regained = self.passed.back;
        for w in &self.car.vehicle.readout()[2..] {
            if w.ground_speed > 2.0 {
                self.slip = self.slip.max(w.slip_ratio.abs());
            }
        }
        Ok(())
    }

    fn moments(&self) -> usize {
        ((self.motor_speed().abs() / (30.0 * 0.35)).ceil() as usize).clamp(1, 12)
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let pose = self.car.pose(&self.world);
        let u = ((self.time - 2.0) / 2.5).clamp(0.0, 1.0);
        let away = u * u * (3.0 - 2.0 * u);
        let mix = |i: usize| CLOSE[i] + away * (WIDE[i] - CLOSE[i]);
        let middle = pose.position + pose.rotation * Vec3::X * mix(0);
        canvas.focus = Some(middle.with_y(mix(1)));
        canvas.locked = true;
        let distance = CLOSE[2] * (WIDE[2] / CLOSE[2]).powf(away);
        canvas.camera = Some(camera([0.0; 3], distance, YAW, PITCH));
        draw_road(canvas, pose.position.x);
        canvas.hero(|canvas| {
            self.car.draw_wheels(&self.world, canvas);
            draw_frame(canvas, &pose);
            self.draw_power(canvas, &pose).ok();
            draw_spokes(canvas, &self.world, &self.car);
        });
        canvas.panel_with(|| self.plots());
        let charge = self
            .drive()
            .map_or(f64::NAN, |(d, s)| d.battery.fraction(&s.battery));
        let doing = match self.power[0] {
            p if p < -500.0 => "battery fills",
            _ if self.time < OFF => "standing",
            _ if self.time > BRAKE && self.speed() < 0.3 => "standing",
            _ => "battery gives",
        };
        canvas.reserve([
            "real speed, battery gives",
            "",
            "76 % of the motion came back",
        ]);
        canvas.text(format!("real speed, {doing}"));
        canvas.text(format!(
            "{:5.1} km/h, motor {:4.0} rpm",
            3.6 * self.speed(),
            self.motor_speed() * 60.0 / TAU
        ));
        let back = self.braked.map(|b| 100.0 * self.passed.back / b.3);
        canvas.text(match back {
            Some(share) => format!("{share:.0} % of the motion came back"),
            None => format!("battery {:.1} % full", 100.0 * charge),
        });
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.passed.out.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let percent = |a: f64, b: f64| 100.0 * (a / b - 1.0).abs();
        let p = self.passed;
        let sum: f64 = self.shares().map_or(f64::NAN, |s| s.iter().sum());
        let books = self.drive().map_or([f64::NAN; 2], |(_, s)| {
            let (t, b) = (s.tally, s.battery.tally);
            let spent = t.driven - t.regained + t.inverter + t.copper + t.iron + t.drag + b.heat;
            [spent, b.chemical]
        });
        let buffered = self.buffered().map_or(f64::NAN, |b| b - self.stored);
        let peak = 0.5 * self.car.spec.total_mass() * self.top.powi(2);
        let before = self
            .braked
            .unwrap_or(([f64::NAN; 10], f64::NAN, f64::NAN, f64::NAN));
        let gears = self.shares().map_or(f64::NAN, |s| s[4]) - before.0[4];
        let lost = 100.0 * gears / (before.2 - p.wheels);
        vec![
            Check::at_most(
                "shaft and losses / energy of the cells",
                percent(books[0] + buffered, books[1]),
                0.001,
                "%",
            ),
            Check::at_most(
                "all shares / energy the cells gave",
                percent(sum, p.out),
                0.5,
                "%",
            ),
            Check::at_most(
                "gap in the shares while braking / motion before braking",
                100.0 * (sum - before.0.iter().sum::<f64>() - p.out + before.1).abs() / peak,
                0.5,
                "%",
            ),
            Check::at_least(
                "loss of the gears while braking / energy from the wheels",
                lost,
                2.5,
                "%",
            ),
            Check::at_most(
                "loss of the gears while braking / energy from the wheels",
                lost,
                4.0,
                "%",
            ),
            Check::at_most(
                "largest gap between the shares and the cells, any frame",
                1e-3 * self.gap_seen,
                4.0,
                "kJ",
            ),
            Check::at_least("top speed", 3.6 * self.top, 70.0, "km/h"),
            Check::at_most("top speed", 3.6 * self.top, 75.0, "km/h"),
            Check::at_most("speed at the end", 3.6 * self.speed().abs(), 0.5, "km/h"),
            Check::at_least(
                "energy back in the cells / motion before braking",
                p.back / peak,
                0.5,
                "",
            ),
            Check::at_most(
                "energy back in the cells / motion before braking",
                p.back / peak,
                0.9,
                "",
            ),
            Check::at_most("largest slip of the driven wheels", self.slip, 0.15, ""),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_parts_add_up_to_the_rounded_sum() {
        let (sum, parts) = whole_parts([0.4, 24.4, 13.4, -0.2, 228.4]);
        assert_eq!((sum, parts.iter().sum::<i64>()), (266, 266));
        assert_eq!(whole_parts([1.0, 2.0]), (3, [1, 2]));
    }
}
