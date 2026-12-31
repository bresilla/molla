use super::tractor_pull::{tractor_driveline, tractor_spec};
use crate::harness::car::{self, Machine};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{Coupling, Driveline, Gear, Gearbox, Hydrostatic};

pub const SPEC: Spec = Spec {
    name: "tractor_hst",
    about: "A tractor with a hydraulic drive: one lever moves it forward, brakes it and backs it up.",
    look_for: "lever forward: the tractor pulls away and settles at the speed the pump flow less the leakage gives the motor, with no gear change; lever back through zero: the loop pressure swings negative to the relief valve and brakes the tractor on the oil alone at the relief deceleration, then backs it up at the same speed; lever at zero: it stops and stays stopped with no brakes.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 13.0, 1.9, 0.42)),
    seconds: 13.4,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 4;
/// Share of the power that turning gears pass on, in either direction.
const GEARS: f64 = 0.9;
/// Speed of the gears' input down to which the relief torque is measured: slower ones lose less (rad/s).
const TURNING: f64 = 2.0;
const HST: Hydrostatic = Hydrostatic {
    pump: 45e-6 / std::f64::consts::TAU,
    motor: 45e-6 / std::f64::consts::TAU,
    leakage: 4e-12,
    compliance: 3.3e-13,
    relief: 4e7,
};
/// Pump flow below which the leakage has no share of it (m^3/s), a tenth of full stroke.
const LEAST_FLOW: f64 = 1.7e-4;
const LEVER: f64 = 0.7;
const FORWARD: [f64; 2] = [4.5, 6.0];
const REVERSE: [f64; 2] = [9.5, 11.0];
const STOPPED: f64 = 12.4;

struct Shuttle {
    world: RigidWorld,
    tractor: Machine,
    time: f64,
    start: Vec3,
    forward: Window,
    reverse: Window,
    lowest_pressure: f64,
    highest_pressure: f64,
    /// Start and end of the relief torque, as times and speeds, while braking and while backing up.
    relief_hold: [Option<[f64; 4]>; 2],
    furthest: f64,
    parked: Vec3,
    lowest_up: f64,
    /// Time and oil pressure of every frame (s, bar).
    history: Vec<(f64, f64)>,
}

/// Running means over a measuring window of ground speed over the HST road
/// speed and of wheel speed over the loop flow balance.
#[derive(Default)]
struct Window {
    road: f64,
    flow: f64,
    count: usize,
}

impl Window {
    fn add(&mut self, road: f64, flow: f64) {
        self.road += road;
        self.flow += flow;
        self.count += 1;
    }

    fn means(&self) -> [f64; 2] {
        let n = self.count.max(1) as f64;
        [self.road / n, self.flow / n]
    }
}

pub fn hst_driveline() -> Driveline {
    let base = tractor_driveline();
    Driveline {
        coupling: Coupling::Hydrostatic(HST),
        gearbox: Gearbox {
            forward: vec![3.0],
            reverse: 3.0,
            ..base.gearbox
        },
        ..base
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(300.0, 0.0, 300.0), 1.0, None)?;
    let mut tractor = car::build(&mut world, tractor_spec(), Vec3::ZERO)?;
    tractor.vehicle =
        tractor
            .vehicle
            .clone()
            .with_driveline(hst_driveline(), Gear::Forward(1), false)?;
    tractor.settle(&mut world, 0.5)?;
    let start = tractor.pose(&world).position;
    Ok(Box::new(Shuttle {
        world,
        tractor,
        time: 0.0,
        start,
        forward: Window::default(),
        reverse: Window::default(),
        lowest_pressure: 0.0,
        highest_pressure: 0.0,
        relief_hold: [None; 2],
        furthest: 0.0,
        parked: start,
        lowest_up: 1.0,
        history: Vec::new(),
    }))
}

/// Deceleration of the whole tractor under the motor torque at the relief pressure, with the wheel
/// spin inertia carried as mass at the rim, and `passing` of the geared torque behind the gears.
fn relief_deceleration(spec: &car::MachineSpec, passing: f64) -> f64 {
    let line = hst_driveline();
    let gear = line.gearbox.ratio(Gear::Forward(1)) * passing;
    let rim = spec.wheel_inertia / (spec.radius * spec.radius);
    let mass = spec.chassis_mass + 4.0 * (spec.wheel_mass + rim);
    gear * HST.motor * HST.relief / (spec.radius * mass)
}

/// Pump stroke lever: forward, through zero to reverse, then back to zero.
fn stroke(t: f64) -> f64 {
    let ramp = |a: f64, b: f64| ((t - a) / (b - a)).clamp(0.0, 1.0);
    LEVER * (ramp(0.5, 2.5) - 2.0 * ramp(6.0, 7.0) + ramp(11.0, 12.0))
}

impl Shuttle {
    fn state(&self) -> (f64, f64, f64) {
        self.tractor
            .vehicle
            .powertrain
            .as_ref()
            .map_or((0.0, 0.0, 0.0), |p| {
                (p.state.engine_speed, p.state.pressure, p.state.stroke)
            })
    }

    fn heading_speed(&self) -> f64 {
        let pose = self.tractor.pose(&self.world);
        let ahead = (pose.rotation * Vec3::X).with_y(0.0).normalize();
        self.tractor.velocity(&self.world).linear.dot(ahead)
    }

    fn wheel_speed(&self) -> f64 {
        let r = self.tractor.vehicle.readout();
        r.iter().map(|w| w.spin).sum::<f64>() / r.len().max(1) as f64
    }

    /// Wheel speed the loop delivers: pump flow less leakage over the motor
    /// displacement, through the gearbox.
    fn loop_wheel_speed(&self) -> f64 {
        let (engine, pressure, stroke) = self.state();
        let ratio = hst_driveline().gearbox.ratio(Gear::Forward(1));
        (stroke * HST.pump * engine - HST.leakage * pressure) / (HST.motor * ratio)
    }

    /// Oil pressure over time, between the two pressures at which the relief valve opens.
    fn plot(&self) -> Panel {
        let mut sheet = Sheet::default();
        let area = Area(82, 60, 804, 800);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (-500.0, 500.0),
            x_ticks: &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            y_ticks: &[-400.0, -200.0, 0.0, 200.0, 400.0],
        };
        let map = sheet.axes(area, &axes);
        let limit = HST.relief / 1e5;
        for level in [-limit, limit] {
            let ends = [(0.0, level), (SPEC.seconds, level)];
            sheet.curve(area, &map, ends, 2.0, palette::CORAL);
        }
        let zero = [(0.0, 0.0), (SPEC.seconds, 0.0)];
        sheet.curve(area, &map, zero, 2.0, tone::FRAME);
        let points = self.history.iter().copied();
        sheet.curve(area, &map, points, 4.0, palette::SKY);
        sheet.text(82, 30, "oil pressure, bar", palette::SKY);
        sheet.text(
            110,
            104,
            "relief valve opens, pushing forward",
            palette::CORAL,
        );
        sheet.text(
            110,
            794,
            "relief valve opens, braking or backing up",
            palette::CORAL,
        );
        sheet.text(790, 896, "time, s", tone::INK);
        sheet.into_panel("Pressure in the hydraulic drive")
    }
}

/// `value` with anything under half of the shown `step` set to zero, so it prints unsigned.
pub fn tidy(value: f64, step: f64) -> f64 {
    if value.abs() < 0.5 * step { 0.0 } else { value }
}

/// Share of the pump flow that leaks back, `None` while the pump gives next to no flow.
fn leakage_share(engine: f64, pressure: f64, stroke: f64) -> Option<f64> {
    let flow = (stroke * HST.pump * engine).abs();
    (flow > LEAST_FLOW).then(|| HST.leakage * pressure.abs() / flow)
}

impl Scene for Shuttle {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        let mut held = true;
        for _ in 0..SUBSTEPS {
            let input = VehicleInput {
                throttle: 1.0,
                stroke: stroke(self.time),
                ..Default::default()
            };
            self.tractor.vehicle.apply(&mut self.world, input, h)?;
            let vehicle = &mut self.tractor.vehicle;
            self.world.step_with_forces(
                h,
                |_, _| false,
                |_, state, h, wrenches| vehicle.drive(state, h, wrenches),
            )?;
            self.time += h;
            let (_, pressure, _) = self.state();
            self.lowest_pressure = self.lowest_pressure.min(pressure);
            self.highest_pressure = self.highest_pressure.max(pressure);
            held &= pressure <= -HST.relief;
        }
        let speed = self.heading_speed();
        let gears = self.wheel_speed() * hst_driveline().gearbox.ratio(Gear::Forward(1));
        if held && gears.abs() > TURNING {
            let hold = &mut self.relief_hold[usize::from(gears < 0.0)];
            let [t0, v0, ..] = hold.unwrap_or([self.time, speed, 0.0, 0.0]);
            *hold = Some([t0, v0, self.time, speed]);
        }
        let wheel = self.wheel_speed();
        let ideal = self.loop_wheel_speed();
        let radius = self.tractor.spec.radius;
        let sample = (speed / (ideal * radius), wheel / ideal);
        if (FORWARD[0]..FORWARD[1]).contains(&self.time) {
            self.forward.add(sample.0, sample.1);
        }
        if (REVERSE[0]..REVERSE[1]).contains(&self.time) {
            self.reverse.add(sample.0, sample.1);
        }
        let at = self.tractor.pose(&self.world).position;
        self.furthest = self.furthest.max(at.x - self.start.x);
        if self.time < STOPPED {
            self.parked = at;
        }
        let up = (self.tractor.pose(&self.world).rotation * Vec3::Y).y;
        self.lowest_up = self.lowest_up.min(up);
        self.history.push((self.time, self.state().1 / 1e5));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let at = self.tractor.pose(&self.world).position;
        canvas.focus = Some(at.with_y(0.8));
        for x in [self.start.x, self.start.x + self.furthest] {
            let line = Vec3::new(x, 0.0, 0.0);
            let half = Vec3::new(0.06, 0.0, 1.6);
            car::paint_strip(canvas, line - half, line + half, palette::AMBER);
            canvas.cylinder(
                Vec3::new(x, 0.0, -1.6),
                Vec3::new(x, 1.2, -1.6),
                0.05,
                palette::AMBER,
            );
        }
        canvas.hero(|canvas| self.tractor.draw(&self.world, canvas, palette::CORAL));
        let (engine, pressure, lever) = self.state();
        canvas.text(format!(
            "drive lever {:4.0} %   oil {:6.1} bar",
            tidy(100.0 * lever / LEVER, 1.0),
            tidy(pressure / 1e5, 0.1),
        ));
        let slip = leakage_share(engine, pressure, lever)
            .map_or("no".to_string(), |share| format!("{:3.1} %", 100.0 * share));
        canvas.text(format!(
            "ground speed {:5.2} m/s, steady {:5.2} m/s, {slip} leaking",
            tidy(self.heading_speed(), 0.01),
            tidy(self.loop_wheel_speed() * self.tractor.spec.radius, 0.01)
        ));
        canvas.text(format!(
            "furthest {:4.1} m   now {:4.1} m from the start",
            self.furthest,
            tidy(at.x - self.start.x, 0.1)
        ));
        canvas.panel(self.plot());
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let [ahead_road, ahead_flow] = self.forward.means();
        let [back_road, back_flow] = self.reverse.means();
        let creep = (self.tractor.pose(&self.world).position - self.parked).length();
        let worst = self.lowest_pressure.abs().max(self.highest_pressure) / HST.relief;
        let [braking, backing] = self.relief_hold.map(|hold| {
            let [t0, v0, t1, v1] = hold.unwrap_or_default();
            [t1 - t0, (v0 - v1) / (t1 - t0).max(1e-9)]
        });
        // The wheels drive the gears while braking, and are driven by them while backing up.
        let predicted = |passing: f64| relief_deceleration(&self.tractor.spec, passing);
        vec![
            Check::at_least(
                "forward ground speed / loop road speed",
                ahead_road,
                0.97,
                "",
            ),
            Check::at_most(
                "forward ground speed / loop road speed (upper)",
                ahead_road,
                1.01,
                "",
            ),
            Check::at_least(
                "forward wheel speed / loop flow balance",
                ahead_flow,
                0.999,
                "",
            ),
            Check::at_most(
                "forward wheel speed / loop flow balance (upper)",
                ahead_flow,
                1.001,
                "",
            ),
            Check::at_least(
                "reverse ground speed / loop road speed",
                back_road,
                0.97,
                "",
            ),
            Check::at_most(
                "reverse ground speed / loop road speed (upper)",
                back_road,
                1.01,
                "",
            ),
            Check::at_least(
                "reverse wheel speed / loop flow balance",
                back_flow,
                0.999,
                "",
            ),
            Check::at_most(
                "reverse wheel speed / loop flow balance (upper)",
                back_flow,
                1.001,
                "",
            ),
            Check::at_most("highest |loop pressure| / relief", worst, 1.0, ""),
            Check::at_least("time braking held at the relief", braking[0], 0.2, "s"),
            Check::at_least(
                "braking deceleration / relief deceleration",
                braking[1] / predicted(1.0 / GEARS),
                0.995,
                "",
            ),
            Check::at_most(
                "braking deceleration / relief deceleration (upper)",
                braking[1] / predicted(1.0 / GEARS),
                1.005,
                "",
            ),
            Check::within(
                "backing up at the relief / relief acceleration",
                backing[1] / predicted(GEARS) - 1.0,
                0.005,
                "",
            ),
            Check::at_least("distance driven forward", self.furthest, 5.0, "m"),
            Check::at_most(
                "creep at zero stroke over the last second",
                creep,
                0.02,
                "m",
            ),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leakage_has_no_share_of_a_stopped_pump() {
        assert_eq!(leakage_share(284.0, 7.2e5, 1e-6), None);
        assert_eq!(leakage_share(0.0, 7.2e5, 0.7), None);
        let share = leakage_share(240.0, -2e7, -0.7).unwrap();
        let flow = 0.7 * HST.pump * 240.0;
        assert!((share - HST.leakage * 2e7 / flow).abs() < 1e-12);
        assert!(share < 0.1, "{share}");
        assert!(leakage_share(240.0, HST.relief, 0.1).unwrap() < 1.0);
    }
}
