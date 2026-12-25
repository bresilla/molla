use super::tractor_pull::{tractor_driveline, tractor_spec};
use crate::harness::car::{self, Machine};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{Coupling, Driveline, Gear, Gearbox, Hydrostatic};

pub const SPEC: Spec = Spec {
    name: "tractor_hst",
    about: "Tractor on a hydrostatic transmission: a variable pump on the crank feeds a fixed motor on the axles through a closed oil loop with leakage, compliance and a relief valve; the driver only moves the pump stroke lever (molla-vehicle Hydrostatic, molla-solvers VehicleInput::stroke).",
    look_for: "lever forward: the tractor pulls away and settles at the speed the pump flow less the leakage gives the motor, with no gear change; lever back through zero: the loop pressure swings negative to the relief valve and brakes the tractor on the oil alone at the relief deceleration, then backs it up at the same speed; lever at zero: it stops and stays stopped with no brakes.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 14.0, 1.6, 0.5)),
    seconds: 14.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 4;
const HST: Hydrostatic = Hydrostatic {
    pump: 45e-6 / std::f64::consts::TAU,
    motor: 45e-6 / std::f64::consts::TAU,
    leakage: 4e-12,
    compliance: 3.3e-13,
    relief: 4e7,
};
const LEVER: f64 = 0.7;
const FORWARD: [f64; 2] = [4.5, 6.0];
const REVERSE: [f64; 2] = [9.5, 11.0];
const STOPPED: f64 = 13.0;

struct Shuttle {
    world: RigidWorld,
    tractor: Machine,
    time: f64,
    start: Vec3,
    forward: Window,
    reverse: Window,
    lowest_pressure: f64,
    highest_pressure: f64,
    relief_hold: Option<[f64; 4]>,
    furthest: f64,
    parked: Vec3,
    lowest_up: f64,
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
        relief_hold: None,
        furthest: 0.0,
        parked: start,
        lowest_up: 1.0,
    }))
}

/// Deceleration of the whole tractor under the motor torque at the relief
/// pressure, with the wheel spin inertia carried as mass at the rim.
fn relief_deceleration(spec: &car::MachineSpec) -> f64 {
    let line = hst_driveline();
    let gear = line.gearbox.ratio(Gear::Forward(1)) * line.gearbox.efficiency;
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
        if held {
            let [t0, v0, ..] = self.relief_hold.unwrap_or([self.time, speed, 0.0, 0.0]);
            self.relief_hold = Some([t0, v0, self.time, speed]);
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
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let at = self.tractor.pose(&self.world).position;
        canvas.focus = Some(at.with_y(0.8));
        let row = 0.75;
        let (x0, x1) = (at.x - 40.0, at.x + 40.0);
        for k in -14..=14 {
            let z = k as f64 * row;
            let shade = if k % 2 == 0 { 0.35 } else { 0.5 };
            canvas.quad(
                [
                    Vec3::new(x0, 0.0, z - 0.5 * row),
                    Vec3::new(x1, 0.0, z - 0.5 * row),
                    Vec3::new(x1, 0.0, z + 0.5 * row),
                    Vec3::new(x0, 0.0, z + 0.5 * row),
                ],
                Vec3::new(at.x, -1.0, z),
                palette::mix(palette::LIME, palette::GRAPHITE, shade),
            );
        }
        for x in [self.start.x, self.start.x + self.furthest] {
            canvas.cylinder(
                Vec3::new(x, 0.0, -1.6),
                Vec3::new(x, 1.2, -1.6),
                0.05,
                palette::AMBER,
            );
        }
        self.tractor.draw(&self.world, canvas, palette::CORAL);
        let (engine, pressure, lever) = self.state();
        let gauge = at + Vec3::new(0.0, 2.6, 0.0);
        let fill = pressure / HST.relief;
        canvas.cylinder(
            gauge - Vec3::Z * 1.0,
            gauge + Vec3::Z * 1.0,
            0.04,
            palette::STEEL,
        );
        let colour = if fill >= 0.0 {
            palette::AMBER
        } else {
            palette::SKY
        };
        canvas.cylinder(gauge, gauge + Vec3::Z * fill, 0.09, colour);
        let rpm = 60.0 / std::f64::consts::TAU;
        canvas.text(format!(
            "t {:5.2} s   stroke lever {:+5.2}   engine {:5.0} rpm   loop pressure {:+6.1} bar (relief {:.0})",
            self.time,
            lever,
            engine * rpm,
            pressure / 1e5,
            HST.relief / 1e5
        ));
        canvas.text(format!(
            "ground speed {:+5.2} m/s   loop road speed {:+5.2} m/s   leakage slip {:4.1}%",
            self.heading_speed(),
            self.loop_wheel_speed() * self.tractor.spec.radius,
            100.0 * HST.leakage * pressure.abs() / (lever.abs() * HST.pump * engine).max(1e-9)
        ));
        canvas.text(format!(
            "lowest braking pressure {:+6.1} bar   furthest {:5.1} m   from start {:+5.1} m",
            self.lowest_pressure / 1e5,
            self.furthest,
            at.x - self.start.x
        ));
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
        let [t0, v0, t1, v1] = self.relief_hold.unwrap_or_default();
        let decel = (v0 - v1) / (t1 - t0).max(1e-9);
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
            Check::at_least("time braking held at the relief", t1 - t0, 0.2, "s"),
            Check::at_least(
                "braking deceleration / relief deceleration",
                decel / relief_deceleration(&self.tractor.spec),
                0.995,
                "",
            ),
            Check::at_most(
                "braking deceleration / relief deceleration (upper)",
                decel / relief_deceleration(&self.tractor.spec),
                1.005,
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
