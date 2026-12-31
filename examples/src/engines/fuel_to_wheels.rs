use super::cutaway::{self, Stand};
use super::gears::Gears;
use super::sound::{self, Track};
use crate::harness::car::{self, Machine, MachineSpec};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::vehicles::car_slalom::{car_driveline, car_spec, gear_name};
use molla_combustion::{
    CombustionEngine, Crankshaft, EngineState, MovingMasses, Slider, Tally, Waves, layouts,
};
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{Driveline, EngineRun, Gear, MagicFormula, MfCoefficients, TireModel};
use std::f64::consts::{FRAC_PI_2, TAU};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "fuel_to_wheels",
    about: "A car drives off through its gears; its engine is simulated from the burning gas.",
    look_for: "the car has no body, so its parts are seen turning: beside it the power is shown at every station from the fuel to the road, each bar shorter than the one before; below, where all the fuel energy went: about a quarter ends up in the motion of the car, at higher speed ever more goes into the air, and most leaves through the exhaust and the cylinder walls.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 5.7, YAW, PITCH)),
    seconds: 14.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Aim of the camera along the car and above the ground, and its distance, m.
const CLOSE: [f64; 3] = [0.4, 0.66, 4.9];
const WIDE: [f64; 3] = [0.10, 0.55, 5.9];
const YAW: f64 = 2.25;
const PITCH: f64 = 0.52;
/// Longest step of the bodies, s.
const STEP: f64 = 1.0 / 240.0;
const STATIONS: [(&str, Color32); 5] = [
    ("in the fuel", palette::CORAL),
    ("on the pistons", palette::AMBER),
    ("at the crankshaft", palette::LIME),
    ("at the wheels", palette::TEAL),
    ("pushing the car", palette::SKY),
];
const SHARES: [(&str, Color32); 8] = [
    ("exhaust", palette::STEEL),
    ("cylinder walls", palette::ROSE),
    ("engine friction", palette::BRICK),
    ("clutch and gears", palette::VIOLET),
    ("tyres", palette::GRAPHITE),
    ("air drag", palette::LIME),
    ("spinning parts", palette::TEAL),
    ("motion of the car", palette::SKY),
];

/// Drag coefficient times front area, the average of compact cars, m2.
const DRAG_AREA: f64 = 0.70;
const AIR_DENSITY: f64 = 1.2;

/// Dashes on both sides of the car, which show by passing how fast it drives.
pub fn draw_road(canvas: &mut Canvas, x: f64) {
    const EACH: f64 = 4.0;
    let near = (x / EACH).round() as i64;
    for i in near - 12..near + 9 {
        let colour = [palette::CORAL, palette::VIOLET][i.rem_euclid(2) as usize];
        for side in [-1.45, 1.45] {
            let ends = [0.0, 1.6].map(|d| Vec3::new(EACH * i as f64 + d, 0.0, side));
            car::paint_line(canvas, &ends, 0.16, colour);
        }
    }
}

/// Energy that passed each shaft since the start, J.
#[derive(Clone, Copy, Default)]
struct Passed {
    crank: f64,
    clutch: f64,
    gears: f64,
    wheels: f64,
    road: f64,
    air: f64,
}

/// Force of the air on a car at this velocity.
pub fn drag(velocity: Vec3) -> Vec3 {
    velocity * (-0.5 * AIR_DENSITY * DRAG_AREA * velocity.length())
}

pub fn index(world: &RigidWorld, car: &Machine) -> Result<usize> {
    let index = world.scene.body_index(car.chassis);
    Ok(index.ok_or("the car is missing")?.index())
}

/// Force that slows a coasting car at `speed`: the air and the rolling resistance of the tyres.
fn resistance(spec: &MachineSpec, speed: f64) -> f64 {
    let tyre = tyre_data(spec.radius);
    let v = speed / tyre.longvl;
    let part = tyre.qsy1 + tyre.qsy3 * v + tyre.qsy4 * v.powi(4);
    let load = |front| (spec.wheel_load(front) / tyre.fnomin).powf(tyre.qsy7);
    let rolling = 2.0 * tyre.fnomin * part * (load(true) + load(false));
    rolling + 0.5 * AIR_DENSITY * DRAG_AREA * speed * speed
}

/// Seconds in which a car in neutral slows from 90 to 75 km/h, over the integral of mass by
/// resistance, where the wheels add their turning inertia to the mass.
fn coast_down() -> Result<f64> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(900.0, 0.0, 50.0), 1.0, None)?;
    let mut car = car::build(&mut world, car_spec(mf_tyre), Vec3::new(-600.0, 0.0, 0.0))?;
    car.settle(&mut world, 1.0)?;
    let [from, to] = [25.0, 75.0 / 3.6];
    car.launch(&mut world, from + 0.5)?;
    let chassis = index(&world, &car)?;
    let (h, mut time, mut begun) = (1.0 / 240.0, 0.0, None);
    while time < 60.0 {
        car.vehicle.apply(&mut world, VehicleInput::default(), h)?;
        world.step_with_forces(
            h,
            |_, _| false,
            |_, state, _, wrenches| {
                wrenches[chassis].linear += drag(state.body_qd.host()?[chassis].linear);
                Ok(())
            },
        )?;
        time += h;
        let speed = car.velocity(&world).linear.length();
        if begun.is_none() && speed <= from {
            begun = Some(time);
        }
        if let (Some(begun), true) = (begun, speed <= to) {
            let spec = &car.spec;
            let mass = spec.total_mass() + 4.0 * spec.wheel_inertia / spec.radius.powi(2);
            let dv = (from - to) / 1000.0;
            let at = |i: usize| mass / resistance(spec, to + dv * (i as f64 + 0.5));
            let formula: f64 = (0..1000).map(|i| at(i) * dv).sum();
            return Ok((time - begun) / formula);
        }
    }
    Err("the car does not slow down".into())
}

struct FuelToWheels {
    world: RigidWorld,
    car: Machine,
    sound: Track,
    time: f64,
    begun: Tally,
    stored: f64,
    /// Kinetic energy of wheels and crankshaft, and of the moving car, at the start.
    spinning: f64,
    passed: Passed,
    gears: Gears,
    /// Power at the stations averaged over a fifth of a second, W.
    power: [f64; 5],
    top_gear: usize,
    lowest_up: f64,
    /// Angle of the shaft to the rear axle.
    turned: f64,
}

fn tyre_data(radius: f64) -> MfCoefficients {
    MfCoefficients::car_205_60r15().scaled(radius, 4000.0)
}

pub fn mf_tyre(radius: f64, _load: f64) -> Arc<dyn TireModel> {
    Arc::new(MagicFormula::new(tyre_data(radius)))
}

fn build() -> Result<Box<dyn Scene>> {
    let slider = Slider {
        bore: 0.086,
        stroke: 0.086,
        rod: 0.143,
    };
    let cylinders = layouts::inline_four(0.096);
    let crank = Crankshaft::new(slider, MovingMasses::light(&slider), cylinders)?;
    let line = Driveline {
        engine: CombustionEngine::petrol(crank)
            .with_waves(Waves::default())
            .into(),
        ..car_driveline()
    };
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(500.0, 0.0, 500.0), 1.0, None)?;
    let mut car = car::build(&mut world, car_spec(mf_tyre), Vec3::new(-150.0, 0.0, 0.0))?;
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(line, Gear::Forward(1), true)?;
    car.settle(&mut world, 1.0)?;
    let mut scene = FuelToWheels {
        world,
        car,
        sound: Track::default(),
        time: 0.0,
        begun: Tally::default(),
        stored: 0.0,
        spinning: 0.0,
        passed: Passed::default(),
        gears: Gears::default(),
        power: [0.0; 5],
        top_gear: 1,
        lowest_up: 1.0,
        turned: 0.0,
    };
    if let Some(p) = &mut scene.car.vehicle.powertrain
        && let EngineRun::Cylinders(gas) = &mut p.state.engine
    {
        gas.record = Some(Vec::new());
    }
    let gas = scene.gas()?;
    (scene.begun, scene.stored) = (gas.tally, gas.stored());
    scene.spinning = scene.spin_energy();
    Ok(Box::new(scene))
}

impl FuelToWheels {
    fn gas(&self) -> Result<&EngineState> {
        let power = self.car.vehicle.powertrain.as_ref();
        match power.map(|p| &p.state.engine) {
            Some(EngineRun::Cylinders(state)) => Ok(state),
            _ => Err("the engine has no cylinders".into()),
        }
    }

    fn engine_speed(&self) -> f64 {
        let power = self.car.vehicle.powertrain.as_ref();
        power.map_or(0.0, |p| p.state.engine_speed)
    }

    fn crank_inertia(&self) -> f64 {
        let power = self.car.vehicle.powertrain.as_ref();
        power.map_or(0.0, |p| match &p.driveline.engine {
            molla_vehicle::EngineModel::Cylinders(e) => {
                e.inertia(self.gas().map_or(0.0, |g| g.angle))
            }
            molla_vehicle::EngineModel::Curve(e) => e.inertia,
            molla_vehicle::EngineModel::Electric(e) => e.motor.inertia,
            molla_vehicle::EngineModel::Machine(m) => m.motor.inertia,
        })
    }

    /// Kinetic energy of the crankshaft and of the wheels about their axles.
    fn spin_energy(&self) -> f64 {
        let wheels = self.car.vehicle.readout();
        let spins = wheels.iter().map(|w| w.spin * w.spin).sum::<f64>();
        let crank = self.crank_inertia() * self.engine_speed().powi(2);
        0.5 * (self.car.spec.wheel_inertia * spins + crank)
    }

    fn motion(&self) -> f64 {
        let v = self.car.velocity(&self.world).linear.length();
        0.5 * self.car.spec.total_mass() * v * v
    }

    /// Fuel energy, work on the pistons, friction, exhaust with the heat its pipes gave off, and
    /// cylinder walls since the start.
    fn gas_shares(&self) -> [f64; 5] {
        let Ok(gas) = self.gas() else {
            return [f64::NAN; 5];
        };
        let t = gas.tally - self.begun;
        [
            t.fuel,
            t.work,
            t.friction,
            t.exhaust - t.intake + t.leak + t.pipe_wall,
            t.wall,
        ]
    }

    /// Where the fuel energy went, in the order of [`SHARES`].
    fn shares(&self) -> [f64; 8] {
        let [_, _, friction, exhaust, wall] = self.gas_shares();
        let p = self.passed;
        [
            exhaust,
            wall,
            friction,
            (p.clutch - p.gears) + (p.gears - p.wheels),
            p.wheels - p.road - (self.spin_energy() - self.spinning - self.crank_change()),
            p.air,
            self.spin_energy() - self.spinning,
            self.motion(),
        ]
    }

    /// Energy the crankshaft took up: what reached it less what the clutch took.
    fn crank_change(&self) -> f64 {
        self.passed.crank - self.passed.clutch
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let area = Area(240, 54, 640, 330);
        let axes = Axes {
            x: (0.0, 360.0),
            y: (0.0, 1.0),
            x_ticks: &[0.0, 100.0, 200.0, 300.0],
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        for (i, ((name, colour), power)) in STATIONS.into_iter().zip(self.power).enumerate() {
            let y = area.1 + 14 + 62 * i;
            let end = map((1e-3 * power).clamp(0.0, 360.0), 0.0).0;
            sheet.fill(
                Area(area.0, y, (end as usize).saturating_sub(area.0), 42),
                colour,
            );
            sheet.text(24, y + 10, name, tone::INK);
            let at = (end as usize + 12).min(area.0 + area.2 - 80);
            sheet.text(at, y + 10, format!("{:.0} kW", 1e-3 * power), tone::INK);
        }
        sheet.text(24, 18, "power now, kW", tone::INK);
        let shares = self.shares();
        let fuel = self.gas_shares()[0].max(1.0);
        let top = 454;
        sheet.text(
            24,
            top - 28,
            format!("{:.2} MJ of fuel burnt so far went into", 1e-6 * fuel),
            tone::INK,
        );
        let area = Area(240, top, 640, 440);
        let axes = Axes {
            x: (0.0, 60.0),
            y: (0.0, 1.0),
            x_ticks: &[0.0, 20.0, 40.0, 60.0],
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        for (i, ((name, colour), energy)) in SHARES.into_iter().zip(shares).enumerate() {
            let share = 100.0 * energy / fuel;
            let y = area.1 + 10 + 53 * i;
            let end = map(share.clamp(0.0, 60.0), 0.0).0;
            sheet.fill(
                Area(area.0, y, (end as usize).saturating_sub(area.0), 36),
                colour,
            );
            sheet.text(24, y + 7, name, tone::INK);
            let at = (end as usize + 12).min(area.0 + area.2 - 80);
            sheet.text(at, y + 7, format!("{share:.1} %"), tone::INK);
        }
        sheet.into_panel("From the fuel to the road")
    }
}

/// Open frame of a car, in the colour of the power that pushes it.
pub fn draw_frame(canvas: &mut Canvas, pose: &Transform) {
    let at = |x: f64, y: f64, z: f64| pose.position + pose.rotation * Vec3::new(x, y - 0.5, z);
    let bar = |canvas: &mut Canvas, a: [f64; 3], b: [f64; 3]| {
        let [a, b] = [a, b].map(|[x, y, z]| at(x, y, z));
        canvas.cylinder(a, b, 0.025, palette::SKY);
        canvas.ball(b, 0.025, palette::SKY);
    };
    for side in [-1.0, 1.0] {
        let post = |x: f64, y: f64, z: f64| [x, y, side * z];
        let line = [
            post(1.70, 0.36, 0.56),
            post(-1.95, 0.36, 0.56),
            post(-1.95, 0.80, 0.56),
            post(-1.35, 0.84, 0.56),
            post(-0.95, 1.36, 0.50),
            post(0.05, 1.36, 0.50),
            post(0.60, 0.88, 0.56),
            post(1.70, 0.74, 0.56),
            post(1.70, 0.36, 0.56),
        ];
        for w in line.windows(2) {
            bar(canvas, w[0], w[1]);
        }
        bar(canvas, post(0.60, 0.88, 0.56), post(0.60, 0.36, 0.56));
    }
    for [x, y, z] in [
        [1.70, 0.36, 0.56],
        [1.70, 0.74, 0.56],
        [0.60, 0.88, 0.56],
        [0.05, 1.36, 0.50],
        [-0.95, 1.36, 0.50],
        [-1.95, 0.80, 0.56],
        [-1.95, 0.36, 0.56],
    ] {
        bar(canvas, [x, y, -z], [x, y, z]);
    }
}

/// Spokes in the rims and a white mark on each tyre, which show how fast the wheels turn.
pub fn draw_spokes(canvas: &mut Canvas, world: &RigidWorld, car: &Machine) {
    let spec = &car.spec;
    for wheel in &car.vehicle.wheels {
        let Ok(w) = world.scene.body_pose(wheel.body) else {
            continue;
        };
        for side in [-1.0, 1.0] {
            let at = |r: f64, a: f64| {
                let out = Vec3::new(r * a.cos(), r * a.sin(), 0.52 * spec.width * side);
                w.position + w.rotation * out
            };
            for k in 0..5 {
                let a = TAU * k as f64 / 5.0;
                let ends = [at(0.0, a), at(0.52 * spec.radius, a)];
                canvas.cylinder(ends[0], ends[1], 0.022, palette::TEAL);
            }
            let ends = [at(0.62 * spec.radius, 0.0), at(0.94 * spec.radius, 0.0)];
            canvas.cylinder(ends[0], ends[1], 0.022, palette::IVORY);
        }
    }
}

impl FuelToWheels {
    /// Everything the power passes, each part in the colour of its bar in the chart.
    fn draw_power(&self, canvas: &mut Canvas, pose: &Transform) {
        const HIGH: f64 = 0.42;
        const AXLE: f64 = 0.31;
        const REAR: f64 = -1.5;
        let at = |x: f64, y: f64, z: f64| pose.position + pose.rotation * Vec3::new(x, y - 0.5, z);
        let block = |canvas: &mut Canvas, middle: [f64; 3], half: [f64; 3], colour| {
            let [x, y, z] = middle;
            let half = Vec3::new(half[0], half[1], half[2]);
            canvas.cuboid(Transform::new(at(x, y, z), pose.rotation), half, colour);
        };
        let Some(power) = &self.car.vehicle.powertrain else {
            return;
        };
        if let (molla_vehicle::EngineModel::Cylinders(engine), Ok(gas)) =
            (&power.driveline.engine, self.gas())
        {
            let stand = Stand {
                at: at(1.12, HIGH, 0.0),
                turn: pose.rotation * Quat::from_rotation_y(FRAC_PI_2),
                legs: 0.0,
                scale: 1.5,
                eye: Vec3::new(
                    YAW.sin() * PITCH.cos(),
                    PITCH.sin(),
                    YAW.cos() * PITCH.cos(),
                ),
                colour: palette::STEEL,
                pistons: palette::AMBER,
                shaft: palette::LIME,
                wheel: 0.13,
            };
            cutaway::whole(canvas, engine, gas, &stand);
        }
        canvas.rod(
            at(0.73, HIGH, 0.0),
            at(0.66, HIGH, 0.0),
            0.17,
            40,
            palette::VIOLET,
        );
        canvas.rod(
            at(0.66, HIGH, 0.0),
            at(0.50, HIGH, 0.0),
            0.05,
            24,
            palette::VIOLET,
        );
        block(
            canvas,
            [0.30, HIGH, 0.0],
            [0.22, 0.12, 0.12],
            palette::VIOLET,
        );
        let (front, rear) = (at(0.10, HIGH, 0.0), at(REAR + 0.12, AXLE, 0.0));
        canvas.rod(front, rear, 0.035, 24, palette::TEAL);
        let along = (rear - front).normalize();
        for share in [0.06, 0.94] {
            let middle = front.lerp(rear, share);
            for k in 0..2 {
                let a = self.turned + 0.5 * TAU * k as f64;
                let turn = Quat::from_axis_angle(along, a) * pose.rotation;
                let mark = Transform::new(middle + turn * Vec3::Y * 0.045, turn);
                canvas.cuboid(mark, Vec3::new(0.04, 0.025, 0.03), palette::GRAPHITE);
            }
        }
        canvas.ball(at(REAR, AXLE, 0.0), 0.14, palette::TEAL);
        for side in [-1.0, 1.0] {
            canvas.rod(
                at(REAR, AXLE, 0.0),
                at(REAR, AXLE, 0.66 * side),
                0.035,
                24,
                palette::TEAL,
            );
            canvas.rod(
                at(1.1, AXLE, 0.45 * side),
                at(1.1, AXLE, 0.66 * side),
                0.03,
                24,
                palette::SKY,
            );
        }
        block(
            canvas,
            [-1.78, 0.52, 0.0],
            [0.12, 0.13, 0.40],
            palette::CORAL,
        );
        canvas.rod(
            at(-1.66, 0.42, -0.36),
            at(0.95, 0.42, -0.36),
            0.014,
            16,
            palette::CORAL,
        );
    }
}

impl Scene for FuelToWheels {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP).ceil().max(1.0);
        let h = dt / steps;
        let before = (self.gas_shares(), self.passed);
        let chassis = index(&self.world, &self.car)?;
        for _ in 0..steps as usize {
            let u = (self.time / 2.5).clamp(0.0, 1.0);
            let input = VehicleInput {
                throttle: 0.35 + 0.65 * u * u * (3.0 - 2.0 * u),
                ..Default::default()
            };
            self.car.vehicle.apply(&mut self.world, input, h)?;
            let (vehicle, passed) = (&mut self.car.vehicle, &mut self.passed);
            let spins: Vec<f64> = vehicle.readout().iter().map(|w| w.spin).collect();
            self.world.step_with_forces(
                h,
                |_, _| false,
                |_, state, h, wrenches| {
                    let speed = |v: &molla_solvers::vehicle::Vehicle| {
                        v.powertrain.as_ref().map_or(0.0, |p| p.state.engine_speed)
                    };
                    let was = speed(vehicle);
                    vehicle.drive(state, h, wrenches)?;
                    let velocity = state.body_qd.host()?[chassis].linear;
                    let push = drag(velocity);
                    wrenches[chassis].linear += push;
                    passed.air -= h * push.dot(velocity);
                    let middle = 0.5 * (was + speed(vehicle));
                    if let Some(p) = &vehicle.powertrain {
                        let ratio = p.driveline.gearbox.ratio(p.state.gear);
                        let taken = p.state.clutch_torque;
                        let axle = 0.5 * (spins[2] + spins[3]);
                        self.turned += h * axle * p.driveline.gearbox.final_drive;
                        let turned = ratio * axle;
                        passed.crank += h * p.state.engine_torque * middle;
                        passed.clutch += h * taken * middle;
                        passed.gears += h * taken * turned;
                        self.gears.take(&p.state.geared, axle, h);
                    }
                    Ok(())
                },
            )?;
            let given = self.car.vehicle.readout();
            let given: f64 = given.iter().map(|w| h * w.drive_torque * w.spin).sum();
            self.passed.wheels += given;
            self.gears.give(given);
            let heading = self.car.heading(&self.world);
            let v = self.car.velocity(&self.world).linear.dot(heading);
            for s in self.world.wheels.samples(&self.world.scene) {
                self.passed.road += s.dt * s.output.force.dot(heading) * v;
            }
            self.time += h;
        }
        let rate = self.engine_speed() / (2.0 * TAU);
        if let Some(p) = &mut self.car.vehicle.powertrain
            && let EngineRun::Cylinders(gas) = &mut p.state.engine
        {
            self.sound.take(gas, rate * gas.chambers.len() as f64);
        }
        let (gas, p) = (self.gas_shares(), self.passed);
        let now = [
            gas[0] - before.0[0],
            gas[1] - before.0[1],
            p.crank - before.1.crank,
            p.wheels - before.1.wheels,
            p.road - before.1.road,
        ];
        let blend = 1.0 - (-dt / 0.1).exp();
        for (mean, energy) in self.power.iter_mut().zip(now) {
            *mean += blend * (energy / dt - *mean);
        }
        if let Some(p) = &self.car.vehicle.powertrain
            && let Gear::Forward(n) = p.state.gear
        {
            self.top_gear = self.top_gear.max(n);
        }
        if let Some(p) = &self.car.vehicle.powertrain {
            self.gears.frame(dt, p.driveline.gearbox.efficiency);
        }
        let up = (self.car.pose(&self.world).rotation * Vec3::Y).y;
        self.lowest_up = self.lowest_up.min(up);
        Ok(())
    }

    fn moments(&self) -> usize {
        ((self.engine_speed() / (30.0 * 0.35)).ceil() as usize).clamp(1, 48)
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        sound::loud(self.sound.film(frames))
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let pose = self.car.pose(&self.world);
        // Close at the engine first, then back until the whole car is in the picture.
        let u = ((self.time - 2.5) / 2.0).clamp(0.0, 1.0);
        let away = u * u * (3.0 - 2.0 * u);
        let along = CLOSE[0] + away * (WIDE[0] - CLOSE[0]);
        let high = CLOSE[1] + away * (WIDE[1] - CLOSE[1]);
        let middle = pose.position + pose.rotation * Vec3::X * along;
        canvas.focus = Some(middle.with_y(high));
        canvas.locked = true;
        let distance = CLOSE[2] * (WIDE[2] / CLOSE[2]).powf(away);
        canvas.camera = Some(camera([0.0; 3], distance, YAW, PITCH));
        draw_road(canvas, pose.position.x);
        canvas.hero(|canvas| {
            self.car.draw_wheels(&self.world, canvas);
            draw_frame(canvas, &pose);
            self.draw_power(canvas, &pose);
            draw_spokes(canvas, &self.world, &self.car);
        });
        canvas.panel_with(|| self.plots());
        canvas.text("real speed");
        let v = self.car.velocity(&self.world).linear.with_y(0.0).length();
        let gear = self.car.vehicle.powertrain.as_ref().map(|p| p.state.gear);
        canvas.text(format!(
            "{:5.1} km/h, gear {}",
            3.6 * v,
            gear.map_or_else(String::new, gear_name)
        ));
        canvas.text(format!(
            "engine {:4.0} rpm",
            self.engine_speed() * 60.0 / TAU
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.gas()?.stored().is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let gearbox = self.car.vehicle.powertrain.as_ref();
        let gears = gearbox.map(|p| self.gears.checks(p.driveline.gearbox.efficiency));
        let [fuel, work, friction, exhaust, wall] = self.gas_shares();
        let kept = self.gas().map_or(f64::NAN, |g| g.stored() - self.stored);
        let p = self.passed;
        let percent = |a: f64, b: f64| 100.0 * (a / b - 1.0).abs();
        let sum: f64 = self.shares().iter().sum::<f64>() + kept;
        vec![
            Check::at_most(
                "firing in the sound / turns of the shaft",
                self.sound.off_beat(self.sound.time(), 0.2, 1.0),
                1.0,
                "%",
            ),
            Check::at_most(
                "gas: work + exhaust + walls + kept / fuel",
                percent(work + exhaust + wall + kept, fuel),
                0.1,
                "%",
            ),
            Check::at_most(
                "crankshaft energy / work - friction",
                percent(p.crank, work - friction),
                1.0,
                "%",
            ),
            Check::at_most(
                "motion of the car / work of road force and air",
                percent(self.motion(), p.road - p.air),
                1.5,
                "%",
            ),
            Check::at_most(
                "coasting from 90 to 75 km/h / drag formulas",
                100.0 * (coast_down().unwrap_or(f64::NAN) - 1.0).abs(),
                2.0,
                "%",
            ),
            Check::at_most("all shares / fuel energy", percent(sum, fuel), 1.0, "%"),
            Check::at_least("share that moves the car", self.motion() / fuel, 0.15, ""),
            Check::at_most("share that moves the car", self.motion() / fuel, 0.35, ""),
            Check::at_least("highest gear", self.top_gear as f64, 3.0, ""),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
        ]
        .into_iter()
        .chain(gears.into_iter().flatten())
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Processor time this thread has used, µs.
    fn used() -> f64 {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `t` is a valid place for the result.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
        1e6 * t.tv_sec as f64 + 1e-3 * t.tv_nsec as f64
    }

    /// Prints the cost of the car per call, on the thread that steps it:
    /// `cargo test --release -p molla-examples draw_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn draw_cost() {
        use crate::engines::{diesel_pto, engine_layouts};
        use crate::harness::framing::Subject;
        for spec in [&SPEC, &diesel_pto::SPEC, &engine_layouts::SPEC] {
            let mut scene = (spec.build)().unwrap();
            for _ in 0..10 {
                scene.step(1.0 / 30.0 / scene.slowdown()).unwrap();
            }
            let time = |work: &mut dyn FnMut()| {
                let start = std::time::Instant::now();
                (0..20).for_each(|_| work());
                50.0 * start.elapsed().as_secs_f64()
            };
            let draw = |repeats: bool| {
                let mut canvas = Canvas {
                    repeats,
                    ..Default::default()
                };
                scene.draw(&mut canvas);
                canvas
            };
            let canvas = draw(false);
            let mut camera = canvas.camera.unwrap_or(spec.view.at(0.0));
            camera.target = canvas.focus.unwrap_or(camera.target);
            let frame = || {
                (
                    Subject::of(&camera, &canvas),
                    Subject::hero(&camera, &canvas),
                )
            };
            println!(
                "{}: {} triangles, draw {:.1} ms, without panel {:.1} ms, framing {:.1} ms",
                spec.name,
                canvas.triangles.len(),
                time(&mut || drop(draw(false))),
                time(&mut || drop(draw(true))),
                time(&mut || drop(frame()))
            );
        }
    }

    /// `cargo test --release -p molla-examples shown_numbers -- --ignored --nocapture`
    #[test]
    #[ignore = "prints what the engine films show"]
    fn shown_numbers() {
        use crate::engines::{diesel_pto, engine_cycle, engine_layouts, engine_rotary};
        for spec in [
            &engine_cycle::SPEC,
            &engine_rotary::SPEC,
            &engine_layouts::SPEC,
            &diesel_pto::SPEC,
        ] {
            let mut scene = (spec.build)().unwrap();
            for frame in 0..(30.0 * spec.seconds) as usize {
                if frame % 120 == 60 {
                    let mut canvas = Canvas::default();
                    scene.draw(&mut canvas);
                    let labels = canvas.panels.iter().flat_map(|p| p.labels.iter());
                    let words: Vec<_> = labels
                        .map(|l| l.text.as_str())
                        .chain(canvas.hud.iter().map(String::as_str))
                        .filter(|t| t.len() > 5 && t.contains(|c: char| c.is_ascii_digit()))
                        .collect();
                    println!(
                        "{} {:4.1}: {}",
                        spec.name,
                        frame as f64 / 30.0,
                        words.join(" | ")
                    );
                }
                let moments = scene.moments().max(1);
                for _ in 0..moments {
                    scene
                        .step(1.0 / 30.0 / scene.slowdown() / moments as f64)
                        .unwrap();
                }
            }
        }
    }

    /// `cargo test --release -p molla-examples live_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn live_cost() {
        let car = |engine: usize| -> Result<(RigidWorld, Machine)> {
            let slider = Slider {
                bore: 0.086,
                stroke: 0.086,
                rod: 0.143,
            };
            let crank = layouts::inline_four(0.096);
            let crank = Crankshaft::new(slider, MovingMasses::light(&slider), crank)?;
            let mut line = car_driveline();
            let petrol = CombustionEngine::petrol(crank);
            match engine {
                0 => {}
                1 => line.engine = petrol.into(),
                _ => line.engine = petrol.live().into(),
            }
            let mut world = RigidWorld::new()?;
            car::wheel_ground(&mut world, Vec3::new(900.0, 0.0, 50.0), 1.0, None)?;
            let mut car = car::build(&mut world, car_spec(mf_tyre), Vec3::new(-600.0, 0.0, 0.0))?;
            car.vehicle = car
                .vehicle
                .clone()
                .with_driveline(line, Gear::Forward(1), true)?;
            car.settle(&mut world, 1.0)?;
            Ok((world, car))
        };
        let input = VehicleInput {
            throttle: 1.0,
            ..Default::default()
        };
        println!("us per call, of it in the engine and drive line; speed after 10 s, km/h");
        let names = ["torque curve", "0.5 degrees", "1.5 degrees"];
        for (engine, name) in names.into_iter().enumerate() {
            for rate in [1000, 480, 240, 120, 60] {
                let steps = 10 * rate;
                let mut best = vec![[f64::INFINITY; 2]; steps];
                let mut speed = 0.0;
                for _ in 0..3 {
                    let (mut world, mut car) = car(engine).expect("car");
                    for best in &mut best {
                        let h = 1.0 / rate as f64;
                        let mut inside = 0.0;
                        let clock = used();
                        car.vehicle.apply(&mut world, input, h).expect("inputs");
                        let vehicle = &mut car.vehicle;
                        world
                            .step_with_forces(
                                h,
                                |_, _| false,
                                |_, state, h, wrenches| {
                                    let clock = used();
                                    vehicle.drive(state, h, wrenches)?;
                                    inside += used() - clock;
                                    Ok(())
                                },
                            )
                            .expect("step");
                        let all = used() - clock;
                        if all < best[0] {
                            *best = [all, inside];
                        }
                    }
                    speed = 3.6 * car.velocity(&world).linear.length();
                }
                best.sort_by(|a, b| a[0].total_cmp(&b[0]));
                let ([middle, inside], [slowest, _]) = (best[steps / 2], best[steps - 1]);
                println!(
                    "{name:<13}{rate:>5} calls/s: median {middle:7.1} ({inside:6.1}), slowest {slowest:7.1}, {:5.1} % of real time, {speed:6.2}",
                    1e-4 * middle * rate as f64
                );
            }
        }
    }
}
