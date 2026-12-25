use super::car_slalom::{car_driveline, car_spec};
use crate::harness::car::{self, Machine, SkidMarks};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{
    Clutch, Coupling, Gear, MagicFormula, MfCoefficients, TireModel, TorqueConverter, TorqueCurve,
};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "car_converter",
    about: "Rear-drive automatic car with a torque converter and lock-up clutch: a brake stall test, then a launch through the gears (molla-vehicle Coupling::Converter, WheelForces).",
    look_for: "held on its brakes at full throttle the engine settles at the converter stall speed and the rear wheels get 2.1 times the impeller torque; released, the car pulls away, the speed ratio climbs through each upshift and the lock-up clutch closes the last few percent of slip.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 14.0, 2.2, 0.4)),
    seconds: 14.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 4;
const STALL: [f64; 2] = [0.5, 3.0];
const STALL_RATIO: f64 = 2.1;
const C0: f64 = 4.2e-3;
const LOCKUP: [f64; 2] = [250.0, 320.0];

fn mf_tyre(radius: f64, _load: f64) -> Arc<dyn TireModel> {
    Arc::new(MagicFormula::new(
        MfCoefficients::car_205_60r15().scaled(radius, 4000.0),
    ))
}

fn converter() -> TorqueConverter {
    TorqueConverter {
        impeller: TorqueCurve::new(vec![
            [0.0, C0],
            [0.6, 4.0e-3],
            [0.85, 2.7e-3],
            [1.0, 0.0],
            [1.1, -5.0e-3],
        ])
        .expect("impeller curve"),
        torque_ratio: TorqueCurve::new(vec![[0.0, STALL_RATIO], [0.85, 1.0], [1.2, 1.0]])
            .expect("torque ratio"),
        lockup: Some(Clutch {
            stiffness: 60.0,
            capacity: 600.0,
            engage: LOCKUP,
        }),
    }
}

struct Converter {
    world: RigidWorld,
    car: Machine,
    marks: SkidMarks,
    time: f64,
    stall_speed: f64,
    stall: [f64; 2],
    speed_ratio: f64,
    turbine: f64,
    start: Vec3,
    lowest_up: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(400.0, 0.0, 400.0), 1.0, None)?;
    let spec = car::MachineSpec {
        brake_torque: 8000.0,
        ..car_spec(mf_tyre)
    };
    let mut car = car::build(&mut world, spec, Vec3::new(-150.0, 0.0, 0.0))?;
    let line = molla_vehicle::Driveline {
        coupling: Coupling::Converter(converter()),
        ..car_driveline()
    };
    let engine = line.engine.clone();
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(line, Gear::Forward(1), true)?;
    car.settle(&mut world, 0.5)?;
    let (mut lo, mut hi) = (engine.idle, engine.redline);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if engine.torque(mid, 1.0) > C0 * mid * mid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let start = car.pose(&world).position;
    Ok(Box::new(Converter {
        world,
        car,
        marks: SkidMarks::default(),
        time: 0.0,
        stall_speed: 0.5 * (lo + hi),
        stall: [0.0; 2],
        speed_ratio: 0.0,
        turbine: 0.0,
        start,
        lowest_up: 1.0,
    }))
}

impl Converter {
    fn input(&self) -> VehicleInput {
        if self.time < STALL[1] {
            let throttle = ((self.time - STALL[0]) / 0.5).clamp(0.0, 1.0);
            return VehicleInput {
                throttle,
                brake: 1.0,
                ..Default::default()
            };
        }
        let u = ((self.time - STALL[1]) / 4.0).clamp(0.0, 1.0);
        VehicleInput {
            throttle: 0.3 + 0.7 * u * u * (3.0 - 2.0 * u),
            ..Default::default()
        }
    }

    /// Engine speed, gearbox input speed and the driveline readout.
    fn shafts(&self) -> Option<(f64, f64, f64, f64)> {
        let p = self.car.vehicle.powertrain.as_ref()?;
        let r = self.car.vehicle.readout();
        let ratio = p.driveline.gearbox.ratio(p.state.gear);
        let turbine = ratio * 0.5 * (r[2].spin + r[3].spin);
        let drive = r[2].drive_torque + r[3].drive_torque;
        let multiplied = drive / (ratio * p.driveline.gearbox.efficiency * p.state.clutch_torque);
        Some((
            p.state.engine_speed,
            turbine,
            p.state.clutch_torque,
            multiplied,
        ))
    }
}

impl Scene for Converter {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let input = self.input();
            self.car.vehicle.step(&mut self.world, input, h)?;
            self.time += h;
        }
        self.marks.record(&self.world, 0.07);
        if let Some((engine, turbine, _, multiplied)) = self.shafts() {
            if self.time < STALL[1] {
                self.stall = [engine, multiplied];
            }
            self.speed_ratio = turbine / engine.max(1e-9);
            self.turbine = turbine;
        }
        let pose = self.car.pose(&self.world);
        self.lowest_up = self.lowest_up.min((pose.rotation * Vec3::Y).y);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let at = self.car.pose(&self.world).position;
        canvas.focus = Some(at.with_y(0.6));
        let tile = 6.0;
        let (i0, j0) = ((at.x / tile).floor() as i64, (at.z / tile).floor() as i64);
        for i in i0 - 6..=i0 + 6 {
            for j in j0 - 5..=j0 + 5 {
                let (x, z) = (i as f64 * tile, j as f64 * tile);
                let shade = if (i + j) % 2 == 0 { 0.62 } else { 0.68 };
                canvas.quad(
                    [
                        Vec3::new(x, 0.0, z),
                        Vec3::new(x + tile, 0.0, z),
                        Vec3::new(x + tile, 0.0, z + tile),
                        Vec3::new(x, 0.0, z + tile),
                    ],
                    Vec3::new(x + 0.5 * tile, -1.0, z + 0.5 * tile),
                    palette::mix(palette::GRAPHITE, palette::STEEL, shade),
                );
            }
        }
        self.marks.draw(canvas, 0.2);
        self.car.draw(&self.world, canvas, palette::SKY);
        self.car.draw_forces(&self.world, canvas, 1.0 / 2500.0);
        let phase = if self.time < STALL[1] {
            "stall test: brakes on, full throttle"
        } else {
            "launch"
        };
        let speed = self.car.velocity(&self.world).linear.with_y(0.0).length();
        canvas.text(format!(
            "t {:5.2} s   {phase}   speed {speed:5.2} m/s",
            self.time
        ));
        if let (Some((engine, turbine, pump, multiplied)), Some(p)) =
            (self.shafts(), self.car.vehicle.powertrain.as_ref())
        {
            let rpm = 60.0 / std::f64::consts::TAU;
            canvas.text(format!(
                "gear {:?}  engine {:5.0} rpm  turbine {:5.0} rpm  speed ratio {:4.2}",
                p.state.gear,
                engine * rpm,
                turbine * rpm,
                turbine / engine.max(1e-9)
            ));
            canvas.text(format!(
                "impeller {pump:5.0} N m  wheel / impeller torque {multiplied:4.2}  stall {:5.0} rpm (closed form {:5.0})",
                self.stall[0] * rpm,
                self.stall_speed * rpm
            ));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let stall = self.stall[0] / self.stall_speed;
        let multiplied = self.stall[1] / STALL_RATIO;
        let travelled = (self.car.pose(&self.world).position - self.start)
            .with_y(0.0)
            .length();
        vec![
            Check::at_least("stall speed / converter stall", stall, 0.995, ""),
            Check::at_most("stall speed / converter stall (upper)", stall, 1.005, ""),
            Check::at_least("stall wheel torque / TR(0) impeller", multiplied, 0.99, ""),
            Check::at_most(
                "stall wheel torque / TR(0) impeller (upper)",
                multiplied,
                1.01,
                "",
            ),
            Check::at_least("turbine speed at the end", self.turbine, LOCKUP[1], "rad/s"),
            Check::at_least("speed ratio at the end", self.speed_ratio, 0.97, ""),
            Check::at_least("distance driven", travelled, 50.0, "m"),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
        ]
    }
}
