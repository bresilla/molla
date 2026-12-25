use crate::harness::car::{self, Machine, MachineSpec, SkidMarks};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{
    Clutch, Coupling, DiffNode, Differential, Driveline, Engine, Gear, Gearbox, MagicFormula,
    MfCoefficients, TireModel, TorqueCurve,
};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "car_slalom",
    about: "Rear-drive car with Magic Formula 6.1 tyres weaving through a cone slalom at 13 m/s (molla-vehicle driveline, Ackermann steering, WheelForces).",
    look_for: "the car threads every gate at about 0.8 g; force arrows turn from green to red and dark tyre marks appear as the slip angles near the tyre peak at each direction change.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 15.0, 2.35, 0.42)),
    seconds: 12.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const SPEED: f64 = 13.0;
const START: f64 = 0.0;
const FIRST_GATE: f64 = 24.0;
const SPACING: f64 = 17.0;
const GATES: usize = 6;
const AMPLITUDE: f64 = 1.4;
const LOOKAHEAD: f64 = 7.0;
const SUBSTEPS: usize = 4;

fn mf_tyre(radius: f64, _load: f64) -> Arc<dyn TireModel> {
    Arc::new(MagicFormula::new(
        MfCoefficients::car_205_60r15().scaled(radius, 4000.0),
    ))
}

pub fn car_spec(tyre: car::Tyre) -> MachineSpec {
    MachineSpec {
        chassis_mass: 1200.0,
        body_half: Vec3::new(2.0, 0.3, 0.82),
        cabin: true,
        wheel_mass: 20.0,
        wheel_inertia: 1.0,
        radius: 0.31,
        width: 0.21,
        wheelbase: 2.6,
        com_ahead: 1.5,
        com_height: 0.5,
        track: 1.5,
        tyre,
        brake_torque: 3000.0,
    }
}

pub fn car_driveline() -> Driveline {
    Driveline {
        engine: Engine {
            curve: TorqueCurve::new(vec![[0.0, 150.0], [325.0, 300.0], [650.0, 240.0]])
                .expect("torque curve"),
            inertia: 0.25,
            idle: 90.0,
            redline: 650.0,
            drag: 0.08,
        },
        coupling: Coupling::Clutch(Clutch {
            stiffness: 60.0,
            capacity: 600.0,
            engage: [100.0, 180.0],
        }),
        gearbox: Gearbox {
            forward: vec![3.6, 2.2, 1.5, 1.1, 0.9],
            reverse: 3.3,
            final_drive: 3.9,
            efficiency: 0.95,
            shift_up: 560.0,
            shift_down: 220.0,
            shift_time: 0.4,
        },
        diff: DiffNode::axle(Differential::Open, 2, 3),
        pto: None,
    }
}

/// Lateral position of the slalom line at `x`; gates sit at its extremes.
fn line(x: f64) -> f64 {
    if x < FIRST_GATE - 0.5 * SPACING {
        return 0.0;
    }
    AMPLITUDE * (std::f64::consts::PI * (x - FIRST_GATE + 0.5 * SPACING) / SPACING).sin()
}

fn gate(i: usize) -> f64 {
    FIRST_GATE + i as f64 * SPACING
}

struct Slalom {
    world: RigidWorld,
    car: Machine,
    marks: SkidMarks,
    time: f64,
    steer: f64,
    sides: Vec<Option<f64>>,
    peak_lateral: f64,
    lowest_up: f64,
    peak_mu: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(400.0, 0.0, 400.0), 1.0, None)?;
    let mut car = car::build(&mut world, car_spec(mf_tyre), Vec3::new(START, 0.0, 0.0))?;
    car.vehicle = car
        .vehicle
        .clone()
        .with_driveline(car_driveline(), Gear::Forward(2), true)?;
    car.settle(&mut world, 0.5)?;
    car.launch(&mut world, SPEED)?;
    let tyre = MagicFormula::new(MfCoefficients::car_205_60r15().scaled(0.31, 4000.0));
    let peak_mu = (1..200)
        .map(|i| {
            let s = molla_vehicle::TireSlip {
                alpha: i as f64 * 0.002,
                ..molla_vehicle::TireSlip::rolling(3000.0, SPEED)
            };
            tyre.forces(&s).fy.abs() / 3000.0
        })
        .fold(0.0, f64::max);
    Ok(Box::new(Slalom {
        world,
        car,
        marks: SkidMarks::default(),
        time: 0.0,
        steer: 0.0,
        sides: vec![None; GATES],
        peak_lateral: 0.0,
        lowest_up: 1.0,
        peak_mu,
    }))
}

impl Slalom {
    fn control(&mut self) -> VehicleInput {
        let pose = self.car.pose(&self.world);
        let heading = self
            .car
            .heading(&self.world)
            .with_y(0.0)
            .normalize_or(Vec3::X);
        let rear = pose.position - heading * self.car.spec.com_ahead;
        let x = rear.x + LOOKAHEAD;
        let to = (Vec3::new(x, 0.0, line(x)) - rear.with_y(0.0)).normalize_or(heading);
        let alpha = heading.cross(to).y.atan2(heading.dot(to));
        let steer = (2.0 * self.car.spec.wheelbase * alpha.sin() / LOOKAHEAD).atan();
        self.steer = steer;
        let v = self.car.velocity(&self.world).linear.with_y(0.0).length();
        VehicleInput {
            throttle: (0.5 * (SPEED - v)).clamp(0.0, 1.0),
            brake: (0.3 * (v - SPEED - 0.5)).clamp(0.0, 1.0),
            steer,
            ..Default::default()
        }
    }
}

impl Scene for Slalom {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let input = self.control();
            self.car.vehicle.step(&mut self.world, input, h)?;
            self.time += h;
        }
        self.marks.record(&self.world, 0.07);
        let pose = self.car.pose(&self.world);
        let v = self.car.velocity(&self.world);
        self.peak_lateral = self
            .peak_lateral
            .max((v.linear.with_y(0.0).length() * v.angular.y).abs());
        self.lowest_up = self.lowest_up.min((pose.rotation * Vec3::Y).y);
        for (i, side) in self.sides.iter_mut().enumerate() {
            if side.is_none() && pose.position.x >= gate(i) {
                *side = Some(pose.position.z);
            }
        }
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
        for i in 0..GATES {
            let base = Vec3::new(gate(i), 0.0, 0.0);
            canvas.cylinder(base, base + Vec3::Y * 0.7, 0.16, palette::AMBER);
            canvas.cylinder(
                base + Vec3::Y * 0.3,
                base + Vec3::Y * 0.42,
                0.17,
                palette::IVORY,
            );
        }
        let path: Vec<Vec3> = (0..240)
            .map(|k| {
                let x = START + k as f64 * 0.6;
                Vec3::new(x, 0.01, line(x))
            })
            .collect();
        canvas.polyline(
            &path,
            0.03,
            palette::mix(palette::SKY, palette::GRAPHITE, 0.4),
        );
        self.car.draw(&self.world, canvas, palette::CORAL);
        self.car.draw_forces(&self.world, canvas, 1.0 / 2500.0);
        let v = self.car.velocity(&self.world);
        let speed = v.linear.with_y(0.0).length();
        canvas.text(format!("speed          {speed:6.2} m/s"));
        canvas.text(format!(
            "lateral accel  {:6.2} m/s2   steer {:5.1} deg",
            speed * v.angular.y,
            self.steer.to_degrees()
        ));
        let r = self.car.vehicle.readout();
        let slips = self.car.wheel_slips(&self.world);
        canvas.text(format!(
            "slip angle deg  FL {:5.1} FR {:5.1} RL {:5.1} RR {:5.1}",
            slips[0].1.to_degrees(),
            slips[1].1.to_degrees(),
            slips[2].1.to_degrees(),
            slips[3].1.to_degrees()
        ));
        if let Some(p) = &self.car.vehicle.powertrain {
            canvas.text(format!(
                "gear {:?}  engine {:5.0} rpm  drive {:5.0} {:5.0} N m",
                p.state.gear,
                p.state.engine_speed * 60.0 / std::f64::consts::TAU,
                r[2].drive_torque,
                r[3].drive_torque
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
        let threaded = self
            .sides
            .iter()
            .enumerate()
            .filter(|(i, side)| {
                side.is_some_and(|z| {
                    let want = if i % 2 == 0 { 1.0 } else { -1.0 };
                    z * want > 0.4
                })
            })
            .count();
        vec![
            Check::at_least(
                "gates threaded on alternate sides",
                threaded as f64,
                GATES as f64,
                "",
            ),
            Check::at_most(
                "peak lateral accel / (peak MF friction g)",
                self.peak_lateral / (self.peak_mu * car::G),
                1.05,
                "",
            ),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.9, ""),
        ]
    }
}
