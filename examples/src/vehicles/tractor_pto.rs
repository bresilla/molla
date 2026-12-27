use super::car_slalom::gear_name;
use super::tractor_pull::{tractor_driveline, tractor_spec};
use crate::harness::car::{self, Machine};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{Driveline, Gear, Pto};

pub const SPEC: Spec = Spec {
    name: "tractor_pto",
    about: "A parked tractor spins up its mowing drum from the engine, then mows away in first gear.",
    look_for: "with the PTO off the engine runs to its governed top speed; as the PTO clutch closes over 2 s it slips at its rising capacity while the drum spins up and pulls the engine down, then locks at the speed where the engine curve meets the drum load; in first gear the tractor creeps at that engine speed's road speed while the drum keeps cutting and the mown swath grows behind it as a pale green strip.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 7.9, -1.05, 0.40)),
    seconds: 12.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 4;
const PTO: Pto = Pto {
    ratio: 3.6,
    efficiency: 0.95,
    stiffness: 400.0,
    capacity: 1200.0,
};
const CUT: f64 = 42.0;
const DRUM_INERTIA: f64 = 10.0;
const ENGAGE: [f64; 2] = [1.0, 3.0];
const MEASURE: f64 = 5.5;

struct Mower {
    world: RigidWorld,
    tractor: Machine,
    drum: BodyHandle,
    joint: JointHandle,
    time: f64,
    start: Vec3,
    angle: f64,
    spin: f64,
    worst_cap: f64,
    slipping: usize,
    parked: Option<[f64; 3]>,
    road: Vec<f64>,
    lowest_up: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(300.0, 0.0, 300.0), 1.0, None)?;
    let mut tractor = car::build(&mut world, tractor_spec(), Vec3::ZERO)?;
    let at = Vec3::new(-1.6, 0.55, 0.0);
    let drum = rigid::body(
        &mut world,
        Transform::from_translation(at),
        180.0,
        Vec3::new(12.0, 12.0, DRUM_INERTIA),
    )?;
    let joint = rigid::joint(
        &mut world,
        Some(tractor.chassis),
        drum,
        JointType::Revolute,
        at,
        Vec3::Z,
    )?;
    let line = Driveline {
        pto: Some(PTO),
        ..tractor_driveline()
    };
    tractor.vehicle = tractor
        .vehicle
        .clone()
        .with_driveline(line, Gear::Neutral, false)?
        .with_pto(joint)?;
    tractor.settle(&mut world, 0.5)?;
    let start = tractor.pose(&world).position;
    Ok(Box::new(Mower {
        world,
        tractor,
        drum,
        joint,
        time: 0.0,
        start,
        angle: 0.0,
        spin: 0.0,
        worst_cap: 0.0,
        slipping: 0,
        parked: None,
        road: Vec::new(),
        lowest_up: 1.0,
    }))
}

/// Engine speed where the full-throttle curve meets a locked PTO clutch
/// driving the load `CUT w` on its drum, by bisection.
fn balance(line: &Driveline) -> f64 {
    let gain = 1.0 / (1.0 / PTO.stiffness + PTO.ratio * PTO.ratio * PTO.efficiency / CUT);
    let Some(engine) = line.engine.curve() else {
        return f64::NAN;
    };
    let (mut lo, mut hi) = (engine.idle, engine.redline);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if engine.torque(mid, 1.0) > gain * mid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

impl Mower {
    fn engagement(&self) -> f64 {
        ((self.time - ENGAGE[0]) / (ENGAGE[1] - ENGAGE[0])).clamp(0.0, 1.0)
    }

    fn engine_speed(&self) -> f64 {
        self.tractor
            .vehicle
            .powertrain
            .as_ref()
            .map_or(0.0, |p| p.state.engine_speed)
    }
}

impl Scene for Mower {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        if self.time >= MEASURE
            && let Some(power) = &mut self.tractor.vehicle.powertrain
            && power.state.gear == Gear::Neutral
        {
            power.state.gear = Gear::Forward(1);
        }
        let index = |b: BodyHandle| self.world.scene.body_index(b).map(|i| i.index());
        let (drum, frame) = (index(self.drum), index(self.tractor.chassis));
        let (Some(drum), Some(frame)) = (drum, frame) else {
            return Ok(());
        };
        for _ in 0..SUBSTEPS {
            let engaged = self.engagement();
            let input = VehicleInput {
                throttle: 1.0,
                pto: engaged,
                ..Default::default()
            };
            self.tractor.vehicle.apply(&mut self.world, input, h)?;
            let vehicle = &mut self.tractor.vehicle;
            let (mut spin, mut held, mut driven) = (0.0, 0.0, 0.0);
            self.world.step_with_forces(
                h,
                |_, _| false,
                |_, state, h, wrenches| {
                    let poses = state.body_q.host()?;
                    let twists = state.body_qd.host()?;
                    let axle = poses[drum].rotation * Vec3::Z;
                    spin = (twists[drum].angular - twists[frame].angular).dot(axle);
                    wrenches[drum].angular -= axle * (CUT * spin);
                    wrenches[frame].angular += axle * (CUT * spin);
                    let most = engaged * PTO.capacity;
                    held += h * most * PTO.ratio * PTO.passing(most, spin);
                    driven += h;
                    vehicle.drive(state, h, wrenches)
                },
            )?;
            self.spin = spin;
            self.angle += spin * h;
            self.time += h;
            if held > 0.0 {
                let over = self.tractor.vehicle.pto_torque().abs() * driven / held - 1.0;
                self.worst_cap = self.worst_cap.max(over);
                if over > -1e-9 {
                    self.slipping += 1;
                }
            }
        }
        if self.parked.is_none() && self.time >= MEASURE - 1e-9 {
            self.parked = Some([
                self.engine_speed(),
                self.tractor.vehicle.pto_torque(),
                self.spin,
            ]);
        }
        if self.time > MEASURE + 3.0 {
            let v = self
                .tractor
                .velocity(&self.world)
                .linear
                .with_y(0.0)
                .length();
            let wheel = self.engine_speed() / tractor_driveline().gearbox.ratio(Gear::Forward(1));
            self.road.push(v / (wheel * self.tractor.spec.radius));
        }
        let up = (self.tractor.pose(&self.world).rotation * Vec3::Y).y;
        self.lowest_up = self.lowest_up.min(up);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let at = self.tractor.pose(&self.world).position;
        canvas.focus = Some(at.with_y(0.8) - Vec3::X * 1.5);
        let cut = self.start.x - 1.6;
        let mown = at.x - 1.6;
        if mown > cut {
            car::paint_strip(
                canvas,
                Vec3::new(cut, 0.0, -1.0),
                Vec3::new(mown, 0.0, 1.0),
                palette::mix(palette::LIME, palette::IVORY, 0.35),
            );
        }
        canvas.hero(|canvas| {
            self.tractor.draw(&self.world, canvas, palette::LIME);
            if let Ok((hub, _)) = rigid::joint_anchors(&self.world, self.joint) {
                let pose = self.world.scene.body_pose(self.drum).unwrap_or_default();
                let axis = pose.rotation * Vec3::Z;
                canvas.cylinder(hub - axis * 1.0, hub + axis * 1.0, 0.22, palette::VIOLET);
                for k in 0..6 {
                    let phase = self.angle + k as f64 * std::f64::consts::TAU / 6.0;
                    let arm = Quat::from_axis_angle(axis, phase) * Vec3::X;
                    let z = -0.9 + 0.36 * k as f64;
                    canvas.cylinder(
                        hub + axis * z,
                        hub + axis * z + arm * 0.3,
                        0.035,
                        palette::CORAL,
                    );
                }
                canvas.cylinder(hub, hub + Vec3::new(1.2, 0.25, 0.0), 0.05, palette::AMBER);
            }
        });
        let rpm = 60.0 / std::f64::consts::TAU;
        let v = self
            .tractor
            .velocity(&self.world)
            .linear
            .with_y(0.0)
            .length();
        if let Some(p) = &self.tractor.vehicle.powertrain {
            canvas.text(format!(
                "gear {}   {v:4.2} m/s   mower clutch {:3.0} % closed",
                gear_name(p.state.gear),
                100.0 * self.engagement()
            ));
            canvas.text(format!(
                "engine {:4.0} rpm, predicted with the drum {:4.0} rpm",
                p.state.engine_speed * rpm,
                balance(&tractor_driveline()) * rpm
            ));
        }
        canvas.text(format!(
            "drum {:4.0} rpm   cutting {:4.1} kW",
            self.spin * rpm,
            CUT * self.spin * self.spin / 1e3
        ));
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
        let line = tractor_driveline();
        let engine = balance(&line);
        let gain = 1.0 / (1.0 / PTO.stiffness + PTO.ratio * PTO.ratio * PTO.efficiency / CUT);
        let torque = PTO.ratio * PTO.efficiency * gain * engine;
        let [speed, pto, drum] = self.parked.unwrap_or([0.0; 3]);
        let road = self.road.iter().sum::<f64>() / self.road.len().max(1) as f64;
        let travelled = (self.tractor.pose(&self.world).position - self.start).length();
        vec![
            Check::at_least("parked engine / PTO balance", speed / engine, 0.999, ""),
            Check::at_most(
                "parked engine / PTO balance (upper)",
                speed / engine,
                1.001,
                "",
            ),
            Check::at_least("PTO torque / locked clutch torque", pto / torque, 0.999, ""),
            Check::at_most(
                "PTO torque / locked clutch torque (upper)",
                pto / torque,
                1.001,
                "",
            ),
            Check::at_least(
                "drum speed / torque over cut load",
                drum * CUT / pto.max(1.0),
                0.999,
                "",
            ),
            Check::at_most(
                "drum speed / torque over cut load (upper)",
                drum * CUT / pto.max(1.0),
                1.001,
                "",
            ),
            Check::at_most("PTO torque over engaged capacity", self.worst_cap, 1e-9, ""),
            Check::at_least(
                "substeps with the PTO clutch slipping at capacity",
                self.slipping as f64,
                1.0,
                "",
            ),
            Check::at_least("ground speed / first-gear road speed", road, 0.97, ""),
            Check::at_most(
                "ground speed / first-gear road speed (upper)",
                road,
                1.01,
                "",
            ),
            Check::at_least("distance mown", travelled, 5.0, "m"),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
        ]
    }
}
