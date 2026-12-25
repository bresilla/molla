use crate::harness::car::{self, Machine, MachineSpec, SkidMarks};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{
    BrushTire, Clutch, Coupling, DiffNode, Differential, Driveline, Engine, Gear, Gearbox, Output,
    TireModel, TorqueCurve,
};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "tractor_pull",
    about: "Four-wheel-drive tractor with locked differentials dragging a 3.5 t trailer on locked brush tyres across a field (molla-vehicle driveline, drawbar on two ball joints).",
    look_for: "the tractor pulls away in first gear with its tyres slipping a few percent; the trailer's locked wheels slide and leave dark marks, and the drawbar pull settles at the trailer tyres' sliding friction under their load.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 18.0, 2.2, 0.42)),
    seconds: 12.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const TRAILER_MU: f64 = 0.6;
const HITCH_HEIGHT: f64 = 0.8;
const SUBSTEPS: usize = 4;

fn lug(radius: f64, load: f64) -> Arc<dyn TireModel> {
    Arc::new(BrushTire::from_slip_stiffness(
        radius,
        load,
        0.12 * radius,
        10.0,
        8.0,
        0.85,
    ))
}

fn trailer_tyre(radius: f64, load: f64) -> Arc<dyn TireModel> {
    Arc::new(BrushTire::from_slip_stiffness(
        radius,
        load,
        0.1 * radius,
        10.0,
        8.0,
        TRAILER_MU,
    ))
}

pub fn tractor_spec() -> MachineSpec {
    MachineSpec {
        chassis_mass: 5200.0,
        body_half: Vec3::new(1.9, 0.45, 0.6),
        cabin: true,
        wheel_mass: 90.0,
        wheel_inertia: 14.0,
        radius: 0.75,
        width: 0.5,
        wheelbase: 2.8,
        com_ahead: 1.2,
        com_height: 1.1,
        track: 2.0,
        tyre: lug,
        brake_torque: 0.0,
    }
}

fn trailer_spec() -> MachineSpec {
    MachineSpec {
        chassis_mass: 3300.0,
        body_half: Vec3::new(1.6, 0.45, 0.95),
        cabin: false,
        wheel_mass: 50.0,
        wheel_inertia: 4.0,
        radius: 0.45,
        width: 0.35,
        wheelbase: 2.4,
        com_ahead: 1.2,
        com_height: 0.6,
        track: 1.8,
        tyre: trailer_tyre,
        brake_torque: 2.0e4,
    }
}

pub fn tractor_driveline() -> Driveline {
    let axle = |l, r| Output::Diff(Box::new(DiffNode::axle(Differential::Locked, l, r)));
    Driveline {
        engine: Engine {
            curve: TorqueCurve::new(vec![[0.0, 400.0], [130.0, 800.0], [240.0, 650.0]])
                .expect("torque curve"),
            inertia: 1.2,
            idle: 85.0,
            redline: 240.0,
            drag: 0.4,
        },
        coupling: Coupling::Clutch(Clutch {
            stiffness: 400.0,
            capacity: 1600.0,
            engage: [90.0, 130.0],
        }),
        gearbox: Gearbox {
            forward: vec![4.5, 2.8, 1.8],
            reverse: 4.5,
            final_drive: 18.0,
            efficiency: 0.9,
            shift_up: 230.0,
            shift_down: 100.0,
            shift_time: 1.0,
        },
        diff: DiffNode::new(Differential::Locked, axle(0, 1), axle(2, 3)),
        pto: None,
    }
}

struct Pull {
    world: RigidWorld,
    tractor: Machine,
    trailer: Machine,
    hitch: JointHandle,
    eye: JointHandle,
    marks: SkidMarks,
    start: Vec3,
    pull: f64,
    limit: f64,
    pulls: Vec<f64>,
    limits: Vec<f64>,
    slips: Vec<f64>,
    clutch: Vec<f64>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(300.0, 0.0, 300.0), 1.0, None)?;
    let rear = Vec3::ZERO;
    let mut tractor = car::build(&mut world, tractor_spec(), rear)?;
    tractor.vehicle =
        tractor
            .vehicle
            .clone()
            .with_driveline(tractor_driveline(), Gear::Forward(1), false)?;
    let spec = trailer_spec();
    let hitch_at = rear + Vec3::new(-1.3, HITCH_HEIGHT, 0.0);
    let eye_at = hitch_at - Vec3::X * 2.2;
    let trailer_axle = Vec3::new(eye_at.x - spec.wheelbase - 0.9, 0.0, 0.0);
    let trailer = car::build(&mut world, spec, trailer_axle)?;
    let drawbar = rigid::body(
        &mut world,
        Transform::from_translation(0.5 * (hitch_at + eye_at)),
        30.0,
        Vec3::new(0.5, 10.0, 10.0),
    )?;
    let hitch = rigid::joint(
        &mut world,
        Some(tractor.chassis),
        drawbar,
        JointType::Ball,
        hitch_at,
        Vec3::X,
    )?;
    let eye = rigid::joint(
        &mut world,
        Some(drawbar),
        trailer.chassis,
        JointType::Ball,
        eye_at,
        Vec3::X,
    )?;
    world.set_reaction_readout(true)?;
    tractor.settle(&mut world, 0.5)?;
    let start = tractor.pose(&world).position;
    Ok(Box::new(Pull {
        world,
        tractor,
        trailer,
        hitch,
        eye,
        marks: SkidMarks::default(),
        start,
        pull: 0.0,
        limit: 0.0,
        pulls: Vec::new(),
        limits: Vec::new(),
        slips: Vec::new(),
        clutch: Vec::new(),
    }))
}

impl Scene for Pull {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        let mut load = Vec3::ZERO;
        for _ in 0..SUBSTEPS {
            let drive = VehicleInput {
                throttle: 1.0,
                ..Default::default()
            };
            let braked = VehicleInput {
                brake: 1.0,
                ..Default::default()
            };
            self.tractor.vehicle.apply(&mut self.world, drive, h)?;
            self.trailer.vehicle.apply(&mut self.world, braked, h)?;
            let tractor = &mut self.tractor.vehicle;
            self.world.step_with_forces(
                h,
                |_, _| false,
                |_, state, h, wrenches| tractor.drive(state, h, wrenches),
            )?;
            if let Some(power) = &self.tractor.vehicle.powertrain {
                self.clutch.push(power.state.clutch_torque);
            }
            load += self
                .world
                .joint_reaction(self.eye)
                .map_or(Vec3::ZERO, |r| r.child.linear)
                / SUBSTEPS as f64;
        }
        self.pull = load.x;
        self.limit = TRAILER_MU * (self.trailer.spec.total_mass() * car::G - load.y);
        self.pulls.push(self.pull);
        self.limits.push(self.limit);
        self.marks.record(&self.world, 0.5);
        let slips = self.tractor.wheel_slips(&self.world);
        self.slips
            .push(slips.iter().map(|s| s.0).sum::<f64>() / slips.len() as f64);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let at = self.tractor.pose(&self.world).position;
        canvas.focus = Some(at.with_y(0.8) - Vec3::X * 3.5);
        let row = 0.75;
        let (x0, x1) = (at.x - 35.0, at.x + 25.0);
        for k in -14..=14 {
            let z = k as f64 * row;
            let colour = if k % 2 == 0 {
                palette::mix(palette::SAND, palette::BRICK, 0.35)
            } else {
                palette::mix(palette::LIME, palette::GRAPHITE, 0.45)
            };
            canvas.quad(
                [
                    Vec3::new(x0, 0.0, z - 0.5 * row),
                    Vec3::new(x1, 0.0, z - 0.5 * row),
                    Vec3::new(x1, 0.0, z + 0.5 * row),
                    Vec3::new(x0, 0.0, z + 0.5 * row),
                ],
                Vec3::new(at.x, -1.0, z),
                colour,
            );
        }
        self.marks.draw(canvas, 0.3);
        self.tractor.draw(&self.world, canvas, palette::LIME);
        self.trailer.draw(&self.world, canvas, palette::STEEL);
        self.tractor.draw_forces(&self.world, canvas, 1.0 / 6000.0);
        self.trailer.draw_forces(&self.world, canvas, 1.0 / 6000.0);
        if let (Ok((hitch, _)), Ok((eye, _))) = (
            rigid::joint_anchors(&self.world, self.hitch),
            rigid::joint_anchors(&self.world, self.eye),
        ) {
            canvas.cylinder(hitch, eye, 0.06, palette::AMBER);
            canvas.ball(hitch, 0.1, palette::AMBER);
            canvas.ball(eye, 0.1, palette::AMBER);
        }
        let v = self.tractor.velocity(&self.world).linear.x;
        canvas.text(format!(
            "speed {v:5.2} m/s   travelled {:5.1} m",
            at.x - self.start.x
        ));
        canvas.text(format!(
            "drawbar pull {:6.1} kN   trailer tyres mu (m g - lift) {:6.1} kN",
            self.pull / 1e3,
            self.limit / 1e3
        ));
        let slips = self.tractor.wheel_slips(&self.world);
        canvas.text(format!(
            "tractor slip ratio  FL {:5.2} FR {:5.2} RL {:5.2} RR {:5.2}",
            slips[0].0, slips[1].0, slips[2].0, slips[3].0
        ));
        if let Some(p) = &self.tractor.vehicle.powertrain {
            canvas.text(format!(
                "engine {:5.0} rpm  clutch {:5.0} N m  gear {:?}",
                p.state.engine_speed * 60.0 / std::f64::consts::TAU,
                p.state.clutch_torque,
                p.state.gear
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
        let late = |v: &[f64]| {
            let tail = &v[v.len() / 2..];
            tail.iter().sum::<f64>() / tail.len().max(1) as f64
        };
        let travelled = self.tractor.pose(&self.world).position.x - self.start.x;
        let ratio = late(&self.pulls) / late(&self.limits).max(1.0);
        let clutch = &self.clutch[self.clutch.len() / 2..];
        let jump = clutch
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f64::max);
        let steadiness = jump / late(&self.clutch).abs().max(1.0);
        vec![
            Check::at_least("distance pulled", travelled, 12.0, "m"),
            Check::at_least("mean drawbar pull / mu (m g - lift)", ratio, 0.98, ""),
            Check::at_most(
                "mean drawbar pull / mu (m g - lift) (upper)",
                ratio,
                1.02,
                "",
            ),
            Check::at_most("mean tractor slip ratio", late(&self.slips), 0.15, ""),
            Check::at_most("clutch torque step change / mean", steadiness, 0.02, ""),
        ]
    }
}
