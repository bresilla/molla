use super::car_slalom::{car_driveline, car_spec};
use crate::harness::car::{self, Machine, SkidMarks};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_solvers::wheel_forces::FrictionGrid;
use molla_vehicle::{BrushTire, DiffNode, Differential, Gear, TireModel};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "diff_split_mu",
    about: "Three rear-drive cars launching with their left wheels on ice (mu 0.1) and right wheels on asphalt (mu 1.0): open, limited-slip (bias 3) and locked differentials (molla-vehicle driveline, WheelForces friction grid).",
    look_for: "the open-diff car spins its ice wheel and creeps at the ice limit, the limited-slip car pulls twice as hard, and the locked car leaves a dark mark on both sides and runs away while steering against the yaw from the uneven grip.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 30.0, 2.3, 0.5)),
    seconds: 5.0,
    budget: BUDGET,
    gpu: false,
    build,
};

const ICE: f64 = 0.1;
const ASPHALT: f64 = 1.0;
const LANE: f64 = 6.0;
const LOOKAHEAD: f64 = 6.0;
const SUBSTEPS: usize = 4;
const WINDOW: [f64; 2] = [0.75, 2.25];

fn tyre(radius: f64, load: f64) -> Arc<dyn TireModel> {
    Arc::new(BrushTire::from_slip_stiffness(
        radius,
        load,
        0.1 * radius,
        12.0,
        9.0,
        1.0,
    ))
}

struct Run {
    name: &'static str,
    car: Machine,
    lane: f64,
    /// Drive force per rear-axle load at the traction limit.
    mu: f64,
    speeds: [Option<f64>; 2],
    colour: Color32,
}

struct Split {
    world: RigidWorld,
    runs: Vec<Run>,
    marks: SkidMarks,
    time: f64,
    lowest_up: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let grid = FrictionGrid {
        origin: [-50.0, -1.5 * LANE],
        cell_size: [400.0, 0.5 * LANE],
        cols: 1,
        rows: 6,
        values: vec![ICE, ASPHALT, ICE, ASPHALT, ICE, ASPHALT],
    };
    car::wheel_ground(&mut world, Vec3::new(300.0, 0.0, 300.0), 1.0, Some(grid))?;
    let mut runs = Vec::new();
    for (k, (name, kind, mu, colour)) in [
        ("open", Differential::Open, ICE, palette::SKY),
        (
            "limited slip",
            Differential::LimitedSlip {
                preload: 0.0,
                bias: 3.0,
            },
            0.5 * ICE * (1.0 + 3.0),
            palette::AMBER,
        ),
        (
            "locked",
            Differential::Locked,
            0.5 * (ICE + ASPHALT),
            palette::CORAL,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let lane = (k as f64 - 1.0) * LANE;
        let mut car = car::build(&mut world, car_spec(tyre), Vec3::new(0.0, 0.0, lane))?;
        let mut driveline = car_driveline();
        driveline.diff = DiffNode::axle(kind, 2, 3);
        car.vehicle = car
            .vehicle
            .clone()
            .with_driveline(driveline, Gear::Forward(1), false)?;
        runs.push(Run {
            name,
            car,
            lane,
            mu,
            speeds: [None; 2],
            colour,
        });
    }
    for run in &mut runs {
        run.car.settle(&mut world, 0.5)?;
    }
    Ok(Box::new(Split {
        world,
        runs,
        marks: SkidMarks::default(),
        time: 0.0,
        lowest_up: 1.0,
    }))
}

impl Run {
    /// Pure pursuit back to the lane centre line.
    fn steer(&self, world: &RigidWorld) -> f64 {
        let pose = self.car.pose(world);
        let rear = pose.transform_point(Vec3::new(-self.car.spec.com_ahead, 0.0, 0.0));
        let target = Vec3::new(rear.x + LOOKAHEAD, 0.0, self.lane);
        let heading = self.car.heading(world);
        let to = (target - rear).with_y(0.0);
        let alpha = heading.cross(to).y.atan2(heading.dot(to));
        (2.0 * self.car.spec.wheelbase * alpha.sin()).atan2(to.length())
    }

    /// Closed-form launch acceleration at the traction limit with rear load transfer.
    fn expected(&self) -> f64 {
        let spec = &self.car.spec;
        let rear = 2.0 * spec.wheel_load(false);
        let rolling = spec.total_mass() + 2.0 * spec.wheel_inertia / (spec.radius * spec.radius);
        self.mu * rear / (rolling * (1.0 - self.mu * spec.com_height / spec.wheelbase))
    }

    fn measured(&self) -> f64 {
        match self.speeds {
            [Some(a), Some(b)] => (b - a) / (WINDOW[1] - WINDOW[0]),
            _ => 0.0,
        }
    }
}

impl Scene for Split {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            for run in &mut self.runs {
                let input = VehicleInput {
                    throttle: 1.0,
                    steer: run.steer(&self.world),
                    ..Default::default()
                };
                run.car.vehicle.apply(&mut self.world, input, h)?;
            }
            let runs = &mut self.runs;
            self.world.step_with_forces(
                h,
                |_, _| false,
                |_, state, h, wrenches| {
                    for run in runs.iter_mut() {
                        run.car.vehicle.drive(state, h, wrenches)?;
                    }
                    Ok(())
                },
            )?;
            self.time += h;
            for run in &mut self.runs {
                let v = run.car.velocity(&self.world).linear.x;
                for (slot, at) in run.speeds.iter_mut().zip(WINDOW) {
                    if slot.is_none() && self.time >= at {
                        *slot = Some(v);
                    }
                }
                let up = run.car.pose(&self.world).rotation * Vec3::Y;
                self.lowest_up = self.lowest_up.min(up.y);
            }
        }
        self.marks.record(&self.world, 0.3);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let centre = self
            .runs
            .iter()
            .map(|r| r.car.pose(&self.world).position)
            .fold(Vec3::ZERO, |a, b| a + b)
            / self.runs.len() as f64;
        canvas.focus = Some(Vec3::new(centre.x + 4.0, 0.5, 0.0));
        let (x0, x1) = (-20.0, 80.0);
        for (k, mu) in [ICE, ASPHALT, ICE, ASPHALT, ICE, ASPHALT]
            .iter()
            .enumerate()
        {
            let z0 = -1.5 * LANE + k as f64 * 0.5 * LANE;
            let z1 = z0 + 0.5 * LANE;
            let colour = if *mu < 0.5 {
                palette::mix(palette::SKY, palette::IVORY, 0.65)
            } else {
                palette::mix(palette::GRAPHITE, palette::STEEL, 0.35)
            };
            canvas.quad(
                [
                    Vec3::new(x0, 0.0, z0),
                    Vec3::new(x1, 0.0, z0),
                    Vec3::new(x1, 0.0, z1),
                    Vec3::new(x0, 0.0, z1),
                ],
                Vec3::new(0.5 * (x0 + x1), -1.0, 0.5 * (z0 + z1)),
                colour,
            );
        }
        self.marks.draw(canvas, 0.18);
        for run in &self.runs {
            run.car.draw(&self.world, canvas, run.colour);
            run.car.draw_forces(&self.world, canvas, 1.0 / 2000.0);
        }
        canvas.text(format!("t {:4.2} s", self.time));
        for run in &self.runs {
            let v = run.car.velocity(&self.world).linear.x;
            let r = run.car.vehicle.readout();
            canvas.text(format!(
                "{:12}  speed {:5.2} m/s  drive L {:5.0} R {:5.0} N m  spin L {:5.1} R {:5.1} rad/s",
                run.name, v, r[2].drive_torque, r[3].drive_torque, r[2].spin, r[3].spin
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
        let mut checks = Vec::new();
        for run in &self.runs {
            let ratio = run.measured() / run.expected();
            checks.push(Check::at_least(
                format!("{} launch accel / closed form", run.name),
                ratio,
                0.92,
                "",
            ));
            checks.push(Check::at_most(
                format!("{} launch accel / closed form (upper)", run.name),
                ratio,
                1.08,
                "",
            ));
        }
        checks.push(Check::at_least(
            "lowest chassis up.y",
            self.lowest_up,
            0.9,
            "",
        ));
        checks
    }
}
