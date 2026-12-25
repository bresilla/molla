use super::car_slalom::{car_driveline, car_spec};
use crate::harness::car::{self, Machine, SkidMarks};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_solvers::wheel_forces::FrictionGrid;
use molla_vehicle::{BrushTire, DiffNode, Differential, Gear, TireModel};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "diff_split_mu",
    about: "Rear-drive cars launching with their left wheels on ice (mu 0.1) and right wheels on asphalt (mu 1.0) on a throttle that holds the rear slip: open, limited-slip (bias 3) and locked differentials with a driver counter-steering to hold the heading, and an open and a locked car with no driver (molla-vehicle driveline, WheelForces friction grid).",
    look_for: "the open-diff car spins its ice wheel and creeps at the ice limit, the limited-slip car pulls twice as hard, and the locked car leaves a dark mark on both sides and pulls hardest while its driver counter-steers against the yaw; without a driver the open car still runs straight, but the locked car yaws toward the ice side.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 40.0, 2.3, 0.5)),
    seconds: 5.0,
    budget: BUDGET,
    gpu: false,
    build,
};

const ICE: f64 = 0.1;
const ASPHALT: f64 = 1.0;
const LANE: f64 = 6.0;
const SUBSTEPS: usize = 4;
const WINDOW: [f64; 2] = [0.75, 2.25];
const SLIP_TARGET: f64 = 0.5;
const SLIP_BAND: f64 = 0.3;
const YAW_GAIN: f64 = 3.0;
const LANE_GAIN: f64 = 0.05;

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
    /// Forward share of the rear friction once both rear tyres slide.
    share: f64,
    driver: bool,
    speeds: [Option<f64>; 2],
    /// Heading at the start and the end of the window.
    yaws: [f64; 2],
    colour: Color32,
}

struct Split {
    world: RigidWorld,
    runs: Vec<Run>,
    marks: SkidMarks,
    time: f64,
    lowest_up: f64,
}

/// Forward share of two sliding rear tyres whose friction differs by side:
/// with no lateral acceleration and no yaw acceleration the rear axle carries
/// the lateral force that balances the yaw moment of the uneven drive, so both
/// forces tilt by `tan theta = (mu_r - mu_l) / (mu_r + mu_l) * track / (2 L)`.
fn sliding_share(left: f64, right: f64, track: f64, wheelbase: f64) -> f64 {
    let tilt = (right - left) / (right + left) * track / (2.0 * wheelbase);
    tilt.atan().cos()
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let grid = FrictionGrid {
        origin: [-50.0, -2.5 * LANE],
        cell_size: [400.0, 0.5 * LANE],
        cols: 1,
        rows: 10,
        values: [ICE, ASPHALT].repeat(5),
    };
    car::wheel_ground(&mut world, Vec3::new(300.0, 0.0, 300.0), 1.0, Some(grid))?;
    let spec = car_spec(tyre);
    let locked_share = sliding_share(ICE, ASPHALT, spec.track, spec.wheelbase);
    let limited = Differential::LimitedSlip {
        preload: 0.0,
        bias: 3.0,
    };
    let mut runs = Vec::new();
    for (k, (name, kind, mu, share, driver, colour)) in [
        (
            "locked, no driver",
            Differential::Locked,
            0.5 * (ICE + ASPHALT),
            locked_share,
            false,
            palette::ROSE,
        ),
        (
            "open, no driver",
            Differential::Open,
            ICE,
            1.0,
            false,
            palette::TEAL,
        ),
        ("open", Differential::Open, ICE, 1.0, true, palette::SKY),
        (
            "limited slip",
            limited,
            0.5 * ICE * (1.0 + 3.0),
            1.0,
            true,
            palette::AMBER,
        ),
        (
            "locked",
            Differential::Locked,
            0.5 * (ICE + ASPHALT),
            locked_share,
            true,
            palette::CORAL,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let lane = (k as f64 - 2.0) * LANE;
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
            share,
            driver,
            speeds: [None; 2],
            yaws: [0.0; 2],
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
    /// Heading of the car from the lane direction, positive toward +z.
    fn heading(&self, world: &RigidWorld) -> f64 {
        let ahead = self.car.heading(world);
        ahead.z.atan2(ahead.x)
    }

    /// Counter-steer that holds the heading along the lane, with a weak pull
    /// back to the lane centre; no steering without a driver.
    fn steer(&self, world: &RigidWorld) -> f64 {
        if !self.driver {
            return 0.0;
        }
        let drift = self.car.pose(world).position.z - self.lane;
        YAW_GAIN * (self.heading(world) + LANE_GAIN * drift)
    }

    /// Throttle that backs off once both rear wheels slip past the target.
    fn throttle(&self) -> f64 {
        let r = self.car.vehicle.readout();
        let slip = r[2].slip_ratio.min(r[3].slip_ratio);
        (1.0 - (slip - SLIP_TARGET) / SLIP_BAND).clamp(0.0, 1.0)
    }

    /// Closed-form launch acceleration at the traction limit with rear load transfer.
    fn expected(&self) -> f64 {
        let spec = &self.car.spec;
        let rear = 2.0 * spec.wheel_load(false);
        let rolling = spec.total_mass() + 2.0 * spec.wheel_inertia / (spec.radius * spec.radius);
        let mu = self.mu * self.share;
        mu * rear / (rolling * (1.0 - mu * spec.com_height / spec.wheelbase))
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
                    throttle: run.throttle(),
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
                let heading = run.heading(&self.world);
                for ((slot, yaw), at) in run.speeds.iter_mut().zip(&mut run.yaws).zip(WINDOW) {
                    if slot.is_none() && self.time >= at {
                        *slot = Some(v);
                        *yaw = heading;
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
        for k in 0..10 {
            let z0 = -2.5 * LANE + k as f64 * 0.5 * LANE;
            let z1 = z0 + 0.5 * LANE;
            let colour = if k % 2 == 0 {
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
                "{:18}  speed {:5.2} m/s  heading {:+6.1} deg  steer {:+5.1} deg  slip L {:4.2} R {:4.2}",
                run.name,
                v,
                run.heading(&self.world).to_degrees(),
                run.steer(&self.world).to_degrees(),
                r[2].slip_ratio,
                r[3].slip_ratio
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
        for run in self.runs.iter().filter(|r| r.driver) {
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
            checks.push(Check::at_most(
                format!("{} heading change over the window", run.name),
                (run.yaws[1] - run.yaws[0]).abs().to_degrees(),
                1.0,
                "deg",
            ));
        }
        for run in self.runs.iter().filter(|r| !r.driver) {
            let toward_ice = -run.yaws[1].to_degrees();
            checks.push(if run.share < 1.0 {
                Check::at_least(
                    format!("{} heading toward the ice at the window end", run.name),
                    toward_ice,
                    5.0,
                    "deg",
                )
            } else {
                Check::at_most(
                    format!("{} |heading| at the window end", run.name),
                    toward_ice.abs(),
                    0.5,
                    "deg",
                )
            });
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
