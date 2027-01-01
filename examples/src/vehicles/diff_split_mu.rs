use super::car_slalom::{car_driveline, car_spec};
use crate::harness::car::{self, Machine, MachineSpec, SkidMarks};
use crate::harness::prelude::*;
use molla_solvers::vehicle::{VehicleInput, WheelReadout};
use molla_solvers::wheel_forces::FrictionGrid;
use molla_vehicle::{BrushTire, DiffNode, Differential, Gear, TireModel};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "diff_split_mu",
    about: "Five cars launch with their left wheels on ice; only the differentials and drivers differ.",
    look_for: "the open-diff car spins its ice wheel and creeps at the ice limit, the limited-slip car pulls twice as hard, and the locked car leaves a dark mark on both sides and pulls hardest while its driver counter-steers against the yaw and it crabs toward the grippy tiles; without a driver the open car still runs straight, but the locked car yaws toward the ice side.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 28.0, 2.3, 0.42)),
    seconds: 5.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const ICE: f64 = 0.1;
const ASPHALT: f64 = 1.0;
const LANE: f64 = 6.0;
const SUBSTEPS: usize = 4;
const WINDOW: [f64; 2] = [1.1, 2.25];
const SLIP_TARGET: f64 = 0.4;
const SLIP_GAIN: [f64; 2] = [3.0, 20.0];
const YAW_GAIN: [f64; 3] = [4.0, 12.0, 0.8];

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
    kind: Differential,
    driver: bool,
    /// Integral parts of the throttle and steer controllers.
    integral: [f64; 2],
    speeds: [Option<f64>; 2],
    /// Heading at the start and the end of the window.
    yaws: [f64; 2],
    /// Largest heading magnitude within the window.
    widest: f64,
    /// Time integral of the slower rear wheel's slip and the time it spans.
    held: [f64; 2],
    /// Lowest engine speed over the redline within the window.
    lowest_engine: f64,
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
        origin: [-50.0, -2.5 * LANE],
        cell_size: [400.0, 0.5 * LANE],
        cols: 1,
        rows: 10,
        values: [ICE, ASPHALT].repeat(5),
    };
    car::wheel_ground(&mut world, Vec3::new(300.0, 0.0, 300.0), 1.0, Some(grid))?;
    let limited = Differential::LimitedSlip {
        preload: 0.0,
        bias: 3.0,
    };
    let mut runs = Vec::new();
    for (k, (name, kind, driver, colour)) in [
        (
            "locked, no driver",
            Differential::Locked,
            false,
            palette::ROSE,
        ),
        ("open, no driver", Differential::Open, false, palette::TEAL),
        ("open", Differential::Open, true, palette::SKY),
        ("limited slip", limited, true, palette::AMBER),
        ("locked", Differential::Locked, true, palette::CORAL),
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
            kind,
            driver,
            integral: [0.0; 2],
            speeds: [None; 2],
            yaws: [0.0; 2],
            widest: 0.0,
            held: [0.0; 2],
            lowest_engine: f64::INFINITY,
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

/// Chassis mass moment that moves load between the axles per unit acceleration.
fn load_moment(spec: &MachineSpec) -> f64 {
    spec.chassis_mass * spec.com_height
}

/// Total mass plus the spin inertia of the free-rolling front wheels.
fn rolling_mass(spec: &MachineSpec) -> f64 {
    spec.total_mass() + 2.0 * spec.wheel_inertia / (spec.radius * spec.radius)
}

/// Launch of an open or limited-slip axle with the ice wheel sliding and the
/// engine held in its governor band, so the carrier speed stays fixed: the ice
/// wheel spins down as the asphalt wheel spins up, and both spin inertias take
/// drive torque from the asphalt wheel, `(1 + B) J a / R^2` for torque bias `B`.
fn biased_launch(spec: &MachineSpec, bias: f64) -> f64 {
    let rear = 2.0 * spec.wheel_load(false);
    let mu = 0.5 * ICE * (1.0 + bias);
    let spin = (1.0 + bias) * spec.wheel_inertia / (spec.radius * spec.radius);
    mu * rear / (rolling_mass(spec) + spin - mu * load_moment(spec) / spec.wheelbase)
}

/// Launch of a locked axle with both rear tyres sliding at slip ratio `slip`
/// and the heading held. The rear forces tilt by `beta` so the rear axle
/// carries the side force that, taken by the front axle, cancels the yaw of
/// the uneven drive: `tan beta = (mu_r - mu_l) / (mu_r + mu_l) t / (2 L)`. A
/// sliding tyre's force runs along its slip velocity, so the car crabs at
/// `gamma = atan(slip tan beta)`; the front wheels, steered to the crab, drag
/// the side force times `tan gamma` along the lane.
fn locked_launch(spec: &MachineSpec, slip: f64) -> f64 {
    let wheelbase = spec.wheelbase;
    let tilt = ((ASPHALT - ICE) / (ASPHALT + ICE) * spec.track / (2.0 * wheelbase)).atan();
    let crab = (slip * tilt.tan()).atan();
    let forward = (ICE + ASPHALT) * (tilt.cos() - tilt.sin() * crab.tan());
    forward * spec.wheel_load(false)
        / (rolling_mass(spec) - 0.5 * forward * load_moment(spec) / wheelbase)
}

impl Run {
    /// Heading of the car from the lane direction, positive toward +z.
    fn heading(&self, world: &RigidWorld) -> f64 {
        let ahead = self.car.heading(world);
        ahead.z.atan2(ahead.x)
    }

    /// Slip ratio of the slower rear wheel, over a ground speed floored at
    /// half a metre per second so it also reads at standstill.
    fn slip(&self) -> f64 {
        let r = self.car.vehicle.readout();
        let slip = |w: &WheelReadout| {
            (w.spin * self.car.spec.radius - w.ground_speed) / w.ground_speed.abs().max(0.5)
        };
        slip(&r[2]).min(slip(&r[3]))
    }

    /// Throttle and steer for this substep: a PI throttle that holds the
    /// slower rear wheel at the slip target, and a PI counter-steer that holds
    /// the heading along the lane; no steering without a driver.
    fn control(&mut self, world: &RigidWorld, h: f64) -> [f64; 2] {
        let error = SLIP_TARGET - self.slip();
        let throttle = (SLIP_GAIN[0] * error + self.integral[0]).clamp(0.0, 1.0);
        self.integral[0] = (self.integral[0] + SLIP_GAIN[1] * error * h).clamp(0.0, 1.0);
        if !self.driver {
            return [throttle, 0.0];
        }
        let heading = self.heading(world);
        let rate = -self.car.velocity(world).angular.y;
        self.integral[1] += YAW_GAIN[1] * heading * h;
        let steer = YAW_GAIN[0] * heading + self.integral[1] + YAW_GAIN[2] * rate;
        [throttle, steer]
    }

    /// Closed-form launch acceleration at the traction limit.
    fn expected(&self) -> f64 {
        let spec = &self.car.spec;
        match self.kind {
            Differential::Open => biased_launch(spec, 1.0),
            Differential::LimitedSlip { bias, .. } => biased_launch(spec, bias),
            Differential::Locked => locked_launch(spec, SLIP_TARGET),
        }
    }

    /// Relative band on the closed form, wider for the locked axle.
    fn band(&self) -> f64 {
        match self.kind {
            Differential::Locked => 0.015,
            _ => 0.01,
        }
    }

    fn measured(&self) -> f64 {
        match self.speeds {
            [Some(a), Some(b)] => (b - a) / (WINDOW[1] - WINDOW[0]),
            _ => 0.0,
        }
    }

    fn engine_speed(&self) -> f64 {
        self.car
            .vehicle
            .powertrain
            .as_ref()
            .map_or(0.0, |p| p.state.engine_speed / p.driveline.engine.redline())
    }
}

impl Scene for Split {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            for run in &mut self.runs {
                let [throttle, steer] = run.control(&self.world, h);
                let input = VehicleInput {
                    throttle,
                    steer,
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
                run.car.track_forces(&self.world, h);
                let v = run.car.velocity(&self.world).linear.x;
                let heading = run.heading(&self.world);
                for ((slot, yaw), at) in run.speeds.iter_mut().zip(&mut run.yaws).zip(WINDOW) {
                    if slot.is_none() && self.time >= at {
                        *slot = Some(v);
                        *yaw = heading;
                    }
                }
                if (WINDOW[0]..WINDOW[1]).contains(&self.time) {
                    run.lowest_engine = run.lowest_engine.min(run.engine_speed());
                    run.widest = run.widest.max(heading.abs());
                    run.held[0] += run.slip() * h;
                    run.held[1] += h;
                }
                let up = run.car.pose(&self.world).rotation * Vec3::Y;
                self.lowest_up = self.lowest_up.min(up.y);
            }
        }
        self.marks.record(&self.world, 0.3);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let spots: Vec<Vec3> = self
            .runs
            .iter()
            .map(|r| r.car.pose(&self.world).position)
            .collect();
        let n = spots.len() as f64;
        let centre = spots.iter().sum::<Vec3>() / n;
        let spread = spots
            .iter()
            .map(|p| (*p - centre).with_y(0.0).length_squared())
            .sum::<f64>();
        canvas.focus = Some(Vec3::new(centre.x + 1.0, 0.5, centre.z));
        if let View::Fixed(view) = SPEC.view {
            let distance = 2.8 * (spread / n).sqrt() + 2.0;
            canvas.camera = Some(crate::render::draw::Camera { distance, ..view });
        }
        for k in (0..10).step_by(2) {
            let z0 = -2.5 * LANE + k as f64 * 0.5 * LANE;
            car::paint_strip(
                canvas,
                Vec3::new(-20.0, 0.0, z0),
                Vec3::new(80.0, 0.0, z0 + 0.5 * LANE),
                palette::mix(palette::SKY, palette::IVORY, 0.5),
            );
        }
        self.marks.draw(canvas, 0.18);
        for run in &self.runs {
            canvas.hero(|canvas| run.car.draw(&self.world, canvas, run.colour));
            run.car.draw_forces(canvas, 1.0 / 2000.0);
        }
        canvas.text(format!(
            "blue strips are ice with grip {ICE}, the bare tiles grip {ASPHALT}"
        ));
        let rows = [
            ("pink", "locked axle, not steered"),
            ("teal", "open differential, not steered"),
            ("blue", "open differential, steered"),
            ("amber", "limited-slip differential, steered"),
            ("red", "locked axle, steered"),
        ];
        for (run, (hue, label)) in self.runs.iter().zip(rows) {
            let v = run.car.velocity(&self.world).linear.x;
            let r = run.car.vehicle.readout();
            let pull = (r[2].drive_torque + r[3].drive_torque) / run.car.spec.radius;
            canvas.text(format!(
                "{hue:5}  {label:34}  {v:5.2} m/s   pull {:4.2} kN",
                1e-3 * pull
            ));
        }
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
        let mut checks = Vec::new();
        for run in self.runs.iter().filter(|r| r.driver) {
            let ratio = run.measured() / run.expected();
            let band = run.band();
            checks.push(Check::at_least(
                format!("{} launch accel / closed form", run.name),
                ratio,
                1.0 - band,
                "",
            ));
            checks.push(Check::at_most(
                format!("{} launch accel / closed form (upper)", run.name),
                ratio,
                1.0 + band,
                "",
            ));
            checks.push(Check::at_most(
                format!("{} largest |heading| in the window", run.name),
                run.widest.to_degrees(),
                1.0,
                "deg",
            ));
            if run.kind == Differential::Locked {
                checks.push(Check::at_most(
                    format!("{} mean rear slip off its target", run.name),
                    (run.held[0] / run.held[1] - SLIP_TARGET).abs(),
                    0.02,
                    "",
                ));
            }
            if run.kind != Differential::Locked {
                checks.push(Check::at_least(
                    format!("{} lowest engine speed / redline", run.name),
                    run.lowest_engine,
                    0.95,
                    "",
                ));
            }
        }
        for run in self.runs.iter().filter(|r| !r.driver) {
            let toward_ice = -run.yaws[1].to_degrees();
            checks.push(if run.kind == Differential::Locked {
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
