use super::car_slalom::car_spec;
use crate::harness::car::{self, Machine};
use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_core::WorldId;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::RigidScene;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{BrushTire, TireModel};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const SPEC: Spec = Spec {
    name: "car_fleet_gpu",
    about: "Sixty-four cars, each in its own world, leave one spot together and drive on one GPU.",
    look_for: "all cars start on top of each other heading away from the camera, then fan out into 64 circles of their own size and speed, crossing through each other because no world sees another. The HUD gives the real-time factor of the whole fleet and the worst gap of any world to the same car stepped alone on the CPU.",
    view: View::Fixed(camera(
        [0.0, 0.0, 0.0],
        80.0,
        -std::f64::consts::FRAC_PI_2,
        0.9,
    )),
    seconds: 12.0,
    limits: Limits {
        build_budget: 1500.0,
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const WORLDS: usize = 64;
const SUBSTEPS: usize = 8;
/// Frames the cars settle on their tyres before the launch.
const SETTLE: usize = 30;
/// Cap and gain of the rear wheels' cruise motors.
const DRIVE_TORQUE: f64 = 400.0;
const DRIVE_GAIN: f64 = 2000.0;
/// Lateral accelerations the planned circles ask of the tyres (m/s^2).
const LATERAL: [f64; 4] = [2.5, 4.0, 5.5, 7.0];
/// Worlds also stepped alone on the GPU, to show no other world changes them.
const LONE: [usize; 2] = [0, WORLDS - 1];
/// Seconds of trail drawn behind each car.
const TRAIL: f64 = 4.0;
/// Unit roundoff of the device's f32 state.
const DEVICE_U: f64 = f32::EPSILON as f64 / 2.0;

/// Steer angle and cruise speed of world `k`: circles of 5 to 20.5 m to either side, each at
/// one of four lateral accelerations.
fn plan(k: usize, wheelbase: f64) -> (f64, f64) {
    let side = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
    let i = k / 2;
    let radius = 5.0 + 0.5 * i as f64;
    let speed = (LATERAL[i % 4] * radius).sqrt();
    (side * (wheelbase / radius).atan(), speed)
}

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

/// One frame of one car as the checks compare it.
struct Reading {
    position: Vec3,
    velocity: Vec3,
    /// Slip ratio and slip angle of each wheel.
    slips: Vec<f64>,
    /// Horizontal centre of mass of all the car's bodies, and its velocity.
    centre: [Vec3; 2],
    /// Largest horizontal acceleration of the centre the frame's tyre forces give.
    grip: f64,
    /// Largest distance from the origin and speed of any of the car's bodies.
    reach: [f64; 2],
}

impl Reading {
    /// Squared gaps in chassis position, chassis velocity and wheel slips.
    fn gaps(&self, other: &Reading) -> [f64; 3] {
        let slip = self
            .slips
            .iter()
            .zip(&other.slips)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        [
            (self.position - other.position).length_squared(),
            (self.velocity - other.velocity).length_squared(),
            slip,
        ]
    }
}

/// Cars of the worlds `members`, scene world `slot` holding the car of fleet world `members[slot]`.
struct Fleet {
    world: RigidWorld,
    cars: Vec<Machine>,
    members: Vec<usize>,
}

impl Fleet {
    fn new(engine: Option<Arc<Engine>>, members: &[usize]) -> Result<Self> {
        let mut world = match engine {
            Some(engine) => RigidWorld::from_scene_gpu(RigidScene::new()?, engine)?,
            None => RigidWorld::new()?,
        };
        world.solver.substeps = SUBSTEPS;
        car::wheel_ground(&mut world, Vec3::new(200.0, 0.0, 200.0), 1.0, None)?;
        let cars = (0..members.len())
            .map(|slot| car::build_in(&mut world, WorldId(slot as u32), car_spec(tyre), Vec3::ZERO))
            .collect::<Result<_>>()?;
        let mut fleet = Self {
            world,
            cars,
            members: members.to_vec(),
        };
        for _ in 0..SETTLE {
            fleet.step(1.0 / 60.0, false)?;
        }
        for (car, &k) in fleet.cars.iter().zip(&fleet.members) {
            car.launch(&mut fleet.world, plan(k, car.spec.wheelbase).1)?;
        }
        Ok(fleet)
    }

    /// Steps every world and returns the wall time of the world step alone.
    fn step(&mut self, dt: f64, driving: bool) -> Result<Duration> {
        for (car, &k) in self.cars.iter_mut().zip(&self.members) {
            let (steer, speed) = plan(k, car.spec.wheelbase);
            let input = VehicleInput {
                steer: if driving { steer } else { 0.0 },
                ..Default::default()
            };
            car.vehicle.apply(&mut self.world, input, dt)?;
            if !driving {
                continue;
            }
            for wheel in &car.vehicle.wheels[2..] {
                let spin = self
                    .world
                    .wheels
                    .descriptor(wheel.body)
                    .ok_or("unregistered wheel")?
                    .spin_joint;
                self.world.scene.set_joint_motor(
                    spin,
                    JointAxis::AngX,
                    JointMotor {
                        mode: JointTargetMode::Velocity,
                        target_velocity: speed / car.spec.radius,
                        damping: DRIVE_GAIN,
                        max_force: DRIVE_TORQUE,
                        ..Default::default()
                    },
                )?;
            }
        }
        let start = Instant::now();
        self.world.step(dt)?;
        Ok(start.elapsed())
    }

    /// Bodies of car `slot`: chassis, knuckles and wheels.
    fn bodies(&self, slot: usize) -> Vec<BodyHandle> {
        let car = &self.cars[slot];
        std::iter::once(car.chassis)
            .chain(car.knuckles.iter().copied())
            .chain(car.vehicle.wheels.iter().map(|w| w.body))
            .collect()
    }

    fn read(&self, slot: usize) -> Reading {
        let (world, car) = (&self.world, &self.cars[slot]);
        let scene = &world.scene;
        let (mut mass, mut x, mut v, mut reach) = (0.0, Vec3::ZERO, Vec3::ZERO, [0.0f64; 2]);
        for b in self.bodies(slot) {
            let m = scene.body_mass_properties(b).map_or(f64::NAN, |p| p.mass);
            let p = scene.body_pose(b).map_or(Vec3::NAN, |p| p.position);
            let u = scene.body_velocity(b).map_or(Vec3::NAN, |u| u.linear);
            mass += m;
            x += m * p;
            v += m * u;
            reach = [reach[0].max(p.length()), reach[1].max(u.length())];
        }
        let samples = world.wheels.samples(scene);
        let grip = car
            .vehicle
            .wheels
            .iter()
            .map(|w| {
                samples
                    .iter()
                    .filter(|s| s.wheel == w.body)
                    .map(|s| s.output.force.with_y(0.0).length())
                    .fold(0.0, f64::max)
            })
            .sum::<f64>()
            / mass;
        Reading {
            position: car.pose(world).position,
            velocity: car.velocity(world).linear,
            slips: car
                .wheel_slips(world)
                .into_iter()
                .flat_map(|(k, a)| [k, a])
                .collect(),
            centre: [(x / mass).with_y(0.0), (v / mass).with_y(0.0)],
            grip,
            reach,
        }
    }
}

/// Largest component gap between the poses and velocities of two lists of bodies.
fn state_gap(a: &RigidWorld, ab: &[BodyHandle], b: &RigidWorld, bb: &[BodyHandle]) -> f64 {
    ab.iter()
        .zip(bb)
        .map(|(&x, &y)| {
            let (Ok(p), Ok(q), Ok(u), Ok(v)) = (
                a.scene.body_pose(x),
                b.scene.body_pose(y),
                a.scene.body_velocity(x),
                b.scene.body_velocity(y),
            ) else {
                return f64::INFINITY;
            };
            let rotation = p
                .rotation
                .to_array()
                .into_iter()
                .zip(q.rotation.to_array())
                .fold(0.0, |m: f64, (x, y)| m.max((x - y).abs()));
            [
                (p.position - q.position).abs().max_element(),
                rotation,
                (u.linear - v.linear).abs().max_element(),
                (u.angular - v.angular).abs().max_element(),
            ]
            .into_iter()
            .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max)
}

struct Show {
    fleet: Fleet,
    lone: Fleet,
    twins: Vec<Fleet>,
    time: f64,
    /// Wall time of the fleet's GPU steps and of all twins' CPU steps since the launch.
    wall: [Duration; 2],
    /// Squared gaps summed over frames, GPU world k to twin j and twin k to twin j.
    to_twin: Vec<[f64; 3]>,
    between: Vec<[f64; 3]>,
    /// Worst gap of any world to its own twin at each frame.
    worst: Vec<[f64; 3]>,
    /// Centre gap and centre velocity gap of each world to its twin at the last frame.
    last: Vec<[f64; 2]>,
    /// Largest frame growth of a centre gap past its allowance, and over its allowance.
    jump: [f64; 2],
    lone_gap: f64,
    lowest_up: f64,
    trails: Vec<Vec<Vec3>>,
    /// Largest separation reached by each pair of worlds.
    parted: Vec<f64>,
}

fn build() -> Result<Box<dyn Scene>> {
    let engine = Arc::new(crate::harness::gpu::cached(Engine::new_gpu()?)?);
    let all: Vec<usize> = (0..WORLDS).collect();
    let mut show = Show {
        fleet: Fleet::new(Some(engine.clone()), &all)?,
        lone: Fleet::new(Some(engine), &LONE)?,
        twins: (0..WORLDS)
            .map(|k| Fleet::new(None, &[k]))
            .collect::<Result<_>>()?,
        time: 0.0,
        wall: [Duration::ZERO; 2],
        to_twin: vec![[0.0; 3]; WORLDS * WORLDS],
        between: vec![[0.0; 3]; WORLDS * WORLDS],
        worst: Vec::new(),
        last: Vec::new(),
        jump: [f64::NEG_INFINITY; 2],
        lone_gap: 0.0,
        lowest_up: 1.0,
        trails: vec![Vec::new(); WORLDS],
        parted: vec![0.0; WORLDS * WORLDS],
    };
    show.last = (0..WORLDS)
        .map(|k| {
            let (a, b) = (show.fleet.read(k), show.twins[k].read(0));
            [
                (a.centre[0] - b.centre[0]).length(),
                (a.centre[1] - b.centre[1]).length(),
            ]
        })
        .collect();
    Ok(Box::new(show))
}

impl Show {
    fn real_time_factor(&self, i: usize) -> f64 {
        self.time / self.wall[i].as_secs_f64().max(1e-9)
    }

    /// Worst over worlds of the gap to its own twin over half the nearest other twin's
    /// distance, as root-mean-square gaps over the run, for position, velocity and slip.
    fn identity(&self) -> [f64; 3] {
        let mut ratio = [0.0f64; 3];
        for k in 0..WORLDS {
            for (m, r) in ratio.iter_mut().enumerate() {
                let nearest = (0..WORLDS)
                    .filter(|&j| j != k)
                    .map(|j| self.between[k * WORLDS + j][m])
                    .fold(f64::INFINITY, f64::min);
                *r = r.max(self.to_twin[k * WORLDS + k][m].sqrt() / (0.5 * nearest.sqrt()));
            }
        }
        ratio
    }

    fn worst_gaps(&self) -> [f64; 3] {
        self.worst.iter().fold([0.0; 3], |m, w| {
            [m[0].max(w[0]), m[1].max(w[1]), m[2].max(w[2])]
        })
    }
}

impl Scene for Show {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        self.wall[0] += self.fleet.step(dt, true)?;
        self.lone.step(dt, true)?;
        for twin in &mut self.twins {
            self.wall[1] += twin.step(dt, true)?;
        }
        for (slot, &k) in LONE.iter().enumerate() {
            let gap = state_gap(
                &self.fleet.world,
                &self.fleet.bodies(k),
                &self.lone.world,
                &self.lone.bodies(slot),
            );
            self.lone_gap = self.lone_gap.max(gap);
        }
        let gpu: Vec<Reading> = (0..WORLDS).map(|k| self.fleet.read(k)).collect();
        let cpu: Vec<Reading> = self.twins.iter().map(|t| t.read(0)).collect();
        let mut worst = [0.0f64; 3];
        for k in 0..WORLDS {
            for j in 0..WORLDS {
                let (a, b) = (gpu[k].gaps(&cpu[j]), cpu[k].gaps(&cpu[j]));
                for m in 0..3 {
                    self.to_twin[k * WORLDS + j][m] += a[m];
                    self.between[k * WORLDS + j][m] += b[m];
                }
            }
            let own = gpu[k].gaps(&cpu[k]);
            for m in 0..3 {
                worst[m] = worst[m].max(own[m].sqrt());
            }
            // The centre gap grows by at most dt times its velocity gap plus dt^2 times both
            // cars' largest tyre accelerations (semi-implicit Euler needs 9/16 of it), plus
            // the f32 roundings of the device's n position updates and two body readings.
            let gap = (gpu[k].centre[0] - cpu[k].centre[0]).length();
            let rate = (gpu[k].centre[1] - cpu[k].centre[1]).length();
            let [last_gap, last_rate] = self.last[k];
            let n = SUBSTEPS as f64;
            let rounding =
                DEVICE_U * ((n + 2.0) * gpu[k].reach[0] + (n + 1.0) * dt * gpu[k].reach[1]);
            let allowed = dt * last_rate + dt * dt * (gpu[k].grip + cpu[k].grip) + rounding;
            let growth = gap - last_gap;
            self.jump = [
                self.jump[0].max(growth - allowed),
                self.jump[1].max(growth / allowed),
            ];
            self.last[k] = [gap, rate];
            let up = self.fleet.cars[k].pose(&self.fleet.world).rotation * Vec3::Y;
            self.lowest_up = self.lowest_up.min(up.y);
        }
        self.worst.push(worst);
        let keep = (TRAIL / dt) as usize;
        for (trail, reading) in self.trails.iter_mut().zip(&gpu) {
            trail.push(reading.position.with_y(0.0));
            if trail.len() > keep {
                trail.remove(0);
            }
        }
        for i in 0..WORLDS {
            for j in i + 1..WORLDS {
                let d = (gpu[i].position - gpu[j].position).length();
                let parted = &mut self.parted[i * WORLDS + j];
                *parted = parted.max(d);
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (k, (car, trail)) in self.fleet.cars.iter().zip(&self.trails).enumerate() {
            let colour = panel::turbo(0.08 + 0.84 * (k / 2) as f64 / (WORLDS / 2 - 1) as f64);
            for pair in trail.windows(2) {
                let (a, b) = (pair[0] + Vec3::Y * 0.004, pair[1] + Vec3::Y * 0.004);
                let along = b - a;
                if along.length() < 1e-6 {
                    continue;
                }
                let side = Vec3::new(-along.z, 0.0, along.x).normalize() * 0.1;
                canvas.quad(
                    [a - side, b - side, b + side, a + side],
                    0.5 * (a + b) - Vec3::Y,
                    colour,
                );
            }
            canvas.hero(|canvas| car.draw(&self.fleet.world, canvas, colour));
        }
        let (gpu, cpu) = (self.real_time_factor(0), self.real_time_factor(1));
        let gaps = self.worst.last().copied().unwrap_or_default();
        canvas.text(format!(
            "{WORLDS} worlds, one car each, on one GPU   t {:4.1} s",
            self.time
        ));
        canvas.text(format!(
            "real-time factor {gpu:.2} for all {WORLDS} cars at once ({:.1} car-seconds per second)",
            gpu * WORLDS as f64
        ));
        canvas.text(format!(
            "the same {WORLDS} cars one by one on the CPU: real-time factor {cpu:.2}"
        ));
        canvas.text(format!(
            "worst gap to the same car on the CPU: {:.1e} m, {:.1e} m/s, slip {:.1e}",
            gaps[0], gaps[1], gaps[2]
        ));
        canvas.text(if self.lone_gap == 0.0 {
            format!(
                "worlds {} and {} stepped without the others: identical",
                LONE[0], LONE[1]
            )
        } else {
            format!(
                "worlds {} and {} stepped without the others differ by {:.1e}",
                LONE[0], LONE[1], self.lone_gap
            )
        });
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.fleet.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.fleet.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let closest = (0..WORLDS)
            .flat_map(|i| (i + 1..WORLDS).map(move |j| (i, j)))
            .map(|(i, j)| self.parted[i * WORLDS + j])
            .fold(f64::INFINITY, f64::min);
        let quarters: Vec<String> = (1..=4)
            .filter_map(|q| self.worst.get((q * self.worst.len() / 4).max(1) - 1))
            .map(|w| format!("{:.1e}", w[0]))
            .collect();
        let worst = self.worst_gaps();
        let identity = self.identity();
        let names = ["position", "velocity", "slip"];
        let mut checks: Vec<Check> = (0..3)
            .map(|m| {
                Check::at_most(
                    format!(
                        "{} gap to own CPU twin over half the nearest other twin's (worst {:.2e})",
                        names[m], worst[m]
                    ),
                    identity[m],
                    1.0,
                    "",
                )
            })
            .collect();
        checks.extend([
            Check::at_most(
                format!(
                    "centre gap growth past its kinematic allowance (m), position gaps at quarters {quarters:?}, peak growth/allowance {:.3}",
                    self.jump[1]
                ),
                self.jump[0],
                0.0,
                "",
            ),
            Check::at_most("worlds 0 and 63 alone differ from the fleet", self.lone_gap, 0.0, ""),
            Check::at_least("closest pair of worlds parts by (m)", closest, 1.0, ""),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
        ]);
        checks
    }
}

#[cfg(test)]
#[path = "car_tyre_steps_tests.rs"]
mod tyre_steps;
