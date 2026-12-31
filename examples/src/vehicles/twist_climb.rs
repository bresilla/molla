//! Three equal vehicles with rear drive climb a twisted slope. Only the differential between
//! the driven wheels differs.

use super::rover::machine::draw_linkage;
use super::rover::small::{ARM_MASS, Small, UPRIGHT_MASS, draw_axle};
use crate::harness::follow::{Filmed, passing};
use crate::harness::ground_work::SmallSteps;
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::steering::ease;
use crate::harness::tone;
use crate::render::draw::Camera;
use molla_core::{Pack, SavedState, Unpack};
use molla_sim::Heightfield;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use molla_solvers::suspension::Corner;
use molla_vehicle::Differential;
use rayon::prelude::*;
use std::f64::consts::TAU;
use std::path::PathBuf;

pub const SPEC: Spec = Spec {
    name: "twist_climb",
    about: "Three vehicles climb a twisted slope with rear drive. Only their differentials differ.",
    look_for: "the ground lifts one front and the opposite rear wheel, so one driven wheel hardly touches. The open differential gives both wheels the little force that this one can hold: it spins and the vehicle stays behind.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], AWAY, VIEW, PITCH)),
    seconds: 22.0,
    limits: Limits {
        budget: 5400.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const RATE: f64 = 480.0;
const INNER: usize = 4;
const FRICTION: f64 = 0.9;
const SPEED: f64 = 0.45;
const LANE: f64 = 1.15;
/// Direction of the camera: behind and to the right, beside the wheel that loses the ground.
const VIEW: f64 = -0.80;
const AWAY: f64 = 3.0;
const PITCH: f64 = 0.13;
/// Start and length (s) and angle (rad) of the slow turn of the camera to the right.
const PAN: [f64; 3] = [13.0, 7.0, 0.12];
/// The same for the end of its first look to the left, where the last vehicle stands.
const LEFT: [f64; 3] = [2.0, 4.0, 0.06];
/// Rise of the track per metre, and height of its waves from bottom to top (m).
const GRADE: f64 = 0.21;
const WAVE: f64 = 0.12;
/// Start and end of the slope, and of the waves on it (m).
const SLOPE: [f64; 2] = [1.0, 7.4];
const WAVES: [f64; 2] = [1.6, 6.6];
const TRACK: [f64; 2] = [-1.2, 10.2];
const CELL: f64 = 0.06;
const REACH: f64 = 0.30;
const SIDE: f64 = 0.25;
const RADIUS: f64 = 0.12;
const WIDTH: f64 = 0.06;
const RIDE: f64 = 0.17;
const BODY_MASS: f64 = 24.0;
const WHEEL_MASS: f64 = 1.2;
/// Drive torque on both rear wheels per error of the speed ahead (N m s/m) and its limit (N m).
const PULL: f64 = 180.0;
const TORQUE: f64 = 26.0;
/// Torque that joined wheels may take more or less than the axle gives (N m), the most tries per step,
/// and the most steps that may miss it.
const CLOSE: f64 = 0.01;
const TRIES: usize = 40;
/// Most tries to share the torque between two wheels.
const SPLITS: usize = 12;
/// Most that joined rims may differ (m/s).
const APART: f64 = 0.01;
const MISSES: f64 = 3.0;
/// Hold of joined wheels on their common speed (N m s/rad).
const HOLD: f64 = 1e5;
/// Torque ratio of the limited-slip differential.
const BIAS: f64 = 4.0;
/// Torque that its clutches move even without load on a wheel (N m).
const PRELOAD: f64 = 4.0;

const LIMITED: Differential = Differential::LimitedSlip {
    preload: PRELOAD,
    bias: BIAS,
};
const FLEET: [(Differential, &str, Color32); 3] = [
    (Differential::Open, "open", palette::CORAL),
    (LIMITED, "limited slip", palette::AMBER),
    (Differential::Locked, "locked", palette::SKY),
];
const SPRINGS: [Color32; 2] = [palette::GRAPHITE, palette::LIME];

struct Cart {
    kind: Differential,
    colour: Color32,
    body: BodyHandle,
    wheels: Vec<Corner>,
    spins: [f64; 2],
    /// Common speed of joined wheels (rad/s), and the torque it costs to change it (N m s/rad).
    common: f64,
    effort: f64,
    /// Which way the clutches slip: 1 with the left wheel faster, -1 with the right one, 0 joined.
    slips: f64,
    /// Steps whose torques did not agree within `CLOSE`, and the largest remainder (N m).
    misses: f64,
    remainder: f64,
    /// Steps in which a wheel is just between gripping and sliding: the torque jumps over the wanted
    /// one between two all but equal speeds, and the step is taken with torques in between.
    jumps: f64,
    /// Steps of the solver.
    tries: f64,
    /// Largest speed difference of the driven rims after the first second (m/s).
    apart: f64,
    /// Ground forces on both driven wheels (N), smoothed.
    loads: [f64; 2],
    lightest: f64,
    /// Largest difference of the two torques over their mean, while driving.
    uneven: f64,
    /// Torques on the left and right driven wheel, smoothed (N m).
    torques: [f64; 2],
    energy: Energy,
    /// Motion of the wheels in the last step.
    steps: SmallSteps,
    /// Rim speeds (m/s) and torques of both driven wheels over the time.
    history: Vec<(f64, [[f64; 2]; 2])>,
}

/// Where the energy of a vehicle comes from and goes (J).
#[derive(Clone, Copy, Debug, Default)]
struct Energy {
    /// Stored at the start in motion, height and springs.
    start: f64,
    /// Work of the drive on the axle and of the steering motors.
    motors: f64,
    /// Lost at the ground and in slipping clutches.
    ground: f64,
    clutches: f64,
    /// Torque of the axle over time, and how far both wheels together were off it (N m s).
    asked: f64,
    off: f64,
}

struct Climb {
    field: Heightfield,
    carts: Vec<(RigidWorld, Cart)>,
    time: f64,
    /// Folder named by `TWIST_STATES` with one file per picture. A picture that has its file is taken
    /// from there.
    states: Option<PathBuf>,
    frame: usize,
    path: Filmed,
}

/// Height of the track `right` of the middle of a lane.
fn ground(x: f64, right: f64) -> f64 {
    let rise = GRADE * (x.clamp(SLOPE[0], SLOPE[1]) - SLOPE[0]);
    let inside = ((x - WAVES[0]) / 0.3).clamp(0.0, 1.0) * ((WAVES[1] - x) / 0.3).clamp(0.0, 1.0);
    // One wave per two wheelbases: the front wheel of one side and the rear wheel of the other
    // stand high together.
    let phase = TAU * (x - WAVES[0]) / (4.0 * REACH);
    let side = (right / 0.12).clamp(-1.0, 1.0);
    rise + inside * WAVE * (0.5 - 0.5 * side * phase.cos())
}

fn field() -> Result<Heightfield> {
    let long = TRACK[1] - TRACK[0];
    let nx = (long / CELL).round() as usize + 1;
    let nz = 17;
    let mut heights = Vec::with_capacity(nx * nz);
    for j in 0..nz {
        for i in 0..nx {
            let x = TRACK[0] + long * i as f64 / (nx - 1) as f64;
            let z = 0.96 * (j as f64 / (nz - 1) as f64 - 0.5);
            heights.push(ground(x, z));
        }
    }
    Ok(Heightfield::from_scaled(
        nz,
        nx,
        heights,
        Vec3::new(long, 1.0, 0.96),
    )?)
}

fn middle() -> Vec3 {
    Vec3::X * (0.5 * (TRACK[0] + TRACK[1]))
}

/// Mass of a whole vehicle (kg).
fn mass() -> f64 {
    BODY_MASS + 4.0 * (WHEEL_MASS + UPRIGHT_MASS + 2.0 * ARM_MASS)
}

impl Cart {
    fn build(world: &mut RigidWorld, k: usize) -> Result<Self> {
        let (kind, _, colour) = FLEET[k];
        let inertia = rigid::box_inertia(BODY_MASS, Vec3::new(0.36, 0.05, 0.08));
        let place = Transform::from_translation(Vec3::Y * RIDE);
        let body = rigid::body(world, place, BODY_MASS, inertia)?;
        let mut wheels = Vec::new();
        for (front, side) in [(true, -1.0), (true, 1.0), (false, -1.0), (false, 1.0)] {
            let linkage = Small {
                x: if front { REACH } else { -REACH },
                ride: RIDE,
                front,
                steers: front,
                carried: BODY_MASS,
                side: SIDE,
                radius: RADIUS,
                width: WIDTH,
                mass: WHEEL_MASS,
                friction: Some(FRICTION),
            }
            .wishbone()?;
            let linkage = if side > 0.0 {
                linkage
            } else {
                linkage.mirrored()
            };
            wheels.push(linkage.insert(world, body)?);
        }
        let mut cart = Self {
            kind,
            colour,
            body,
            wheels,
            spins: [0.0; 2],
            common: 0.0,
            effort: 5.0,
            slips: 0.0,
            misses: 0.0,
            remainder: 0.0,
            jumps: 0.0,
            tries: 0.0,
            apart: 0.0,
            loads: [0.25 * mass() * 9.81; 2],
            lightest: f64::INFINITY,
            uneven: 0.0,
            torques: [0.0; 2],
            energy: Energy::default(),
            steps: SmallSteps::default(),
            history: Vec::new(),
        };
        cart.energy.start = cart.stored(world)?.0;
        Ok(cart)
    }

    fn pose(&self, world: &RigidWorld) -> Transform {
        world
            .scene
            .body_pose(self.body)
            .unwrap_or(Transform::IDENTITY)
    }

    fn advance(&mut self, world: &mut RigidWorld, time: f64, h: f64) -> Result<()> {
        let pose = self.pose(world);
        let ahead = pose.rotation * Vec3::X;
        let yaw = (-ahead.z).atan2(ahead.x);
        let steer = (3.0 * pose.position.z - 1.5 * yaw).clamp(-0.5, 0.5);
        for wheel in &self.wheels[..2] {
            wheel.set_steer(world, steer)?;
        }
        let end = SLOPE[1] + 1.4;
        let wanted = if pose.position.x < end {
            SPEED * ease((time - 0.6) / 0.8)
        } else {
            0.0
        };
        let speed = world.scene.body_velocity(self.body)?.linear.dot(ahead);
        let total = (PULL * (wanted - speed)).clamp(-TORQUE, TORQUE);
        // The motor gives way from twice to three times the wanted speed of the faster wheel.
        let spin = self.spins[0].max(self.spins[1]) * RADIUS / SPEED;
        let total = total * (3.0 - spin).clamp(0.0, 1.0);
        let spins = self.spins;
        let torques = self.turn(world, total, h)?;
        self.account(world, total, torques, spins, h)?;
        if time > 1.0 {
            let apart = (self.spins[0] - self.spins[1]).abs() * RADIUS;
            self.apart = self.apart.max(apart);
        }
        if total.abs() > 0.5 {
            let uneven = 2.0 * (torques[0] - torques[1]).abs() / total.abs();
            self.uneven = self.uneven.max(uneven);
        }
        for (smooth, torque) in self.torques.iter_mut().zip(torques) {
            *smooth += (torque - *smooth) * h / 0.05;
        }
        let mut loads = [0.0; 2];
        for pair in world.contact_pairs() {
            for (k, wheel) in self.wheels[2..].iter().enumerate() {
                if pair.bodies.contains(&Some(wheel.wheel)) {
                    let push: f64 = pair.points.iter().map(|p| p.normal_impulse).sum();
                    loads[k] += push / h;
                }
            }
        }
        for (smooth, load) in self.loads.iter_mut().zip(loads) {
            *smooth += (load - *smooth) * h / 0.05;
        }
        if (WAVES[0]..WAVES[1] - 0.6).contains(&pose.position.x) {
            self.lightest = self.lightest.min(self.loads[0].min(self.loads[1]));
        }
        Ok(())
    }

    /// Energy in motion, height and springs, and that lost in the dampers so far (J).
    fn stored(&self, world: &RigidWorld) -> Result<(f64, f64)> {
        let mut bodies = vec![self.body];
        bodies.extend(self.wheels.iter().flat_map(Corner::bodies));
        let (mut stored, mut lost) = (rigid::energy(world, &bodies)?, 0.0);
        for wheel in &self.wheels {
            let r = wheel.reading(world)?;
            stored += r.spring_energy + r.stop_energy;
            lost += r.damper_loss + r.stop_loss;
        }
        Ok((stored, lost))
    }

    fn step(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        let wheels: Vec<_> = self.wheels.iter().map(|w| w.wheel).collect();
        self.steps = SmallSteps::take(world, &wheels, h)?;
        self.tries += 1.0;
        Ok(())
    }

    /// Adds up the energy of a step with `total` on the axle, from the wheels' `spins` before it.
    fn account(
        &mut self,
        world: &RigidWorld,
        total: f64,
        torques: [f64; 2],
        spins: [f64; 2],
        h: f64,
    ) -> Result<()> {
        let [left, right] = [0, 1].map(|k| 0.5 * (spins[k] + self.spins[k]));
        let both = torques[0] + torques[1];
        let energy = &mut self.energy;
        energy.motors += both * 0.5 * (left + right) * h;
        energy.clutches += 0.5 * (torques[1] - torques[0]) * (left - right) * h;
        energy.asked += total.abs() * h;
        energy.off += (both - total).abs() * h;
        for wheel in &self.wheels[..2] {
            let r = wheel.reading(world)?;
            energy.motors += r.steer_torque * r.steer_rate * h;
        }
        let touches = self.steps.touches(world);
        energy.ground += touches.iter().map(|t| t.loss()).sum::<f64>();
        Ok(())
    }

    /// Most torque that the clutches move from the faster to the slower wheel, as in
    /// [`Differential`].
    fn cap(&self, total: f64) -> f64 {
        match self.kind {
            Differential::Open => 0.0,
            Differential::Locked => f64::INFINITY,
            Differential::LimitedSlip { preload, bias } => {
                0.5 * (preload + total.abs() * (bias - 1.0) / (bias + 1.0))
            }
        }
    }

    fn back(&mut self, world: &mut RigidWorld, start: &[u8]) -> Result<()> {
        world.restore(start)?;
        Ok(())
    }

    /// One step with a torque of its own on each driven wheel.
    fn push(&mut self, world: &mut RigidWorld, torques: [f64; 2], h: f64) -> Result<[f64; 2]> {
        for (wheel, torque) in self.wheels[2..].iter().zip(torques) {
            let free = JointMotor::default();
            world
                .scene
                .set_joint_motor(wheel.spin, JointAxis::AngX, free)?;
            wheel.set_drive(world, torque)?;
        }
        self.step(world, h)?;
        self.look(world)?;
        Ok(torques)
    }

    /// One step with both driven wheels held at `speed`; gives the torques that takes.
    fn hold(&mut self, world: &mut RigidWorld, speed: f64, h: f64) -> Result<[f64; 2]> {
        for wheel in &self.wheels[2..] {
            let motor = JointMotor {
                mode: JointTargetMode::Velocity,
                target_velocity: speed,
                damping: HOLD,
                max_force: 1e4,
                ..Default::default()
            };
            world
                .scene
                .set_joint_motor(wheel.spin, JointAxis::AngX, motor)?;
            wheel.set_drive(world, 0.0)?;
        }
        self.step(world, h)?;
        self.look(world)?;
        let mut torques = [0.0; 2];
        for (torque, wheel) in torques.iter_mut().zip(&self.wheels[2..]) {
            let joint = world.scene.joint_index(wheel.spin).ok_or("no spin joint")?;
            let dof = world.scene.model().joint_dof_offset.host()?[joint.index()];
            *torque = world.solver.joint_efforts()[dof as usize].drive;
        }
        Ok(torques)
    }

    fn look(&mut self, world: &RigidWorld) -> Result<()> {
        for (spin, wheel) in self.spins.iter_mut().zip(&self.wheels[2..]) {
            *spin = wheel.reading(world)?.spin;
        }
        Ok(())
    }

    /// One step with `total` on the driven axle; gives the torques on its two wheels. Joined wheels
    /// end the step at one speed, and the step is taken again until that speed takes `total`.
    /// Clutches that would have to move more than their limit slip instead.
    fn turn(&mut self, world: &mut RigidWorld, total: f64, h: f64) -> Result<[f64; 2]> {
        let cap = self.cap(total);
        let slipping = |side: f64| [0.5 * total - side * cap, 0.5 * total + side * cap];
        if self.kind == Differential::Open {
            return self.push(world, slipping(0.0), h);
        }
        let start = world.save()?;
        if self.slips != 0.0 {
            let torques = self.push(world, slipping(self.slips), h)?;
            if self.slips * (self.spins[0] - self.spins[1]) > 0.0 {
                return Ok(torques);
            }
            self.back(world, &start)?;
            self.common = 0.5 * (self.spins[0] + self.spins[1]);
        }
        let mut torques = [0.0; 2];
        let mut miss = 0.0;
        let mut sides: [Option<(f64, [f64; 2])>; 2] = [None; 2];
        let mut last: Option<[f64; 2]> = None;
        let (mut width, mut jump) = (f64::INFINITY, false);
        for left in (0..TRIES).rev() {
            torques = self.hold(world, self.common, h)?;
            miss = torques[0] + torques[1] - total;
            if left == 0 || miss.abs() <= CLOSE {
                break;
            }
            // The next speed lies on the line through the last tries, between too slow and too fast. It
            // is the middle of the two when they did not come twice as close as at the last try.
            if let Some([speed, before]) = last
                && self.common != speed
            {
                let slope = (miss - before) / (self.common - speed);
                self.effort = slope.clamp(0.5, 1e4);
            }
            last = Some([self.common, miss]);
            sides[usize::from(miss > 0.0)] = Some((self.common, torques));
            let mut next = self.common - miss / self.effort;
            if let [Some((slow, _)), Some((fast, _))] = sides {
                let now = fast - slow;
                jump = now.abs() < 1e-9;
                if jump {
                    break;
                }
                if !(slow < next && next < fast) || now > 0.5 * width {
                    next = 0.5 * (slow + fast);
                }
                width = now;
            }
            self.common = next;
            self.back(world, &start)?;
        }
        if let [Some((_, slow)), Some((_, fast))] = sides
            && jump
        {
            let [low, high] = [slow, fast].map(|t| t[0] + t[1]);
            let share = (total - low) / (high - low);
            torques = [0, 1].map(|k| slow[k] + share * (fast[k] - slow[k]));
        }
        let moved = 0.5 * (torques[1] - torques[0]);
        if moved.abs() > cap {
            self.back(world, &start)?;
            self.slips = moved.signum();
            return self.push(world, slipping(self.slips), h);
        }
        self.slips = 0.0;
        if jump {
            torques = self.split(world, &start, torques, h)?;
            let moved = 0.5 * (torques[1] - torques[0]);
            if moved.abs() > cap {
                self.back(world, &start)?;
                self.slips = moved.signum();
                return self.push(world, slipping(self.slips), h);
            }
            self.jumps += 1.0;
            miss = torques[0] + torques[1] - total;
            let apart = (self.spins[0] - self.spins[1]).abs() * RADIUS;
            self.misses += f64::from(u8::from(apart > APART));
        }
        self.misses += f64::from(u8::from(miss.abs() > CLOSE));
        self.remainder = self.remainder.max(miss.abs());
        Ok(torques)
    }

    /// One step with the sum of `torques` on the axle, from `start`. Torque goes from one wheel to
    /// the other until both rims turn alike.
    fn split(
        &mut self,
        world: &mut RigidWorld,
        start: &[u8],
        torques: [f64; 2],
        h: f64,
    ) -> Result<[f64; 2]> {
        let shifted = |by: f64| [torques[0] - by, torques[1] + by];
        let (mut by, mut best, mut last) = (0.0, (f64::INFINITY, 0.0), None);
        for _ in 0..SPLITS {
            self.back(world, start)?;
            self.push(world, shifted(by), h)?;
            let apart = (self.spins[0] - self.spins[1]) * RADIUS;
            if apart.abs() < best.0 {
                best = (apart.abs(), by);
            }
            if apart.abs() <= 0.1 * APART {
                return Ok(shifted(by));
            }
            // The line through the last two tries; at first a wheel that turns freely.
            let slope = match last {
                Some((other, before)) if by != other && apart != before => {
                    (apart - before) / (by - other)
                }
                _ => -4.0 * h / (WHEEL_MASS * RADIUS),
            };
            last = Some((by, apart));
            by -= apart / slope;
        }
        self.back(world, start)?;
        self.push(world, shifted(best.1), h)
    }

    /// Every number that the pictures, the checks and the next step need, apart from the world.
    fn numbers(&mut self) -> Vec<&mut f64> {
        let mut out = vec![&mut self.common, &mut self.effort, &mut self.slips];
        out.extend([&mut self.misses, &mut self.remainder, &mut self.jumps]);
        out.extend([&mut self.tries, &mut self.apart, &mut self.lightest]);
        out.push(&mut self.uneven);
        let e = &mut self.energy;
        out.extend([&mut e.motors, &mut e.ground, &mut e.clutches]);
        out.extend([&mut e.start, &mut e.asked, &mut e.off]);
        out.extend(&mut self.spins);
        out.extend(&mut self.loads);
        out.extend(&mut self.torques);
        out
    }

    fn draw(&self, world: &RigidWorld, canvas: &mut Canvas, shift: Vec3) {
        let first = canvas.triangles.len();
        let frame = self.pose(world);
        let half = Vec3::new(0.36, 0.035, 0.062);
        outdoor::block(canvas, frame, Vec3::Y * 0.045, half, self.colour);
        let nose = Vec3::new(0.31, 0.10, 0.0);
        outdoor::block(
            canvas,
            frame,
            nose,
            Vec3::new(0.045, 0.022, 0.055),
            palette::IVORY,
        );
        for x in [-REACH, REACH] {
            draw_axle(canvas, frame, x, self.colour);
        }
        for (k, wheel) in self.wheels.iter().enumerate() {
            if let Ok(points) = wheel.points(world) {
                draw_linkage(canvas, &points, 0.6, SPRINGS);
            }
            let hub = world
                .scene
                .body_pose(wheel.wheel)
                .unwrap_or(Transform::IDENTITY);
            let rim = if k < 2 { palette::STEEL } else { self.colour };
            outdoor::wheel(canvas, hub, RADIUS, WIDTH, rim);
            outdoor::lugs(canvas, hub, RADIUS, WIDTH, 16);
            // One spoke shows how the wheel turns.
            let spoke = hub.compose(&Transform::from_translation(Vec3::X * 0.055));
            canvas.cuboid(spoke, Vec3::new(0.045, 0.011, 0.56 * WIDTH), palette::IVORY);
        }
        for t in &mut canvas.triangles[first..] {
            t.p = t.p.map(|p| p + shift);
        }
    }
}

fn lane(k: usize) -> Vec3 {
    Vec3::Z * ((1.0 - k as f64) * LANE)
}

fn build() -> Result<Box<dyn Scene>> {
    let field = field()?;
    let mut carts = Vec::new();
    for k in 0..FLEET.len() {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = INNER;
        let mut track = ColliderDesc::new(ColliderGeometry::Heightfield(field.clone()));
        track.pose = Transform::from_translation(middle());
        track.friction = FRICTION;
        world.scene.insert_collider(track)?;
        let cart = Cart::build(&mut world, k)?;
        carts.push((world, cart));
    }
    let states = std::env::var_os("TWIST_STATES").map(PathBuf::from);
    if let Some(folder) = &states {
        std::fs::create_dir_all(folder)?;
    }
    let mut climb = Climb {
        field,
        carts,
        time: 0.0,
        states,
        frame: 0,
        path: Filmed::new(1.0 / 30.0),
    };
    climb.path.add(climb.camera());
    Ok(Box::new(climb))
}

/// Forces along the slope by hand, at the moment of the largest twist (N): what the slope asks
/// for, and what the driven axle can give with the light wheel at `light`.
fn by_hand(kind: Differential, light: f64) -> [f64; 2] {
    let weight = mass() * 9.81;
    let asked = weight * GRADE / GRADE.hypot(1.0);
    let heavy = 0.5 * weight / GRADE.hypot(1.0) - light;
    let given = match kind {
        Differential::Open => 2.0 * light,
        Differential::LimitedSlip { .. } => {
            let clutch = 0.5 * PRELOAD * (BIAS + 1.0) / (FRICTION * RADIUS);
            light + heavy.min(BIAS * light + clutch)
        }
        Differential::Locked => light + heavy,
    };
    [asked, FRICTION * given]
}

impl Climb {
    /// Sides and inner walls of the track under its surface, which stop the light.
    fn walls(&self, canvas: &mut Canvas, shift: Vec3) {
        let field = &self.field;
        let low = Vec3::Y * 0.004;
        let mut wall = |a: Vec3, b: Vec3| {
            let [a, b] = [a, b].map(|p| p + shift - low);
            let [c, d] = [a, b].map(|p| p.with_y(0.0));
            canvas.sheet([a, b, d], palette::IVORY);
            canvas.sheet([a, d, c], palette::IVORY);
        };
        let last = [field.nx - 1, field.nz - 1];
        for i in 0..last[0] {
            for j in [0, last[1] / 2, last[1]] {
                wall(field.vertex(i, j), field.vertex(i + 1, j));
            }
        }
        for j in 0..last[1] {
            for i in (0..=last[0]).step_by(4) {
                wall(field.vertex(i, j), field.vertex(i, j + 1));
            }
        }
    }

    fn run(&mut self, dt: f64) -> Result<()> {
        let count = (dt * RATE).round().max(1.0) as usize;
        let h = dt / count as f64;
        let start = self.time;
        let missed = self.carts.par_iter_mut().find_map_any(|(world, cart)| {
            (0..count)
                .find_map(|i| cart.advance(world, start + i as f64 * h, h).err())
                .map(|e| e.to_string())
        });
        missed.map_or(Ok(()), |e| Err(e.into()))
    }

    fn saved(&mut self) -> Result<Vec<u8>> {
        let mut state = SavedState::new();
        for (k, (world, cart)) in self.carts.iter_mut().enumerate() {
            let mut pack = Pack::new();
            for value in cart.numbers() {
                pack.reals(&[*value]);
            }
            state.put(&format!("cart {k}"), pack.finish());
            state.put(&format!("world {k}"), world.save()?);
        }
        Ok(state.to_bytes())
    }

    fn take(&mut self, bytes: &[u8]) -> Result<()> {
        let state = SavedState::from_bytes(bytes)?;
        for (k, (world, cart)) in self.carts.iter_mut().enumerate() {
            let mut numbers = Unpack::new(state.part(&format!("cart {k}"))?);
            for value in cart.numbers() {
                [*value] = numbers.reals()?;
            }
            numbers.end()?;
            world.restore(state.part(&format!("world {k}"))?)?;
        }
        Ok(())
    }

    /// The view stays with the open differential and turns about the eye after the others, which
    /// climb on into the distance.
    fn camera(&self) -> Camera {
        let (world, open) = &self.carts[0];
        let at = open.pose(world).position + Vec3::new(0.35, -0.10, LANE - 0.45);
        let turned = |[from, takes, angle]: [f64; 3]| angle * passing((self.time - from) / takes);
        let yaw = VIEW + LEFT[2] - turned(LEFT) - turned(PAN);
        let back = |yaw: f64| AWAY * PITCH.cos() * Vec3::new(yaw.sin(), 0.0, yaw.cos());
        Camera {
            yaw,
            pitch: PITCH,
            distance: AWAY,
            target: at + back(VIEW) - back(yaw),
        }
    }

    fn panel(&self) -> Panel {
        let mut sheet = Sheet::new(520, 960).with_letters(22.0);
        for (k, ((world, cart), (_, name, colour))) in self.carts.iter().zip(FLEET).enumerate() {
            let top = 14 + 312 * k;
            sheet.fill(Area(20, top + 1, 24, 24), colour);
            sheet.text(56, top, name, colour);
            let up = 1e2 * (cart.pose(world).position.y - RIDE).max(0.0);
            sheet.text(330, top, format!("{up:4.0} cm up"), tone::INK);
            let last = k == FLEET.len() - 1;
            let graphs = [
                ("speed (m/s)", -0.2, 1.5, [0.0, 0.5, 1.0]),
                ("torque (N m)", -10.0, 30.0, [0.0, 10.0, 20.0]),
            ];
            for (g, (title, low, high, ticks)) in graphs.into_iter().enumerate() {
                let left = 62 + 252 * g;
                sheet.text(left, top + 34, title, tone::INK);
                let area = Area(left, top + 66, 184, 200);
                let axes = Axes {
                    x: (0.0, SPEC.seconds),
                    y: (low, high),
                    x_ticks: if last {
                        &[0.0, 5.0, 10.0, 15.0, 20.0]
                    } else {
                        &[]
                    },
                    y_ticks: &ticks,
                };
                let map = sheet.axes(area, &axes);
                for (side, paint) in [(0, colour), (1, palette::GRAPHITE)] {
                    let points = cart.history.iter().map(|(t, all)| (*t, all[g][side]));
                    sheet.curve(area, &map, points, 3.0, paint);
                }
            }
        }
        sheet.into_panel("Driven wheels: left, right in dark")
    }
}

impl Scene for Climb {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.frame += 1;
        let name = format!("{:05}.state", self.frame);
        let file = self.states.as_ref().map(|f| f.join(name));
        match file.as_ref().filter(|f| f.exists()) {
            Some(file) => self.take(&std::fs::read(file)?)?,
            None => {
                self.run(dt)?;
                if let Some(file) = file {
                    let half = file.with_extension("half");
                    std::fs::write(&half, self.saved()?)?;
                    std::fs::rename(half, file)?;
                }
            }
        }
        self.time += dt;
        for (_, cart) in &mut self.carts {
            let speeds = cart.spins.map(|s| s * RADIUS);
            cart.history.push((self.time, [speeds, cart.torques]));
        }
        self.path.add(self.camera());
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        outdoor::tiled(canvas, |canvas| {
            for k in 0..FLEET.len() {
                self.walls(canvas, middle() + lane(k));
            }
        });
        canvas.ground(|canvas| {
            for k in 0..FLEET.len() {
                let shift = middle() + lane(k);
                for i in 0..self.field.nx - 1 {
                    for j in 0..self.field.nz - 1 {
                        for t in self.field.cell_triangles(i, j).into_iter().flatten() {
                            let mean = (t[0] + t[1] + t[2]) / 3.0 + middle();
                            let base = GRADE * (mean.x.clamp(SLOPE[0], SLOPE[1]) - SLOPE[0]);
                            let high = (mean.y - base) / WAVE;
                            let paint = palette::mix(palette::IVORY, palette::TEAL, high);
                            outdoor::slab(canvas, t.map(|p| p + shift), paint);
                        }
                    }
                }
            }
        });
        canvas.hero(|canvas| {
            for (k, (world, cart)) in self.carts.iter().enumerate() {
                cart.draw(world, canvas, lane(k));
            }
        });
        canvas.side = Some(0.28);
        canvas.panel(self.panel());
        canvas.text("same weight, same motor, rear wheels driven");
        canvas.text(format!(
            "limited slip: clutches preloaded with {PRELOAD:.0} N m"
        ));
        let camera = self.camera();
        canvas.focus = Some(camera.target);
        canvas.camera = Some(camera);
    }

    fn rows(&self) -> Option<RowTotals> {
        let each = self.carts.iter().map(|(world, _)| world.row_totals());
        each.max_by(|a, b| a.residual.total_cmp(&b.residual))
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.carts.iter().all(|(world, _)| rigid::finite(world)),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut out = vec![self.path.check()];
        for ((world, cart), (kind, name, _)) in self.carts.iter().zip(FLEET) {
            let up = (cart.pose(world).position.y - RIDE) / (GRADE * (SLOPE[1] - SLOPE[0]));
            out.push(if kind == Differential::Open {
                Check::at_most(format!("{name}: height climbed"), 100.0 * up, 50.0, "%")
            } else {
                Check::at_least(format!("{name}: height climbed"), 100.0 * up, 99.0, "%")
            });
            if kind == Differential::Open {
                let uneven = 100.0 * cart.uneven;
                out.push(Check::at_most("open: torques apart", uneven, 2.0, "%"));
            }
            let apart = format!("{name}: driven rims apart");
            out.push(if kind == Differential::Locked {
                Check::at_most(apart, cart.apart, APART, "m/s")
            } else {
                Check::note(apart, cart.apart, "m/s")
            });
            if kind != Differential::Open {
                let steps = format!("{name}: steps without agreement");
                out.push(Check::at_most(steps, cart.misses, MISSES, ""));
                let most = format!("{name}: largest remainder");
                out.push(Check::note(most, cart.remainder, "N m"));
                let jumps = format!("{name}: steps between grip and slide");
                out.push(Check::note(jumps, cart.jumps, ""));
                let tries = format!("{name}: steps of the solver in all");
                out.push(Check::note(tries, cart.tries, ""));
            }
            let e = cart.energy;
            let off = 100.0 * e.off / e.asked.max(1e-9);
            let both = format!("{name}: both wheels' torque off the axle's");
            out.push(Check::at_most(both, off, 1.0, "%"));
            if let Ok((stored, lost)) = cart.stored(world) {
                let gained = stored - e.start;
                let gap = e.motors - gained - lost - e.ground - e.clutches;
                for (what, value) in [
                    ("work of the motors", e.motors),
                    ("gained", gained),
                    ("lost in dampers", lost),
                    ("lost at the ground", e.ground),
                    ("lost in the clutches", e.clutches),
                ] {
                    out.push(Check::note(format!("{name}: {what}"), value, "J"));
                }
                let gap = 100.0 * gap / e.motors.max(1.0);
                let name = format!("{name}: energy unaccounted, of the motors' work");
                out.push(Check::within(name, gap, 5.0, "%"));
            }
            let [asked, given] = by_hand(kind, cart.lightest);
            out.push(if kind == Differential::Open {
                Check::at_most(
                    format!("{name}: push by hand / slope"),
                    given / asked,
                    1.0,
                    "",
                )
            } else {
                Check::at_least(
                    format!("{name}: push by hand / slope"),
                    given / asked,
                    1.0,
                    "",
                )
            });
            out.push(Check::note(
                format!("{name}: lightest load"),
                cart.lightest,
                "N",
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lock_keeps_both_wheels_alike_and_an_open_differential_does_not() {
        let mut apart = Vec::new();
        for k in [0, 1, 2] {
            let mut world = RigidWorld::new().unwrap();
            world.scene.set_gravity(Vec3::ZERO).unwrap();
            let mut cart = Cart::build(&mut world, k).unwrap();
            // A brake on the left wheel only.
            let spin = cart.wheels[2].spin;
            world
                .scene
                .set_joint_brake(spin, JointAxis::AngX, 3.0)
                .unwrap();
            for _ in 0..48 {
                cart.turn(&mut world, 4.0, 1.0 / RATE).unwrap();
            }
            apart.push((cart.spins[0] - cart.spins[1]).abs() * RADIUS);
        }
        assert!(
            apart[0] > 1.0 && apart[1] < 5e-3 && apart[2] < 5e-3,
            "{apart:?}"
        );
    }

    #[test]
    fn opposite_corners_stand_high_together() {
        let x = WAVES[0] + 4.0 * REACH * 1.5;
        let base = |x: f64| GRADE * (x - SLOPE[0]);
        let high = |x: f64, z: f64| ground(x, z) - base(x);
        assert!(high(x, SIDE) > 0.99 * WAVE && high(x, -SIDE) < 0.01 * WAVE);
        let rear = x - 2.0 * REACH;
        assert!(high(rear, -SIDE) > 0.99 * WAVE && high(rear, SIDE) < 0.01 * WAVE);
    }
}
