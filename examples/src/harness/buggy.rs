//! A car on grains: chassis, sprung struts, steered knuckles and driven wheels on `RigidWorld`,
//! pushed only by what the ground gives back to its wheels and belly.

use super::Result;
use super::look::{Canvas, palette};
use super::outdoor;
use super::rigid;
use super::sand::Sand;
use eframe::egui::Color32;
use molla_granular::{ColliderShape, SdfGrid};
use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointHandle};
use molla_sim::{BodyParams, JointTargetMode, JointType, MassProperties};
use molla_solvers::granular_coupling::{GranularCoupling, GranularLink, GranularLoad};
use molla_solvers::rigid_world::RigidWorld;
use std::f64::consts::{FRAC_PI_2, TAU};

pub const RADIUS: f64 = 0.3;
pub const WIDTH: f64 = 0.24;
pub const WHEELBASE: f64 = 1.9;
pub const TRACK: f64 = 1.5;
const WHEEL_MASS: f64 = 18.0;
const STRUT_MASS: f64 = 8.0;
const KNUCKLE_MASS: f64 = 3.0;
/// Centre and half extents of the belly in the chassis frame (m).
const BELLY: (Vec3, Vec3) = (Vec3::new(-0.05, 0.0, 0.0), Vec3::new(1.25, 0.2, 0.5));
/// Bounce frequency of the body on its springs (Hz) and share of critical damping.
const RIDE: (f64, f64) = (1.6, 0.35);
/// Torque on each driven wheel per missing speed near the one asked for (N m s/rad).
const GOVERNOR: f64 = 400.0;
/// Pitches of the tread around a wheel, for where the wheels start.
const LUGS: f64 = 10.0;
const RUBBER_FRICTION: f32 = 0.7;
/// Longest time between two exchanges of load and motion with the grains (s).
const EXCHANGE: f64 = 2.0e-3;
/// Contact spring and damper of the tyres on firm ground (N/m, N s/m).
const TREAD: (f64, f64) = (6.0e5, 6.0e3);

/// Block of cargo behind the seats.
#[derive(Clone, Copy)]
pub struct Cargo {
    pub mass: f64,
    /// Centre and half extents in the chassis frame.
    pub at: Vec3,
    pub half: Vec3,
}

/// Engine in one gear. Its torque is constant up to the speed at which it reaches its power, and
/// falls as one over the speed above.
#[derive(Clone, Copy)]
pub struct Engine {
    /// Torque of the engine (N m) and its power (W).
    pub torque: f64,
    pub power: f64,
    /// Turns of the engine for one turn of the wheels.
    pub ratio: f64,
}

impl Engine {
    /// Torque for all driven wheels together when they turn at `rate` (rad/s).
    pub fn pull(&self, rate: f64) -> f64 {
        let full = self.torque * self.ratio;
        full.min(self.power / rate.abs().max(1e-3))
    }
}

#[derive(Clone, Copy)]
pub struct Build {
    /// Body with engine and driver, without wheels, struts and cargo (kg).
    pub mass: f64,
    /// Centre of that mass in the chassis frame.
    pub centre: Vec3,
    pub cargo: Option<Cargo>,
    /// Wheels with drive, front and rear.
    pub driven: [bool; 2],
    /// Open differentials between the driven wheels, instead of a motor for each.
    pub differentials: bool,
    pub engine: Engine,
    /// Bars across the tread that act on the ground as well: their number and height (m).
    pub lugs: Option<(usize, f64)>,
    /// Chassis origin above the hubs at ride height (m).
    pub ride: f64,
    /// Free travel of a wheel from ride height, down and up (m).
    pub travel: [f64; 2],
    pub paint: Color32,
}

/// What the driver asks for.
#[derive(Clone, Copy, Default)]
pub struct Pedals {
    /// Rim speed the engine pushes for (m/s), `None` with the clutch out.
    pub gas: Option<f64>,
    /// Brake torque on each front and each rear wheel (N m).
    pub brake: [f64; 2],
    /// Steering angle, positive to the left (rad).
    pub steer: f64,
}

#[derive(Clone, Copy)]
pub struct Wheel {
    pub body: BodyHandle,
    strut: BodyHandle,
    carrier: BodyHandle,
    spin: JointHandle,
    steer: Option<JointHandle>,
    front: bool,
    mount: Vec3,
}

pub struct Car {
    pub chassis: BodyHandle,
    pub wheels: Vec<Wheel>,
    pub build: Build,
}

fn mass_of(mass: f64, centre: Vec3, inertia: Mat3) -> MassProperties {
    MassProperties {
        mass,
        local_com: centre,
        inertia,
    }
}

/// Inertia of `mass` at `offset` from the point it is taken about.
fn steiner(mass: f64, offset: Vec3) -> Mat3 {
    let o = offset;
    let outer = Mat3::from_cols(o * o.x, o * o.y, o * o.z);
    (Mat3::IDENTITY * o.length_squared() - outer) * mass
}

/// Turn about the axle, centre before that turn and half extents of a lug.
fn lug(i: usize, count: usize, height: f64) -> (Quat, Vec3, Vec3) {
    let turn = Quat::from_rotation_z(TAU * i as f64 / count as f64);
    let half = Vec3::new(height, 0.022, 0.5 * WIDTH);
    (turn, Vec3::X * (RADIUS - height), half)
}

/// Distance to a wheel with lugs, the axle along Z.
fn lugged(count: usize, height: f64) -> SdfGrid {
    let box_at = |p: Vec3, half: Vec3| {
        let q = p.abs() - half;
        q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
    };
    let lugs: Vec<_> = (0..count).map(|i| lug(i, count, height)).collect();
    let reach = [RADIUS + 0.06, RADIUS + 0.06, 0.5 * WIDTH + 0.06].map(|x| x as f32);
    SdfGrid::from_fn(reach.map(|x| -x), reach, 0.015, |p| {
        let p = Vec3::new(p.x.into(), p.y.into(), p.z.into());
        let (out, side) = (p.x.hypot(p.y) - (RADIUS - height), p.z.abs() - 0.5 * WIDTH);
        let core = out.max(0.0).hypot(side.max(0.0)) + out.max(side).min(0.0);
        let bars = lugs
            .iter()
            .map(|&(turn, at, half)| box_at(turn.inverse() * p - at, half));
        bars.fold(core, f64::min) as f32
    })
}

impl Build {
    fn chassis(&self) -> MassProperties {
        let body = rigid::box_inertia(self.mass, Vec3::new(1.3, 0.3, 0.55));
        let Some(cargo) = self.cargo else {
            return mass_of(self.mass, self.centre, Mat3::from_diagonal(body));
        };
        let mass = self.mass + cargo.mass;
        let centre = (self.centre * self.mass + cargo.at * cargo.mass) / mass;
        let inertia = Mat3::from_diagonal(body + rigid::box_inertia(cargo.mass, cargo.half))
            + steiner(self.mass, self.centre - centre)
            + steiner(cargo.mass, cargo.at - centre);
        mass_of(mass, centre, inertia)
    }

    pub fn total_mass(&self) -> f64 {
        self.chassis().mass + 4.0 * (WHEEL_MASS + STRUT_MASS)
    }

    /// Mass one front or rear spring holds up.
    fn sprung(&self, front: bool) -> f64 {
        let body = self.chassis();
        let ahead = 0.5 + body.local_com.x / WHEELBASE;
        0.5 * body.mass * if front { ahead } else { 1.0 - ahead }
    }
}

impl Car {
    /// Car that faces +X with its wheels standing on the height of `ground`, below its middle.
    pub fn new(world: &mut RigidWorld, build: Build, ground: Vec3) -> Result<Self> {
        let at = ground + Vec3::Y * (RADIUS + build.ride);
        let chassis = world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(at)),
            additional_mass: Some(build.chassis()),
            ..Default::default()
        })?;
        let mut wheels = Vec::new();
        for (front, side) in [(true, -1.0), (true, 1.0), (false, -1.0), (false, 1.0)] {
            let along = if front { 0.5 } else { -0.5 } * WHEELBASE;
            let mount = Vec3::new(along, -build.ride, side * 0.5 * TRACK);
            let hub = at + mount;
            let pose = Transform::from_translation(hub);
            let strut = rigid::body(world, pose, STRUT_MASS - KNUCKLE_MASS, Vec3::splat(0.08))?;
            let slide = rigid::joint(
                world,
                Some(chassis),
                strut,
                JointType::Prismatic,
                hub,
                Vec3::Y,
            )?;
            let sprung = build.sprung(front);
            let stiffness = sprung * (TAU * RIDE.0).powi(2);
            world.scene.set_joint_motor(
                slide,
                JointAxis::LinX,
                JointMotor {
                    mode: JointTargetMode::Position,
                    target_position: -sprung * 9.81 / stiffness,
                    stiffness,
                    damping: 2.0 * RIDE.1 * (stiffness * sprung).sqrt(),
                    ..Default::default()
                },
            )?;
            world
                .scene
                .set_joint_limits(slide, JointAxis::LinX, Some(build.travel))?;
            let carrier = rigid::body(world, pose, KNUCKLE_MASS, Vec3::splat(0.05))?;
            let kind = if front {
                JointType::Revolute
            } else {
                JointType::Fixed
            };
            let turn = rigid::joint(world, Some(strut), carrier, kind, hub, Vec3::Y)?;
            // Wheels with lugs never stand in step.
            let ahead = if build.lugs.is_some() {
                (0.6 * wheels.len() as f64).fract() * TAU / LUGS
            } else {
                0.0
            };
            let pose = Transform::new(hub, Quat::from_rotation_z(ahead));
            let round = WHEEL_MASS * RADIUS * RADIUS;
            let body = rigid::body(world, pose, WHEEL_MASS, round * Vec3::new(0.4, 0.4, 0.7))?;
            let mut tread = ColliderDesc::new(ColliderGeometry::Cylinder {
                half_height: 0.5 * WIDTH,
                radius: RADIUS,
            });
            tread.parent = Some(body);
            tread.pose = Transform::from_rotation(Quat::from_rotation_x(FRAC_PI_2));
            tread.friction = 0.9;
            tread.contact_material.stiffness = TREAD.0;
            tread.contact_material.damping = TREAD.1;
            world.scene.insert_collider(tread)?;
            let spin = rigid::joint(
                world,
                Some(carrier),
                body,
                JointType::Revolute,
                hub,
                -Vec3::Z,
            )?;
            wheels.push(Wheel {
                body,
                strut,
                carrier,
                spin,
                steer: front.then_some(turn),
                front,
                mount,
            });
        }
        Ok(Self {
            chassis,
            wheels,
            build,
        })
    }

    /// Wheels in order, then the belly.
    pub fn links(&self, sand: &mut Sand) -> Result<Vec<GranularLink>> {
        let (tread, upright) = match self.build.lugs {
            Some((count, height)) => {
                let sdf = sand.world.add_sdf(lugged(count, height))?;
                (ColliderShape::Grid { sdf }, Transform::IDENTITY)
            }
            None => (
                ColliderShape::Cylinder {
                    radius: RADIUS as f32,
                    half_height: 0.5 * WIDTH as f32,
                },
                Transform::from_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            ),
        };
        let wheels = self.wheels.iter().map(|w| {
            GranularLink::new(w.body, tread)
                .with_local(upright)
                .with_friction(RUBBER_FRICTION)
        });
        let plate = ColliderShape::Box {
            half_extents: BELLY.1.to_array().map(|x| x as f32),
        };
        let belly = GranularLink::new(self.chassis, plate)
            .with_local(Transform::from_translation(BELLY.0))
            .with_friction(0.4);
        Ok(wheels.chain([belly]).collect())
    }

    /// Sets the car rolling forward at `speed`.
    pub fn launch(&self, world: &mut RigidWorld, speed: f64) -> Result<()> {
        let v = Vec3::X * speed;
        let mut set = |body, spin: f64| {
            world
                .scene
                .set_body_velocity(body, SpatialVector::new(v, Vec3::Z * -spin))
        };
        set(self.chassis, 0.0)?;
        for w in &self.wheels {
            set(w.strut, 0.0)?;
            set(w.carrier, 0.0)?;
            set(w.body, speed / RADIUS)?;
        }
        Ok(())
    }

    /// Hands the driver's wishes to the engine, brakes and steering. Open differentials give every
    /// driven wheel the same torque and hold only the mean of their speeds; without them each wheel
    /// has a motor of its own that holds the speed of that wheel.
    pub fn drive(&self, world: &mut RigidWorld, pedals: Pedals) -> Result<()> {
        let driven = self
            .wheels
            .iter()
            .filter(|w| self.build.driven[usize::from(!w.front)]);
        let rates: Vec<f64> = driven.map(|w| self.spin(world, w)).collect();
        let count = rates.len() as f64;
        let mean = rates.iter().sum::<f64>() / count.max(1.0);
        let open = self.build.differentials;
        for w in &self.wheels {
            let end = usize::from(!w.front);
            let brake = pedals.brake[end];
            let rate = self.spin(world, w);
            let motor = if brake > 0.0 {
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    damping: 40.0 * brake,
                    max_force: brake,
                    ..Default::default()
                }
            } else if let (Some(speed), true, false) = (pedals.gas, self.build.driven[end], open) {
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    target_velocity: speed / RADIUS,
                    damping: GOVERNOR,
                    max_force: self.build.engine.pull(rate) / count,
                    ..Default::default()
                }
            } else if let (Some(speed), true) = (pedals.gas, self.build.driven[end]) {
                let short = speed / RADIUS - mean;
                let torque = self.build.engine.pull(mean) / count;
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    // Out of reach, so that the limit is the torque.
                    target_velocity: rate + short.signum() * 1e4,
                    damping: GOVERNOR,
                    max_force: torque.min(GOVERNOR * short.abs()),
                    ..Default::default()
                }
            } else {
                JointMotor::default()
            };
            world
                .scene
                .set_joint_motor(w.spin, JointAxis::AngX, motor)?;
            if let Some(joint) = w.steer {
                world.scene.set_joint_motor(
                    joint,
                    JointAxis::AngX,
                    JointMotor {
                        mode: JointTargetMode::Position,
                        target_position: pedals.steer,
                        stiffness: 6000.0,
                        damping: 250.0,
                        max_force: 900.0,
                        ..Default::default()
                    },
                )?;
            }
        }
        Ok(())
    }

    pub fn pose(&self, world: &RigidWorld) -> Transform {
        pose(world, self.chassis)
    }

    /// Velocity of the chassis in its own frame: ahead, up and to the right.
    pub fn velocity(&self, world: &RigidWorld) -> Vec3 {
        let v = world.scene.body_velocity(self.chassis);
        let v = v.map_or(Vec3::ZERO, |v| v.linear);
        self.pose(world).rotation.inverse() * v
    }

    /// Turning rate of a wheel against its carrier, positive forward (rad/s).
    pub fn spin(&self, world: &RigidWorld, wheel: &Wheel) -> f64 {
        let rate = |b| {
            world
                .scene
                .body_velocity(b)
                .map_or(Vec3::ZERO, |v| v.angular)
        };
        let axle = pose(world, wheel.carrier).rotation * -Vec3::Z;
        (rate(wheel.body) - rate(wheel.carrier)).dot(axle)
    }

    /// Height of the lowest point of each wheel (m).
    pub fn feet(&self, world: &RigidWorld) -> [f64; 4] {
        std::array::from_fn(|i| {
            let p = pose(world, self.wheels[i].body);
            let axle = p.rotation * Vec3::Z;
            p.position.y
                - RADIUS * (1.0 - axle.y * axle.y).max(0.0).sqrt()
                - 0.5 * WIDTH * axle.y.abs()
        })
    }

    /// Momentum of the whole car (N s).
    pub fn momentum(&self, world: &RigidWorld) -> Vec3 {
        let parts = self
            .wheels
            .iter()
            .flat_map(|w| [w.body, w.strut, w.carrier]);
        let parts = parts.chain([self.chassis]);
        parts
            .filter_map(|b| {
                let mass = world.scene.body_mass_properties(b).ok()?.mass;
                Some(world.scene.body_velocity(b).ok()?.linear * mass)
            })
            .sum()
    }

    /// Boxes and wheels that grains stay out of when drawn.
    pub fn belly_box(&self, world: &RigidWorld) -> (Transform, Vec3) {
        let at = Transform::from_translation(BELLY.0);
        (self.pose(world).compose(&at), BELLY.1)
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let pose = self.pose(world);
        let dark = palette::GRAPHITE;
        let paint = self.build.paint;
        let tub = [
            [-1.3, -0.14],
            [1.2, -0.14],
            [1.42, 0.0],
            [1.38, 0.14],
            [0.55, 0.27],
            [-1.3, 0.27],
        ];
        outdoor::prism(canvas, pose, &tub, 0.5, paint);
        outdoor::block(
            canvas,
            pose,
            BELLY.0 - Vec3::Y * 0.15,
            Vec3::new(BELLY.1.x - 0.01, 0.05, BELLY.1.z - 0.01),
            dark,
        );
        for side in [-1.0, 1.0] {
            let at = |p: [f64; 2]| pose.transform_point(Vec3::new(p[0], p[1], side * 0.47));
            for (a, b) in [
                ([0.55, 0.27], [0.2, 0.86]),
                ([0.2, 0.86], [-0.5, 0.86]),
                ([-0.5, 0.86], [-0.55, 0.27]),
            ] {
                canvas.capsule(at(a), at(b), 0.03, dark);
            }
            let lamp = pose.transform_point(Vec3::new(1.38, 0.08, side * 0.34));
            canvas.ball(lamp, 0.055, palette::IVORY);
            let guards: &[f64] = match self.build.lugs {
                Some(_) => &[],
                None => &[0.5, -0.5],
            };
            for x in guards {
                let guard = Vec3::new(x * WHEELBASE, 0.24, side * 0.62);
                outdoor::block(canvas, pose, guard, Vec3::new(0.3, 0.018, 0.14), paint);
            }
        }
        for x in [0.2, -0.5] {
            let at = |z: f64| pose.transform_point(Vec3::new(x, 0.86, z));
            canvas.capsule(at(-0.47), at(0.47), 0.03, dark);
        }
        let roof = Vec3::new(-0.15, 0.89, 0.0);
        outdoor::block(canvas, pose, roof, Vec3::new(0.37, 0.015, 0.47), paint);
        for z in [-0.22, 0.22] {
            for (at, half) in [
                (Vec3::new(-0.42, 0.47, z), Vec3::new(0.05, 0.22, 0.17)),
                (Vec3::new(-0.24, 0.3, z), Vec3::new(0.2, 0.05, 0.17)),
            ] {
                outdoor::block(canvas, pose, at, half, dark);
            }
        }
        if let Some(cargo) = self.build.cargo {
            draw_cargo(canvas, pose, cargo);
        }
        for w in &self.wheels {
            let hub = self::pose(world, w.body);
            if let Some((count, height)) = self.build.lugs {
                outdoor::wheel(canvas, hub, RADIUS - height, WIDTH - 0.008, palette::IVORY);
                for i in 0..count {
                    let (turn, at, half) = lug(i, count, height);
                    let bar = Transform::new(turn * at, turn);
                    canvas.cuboid(hub.compose(&bar), half, outdoor::RUBBER);
                }
            } else {
                outdoor::wheel(canvas, hub, RADIUS - 0.012, WIDTH, palette::IVORY);
                outdoor::lugs(canvas, hub, RADIUS - 0.012, WIDTH, 16);
            }
            self.draw_strut(world, canvas, w);
        }
    }

    /// Damper, coil and arms of one wheel.
    fn draw_strut(&self, world: &RigidWorld, canvas: &mut Canvas, w: &Wheel) {
        let chassis = self.pose(world);
        let inward = -w.mount.z.signum();
        let hub = pose(world, w.strut).position;
        let foot = hub + chassis.rotation * Vec3::new(0.0, 0.03, inward * 0.17);
        let head = chassis.transform_point(Vec3::new(w.mount.x, 0.2, w.mount.z + inward * 0.28));
        canvas.cylinder(foot, head, 0.02, palette::STEEL);
        let axis = head - foot;
        let u = axis.cross(Vec3::X).normalize_or(Vec3::Z);
        let v = axis.cross(u).normalize_or(Vec3::X);
        let coil: Vec<Vec3> = (0..=48)
            .map(|k| {
                let s = f64::from(k) / 48.0;
                let a = TAU * 5.0 * s;
                foot + axis * (0.15 + 0.75 * s) + (u * a.cos() + v * a.sin()) * 0.05
            })
            .collect();
        for pair in coil.windows(2) {
            canvas.cylinder(pair[0], pair[1], 0.011, palette::SKY);
        }
        for x in [-0.18, 0.18] {
            let inner = Vec3::new(w.mount.x + x, -0.08, w.mount.z + inward * 0.33);
            canvas.capsule(hub, chassis.transform_point(inner), 0.02, palette::STEEL);
        }
    }
}

/// Stack of steel-strapped blocks.
fn draw_cargo(canvas: &mut Canvas, pose: Transform, cargo: Cargo) {
    let (h, colors) = (cargo.half, [palette::TEAL, palette::VIOLET]);
    let part = Vec3::new(0.5 * h.x, 0.5 * h.y, h.z);
    for (i, (x, y)) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
        .into_iter()
        .enumerate()
    {
        let at = cargo.at + Vec3::new(x * part.x, y * part.y, 0.0);
        let color = colors[(i + i / 2) % 2];
        outdoor::block(canvas, pose, at, part - Vec3::splat(0.006), color);
    }
    for z in [-0.55, 0.55] {
        let strap = Vec3::new(h.x + 0.006, h.y + 0.006, 0.025);
        let at = cargo.at + Vec3::Z * (z * h.z);
        outdoor::block(canvas, pose, at, strap, palette::GRAPHITE);
    }
}

pub fn pose(world: &RigidWorld, body: BodyHandle) -> Transform {
    world.scene.body_pose(body).unwrap_or(Transform::IDENTITY)
}

/// Static box of the rigid ground.
pub fn block(world: &mut RigidWorld, pose: Transform, half: Vec3) -> Result<()> {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.pose = pose;
    desc.friction = 0.9;
    desc.contact_material.stiffness = TREAD.0;
    desc.contact_material.damping = TREAD.1;
    world.scene.insert_collider(desc)?;
    Ok(())
}

/// Cars, rigid ground and grains that push each other.
pub struct Offroad {
    pub sand: Sand,
    pub world: RigidWorld,
    pub cars: Vec<Car>,
    coupling: GranularCoupling,
    pub time: f64,
}

impl Offroad {
    pub fn new(mut sand: Sand, world: RigidWorld, cars: Vec<Car>) -> Result<Self> {
        let mut links = Vec::new();
        for car in &cars {
            links.extend(car.links(&mut sand)?);
        }
        let coupling = GranularCoupling::new(&world, &mut sand.world, links, 1)?;
        Ok(Self {
            sand,
            world,
            cars,
            coupling,
            time: 0.0,
        })
    }

    /// Advances by `dt` with the pedals of `driver`, which gets the car's number, then calls
    /// `watch` after every exchange with its length.
    pub fn step(
        &mut self,
        dt: f64,
        driver: impl Fn(&Self, usize) -> Pedals,
        mut watch: impl FnMut(&Self, f64),
    ) -> Result<()> {
        let count = (dt / EXCHANGE).ceil().max(1.0);
        let h = dt / count;
        for _ in 0..count as usize {
            for i in 0..self.cars.len() {
                let pedals = driver(self, i);
                self.cars[i].drive(&mut self.world, pedals)?;
            }
            self.coupling
                .step(&mut self.world, &mut self.sand.world, h)?;
            self.time += h;
            watch(self, h);
        }
        self.sand.read()
    }

    /// Load of the grains on part `part` of car `car`: its wheels in order, then its belly.
    pub fn load(&self, car: usize, part: usize) -> GranularLoad {
        self.coupling.load(5 * car + part).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENGINE: Engine = Engine {
        torque: 120.0,
        power: 60e3,
        ratio: 16.0,
    };

    fn free() -> Build {
        Build {
            mass: 500.0,
            centre: Vec3::ZERO,
            cargo: None,
            driven: [false, true],
            differentials: true,
            engine: ENGINE,
            lugs: None,
            ride: 0.16,
            travel: [-0.12, 0.1],
            paint: Color32::WHITE,
        }
    }

    /// A car in free space with full gas: each driven wheel speeds up by its share of the engine's
    /// torque times the gear ratio, from standstill and above the speed of full power.
    #[test]
    fn driven_wheels_get_the_torque_of_the_engine() {
        let build = free();
        for (rate, torque) in [(0.0, 960.0), (100.0, 300.0)] {
            let mut world = RigidWorld::new().unwrap();
            world.scene.set_gravity(Vec3::ZERO).unwrap();
            let car = Car::new(&mut world, build, Vec3::Y * 5.0).unwrap();
            let spin = |i: usize, world: &RigidWorld| car.spin(world, &car.wheels[i]);
            for w in &car.wheels {
                let turning = SpatialVector::new(Vec3::ZERO, Vec3::Z * -rate);
                world.scene.set_body_velocity(w.body, turning).unwrap();
            }
            let before = [spin(0, &world), spin(2, &world)];
            let gas = Pedals {
                gas: Some(200.0),
                ..Default::default()
            };
            car.drive(&mut world, gas).unwrap();
            let h = 1e-3;
            world.step(h).unwrap();
            let inertia = 0.7 * WHEEL_MASS * RADIUS * RADIUS;
            let given = inertia * (spin(2, &world) - before[1]) / h;
            println!("at {rate} rad/s: {given:.1} N m on a driven wheel, engine gives {torque}");
            assert!((given / torque - 1.0).abs() < 0.05, "{given} of {torque}");
            assert!((spin(0, &world) - before[0]).abs() < 0.01 * torque * h / inertia);
        }
    }

    /// Rear wheels at different speeds with the engine near the speed asked for: both get the same
    /// torque, and it follows the mean.
    #[test]
    fn the_differential_shares_the_torque_and_lets_speeds_differ() {
        let mut world = RigidWorld::new().unwrap();
        world.scene.set_gravity(Vec3::ZERO).unwrap();
        let car = Car::new(&mut world, free(), Vec3::Y * 5.0).unwrap();
        for (w, rate) in car.wheels[2..].iter().zip([4.0, 14.0]) {
            let turning = SpatialVector::new(Vec3::ZERO, Vec3::Z * -rate);
            world.scene.set_body_velocity(w.body, turning).unwrap();
        }
        let gas = Pedals {
            gas: Some(10.0 * RADIUS),
            ..Default::default()
        };
        car.drive(&mut world, gas).unwrap();
        let h = 1e-3;
        world.step(h).unwrap();
        let inertia = 0.7 * WHEEL_MASS * RADIUS * RADIUS;
        for (w, rate) in car.wheels[2..].iter().zip([4.0, 14.0]) {
            let given = inertia * (car.spin(&world, w) - rate) / h;
            println!("{given:.1} N m on the wheel at {rate} rad/s");
            assert!((given / GOVERNOR - 1.0).abs() < 0.05, "{given}");
        }
    }
}
