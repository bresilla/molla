//! Stage 19: the jet of the fan pushes a car with a sail, and the sail slows the air.

use super::Loads;
use super::fan::Fan;
use super::ribbon::Ribbon;
use crate::harness::prelude::*;
use molla_core::{Pack, Unpack};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, ColliderDesc};
use molla_sim::{JointTargetMode, MassProperties};
use molla_solvers::coupling::body_state;

/// Start of the car, and the light beam that it covers.
pub const START: Vec3 = Vec3::new(1.1, 0.075, 1.0);
pub const BEAM: [f64; 2] = [2.46, 0.10];
const STOP: f64 = 2.95;
/// Masses of floor, sail with frame, and side plate, and of a wheel, half size of the car, radius of the wheels and their places.
const MASS: [f64; 3] = [1.06, 0.14, 0.10];
const WHEEL_MASS: f64 = 0.05;
const HALF: Vec3 = Vec3::new(0.16, 0.012, 0.07);
const WHEEL: f64 = 0.045;
const WHEELS: [[f64; 2]; 4] = [[-0.12, -0.09], [-0.12, 0.09], [0.12, -0.09], [0.12, 0.09]];
/// Torque that holds a wheel back, N m: a rolling resistance of one percent of the weight.
const DRAG: f64 = 1.65e-3;
/// Middle of the plate that covers the beam, seen from the car, and its half size.
const PLATE: Vec3 = Vec3::new(0.0, 0.025, 0.12);
const PLATE_HALF: Vec3 = Vec3::new(0.10, 0.06, 0.004);
/// Middle of the sail, its half side, and drag coefficient of a flat square plate. The sail is
/// drawn with a belly; its push is that of the flat plate.
const SAIL: Vec3 = Vec3::new(0.0, 0.275, 0.0);
const SAIL_HALF: f64 = 0.2;
const DRAG_COEFFICIENT: f64 = 1.17;
const PIECES: usize = 8;
/// Tip of the mast.
const TIP: Vec3 = Vec3::new(0.012, SAIL.y + SAIL_HALF + 0.04, 0.0);

pub struct SailCar {
    at: Vec3,
    pub car: BodyHandle,
    wheels: [BodyHandle; 4],
    /// Push of the air in the last step, N, and the part of it that reaches the car.
    pub push: f64,
    pub part: f64,
    ribbon: Ribbon,
    loads: Loads,
}

/// Mass, centre and inertia of the car without its wheels, from its three parts.
fn weight() -> MassProperties {
    let sail = Vec3::new(0.004, SAIL_HALF, SAIL_HALF);
    let parts = [(Vec3::ZERO, HALF), (SAIL, sail), (PLATE, PLATE_HALF)];
    let mass: f64 = MASS.iter().sum();
    let sum: Vec3 = MASS.iter().zip(parts).map(|(m, (at, _))| at * *m).sum();
    let local_com = sum / mass;
    let mut inertia = Mat3::ZERO;
    for (m, (at, half)) in MASS.into_iter().zip(parts) {
        let d = at - local_com;
        let away = Mat3::from_cols(d * d.x, d * d.y, d * d.z);
        let own = Mat3::from_diagonal(rigid::box_inertia(m, half));
        inertia += own + (Mat3::from_diagonal(Vec3::splat(d.length_squared())) - away) * m;
    }
    MassProperties {
        mass,
        local_com,
        inertia,
    }
}

pub fn add(world: &mut RigidWorld, at: Vec3) -> Result<SailCar> {
    let middle = at + START;
    let pose = Transform::from_translation(middle);
    let car = world.scene.insert_body(BodyDesc {
        params: molla_sim::BodyParams::new().with_pose(pose),
        additional_mass: Some(weight()),
        ..Default::default()
    })?;
    let mut block = |body, place: Vec3, half_extents| {
        let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
        desc.parent = Some(body);
        desc.pose = Transform::from_translation(place);
        desc.friction = 0.3;
        world.scene.insert_collider(desc)
    };
    block(car, Vec3::ZERO, HALF)?;
    // The light barrier of the next stage sees this plate.
    block(car, PLATE, PLATE_HALF)?;
    let mut wheels = Vec::new();
    for [x, z] in WHEELS {
        let hub = (middle + Vec3::new(x, 0.0, z)).with_y(at.y + WHEEL);
        let pose = Transform::from_translation(hub);
        // A disc of 24 mm; its axle lies along Z.
        let across = WHEEL_MASS * (WHEEL * WHEEL / 4.0 + 0.024 * 0.024 / 12.0);
        let inertia = Vec3::new(across, across, 0.5 * WHEEL_MASS * WHEEL * WHEEL);
        let wheel = rigid::body(world, pose, WHEEL_MASS, inertia)?;
        rigid::collider(
            world,
            wheel,
            ColliderGeometry::Ball { radius: WHEEL },
            0.8,
            0.0,
        )?;
        let axle = rigid::joint(world, Some(car), wheel, JointType::Revolute, hub, Vec3::Z)?;
        let motor = JointMotor {
            mode: JointTargetMode::Velocity,
            damping: 0.01,
            max_force: DRAG,
            ..Default::default()
        };
        world.scene.set_joint_motor(axle, JointAxis::AngX, motor)?;
        wheels.push(wheel);
    }
    let buffer = rigid::fixed(world, Transform::from_translation(stop(at)))?;
    let half = Vec3::new(0.02, 0.05, 0.07);
    rigid::collider(
        world,
        buffer,
        ColliderGeometry::Cuboid { half_extents: half },
        0.3,
        0.1,
    )?;
    Ok(SailCar {
        at,
        car,
        wheels: wheels.try_into().map_err(|_| "four wheels")?,
        push: 0.0,
        part: 1.0,
        ribbon: Ribbon::new(middle + TIP, 0.25, palette::LIME),
        loads: Loads::default(),
    })
}

fn stop(at: Vec3) -> Vec3 {
    at + Vec3::new(STOP + 0.02, 0.05, START.z)
}

impl SailCar {
    /// Pushes the car with the air of the fan, and the air back.
    pub fn load(&mut self, world: &mut RigidWorld, fan: &mut Fan, h: f64) -> Result<()> {
        let state = body_state(world, self.car)?;
        let normal = state.pose.rotation * Vec3::X;
        let area = (2.0 * SAIL_HALF / PIECES as f64).powi(2);
        let place = |i: usize| SAIL_HALF * ((2 * i + 1) as f64 / PIECES as f64 - 1.0);
        let (mut force, mut twist) = (Vec3::ZERO, Vec3::ZERO);
        for j in 0..PIECES {
            for k in 0..PIECES {
                let piece = SAIL + Vec3::new(0.0, place(j), place(k));
                let point = state.pose.transform_point(piece);
                let wind = fan.air.velocity_at(point)? - state.velocity_at(point);
                let across = wind.dot(normal);
                let press = 0.5 * fan.air.config().density * DRAG_COEFFICIENT * area;
                let push = normal * (press * across * wind.length() * self.part);
                fan.forces.add(point, -push * fan.share())?;
                force += push;
                twist += (point - state.com()).cross(push);
            }
        }
        self.push = force.x;
        self.loads.put(world, self.car, force, twist)?;
        let tip = state.pose.transform_point(TIP);
        self.ribbon.step(tip, &fan.air, h)
    }

    pub fn unload(&mut self, world: &mut RigidWorld) -> Result<()> {
        self.loads.take_off(world)
    }

    /// The plate covers the beam.
    pub fn set_off(&self, world: &RigidWorld) -> bool {
        let Ok(pose) = world.scene.body_pose(self.car) else {
            return false;
        };
        let beam = self.at + Vec3::new(BEAM[0], BEAM[1], 0.0);
        let local = pose.inverse_transform_point(beam.with_z(pose.position.z)) - PLATE;
        local.x.abs() < PLATE_HALF.x && local.y.abs() < PLATE_HALF.y
    }

    /// Everything the steps have changed apart from the bodies, between two steps.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.reals(&[self.push]);
        self.ribbon.save(&mut pack);
        pack.finish()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        [self.push] = from.reals()?;
        self.ribbon.restore(&mut from)?;
        Ok(from.end()?)
    }

    /// Way and speed of the car along the row.
    pub fn rolled(&self, world: &RigidWorld) -> Result<[f64; 2]> {
        let state = body_state(world, self.car)?;
        let way = state.pose.position.x - self.at.x - START.x;
        Ok([way, state.linear_velocity.x])
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let pose = |body| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        let car = pose(self.car);
        canvas.cuboid(car, HALF, palette::SKY);
        let part = |place: Vec3| car.compose(&Transform::from_translation(place));
        canvas.cuboid(part(PLATE), PLATE_HALF, palette::BRICK);
        const ROWS: usize = 10;
        let mut points = Vec::new();
        for i in 0..=ROWS {
            for j in 0..=ROWS {
                let [y, z] = [i, j].map(|i| 2.0 * i as f64 / ROWS as f64 - 1.0);
                let belly = 0.07 * (1.0 - y * y) * (1.0 - z * z);
                let place = SAIL + Vec3::new(belly, y * SAIL_HALF, z * SAIL_HALF);
                points.push(car.transform_point(place));
            }
        }
        let mut faces = Vec::new();
        for i in 0..ROWS {
            for j in 0..ROWS {
                let a = i * (ROWS + 1) + j;
                faces.push([a, a + 1, a + ROWS + 1]);
                faces.push([a + 1, a + ROWS + 2, a + ROWS + 1]);
            }
        }
        canvas.surface(&points, &faces, palette::CORAL);
        let mut bar = |a: Vec3, b: Vec3, thick: f64| {
            let [a, b] = [a, b].map(|p| car.transform_point(p));
            canvas.capsule(a, b, thick, palette::VIOLET);
        };
        let corner = |y: f64, z: f64| SAIL + Vec3::new(0.0, y, z) * SAIL_HALF;
        for side in [-1.0, 1.0] {
            bar(Vec3::Z * 0.06 * side, corner(-1.0, side), 0.007);
            bar(corner(-1.0, side), corner(1.0, side), 0.008);
            bar(corner(side, -1.0), corner(side, 1.0), 0.008);
        }
        bar(corner(1.0, 0.0), TIP, 0.006);
        self.ribbon.draw(canvas);
        for wheel in self.wheels {
            let hub = pose(wheel);
            let half = Vec3::Z * 0.012;
            let [a, b] = [-half, half].map(|p| hub.transform_point(p));
            canvas.cylinder(a, b, WHEEL, palette::GRAPHITE);
            let mark = hub.compose(&Transform::from_translation(Vec3::X * 0.026));
            canvas.cuboid(mark, Vec3::new(0.012, 0.006, 0.0135), palette::IVORY);
        }
        let buffer = Transform::from_translation(stop(self.at));
        canvas.cuboid(buffer, Vec3::new(0.02, 0.05, 0.07), palette::GRAPHITE);
    }
}

#[cfg(test)]
mod tests {
    use super::super::fan;
    use super::*;
    use molla_solvers::coupling::add_wrench;

    const H: f64 = 1.0 / 300.0;

    struct Run {
        closed: bool,
        fastest: f64,
        thrust: f64,
        way: f64,
        covered: f64,
        speed: f64,
        /// Largest lift of a ribbon on the guard, rad, and time a ray along the beam was cut, s.
        lift: f64,
        cut: f64,
    }

    /// Energy of the ball that the chain drops on the switch, J.
    const FALL: f64 = 0.3 * 9.81 * 0.19;

    /// Drops a ball of 0.3 kg with this much energy on the switch and lets the machine run.
    fn run(energy: Option<f64>, charge: f64, part: f64, seconds: f64) -> Run {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.8).unwrap();
        let mut fan = fan::add(&mut world, Vec3::ZERO, charge).unwrap();
        let mut car = add(&mut world, Vec3::ZERO).unwrap();
        car.part = part;
        if let Some(energy) = energy {
            let radius = 0.03;
            let high = 0.5 + 0.0121 + 0.006 + radius + energy / (0.3 * 9.81);
            let pose = Transform::from_translation(Vec3::new(0.0, high, 0.55));
            let ball =
                rigid::body(&mut world, pose, 0.3, rigid::ball_inertia(0.3, radius)).unwrap();
            let shape = ColliderGeometry::Ball { radius };
            rigid::collider(&mut world, ball, shape, 0.4, 0.0).unwrap();
        }
        let mut found = Run {
            closed: false,
            fastest: 0.0,
            thrust: 0.0,
            way: 0.0,
            covered: 0.0,
            speed: 0.0,
            lift: 0.0,
            cut: 0.0,
        };
        for i in 0..(seconds / H) as usize {
            fan.load(&mut world, H).unwrap();
            car.load(&mut world, &mut fan, H).unwrap();
            world.step(H).unwrap();
            car.unload(&mut world).unwrap();
            fan.unload(&mut world, H).unwrap();
            let turning = body_state(&world, fan.rotor).unwrap().angular_velocity.x;
            let [way, speed] = car.rolled(&world).unwrap();
            found.fastest = found.fastest.max(turning);
            found.thrust = found.thrust.max(fan.thrust);
            found.way = way;
            let lifted = fan.ribbons.iter().map(Ribbon::lift).fold(0.0, f64::max);
            found.lift = found.lift.max(lifted);
            let from = Vec3::new(BEAM[0], BEAM[1], 1.35);
            if world.cast_ray(from, -Vec3::Z, 0.7).unwrap().is_some() {
                found.cut += H;
            }
            if car.set_off(&world) {
                found.covered += H;
                found.speed = found.speed.max(speed);
            }
            if i % 150 == 0 {
                println!(
                    "t {:.1} closed {} fan {turning:5.1} rad/s thrust {:.2} N push {:.2} N way {way:.3} m {speed:.2} m/s",
                    i as f64 * H,
                    fan.closed,
                    fan.thrust,
                    car.push
                );
            }
        }
        found.closed = fan.closed;
        found
    }

    #[test]
    fn the_weight_starts_the_fan_and_the_jet_drives_the_car_past_the_beam() {
        let found = run(Some(FALL), 0.8, 1.0, 9.0);
        println!(
            "{:.1} rad/s, {:.2} N, beam covered {:.3} s at {:.2} m/s",
            found.fastest, found.thrust, found.covered, found.speed
        );
        println!(
            "ribbons up to {:.2} rad, ray cut for {:.3} s",
            found.lift, found.cut
        );
        assert!(found.closed && found.covered > 0.075, "{}", found.covered);
        assert!(found.cut > found.covered - 2.0 * H);
        assert!(found.lift > 0.8, "{}", found.lift);
    }

    #[test]
    fn two_thirds_of_the_weight_and_of_the_push_are_enough() {
        let found = run(Some(FALL / 1.5), 0.8, 1.0 / 1.5, 11.0);
        assert!(found.closed && found.covered > 0.05, "{}", found.covered);
    }

    #[test]
    #[ignore = "takes minutes; finds how little of the push is enough"]
    fn how_little_of_the_push_reaches_the_beam() {
        for part in [0.5, 0.35, 0.25, 0.18, 0.12] {
            let found = run(Some(FALL), 0.8, part, 25.0);
            println!(
                "{part} of the push: way {:.2} m, covered {:.3} s",
                found.way, found.covered
            );
        }
    }

    #[test]
    fn sail_and_plate_weigh_where_they_are() {
        // Second program: numpy, from the same three boxes.
        let found = weight();
        println!("{found:?}");
        assert!((found.mass - 1.3).abs() < 1e-12);
        let middle = Vec3::new(0.000000, 0.031538, 0.009231);
        assert!((found.local_com - middle).length() < 1e-5);
        let turning = Vec3::new(0.016322, 0.014307, 0.020774);
        let own = Vec3::new(
            found.inertia.x_axis.x,
            found.inertia.y_axis.y,
            found.inertia.z_axis.z,
        );
        assert!((own - turning).length() < 2e-6, "{own}");
        assert!((found.inertia.y_axis.z - 0.000078).abs() < 2e-6);
    }

    #[test]
    fn without_the_weight_or_the_battery_the_car_stays() {
        for (energy, charge) in [(None, 0.8), (Some(FALL), 0.0)] {
            let found = run(energy, charge, 1.0, 4.0);
            assert!(found.lift < 0.05 && found.cut == 0.0, "{}", found.lift);
            assert_eq!(found.closed, energy.is_some());
            assert!(
                found.way.abs() < 1e-3 && found.covered == 0.0,
                "{}",
                found.way
            );
        }
    }

    #[test]
    fn the_switch_needs_little_and_stays_closed() {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let mut fan = fan::add(&mut world, Vec3::ZERO, 0.8).unwrap();
        let mut needed = f64::NAN;
        let mut lowest = [f64::INFINITY, f64::NEG_INFINITY];
        for i in 0..2400 {
            // Pressed harder and harder for six seconds, then let go.
            // Then the weight of ball and chain for a second.
            let heavy = (2000..2300).contains(&i);
            let press = if heavy {
                12.0
            } else if i < 1800 && needed.is_nan() {
                i as f64 / 600.0
            } else {
                0.0
            };
            let arm = body_state(&world, fan.arm).unwrap();
            let place = Vec3::new(0.0, arm.com().y, 0.55);
            let load = -Vec3::Y * press;
            let twist = (place - arm.com()).cross(load);
            fan.load(&mut world, H).unwrap();
            add_wrench(&mut world, fan.arm, load, twist).unwrap();
            world.step(H).unwrap();
            add_wrench(&mut world, fan.arm, -load, -twist).unwrap();
            fan.unload(&mut world, H).unwrap();
            if fan.closed && needed.is_nan() {
                needed = press;
            }
            if i > 1950 {
                assert!(fan.closed, "open again at step {i}");
                let y = body_state(&world, fan.arm).unwrap().com().y;
                lowest = [lowest[0].min(y), lowest[1].max(y)];
            }
        }
        // The middle of the arm is 0.06 m from the hinge, the ball 0.08 m.
        let give = 1e3 * (lowest[1] - lowest[0]) * 0.08 / 0.06;
        println!("the switch closes at {needed:.2} N and gives {give:.2} mm under 12 N");
        assert!(give < 2.0);
        assert!(needed < 3.0 && fan.closed);
    }
}
