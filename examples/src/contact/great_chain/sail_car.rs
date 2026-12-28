//! Stage 19: the jet of the fan pushes a car with a sail, and the sail slows the air.

use super::fan::Fan;
use super::ribbon::Ribbon;
use super::{Loads, tried};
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
    let more = tried("car mass", 1.0);
    MassProperties {
        mass: more * mass,
        local_com,
        inertia: inertia * more,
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
        desc.friction = tried("car friction", 0.3);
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
            tried("wheel grip", 0.8),
            0.0,
        )?;
        let axle = rigid::joint(world, Some(car), wheel, JointType::Revolute, hub, Vec3::Z)?;
        let motor = JointMotor {
            mode: JointTargetMode::Velocity,
            damping: 0.01,
            max_force: tried("rolling", DRAG),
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
                let drag = tried("sail drag", DRAG_COEFFICIENT);
                let press = 0.5 * fan.air.config().density * drag * area;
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
    use super::super::{fan, vary};
    use super::*;
    use molla_solvers::coupling::add_wrench;

    const H: f64 = 1.0 / 300.0;

    struct Run {
        closed: bool,
        /// How often the switch closed or opened, and motion of the car along the row beyond the
        /// work of the air on it, J.
        changes: usize,
        gift: f64,
        fastest: f64,
        thrust: f64,
        way: f64,
        covered: f64,
        speed: f64,
        /// Largest lift of a ribbon on the guard, rad, and time a ray along the beam was cut, s.
        lift: f64,
        cut: f64,
    }

    impl Run {
        /// Nothing but the air has pushed the car; one millijoule is the car at 0.04 m/s.
        fn by_air(&self) -> bool {
            self.gift < 1e-3
        }

        /// Closed exactly once and still closed.
        fn once(&self) -> bool {
            self.closed && self.changes == 1
        }
    }

    /// Energy of the ball at the switch, J, from a run of stage 17.
    const FALL: f64 = 0.16;

    /// What the stage before may do a little differently.
    #[derive(Clone, Copy)]
    struct Start {
        /// Steps until the ball falls, its place off the plan, m, and its speed over the planned one.
        late: usize,
        aside: Vec3,
        speed: f64,
        /// A strange hand for a tenth of a second: push on the car, and on the switch, which it lifts
        /// while it draws the catch aside, N.
        hand: [f64; 2],
        /// Place of the car off the plan, m.
        car: Vec3,
    }

    const PLAN: Start = Start {
        late: 0,
        aside: Vec3::ZERO,
        speed: 1.0,
        hand: [0.0; 2],
        car: Vec3::ZERO,
    };

    fn run(energy: Option<f64>, charge: f64, part: f64, seconds: f64) -> Run {
        run_from(PLAN, energy, charge, part, seconds)
    }

    /// Drops a ball of 0.3 kg with this much energy on the switch and lets the machine run.
    fn run_from(start: Start, energy: Option<f64>, charge: f64, part: f64, seconds: f64) -> Run {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, tried("floor grip", 0.8)).unwrap();
        let mut fan = fan::add(&mut world, Vec3::ZERO, charge).unwrap();
        let mut car = add(&mut world, Vec3::ZERO).unwrap();
        car.part = part;
        for body in [&[car.car][..], &car.wheels].concat() {
            let mut pose = world.scene.body_pose(body).unwrap();
            pose.position += start.car;
            world.scene.set_body_pose(body, pose).unwrap();
        }
        let drop = |world: &mut RigidWorld, energy: f64| {
            let radius = 0.03;
            let fall = energy * start.speed * start.speed / (0.3 * 9.81);
            let high = 0.5 + 0.0121 + 0.006 + radius + fall;
            let pose = Transform::from_translation(Vec3::new(0.0, high, 0.55) + start.aside);
            let ball = rigid::body(world, pose, 0.3, rigid::ball_inertia(0.3, radius)).unwrap();
            let shape = ColliderGeometry::Ball { radius };
            rigid::collider(world, ball, shape, tried("ball friction", 0.4), 0.0).unwrap();
        };
        let mut found = Run {
            closed: false,
            changes: 0,
            gift: 0.0,
            fastest: 0.0,
            thrust: 0.0,
            way: 0.0,
            covered: 0.0,
            speed: 0.0,
            lift: 0.0,
            cut: 0.0,
        };
        let mass = weight().mass + 4.0 * WHEEL_MASS;
        let (mut work, mut before, mut on) = (0.0, 0.0, false);
        for i in 0..(seconds / H) as usize {
            if let Some(energy) = energy.filter(|_| i == start.late) {
                drop(&mut world, energy);
            }
            fan.load(&mut world, H).unwrap();
            car.load(&mut world, &mut fan, H).unwrap();
            found.changes += usize::from(fan.closed != on);
            on = fan.closed;
            let hand = if (300..330).contains(&i) {
                start.hand
            } else {
                [0.0; 2]
            };
            // The catch has to be out of the way before the arm can rise.
            let lift = if i < 310 { 0.0 } else { hand[1] };
            let held = [
                (car.car, Vec3::X * hand[0], 0.0),
                (fan.switch.arm, Vec3::Y * lift, -0.1 * lift),
                (fan.switch.catch, Vec3::X * hand[1], 0.0),
            ];
            for (body, force, twist) in held {
                add_wrench(&mut world, body, force, Vec3::Z * twist).unwrap();
            }
            world.step(H).unwrap();
            for (body, force, twist) in held {
                add_wrench(&mut world, body, -force, -Vec3::Z * twist).unwrap();
            }
            car.unload(&mut world).unwrap();
            fan.unload(&mut world, H).unwrap();
            let turning = body_state(&world, fan.rotor).unwrap().angular_velocity.x;
            let [way, speed] = car.rolled(&world).unwrap();
            work += car.push * 0.5 * (before + speed) * H;
            before = speed;
            found.gift = found.gift.max(0.5 * mass * speed * speed - work);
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
        assert!(found.once(), "{} changes", found.changes);
        assert!(found.by_air(), "{} J not from the air", found.gift);
        assert!(found.covered > 0.075, "{}", found.covered);
        assert!(found.cut > found.covered - 2.0 * H);
        assert!(found.lift > 0.8, "{}", found.lift);
    }

    #[test]
    fn a_strange_hand_on_car_or_switch_is_noticed() {
        for hand in [[2.0, 0.0], [0.0, 30.0]] {
            let r = run_from(Start { hand, ..PLAN }, Some(FALL), 0.8, 1.0, 1.5);
            println!(
                "HAND {hand:?}: {} changes, {:.2} mJ",
                r.changes,
                1e3 * r.gift
            );
            assert_eq!([!r.by_air(), !r.once()], hand.map(|force| force > 0.0));
        }
    }

    #[test]
    fn three_starts_all_reach_the_beam() {
        // Scatter of the ball assumed, not measured: 10 % of its speed, 1 cm to both sides, 10 ms.
        // The car stands 3 mm off and feels 10 % less or more of the air.
        let weak = Start {
            late: 3,
            aside: Vec3::new(0.01, 0.0, 0.01),
            speed: 0.9,
            hand: [0.0; 2],
            car: Vec3::new(-0.003, 0.0, 0.003),
        };
        let strong = Start {
            late: 7,
            aside: Vec3::new(-0.01, 0.0, -0.01),
            speed: 1.1,
            hand: [0.0; 2],
            car: Vec3::new(0.003, 0.0, -0.003),
        };
        let mut worked = 0;
        for (name, start, part) in [
            ("plan", PLAN, 1.0),
            ("weak", weak, 0.9),
            ("strong", strong, 1.1),
        ] {
            let r = run_from(start, Some(FALL), 0.8, part, 9.0);
            println!(
                "START {name}: {} changes, covered {:.3} s at {:.2} m/s, reserve {:.1}, {:.2} mJ not from the air",
                r.changes,
                r.covered,
                r.speed,
                r.covered / 0.05,
                1e3 * r.gift
            );
            worked += usize::from(r.once() && r.by_air() && r.covered > 0.075);
        }
        assert_eq!(worked, 3);
    }

    #[test]
    fn a_ball_with_less_than_two_thirds_of_its_fall_closes_the_switch() {
        // Two thirds of what the ball brings, and less.
        for energy in [FALL / 1.5, 0.06, 0.04, 0.025] {
            let found = run(Some(energy), 0.8, 1.0, 1.5);
            println!(
                "{energy} J: closed {}, {} changes",
                found.closed, found.changes
            );
            assert!(found.once() || energy < 0.1, "{energy} J");
        }
    }

    #[test]
    #[ignore = "takes minutes; every free value 0.8 and 1.25 times as large"]
    fn free_values_of_fan_and_car() {
        let names = [
            "switch spring",
            "switch friction",
            "ball friction",
            "ball energy",
            "battery voltage",
            "motor torque",
            "motor magnets",
            "motor winding",
            "motor bearings",
            "fan inertia",
            "thrust",
            "blade drag",
            "sail drag",
            "car mass",
            "car friction",
            "rolling",
            "wheel grip",
            "floor grip",
        ];
        // The crane needs 0.05 s of darkness.
        let found = vary(&names, || {
            run(Some(tried("ball energy", FALL)), 0.8, 1.0, 9.0)
        });
        let mut failed = Vec::new();
        for (name, times, r) in &found {
            println!(
                "TABLE {name} x{times}: closed {}, {} changes, {:.2} N, covered {:.3} s at {:.2} m/s, reserve {:.1}, {:.2} mJ not from the air",
                r.closed,
                r.changes,
                r.thrust,
                r.covered,
                r.speed,
                r.covered / 0.05,
                1e3 * r.gift
            );
            if !r.once() || !r.by_air() || r.covered < 0.075 {
                failed.push((name, times));
            }
        }
        // The switch once more, with two thirds of the ball's energy.
        for (name, times, r) in vary(&names[..3], || run(Some(FALL / 1.5), 0.8, 1.0, 1.5)) {
            println!(
                "TABLE two thirds, {name} x{times}: closed {}, {} changes",
                r.closed, r.changes
            );
            if !r.once() {
                failed.push((&"two thirds", &1.0));
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }

    #[test]
    fn two_thirds_of_the_weight_and_of_the_push_are_enough() {
        let found = run(Some(FALL / 1.5), 0.8, 1.0 / 1.5, 11.0);
        assert!(found.once(), "{} changes", found.changes);
        assert!(found.by_air(), "{} J not from the air", found.gift);
        assert!(found.covered > 0.05, "{}", found.covered);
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
            assert_eq!(
                (found.once(), found.changes),
                (energy.is_some(), usize::from(energy.is_some()))
            );
            assert!(
                found.way.abs() < 1e-3 && found.covered == 0.0,
                "{}",
                found.way
            );
        }
    }

    #[test]
    fn a_jet_that_the_sail_does_not_feel_leaves_the_car() {
        let found = run(Some(FALL), 0.8, 0.0, 6.0);
        assert!(found.once() && found.thrust > 3.0, "{} N", found.thrust);
        assert!(
            found.way.abs() < 1e-3 && found.covered == 0.0,
            "{}",
            found.way
        );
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
            let arm = body_state(&world, fan.switch.arm).unwrap();
            let place = Vec3::new(0.0, arm.com().y, 0.55);
            let load = -Vec3::Y * press;
            let twist = (place - arm.com()).cross(load);
            fan.load(&mut world, H).unwrap();
            add_wrench(&mut world, fan.switch.arm, load, twist).unwrap();
            world.step(H).unwrap();
            add_wrench(&mut world, fan.switch.arm, -load, -twist).unwrap();
            fan.unload(&mut world, H).unwrap();
            if fan.closed && needed.is_nan() {
                needed = press;
            }
            if i > 1950 {
                assert!(fan.closed, "open again at step {i}");
                let y = arm.pose.transform_point(Vec3::NEG_X * 0.01).y;
                lowest = [lowest[0].min(y), lowest[1].max(y)];
            }
        }
        // At the place of the ball.
        let give = 1e3 * (lowest[1] - lowest[0]);
        println!("the switch closes at {needed:.2} N and gives {give:.2} mm under 12 N");
        assert!(give < 2.0);
        assert!(needed < 3.0 && fan.closed);
    }
}
