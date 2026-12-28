//! Stages 18, 19 and 26 on their own, to look at.

use super::bench::{BACK, EDGE, places};
use super::{clockwork, fan, lamp, sail_car, table_chain, tried};
use crate::harness::prelude::*;
use molla_sim::runtime::ColliderDesc;
use molla_solvers::coupling::{add_wrench, body_state};

pub const SPEC: Spec = Spec {
    name: "great_fan",
    about: "A falling weight closes a switch, a fan starts, and its wind drives a car.",
    look_for: "the weight presses the switch, the cable turns green, the fan starts and the car rolls off.",
    view: View::Fixed(camera([1.35, 0.28, 0.85], 2.5, 0.45, 0.3)),
    seconds: 7.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const BALL: f64 = 0.03;

struct Look {
    world: RigidWorld,
    fan: fan::Fan,
    car: sail_car::SailCar,
    weight: BodyHandle,
    covered: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(fan_look()?))
}

fn fan_look() -> Result<Look> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, 0.8)?;
    let fan = fan::add(&mut world, Vec3::ZERO, 0.8)?;
    let car = sail_car::add(&mut world, Vec3::ZERO)?;
    let pose = Transform::from_translation(Vec3::new(-0.01, 0.603, 0.55));
    let weight = rigid::body(&mut world, pose, 0.3, rigid::ball_inertia(0.3, BALL))?;
    let shape = ColliderGeometry::Ball { radius: BALL };
    rigid::collider(&mut world, weight, shape, 0.4, 0.0)?;
    Ok(Look {
        world,
        fan,
        car,
        weight,
        covered: 0.0,
    })
}

impl Scene for Look {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt * 300.0).ceil();
        let h = dt / steps;
        for _ in 0..steps as usize {
            self.fan.load(&mut self.world, h)?;
            self.car.load(&mut self.world, &mut self.fan, h)?;
            self.world.step(h)?;
            self.car.unload(&mut self.world)?;
            self.fan.unload(&mut self.world, h)?;
            if self.car.set_off(&self.world) {
                self.covered += h;
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.locked = true;
        self.fan.draw(&self.world, canvas);
        self.car.draw(&self.world, canvas);
        // The light runs along the ray of the sensor and ends where the ray does.
        let [x, y] = sail_car::BEAM;
        let (from, far) = (Vec3::new(x, y, 0.72), 0.56);
        let hit = self.world.cast_ray(from, Vec3::Z, far).ok().flatten();
        let long = hit.map_or(far, |hit| hit.distance);
        canvas.beam(from, from + Vec3::Z * long, 0.004, palette::BRICK);
        for z in [from.z - 0.02, from.z + far + 0.02] {
            let half = Vec3::new(0.012, 0.5 * (y + 0.02), 0.012);
            let post = Vec3::new(x, half.y, z);
            canvas.cuboid(Transform::from_translation(post), half, palette::GRAPHITE);
        }
        let pose = self.world.scene.body_pose(self.weight);
        canvas.ball(pose.map_or(Vec3::ZERO, |p| p.position), BALL, palette::ROSE);
        let [way, speed] = self.car.rolled(&self.world).unwrap_or([f64::NAN; 2]);
        canvas.reserve(["the jet drives the car", "fan 5.7 N, sail 0.9 N", ""]);
        canvas.text(match (self.fan.closed, self.fan.set_off()) {
            (false, _) => "the switch is open",
            (true, false) => "the fan starts",
            _ => "the jet drives the car",
        });
        let (fan, sail) = (self.fan.thrust, self.car.push);
        canvas.text(format!("fan {fan:.1} N, sail {sail:.1} N"));
        canvas.text(format!("car {way:.2} m, {speed:.1} m/s"));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![Check::at_least(
            "light beam covered",
            self.covered,
            0.075,
            "s",
        )]
    }
}

pub const LAMP: Spec = Spec {
    name: "great_lamp",
    about: "A turning shaft lights a lamp. A sensor sees the light, and the bolt lets the car go.",
    look_for: "the shaft turns, the lamp lights up, the red bolt drops into its coil and the car rolls off.",
    view: View::Fixed(camera([9.06, 0.25, 1.0], 1.15, 0.28, 0.24)),
    seconds: 4.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build: build_lamp,
};

struct LampLook {
    world: RigidWorld,
    shaft: BodyHandle,
    lamp: lamp::Lamp,
    ramp: Ramp,
    /// Largest torque on the shaft, N m.
    drive: f64,
    /// How often the coil was switched.
    switched: usize,
}

/// Slope with the car of the next stage, in the lead's sizes: it leans on the bolt.
struct Ramp {
    planks: Vec<(Transform, Vec3)>,
    car: BodyHandle,
    wheels: Vec<BodyHandle>,
    start: Vec3,
}

const CAR: Vec3 = Vec3::new(0.07, 0.012, 0.035);
const WHEEL: f64 = 0.022;

fn add_ramp(world: &mut RigidWorld) -> Result<Ramp> {
    let (slope, foot, long, wide) = (0.436_f64, Vec3::new(10.15, 0.012, 1.0), 1.2, 0.07);
    let (sin, cos) = slope.sin_cos();
    let on =
        |up: f64, over: f64| foot + Vec3::new(-cos * up + sin * over, sin * up + cos * over, 0.0);
    let turn = Quat::from_rotation_z(-slope);
    let (ends, half) = lamp::slot(slope, 0.01);
    let (slot, side) = ((foot.x - 9.3) / cos, 0.5 * (wide - half));
    let [low, high] = ends.map(|end| slot + end);
    let mut planks = Vec::new();
    for (from, to, z, half) in [
        (0.0, low, 0.0, wide),
        (high, long, 0.0, wide),
        (low, high, wide - side, side),
        (low, high, side - wide, side),
    ] {
        let pose = Transform::new(on(0.5 * (from + to), -0.005) + Vec3::Z * z, turn);
        planks.push((pose, Vec3::new(0.5 * (to - from), 0.005, half)));
    }
    let level = foot + Vec3::new(0.7, -0.006, 0.0);
    planks.push((
        Transform::from_translation(level),
        Vec3::new(0.7, 0.006, wide),
    ));
    for &(pose, half_extents) in &planks {
        let plank = rigid::fixed(world, pose)?;
        let shape = ColliderGeometry::Cuboid { half_extents };
        rigid::collider(world, plank, shape, tried("ramp grip", 0.6), 0.0)?;
    }
    let start = slot + 0.006 / cos + 0.004 + CAR.x;
    let pose = Transform::new(on(start, WHEEL + 0.018), turn);
    let car = rigid::body(world, pose, 0.46, rigid::box_inertia(0.46, CAR))?;
    let shape = ColliderGeometry::Cuboid { half_extents: CAR };
    rigid::collider(world, car, shape, tried("bolt friction", 0.3), 0.0)?;
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: BUMPER,
    });
    desc.parent = Some(car);
    desc.pose = Transform::from_translation(BUMPER_AT);
    desc.friction = tried("bolt friction", 0.3);
    world.scene.insert_collider(desc)?;
    let mut wheels = Vec::new();
    for x in [-0.045, 0.045] {
        for z in [-0.045, 0.045] {
            let at = on(start - x, WHEEL + 2e-4) + Vec3::Z * z;
            let inertia = rigid::ball_inertia(0.01, WHEEL);
            let wheel = rigid::body(world, Transform::from_translation(at), 0.01, inertia)?;
            rigid::collider(
                world,
                wheel,
                ColliderGeometry::Ball { radius: WHEEL },
                tried("ramp grip", 0.6),
                0.0,
            )?;
            rigid::joint(world, Some(car), wheel, JointType::Revolute, at, Vec3::Z)?;
            wheels.push(wheel);
        }
    }
    Ok(Ramp {
        planks,
        car,
        wheels,
        start: pose.position,
    })
}

/// The car leans on the bolt with this plate.
const BUMPER: Vec3 = Vec3::new(0.004, 0.016, 0.02);
const BUMPER_AT: Vec3 = Vec3::new(0.066, -0.018, 0.0);

impl Ramp {
    fn rolled(&self, world: &RigidWorld) -> f64 {
        let pose = world.scene.body_pose(self.car);
        pose.map_or(f64::NAN, |p| p.position.x - self.start.x)
    }

    fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        for &(pose, half) in &self.planks {
            canvas.cuboid(pose, half, palette::STEEL);
        }
        let pose = |body| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        let car = pose(self.car);
        canvas.cuboid(car, CAR, palette::CORAL);
        canvas.cuboid(
            car.compose(&Transform::from_translation(BUMPER_AT)),
            BUMPER,
            palette::CORAL,
        );
        for &wheel in &self.wheels {
            canvas.ball(pose(wheel).position, WHEEL, palette::AMBER);
        }
    }
}

fn build_lamp() -> Result<Box<dyn Scene>> {
    Ok(Box::new(lamp_look()?))
}

fn lamp_look() -> Result<LampLook> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, 0.5)?;
    let at = Vec3::new(8.3, 0.3, 1.0);
    let shaft = rigid::body(
        &mut world,
        Transform::from_translation(at),
        5.0,
        Vec3::splat(0.026),
    )?;
    rigid::joint(&mut world, None, shaft, JointType::Revolute, at, Vec3::X)?;
    let lamp = lamp::add(&mut world, Vec3::ZERO, shaft)?;
    let ramp = add_ramp(&mut world)?;
    Ok(LampLook {
        world,
        shaft,
        lamp,
        ramp,
        drive: 1.5,
        switched: 0,
    })
}

impl Scene for LampLook {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt * 300.0).ceil();
        let h = dt / steps;
        for _ in 0..steps as usize {
            // In place of the engine: slowly up to 100 rad/s.
            let speed = body_state(&self.world, self.shaft)?.angular_velocity.x;
            let drive = Vec3::X * (100.0 - speed).clamp(0.0, self.drive);
            let on = self.lamp.coil > 0.0;
            self.lamp.load(&mut self.world, h)?;
            self.switched += usize::from((self.lamp.coil > 0.0) != on);
            add_wrench(&mut self.world, self.shaft, Vec3::ZERO, drive)?;
            self.world.step(h)?;
            add_wrench(&mut self.world, self.shaft, Vec3::ZERO, -drive)?;
            self.lamp.unload(&mut self.world)?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.locked = true;
        self.ramp.draw(&self.world, canvas);
        self.lamp.draw(&self.world, canvas);
        canvas.reserve([
            "lamp 12.0 V, 30.0 W",
            "light sensor 100 µA, on at 20, off at 10",
            "",
        ]);
        let l = &self.lamp;
        canvas.text(format!("lamp {:.1} V, {:.1} W", l.voltage, l.power));
        let seen = 1e6 * l.seen;
        canvas.text(format!(
            "light sensor {seen:.0} µA, on at {:.0}, off at {:.0}",
            1e6 * lamp::THRESHOLD,
            1e6 * lamp::RELEASE
        ));
        canvas.text(if l.set_off(&self.world) {
            "the bolt is pulled"
        } else {
            "the bolt holds the car"
        });
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let way = self.lamp.pulled(&self.world).unwrap_or(f64::NAN);
        vec![
            Check::at_least("bolt pulled", 1e3 * way, 15.0, "mm"),
            Check::at_least("car rolled", self.ramp.rolled(&self.world), 0.5, "m"),
        ]
    }
}

/// The chain of stage 17 with its clock, on the switch.
pub const SWITCH: Spec = Spec {
    name: "great_switch",
    about: "The ball on a falling chain presses an arm down, and a catch falls under the arm's tail.",
    look_for: "the arm snaps down, the contact turns green, the teal catch holds the arm while the chain falls.",
    view: View::Fixed(camera([0.05, 0.56, 0.55], 0.75, 0.12, 0.12)),
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build: build_switch,
};

struct SwitchLook {
    world: RigidWorld,
    clock: clockwork::Clockwork,
    chain: table_chain::TableChain,
    fan: fan::Fan,
}

fn build_switch() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, 0.5)?;
    let clock = clockwork::add(&mut world, places(EDGE)[0], true)?;
    let table = Transform::from_translation(EDGE);
    let chain = table_chain::add(&mut world, table, BACK)?;
    let fan = fan::add(&mut world, Vec3::ZERO, 0.8)?;
    Ok(Box::new(SwitchLook {
        world,
        clock,
        chain,
        fan,
    }))
}

impl Scene for SwitchLook {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt * 300.0).ceil();
        let h = dt / steps;
        for _ in 0..steps as usize {
            self.clock.load(&mut self.world)?;
            self.fan.load(&mut self.world, h)?;
            self.world.step(h)?;
            self.fan.unload(&mut self.world, h)?;
            self.clock.unload(&mut self.world)?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.clock.draw(&self.world, canvas);
        self.chain.draw(&self.world, canvas);
        self.fan.draw(&self.world, canvas);
        canvas.reserve(["the contact is closed", "the catch holds the arm"]);
        canvas.text(if self.fan.closed {
            "the contact is closed"
        } else {
            "the contact is open"
        });
        canvas.text(if self.fan.switch.caught(&self.world) {
            "the catch holds the arm"
        } else {
            "the catch leans on the arm's tail"
        });
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let caught = f64::from(u8::from(self.fan.switch.caught(&self.world)));
        vec![Check::at_least("catch holds the arm", caught, 1.0, "")]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact::great_chain::{overlap, vary};

    #[test]
    fn nothing_overlaps_at_the_start_and_a_bolt_in_the_plank_is_seen() {
        let mut look = lamp_look().unwrap();
        let (deep, bodies) = overlap(&mut look.world).unwrap();
        println!("deepest {:.3} mm between {bodies:?}", 1e3 * deep);
        assert!(deep < 2e-4, "{deep}");
        // A block beside the foot of the bolt that reaches 2 mm into it.
        let mut look = lamp_look().unwrap();
        let bolt = look.world.scene.body_pose(look.lamp.bolt).unwrap();
        let place = bolt.position + Vec3::new(0.012, -0.025, 0.0);
        let block = rigid::fixed(&mut look.world, Transform::from_translation(place)).unwrap();
        let half_extents = Vec3::new(0.008, 0.002, 0.02);
        let shape = ColliderGeometry::Cuboid { half_extents };
        rigid::collider(&mut look.world, block, shape, 0.3, 0.0).unwrap();
        let (deep, bodies) = overlap(&mut look.world).unwrap();
        println!("block: {:.3} mm", 1e3 * deep);
        assert!((deep - 2e-3).abs() < 2e-4, "{deep}");
        assert!(bodies.contains(&Some(look.lamp.bolt)));
    }

    /// Poses of all bodies with every bit.
    fn poses(world: &RigidWorld) -> Vec<[u64; 7]> {
        let bodies = world.scene.bodies();
        let pose = |(body, _)| world.scene.body_pose(body).unwrap();
        bodies
            .map(pose)
            .map(|p| {
                let ([x, y, z], [a, b, c, d]) = (p.position.to_array(), p.rotation.to_array());
                [x, y, z, a, b, c, d].map(f64::to_bits)
            })
            .collect()
    }

    #[test]
    fn restored_fan_and_car_go_on_bit_for_bit() {
        // Saved in the fall of the weight, while the fan speeds up, and with the car on its way.
        for at in [5, 80, 190] {
            let (mut look, mut again) = (fan_look().unwrap(), fan_look().unwrap());
            (0..at).for_each(|_| look.step(1.0 / 60.0).unwrap());
            again.world.restore(&look.world.save().unwrap()).unwrap();
            again.fan.restore(&look.fan.save()).unwrap();
            again.car.restore(&look.car.save()).unwrap();
            for scene in [&mut look, &mut again] {
                (0..60).for_each(|_| scene.step(1.0 / 60.0).unwrap());
            }
            assert_eq!(poses(&look.world), poses(&again.world), "saved at {at}");
            assert!(look.fan.save() == again.fan.save(), "saved at {at}");
            assert!(look.car.save() == again.car.save(), "saved at {at}");
        }
    }

    #[test]
    fn a_restored_lamp_goes_on_bit_for_bit() {
        // Saved while the lamp warms up, and with the car on its way.
        for at in [50, 88] {
            let (mut look, mut again) = (lamp_look().unwrap(), lamp_look().unwrap());
            (0..at).for_each(|_| look.step(1.0 / 60.0).unwrap());
            again.world.restore(&look.world.save().unwrap()).unwrap();
            again.lamp.restore(&look.lamp.save()).unwrap();
            for scene in [&mut look, &mut again] {
                (0..60).for_each(|_| scene.step(1.0 / 60.0).unwrap());
            }
            assert_eq!(poses(&look.world), poses(&again.world), "saved at {at}");
            assert!(look.lamp.save() == again.lamp.save(), "saved at {at}");
        }
    }

    #[test]
    #[ignore = "takes a while; every free value 0.8 and 1.25 times as large"]
    fn free_values_on_the_ramp() {
        let names = [
            "bolt friction",
            "ramp grip",
            "pull",
            "coil",
            "bolt spring",
            "bolt mass",
        ];
        // With two thirds of the coil's pull, and once more with the shaft at rest.
        let found = vary(&names, || {
            let mut rolled = [0.0; 2];
            let mut switched = [0; 2];
            for ((way, times), drive) in rolled.iter_mut().zip(&mut switched).zip([1.5, 0.0]) {
                let mut look = lamp_look().unwrap();
                look.drive = drive;
                look.lamp.strength = 1.0 / 1.5;
                (0..240).for_each(|_| look.step(1.0 / 60.0).unwrap());
                *way = look.ramp.rolled(&look.world);
                *times = look.switched;
            }
            (rolled, switched)
        });
        let mut failed = Vec::new();
        for (name, times, ([lit, still], switched)) in &found {
            println!(
                "TABLE ramp, {name} x{times}: rolled {lit:.2} m, at rest {still:.5} m, switched {switched:?}"
            );
            if *lit < 0.5 || still.abs() > 2e-3 || *switched != [1, 0] {
                failed.push((name, times));
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }

    #[test]
    fn the_light_lets_the_car_go_and_without_it_the_bolt_holds() {
        // As built, with two thirds of the coil's pull, and with the shaft at rest.
        for (drive, strength) in [(1.5, 1.0), (1.5, 1.0 / 1.5), (0.0, 1.0)] {
            let mut look = lamp_look().unwrap();
            look.drive = drive;
            look.lamp.strength = strength;
            let mut gone = None;
            for i in 0..240 {
                look.step(1.0 / 60.0).unwrap();
                if gone.is_none() && look.ramp.rolled(&look.world) > 0.01 {
                    gone = Some(f64::from(i) / 60.0);
                }
            }
            let way = look.ramp.rolled(&look.world);
            assert_eq!(look.switched, usize::from(drive > 0.0));
            println!("drive {drive} N m: car gone at {gone:?} s, rolled {way:.4} m");
            if drive > 0.0 {
                assert!(way > 0.5, "{way}");
            } else {
                assert!(way.abs() < 2e-3, "{way}");
            }
        }
    }
}
