//! The real engine of stage 25 on the generator, lamp and bolt of stage 26.

use super::engine::{Engine, SWITCH, Setup};
use super::lamp::{self, RELEASE, THRESHOLD};
use super::ramp::add_ramp;
use super::{tried, vary};
use crate::harness::prelude::*;
use molla_solvers::coupling::{add_wrench, body_state};

const H: f64 = 1.0 / 300.0;
/// Middle of the engine on the floor: the free end of its shaft then lies at x = 8.2.
const ENGINE: Vec3 = Vec3::new(7.4, 0.0, 1.0);
/// Pull and way of the net's cord on the starter's switch, N and m.
const CORD: [f64; 2] = [6.0, 0.020];
/// The switch at the top of the mast cuts the ignition at this time, s.
const CUT: f64 = 5.0;

#[derive(Clone, Copy)]
struct Case {
    setup: Setup,
    cord: f64,
    covered: bool,
    /// Share of the pull of the coil.
    strength: f64,
}

const PLAN: Case = Case {
    setup: Setup::WHOLE,
    cord: CORD[0],
    covered: false,
    strength: 1.0,
};

struct Found {
    /// When the coil and the starter's circuit changed, and to what.
    coil: Vec<(f64, bool)>,
    starter: Vec<(f64, bool)>,
    /// Way of the bolt before the cut, m, and speed of the crank then: mean and least of the last
    /// second, and the fastest of the run, rad/s.
    pulled: f64,
    speed: [f64; 3],
    /// Current of the sensor before the cut, A: the least of the last second and the last one.
    light: [f64; 2],
    /// Force of the car on the bolt before the coil is on, N, time from there until the bolt has gone
    /// 15 mm, s, and way of the car before the cut, m.
    side: f64,
    drop: f64,
    rolled: f64,
    /// Least pull over spring and friction of car and guide on the bolt at its start, and largest torque
    /// of the generator, N m.
    reserve: f64,
    torque: f64,
    faults: Vec<String>,
}

fn run(case: Case) -> Found {
    let mut world = RigidWorld::new().unwrap();
    world.solver.substeps = 4;
    let mut engine = Engine::add(&mut world, ENGINE, case.setup).unwrap();
    let mut lamp = lamp::add(&mut world, Vec3::ZERO, engine.crank).unwrap();
    lamp.strength = case.strength;
    let ramp = add_ramp(&mut world).unwrap();
    if case.covered {
        let middle = Transform::from_translation(Vec3::new(8.915, 0.42, 1.0));
        let plate = rigid::fixed(&mut world, middle).unwrap();
        let half_extents = Vec3::new(0.003, 0.05, 0.05);
        let shape = ColliderGeometry::Cuboid { half_extents };
        rigid::collider(&mut world, plate, shape, 0.3, 0.0).unwrap();
    }
    let mut seen = Touches::default();
    seen.name(engine.switch.lever, "starter switch");
    seen.name(engine.crank, "crank");
    seen.name(lamp.bolt, "bolt");
    let mut found = Found {
        coil: Vec::new(),
        starter: Vec::new(),
        pulled: 0.0,
        speed: [0.0, f64::INFINITY, 0.0],
        light: [f64::INFINITY, 0.0],
        side: 0.0,
        drop: f64::NAN,
        rolled: 0.0,
        reserve: f64::INFINITY,
        torque: 0.0,
        faults: Vec::new(),
    };
    let steps = (9.0 / H) as usize;
    for i in 0..steps {
        let time = (i + 1) as f64 * H;
        engine.ignition = time < CUT;
        let lever = engine.switch.lever;
        let tip = world.scene.body_pose(lever).unwrap().rotation * Vec3::Y * SWITCH.arm;
        let pull = if engine.switch.moved(&world) < CORD[1] {
            tip.cross(Vec3::NEG_X * case.cord)
        } else {
            Vec3::ZERO
        };
        engine.load(&mut world, H).unwrap();
        lamp.load(&mut world, H).unwrap();
        let way = lamp.pulled(&world).unwrap();
        let on = lamp.coil > 0.0;
        if !on && time < CUT && time > 0.3 {
            found.side = found.side.max(ramp.leans(&world, lamp.bolt));
        }
        let holds = tried("bolt spring", lamp::SPRING[0])
            + (tried("bolt friction", 0.3)
                + tried("guide friction", lamp::GUIDE[0]) * lamp::GUIDE[1])
                * found.side;
        if on && way < 1e-3 {
            found.reserve = found.reserve.min(lamp.pull / holds);
        }
        found.torque = found.torque.max(lamp.torque);
        add_wrench(&mut world, lever, Vec3::ZERO, pull).unwrap();
        world.step(H).unwrap();
        add_wrench(&mut world, lever, Vec3::ZERO, -pull).unwrap();
        lamp.unload(&mut world).unwrap();
        engine.unload(&mut world).unwrap();

        seen.watch(&world, time).unwrap();
        seen.state("ignition", engine.ignition, time);
        seen.state("coil of the bolt", on, time);
        for (list, now) in [
            (&mut found.coil, on),
            (&mut found.starter, engine.starting()),
        ] {
            if list.last().is_some_and(|c| c.1) != now {
                list.push((time, now));
            }
        }
        let speed = body_state(&world, engine.crank).unwrap().angular_velocity.x;
        found.speed[2] = found.speed[2].max(speed);
        if time < CUT {
            found.pulled = lamp.pulled(&world).unwrap();
            found.rolled = ramp.rolled(&world);
            if found.drop.is_nan() && found.pulled > 0.015 {
                found.drop = time - found.coil.last().unwrap().0;
            }
            found.light[1] = lamp.seen;
            if time > CUT - 1.0 {
                found.speed[0] += speed * H;
                found.speed[1] = found.speed[1].min(speed);
                found.light[0] = found.light[0].min(lamp.seen);
            }
        }
        if i % 60 == 0 {
            println!(
                "t {time:.1} crank {speed:5.1} rad/s, generator {:.2} N m, lamp {:.1} V {:.1} W, sensor {:.0} uA, bolt {:.1} mm",
                lamp.torque,
                lamp.voltage,
                lamp.power,
                1e6 * lamp.seen,
                1e3 * way
            );
        }
    }
    let list = [
        Link::turns("ignition", true),
        Link::after("crank", "coil of the bolt"),
        Link::turns("coil of the bolt", true),
        Link::after("coil of the bolt", "bolt"),
        Link::turns("ignition", false),
        Link::turns("coil of the bolt", false),
    ];
    found.faults = seen.faults(&list);
    found
}

fn show(name: &str, f: &Found) {
    println!(
        "SPARK {name}: coil {:.2?}, starter {:.2?}, bolt {:.1} mm in {:.3} s, car {:.2} N on it, rolled {:.4} m, crank mean {:.1}, least {:.1}, fastest {:.1} rad/s, light {:.2} to switch on, {:.2} to stay, pull {:.2}, {:.2} N m, faults {:?}",
        f.coil,
        f.starter,
        1e3 * f.pulled,
        f.drop,
        f.side,
        f.rolled,
        f.speed[0],
        f.speed[1],
        f.speed[2],
        f.light[1] / THRESHOLD,
        f.light[0] / RELEASE,
        f.reserve,
        f.torque,
        f.faults
    );
}

#[test]
fn the_engine_lights_the_lamp_and_the_bolt_goes_once() {
    // Then with nine tenths and eleven tenths of the pull on the cord and of the starter's torque.
    let start = |share: f64| Case {
        setup: Setup {
            starter: share,
            fuel: true,
        },
        cord: CORD[0] * share,
        ..PLAN
    };
    let cases = [("plan", PLAN), ("weak", start(0.9)), ("strong", start(1.1))];
    let found = cases.map(|(name, case)| (name, run(case)));
    for (name, f) in &found {
        show(name, f);
    }
    for (name, f) in &found {
        assert!(f.pulled > 0.015 && f.rolled > 0.5, "{name}");
        // On once, and off only after the ignition has been cut.
        assert_eq!(f.coil.len(), 2, "{name}: {:?}", f.coil);
        assert!(f.coil[0].1 && f.coil[1].0 > CUT, "{name}");
        assert!(f.light[0] > 1.5 * RELEASE && f.reserve > 1.5, "{name}");
        assert!(f.torque < 0.6 && f.speed[1] > 60.0, "{name}");
        assert!(f.faults.is_empty(), "{name}: {:?}", f.faults);
    }
}

#[test]
fn a_covered_lamp_an_engine_without_fuel_or_no_pull_leave_the_bolt() {
    let without = Setup {
        fuel: false,
        ..Setup::WHOLE
    };
    let cases = [
        (
            "covered",
            Case {
                covered: true,
                ..PLAN
            },
        ),
        (
            "no fuel",
            Case {
                setup: without,
                ..PLAN
            },
        ),
        ("no cord", Case { cord: 0.0, ..PLAN }),
    ];
    for (name, case) in cases {
        let f = run(case);
        show(name, &f);
        assert!(
            f.coil.is_empty() && f.pulled.abs() < 1e-4 && f.rolled.abs() < 2e-3,
            "{name}"
        );
    }
}

#[test]
fn the_leaning_car_does_not_hold_the_bolt() {
    // Two thirds of the pull, then every friction between car and bolt with the whole pull.
    let weak = Case {
        strength: 1.0 / 1.5,
        ..PLAN
    };
    let mut found = vec![("two thirds of the pull", 1.0, run(weak))];
    found.extend(vary(&["bolt friction", "guide friction"], || run(PLAN)));
    for (name, times, f) in &found {
        show(&format!("{name} x{times}"), f);
    }
    for (name, times, f) in &found {
        let gone = f.pulled > 0.0155 && f.rolled > 0.5 && f.coil.len() == 2;
        assert!(gone, "{name} x{times}: {} m", f.pulled);
        assert!(
            *name == "two thirds of the pull" || f.reserve > 1.25,
            "{name} x{times}"
        );
        assert!(f.faults.is_empty(), "{name} x{times}: {:?}", f.faults);
    }
}
