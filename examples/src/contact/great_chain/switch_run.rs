//! The chain of stage 17 and its clock on the real switch of stage 18.

use super::bench::{BACK, EDGE, places};
use super::{clockwork, fan, table_chain};
use crate::harness::prelude::*;
use crate::harness::touches::{Link, Touches};
use molla_solvers::coupling::body_state;

const H: f64 = 1.0 / 300.0;
/// Time that the run goes on after the first touch, s.
const AFTER: f64 = 2.0;

/// One stretch of time in which two parts touch: from, to, and the speed and place of the ball,
/// seen from the middle of the arm's landing place, right before.
#[derive(Debug)]
struct Touch {
    from: f64,
    to: f64,
    speed: Vec3,
    place: Vec3,
}

#[derive(Default)]
struct Run {
    /// Ball on arm, chain on arm, and arm on contact.
    ball: Vec<Touch>,
    links: Vec<Touch>,
    contact: Vec<Touch>,
    /// When the circuit of the fan changed, and to what.
    circuit: Vec<(f64, bool)>,
    faults: Vec<String>,
    fan: f64,
}

/// Lets the clock let the chain go, or not if it has no weight. The clock's weight starts `high`
/// above its place, so it lands on the hook later; the switch stands `aside` of its place.
fn run(weighted: bool, high: f64, aside: Vec3, substeps: usize) -> Run {
    let mut world = RigidWorld::new().unwrap();
    world.solver.substeps = substeps;
    rigid::ground(&mut world, 0.5).unwrap();
    let mut clock_at = places(EDGE)[0];
    clock_at.position.y += high;
    let mut clock = clockwork::add(&mut world, clock_at, weighted).unwrap();
    let table = Transform::from_translation(EDGE);
    let chain = table_chain::add(&mut world, table, BACK).unwrap();
    let mut fan = fan::add(&mut world, aside, 0.8).unwrap();

    let mut seen = Touches::default();
    seen.name(chain.ball, "ball on the chain");
    seen.name(chain.hook, "hook");
    for body in chain.links.iter().chain([&chain.block]) {
        seen.name(*body, "chain");
    }
    seen.name(fan.arm, "switch of 18");
    seen.name(fan.rotor, "fan");

    let mut found = Run::default();
    let (mut on, mut time) = (false, 0.0);
    let last = |found: &Run| found.ball.first().map_or(12.0, |t| t.from + AFTER);
    while time < last(&found) {
        let before = body_state(&world, chain.ball).unwrap();
        clock.load(&mut world).unwrap();
        fan.load(&mut world, H).unwrap();
        world.step(H).unwrap();
        fan.unload(&mut world, H).unwrap();
        clock.unload(&mut world).unwrap();
        time += H;
        seen.watch(&world, time).unwrap();
        let closed = fan.touches(&world);
        seen.state("circuit of the fan", closed, time);
        if closed != on {
            on = closed;
            found.circuit.push((time, on));
        }

        let touching = |bodies: &[BodyHandle]| {
            world.contact_pairs().iter().any(|pair| {
                pair.bodies.contains(&Some(fan.arm))
                    && bodies.iter().any(|b| pair.bodies.contains(&Some(*b)))
                    && pair.points.iter().any(|p| p.normal_impulse > 0.0)
            })
        };
        let place = before.pose.position - Vec3::new(0.0, 0.5, 0.55) - aside;
        let mut note = |touches: &mut Vec<Touch>, now: bool| match touches.last_mut() {
            Some(last) if now && time - last.to < 1.5 * H => last.to = time,
            _ if now => touches.push(Touch {
                from: time,
                to: time,
                speed: before.linear_velocity,
                place,
            }),
            _ => {}
        };
        note(&mut found.ball, touching(&[chain.ball]));
        note(&mut found.links, touching(&chain.links));
        note(&mut found.contact, closed);
    }
    found.fan = body_state(&world, fan.rotor).unwrap().angular_velocity.x;
    let list = [
        Link::hits("ball on the chain", "switch of 18"),
        Link::turns("circuit of the fan", true),
        Link::after("circuit of the fan", "fan"),
    ];
    found.faults = seen.faults(&list);
    for tie in seen.ties(&list) {
        println!("SWITCH note {tie}");
    }
    found
}

fn show(name: &str, found: &Run) {
    println!(
        "SWITCH {name}: circuit {:.3?}, fan {:.1} rad/s, faults {:?}",
        found.circuit, found.fan, found.faults
    );
    for (what, touches) in [
        ("ball on arm", &found.ball),
        ("chain on arm", &found.links),
        ("arm on contact", &found.contact),
    ] {
        println!("SWITCH   {what}: {} times", touches.len());
        for t in touches.iter().take(8) {
            println!(
                "SWITCH     {:.3} to {:.3} s, ball {:.2} m/s at {:.1} mm",
                t.from,
                t.to,
                t.speed,
                1e3 * t.place
            );
        }
    }
}

#[test]
fn the_chain_closes_the_switch_once_in_all_starts() {
    // The scatter of stage 16 is assumed: 3 mm of the weight's height and 1 cm to each side.
    let starts = [
        ("plan", 0.0, Vec3::ZERO),
        ("early", -0.003, Vec3::new(0.01, 0.0, 0.01)),
        ("late", 0.003, Vec3::new(-0.01, 0.0, -0.01)),
    ];
    let found: Vec<_> = std::thread::scope(|scope| {
        let runs = starts
            .map(|(name, high, aside)| scope.spawn(move || (name, run(true, high, aside, 4))));
        runs.map(|run| run.join().unwrap()).into_iter().collect()
    });
    for (name, run) in &found {
        show(name, run);
    }
    for (name, run) in &found {
        assert!(run.faults.is_empty(), "{name}: {:?}", run.faults);
        assert!(run.circuit.len() == 1 && run.circuit[0].1, "{name}");
        assert!(run.ball.len() == 1, "{name}: {} hits", run.ball.len());
        assert!(run.fan > 10.0, "{name}: {}", run.fan);
    }
}

#[test]
fn without_the_weight_the_switch_stays_open() {
    let found = run(false, 0.0, Vec3::ZERO, 4);
    show("no weight", &found);
    assert!(found.ball.is_empty() && found.links.is_empty());
    assert!(found.circuit.is_empty() && found.fan.abs() < 1e-3);
}
