//! The chain of stage 17 and its clock on the real switch of stage 18.

use super::bench::{BACK, EDGE, places};
use super::switch::{ARM, HINGE, OUT, PRESS, tests as alone};
use super::{clockwork, fan, table_chain};
use crate::harness::prelude::*;
use crate::harness::touches::{Link, Touches};
use molla_solvers::coupling::body_state;

const H: f64 = 1.0 / 300.0;
/// Time that the run goes on after the first touch, s.
const AFTER: f64 = 3.0;
/// Torque about the hinge from below that the switch would stand, N m, by hand: the hollow arm has
/// walls of 0.65 mm of aluminium, which bend at 200 N/mm2. The solid tail stands 115 N m and the
/// catch on a steel pin of 6 mm, cut twice at 100 N/mm2, 480 N m.
const BEARS: f64 = 115.0;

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
    /// When the catch fell under the arm or left it.
    catch: Vec<(f64, bool)>,
    /// Force on the arm from above and from below, N, with its time, s, and place in x, m, where its
    /// torque about the hinge is largest.
    force: [[f64; 3]; 2],
    /// Every push from below: from, to, s, and its largest torque about the hinge, N m, with the force,
    /// N, and the place in x, m, at that moment.
    pushes: Vec<[f64; 5]>,
    /// Steps in which something falling touches the tail or the catch, and the largest force of each, N.
    strays: [(usize, f64); 2],
    /// Largest turn back of the caught arm, its bending included, rad, and largest overlap of its
    /// tail and the catch, m.
    back: f64,
    overlap: f64,
    /// Least room between the catch and the tail while it falls under it, m.
    room: f64,
    /// Lowest the ball gets, m.
    lowest: f64,
    faults: Vec<String>,
    fan: f64,
}

/// Lets the clock let the chain go, or not if it has no weight. The clock's weight starts `high`
/// above its place, so it lands on the hook later; the switch stands `aside` of its place.
fn run(weighted: bool, high: f64, aside: Vec3, guards: [bool; 2]) -> Run {
    let mut world = RigidWorld::new().unwrap();
    world.solver.substeps = 4;
    rigid::ground(&mut world, 0.5).unwrap();
    let mut clock_at = places(EDGE)[0];
    clock_at.position.y += high;
    let mut clock = clockwork::add(&mut world, clock_at, weighted).unwrap();
    let table = Transform::from_translation(EDGE);
    let chain = table_chain::add(&mut world, table, BACK).unwrap();
    let mut fan = fan::add(&mut world, aside, 0.8).unwrap();

    let [lip, shield] = guards;
    if !shield {
        world.scene.remove_body(fan.switch.shield).unwrap();
    }
    if !lip {
        world.scene.remove_collider(fan.switch.lip).unwrap();
    }

    let mut seen = Touches::default();
    seen.name(chain.ball, "ball on the chain");
    seen.name(chain.hook, "hook");
    for body in chain.links.iter().chain([&chain.block]) {
        seen.name(*body, "chain");
    }
    seen.name(fan.switch.arm, "switch of 18");
    seen.name(fan.rotor, "fan");

    let mut found = Run {
        lowest: f64::INFINITY,
        room: f64::INFINITY,
        ..Default::default()
    };
    let mut caught = false;
    let mut deepest = f64::NEG_INFINITY;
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
        let closed = fan.switch.closed(&world);
        seen.state("circuit of the fan", closed, time);
        if closed != on {
            on = closed;
            found.circuit.push((time, on));
        }

        if closed && found.catch.last().is_none_or(|c| time < c.0 + 0.05) {
            let room = fan.switch.room(&world).unwrap_or(f64::INFINITY);
            found.room = found.room.min(room);
        }
        if fan.switch.caught(&world) != caught {
            caught = !caught;
            found.catch.push((time, caught));
        }
        seen.state("catch", caught, time);
        let arm = world.scene.body_pose(fan.switch.arm).unwrap();
        let turn = 2.0 * arm.rotation.z.atan2(arm.rotation.w);
        // From a tenth of a second after the catch has fallen under the tail.
        if caught && found.catch.last().is_some_and(|c| time > c.0 + 0.1) {
            deepest = deepest.max(turn);
            found.back = found.back.max(deepest - turn);
        }
        let mut pushed: Vec<[f64; 2]> = Vec::new();
        for pair in world.contact_pairs() {
            if pair.bodies.contains(&Some(fan.switch.tail))
                && pair.bodies.contains(&Some(fan.switch.catch))
            {
                let deep = pair.points.iter().map(|p| p.penetration);
                found.overlap = deep.fold(found.overlap, f64::max);
            }
            let falling = |b: &BodyHandle| {
                [chain.ball, chain.block, chain.hook].contains(b) || chain.links.contains(b)
            };
            let hit = pair.bodies.iter().flatten().any(falling);
            let push = pair.points.iter().map(|p| p.normal_force).sum::<f64>();
            for (stray, part) in found
                .strays
                .iter_mut()
                .zip([fan.switch.tail, fan.switch.catch])
            {
                if hit && push > 0.0 && pair.bodies.contains(&Some(part)) {
                    *stray = (stray.0 + 1, stray.1.max(push));
                }
            }
            let [a, b] = pair.bodies;
            let other = match (a, b) {
                (Some(a), Some(b)) if a == fan.switch.arm && falling(&b) => b,
                (Some(a), Some(b)) if b == fan.switch.arm && falling(&a) => a,
                _ => continue,
            };
            let place = world.scene.body_pose(other).unwrap().position;
            let below = arm.inverse_transform_point(place).y < 0.0;
            let force = pair.points.iter().map(|p| p.normal_force).sum::<f64>();
            if below && force > 0.0 {
                pushed.push([force, place.x]);
            }
            let most = &mut found.force[usize::from(below)];
            let lever = |x: f64| HINGE.x + aside.x - x;
            if force * lever(place.x) > most[0] * lever(most[2]) {
                *most = [force, time, place.x];
            }
        }
        // All that push from below in this step, together about the hinge.
        let torque = pushed
            .iter()
            .map(|[f, x]| f * (HINGE.x + aside.x - x))
            .sum::<f64>();
        let force = pushed.iter().map(|[f, _]| f).sum::<f64>();
        let now = [
            time,
            time,
            torque,
            force,
            HINGE.x + aside.x - torque / force,
        ];
        match found.pushes.last_mut() {
            _ if pushed.is_empty() => {}
            Some(last) if time - last[1] < 1.5 * H => {
                last[1] = time;
                if torque > last[2] {
                    last[2..].copy_from_slice(&now[2..]);
                }
            }
            _ => found.pushes.push(now),
        }
        found.lowest = found.lowest.min(before.pose.position.y);

        let touching = |bodies: &[BodyHandle]| {
            world.contact_pairs().iter().any(|pair| {
                pair.bodies.contains(&Some(fan.switch.arm))
                    && bodies.iter().any(|b| pair.bodies.contains(&Some(*b)))
                    && pair.points.iter().any(|p| p.normal_impulse > 0.0)
            })
        };
        let place = before.pose.position - Vec3::new(0.0, 0.5, 0.55) - aside;
        let note = |touches: &mut Vec<Touch>, now: bool| match touches.last_mut() {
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
        Link::turns("catch", true),
    ];
    found.faults = seen.faults(&list);
    let fan_list = [
        Link::turns("circuit of the fan", true),
        Link::after("circuit of the fan", "fan"),
    ];
    found.faults.extend(seen.faults(&fan_list));
    for tie in seen.ties(&list) {
        println!("SWITCH note {tie}");
    }
    found
}

fn show(name: &str, found: &Run) {
    println!(
        "SWITCH {name}: circuit {:.3?}, catch {:.3?}, fan {:.1} rad/s, ball down to {:.3} m, faults {:?}",
        found.circuit, found.catch, found.fan, found.lowest, found.faults
    );
    for (way, [force, time, x]) in ["above", "below"].iter().zip(found.force) {
        println!(
            "SWITCH   from {way} at most {force:.0} N, {:.1} N m, at {time:.3} s, x {:.0} mm",
            force * (HINGE.x - x),
            1e3 * x
        );
    }
    let [end, contact] = [2.0 * ARM.x, OUT].map(|r| 1e3 * r * found.back);
    println!(
        "SWITCH   way back: arm's end {end:.3} mm, contact {contact:.3} mm of {:.1} mm that open it, {:.2} times; tail in catch {:.4} mm, room on the way {:.2} mm",
        1e3 * PRESS * OUT,
        PRESS / found.back,
        1e3 * found.overlap,
        1e3 * found.room
    );
    println!(
        "SWITCH   tail and catch touched in {:?} steps with up to N; pushed from below {} times",
        found.strays,
        found.pushes.len()
    );
    for [from, to, torque, force, x] in &found.pushes {
        println!(
            "SWITCH     {from:.3} to {to:.3} s: {force:.0} N at x {:.0} mm, {torque:.1} N m",
            1e3 * x
        );
    }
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
        ("plan", 0.0, Vec3::ZERO, [true; 2]),
        ("no lip", 0.0, Vec3::ZERO, [false, true]),
        ("no shield", 0.0, Vec3::ZERO, [true, false]),
        ("neither", 0.0, Vec3::ZERO, [false; 2]),
        ("early", -0.003, Vec3::new(0.01, 0.0, 0.01), [true; 2]),
        ("late", 0.003, Vec3::new(-0.01, 0.0, -0.01), [true; 2]),
    ];
    let found: Vec<_> = std::thread::scope(|scope| {
        let runs = starts.map(|(name, high, aside, guards)| {
            scope.spawn(move || (name, run(true, high, aside, guards)))
        });
        runs.map(|run| run.join().unwrap()).into_iter().collect()
    });
    for (name, run) in &found {
        show(name, run);
    }
    for (name, run) in &found {
        assert!(run.faults.is_empty(), "{name}: {:?}", run.faults);
        assert!(run.circuit.len() == 1 && run.circuit[0].1, "{name}");
        assert!(run.catch.len() == 1 && run.catch[0].1, "{name}");
        let torque = hardest(run);
        assert!(1.5 * torque < BEARS, "{name}: {torque} N m");
        assert!(1.5 * run.back < PRESS, "{name}: {} rad back", run.back);
        assert!(
            run.room > 1e-3 && run.room < 1.0,
            "{name}: {} m of room",
            run.room
        );
        assert!(run.fan > 10.0, "{name}: {}", run.fan);
    }

    // The hardest push of all starts and a tenth more, held for a second at the arm's end, without
    // the shield.
    let most = found
        .iter()
        .map(|(_, run)| hardest(run))
        .fold(0.0, f64::max);
    let lift = 1.1 * most / (2.0 * ARM.x);
    let held = alone::run(alone::Case {
        lift,
        ..alone::PLAN
    });
    let [back, times] = alone::way_back(&held);
    println!(
        "SWITCH hardest push {most:.1} N m, held with a tenth more: {lift:.0} N at the end, contact {:.2} mm back of {:.1} mm, {times:.2} times; {held:?}",
        1e3 * back,
        1e3 * PRESS * OUT
    );
    assert!(most > 0.0, "nothing pushed from below");
    assert_eq!([held.contact, held.catch], [1, 1]);
    assert!(held.closed && held.caught && times > 1.5, "{times}");
}

/// Largest torque from below about the hinge, N m.
fn hardest(run: &Run) -> f64 {
    run.pushes.iter().map(|p| p[2]).fold(0.0, f64::max)
}

#[test]
fn without_the_weight_the_switch_stays_open() {
    let found = run(false, 0.0, Vec3::ZERO, [true; 2]);
    show("no weight", &found);
    assert!(found.ball.is_empty() && found.links.is_empty());
    assert!(found.circuit.is_empty() && found.catch.is_empty());
    assert!(found.fan.abs() < 1e-3);
}
