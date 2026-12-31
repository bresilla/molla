//! Ropes: chains of cords between two ties, against closed formulas.

use molla_math::{Mat3, SpatialVector, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle};
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::cord_net::{Anchor, CordContact, CordMaterial, CordNet};
use molla_solvers::rigid_world::RigidWorld;

const G: f64 = 9.81;
const CONTACT: CordContact = CordContact {
    stiffness: 2.0e4,
    damping_ratio: 0.5,
    friction: 0.6,
    slip_speed: 1e-3,
};
/// A 28 mm polyester rope that stretches 5 % under 42 kN.
const ROPE: CordMaterial = CordMaterial {
    stiffness: 8.3e5,
    damping: 17.0,
    density: 0.56,
};

fn fixed(at: Vec3) -> Anchor {
    Anchor::Point(at, Vec3::ZERO)
}

/// A rope of `pieces` pieces and total length `length`, its nodes on the line between the places
/// `ends` and tied to `anchors`.
fn rope(
    length: f64,
    pieces: usize,
    material: CordMaterial,
    ends: [Vec3; 2],
    anchors: [Anchor; 2],
) -> CordNet {
    let mut net = CordNet::new(CONTACT);
    let piece = length / pieces as f64;
    for i in 1..pieces {
        let at = ends[0].lerp(ends[1], i as f64 / pieces as f64);
        net.add_node(at, Vec3::ZERO, 0.0, 0.014, false).unwrap();
        if i > 1 {
            net.add_cord(i - 2, i - 1, piece, material).unwrap();
        }
    }
    net.add_tie(0, anchors[0], piece, material).unwrap();
    net.add_tie(pieces - 2, anchors[1], piece, material)
        .unwrap();
    net
}

fn empty() -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world
}

fn block(world: &mut RigidWorld, mass: f64, at: Vec3, velocity: SpatialVector) -> BodyHandle {
    let params = BodyParams::new();
    let body = world
        .scene
        .insert_body(BodyDesc {
            params,
            velocity,
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::new(0.05, 0.0, 0.02),
                inertia: Mat3::from_diagonal(Vec3::new(1.2, 2.5, 2.4) * (mass / 20.0)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut pose = world.scene.body_pose(body).unwrap();
    pose.position = at;
    world.scene.set_body_pose(body, pose).unwrap();
    world.scene.set_body_velocity(body, velocity).unwrap();
    body
}

/// Momentum and spin about the world origin.
fn momentum(world: &RigidWorld, body: BodyHandle) -> SpatialVector {
    let mass = world.scene.body_mass_properties(body).unwrap();
    let velocity = world.scene.body_velocity(body).unwrap();
    let turn = Mat3::from_quat(world.scene.body_pose(body).unwrap().rotation);
    let push = velocity.linear * mass.mass;
    let spin = turn * mass.inertia * turn.transpose() * velocity.angular;
    let arm = world.scene.body_world_com(body).unwrap();
    SpatialVector::new(push, spin + arm.cross(push))
}

/// Parameter `a` of the catenary of `length` between level points `span` apart.
fn catenary(span: f64, length: f64) -> f64 {
    let (mut low, mut high) = (0.05 * span, 1e3 * span);
    for _ in 0..100 {
        let a = 0.5 * (low + high);
        if 2.0 * a * (0.5 * span / a).sinh() > length {
            low = a;
        } else {
            high = a;
        }
    }
    low
}

#[test]
fn a_hanging_rope_takes_the_shape_and_pull_of_the_catenary() {
    let (span, length, height) = (10.0, 11.0, 5.0);
    let ends = [0.0, span].map(|x| Vec3::new(x, height, 0.0));
    let mut world = empty();
    let mut net = rope(length, 40, ROPE, ends, ends.map(fixed));
    net.gravity = Vec3::NEG_Y * G;
    let substeps = net.substeps_for(1e-3);
    // Stopping the rope whenever it slows down brings it to rest.
    let mut before = 0.0;
    for _ in 0..20_000 {
        net.step(&mut world, 1e-3, substeps).unwrap();
        let motion = |i: usize| net.masses()[i] * net.velocities()[i].length_squared();
        let now: f64 = (0..net.points().len()).map(motion).sum();
        if now < before {
            for i in 0..net.points().len() {
                let stop = net.velocities()[i] * -net.masses()[i];
                net.kick(i, stop).unwrap();
            }
            before = 0.0;
        } else {
            before = now;
        }
    }
    let a = catenary(span, length);
    let sag = height - net.points()[19].y;
    let right = a * ((0.5 * span / a).cosh() - 1.0);
    let level = ROPE.density * G * a;
    println!(
        "sag {sag:.4} m for {right:.4}, {:?} for {level:.3} N",
        net.ties()[0].load
    );
    assert!((sag / right - 1.0).abs() < 0.005, "{sag} for {right}");
    for (tie, side) in net.ties().iter().zip([1.0, -1.0]) {
        let weight = 0.5 * net.mass() * G;
        assert!((side * tie.load.x / level - 1.0).abs() < 0.005, "{tie:?}");
        assert!((-tie.load.y / weight - 1.0).abs() < 0.005, "{tie:?}");
    }
}

/// The pulls at the ends differ by what the weight and the change of momentum of the rope take.
#[test]
fn the_pulls_at_both_ends_differ_only_by_the_mass_of_the_rope() {
    let ends = [Vec3::Y * 9.0, Vec3::new(16.0, 9.0, 0.0)];
    let mut world = empty();
    let mut net = rope(16.0, 40, ROPE, ends, ends.map(fixed));
    net.gravity = Vec3::NEG_Y * G;
    let (dt, mut peak) = (1e-3, 0.0_f64);
    let substeps = net.substeps_for(dt);
    for step in 0..2000 {
        let t = dt * step as f64;
        let speed = Vec3::new(1.5 * (3.0 * t).sin(), 0.0, (5.0 * t).cos());
        let at = ends[1] + Vec3::new(0.5 * (1.0 - (3.0 * t).cos()), 0.0, 0.2 * (5.0 * t).sin());
        net.set_anchor(1, Anchor::Point(at, speed)).unwrap();
        let before = net.momentum().linear;
        net.step(&mut world, dt, substeps).unwrap();
        let [a, b] = [net.ties()[0].load, net.ties()[1].load];
        let taken = net.gravity * net.mass() - (net.momentum().linear - before) / dt;
        assert!((a + b - taken).length() < 1e-7, "{:?}", a + b - taken);
        peak = peak.max(a.length());
    }
    println!("peak pull {:.1} kN", peak / 1e3);
    assert!(peak > 2e4, "the rope was never taut: {peak}");
}

#[test]
fn two_bodies_on_a_rope_keep_their_momentum_together() {
    let mut world = empty();
    let away = SpatialVector::new(Vec3::new(2.0, 0.3, 0.0), Vec3::new(0.3, 0.2, -0.4));
    let bodies = [
        block(&mut world, 20.0, Vec3::ZERO, SpatialVector::ZERO),
        block(&mut world, 35.0, Vec3::X * 3.0, away),
    ];
    let hooks = [Vec3::new(0.2, 0.1, 0.0), Vec3::new(-0.2, 0.0, 0.1)];
    let ends = [hooks[0], Vec3::X * 3.0 + hooks[1]];
    let soft = CordMaterial {
        stiffness: 2e4,
        damping: 1.0,
        density: 0.1,
    };
    let anchors = [0, 1].map(|i| Anchor::Body(bodies[i], hooks[i]));
    let mut net = rope(3.2, 16, soft, ends, anchors);
    let total = |net: &CordNet, world: &RigidWorld| {
        let parts = [
            net.momentum(),
            momentum(world, bodies[0]),
            momentum(world, bodies[1]),
        ];
        let linear: Vec3 = parts.iter().map(|p| p.linear).sum();
        SpatialVector::new(linear, parts.iter().map(|p| p.angular).sum())
    };
    let start = total(&net, &world);
    let dt = 1e-3;
    let substeps = net.substeps_for(dt);
    let mut taken = 0.0_f64;
    for step in 0..3000 {
        net.step(&mut world, dt, substeps).unwrap();
        world.step(dt).unwrap();
        let now = total(&net, &world);
        let (p, l) = (now.linear - start.linear, now.angular - start.angular);
        assert!(
            p.length() <= 1e-10 && l.length() <= 1e-10,
            "step {step}: {p:?} {l:?}"
        );
        taken = taken.max(momentum(&world, bodies[0]).linear.length());
    }
    assert!(taken > 10.0, "the rope passed on only {taken} N s");
}

#[test]
fn a_falling_rope_keeps_its_energy() {
    let ends = [Vec3::ZERO, Vec3::X * 5.0];
    let lossless = CordMaterial {
        damping: 0.0,
        ..ROPE
    };
    let mut world = empty();
    let mut net = CordNet::new(CONTACT);
    for i in 0..40 {
        let at = ends[0].lerp(ends[1], (i + 1) as f64 / 40.0);
        net.add_node(at, Vec3::ZERO, 0.0, 0.0, false).unwrap();
        if i > 0 {
            net.add_cord(i - 1, i, 0.125, lossless).unwrap();
        }
    }
    net.add_tie(0, fixed(ends[0]), 0.125, lossless).unwrap();
    net.gravity = Vec3::NEG_Y * G;
    let dt = 1e-3;
    let substeps = 4 * net.substeps_for(dt);
    let scale = 0.5 * net.mass() * G * 5.0;
    let (mut worst, mut fallen) = (0.0_f64, 0.0_f64);
    for _ in 0..1500 {
        net.step(&mut world, dt, substeps).unwrap();
        let heights = net.points().iter().zip(net.masses());
        let height: f64 = heights.map(|(p, m)| m * G * p.y).sum();
        worst = worst.max((net.energy() + height).abs() / scale);
        fallen = fallen.max(-height / scale);
    }
    println!("energy off by {:.3} % of the fall", 100.0 * worst);
    assert!(fallen > 0.8, "{fallen}");
    assert!(worst < 0.01, "{worst}");
}

#[test]
fn a_rope_dragged_over_the_floor_pulls_with_its_friction() {
    let ends = [Vec3::Y * 0.014, Vec3::new(10.0, 0.014, 0.0)];
    let mut world = empty();
    let mut net = rope(10.0, 40, ROPE, ends, ends.map(fixed));
    net.gravity = Vec3::NEG_Y * G;
    net.floor = Some(0.0);
    let dt = 1e-3;
    let substeps = net.substeps_for(dt);
    let (mut sum, mut count) = (0.0, 0.0);
    for step in 0..4000 {
        // The rear end follows with slack, so it only lies there.
        let x = dt * step as f64;
        let front = Anchor::Point(ends[1] + Vec3::X * x, Vec3::X);
        let rear = Anchor::Point(ends[0] + Vec3::X * (x + 0.2), Vec3::X);
        net.set_anchor(0, rear).unwrap();
        net.set_anchor(1, front).unwrap();
        net.step(&mut world, dt, substeps).unwrap();
        assert!(net.points().iter().all(|p| p.y > 0.0));
        if step >= 2000 {
            sum -= net.ties()[1].load.x;
            count += 1.0;
        }
    }
    let (pull, right) = (sum / count, CONTACT.friction * net.mass() * G);
    println!("drag {pull:.2} N for {right:.2}");
    assert!((pull / right - 1.0).abs() < 0.02, "{pull} for {right}");
}

/// A body of 8 t runs at 0.9 m/s into a rope of 16 m with `slack`: the peak pull at the far end, the
/// same by formula, the largest mean pull over two ways of a wave there and back, and the peak for a
/// rope without mass. In the formula the body stretches a spring, and the wave that the start sends
/// through the rope adds a share (Timoshenko, Vibration Problems in Engineering, 2nd ed., eq. 194).
fn jerk(density: f64, pieces: usize, slack: f64, gravity: f64) -> [f64; 4] {
    let (mass, speed, length) = (8000.0, 0.9, 16.0);
    let material = CordMaterial { density, ..ROPE };
    let mut world = empty();
    let running = SpatialVector::new(Vec3::X * speed, Vec3::ZERO);
    let centre = Vec3::new(0.05, 0.0, 0.02);
    let far = Vec3::Y * 0.3 + centre - Vec3::X * (length - slack);
    let body = block(&mut world, mass, Vec3::Y * 0.3, running);
    let ends = [Vec3::Y * 0.3 + centre, far];
    let anchors = [Anchor::Body(body, centre), fixed(far)];
    let mut net = rope(length, pieces, material, ends, anchors);
    net.gravity = Vec3::NEG_Y * gravity;
    net.floor = (gravity > 0.0).then_some(0.0);
    let dt = 1e-3;
    let substeps = net.substeps_for(dt);
    let (mut peak, mut pulls) = (0.0_f64, Vec::new());
    for _ in 0..2000 {
        net.step(&mut world, dt, substeps).unwrap();
        world.step(dt).unwrap();
        let pull = net.ties()[1].load.length();
        peak = peak.max(pull);
        pulls.push(pull);
    }
    let light = speed * (ROPE.stiffness / length * mass).sqrt();
    let right = light * (1.0 + (density * length / mass).sqrt());
    println!("{density} kg/m, {pieces} pieces: peak {peak:.0} N for {right:.0} N");
    let there = length * (density / ROPE.stiffness).sqrt();
    let span = (4.0 * there / dt).round() as usize;
    let means = pulls
        .windows(span)
        .map(|w| w.iter().sum::<f64>() / span as f64);
    [peak, right, means.fold(0.0, f64::max), light]
}

#[test]
fn the_jerk_of_a_running_body_does_not_depend_on_the_number_of_nodes() {
    let runs = [40, 80, 160].map(|pieces| jerk(ROPE.density, pieces, 0.5, G));
    for pair in runs.windows(2) {
        assert!((pair[0][0] / pair[1][0] - 1.0).abs() < 0.03, "{runs:?}");
    }
}

/// A slack rope with weight whips when it comes taut, and its waves lift the peak above that of a
/// taut one by a few percent. Without them, in the mean over two ways of a wave through the rope and
/// back, the pull stays below that of a light spring, as lifting and speeding up the rope takes work.
/// The limit holds for ropes up to 1.5 times as heavy as this one; at three times it is 3.6 %.
#[test]
fn a_slack_rope_pulls_a_little_less_apart_from_its_waves() {
    let heavier = 1.5 * ROPE.density;
    let known = [40, 80, 160].map(|pieces| (ROPE.density, pieces, 0.5));
    for (density, pieces, slack) in known.into_iter().chain([(heavier, 80, 0.3)]) {
        let [_, right, mean, light] = jerk(density, pieces, slack, G);
        println!("mean {mean:.0} N for {light:.0} N, outside its range: {right:.0} N");
        assert!((0.97..1.0).contains(&(mean / light)), "{mean} for {light}");
    }
}

#[test]
fn the_wave_in_a_heavy_rope_adds_its_share_to_the_jerk() {
    for density in [ROPE.density, 10.0 * ROPE.density] {
        let [peak, right, ..] = jerk(density, 80, 0.0, 0.0);
        assert!((peak / right - 1.0).abs() < 0.03, "{peak} for {right}");
    }
}

#[test]
fn a_tie_needs_its_steps_and_is_idle_when_slack() {
    let mut world = empty();
    let (mass, rest, dt) = (0.01, 0.5, 0.01);
    let material = CordMaterial {
        stiffness: 1000.0,
        damping: 0.0,
        density: 0.0,
    };
    let mut net = CordNet::new(CONTACT);
    net.add_node(Vec3::X * 0.4, Vec3::ZERO, mass, 0.0, false)
        .unwrap();
    net.add_tie(0, fixed(Vec3::ZERO), rest, material).unwrap();
    // One mass on a spring to a fixed point swings at sqrt(k / m).
    let needed = (dt * (material.stiffness / rest / mass).sqrt() / 2.0).ceil() as usize;
    assert_eq!(net.substeps_for(dt), needed);
    net.step(&mut world, dt, needed).unwrap();
    assert_eq!((net.ties()[0].load, net.energy()), (Vec3::ZERO, 0.0));
}

#[test]
fn a_slack_tie_does_not_brake_a_node_that_leaves() {
    let mut world = empty();
    let material = CordMaterial {
        stiffness: 1000.0,
        damping: 2000.0,
        density: 0.0,
    };
    let mut net = CordNet::new(CONTACT);
    let (from, away) = (Vec3::X * 0.4, Vec3::X * 0.1);
    net.add_node(from, away, 1.0, 0.0, false).unwrap();
    net.add_tie(0, fixed(Vec3::ZERO), 0.5, material).unwrap();
    let dt = 0.01;
    for _ in 0..20 {
        net.step(&mut world, dt, net.substeps_for(dt)).unwrap();
        assert_eq!(net.ties()[0].load, Vec3::ZERO);
    }
    assert_eq!(net.velocities()[0], away);
}
