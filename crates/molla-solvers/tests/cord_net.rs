//! Cords and nets of point masses alone and against a tumbling rigid body.

use molla_math::{Mat3, SpatialVector, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle};
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::cord_net::{CordContact, CordMaterial, CordNet, CordObstacle};
use molla_solvers::rigid_world::RigidWorld;

const CONTACT: CordContact = CordContact {
    stiffness: 2000.0,
    damping_ratio: 0.5,
    friction: 0.3,
    slip_speed: 1e-3,
};
const CORD: CordMaterial = CordMaterial {
    stiffness: 500.0,
    damping: 1e-3,
    density: 0.002,
};
const TANK: f64 = 0.4;

/// A tank of 20 kg in weightlessness, tumbling about an axis off its principal ones.
fn tank(spin: Vec3) -> (RigidWorld, BodyHandle) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new(),
            velocity: SpatialVector::new(Vec3::new(0.02, 0.01, 0.0), spin),
            additional_mass: Some(MassProperties {
                mass: 20.0,
                local_com: Vec3::new(0.05, 0.0, 0.02),
                inertia: Mat3::from_diagonal(Vec3::new(1.2, 2.5, 2.4)),
            }),
            ..Default::default()
        })
        .unwrap();
    (world, body)
}

fn obstacle(body: BodyHandle) -> CordObstacle {
    CordObstacle {
        body,
        capsules: vec![(Vec3::NEG_X * 0.5, Vec3::X * 0.5, TANK)],
    }
}

fn body_momentum(world: &RigidWorld, body: BodyHandle) -> SpatialVector {
    let mass = world.scene.body_mass_properties(body).unwrap();
    let velocity = world.scene.body_velocity(body).unwrap();
    let turn = Mat3::from_quat(world.scene.body_pose(body).unwrap().rotation);
    let push = velocity.linear * mass.mass;
    let spin = turn * mass.inertia * turn.transpose() * velocity.angular;
    let arm = world.scene.body_world_com(body).unwrap();
    SpatialVector::new(push, spin + arm.cross(push))
}

#[test]
fn a_net_thrown_on_a_tumbling_tank_keeps_the_total_momentum() {
    let (mut world, body) = tank(Vec3::new(0.3, 0.2, -0.4));
    let mut net = CordNet::new(CONTACT);
    net.obstacles.push(obstacle(body));
    const N: usize = 13;
    for i in 0..N * N {
        let (x, y) = ((i % N) as f64, (i / N) as f64);
        let at = Vec3::new(0.15 * x - 0.9, 0.15 * y - 0.9, 0.7);
        let corner = i.is_multiple_of(N - 1) && (i / N).is_multiple_of(N - 1);
        let mass = if corner { 0.1 } else { 0.0 };
        net.add_node(at, Vec3::NEG_Z, mass, 0.01, corner).unwrap();
    }
    for i in 0..N * N {
        if i % N + 1 < N {
            net.add_cord(i, i + 1, 0.15, CORD).unwrap();
        }
        if i + N < N * N {
            net.add_cord(i, i + N, 0.15, CORD).unwrap();
        }
    }
    let total = |net: &CordNet, world: &RigidWorld| {
        let (a, b) = (net.momentum(), body_momentum(world, body));
        SpatialVector::new(a.linear + b.linear, a.angular + b.angular)
    };
    let start = total(&net, &world);
    let own = body_momentum(&world, body);
    let mut taken: f64 = 0.0;
    for step in 0..2000 {
        net.step(&mut world, 1e-3, 10).unwrap();
        world.step(1e-3).unwrap();
        let now = total(&net, &world);
        let (p, l) = (now.linear - start.linear, now.angular - start.angular);
        assert!(
            p.length() <= 1e-11 && l.length() <= 1e-11,
            "step {step}: {p:?} {l:?}"
        );
        taken = taken.max((body_momentum(&world, body).linear - own.linear).length());
    }
    assert!(
        taken > 0.3 * net.mass(),
        "the tank took only {taken} kg m/s"
    );
}

#[test]
fn two_masses_circle_at_the_stretch_that_carries_them() {
    let (mut world, _) = tank(Vec3::ZERO);
    let mut net = CordNet::new(CONTACT);
    let (mass, rate, rest) = (0.5, 4.0, 1.0);
    // Half the span times mass and rate squared equals the pull.
    let weightless = CordMaterial {
        density: 0.0,
        ..CORD
    };
    let turning = 0.5 * mass * rate * rate;
    let span = rest * CORD.stiffness / (CORD.stiffness - turning * rest);
    for side in [-0.5, 0.5] {
        let at = Vec3::new(side * span, 5.0, 0.0);
        let along = Vec3::Z * (side * span * rate);
        net.add_node(at, along, mass, 0.0, false).unwrap();
    }
    net.add_cord(0, 1, rest, weightless).unwrap();
    for _ in 0..3000 {
        net.step(&mut world, 1e-3, 10).unwrap();
        let length = net.points()[0].distance(net.points()[1]);
        assert!((length - span).abs() < 2e-4 * span, "{length} for {span}");
        let pull = net.pull(0);
        assert!((pull - turning * span).abs() < 0.02 * turning, "{pull}");
    }
}

#[test]
fn a_slack_cord_does_not_push() {
    let (mut world, _) = tank(Vec3::ZERO);
    let mut net = CordNet::new(CONTACT);
    for x in [0.0, 0.4] {
        let at = Vec3::new(x, 5.0, 0.0);
        net.add_node(at, Vec3::X * (0.2 - x), 0.1, 0.0, false)
            .unwrap();
    }
    net.add_cord(0, 1, 1.0, CORD).unwrap();
    net.step(&mut world, 0.1, 100).unwrap();
    assert_eq!(net.velocities()[0], Vec3::X * 0.2);
    assert_eq!(net.pull(0), 0.0);
}

#[test]
fn a_glancing_node_loses_the_coulomb_share_of_its_speed() {
    let (mut world, body) = tank(Vec3::ZERO);
    let still = SpatialVector::ZERO;
    world.scene.set_body_velocity(body, still).unwrap();
    let mut net = CordNet::new(CONTACT);
    net.obstacles.push(obstacle(body));
    let start = Vec3::new(0.8, -0.5, 0.0);
    net.add_node(Vec3::Y * (TANK + 0.02), start, 1e-3, 0.01, false)
        .unwrap();
    for _ in 0..60 {
        net.step(&mut world, 1e-3, 20).unwrap();
        world.step(1e-3).unwrap();
    }
    let after = net.velocities()[0];
    let (slowed, thrown) = (start.x - after.x, after.y - start.y);
    assert!(after.y > 0.0, "still falling: {after:?}");
    let share = slowed / thrown;
    assert!((share - CONTACT.friction).abs() < 0.003, "{share}");
}

#[test]
fn a_solid_node_is_stopped_by_another_node() {
    let (mut world, _) = tank(Vec3::ZERO);
    let mut net = CordNet::new(CONTACT);
    net.add_node(Vec3::new(0.0, 5.0, 0.0), Vec3::X, 0.1, 0.03, true)
        .unwrap();
    net.add_node(Vec3::new(0.1, 5.0, 0.0), Vec3::ZERO, 0.1, 0.03, false)
        .unwrap();
    for _ in 0..200 {
        net.step(&mut world, 1e-3, 20).unwrap();
        assert!(net.points()[1].x > net.points()[0].x);
    }
    assert!(net.velocities()[1].x > 0.5, "{:?}", net.velocities());
}

/// Two masses on a taut undamped cord of stiffness k swing at sqrt(2 k / m), and the scheme is
/// stable for steps up to 2 over that rate.
#[test]
fn too_few_substeps_are_refused_with_the_number_needed() {
    let (mut world, _) = tank(Vec3::ZERO);
    let (mass, rest, dt) = (0.01, 0.5, 0.01);
    let material = CordMaterial {
        stiffness: 1000.0,
        damping: 0.0,
        density: 0.0,
    };
    let stiffness = material.stiffness / rest;
    let mut net = CordNet::new(CONTACT);
    let ends = [Vec3::X * 5.0, Vec3::X * 5.6]
        .map(|at| net.add_node(at, Vec3::ZERO, mass, 0.0, false).unwrap());
    net.add_cord(ends[0], ends[1], rest, material).unwrap();
    let needed = (dt * (2.0 * stiffness / mass).sqrt() / 2.0).ceil() as usize;
    assert_eq!(net.substeps_for(dt), needed);
    let error = net.step(&mut world, dt, needed - 1).unwrap_err();
    assert!(
        error.to_string().contains(&format!("at least {needed} ")),
        "{error}"
    );
    net.step(&mut world, dt, needed).unwrap();

    // Damping lowers the limit: h²k/m + 2hc/m <= 4 for the pair.
    let lossy = CordMaterial {
        damping: 2.5,
        ..material
    };
    net.add_cord(ends[0], ends[1], rest, lossy).unwrap();
    let (k, c) = (4.0 * stiffness / mass, 2.0 * lossy.damping / rest / mass);
    let sum = |substeps: usize| {
        let h = dt / substeps as f64;
        h * h * k + 2.0 * h * c
    };
    let needed = net.substeps_for(dt);
    assert!(sum(needed) <= 4.0 && sum(needed - 1) > 4.0, "{needed}");
}

/// Neighbours in a long taut chain that swing against each other have the highest rate the limit
/// allows for, 2 sqrt(k / m).
#[test]
fn a_taut_chain_stays_stable_with_the_fewest_substeps() {
    let (mut world, _) = tank(Vec3::ZERO);
    let (count, spacing, offset, dt) = (24, 1.05, 1e-3, 0.01);
    let material = CordMaterial {
        stiffness: 2000.0,
        damping: 0.0,
        density: 0.0,
    };
    let mut net = CordNet::new(CONTACT);
    let place = |i: usize| Vec3::new(5.0 + spacing * i as f64, 0.0, 0.0);
    for i in 0..count {
        let end = i == 0 || i + 1 == count;
        let (mass, shift) = match (end, i % 2) {
            (true, _) => (1e6, 0.0),
            (_, 0) => (0.01, offset),
            _ => (0.01, -offset),
        };
        net.add_node(place(i) + Vec3::X * shift, Vec3::ZERO, mass, 0.0, false)
            .unwrap();
        if i > 0 {
            net.add_cord(i - 1, i, 1.0, material).unwrap();
        }
    }
    let substeps = net.substeps_for(dt);
    assert_eq!(substeps, 5);
    for _ in 0..200 {
        net.step(&mut world, dt, substeps).unwrap();
        for (i, point) in net.points().iter().enumerate() {
            let away = (*point - place(i)).length();
            assert!(away < 6.0 * offset, "node {i} is {away} m off its place");
        }
    }
}

/// A weight that reaches over the next node of its own cord does not push it away.
#[test]
fn a_solid_node_leaves_its_tied_neighbour_alone() {
    let (mut world, _) = tank(Vec3::ZERO);
    let mut net = CordNet::new(CONTACT);
    let weight = net
        .add_node(Vec3::X * 5.0, Vec3::ZERO, 0.1, 0.05, true)
        .unwrap();
    let near = Vec3::X * 5.02;
    let tied = net.add_node(near, Vec3::ZERO, 0.01, 0.01, false).unwrap();
    let free = net
        .add_node(Vec3::X * 4.98, Vec3::ZERO, 0.01, 0.01, false)
        .unwrap();
    net.add_cord(tied, weight, 0.5, CORD).unwrap();
    let count = net.substeps_for(1e-3);
    net.step(&mut world, 1e-3, count).unwrap();
    assert_eq!(net.velocities()[tied], Vec3::ZERO);
    assert!(net.velocities()[free].x < 0.0);
}
