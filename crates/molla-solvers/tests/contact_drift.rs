//! Contact rows on bodies whose contact points speed up at held joint rates.

use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::Integrator;
use molla_solvers::rigid_world::RigidWorld;

const LENGTH: f64 = 0.5;
const RATE: f64 = 40.0;
const STIFFNESS: f64 = 1e-3;
const DAMPING: f64 = 1e-2;

/// Difference between the normal velocity the contact row worked with and the exact velocity of
/// the contact point after one step (m/s), for a rod on a hinge that turns at a constant rate and
/// whose tip is in a soft floor, `angle` off the vertical.
fn row_error(tip: ColliderGeometry, reach: f64, angle: f64, step: f64) -> f64 {
    let mut world = RigidWorld::new().unwrap();
    world.solver.substeps = 1;
    world.solver.contact_impacts = false;
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let turn = Quat::from_rotation_z(angle);
    let down = turn * Vec3::NEG_Y;
    let depth = 1e-6;
    let height = LENGTH * angle.cos() + reach - depth;
    let pivot = Vec3::Y * height;
    let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.5, 5.0),
    });
    floor.pose.position = Vec3::Y * -0.5;
    floor.friction = 0.0;
    floor.contact_material.stiffness = STIFFNESS;
    floor.contact_material.damping = DAMPING;
    world.scene.insert_collider(floor).unwrap();
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::new(pivot + down * LENGTH, turn)),
            additional_mass: Some(MassProperties {
                mass: 1e3,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(1e2)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut shape = ColliderDesc::new(tip);
    shape.parent = Some(body);
    shape.friction = 0.0;
    shape.contact_material.stiffness = STIFFNESS;
    shape.contact_material.damping = DAMPING;
    world.scene.insert_collider(shape).unwrap();
    world
        .scene
        .insert_joint(JointDesc {
            parent: None,
            child: body,
            kind: JointType::Revolute,
            frame_parent: Transform::new(pivot, Quat::IDENTITY),
            frame_child: Transform::from_translation(Vec3::Y * LENGTH),
            axis: Vec3::Z,
        })
        .unwrap();
    let spin = Vec3::NEG_Z * RATE;
    world
        .scene
        .set_body_velocity(body, SpatialVector::new(spin.cross(down * LENGTH), spin))
        .unwrap();
    world.step(step).unwrap();
    let forces = world.solver.contact_forces();
    let contact = forces.iter().find(|c| c.normal_force > 0.0).unwrap();
    let gain = STIFFNESS * step + DAMPING;
    let seen = (STIFFNESS * contact.penetration - contact.normal_force) / gain;
    let after = angle - RATE * step;
    seen + LENGTH * RATE * after.sin()
}

#[test]
fn row_velocity_is_second_order_in_the_step() {
    for (name, geometry, reach) in [("ball", ColliderGeometry::Ball { radius: 0.05 }, 0.05)] {
        let steps = [1e-3, 5e-4, 2.5e-4, 1.25e-4];
        let errors = steps.map(|h| row_error(geometry.clone(), reach, 0.5, h).abs());
        println!("{name}: row velocity off by {errors:?} m/s");
        for pair in errors.windows(2) {
            let order = (pair[0] / pair[1]).log2();
            println!("{name}: order {order:.3}");
            assert!(order > 1.9, "{name}: order {order:.3}");
        }
    }
}

/// Two rods on parallel hinges, the first turning at 40 rad/s and the second at 100 rad/s, with
/// a ball at the middle of the second. Returns the world, the second rod and the ball's height.
fn two_rods() -> (RigidWorld, BodyHandle, f64) {
    let mut world = RigidWorld::new().unwrap();
    world.solver.contact_impacts = false;
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let mut top = Vec3::Y * 2.0;
    let mut speed = Vec3::ZERO;
    let mut parent = None;
    for (angle, rate) in [(0.5, -RATE), (-0.3, 100.0)] {
        let turn = Quat::from_rotation_z(angle);
        let half = turn * Vec3::NEG_Y * (0.5 * LENGTH);
        let spin = Vec3::Z * rate;
        let body = world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_pose(Transform::new(top + half, turn)),
                additional_mass: Some(MassProperties {
                    mass: 1e3,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(Vec3::splat(20.0)),
                }),
                ..Default::default()
            })
            .unwrap();
        let held = parent.map_or(top, |_| Vec3::NEG_Y * (0.5 * LENGTH));
        world
            .scene
            .insert_joint(JointDesc {
                parent,
                child: body,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(held),
                frame_child: Transform::from_translation(Vec3::Y * (0.5 * LENGTH)),
                axis: Vec3::Z,
            })
            .unwrap();
        let velocity = SpatialVector::new(speed + spin.cross(half), spin);
        world.scene.set_body_velocity(body, velocity).unwrap();
        top += half * 2.0;
        speed += spin.cross(half * 2.0);
        parent = Some(body);
    }
    let last = parent.unwrap();
    let height = world.scene.body_pose(last).unwrap().position.y;
    (world, last, height)
}

/// A refined substep hands the contact row the velocity its flight ends with.
#[test]
fn row_velocity_stays_second_order_in_refined_substeps() {
    let steps = [5e-4, 2.5e-4, 1.25e-4, 6.25e-5];
    let errors = steps.map(|h| {
        let (mut free, last, _) = two_rods();
        free.solver.integrator = Integrator::Rk4;
        free.solver.substeps = 64;
        free.step(h).unwrap();
        let exact = free.scene.body_velocity(last).unwrap().linear.y;

        let (mut world, last, height) = two_rods();
        world.solver.substeps = 1;
        let radius = 0.05;
        let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(5.0, 0.5, 5.0),
        });
        floor.pose.position = Vec3::Y * (height - radius + 1e-6 - 0.5);
        let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius });
        ball.parent = Some(last);
        for mut collider in [floor, ball] {
            collider.friction = 0.0;
            collider.contact_material.stiffness = STIFFNESS;
            collider.contact_material.damping = DAMPING;
            world.scene.insert_collider(collider).unwrap();
        }
        world.step(h).unwrap();
        let stats = world.solver.refine_stats();
        assert_eq!((stats.refined, stats.exhausted), (1, 0), "{stats:?}");
        let forces = world.solver.contact_forces();
        let contact = forces.iter().find(|c| c.normal_force > 0.0).unwrap();
        let gain = STIFFNESS * h + DAMPING;
        ((STIFFNESS * contact.penetration - contact.normal_force) / gain - exact).abs()
    });
    println!("refined: row velocity off by {errors:?} m/s");
    for pair in errors.windows(2) {
        let order = (pair[0] / pair[1]).log2();
        println!("refined: order {order:.3}");
        assert!(order > 1.9, "order {order:.3}");
    }
}

/// Largest speed over the last second of three on a level floor, for a body that starts at rest
/// on it (m/s), and its change of height over that second (m).
fn resting(geometry: ColliderGeometry, turn: Quat, lift: f64) -> (f64, f64) {
    let mut world = RigidWorld::new().unwrap();
    add_floor(&mut world, 0.0, 10.0);
    let body = add_body(&mut world, geometry, Transform::new(Vec3::Y * lift, turn));
    let (mut fastest, mut settled) = (0.0_f64, 0.0);
    for step in 0..720 {
        world.step(1.0 / 240.0).unwrap();
        let velocity = world.scene.body_velocity(body).unwrap();
        if step == 480 {
            settled = world.scene.body_pose(body).unwrap().position.y;
        }
        if step >= 480 {
            fastest = fastest
                .max(velocity.linear.length())
                .max(velocity.angular.length() * lift);
        }
    }
    let height = world.scene.body_pose(body).unwrap().position.y;
    (fastest, height - settled)
}

/// Kinetic energy gained in one second by a round body rolling on a level floor, as a share of
/// what it starts with.
fn rolling_gain(geometry: ColliderGeometry, radius: f64) -> f64 {
    let mut world = RigidWorld::new().unwrap();
    add_floor(&mut world, 0.0, 20.0);
    let turn = Quat::from_rotation_arc(Vec3::Y, Vec3::Z);
    let body = add_body(&mut world, geometry, Transform::new(Vec3::Y * radius, turn));
    let rolling = SpatialVector::new(Vec3::X * 3.0, Vec3::NEG_Z * (3.0 / radius));
    world.scene.set_body_velocity(body, rolling).unwrap();
    let energy = |world: &RigidWorld| {
        let v = world.scene.body_velocity(body).unwrap();
        0.5 * v.linear.length_squared() + 0.5 * INERTIA * v.angular.length_squared()
    };
    let start = energy(&world);
    for _ in 0..240 {
        world.step(1.0 / 240.0).unwrap();
    }
    energy(&world) / start - 1.0
}

const INERTIA: f64 = 1e-3;

fn add_floor(world: &mut RigidWorld, top: f64, half: f64) {
    let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(half, 0.5, half),
    });
    floor.pose.position = Vec3::Y * (top - 0.5);
    floor.friction = 0.8;
    floor.restitution = 0.0;
    world.scene.insert_collider(floor).unwrap();
}

fn add_body(world: &mut RigidWorld, geometry: ColliderGeometry, pose: Transform) -> BodyHandle {
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(INERTIA)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut shape = ColliderDesc::new(geometry);
    shape.parent = Some(body);
    shape.friction = 0.8;
    shape.restitution = 0.0;
    world.scene.insert_collider(shape).unwrap();
    body
}

fn capsule() -> ColliderGeometry {
    ColliderGeometry::Capsule {
        half_height: 0.1,
        radius: 0.05,
    }
}

#[test]
fn resting_bodies_stay_at_rest() {
    let half_extents = Vec3::splat(0.05);
    let lying = Quat::from_rotation_arc(Vec3::Y, Vec3::Z);
    for (name, geometry, turn) in [
        (
            "ball",
            ColliderGeometry::Ball { radius: 0.05 },
            Quat::IDENTITY,
        ),
        ("capsule", capsule(), lying),
        (
            "box",
            ColliderGeometry::Cuboid { half_extents },
            Quat::IDENTITY,
        ),
    ] {
        let (speed, rise) = resting(geometry, turn, 0.05);
        println!("{name}: {speed:e} m/s, {rise:e} m");
        assert!(speed < 1e-9, "{name}: {speed:e} m/s");
        assert!(rise.abs() < 1e-9, "{name}: {rise:e} m");
    }
}

#[test]
fn rolling_bodies_gain_no_energy() {
    for (name, geometry) in [
        ("ball", ColliderGeometry::Ball { radius: 0.05 }),
        ("capsule", capsule()),
    ] {
        let gain = rolling_gain(geometry, 0.05);
        println!("{name}: energy gain {gain:e}");
        assert!(gain < 1e-9, "{name}: energy gain {gain:e}");
    }
}

/// A chain of capsules laid over the edge of a step comes to rest and stays there.
#[test]
fn chain_over_a_step_comes_to_rest() {
    let mut world = RigidWorld::new().unwrap();
    add_floor(&mut world, -0.05, 5.0);
    let mut step = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(1.0, 0.5, 1.0),
    });
    step.pose.position = Vec3::new(-1.0, -0.5, 0.0);
    step.friction = 0.8;
    step.restitution = 0.0;
    world.scene.insert_collider(step).unwrap();
    let lying = Quat::from_rotation_arc(Vec3::Y, Vec3::X);
    let mut links: Vec<BodyHandle> = Vec::new();
    for k in 0..6 {
        let at = Vec3::new(-0.55 + 0.24 * k as f64, 0.05, 0.0);
        let geometry = ColliderGeometry::Capsule {
            half_height: 0.1,
            radius: 0.04,
        };
        let link = add_body(&mut world, geometry, Transform::new(at, lying));
        if let Some(&last) = links.last() {
            world
                .scene
                .insert_joint(JointDesc {
                    parent: Some(last),
                    child: link,
                    kind: JointType::Ball,
                    frame_parent: Transform::from_translation(Vec3::Y * 0.12),
                    frame_child: Transform::from_translation(Vec3::Y * -0.12),
                    axis: Vec3::Z,
                })
                .unwrap();
        }
        links.push(link);
    }
    let energy = |world: &RigidWorld| -> f64 {
        links
            .iter()
            .map(|&link| {
                let v = world.scene.body_velocity(link).unwrap();
                0.5 * v.linear.length_squared() + 0.5 * INERTIA * v.angular.length_squared()
            })
            .sum()
    };
    let mut last = 0.0_f64;
    for step in 0..240 * 6 {
        world.step(1.0 / 240.0).unwrap();
        if step >= 240 * 5 {
            last = last.max(energy(&world));
        }
    }
    println!("chain over a step: {last:e} J in the sixth second");
    assert!(last < 5e-5, "{last:e} J");
}

/// A rod spins upright on the end of a rod that lies on the floor, and a light third rod turns
/// about the other end at `rate`, down on the floor if negative. After one step: the strike of
/// the third rod (Ns), the upward speed of the lying one (m/s) and the energy gained (J).
fn strike_beside_a_lying_rod(rate: f64) -> [f64; 3] {
    let mut world = RigidWorld::new().unwrap();
    world.solver.substeps = 1;
    add_floor(&mut world, 0.0, 5.0);
    let (height, half) = (0.04 - 1e-6, 0.12);
    let lying = Quat::from_rotation_arc(Vec3::Y, Vec3::X);
    let hinge = Vec3::new(-half, height, 0.0);
    let rods = [
        (hinge + Vec3::Y * half, Quat::IDENTITY, 1.0, 80.0),
        (Vec3::Y * height, lying, 1.0, 0.0),
        (Vec3::new(2.0 * half, height, 0.0), lying, 1e-3, rate),
    ];
    let mut links: Vec<BodyHandle> = Vec::new();
    for (centre, turn, mass, rate) in rods {
        let link = world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_pose(Transform::new(centre, turn)),
                additional_mass: Some(MassProperties {
                    mass,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(Vec3::splat(INERTIA * mass)),
                }),
                ..Default::default()
            })
            .unwrap();
        if let Some(&last) = links.last() {
            let anchor = hinge + Vec3::X * (2.0 * half * (links.len() - 1) as f64);
            let frame = |body| {
                let pose = world.scene.body_pose(body).unwrap().inverse();
                pose.compose(&Transform::from_translation(anchor))
            };
            let joint = JointDesc {
                parent: Some(last),
                child: link,
                kind: JointType::Ball,
                frame_parent: frame(last),
                frame_child: frame(link),
                axis: Vec3::Z,
            };
            world.scene.insert_joint(joint).unwrap();
        }
        if rate <= 0.0 {
            let mut shape = ColliderDesc::new(ColliderGeometry::Capsule {
                half_height: 0.06,
                radius: 0.04,
            });
            shape.parent = Some(link);
            shape.friction = 0.0;
            shape.restitution = 0.0;
            world.scene.insert_collider(shape).unwrap();
        }
        links.push(link);
    }
    for (&link, (_, _, _, rate)) in links.iter().zip(rods) {
        let spin = Vec3::Z * rate;
        let arm = [Vec3::X, Vec3::Y][usize::from(rate > 0.0)] * half;
        let velocity = SpatialVector::new(spin.cross(arm), spin);
        world.scene.set_body_velocity(link, velocity).unwrap();
    }
    let energy = |world: &RigidWorld| -> f64 {
        let energies = links.iter().zip(rods).map(|(&link, (_, _, mass, _))| {
            let v = world.scene.body_velocity(link).unwrap();
            let height = world.scene.body_pose(link).unwrap().position.y;
            let turning = 0.5 * INERTIA * v.angular.length_squared();
            mass * (0.5 * v.linear.length_squared() + turning + 9.81 * height)
        });
        energies.sum()
    };
    let start = energy(&world);
    world.step(1.0 / 1920.0).unwrap();
    let struck = world.scene.body_index(links[2]);
    let forces = world.solver.contact_forces().iter();
    let strike: f64 = forces
        .filter(|c| c.bodies.contains(&struck))
        .map(|c| c.normal_impulse)
        .sum();
    let speed = world.scene.body_velocity(links[1]).unwrap().linear.y;
    let gain = energy(&world) - start;
    [strike, speed, gain]
}

/// A strike elsewhere on a chain adds no energy and does not throw up its resting links.
#[test]
fn strike_leaves_a_lying_rod_alone() {
    let [_, still, _] = strike_beside_a_lying_rod(0.0);
    let [strike, speed, gain] = strike_beside_a_lying_rod(-20.0);
    println!("strike {strike:e} Ns, lying rod at {speed:e} m/s, {still:e} without, {gain:e} J");
    assert!(strike > 1e-3, "{strike} Ns");
    assert!((speed - still).abs() < 0.05, "{speed} and {still} m/s");
    assert!(gain < 1e-3, "{gain} J");
}
