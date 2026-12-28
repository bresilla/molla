//! A dry pea, two half balls held by one springy joint, pressed between
//! plates across its split plane until it comes apart.

use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::{JointBreakLimits, JointSoftness};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry, JointDesc, JointHandle,
};
use molla_sim::{ContactMaterial, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use std::f64::consts::{PI, TAU};

/// Single pea seeds at 13 % moisture between parallel plates, loaded across
/// the split plane, Agronomy 2021, 11, 189: middle of the cultivars' breaking
/// force (326 to 346 N) and work to it (58.0 to 59.4 mJ), and the mean seed's
/// mass, thickness and squeeze over its thickness at breaking.
const FORCE: f64 = 336.0;
const WORK: f64 = 58.7e-3;
const MASS: f64 = 216e-6;
const THICKNESS: f64 = 5.85e-3;
const SQUEEZE: f64 = 0.0593;
/// Plate speed of those tests (m/s).
const PLATE_SPEED: f64 = 0.17e-3;
/// Radius of the ball as wide as the mean of the seed's 7.08, 6.46 and 5.85 mm.
const RADIUS: f64 = 3.23e-3;

/// How far a linear spring closes until it holds `FORCE` having taken `WORK`.
fn closing() -> f64 {
    2.0 * WORK / FORCE
}

/// Contact of a dry seed on steel, some thousand times as stiff as the joint: the measured
/// squeeze is all in the joint.
fn hard() -> ContactMaterial {
    ContactMaterial {
        stiffness: 1e9,
        ..Default::default()
    }
}

/// The half ball over the plane `y = 0`, its pole cut flat.
fn half_ball(side: f64) -> Vec<Vec3> {
    let (rings, around) = (6, 16);
    (0..rings)
        .flat_map(|k| {
            let polar = 0.5 * PI * (1.0 - k as f64 / rings as f64);
            (0..around).map(move |i| {
                let a = TAU * i as f64 / around as f64;
                Vec3::new(
                    polar.sin() * a.cos(),
                    side * polar.cos(),
                    polar.sin() * a.sin(),
                ) * RADIUS
            })
        })
        .collect()
}

struct Press {
    world: RigidWorld,
    plate: BodyHandle,
    joint: JointHandle,
}

fn press(speed: f64) -> Press {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.set_reaction_readout(true).unwrap();
    world.solver.substeps = 1;
    let gap = closing();
    let half = 0.5 * MASS;
    let inertia = Mat3::IDENTITY * (0.4 * half * RADIUS * RADIUS);
    let mut halves = Vec::new();
    for side in [-1.0, 1.0] {
        let points = half_ball(side);
        let seat = Transform::from_translation(Vec3::Y * (0.5 * side * gap));
        let body = world
            .scene
            .insert_body(BodyDesc {
                additional_mass: Some(MassProperties {
                    mass: half,
                    local_com: Vec3::Y * (0.375 * side * RADIUS),
                    inertia,
                }),
                ..Default::default()
            })
            .unwrap();
        world.scene.set_body_pose(body, seat).unwrap();
        let mut shape = ColliderDesc::new(ColliderGeometry::ConvexHull(points));
        shape.parent = Some(body);
        shape.contact_material = hard();
        world.scene.insert_collider(shape).unwrap();
        halves.push(body);
    }
    let frame = |side: f64| Transform::from_translation(Vec3::Y * (-0.5 * side * gap));
    let reduced = 0.5 * half;
    let stiffness = FORCE / gap;
    let joint = world
        .scene
        .insert_loop_joint(
            JointDesc {
                parent: Some(halves[0]),
                child: halves[1],
                kind: JointType::Fixed,
                axis: Vec3::Y,
                frame_parent: frame(-1.0),
                frame_child: frame(1.0),
            },
            JointSoftness {
                natural_frequency: (stiffness / reduced).sqrt() / TAU,
                damping_ratio: 0.0,
            },
        )
        .unwrap();
    world
        .scene
        .set_joint_break_limits(
            joint,
            JointBreakLimits {
                force: Some(FORCE),
                torque: None,
            },
        )
        .unwrap();
    let pole = RADIUS * (PI / 12.0).cos() + 0.5 * gap;
    let slab = ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.01, 0.002, 0.01),
    };
    let mut floor = ColliderDesc::new(slab.clone());
    floor.contact_material = hard();
    floor.pose = Transform::from_translation(Vec3::Y * (-pole - 0.002));
    world.scene.insert_collider(floor).unwrap();
    let plate = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Kinematic,
            ..Default::default()
        })
        .unwrap();
    world
        .scene
        .set_body_pose(plate, Transform::from_translation(Vec3::Y * (pole + 0.002)))
        .unwrap();
    world
        .scene
        .set_body_velocity(plate, SpatialVector::new(Vec3::Y * -speed, Vec3::ZERO))
        .unwrap();
    let mut head = ColliderDesc::new(slab);
    head.parent = Some(plate);
    head.contact_material = hard();
    world.scene.insert_collider(head).unwrap();
    Press {
        world,
        plate,
        joint,
    }
}

/// The largest force on the plate, the work it does and its way until the
/// joint breaks, or until it went twice as far as that should take.
fn squeeze(speed: f64, dt: f64) -> (f64, f64, f64, bool) {
    let mut p = press(speed);
    let top = p.world.scene.body_pose(p.plate).unwrap().position.y;
    let (mut most, mut work) = (0.0_f64, 0.0);
    let total = (2.0 * closing() / (speed * dt)).ceil() as usize;
    for _ in 0..total {
        if p.world.scene.joint_broken(p.joint).unwrap() {
            break;
        }
        p.world.step(dt).unwrap();
        let force: f64 = p
            .world
            .contact_pairs()
            .iter()
            .filter(|pair| pair.bodies.contains(&Some(p.plate)))
            .flat_map(|pair| &pair.points)
            .map(|c| c.normal_impulse / dt)
            .sum();
        let pose = p.world.scene.body_pose(p.plate).unwrap();
        let next = Transform::from_translation(pose.position - Vec3::Y * (speed * dt));
        p.world.scene.set_body_pose(p.plate, next).unwrap();
        most = most.max(force);
        work += force * speed * dt;
    }
    let way = top - p.world.scene.body_pose(p.plate).unwrap().position.y;
    let broke = p.world.scene.joint_broken(p.joint).unwrap();
    (most, work, way, broke)
}

#[test]
fn a_pea_splits_at_the_measured_force_and_work() {
    assert!(
        (closing() / (SQUEEZE * THICKNESS) - 1.0).abs() < 0.05,
        "the measured force and work close a spring by {} mm, the measured squeeze is {} mm",
        closing() * 1e3,
        SQUEEZE * THICKNESS * 1e3
    );
    for (speed, steps) in [
        (PLATE_SPEED, [1.0 / 480.0, 1.0 / 960.0]),
        (0.1, [1e-4, 5e-5]),
    ] {
        for dt in steps {
            let (force, work, way, broke) = squeeze(speed, dt);
            println!(
                "plate at {speed} m/s, step {dt:.2e} s: {force:.1} N, {:.2} mJ, closed {:.3} mm, split {broke}",
                work * 1e3,
                way * 1e3
            );
            assert!(broke, "the pea did not split");
            assert!((force / FORCE - 1.0).abs() < 0.05, "split at {force} N");
            assert!((work / WORK - 1.0).abs() < 0.05, "took {work} J");
        }
    }
}
