//! Backward-Euler normal contact rows: stacks of default-material crates rest
//! at 1/60 s without launching, for light and heavy crates alike, and hold
//! still on an incline.

use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry};
use molla_solvers::rigid_world::RigidWorld;

const HALF: Vec3 = Vec3::new(0.06, 0.03, 0.06);
const SLAB: f64 = 0.05;
const SINK: f64 = 1e-4;
const GRAVITY: f64 = 9.81;
const DT: f64 = 1.0 / 60.0;

/// `count` crates of `mass` stacked on a fixed slab tilted by `frame`, each
/// sunk `SINK` into its support.
fn stack(count: usize, mass: f64, frame: Quat) -> (RigidWorld, BodyHandle, Vec<BodyHandle>) {
    let mut world = RigidWorld::new().unwrap();
    let floor = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            ..Default::default()
        })
        .unwrap();
    let mut slab = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(1.0, SLAB, 1.0),
    });
    slab.parent = Some(floor);
    slab.pose = Transform {
        position: Vec3::ZERO,
        rotation: frame,
    };
    world.scene.insert_collider(slab).unwrap();
    let square = HALF * HALF;
    let inertia = Vec3::new(
        square.y + square.z,
        square.x + square.z,
        square.x + square.y,
    ) * (mass / 3.0);
    let mut top = SLAB;
    let crates = (0..count)
        .map(|_| {
            let at = Vec3::new(0.0, top + HALF.y - SINK, 0.0);
            top = at.y + HALF.y;
            let body = world
                .scene
                .insert_body(BodyDesc {
                    params: molla_sim::BodyParams::new().with_pose(Transform {
                        position: frame * at,
                        rotation: frame,
                    }),
                    additional_mass: Some(MassProperties {
                        mass,
                        local_com: Vec3::ZERO,
                        inertia: Mat3::from_diagonal(inertia),
                    }),
                    ..Default::default()
                })
                .unwrap();
            let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: HALF });
            desc.parent = Some(body);
            world.scene.insert_collider(desc).unwrap();
            body
        })
        .collect();
    (world, floor, crates)
}

/// Fastest upward speed of a crate relative to the crate or slab under it.
fn launch(world: &RigidWorld, crates: &[BodyHandle]) -> f64 {
    let mut below = Vec3::ZERO;
    crates
        .iter()
        .map(|&b| {
            let v = world.scene.body_velocity(b).unwrap().linear;
            let relative = (v - below).y;
            below = v;
            relative
        })
        .fold(0.0, f64::max)
}

fn fastest(world: &RigidWorld, crates: &[BodyHandle]) -> f64 {
    crates
        .iter()
        .map(|&b| {
            let v = world.scene.body_velocity(b).unwrap();
            v.linear.length().max(v.angular.length() * HALF.length())
        })
        .fold(0.0, f64::max)
}

#[test]
fn default_material_stacks_settle_at_sixty_hertz_without_launching() {
    for mass in [0.1, 1.5, 50.0] {
        for count in 1..=5 {
            let label = format!("mass={mass} count={count}");
            let (mut world, floor, crates) = stack(count, mass, Quat::IDENTITY);
            let floor = world.scene.body_index(floor).unwrap().index();
            let start: Vec<_> = crates
                .iter()
                .map(|&b| world.scene.body_pose(b).unwrap().position)
                .collect();
            world.step(DT).unwrap();
            let launch = launch(&world, &crates);
            let top = fastest(&world, &crates);
            let mut window = [top, 0.0, 0.0];
            for step in 1..180 {
                world.step(DT).unwrap();
                let w = &mut window[step / 60];
                *w = w.max(fastest(&world, &crates));
            }
            let [peak, settled, rest] = window;
            let weight = count as f64 * mass * GRAVITY;
            let readings = world.solver.contact_forces();
            let depth = readings.iter().map(|r| r.penetration).fold(0.0, f64::max);
            let floor: f64 = readings
                .iter()
                .filter(|r| r.bodies.iter().flatten().any(|b| b.index() == floor))
                .map(|r| r.normal_impulse)
                .sum::<f64>()
                / DT;
            let drift = crates
                .iter()
                .zip(&start)
                .map(|(&b, s)| {
                    ((world.scene.body_pose(b).unwrap().position - *s) * Vec3::new(1.0, 0.0, 1.0))
                        .length()
                })
                .fold(0.0, f64::max);
            eprintln!(
                "{label} launch {launch:e} top {top:e} peak {peak:e} settled {settled:e} rest {rest:e} depth {depth:e} floor {floor} weight {weight} drift {drift:e}"
            );
            assert!(launch <= 0.01, "{label}: step-0 launch {launch} m/s");
            assert!(
                settled <= 1e-3 + 0.1 * peak && rest <= 1e-3,
                "{label}: still moving at {settled} m/s after 1 s and {rest} m/s after 2 s"
            );
            assert!(
                (floor - weight).abs() <= 1e-3 * weight,
                "{label}: floor carries {floor} N of {weight} N"
            );
            assert!(
                depth <= weight / molla_sim::ContactMaterial::default().stiffness,
                "{label}: rest penetration {depth} m"
            );
            assert!(drift <= 1e-4, "{label}: lateral drift {drift} m");
        }
    }
}

#[test]
fn a_sticking_stack_on_an_incline_creeps_under_a_picometre_per_second() {
    let frame = Quat::from_rotation_z(0.2);
    let tangent = frame * Vec3::X;
    let (mut world, _, crates) = stack(3, 1.5, frame);
    let at = |world: &RigidWorld| -> Vec<f64> {
        crates
            .iter()
            .map(|&b| world.scene.body_pose(b).unwrap().position.dot(tangent))
            .collect()
    };
    for _ in 0..60 {
        world.step(DT).unwrap();
    }
    let start = at(&world);
    let seconds = 10.0;
    for _ in 0..(seconds / DT).round() as usize {
        world.step(DT).unwrap();
    }
    let creep = at(&world)
        .iter()
        .zip(&start)
        .map(|(end, start)| (end - start).abs() / seconds)
        .fold(0.0, f64::max);
    eprintln!("incline creep {creep:e} m/s");
    assert!(creep <= 1e-12, "stack creeps {creep} m/s down the incline");
}
