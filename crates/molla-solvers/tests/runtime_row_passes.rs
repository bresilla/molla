//! Proximal passes of the exact rows in a resting box pyramid.

use molla_math::{Mat3, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc, ColliderGeometry};
use molla_sim::{ContactMaterial, MassProperties};
use molla_solvers::rigid_world::RigidWorld;

const HALF: f64 = 0.15;
const PITCH: f64 = 0.31;
const ROWS: usize = 10;
const DENSITY: f64 = 500.0;
const FRICTION: f64 = 0.6;
const DT: f64 = 1.0 / 240.0;
const NEWTON_PER_PASS: f64 = 8.0;
/// Largest residual of a step whose solves did not stall.
const TOLERANCE: f64 = 1e-10;
/// Largest residual of a step with a stalled solve.
const STALL: f64 = 1e-7;

fn wood(desc: &mut ColliderDesc) {
    desc.friction = FRICTION;
    desc.restitution = 0.0;
    desc.contact_material = ContactMaterial {
        stiffness: 1e6,
        damping: 1e3,
        ..ContactMaterial::default()
    };
}

fn pyramid() -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    let ground = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            params: molla_sim::BodyParams::new()
                .with_pose(Transform::from_translation(Vec3::new(0.0, -0.5, 0.0))),
            ..Default::default()
        })
        .unwrap();
    let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(60.0, 0.5, 60.0),
    });
    floor.parent = Some(ground);
    wood(&mut floor);
    world.scene.insert_collider(floor).unwrap();
    let half = Vec3::splat(HALF);
    let mass = DENSITY * (2.0 * HALF).powi(3);
    let inertia = Vec3::splat(mass * (2.0 * HALF).powi(2) / 6.0);
    for row in 0..ROWS {
        let count = ROWS - row;
        for i in 0..count {
            let x = (i as f64 - (count - 1) as f64 * 0.5) * PITCH;
            let at = Vec3::new(x, HALF + row as f64 * 2.0 * HALF, 0.0);
            let body = world
                .scene
                .insert_body(BodyDesc {
                    params: molla_sim::BodyParams::new().with_pose(Transform::from_translation(at)),
                    additional_mass: Some(MassProperties {
                        mass,
                        local_com: Vec3::ZERO,
                        inertia: Mat3::from_diagonal(inertia),
                    }),
                    ..Default::default()
                })
                .unwrap();
            let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
            desc.parent = Some(body);
            wood(&mut desc);
            world.scene.insert_collider(desc).unwrap();
        }
    }
    world
}

#[test]
fn resting_pyramid_rows_converge_by_residual_within_three_passes() {
    let mut world = pyramid();
    let (mut solves, mut passes, mut stalled) = (0, 0, 0);
    let mut newton = 0;
    for step in 0..120 {
        world.step(DT).unwrap();
        let stats = world.row_stats();
        let bound = if stats.stalled == 0 { TOLERANCE } else { STALL };
        assert!(stats.converged(), "step {step}: {stats:?}");
        assert!(stats.residual <= bound, "step {step}: {stats:?}");
        solves += stats.solves;
        passes += stats.passes;
        newton += stats.newton_iterations;
        stalled += stats.stalled;
    }
    let mean = passes as f64 / solves as f64;
    let iterations = newton as f64 / passes as f64;
    eprintln!(
        "solves {solves} passes {passes} mean {mean} newton per pass {iterations} stalled {stalled}"
    );
    assert!(
        iterations <= NEWTON_PER_PASS,
        "newton iterations per pass {iterations}"
    );
    assert!(solves > 0);
    assert!(1000 * stalled <= solves, "stalled {stalled} of {solves}");
    assert!(mean <= 3.0, "mean passes {mean}");
}
