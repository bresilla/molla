use crate::rigid_world::RigidWorld;
use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry};
use molla_sim::{BodyParams, ColliderMass, MassProperties};

#[test]
fn the_points_of_a_sliding_box_pressed_down_start_no_impact() {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(-Vec3::Y * 9.81).unwrap();
    world.solver.substeps = 1;
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(40.0, 0.5, 40.0),
    });
    ground.pose = Transform::from_translation(-Vec3::Y * 0.5);
    ground.friction = 0.3;
    ground.restitution = 0.5;
    world.scene.insert_collider(ground).unwrap();
    let half = Vec3::new(0.3, 0.1, 0.3);
    let block = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(Vec3::Y * half.y)),
            additional_mass: Some(MassProperties {
                mass: 10.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * 0.33,
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.parent = Some(block);
    desc.mass = ColliderMass::Mass(0.0);
    desc.friction = 0.3;
    desc.restitution = 0.5;
    world.scene.insert_collider(desc).unwrap();
    for _ in 0..360 {
        world.step(1.0 / 720.0).unwrap();
    }
    world
        .scene
        .set_body_velocity(block, SpatialVector::new(Vec3::X * 5.0, Vec3::ZERO))
        .unwrap();
    let push = SpatialVector::new(-Vec3::Y * 3e3, Vec3::ZERO);
    let mut pressed = false;
    for step in 0..144 {
        if step == 20 {
            world.scene.add_body_wrench(block, push).unwrap();
        }
        if step == 21 {
            world.scene.add_body_wrench(block, push * -1.0).unwrap();
        }
        pressed |= world.scene.body_velocity(block).unwrap().linear.y < -0.2;
        world.step(1.0 / 720.0).unwrap();
        let cache = world.impact_cache();
        assert!(
            !cache.samples.is_empty(),
            "the block left the ground at {step}"
        );
        assert!(
            cache.samples.iter().all(|s| !s.new),
            "a point the block slides on started an impact at {step}"
        );
    }
    assert!(pressed);
}
