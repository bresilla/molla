//! MuJoCo's fluid models on bodies of a rigid world.

use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle};
use molla_sim::{BodyParams, EllipsoidFluid, FluidMedium, MassProperties, ShapeFluid};
use molla_solvers::devices::{AIR_DENSITY, FluidShape, FluidSpec};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{ellipsoid_fluid, inertia_box_fluid};
use molla_wind::{Wind, WindSpec};
use std::f64::consts::PI;

fn world(mass: Real, inertia: Vec3, pose: Transform) -> (RigidWorld, BodyHandle) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::NEG_Y * 9.81).unwrap();
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap();
    (world, body)
}

#[test]
fn a_ball_in_a_thick_fluid_sinks_at_stokes_speed() {
    let (mass, viscosity) = (0.01, 1.5);
    // The box with the inertia of a solid ball of 2 cm radius.
    let inertia = 0.4 * mass * 0.02 * 0.02;
    let side = (6.0 * inertia / mass as Real).sqrt();
    let (mut world, body) = world(mass, Vec3::splat(inertia), Transform::IDENTITY);
    let spec = FluidSpec {
        body,
        shape: FluidShape::InertiaBox,
        density: 0.0,
        viscosity,
    };
    world.devices.fluids.insert(&world.scene, spec).unwrap();
    world.devices.aero.set_wind(Vec3::X * 0.02).unwrap();
    for _ in 0..1000 {
        world.step(1e-3).unwrap();
    }
    let v = world.scene.body_velocity(body).unwrap().linear;
    let terminal = mass * 9.81 / (3.0 * PI * side * viscosity);
    assert!((v.y / -terminal - 1.0).abs() < 1e-3, "{v} for {terminal}");
    assert!(
        (v.x / 0.02 - 1.0).abs() < 1e-3,
        "{v} is not carried by the fluid"
    );
}

#[test]
fn both_models_take_the_wind_at_the_body() {
    let wind = Wind::new(WindSpec::new(Vec3::X * 8.0, Vec3::Y)).unwrap();
    let turned = Quat::from_rotation_z(0.4) * Quat::from_rotation_x(-0.7);
    let place = Vec3::new(12.0, 4.0, -7.0);
    let inertia = Vec3::new(2e12, 3e12, 4e12);
    let leaf = EllipsoidFluid {
        interaction: 1.0,
        blunt_drag: 0.5,
        slender_drag: 0.25,
        angular_drag: 1.5,
        kutta_lift: 1.0,
        magnus_lift: 1.0,
    };
    let shape = ShapeFluid::new(leaf, Vec3::new(0.3, 0.02, 0.2));
    let inset = Transform::new(Vec3::new(0.5, -0.2, 0.1), Quat::from_rotation_y(0.9));
    for shape in [FluidShape::InertiaBox, FluidShape::Ellipsoid(inset, shape)] {
        let pose = Transform::new(place, turned);
        let (mut world, body) = world(1e12, inertia, pose);
        world.scene.set_gravity(Vec3::ZERO).unwrap();
        let motion = SpatialVector::new(Vec3::new(0.5, -1.0, 2.0), Vec3::new(0.2, 0.1, -0.3));
        world.scene.set_body_velocity(body, motion).unwrap();
        world.devices.aero.set_wind(wind.clone()).unwrap();
        let spec = FluidSpec {
            body,
            shape,
            density: AIR_DENSITY,
            viscosity: 1.8e-5,
        };
        let fluid = world.devices.fluids.insert(&world.scene, spec).unwrap();
        world.step(1e-9).unwrap();
        let medium = |point| FluidMedium {
            density: AIR_DENSITY,
            viscosity: 1.8e-5,
            wind: wind.at(point, 0.0),
        };
        let expected = match shape {
            FluidShape::InertiaBox => inertia_box_fluid(
                1e12,
                Mat3::from_diagonal(inertia),
                turned,
                motion.linear,
                motion.angular,
                &medium(place),
            ),
            FluidShape::Ellipsoid(inset, shape) => {
                let at = pose.compose(&inset);
                let speed = motion.linear + motion.angular.cross(at.position - place);
                let medium = medium(at.position);
                ellipsoid_fluid(&shape, at.rotation, speed, motion.angular, &medium)
            }
        };
        let found = world.devices.fluids.reading(fluid).unwrap();
        assert!(
            (found.force - expected.linear).length() < 1e-6 * expected.linear.length()
                && (found.torque - expected.angular).length() < 1e-6 * expected.angular.length(),
            "{found:?} for {expected:?}"
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a GPU"]
fn a_world_on_the_card_feels_the_fluid_as_well() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    let run = |on_card: bool| {
        let pose = Transform::from_translation(Vec3::Y * 5.0);
        let (scene, body) = world(0.5, Vec3::splat(2e-3), pose);
        let mut world = if on_card {
            RigidWorld::from_scene_gpu(scene.scene, engine.clone()).unwrap()
        } else {
            scene
        };
        world.devices.aero.set_wind(Vec3::X * 6.0).unwrap();
        let spec = FluidSpec {
            body,
            shape: FluidShape::InertiaBox,
            density: AIR_DENSITY,
            viscosity: 1.8e-5,
        };
        world.devices.fluids.insert(&world.scene, spec).unwrap();
        for _ in 0..200 {
            world.step(5e-3).unwrap();
        }
        world.scene.body_velocity(body).unwrap().linear
    };
    let (host, card) = (run(false), run(true));
    assert!(host.x > 0.1, "{host}");
    assert!(
        (host - card).length() < 1e-3 * host.length(),
        "{card} for {host}"
    );
}
