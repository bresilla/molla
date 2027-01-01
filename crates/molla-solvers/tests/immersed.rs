//! Wings and hulls in air and water: added mass, entry and exit, energy and the time of a step.

use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc};
use molla_sim::{
    BodyParams, EllipsoidFluid, JointTargetMode, JointType, MassProperties, ShapeFluid,
};
use molla_solvers::devices::{HullSpec, StripId, StripSpec, Water, WingLaw, plate_added_mass};
use molla_solvers::rigid_world::RigidWorld;

const GRAVITY: Real = 9.81;
const WATER: Real = 998.0;

fn water(gravity: Real) -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::NEG_Y * gravity).unwrap();
    world
        .devices
        .aero
        .set_water(Some(Water::fresh(0.0)))
        .unwrap();
    world
}

fn body(world: &mut RigidWorld, mass: Real, size: Vec3, pose: Transform) -> BodyHandle {
    let s = size * size;
    world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(
                    Vec3::new(s.y + s.z, s.z + s.x, s.x + s.y) * (mass / 12.0),
                ),
            }),
            ..Default::default()
        })
        .unwrap()
}

/// A plate of `chord` and `span` cut into four strips.
fn plate(world: &mut RigidWorld, body: BodyHandle, chord: Real, span: Real) -> Vec<StripId> {
    (0..4)
        .map(|k| {
            let spec = StripSpec {
                body,
                frame: Transform::from_translation(
                    Vec3::Z * span * ((k as Real + 0.5) / 4.0 - 0.5),
                ),
                chord,
                span: span / 4.0,
                thickness: 1e-3,
                law: WingLaw::flapping(span / chord),
            };
            let scene = &world.scene;
            world.devices.immersed.insert_strip(scene, spec).unwrap()
        })
        .collect()
}

fn hull(semi_axes: Vec3) -> ShapeFluid {
    let blunt = EllipsoidFluid {
        interaction: 1.0,
        blunt_drag: 0.5,
        slender_drag: 0.25,
        angular_drag: 1.5,
        kutta_lift: 1.0,
        magnus_lift: 1.0,
    };
    ShapeFluid::new(blunt, semi_axes)
}

fn kinetic(world: &RigidWorld, body: BodyHandle, mass: Real, size: Vec3) -> Real {
    let twist = world.scene.body_velocity(body).unwrap();
    let pose = world.scene.body_pose(body).unwrap();
    let w = pose.rotation.conjugate() * twist.angular;
    let s = size * size;
    let inertia = Vec3::new(s.y + s.z, s.z + s.x, s.x + s.y) * (mass / 12.0);
    0.5 * mass * twist.linear.length_squared() + 0.5 * (inertia * w).dot(w)
}

/// Kinetic energy of the added mass of a plate and energy of its wake.
fn added(world: &RigidWorld, body: BodyHandle, strips: &[StripId]) -> Real {
    let twist = world.scene.body_velocity(body).unwrap();
    let pose = world.scene.body_pose(body).unwrap();
    strips
        .iter()
        .map(|id| {
            let (spec, reading) = world.devices.immersed.strip(*id).unwrap();
            let [mass, turning] = plate_added_mass(spec.chord, spec.span);
            let density = world.devices.aero.medium(reading.wet)[0];
            let place = pose.compose(&spec.frame);
            let to = place.rotation.conjugate();
            let arm = place.position - pose.position;
            let v = (to * (twist.linear + twist.angular.cross(arm))).y;
            let w = (to * twist.angular).z;
            0.5 * density * (mass * v * v + turning * w * w) + reading.wake
        })
        .sum()
}

#[test]
fn a_bird_at_rest_in_still_water_stays_at_rest() {
    let mut world = water(0.0);
    let size = Vec3::new(0.1, 1e-3, 0.4);
    let id = body(
        &mut world,
        0.01,
        size,
        Transform::from_translation(Vec3::Y * -1.0),
    );
    plate(&mut world, id, 0.1, 0.4);
    let shape = hull(Vec3::new(0.1, 0.03, 0.03));
    let spec = HullSpec {
        body: id,
        pose: Transform::IDENTITY,
        shape,
        drag: Vec3::ZERO,
    };
    world
        .devices
        .immersed
        .insert_hull(&world.scene, spec)
        .unwrap();
    for _ in 0..240 {
        world.step(1.0 / 240.0).unwrap();
    }
    let v = world.scene.body_velocity(id).unwrap();
    assert!(v.linear.length() + v.angular.length() < 1e-9, "{v:?}");
}

#[test]
fn the_water_around_a_plate_adds_to_its_mass() {
    let (chord, span, mass) = (0.1, 0.4, 0.05);
    let mut world = water(GRAVITY);
    let size = Vec3::new(chord, 1e-3, span);
    let id = body(
        &mut world,
        mass,
        size,
        Transform::from_translation(Vec3::Y * -1.0),
    );
    plate(&mut world, id, chord, span);
    let dt = 1e-4;
    world.step(dt).unwrap();
    let push = (mass - WATER * chord * span * 1e-3) * GRAVITY;
    let want = -push / (mass + WATER * plate_added_mass(chord, span)[0]) * dt;
    let got = world.scene.body_velocity(id).unwrap().linear.y;
    println!("speed after one step {got:e}, F / (m + ma) {want:e}");
    assert!((got / want - 1.0).abs() < 1e-3, "{got} for {want}");
}

#[test]
fn a_plate_falls_through_the_surface_without_gaining_energy() {
    let (chord, span, mass) = (0.1, 0.4, 0.15);
    let size = Vec3::new(chord, 1e-3, span);
    for (degrees, step) in [
        (3.0, 1.0 / 240.0),
        (25.0, 1.0 / 240.0),
        (70.0, 1.0 / 240.0),
        (25.0, 1.0 / 60.0),
    ] {
        let mut world = water(GRAVITY);
        // The water turns the plate at up to 160 rad/s, which needs substeps of 1/960 s.
        world.solver.substeps = (960.0 * step as Real).round().max(8.0) as usize;
        let tilt = Quat::from_rotation_z((degrees as Real).to_radians());
        let id = body(&mut world, mass, size, Transform::new(Vec3::Y * 0.5, tilt));
        let strips = plate(&mut world, id, chord, span);
        let height = |w: &RigidWorld| w.scene.body_pose(id).unwrap().position.y;
        let lift = |w: &RigidWorld| -> Real {
            let wet: Real = strips
                .iter()
                .map(|s| w.devices.immersed.strip(*s).unwrap().1.wet)
                .sum();
            w.devices.aero.medium(wet / 4.0)[0] * chord * span * 1e-3 * GRAVITY
        };
        let start = mass * GRAVITY * 1.5;
        let (mut low, mut rise, mut buoyed) = (Real::INFINITY, 0.0 as Real, 0.0);
        let (mut low_body, mut rise_body) = (Real::INFINITY, 0.0 as Real);
        for _ in 0..(1.5 / step) as usize {
            let before = height(&world);
            world.step(step).unwrap();
            buoyed += lift(&world) * (height(&world) - before);
            let own =
                kinetic(&world, id, mass, size) + mass * GRAVITY * (height(&world) + 1.0) - buoyed;
            let all = own + added(&world, id, &strips);
            assert!(all.is_finite());
            low = low.min(all);
            rise = rise.max(all - low);
            low_body = low_body.min(own);
            rise_body = rise_body.max(own - low_body);
        }
        println!(
            "tilt {degrees:4} step {step:.4}: ends at {:.2} m, rise with water and wake {:.3} %, of the body alone {:.3} %",
            height(&world),
            100.0 * rise / start,
            100.0 * rise_body / start
        );
        assert!(rise <= 1e-3 * start && rise_body <= 1e-3 * start);
    }
}

#[test]
fn a_flap_lighter_than_its_water_swings_without_gaining_energy() {
    let (chord, span) = (0.1, 0.3);
    let heavy = WATER * plate_added_mass(chord, span)[0];
    let mass = heavy / 20.0;
    let size = Vec3::new(chord, 1e-3, span);
    for (stiffness, substeps) in [(0.5, 8), (5.0, 8), (5.0, 1)] {
        let mut world = water(0.0);
        world.solver.substeps = substeps;
        let root = Vec3::new(0.0, -1.0, 0.0);
        let id = body(
            &mut world,
            mass,
            size,
            Transform::from_translation(root + Vec3::Z * 0.5 * span),
        );
        let hinge = world
            .scene
            .insert_joint(JointDesc {
                parent: None,
                child: id,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(root),
                frame_child: Transform::from_translation(Vec3::NEG_Z * 0.5 * span),
                axis: Vec3::X,
            })
            .unwrap();
        let strips = plate(&mut world, id, chord, span);
        let spring = JointMotor {
            mode: JointTargetMode::Position,
            target_position: 0.8,
            stiffness,
            ..Default::default()
        };
        world
            .scene
            .set_joint_motor(hinge, JointAxis::AngX, spring)
            .unwrap();
        let angle = |w: &RigidWorld| {
            let i = w.scene.joint_index(hinge).unwrap().index();
            let c = w.scene.model().joint_coord_offset.host().unwrap()[i] as usize;
            w.scene.state().joint_q.host().unwrap()[c]
        };
        let start = 0.5 * stiffness * 0.8 * 0.8;
        let (mut low, mut rise) = (start, 0.0 as Real);
        let clock = std::time::Instant::now();
        for _ in 0..480 {
            world.step(1.0 / 240.0).unwrap();
            let bent = angle(&world) - 0.8;
            let energy = kinetic(&world, id, mass, size)
                + added(&world, id, &strips)
                + 0.5 * stiffness * bent * bent;
            assert!(energy.is_finite());
            low = low.min(energy);
            rise = rise.max(energy - low);
        }
        println!(
            "spring {stiffness} N m/rad, {substeps} substeps: ends at {:.3} rad, energy rise {:.4} %, {:.1} ms per s",
            angle(&world),
            100.0 * rise / start,
            500.0 * clock.elapsed().as_secs_f64()
        );
        assert!(rise <= 1e-3 * start, "{rise} J of {start} J");
    }
}

#[test]
fn a_ball_floats_at_its_draught() {
    let mut world = water(GRAVITY);
    let radius: Real = 0.05;
    let volume = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
    let mass = 0.5 * WATER * volume;
    let id = body(
        &mut world,
        mass,
        Vec3::splat(radius * 1.5),
        Transform::from_translation(Vec3::Y * 0.02),
    );
    let spec = HullSpec {
        body: id,
        pose: Transform::IDENTITY,
        shape: hull(Vec3::splat(radius)),
        drag: Vec3::ZERO,
    };
    world
        .devices
        .immersed
        .insert_hull(&world.scene, spec)
        .unwrap();
    world
        .scene
        .set_body_velocity(id, SpatialVector::ZERO)
        .unwrap();
    for _ in 0..240 * 20 {
        world.step(1.0 / 240.0).unwrap();
    }
    let y = world.scene.body_pose(id).unwrap().position.y;
    assert!(y.abs() < 2e-3, "a half dense ball floats at {y} m");
}
