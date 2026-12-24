//! Quadratic air drag on `RigidWorld` bodies, with the reaction deposited into the air.

use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry};
use molla_solvers::airflow::{AirConfig, AirForces, AirState, Grid};
use molla_solvers::coupling::{self, AirDrag};
use molla_solvers::rigid_world::RigidWorld;

const RHO: f64 = 1.225;
const CD: f64 = 0.47;

fn body(
    world: &mut RigidWorld,
    pose: Transform,
    mass: f64,
    geometry: ColliderGeometry,
) -> BodyHandle {
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: molla_sim::BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(mass * 0.01)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    world.scene.insert_collider(desc).unwrap();
    body
}

fn air(wind: Vec3) -> AirState {
    let grid = Grid::new([16, 16, 16], 0.25, Vec3::new(-2.0, 0.0, -2.0)).unwrap();
    let mut config = AirConfig::new(grid);
    config.ambient = wind;
    AirState::new(config).unwrap()
}

#[test]
fn falling_ball_follows_the_quadratic_drag_terminal_velocity_curve() {
    let mut world = RigidWorld::new().unwrap();
    let (mass, radius) = (0.01, 0.05);
    let ball = body(
        &mut world,
        Transform::from_translation(Vec3::new(0.0, 3.0, 0.0)),
        mass,
        ColliderGeometry::Ball { radius },
    );
    let drag = AirDrag {
        bodies: vec![ball],
        coefficient: CD,
    };
    let air = air(Vec3::ZERO);
    let g = -world.scene.gravity().y;
    let terminal = (2.0 * mass * g / (RHO * CD * std::f64::consts::PI * radius * radius)).sqrt();
    let dt = 1.0 / 240.0;
    let mut worst: f64 = 0.0;
    for step in 1..=480 {
        let points = drag.sample_points(&world).unwrap();
        let wind: Vec<Vec3> = points
            .iter()
            .map(|p| air.velocity_at(*p).unwrap())
            .collect();
        drag.step(&mut world, &wind, RHO, dt, None).unwrap();
        let t = step as f64 * dt;
        let expected = -terminal * (g * t / terminal).tanh();
        let v = coupling::body_state(&world, ball)
            .unwrap()
            .linear_velocity
            .y;
        worst = worst.max((v - expected).abs() / terminal);
    }
    println!(
        "terminal velocity {terminal:.3} m/s; worst error {:.3}% of it",
        worst * 100.0
    );
    assert!(
        worst < 0.01,
        "speed strays {:.2}% of the terminal velocity",
        worst * 100.0
    );
}

#[test]
fn box_in_a_wind_turns_broadside_drag_into_matching_air_reactions() {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let half = Vec3::new(0.2, 0.05, 0.1);
    let pose = Transform::new(Vec3::new(0.3, 1.5, -0.2), Quat::from_rotation_y(0.4));
    let block = body(
        &mut world,
        pose,
        2.0,
        ColliderGeometry::Cuboid { half_extents: half },
    );
    let drag = AirDrag {
        bodies: vec![block],
        coefficient: 1.05,
    };
    let air = air(Vec3::new(6.0, 0.0, 0.0));
    let dt = 1.0 / 240.0;
    let points = drag.sample_points(&world).unwrap();
    let wind: Vec<Vec3> = points
        .iter()
        .map(|p| air.velocity_at(*p).unwrap())
        .collect();
    let mut reactions = AirForces::new(air.config().grid);
    let loads = drag
        .step(&mut world, &wind, RHO, dt, Some(&mut reactions))
        .unwrap();
    let pushed: Vec3 = loads.iter().map(|l| l.force).sum();
    let across = Quat::from_rotation_y(0.4).inverse() * Vec3::X;
    let area = 4.0 * (across.x.abs() * half.y * half.z + across.z.abs() * half.x * half.y);
    let explicit = 0.5 * RHO * 1.05 * area * 36.0;
    let expected = explicit / (1.0 + dt * explicit / 6.0 / 2.0);
    let (air_force, air_torque) = reactions.wrench(points[0]);
    println!(
        "wind: drag {:.6} N vs {expected:.6} N (explicit {explicit:.6} N), air reaction {:.6} N",
        pushed.x, -air_force.x
    );
    assert!(
        (pushed.x / expected - 1.0).abs() < 1e-9,
        "drag {pushed:?} vs {expected}"
    );
    assert!(pushed.y.abs() + pushed.z.abs() < 1e-9 * expected);
    assert!(
        (air_force + pushed).length() < 1e-9 * expected,
        "air got {air_force:?}"
    );
    assert!(
        air_torque.length() < 1e-9 * expected,
        "air got a torque {air_torque:?}"
    );
    let v = coupling::body_state(&world, block).unwrap().linear_velocity;
    assert!(
        (v.x - pushed.x * dt / 2.0).abs() < 1e-6 * v.x.abs().max(1e-9),
        "the block moved at {v:?}"
    );
}

/// Farthest point of `geometry` along `e`, in the collider frame.
fn support(geometry: &ColliderGeometry, e: Vec3) -> Vec3 {
    let disc = |r: f64| {
        let flat = Vec3::new(e.x, 0.0, e.z);
        if flat.length() > 0.0 {
            flat.normalize() * r
        } else {
            Vec3::ZERO
        }
    };
    let up = |h: f64| Vec3::Y * h * e.y.signum();
    match *geometry {
        ColliderGeometry::Ball { radius } => e * radius,
        ColliderGeometry::Cuboid { half_extents: h } => {
            Vec3::new(h.x * e.x.signum(), h.y * e.y.signum(), h.z * e.z.signum())
        }
        ColliderGeometry::Capsule {
            half_height,
            radius,
        } => up(half_height) + e * radius,
        ColliderGeometry::Cylinder {
            half_height,
            radius,
        } => up(half_height) + disc(radius),
        ColliderGeometry::Ellipsoid { half_axes: h } => {
            let stretched = e * h * h;
            stretched / (e * h).length()
        }
        ColliderGeometry::Cone {
            half_height,
            radius,
        } => {
            let apex = Vec3::Y * half_height;
            let rim = disc(radius) - Vec3::Y * half_height;
            if apex.dot(e) >= rim.dot(e) { apex } else { rim }
        }
        _ => unreachable!(),
    }
}

/// Area of the shadow of a convex `geometry` along `n`, from its support polygon.
fn shadow_area(geometry: &ColliderGeometry, n: Vec3) -> f64 {
    let u = n.any_orthonormal_vector();
    let v = n.cross(u);
    let count = 20000;
    let ring: Vec<(f64, f64)> = (0..count)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / count as f64;
            let p = support(geometry, u * a.cos() + v * a.sin());
            (p.dot(u), p.dot(v))
        })
        .collect();
    0.5 * (0..count)
        .map(|k| {
            let (a, b) = (ring[k], ring[(k + 1) % count]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum::<f64>()
        .abs()
}

#[test]
fn projected_area_matches_the_shadow_of_every_supported_shape() {
    let shapes = [
        ColliderGeometry::Ball { radius: 0.3 },
        ColliderGeometry::Cuboid {
            half_extents: Vec3::new(0.4, 0.1, 0.25),
        },
        ColliderGeometry::Capsule {
            half_height: 0.5,
            radius: 0.2,
        },
        ColliderGeometry::Cylinder {
            half_height: 0.35,
            radius: 0.15,
        },
        ColliderGeometry::Ellipsoid {
            half_axes: Vec3::new(0.5, 0.2, 0.3),
        },
        ColliderGeometry::Cone {
            half_height: 0.4,
            radius: 0.25,
        },
        ColliderGeometry::Cone {
            half_height: 0.05,
            radius: 0.5,
        },
    ];
    let directions = [
        Vec3::X,
        Vec3::Y,
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(1.0, 2.0, 0.5).normalize(),
        Vec3::new(-0.3, 0.2, 1.0).normalize(),
        Vec3::new(0.7, -0.1, -0.7).normalize(),
    ];
    let mut worst: f64 = 0.0;
    for shape in &shapes {
        for &n in &directions {
            let exact = coupling::projected_area(shape, n).unwrap();
            let shadow = shadow_area(shape, n);
            let error = (exact / shadow - 1.0).abs();
            assert!(
                error < 1e-4,
                "{shape:?} along {n:?}: {exact} vs shadow {shadow}"
            );
            worst = worst.max(error);
        }
    }
    println!("projected areas: worst relative error {worst:.2e} against the support shadow");
}
