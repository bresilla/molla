//! World momentum of a free-floating two-body articulation and of an off-axis tumbling free
//! body under each integrator.

use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc, RigidScene,
};
use molla_sim::{BodyParams, ColliderMass, JointType, MassProperties};
use molla_solvers::Integrator;
use molla_solvers::rigid_world::RigidWorld;

const DT: f64 = 0.01;
const STEPS: usize = 300;
const STOP: f64 = 0.4;

/// The hinge turns freely, or stops at ±[`STOP`]; a massless collider on the
/// root sends the stops through the deferred correction.
#[derive(Clone, Copy, Debug)]
enum Hinge {
    Free,
    Limited { collider: bool },
}

/// A free root and a link on a Z hinge whose COM sits off the hinge, spinning
/// at `spin` with the hinge turning at `rate`, under `gravity`.
fn floating(gravity: Vec3, spin: Vec3, rate: f64, hinge: Hinge) -> (RigidWorld, [BodyHandle; 2]) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(gravity).unwrap();
    let root = scene
        .insert_body(BodyDesc {
            params: BodyParams::new(),
            additional_mass: Some(MassProperties {
                mass: 2.,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::new(0.3, 0.4, 0.5)),
            }),
            ..Default::default()
        })
        .unwrap();
    let link = scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(Vec3::new(0.2, 0., 0.)),
            additional_mass: Some(MassProperties {
                mass: 1.,
                local_com: Vec3::new(0.5, 0., 0.),
                inertia: Mat3::from_diagonal(Vec3::new(0.05, 0.08, 0.1)),
            }),
            ..Default::default()
        })
        .unwrap();
    let joint = scene
        .insert_joint(JointDesc {
            parent: Some(root),
            child: link,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(Vec3::new(0.2, 0., 0.)),
            frame_child: Transform::IDENTITY,
            axis: Vec3::Z,
        })
        .unwrap();
    if let Hinge::Limited { collider } = hinge {
        scene
            .set_joint_limits(joint, JointAxis::AngX, Some([-STOP, STOP]))
            .unwrap();
        if collider {
            let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.05 });
            ball.parent = Some(root);
            ball.mass = ColliderMass::Mass(0.);
            scene.insert_collider(ball).unwrap();
        }
    }
    let mut rates = vec![0.; 7];
    rates[3..6].copy_from_slice(&spin.to_array());
    rates[6] = rate;
    scene
        .set_generalized_velocities_with_wake(&rates, true)
        .unwrap();
    (RigidWorld::from_scene(scene).unwrap(), [root, link])
}

/// A free body with central moments (0.01, 0.02, 0.025) at (0, 1, 0), moving at
/// (0.3, 0, -0.2) and spinning at `speed` about (3, 5, 8), off its principal axes.
fn tumble(speed: f64) -> (RigidWorld, [BodyHandle; 1]) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let body = scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(Vec3::new(0., 1., 0.)),
            velocity: SpatialVector::new(
                Vec3::new(0.3, 0., -0.2),
                Vec3::new(3., 5., 8.).normalize() * speed,
            ),
            additional_mass: Some(MassProperties {
                mass: 1.,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::new(0.01, 0.02, 0.025)),
            }),
            ..Default::default()
        })
        .unwrap();
    (RigidWorld::from_scene(scene).unwrap(), [body])
}

/// Asserts that the implicit solve ran in `world`, not only skipped.
fn assert_solved(world: &RigidWorld, integrator: Integrator, case: &str) {
    let stats = world.solver.implicit_stats();
    if integrator == Integrator::ImplicitGyroscopic {
        assert!(stats.solves > 0, "{case}: {stats:?}");
    }
}

/// World linear momentum, angular momentum about the origin, and kinetic energy.
fn momentum<const N: usize>(world: &RigidWorld, bodies: [BodyHandle; N]) -> (Vec3, Vec3, f64) {
    let (mut linear, mut angular, mut energy) = (Vec3::ZERO, Vec3::ZERO, 0.);
    for body in bodies {
        let mass = world.scene.body_mass_properties(body).unwrap();
        let pose = world.scene.body_pose(body).unwrap();
        let velocity = world.scene.body_velocity(body).unwrap();
        let rotation = Mat3::from_quat(pose.rotation);
        let inertia = rotation * mass.inertia * rotation.transpose();
        let com = pose.transform_point(mass.local_com);
        linear += velocity.linear * mass.mass;
        angular += inertia * velocity.angular + com.cross(velocity.linear * mass.mass);
        energy += 0.5 * mass.mass * velocity.linear.length_squared()
            + 0.5 * velocity.angular.dot(inertia * velocity.angular);
    }
    (linear, angular, energy)
}

/// World centre of mass of the bodies.
fn center(world: &RigidWorld, bodies: [BodyHandle; 2]) -> Vec3 {
    let (mut weighted, mut total) = (Vec3::ZERO, 0.);
    for body in bodies {
        let mass = world.scene.body_mass_properties(body).unwrap();
        let pose = world.scene.body_pose(body).unwrap();
        weighted += pose.transform_point(mass.local_com) * mass.mass;
        total += mass.mass;
    }
    weighted / total
}

#[test]
fn free_flight_keeps_world_momentum_under_every_integrator() {
    for integrator in Integrator::ALL {
        for substeps in [1, 4] {
            for spin in [Vec3::ZERO, Vec3::new(0.5, 0.3, 0.)] {
                let (mut world, bodies) = floating(Vec3::ZERO, spin, 6., Hinge::Free);
                world.solver.integrator = integrator;
                world.solver.substeps = substeps;
                let (p0, l0, e0) = momentum(&world, bodies);
                for step in 0..STEPS {
                    world.step(DT).unwrap();
                    let (p, l, e) = momentum(&world, bodies);
                    let case = format!("{integrator:?}/{substeps} spin={spin:?} step={step}");
                    assert!(
                        (p - p0).length() <= 1e-12 * p0.length(),
                        "{case}: {p:?} vs {p0:?}"
                    );
                    assert!(
                        (l - l0).length() <= 1e-12 * l0.length(),
                        "{case}: {l:?} vs {l0:?}"
                    );
                    // RK4 energy stays within 1e-4 of its start.
                    if integrator == Integrator::Rk4 {
                        assert!((e - e0).abs() <= 1e-4 * e0, "{case}: {e} vs {e0}");
                    }
                }
                assert_solved(&world, integrator, &format!("{substeps} spin={spin:?}"));
            }
        }
    }
}

#[test]
fn off_axis_tumble_keeps_world_momentum_under_every_integrator() {
    for integrator in Integrator::ALL {
        for substeps in [1, 4] {
            let (mut world, body) = tumble(30.);
            world.solver.integrator = integrator;
            world.solver.substeps = substeps;
            let (p0, l0, e0) = momentum(&world, body);
            let mut energy = e0;
            for step in 0..STEPS {
                world.step(DT).unwrap();
                let (p, l, e) = momentum(&world, body);
                let case = format!("{integrator:?}/{substeps} step={step}");
                assert!(
                    (p - p0).length() <= 1e-12 * p0.length(),
                    "{case}: {p:?} vs {p0:?}"
                );
                assert!(
                    (l - l0).length() <= 1e-12 * l0.length(),
                    "{case}: {l:?} vs {l0:?}"
                );
                // The implicit step never raises the kinetic energy of the tumble.
                if integrator == Integrator::ImplicitGyroscopic {
                    assert!(e <= energy * (1. + 1e-12), "{case}: {e} after {energy}");
                    energy = e;
                }
            }
            assert_solved(&world, integrator, &format!("tumble {substeps}"));
        }
    }
}

#[test]
fn rk4_without_transport_keeps_world_momentum_to_its_truncation() {
    // Momentum and energy stay within 1e-4 of their start over 300 steps of 0.01 s at 6 rad/s.
    for substeps in [1, 4] {
        let (mut world, bodies) = floating(Vec3::ZERO, Vec3::new(0.5, 0.3, 0.), 6., Hinge::Free);
        world.solver.integrator = Integrator::Rk4;
        world.solver.substeps = substeps;
        world.solver.momentum_transport = false;
        let (p0, l0, e0) = momentum(&world, bodies);
        for step in 0..STEPS {
            world.step(DT).unwrap();
            let (p, l, e) = momentum(&world, bodies);
            let case = format!("Rk4/{substeps} step={step}");
            assert!(
                (p - p0).length() <= 1e-4 * p0.length(),
                "{case}: {p:?} vs {p0:?}"
            );
            assert!(
                (l - l0).length() <= 1e-4 * l0.length(),
                "{case}: {l:?} vs {l0:?}"
            );
            assert!((e - e0).abs() <= 1e-4 * e0, "{case}: {e} vs {e0}");
        }
    }
}

#[test]
fn gravity_changes_linear_momentum_by_its_impulse_under_every_integrator() {
    let gravity = Vec3::new(0., -9.81, 0.);
    for integrator in Integrator::ALL {
        for substeps in [1, 4] {
            let (mut world, bodies) = floating(gravity, Vec3::new(0.5, 0.3, 0.), 6., Hinge::Free);
            world.solver.integrator = integrator;
            world.solver.substeps = substeps;
            let (p0, _, _) = momentum(&world, bodies);
            let c0 = center(&world, bodies);
            for step in 1..=STEPS {
                world.step(DT).unwrap();
                let (p, _, _) = momentum(&world, bodies);
                let time = DT * step as f64;
                let expected = p0 + gravity * (3. * time);
                let case = format!("{integrator:?}/{substeps} step={step}");
                assert!(
                    (p - expected).length() <= 1e-10 * expected.length(),
                    "{case}: {p:?} vs {expected:?}"
                );
                // RK4 moves the centre of mass along the exact parabola.
                if integrator == Integrator::Rk4 {
                    let c = center(&world, bodies);
                    let parabola = c0 + p0 * (time / 3.) + gravity * (0.5 * time * time);
                    assert!(
                        (c - parabola).length() <= 1e-9,
                        "{case}: {c:?} vs {parabola:?}"
                    );
                }
            }
            assert_solved(&world, integrator, &format!("gravity {substeps}"));
        }
    }
}

#[test]
fn stops_keep_world_momentum_under_every_integrator() {
    for integrator in Integrator::ALL {
        for substeps in [1, 4] {
            for spin in [Vec3::ZERO, Vec3::new(0.5, 0.3, 0.)] {
                for collider in [false, true] {
                    let hinge = Hinge::Limited { collider };
                    let (mut world, bodies) = floating(Vec3::ZERO, spin, 6., hinge);
                    world.solver.integrator = integrator;
                    world.solver.substeps = substeps;
                    let (p0, l0, _) = momentum(&world, bodies);
                    let mut reached: f64 = 0.;
                    for step in 0..STEPS {
                        world.step(DT).unwrap();
                        let (p, l, _) = momentum(&world, bodies);
                        let angle = world.scene.state().joint_q.host().unwrap()[7];
                        let case = format!(
                            "{integrator:?}/{substeps} spin={spin:?} {hinge:?} step={step}"
                        );
                        assert!(
                            (p - p0).length() <= 1e-12 * p0.length(),
                            "{case}: {p:?} vs {p0:?}"
                        );
                        assert!(
                            (l - l0).length() <= 1e-12 * l0.length(),
                            "{case}: {l:?} vs {l0:?}"
                        );
                        assert!(angle.abs() <= STOP + 1e-12, "{case}: angle {angle}");
                        reached = reached.max(angle.abs());
                    }
                    assert!(
                        reached >= STOP - 1e-3,
                        "{integrator:?}/{substeps} spin={spin:?} {hinge:?}: peak angle {reached}"
                    );
                    assert_solved(&world, integrator, &format!("{substeps} {hinge:?}"));
                }
            }
        }
    }
}
