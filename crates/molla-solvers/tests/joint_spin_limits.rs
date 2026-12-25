//! Ball and D6 angular limits under spins up to a half turn of the Cayley step, under Euler
//! and implicit gyroscopic Euler.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, JointDesc, RigidScene};
use molla_sim::{BodyParams, Contacts, JointType, MassProperties, Model, ModelBuilder};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, ImplicitStats, Integrator, Solver};

const DT: f64 = 0.01;
const INF: f64 = f64::INFINITY;

/// Angular limit sets and whether they lock an axis.
const LIMITS: [([f64; 3], [f64; 3], bool); 7] = [
    ([-0.5; 3], [0.5; 3], false),
    ([-INF, -0.5, -0.5], [INF, 0.5, 0.5], false),
    ([-0.2, -1.0, 0.3], [1.2, 0.1, 0.9], false),
    ([-INF, -INF, -0.3], [INF, INF, 0.3], false),
    ([-0.4, -INF, -INF], [INF, INF, INF], false),
    ([0., -0.5, -0.5], [0., 0.5, 0.5], true),
    ([-1., 0., -1.], [1., 0., 1.], true),
];

fn axes() -> [Vec3; 6] {
    [
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        Vec3::ONE.normalize(),
        Vec3::new(1., -2., 0.5).normalize(),
        Vec3::new(0.3, 0.1, -1.).normalize(),
    ]
}

/// Spin rates whose Cayley step rotates from 0 to a half turn less 1e-6,
/// then the rates that first exposed the divergence.
fn speeds(samples: usize) -> Vec<f64> {
    (1..=samples)
        .map(|i| {
            let step = i as f64 / samples as f64 * (std::f64::consts::PI - 1e-6);
            2. / DT * (0.5 * step).tan()
        })
        .chain([2000., 2500., 3000.])
        .collect()
}

/// Largest bound violation of `q` over both equivalent XYZ charts.
fn violation(q: Quat, lower: [f64; 3], upper: [f64; 3]) -> f64 {
    let (pi, tau) = (std::f64::consts::PI, std::f64::consts::TAU);
    let (x, y, z) = q.to_euler(glam::EulerRot::XYZ);
    [[x, y, z], [x + pi, pi - y, z + pi]]
        .into_iter()
        .map(|angles| {
            (0..3)
                .map(|k| {
                    let centre = match (lower[k].is_finite(), upper[k].is_finite()) {
                        (true, true) => 0.5 * (lower[k] + upper[k]),
                        (true, false) => lower[k] + pi,
                        (false, true) => upper[k] - pi,
                        (false, false) => return 0.,
                    };
                    let angle = angles[k] + tau * ((centre - angles[k]) / tau).round();
                    (lower[k] - angle).max(angle - upper[k]).max(0.)
                })
                .fold(0., f64::max)
        })
        .fold(INF, f64::min)
}

fn model(d6: bool, lower: [f64; 3], upper: [f64; 3]) -> Model {
    let mut builder = ModelBuilder::new();
    builder.set_world_gravity(WorldId(0), Vec3::ZERO);
    builder.begin_articulation();
    let body = builder.add_body(
        BodyParams::new()
            .with_mass(1.)
            .with_inertia(Mat3::from_diagonal(Vec3::new(1., 1.3, 0.7))),
    );
    if d6 {
        let joint = builder
            .add_joint_d6(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
            .unwrap();
        builder
            .set_joint_limits(
                joint,
                &[0., 0., 0., lower[0], lower[1], lower[2]],
                &[0., 0., 0., upper[0], upper[1], upper[2]],
            )
            .unwrap();
    } else {
        let joint = builder
            .add_joint_ball(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
            .unwrap();
        builder.set_joint_limits(joint, &lower, &upper).unwrap();
    }
    builder.build().unwrap()
}

/// One Featherstone step of every limit set, axis and speed under `integrator`,
/// asserting finite results and held limits; returns the implicit counters.
fn featherstone_sweep(integrator: Integrator) -> ImplicitStats {
    let mut total = ImplicitStats::default();
    for d6 in [false, true] {
        let angular = if d6 { 3 } else { 0 };
        for (lower, upper, locked) in LIMITS {
            let model = model(d6, lower, upper);
            for axis in axes() {
                for speed in speeds(48) {
                    let mut initial = model.state().unwrap();
                    initial.joint_qd.host_mut().unwrap()[angular..angular + 3]
                        .copy_from_slice(&(axis * speed).to_array());
                    molla_sim::eval_fk(&model, &mut initial).unwrap();
                    let mut next = model.state().unwrap();
                    let case = format!(
                        "{integrator:?} d6={d6} lower={lower:?} axis={axis:?} speed={speed:e}"
                    );
                    let mut solver = FeatherstoneSolver::new_cpu().with_integrator(integrator);
                    solver
                        .step(
                            &model,
                            &initial,
                            &model.control(),
                            &Contacts::with_capacity(0),
                            DT,
                            &mut next,
                        )
                        .unwrap_or_else(|error| panic!("{case}: {error}"));
                    let stats = solver.implicit_stats();
                    total.solves += stats.solves;
                    total.skips += stats.skips;
                    total.halvings += stats.halvings;
                    total.fallbacks += stats.fallbacks;
                    let q = next.joint_q.host().unwrap();
                    let qd = next.joint_qd.host().unwrap();
                    assert!(q.iter().chain(qd).all(|v| v.is_finite()), "{case}");
                    let rotation = Quat::from_slice(&q[angular..angular + 4]);
                    if !locked {
                        let violation = violation(rotation, lower, upper);
                        assert!(violation <= 1e-9, "{case}: violation {violation:e}");
                    }
                    // Fast principal-axis spins into a symmetric box slow down, never reverse.
                    if lower == [-0.5; 3] && axis.abs().max_element() == 1. && speed >= 2000. {
                        let along = Vec3::from_slice(&qd[angular..angular + 3]).dot(axis);
                        assert!(
                            (0. ..=speed * (1. + 1e-12)).contains(&along),
                            "{case}: rate along the spin {along:e}"
                        );
                    }
                }
            }
        }
    }
    total
}

#[test]
fn featherstone_spins_up_to_a_half_turn_per_step_keep_angular_limits() {
    featherstone_sweep(Integrator::Euler);
}

#[test]
fn implicit_gyroscopic_spins_up_to_a_half_turn_per_step_keep_angular_limits() {
    let stats = featherstone_sweep(Integrator::ImplicitGyroscopic);
    assert!(stats.solves > 0, "{stats:?}");
}

#[test]
fn common_solve_spins_up_to_a_half_turn_per_step_keep_angular_limits() {
    let two_sided = |&(lower, upper, locked): &([f64; 3], [f64; 3], bool)| {
        !locked && (0..3).all(|k| lower[k].is_finite() == upper[k].is_finite())
    };
    for (lower, upper, _) in LIMITS.into_iter().filter(two_sided) {
        for axis in axes() {
            for speed in speeds(12) {
                let mut scene = RigidScene::new().unwrap();
                scene.set_gravity(Vec3::ZERO).unwrap();
                let body = scene
                    .insert_body(BodyDesc {
                        params: BodyParams::new(),
                        additional_mass: Some(MassProperties {
                            mass: 1.,
                            local_com: Vec3::ZERO,
                            inertia: Mat3::from_diagonal(Vec3::new(1., 1.3, 0.7)),
                        }),
                        ..Default::default()
                    })
                    .unwrap();
                let mut collider = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
                collider.parent = Some(body);
                scene.insert_collider(collider).unwrap();
                let joint = scene
                    .insert_joint(JointDesc {
                        parent: None,
                        child: body,
                        kind: JointType::Ball,
                        axis: Vec3::X,
                        frame_parent: Transform::IDENTITY,
                        frame_child: Transform::IDENTITY,
                    })
                    .unwrap();
                for (k, axis) in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ]
                    .into_iter()
                    .enumerate()
                {
                    let bounds = lower[k].is_finite().then_some([lower[k], upper[k]]);
                    scene.set_joint_limits(joint, axis, bounds).unwrap();
                }
                scene
                    .set_body_velocity(body, SpatialVector::new(axis * speed, Vec3::ZERO))
                    .unwrap();
                let case = format!("lower={lower:?} axis={axis:?} speed={speed:e}");
                let mut world = RigidWorld::from_scene(scene).unwrap();
                world.solver.substeps = 1;
                world
                    .step(DT)
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                let pose = world.scene.body_pose(body).unwrap();
                let velocity = world.scene.body_velocity(body).unwrap();
                assert!(
                    pose.rotation.is_finite() && velocity.angular.is_finite(),
                    "{case}"
                );
                let violation = violation(pose.rotation, lower, upper);
                assert!(violation <= 1e-9, "{case}: violation {violation:e}");
            }
        }
    }
}
