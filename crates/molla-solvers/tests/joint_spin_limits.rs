//! Ball and D6 angular limits under spins up to a half turn of the Cayley step, under Euler
//! and implicit gyroscopic Euler, and under contacts that drive a link into its limits.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, DistanceLimits, JointDesc, RigidScene,
};
use molla_sim::{
    BodyParams, ColliderMass, Contacts, JointType, MassProperties, Model, ModelBuilder, State,
};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, ImplicitStats, Integrator, Solver};

const DT: f64 = 0.01;
const INF: f64 = f64::INFINITY;
/// Largest residual the row solver accepts a stalled solve at.
const STALL: f64 = 1e-7;
const INERTIA: Vec3 = Vec3::new(1., 1.3, 0.7);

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

/// Whether the identity rotation lies inside the limits.
fn starts_inside(lower: [f64; 3], upper: [f64; 3]) -> bool {
    (0..3).all(|k| !(lower[k] > 0.) && !(upper[k] < 0.))
}

/// Rate a principal spin at `speed` about a symmetrically limited axis of a
/// joint without locked axes ends on: the Cayley rate that reaches the bound
/// when the unlimited step's rotation leaves the limits in both charts,
/// otherwise the spin itself.
fn principal_rate(lower: [f64; 3], upper: [f64; 3], axis: Vec3, speed: f64) -> Option<f64> {
    let k = (0..3).find(|&k| axis[k] == 1.)?;
    if !upper[k].is_finite()
        || lower[k] != -upper[k]
        || !starts_inside(lower, upper)
        || (0..3).any(|j| lower[j] == upper[j])
    {
        return None;
    }
    let turn = 2. * (0.5 * speed * DT).atan();
    let crossed = violation(Quat::from_axis_angle(axis, turn), lower, upper) > 0.;
    Some(if crossed {
        2. / DT * (0.5 * upper[k]).tan()
    } else {
        speed
    })
}

fn model(d6: bool, lower: [f64; 3], upper: [f64; 3]) -> Model {
    let mut builder = ModelBuilder::new();
    builder.set_world_gravity(WorldId(0), Vec3::ZERO);
    builder.begin_articulation();
    let body = builder.add_body(
        BodyParams::new()
            .with_mass(1.)
            .with_inertia(Mat3::from_diagonal(INERTIA)),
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

/// One Featherstone step under `integrator`, with the solver's implicit counters.
fn step(
    model: &Model,
    initial: &State,
    integrator: Integrator,
) -> molla_core::Result<(State, ImplicitStats)> {
    let mut next = model.state().unwrap();
    let mut solver = FeatherstoneSolver::new_cpu().with_integrator(integrator);
    solver.step(
        model,
        initial,
        &model.control(),
        &Contacts::with_capacity(0),
        DT,
        &mut next,
    )?;
    Ok((next, solver.implicit_stats()))
}

/// Largest scale in `[0, 1]` of `rates` whose Cayley step from the identity
/// stays inside the limits.
fn feasible_scale(rates: Vec3, lower: [f64; 3], upper: [f64; 3]) -> f64 {
    let inside = |scale: f64| {
        let half = rates * (0.5 * scale * DT);
        violation(
            Quat::from_xyzw(half.x, half.y, half.z, 1.).normalize(),
            lower,
            upper,
        ) <= 0.
    };
    if inside(1.) {
        return 1.;
    }
    let (mut low, mut high) = (0., 1.);
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        if inside(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

/// Kinetic energy of the body with angular joint `rates` at `initial`'s pose.
fn energy(model: &Model, initial: &State, angular: usize, rates: &[f64]) -> f64 {
    let mut state = initial.clone_host().unwrap();
    state.joint_qd.host_mut().unwrap()[angular..angular + 3].copy_from_slice(rates);
    molla_sim::eval_fk(model, &mut state).unwrap();
    molla_sim::eval_body_velocities(model, &mut state).unwrap();
    let pose = state.body_q.host().unwrap()[0];
    let local = pose.rotation.conjugate() * state.body_qd.host().unwrap()[0].angular;
    0.5 * local.dot(INERTIA * local)
}

/// One Featherstone step of every limit set, axis and speed under `integrator`,
/// asserting finite results, held limits and no energy over the unlimited step;
/// returns the implicit counters.
fn featherstone_sweep(integrator: Integrator) -> ImplicitStats {
    let mut total = ImplicitStats::default();
    for d6 in [false, true] {
        let angular = if d6 { 3 } else { 0 };
        let free = model(d6, [-INF; 3], [INF; 3]);
        for (lower, upper, locked) in LIMITS {
            let model = model(d6, lower, upper);
            for axis in axes() {
                for speed in speeds(60) {
                    let mut initial = model.state().unwrap();
                    initial.joint_qd.host_mut().unwrap()[angular..angular + 3]
                        .copy_from_slice(&(axis * speed).to_array());
                    molla_sim::eval_fk(&model, &mut initial).unwrap();
                    let case = format!(
                        "{integrator:?} d6={d6} lower={lower:?} axis={axis:?} speed={speed:e}"
                    );
                    let (next, stats) = step(&model, &initial, integrator)
                        .unwrap_or_else(|error| panic!("{case}: {error}"));
                    total.solves += stats.solves;
                    total.skips += stats.skips;
                    total.halvings += stats.halvings;
                    total.fallbacks += stats.fallbacks;
                    let q = next.joint_q.host().unwrap();
                    let qd = next.joint_qd.host().unwrap();
                    assert!(q.iter().chain(qd).all(|v| v.is_finite()), "{case}");
                    let rates = &qd[angular..angular + 3];
                    if !locked {
                        let rotation = Quat::from_slice(&q[angular..angular + 4]);
                        let violation = violation(rotation, lower, upper);
                        assert!(violation <= 1e-9, "{case}: violation {violation:e}");
                    }
                    // A stop never adds kinetic energy to the unlimited step.
                    if starts_inside(lower, upper) {
                        let (unlimited, _) = step(&free, &initial, integrator).unwrap();
                        let reference = &unlimited.joint_qd.host().unwrap()[angular..angular + 3];
                        let before = energy(&model, &initial, angular, reference);
                        let after = energy(&model, &initial, angular, rates);
                        assert!(
                            after <= before * (1. + 1e-12),
                            "{case}: energy {after:e} over {before:e}"
                        );
                        // Nor lands farther from it than its largest feasible scaling.
                        if !locked {
                            let reference = Vec3::from_slice(reference);
                            let distance =
                                |v: Vec3| 0.5 * (v - reference).dot(INERTIA * (v - reference));
                            let scaled = reference * feasible_scale(reference, lower, upper);
                            let (reached, bound) =
                                (distance(Vec3::from_slice(rates)), distance(scaled));
                            assert!(
                                reached <= bound * (1. + 1e-9) + 1e-12,
                                "{case}: distance {reached:e} over the scaling's {bound:e}"
                            );
                        }
                    }
                    if let Some(expected) = principal_rate(lower, upper, axis, speed) {
                        let error = (Vec3::from_slice(rates) - axis * expected).length();
                        assert!(
                            error <= 1e-6 * expected.max(1.),
                            "{case}: rate {rates:?}, expected {expected:e}"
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

/// A unit-mass body on a world ball joint with `lower..upper` angular limits.
fn limited_scene(
    lower: [f64; 3],
    upper: [f64; 3],
    inertia: Vec3,
    com: Vec3,
) -> (RigidScene, BodyHandle) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let body = scene
        .insert_body(BodyDesc {
            params: BodyParams::new(),
            additional_mass: Some(MassProperties {
                mass: 1.,
                local_com: com,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut collider = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
    collider.parent = Some(body);
    collider.mass = ColliderMass::Mass(0.);
    collider.pose = Transform::from_translation(com);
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
        let bounds = (lower[k].is_finite() || upper[k].is_finite()).then_some([lower[k], upper[k]]);
        scene.set_joint_limits(joint, axis, bounds).unwrap();
    }
    (scene, body)
}

/// One common-solve step of a spin with `integrator`: end rotation, end rate
/// and aliased steps.
fn common_step(
    integrator: Integrator,
    lower: [f64; 3],
    upper: [f64; 3],
    spin: Vec3,
) -> (Quat, Vec3, usize) {
    let (mut scene, body) = limited_scene(lower, upper, INERTIA, Vec3::ZERO);
    scene
        .set_generalized_velocities_with_wake(&spin.to_array(), true)
        .unwrap();
    let mut world = RigidWorld::from_scene(scene).unwrap();
    world.solver.substeps = 1;
    world.solver.integrator = integrator;
    world
        .step(DT)
        .unwrap_or_else(|error| panic!("spin {spin:?}: {error}"));
    let pose = world.scene.body_pose(body).unwrap();
    let velocity = world.scene.body_velocity(body).unwrap();
    assert!(
        pose.rotation.is_finite() && velocity.angular.is_finite(),
        "spin {spin:?}"
    );
    (pose.rotation, velocity.angular, world.row_stats().aliased)
}

#[test]
fn common_solve_spins_up_to_a_half_turn_per_step_keep_angular_limits() {
    let two_sided = |&(lower, upper, locked): &([f64; 3], [f64; 3], bool)| {
        !locked && (0..3).all(|k| lower[k].is_finite() == upper[k].is_finite())
    };
    let kinetic = |rotation: Quat, rate: Vec3| {
        let local = rotation.conjugate() * rate;
        0.5 * local.dot(INERTIA * local)
    };
    // RK4 runs up to 1e3 rad/s, inside its explicit stability region.
    let integrators = [
        (Integrator::Euler, INF),
        (Integrator::SymplecticEuler, INF),
        (Integrator::Rk4, 1e3),
    ];
    for (integrator, fastest) in integrators {
        for (lower, upper, _) in LIMITS.into_iter().filter(two_sided) {
            for axis in axes() {
                for speed in speeds(12).into_iter().filter(|&speed| speed <= fastest) {
                    let case =
                        format!("{integrator:?} lower={lower:?} axis={axis:?} speed={speed:e}");
                    let (rotation, rate, _) = common_step(integrator, lower, upper, axis * speed);
                    let violation = violation(rotation, lower, upper);
                    assert!(violation <= 1e-9, "{case}: violation {violation:e}");
                    // A stop never adds kinetic energy to the unlimited step, at their end poses.
                    if starts_inside(lower, upper) {
                        let (reached, free, _) =
                            common_step(integrator, [-INF; 3], [INF; 3], axis * speed);
                        assert!(
                            kinetic(rotation, rate) <= kinetic(reached, free) * (1. + 1e-12),
                            "{case}: energy {:e} over {:e}",
                            kinetic(rotation, rate),
                            kinetic(reached, free)
                        );
                    }
                    if let Some(expected) = principal_rate(lower, upper, axis, speed) {
                        let error = (rate - axis * expected).length();
                        assert!(
                            error <= 1e-6 * expected.max(1.),
                            "{case}: rate {rate:?}, expected {expected:e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn rates_past_half_a_turn_per_step_count_as_aliased() {
    let (lower, upper, _) = LIMITS[3];
    // A z spin stopped at its limit ends well under half a turn per step.
    let (_, rate, aliased) = common_step(Integrator::Euler, lower, upper, Vec3::Z * 1000.);
    assert!(
        (rate.z - 2. / DT * 0.15f64.tan()).abs() <= 1e-6 * rate.z,
        "{rate:?}"
    );
    assert_eq!(aliased, 0);
    // Past 200 cot(0.15) rad/s the step lands in the other chart and passes the limit.
    let (_, rate, aliased) = common_step(Integrator::Euler, lower, upper, Vec3::Z * 1400.);
    assert!((rate.z - 1400.).abs() <= 1e-6 * 1400., "{rate:?}");
    assert_eq!(aliased, 1);
    // A free-axis spin past half a turn per step counts at a limited joint too.
    let (_, rate, aliased) = common_step(Integrator::Euler, lower, upper, Vec3::X * 400.);
    assert!((rate.x - 400.).abs() <= 1e-6 * 400., "{rate:?}");
    assert_eq!(aliased, 1);
    let (_, _, aliased) = common_step(Integrator::Euler, [-INF; 3], [INF; 3], Vec3::X * 400.);
    assert_eq!(aliased, 0);
}

fn kinetic(world: &RigidWorld, body: BodyHandle) -> f64 {
    let mass = world.scene.body_mass_properties(body).unwrap();
    let velocity = world.scene.body_velocity(body).unwrap();
    let rotation = Mat3::from_quat(world.scene.body_pose(body).unwrap().rotation);
    let inertia = rotation * mass.inertia * rotation.transpose();
    0.5 * mass.mass * velocity.linear.length_squared()
        + 0.5 * velocity.angular.dot(inertia * velocity.angular)
}

#[test]
fn contacts_driving_a_link_into_its_limits_keep_them_without_energy_gain() {
    let bob = Vec3::new(0., -1., 0.);
    // Explicit Euler stays at 10 m/s, short of its gyroscopic divergence.
    let integrators = [
        (Integrator::Euler, 10.),
        (Integrator::SymplecticEuler, 50.),
        (Integrator::Rk4, 50.),
    ];
    for (integrator, fastest) in integrators {
        for (lower, upper, _) in [LIMITS[0], LIMITS[1]] {
            drive_into_limits(integrator, fastest, lower, upper, bob);
        }
    }
}

/// Shots of each direction, speed up to `fastest` and mass driving a link on
/// `bob` into `lower` and `upper` under `integrator`.
fn drive_into_limits(
    integrator: Integrator,
    fastest: f64,
    lower: [f64; 3],
    upper: [f64; 3],
    bob: Vec3,
) {
    for direction in [
        Vec3::Z,
        Vec3::new(1., 0., 1.).normalize(),
        Vec3::new(0.3, 0.2, 1.).normalize(),
    ] {
        for speed in [2., 10., 50.].into_iter().filter(|&speed| speed <= fastest) {
            for heavy in [1., 100.] {
                // A 50 m/s shot crosses the gap in one 0.01 s step.
                for substeps in [1, 4].into_iter().filter(|&n| speed < 50. || n > 1) {
                    let case = format!(
                        "{integrator:?} lower={lower:?} direction={direction:?} speed={speed} heavy={heavy} substeps={substeps}"
                    );
                    let (mut scene, link) =
                        limited_scene(lower, upper, Vec3::new(0.01, 0.013, 0.007), bob);
                    let shot = scene
                        .insert_body(BodyDesc {
                            params: BodyParams::new().with_position(bob - direction * 0.25),
                            velocity: SpatialVector::new(direction * speed, Vec3::ZERO),
                            additional_mass: Some(MassProperties {
                                mass: heavy,
                                local_com: Vec3::ZERO,
                                inertia: Mat3::IDENTITY * (0.004 * heavy),
                            }),
                            ..Default::default()
                        })
                        .unwrap();
                    let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
                    ball.parent = Some(shot);
                    ball.mass = ColliderMass::Mass(0.);
                    scene.insert_collider(ball).unwrap();
                    let mut world = RigidWorld::from_scene(scene).unwrap();
                    world.solver.substeps = substeps;
                    world.solver.integrator = integrator;
                    let start = kinetic(&world, link) + kinetic(&world, shot);
                    let mut reached: f64 = 0.;
                    for _ in 0..100 {
                        world
                            .step(DT)
                            .unwrap_or_else(|error| panic!("{case}: {error}"));
                        let rotation = world.scene.body_pose(link).unwrap().rotation;
                        let violation = violation(rotation, lower, upper);
                        assert!(violation <= 1e-9, "{case}: violation {violation:e}");
                        let energy = kinetic(&world, link) + kinetic(&world, shot);
                        assert!(
                            energy <= start * (1. + 1e-12),
                            "{case}: energy {energy:e} over {start:e}"
                        );
                        let (x, y, z) = rotation.to_euler(glam::EulerRot::XYZ);
                        reached = reached.max(x.abs()).max(y.abs()).max(z.abs());
                    }
                    assert!(reached >= 0.5 - 1e-9, "{case}: largest angle {reached}");
                }
            }
        }
    }
}

/// A pendulum on a ball joint with its bob at `bob` under gravity, swinging
/// at `rates`; with `limits`, inside them and with a massless collider.
fn pendulum(
    limits: Option<([f64; 3], [f64; 3])>,
    bob: Vec3,
    rates: Vec3,
) -> (RigidWorld, BodyHandle) {
    let inertia = Vec3::new(0.01, 0.013, 0.007);
    let (mut scene, link) = match limits {
        Some((lower, upper)) => limited_scene(lower, upper, inertia, bob),
        None => {
            let mut scene = RigidScene::new().unwrap();
            let link = scene
                .insert_body(BodyDesc {
                    params: BodyParams::new(),
                    additional_mass: Some(MassProperties {
                        mass: 1.,
                        local_com: bob,
                        inertia: Mat3::from_diagonal(inertia),
                    }),
                    ..Default::default()
                })
                .unwrap();
            scene
                .insert_joint(JointDesc {
                    parent: None,
                    child: link,
                    kind: JointType::Ball,
                    axis: Vec3::X,
                    frame_parent: Transform::IDENTITY,
                    frame_child: Transform::IDENTITY,
                })
                .unwrap();
            (scene, link)
        }
    };
    scene.set_gravity(Vec3::new(0., -9.81, 0.)).unwrap();
    scene
        .set_generalized_velocities_with_wake(&rates.to_array(), true)
        .unwrap();
    (RigidWorld::from_scene(scene).unwrap(), link)
}

/// Swings that stay inside their limits keep the unlimited integrator run.
#[test]
fn swings_inside_limits_follow_the_unlimited_run() {
    let bob = Vec3::new(0., -1., 0.);
    let rates = Vec3::new(0.8, 0., 0.8);
    let (lower, upper, _) = LIMITS[0];
    for integrator in Integrator::ALL {
        for substeps in [1, 4] {
            let case = format!("{integrator:?}/{substeps}");
            let (mut limited, link) = pendulum(Some((lower, upper)), bob, rates);
            let (mut free, _) = pendulum(None, bob, rates);
            for world in [&mut limited, &mut free] {
                world.solver.integrator = integrator;
                world.solver.substeps = substeps;
            }
            let mut reached: f64 = 0.;
            for step in 0..300 {
                limited.step(DT).unwrap();
                free.step(DT).unwrap();
                let state = (limited.scene.state(), free.scene.state());
                let q = (
                    state.0.joint_q.host().unwrap(),
                    state.1.joint_q.host().unwrap(),
                );
                let qd = (
                    state.0.joint_qd.host().unwrap(),
                    state.1.joint_qd.host().unwrap(),
                );
                let gap = q.0.iter().zip(q.1).chain(qd.0.iter().zip(qd.1));
                let gap = gap.map(|(a, b)| (a - b).abs()).fold(0., f64::max);
                assert!(
                    gap <= 1e-12,
                    "{case} step={step}: limited run leaves the free one by {gap:e}"
                );
                let rotation = limited.scene.body_pose(link).unwrap().rotation;
                let (x, y, z) = rotation.to_euler(glam::EulerRot::XYZ);
                reached = reached.max(x.abs()).max(y.abs()).max(z.abs());
            }
            assert!((0.2..0.45).contains(&reached), "{case}: swing {reached}");
        }
    }
}

/// A pendulum whose bob starts 0.02 inside a wall it moves into, tied by
/// distance joints from world anchors to the bob at the given lengths.
fn stalled_impact(ties: &[(Vec3, f64)]) -> (RigidWorld, BodyHandle) {
    let bob = Vec3::new(0., -1., 0.);
    let (mut scene, link) = limited_scene([-INF; 3], [INF; 3], Vec3::new(0.01, 0.013, 0.007), bob);
    let mut wall = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.5, 2., 2.),
    });
    wall.pose = Transform::from_translation(bob + Vec3::new(0.58, 0., 0.));
    wall.friction = 0.;
    wall.restitution = 0.;
    scene.insert_collider(wall).unwrap();
    for &(anchor, length) in ties {
        let tie = scene
            .insert_joint(JointDesc {
                parent: None,
                child: link,
                kind: JointType::Distance,
                axis: Vec3::X,
                frame_parent: Transform::from_translation(anchor),
                frame_child: Transform::from_translation(bob),
            })
            .unwrap();
        scene
            .set_distance_limits(
                tie,
                DistanceLimits {
                    min: Some(length),
                    max: Some(length),
                },
            )
            .unwrap();
    }
    scene.set_gravity(Vec3::new(0., -9.81, 0.)).unwrap();
    scene
        .set_generalized_velocities_with_wake(&[0.3, 0.2, 2.], true)
        .unwrap();
    (RigidWorld::from_scene(scene).unwrap(), link)
}

/// An impact whose response does not converge leaves its articulation to the
/// resting rows: their solve converges, the ties it can meet hold, the bob
/// goes no deeper into the wall and gains no energy, and the stall is counted.
#[test]
fn stalled_impacts_fall_back_to_the_resting_rows() {
    let bob = Vec3::new(0., -1., 0.);
    let normal = (bob - Vec3::X, 1.);
    let tilted = bob - Vec3::X + Vec3::Z * 0.01;
    // A pivot tie no motion can lengthen stalls the velocity response; a tie
    // nearly parallel to the one along the wall normal stalls the position one.
    let cases = [
        ("velocity", [(Vec3::ZERO, 1.2), normal], 1..2),
        (
            "position",
            [normal, (tilted, (bob - tilted).length())],
            0..2,
        ),
    ];
    for (name, ties, held) in cases {
        for integrator in Integrator::ALL {
            for substeps in [1, 4] {
                let case = format!("{name}/{integrator:?}/{substeps}");
                let (mut world, link) = stalled_impact(&ties);
                world.solver.integrator = integrator;
                world.solver.substeps = substeps;
                let end = |world: &RigidWorld| {
                    let pose = world.scene.body_pose(link).unwrap();
                    pose.position + pose.rotation * bob
                };
                let (start, energy) = (end(&world), kinetic(&world, link));
                world
                    .step(DT)
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                let stats = world.row_stats();
                assert!(
                    stats.stalled_impacts + stats.stalled_moves >= 1,
                    "{case}: no stalled impact"
                );
                let accepted = if stats.stalled > 0 { STALL } else { 1e-9 };
                assert!(
                    stats.rows_converged && stats.residual <= accepted,
                    "{case}: rows left at {:e} with {} stalled",
                    stats.residual,
                    stats.stalled
                );
                if name == "velocity" {
                    assert!(
                        !stats.converged(),
                        "{case}: a dropped impact counts as converged"
                    );
                }
                let reached = end(&world);
                for &(anchor, length) in &ties[held.clone()] {
                    let error = ((reached - anchor).length() - length).abs();
                    assert!(error <= 1e-5, "{case}: tie off by {error:e}");
                }
                let deeper = reached.x - start.x;
                assert!(deeper <= 1e-12, "{case}: bob deeper by {deeper:e}");
                let gain = kinetic(&world, link) - energy;
                assert!(gain <= 1e-12 * energy, "{case}: energy gain {gain:e}");
            }
        }
    }
}
