//! Energy drift and convergence order of the articulated solver's
//! integrators on frictionless pendulums.

use molla_core::{BodyId, WorldId};
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, Contacts, JointType, MassProperties, Model, ModelBuilder, State};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, Integrator, Solver};

const G: Real = 9.81;
const DT: Real = 1.0 / 240.0;

/// Serial pendulum of point-like ball bobs hanging from `pivot`.
struct Chain {
    pivot: Vec3,
    lengths: Vec<Real>,
    masses: Vec<Real>,
    radii: Vec<Real>,
    angles: Vec<Real>,
}

impl Chain {
    fn double() -> Self {
        Self {
            pivot: Vec3::new(0.0, 2.2, 0.0),
            lengths: vec![0.85, 0.75],
            masses: vec![1.6, 1.0],
            radii: vec![0.11, 0.09],
            angles: vec![120.0_f64.to_radians(), 150.0_f64.to_radians()],
        }
    }

    fn single(degrees: Real) -> Self {
        Self {
            pivot: Vec3::new(0.0, 2.0, 0.0),
            lengths: vec![1.2],
            masses: vec![2.0],
            radii: vec![0.12],
            angles: vec![degrees.to_radians()],
        }
    }

    fn inertia(&self, i: usize) -> Mat3 {
        Mat3::from_diagonal(Vec3::splat(0.4 * self.masses[i] * self.radii[i].powi(2)))
    }

    /// Pivot followed by every bob position.
    fn points(&self) -> Vec<Vec3> {
        let mut points = vec![self.pivot];
        for (angle, length) in self.angles.iter().zip(&self.lengths) {
            let last = *points.last().unwrap();
            points.push(last + Vec3::new(angle.sin(), -angle.cos(), 0.0) * *length);
        }
        points
    }

    fn rest_energy(&self) -> Real {
        let mut y = self.pivot.y;
        let mut energy = 0.0;
        for (mass, length) in self.masses.iter().zip(&self.lengths) {
            y -= length;
            energy += mass * G * y;
        }
        energy
    }

    fn model(&self) -> Model {
        let mut b = ModelBuilder::new();
        b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
        let points = self.points();
        let mut bodies = Vec::new();
        for i in 0..self.lengths.len() {
            bodies.push(
                b.add_body(
                    BodyParams::new()
                        .with_pose(Transform::from_translation(points[i + 1]))
                        .with_mass(self.masses[i])
                        .with_inertia(self.inertia(i)),
                ),
            );
        }
        for i in 0..self.lengths.len() {
            let anchor = Transform::from_translation(points[i]);
            let parent = if i == 0 { BodyId::NONE } else { bodies[i - 1] };
            let parent_frame = if i == 0 {
                anchor
            } else {
                Transform::from_translation(points[i])
                    .inverse()
                    .compose(&anchor)
            };
            let child_frame = Transform::from_translation(points[i + 1])
                .inverse()
                .compose(&anchor);
            b.add_joint_revolute(parent, bodies[i], parent_frame, child_frame, Vec3::Z)
                .unwrap();
        }
        b.build().unwrap()
    }

    fn world(&self) -> RigidWorld {
        let mut world = RigidWorld::new().unwrap();
        world.scene.set_gravity(Vec3::new(0.0, -G, 0.0)).unwrap();
        let points = self.points();
        let mut bodies: Vec<BodyHandle> = Vec::new();
        for i in 0..self.lengths.len() {
            bodies.push(
                world
                    .scene
                    .insert_body(BodyDesc {
                        params: BodyParams::new()
                            .with_pose(Transform::from_translation(points[i + 1])),
                        additional_mass: Some(MassProperties {
                            mass: self.masses[i],
                            local_com: Vec3::ZERO,
                            inertia: self.inertia(i),
                        }),
                        ..Default::default()
                    })
                    .unwrap(),
            );
        }
        for i in 0..self.lengths.len() {
            let parent = if i == 0 { None } else { Some(bodies[i - 1]) };
            let anchor = Transform::from_translation(points[i]);
            let frame = |body: Option<BodyHandle>| match body {
                Some(body) => world
                    .scene
                    .body_pose(body)
                    .unwrap()
                    .inverse()
                    .compose(&anchor),
                None => anchor,
            };
            let desc = JointDesc {
                parent,
                child: bodies[i],
                kind: JointType::Revolute,
                frame_parent: frame(parent),
                frame_child: frame(Some(bodies[i])),
                axis: Vec3::Z,
            };
            world.scene.insert_joint(desc).unwrap();
        }
        world
    }
}

/// Kinetic plus potential energy from body poses and COM velocities.
fn energy(model: &Model, state: &State) -> Real {
    let masses = model.body_mass.host().unwrap();
    let coms = model.body_com.host().unwrap();
    let inertias = model.body_inertia.host().unwrap();
    let poses = state.body_q.host().unwrap();
    let velocities = state.body_qd.host().unwrap();
    (0..model.body_count)
        .filter(|&i| masses[i] > 0.0)
        .map(|i| {
            let rotation = Mat3::from_quat(poses[i].rotation);
            let inertia = rotation * inertias[i] * rotation.transpose();
            let com = poses[i].transform_point(coms[i]);
            0.5 * masses[i] * velocities[i].linear.length_squared()
                + 0.5 * velocities[i].angular.dot(inertia * velocities[i].angular)
                + masses[i] * G * com.y
        })
        .collect::<Vec<_>>()
        .iter()
        .sum()
}

fn initial_state(model: &Model) -> State {
    let mut state = model.state().unwrap();
    molla_sim::eval_fk(model, &mut state).unwrap();
    molla_sim::eval_body_velocities(model, &mut state).unwrap();
    state
}

/// Largest |E - E0| over `seconds`, relative to the energy above rest.
fn solver_drift(chain: &Chain, solver: &mut FeatherstoneSolver, seconds: Real) -> Real {
    let model = chain.model();
    let mut state = initial_state(&model);
    let mut next = state.clone_host().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let start = energy(&model, &state);
    let available = start - chain.rest_energy();
    let mut drift: Real = 0.0;
    for _ in 0..(seconds / DT).round() as usize {
        solver
            .step(&model, &state, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
        drift = drift.max((energy(&model, &state) - start).abs());
    }
    drift / available
}

fn world_drift(chain: &Chain, integrator: Integrator, seconds: Real) -> Real {
    let mut world = chain.world();
    world.solver.integrator = integrator;
    let start = energy(world.scene.model(), world.scene.state());
    let available = start - chain.rest_energy();
    let mut drift: Real = 0.0;
    for _ in 0..(seconds / DT).round() as usize {
        world.step(DT).unwrap();
        drift = drift.max((energy(world.scene.model(), world.scene.state()) - start).abs());
    }
    drift / available
}

#[test]
fn double_pendulum_energy_rk4() {
    let mut solver = FeatherstoneSolver::new_cpu()
        .with_substeps(8)
        .with_integrator(Integrator::Rk4);
    let drift = solver_drift(&Chain::double(), &mut solver, 10.0);
    assert!(drift < 1e-4, "RK4 drift {drift}");
}

#[test]
fn double_pendulum_energy_rk4_rigid_world() {
    let drift = world_drift(&Chain::double(), Integrator::Rk4, 10.0);
    assert!(drift < 1e-4, "RK4 drift {drift}");
}

#[test]
fn double_pendulum_euler_drift_is_first_order() {
    let drift = |substeps| {
        let mut solver = FeatherstoneSolver::new_cpu().with_substeps(substeps);
        solver_drift(&Chain::double(), &mut solver, 1.0)
    };
    let ratio = drift(8) / drift(16);
    assert!((1.8..=2.2).contains(&ratio), "Euler drift ratio {ratio}");
}

/// Joint angle of a single pendulum after one second at step `h`.
fn single_angle(h: Real) -> Real {
    let chain = Chain::single(30.0);
    let model = chain.model();
    let mut state = initial_state(&model);
    let mut next = state.clone_host().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let mut solver = FeatherstoneSolver::new_cpu().with_integrator(Integrator::Rk4);
    for _ in 0..(1.0 / h).round() as usize {
        solver
            .step(&model, &state, &control, &contacts, h, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
    }
    state.joint_q.host().unwrap()[0]
}

#[test]
fn rk4_is_fourth_order() {
    let h = 1.0 / 50.0;
    let reference = single_angle(h / 16.0);
    let coarse = (single_angle(h) - reference).abs();
    let fine = (single_angle(h / 2.0) - reference).abs();
    let ratio = coarse / fine;
    assert!((12.0..=20.0).contains(&ratio), "RK4 error ratio {ratio}");
}

/// Hinge whose arm, horizontal at rest, falls onto its lower stop at -0.5 rad.
fn limited_hinge(b: &mut ModelBuilder) {
    let arm = b.add_body(
        BodyParams::new()
            .with_pose(Transform::from_translation(Vec3::new(3.0, 1.0, 0.0)))
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.01))),
    );
    let hinge = b
        .add_joint_revolute(
            BodyId::NONE,
            arm,
            Transform::from_translation(Vec3::new(2.0, 1.0, 0.0)),
            Transform::from_translation(Vec3::new(-1.0, 0.0, 0.0)),
            Vec3::Z,
        )
        .unwrap();
    b.set_joint_limits(hinge, &[-0.5], &[0.5]).unwrap();
}

#[test]
fn rk4_holds_contacts_and_limits() {
    let radius = 0.1;
    let mut b = ModelBuilder::new();
    let ball = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.4 * radius * radius))),
    );
    let rest = Vec3::new(0.0, radius, 0.0);
    b.add_joint_free(
        BodyId::NONE,
        ball,
        Transform::from_translation(rest),
        Transform::IDENTITY,
    )
    .unwrap();
    b.add_shape_sphere(ball, radius, Transform::IDENTITY)
        .unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    limited_hinge(&mut b);
    let model = b.build().unwrap();
    let hinge = model.joint_coord_offset.host().unwrap()[1] as usize;
    let mut state = initial_state(&model);
    let mut next = state.clone_host().unwrap();
    let control = model.control();
    let mut contacts = Contacts::with_capacity(64);
    let mut pipeline = CollisionPipeline::new();
    let mut solver = FeatherstoneSolver::new_cpu()
        .with_substeps(4)
        .with_integrator(Integrator::Rk4);
    for _ in 0..480 {
        pipeline.collide(&model, &state, &mut contacts).unwrap();
        solver
            .step(&model, &state, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
        let angle = state.joint_q.host().unwrap()[hinge];
        assert!(angle.abs() <= 0.5 + 1e-6, "hinge angle {angle}");
        let height = state.body_q.host().unwrap()[ball.index()].position.y;
        assert!((height - radius).abs() < 1e-3, "ball height {height}");
    }
    let angle = state.joint_q.host().unwrap()[hinge];
    assert!((angle + 0.5).abs() < 1e-6, "hinge angle {angle}");
    let pose = state.body_q.host().unwrap()[ball.index()];
    let velocity = state.body_qd.host().unwrap()[ball.index()];
    assert!((pose.position - rest).length() < 1e-3, "{pose:?}");
    assert!(velocity.linear.length() < 1e-6, "{velocity:?}");

    let mut world = RigidWorld::new().unwrap();
    world.solver.integrator = Integrator::Rk4;
    let half = 0.1;
    let start = Vec3::new(0.0, half, 0.0);
    let block = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(start),
            ..Default::default()
        })
        .unwrap();
    let mut shape = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::splat(half),
    });
    shape.parent = Some(block);
    world.scene.insert_collider(shape).unwrap();
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.5, 5.0),
    });
    ground.pose.position.y = -0.5;
    world.scene.insert_collider(ground).unwrap();
    let arm = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(Vec3::new(3.0, 1.0, 0.0)),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(0.01)),
            }),
            ..Default::default()
        })
        .unwrap();
    let hinge = world
        .scene
        .insert_joint(JointDesc {
            parent: None,
            child: arm,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(Vec3::new(2.0, 1.0, 0.0)),
            frame_child: Transform::from_translation(Vec3::new(-1.0, 0.0, 0.0)),
            axis: Vec3::Z,
        })
        .unwrap();
    world
        .scene
        .set_joint_limits(hinge, JointAxis::AngX, Some([-0.5, 0.5]))
        .unwrap();
    let mut worst: Real = 0.0;
    for _ in 0..480 {
        world.step(DT).unwrap();
        let joint = world.scene.joint_index(hinge).unwrap().index();
        let coordinate = world.scene.model().joint_coord_offset.host().unwrap()[joint] as usize;
        let angle = world.scene.state().joint_q.host().unwrap()[coordinate];
        worst = worst.max(angle.abs() - 0.5);
    }
    let pose = world.scene.body_pose(block).unwrap();
    let velocity = world.scene.body_velocity(block).unwrap();
    let joint = world.scene.joint_index(hinge).unwrap().index();
    let coordinate = world.scene.model().joint_coord_offset.host().unwrap()[joint] as usize;
    let angle = world.scene.state().joint_q.host().unwrap()[coordinate];
    assert!(worst <= 1e-6, "hinge overshoot {worst}");
    assert!((angle + 0.5).abs() < 1e-6, "hinge angle {angle}");
    assert!((pose.position - start).length() < 1e-3, "{pose:?}");
    assert!(
        velocity.linear.length() < 1e-3 && velocity.angular.length() < 1e-3,
        "{velocity:?}"
    );
}

/// Linear and angular speed of a block resting on a fixed box in a
/// `RigidWorld` after 480 steps, with a limited arm elsewhere in the scene
/// when `arm` is set, and with momentum transport when `transport` is set.
fn resting_block(integrator: Integrator, arm: bool, transport: bool) -> (Real, Real) {
    let mut world = RigidWorld::new().unwrap();
    world.solver.integrator = integrator;
    world.solver.momentum_transport = transport;
    let half = 0.1;
    let block = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(Vec3::new(0.0, half, 0.0)),
            ..Default::default()
        })
        .unwrap();
    let mut shape = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::splat(half),
    });
    shape.parent = Some(block);
    world.scene.insert_collider(shape).unwrap();
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.5, 5.0),
    });
    ground.pose.position.y = -0.5;
    world.scene.insert_collider(ground).unwrap();
    if arm {
        let link = world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_position(Vec3::new(3.0, 1.0, 0.0)),
                additional_mass: Some(MassProperties {
                    mass: 1.0,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(Vec3::splat(0.01)),
                }),
                ..Default::default()
            })
            .unwrap();
        let hinge = world
            .scene
            .insert_joint(JointDesc {
                parent: None,
                child: link,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(Vec3::new(2.0, 1.0, 0.0)),
                frame_child: Transform::from_translation(Vec3::new(-1.0, 0.0, 0.0)),
                axis: Vec3::Z,
            })
            .unwrap();
        world
            .scene
            .set_joint_limits(hinge, JointAxis::AngX, Some([-0.5, 0.5]))
            .unwrap();
    }
    for _ in 0..480 {
        world.step(DT).unwrap();
    }
    let velocity = world.scene.body_velocity(block).unwrap();
    (velocity.linear.length(), velocity.angular.length())
}

#[test]
fn resting_block_stays_at_rest_under_every_integrator() {
    for integrator in Integrator::ALL {
        // The limited arm sends the contacts through the deferred rows.
        for arm in [false, true] {
            for transport in [true, false] {
                let (linear, angular) = resting_block(integrator, arm, transport);
                assert!(
                    linear < 1e-6 && angular < 1e-6,
                    "{integrator:?} arm {arm} transport {transport}: |v| {linear:e}, |w| {angular:e}"
                );
            }
        }
    }
}
