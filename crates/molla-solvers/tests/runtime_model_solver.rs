use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, CableParams, JointDesc, JointEquality, JointHandle, RigidScene,
};
use molla_sim::{BodyParams, Contacts, JointType, Model, ModelBuilder};
use molla_solvers::Solver;
use molla_solvers::rigid_islands::RigidIslands;
use molla_solvers::rigid_world::RigidWorld;

fn body(position: Vec3, mass: Real) -> BodyDesc {
    BodyDesc {
        params: BodyParams::new()
            .with_mass(mass)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.01 * mass)))
            .with_position(position),
        ..BodyDesc::default()
    }
}

fn coordinate(world: &RigidWorld, joint: JointHandle) -> Real {
    let scene = &world.scene;
    let j = scene.joint_index(joint).unwrap().index();
    let offset = scene.model().joint_coord_offset.host().unwrap()[j] as usize;
    scene.state().joint_q.host().unwrap()[offset]
}

fn velocity(world: &RigidWorld, body: BodyHandle) -> Vec3 {
    world.scene.body_velocity(body).unwrap().linear
}

#[test]
fn world_gravity_moves_only_its_world() {
    let mut scene = RigidScene::new().unwrap();
    let a = scene.insert_body(body(Vec3::ZERO, 1.0)).unwrap();
    let mut desc = body(Vec3::X * 5.0, 1.0);
    desc.params.world = WorldId(1);
    let b = scene.insert_body(desc).unwrap();
    scene
        .set_world_gravity(WorldId(1), Vec3::new(0.0, 0.0, -3.0))
        .unwrap();
    let mut world = RigidWorld::from_scene(scene).unwrap();
    world.step(0.01).unwrap();
    assert!((velocity(&world, a) - Vec3::new(0.0, -0.0981, 0.0)).length() < 1e-9);
    assert!((velocity(&world, b) - Vec3::new(0.0, 0.0, -0.03)).length() < 1e-9);
}

#[test]
fn cable_hangs_at_static_stretch() {
    let (mass, k, g) = (2.0, 200.0, 9.81);
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::new(0.0, 0.0, -g)).unwrap();
    let weight = scene.insert_body(body(Vec3::ZERO, mass)).unwrap();
    let down = Transform::new(Vec3::ZERO, Quat::from_rotation_x(std::f64::consts::PI));
    let cable = scene
        .insert_joint(JointDesc {
            parent: None,
            child: weight,
            kind: JointType::Cable,
            frame_parent: down,
            frame_child: down,
            axis: Vec3::Z,
        })
        .unwrap();
    scene
        .set_joint_cable(
            cable,
            CableParams {
                stiffness_linear: k,
                stiffness_bend: 10.0,
                damping_linear: 2.0 * (k * mass as Real).sqrt(),
                damping_bend: 1.0,
            },
        )
        .unwrap();
    let mut world = RigidWorld::from_scene(scene).unwrap();
    for _ in 0..300 {
        world.step(0.01).unwrap();
    }
    let stretch = mass * g / k;
    assert!((coordinate(&world, cable) - stretch).abs() < 1e-3);
    let height = world.scene.body_pose(weight).unwrap().position.z;
    assert!((height + stretch).abs() < 1e-3, "{height}");
}

#[test]
fn joint_equality_holds_after_every_step() {
    let mut scene = RigidScene::new().unwrap();
    let hinge = |child, pivot: Vec3| JointDesc {
        parent: None,
        child,
        kind: JointType::Revolute,
        frame_parent: Transform::from_translation(pivot),
        frame_child: Transform::from_translation(-Vec3::X),
        axis: Vec3::Z,
    };
    let a = scene.insert_body(body(Vec3::X, 1.0)).unwrap();
    let b = scene
        .insert_body(body(Vec3::new(1.0, 0.0, 2.0), 1.0))
        .unwrap();
    let driver = scene.insert_joint(hinge(a, Vec3::ZERO)).unwrap();
    let driven = scene.insert_joint(hinge(b, Vec3::Z * 2.0)).unwrap();
    scene
        .set_joint_equality(
            driven,
            Some(JointEquality {
                driver,
                polycoef: [0.0, -2.0, 0.0, 0.0, 0.0],
            }),
        )
        .unwrap();
    let islands = RigidIslands::build(&scene, []).unwrap();
    assert_eq!(islands.groups().len(), 1);
    assert_eq!(islands.groups()[0].bodies, vec![a, b]);
    let mut world = RigidWorld::from_scene(scene).unwrap();
    for _ in 0..200 {
        world.step(0.01).unwrap();
        let (q, p) = (coordinate(&world, driven), coordinate(&world, driver));
        assert!((q + 2.0 * p).abs() <= 1e-12, "{q} {p}");
    }
    assert!(coordinate(&world, driver).abs() > 0.1);
}

fn double_pendulum(extra_shape: bool) -> Model {
    let mut b = ModelBuilder::new();
    let upper = b.add_body(BodyParams::new().with_position(Vec3::new(0.0, -1.0, 0.0)));
    let lower = b.add_body(BodyParams::new().with_position(Vec3::new(0.0, -2.0, 0.0)));
    b.add_joint_revolute(
        BodyId::NONE,
        upper,
        Transform::IDENTITY,
        Transform::from_translation(Vec3::Y),
        Vec3::Z,
    )
    .unwrap();
    b.add_joint_revolute(
        upper,
        lower,
        Transform::from_translation(Vec3::Y * -0.5),
        Transform::from_translation(Vec3::Y * 0.5),
        Vec3::Z,
    )
    .unwrap();
    if extra_shape {
        b.add_shape_sphere(lower, 0.1, Transform::IDENTITY).unwrap();
    }
    b.build().unwrap()
}

#[test]
fn solver_step_runs_the_same_engine() {
    let model = double_pendulum(false);
    let control = model.control();
    let none = Contacts::with_capacity(0);
    let mut solver_route = RigidWorld::from_model(&model).unwrap();
    let mut handle_route = RigidWorld::from_model(&model).unwrap();
    assert!(solver_route.model_import().is_some());
    let mut state = model.state().unwrap();
    state.joint_q.host_mut().unwrap()[..2].copy_from_slice(&[0.8, -0.4]);
    let import = handle_route.model_import().cloned();
    handle_route
        .scene
        .import_state(import.as_ref(), &state, &control)
        .unwrap();
    let mut next = model.state().unwrap();
    let mut expected = model.state().unwrap();
    for _ in 0..100 {
        Solver::step(
            &mut solver_route,
            &model,
            &state,
            &control,
            &none,
            0.01,
            &mut next,
        )
        .unwrap();
        handle_route.step(0.01).unwrap();
        handle_route
            .scene
            .export_state(import.as_ref(), &mut expected)
            .unwrap();
        assert_eq!(next.body_q.host().unwrap(), expected.body_q.host().unwrap());
        assert_eq!(
            next.body_qd.host().unwrap(),
            expected.body_qd.host().unwrap()
        );
        assert_eq!(
            next.joint_q.host().unwrap(),
            expected.joint_q.host().unwrap()
        );
        assert_eq!(
            next.joint_qd.host().unwrap(),
            expected.joint_qd.host().unwrap()
        );
        std::mem::swap(&mut state, &mut next);
    }
    assert!((state.joint_q.host().unwrap()[0] - 0.8).abs() > 0.05);

    let mut contacts = Contacts::with_capacity(1);
    contacts.count = 1;
    assert!(
        Solver::step(
            &mut solver_route,
            &model,
            &state,
            &control,
            &contacts,
            0.01,
            &mut next
        )
        .is_err()
    );
    let other = double_pendulum(true);
    let mut other_next = other.state().unwrap();
    assert!(
        Solver::step(
            &mut solver_route,
            &other,
            &other.state().unwrap(),
            &other.control(),
            &none,
            0.01,
            &mut other_next,
        )
        .is_err()
    );
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn gpu_world_solves_connect_rows_and_rejects_couplings() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    let mut looped = RigidScene::new().unwrap();
    let a = looped.insert_body(body(Vec3::ZERO, 1.0)).unwrap();
    looped
        .insert_rigid_loop_joint(JointDesc {
            parent: None,
            child: a,
            kind: JointType::Ball,
            frame_parent: Transform::from_translation(Vec3::Y),
            frame_child: Transform::from_translation(Vec3::Y),
            axis: Vec3::Z,
        })
        .unwrap();
    let mut world = RigidWorld::from_scene_gpu(looped, engine.clone()).unwrap();
    assert_eq!(world.scene.model().equality_count, 1);
    for _ in 0..10 {
        world.step(1.0 / 240.0).unwrap();
    }

    let hinge = |child, kind| JointDesc {
        parent: None,
        child,
        kind,
        frame_parent: Transform::IDENTITY,
        frame_child: Transform::from_translation(Vec3::Y),
        axis: Vec3::Z,
    };
    let mut cable = RigidScene::new().unwrap();
    let a = cable.insert_body(body(Vec3::ZERO, 1.0)).unwrap();
    cable.insert_joint(hinge(a, JointType::Cable)).unwrap();
    let err = RigidWorld::from_scene_gpu(cable, engine.clone())
        .err()
        .unwrap();
    assert!(err.to_string().contains("cable joints"), "{err}");

    let mut coupled = RigidScene::new().unwrap();
    let a = coupled.insert_body(body(Vec3::ZERO, 1.0)).unwrap();
    let b = coupled.insert_body(body(Vec3::X * 3.0, 1.0)).unwrap();
    let driver = coupled.insert_joint(hinge(a, JointType::Revolute)).unwrap();
    let driven = coupled.insert_joint(hinge(b, JointType::Revolute)).unwrap();
    coupled
        .set_joint_equality(
            driven,
            Some(JointEquality {
                driver,
                polycoef: [0.0, 1.0, 0.0, 0.0, 0.0],
            }),
        )
        .unwrap();
    let err = RigidWorld::from_scene_gpu(coupled, engine).err().unwrap();
    assert!(err.to_string().contains("joint equalities"), "{err}");
}
