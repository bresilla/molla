//! Every `Solver::step` rejects joints, equality rows and contacts it does
//! not integrate, and still steps the inputs it does. Scene handles and
//! model rows drive one rigid engine.

use molla_core::{BodyId, JointId, Result, WorldId};
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, Quat, Real, SpatialInertia, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc, RigidScene, RigidSceneBuilder,
};
use molla_sim::{BodyParams, Contacts, JointType, Model, ModelBuilder};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{
    BarrierSolver, FeatherstoneSolver, SemiImplicitSolver, Solver, VbdSolver, XpbdSolver,
};

fn step(solver: &mut dyn Solver, model: &Model, contacts: &Contacts) -> Result<()> {
    let input = model.state()?;
    let mut output = model.state()?;
    let control = model.control();
    solver.step(model, &input, &control, contacts, 1.0 / 240.0, &mut output)
}

fn ball(b: &mut ModelBuilder, position: Vec3) -> BodyId {
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia::sphere(1.0, 0.1))
            .with_position(position),
    );
    b.add_shape_sphere(body, 0.1, Transform::IDENTITY).unwrap();
    body
}

fn hinge(b: &mut ModelBuilder, x: f64) -> JointId {
    let body = ball(b, Vec3::new(x, 2.0, 0.0));
    let mount = Transform::from_translation(Vec3::new(x, 2.5, 0.0));
    let child = Transform::from_translation(Vec3::new(0.0, 0.5, 0.0));
    b.add_joint_revolute(BodyId::NONE, body, mount, child, Vec3::Z)
        .unwrap()
}

/// One revolute joint hanging from the world.
fn revolute() -> Model {
    let mut b = ModelBuilder::new();
    hinge(&mut b, 0.0);
    b.build().unwrap()
}

/// Two world hinges coupled by a Joint equality row.
fn joint_row() -> Model {
    let mut b = ModelBuilder::new();
    let driver = hinge(&mut b, -1.0);
    b.begin_articulation();
    let driven = hinge(&mut b, 1.0);
    b.add_equality_joint(driven, driver, [0.0, 1.0, 0.0, 0.0, 0.0])
        .unwrap();
    b.build().unwrap()
}

/// A sphere resting on a plane, optionally pinned by a Connect row to a
/// second sphere on a Free joint; returns the model and its contacts.
fn resting_sphere(connect: bool) -> (Model, Contacts) {
    let mut b = ModelBuilder::new();
    let rest = ball(&mut b, Vec3::new(0.0, 0.095, 0.0));
    if connect {
        let pose = Transform::from_translation(Vec3::new(0.0, 0.6, 0.0));
        let other = ball(&mut b, pose.position);
        b.add_joint_free(BodyId::NONE, other, pose, Transform::IDENTITY)
            .unwrap();
        b.add_equality_connect(
            rest,
            other,
            Vec3::new(0.0, 0.25, 0.0),
            Vec3::new(0.0, -0.25, 0.0),
        );
    }
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut contacts = Contacts::with_capacity(16);
    CollisionPipeline::new()
        .collide(&model, &model.state().unwrap(), &mut contacts)
        .unwrap();
    assert!(contacts.count > 0, "sphere does not touch the plane");
    (model, contacts)
}

fn assert_rejects(
    solver: &mut dyn Solver,
    name: &str,
    item: &str,
    model: &Model,
    contacts: &Contacts,
) {
    let error = step(solver, model, contacts).expect_err(name);
    let expected = format!("{name} cannot integrate {item}");
    assert!(
        error.to_string().contains(&expected),
        "expected `{expected}`, got: {error}"
    );
}

#[test]
fn solvers_reject_unsupported() {
    let none = Contacts::with_capacity(0);
    let revolute = revolute();
    let (resting, contacts) = resting_sphere(false);
    let touching = format!("{} contacts", contacts.count);

    let mut xpbd = XpbdSolver::new_cpu();
    let mut semi = SemiImplicitSolver::new_cpu();
    let mut vbd = VbdSolver::new_cpu();
    let mut barrier = BarrierSolver::new();

    let hinge = "joint 0 (Revolute)";
    assert_rejects(&mut xpbd, "XpbdSolver", hinge, &revolute, &none);
    assert_rejects(&mut semi, "SemiImplicitSolver", hinge, &revolute, &none);
    assert_rejects(&mut vbd, "VbdSolver", hinge, &revolute, &none);
    assert_rejects(&mut barrier, "BarrierSolver", hinge, &revolute, &none);

    assert_rejects(
        &mut semi,
        "SemiImplicitSolver",
        &touching,
        &resting,
        &contacts,
    );
    assert_rejects(
        &mut barrier,
        "BarrierSolver",
        &touching,
        &resting,
        &contacts,
    );

    let mut coupled = joint_row();
    coupled.joint_enabled.host_mut().unwrap().fill(0);
    let row = "equality row 0 (Joint)";
    assert_rejects(&mut xpbd, "XpbdSolver", row, &coupled, &none);
    assert_rejects(&mut vbd, "VbdSolver", row, &coupled, &none);

    let (connected, connected_contacts) = resting_sphere(true);
    let mut featherstone = FeatherstoneSolver::new_cpu();
    let row = "equality row 0 (Connect)";
    assert_rejects(
        &mut featherstone,
        "FeatherstoneSolver",
        row,
        &connected,
        &none,
    );

    step(&mut XpbdSolver::new_cpu(), &connected, &connected_contacts)
        .expect("XPBD steps a Free joint, contacts and Connect");
    step(&mut XpbdSolver::new_cpu(), &resting, &contacts).expect("XPBD steps contacts");
    step(&mut VbdSolver::new_cpu(), &resting, &contacts).expect("VBD steps pipeline contacts");
    let coupled = joint_row();
    assert_rejects(
        &mut featherstone,
        "FeatherstoneSolver",
        "equality row 0 (Joint)",
        &coupled,
        &none,
    );
    step(
        &mut RigidWorld::from_model(&coupled).unwrap(),
        &coupled,
        &none,
    )
    .expect("RigidWorld steps a Joint row");
}

const LINK: Real = 0.5;
const TILT: Vec3 = Vec3::new(3.0, -9.81, 0.0);

fn link_params(i: usize) -> BodyParams {
    let mass = 1.0 + 0.25 * i as Real;
    let inertia = Mat3::from_diagonal(Vec3::new(
        mass * LINK * LINK / 12.0,
        1e-3 * mass,
        mass * LINK * LINK / 12.0,
    ));
    BodyParams::new()
        .with_spatial_inertia(SpatialInertia {
            mass,
            com: Vec3::new(0.02 * (i as Real + 1.0), -0.05, 0.01),
            inertia,
        })
        .with_position(Vec3::new(0.0, -LINK * (0.5 + i as Real), 0.0))
}

fn link_frames(i: usize) -> (Transform, Transform) {
    let parent = if i == 0 {
        Transform::IDENTITY
    } else {
        Transform::from_translation(Vec3::new(0.0, -0.5 * LINK, 0.0))
    };
    (
        parent,
        Transform::from_translation(Vec3::new(0.0, 0.5 * LINK, 0.0)),
    )
}

/// Three-link pendulum authored through handles.
fn pendulum_scene() -> (RigidScene, Vec<BodyHandle>) {
    let mut b = RigidSceneBuilder::new();
    b.set_gravity(TILT).unwrap();
    let mut links: Vec<BodyHandle> = Vec::new();
    for i in 0..3 {
        let body = b
            .insert_body(BodyDesc {
                params: link_params(i),
                ..BodyDesc::default()
            })
            .unwrap();
        let (frame_parent, frame_child) = link_frames(i);
        b.insert_joint(JointDesc {
            parent: links.last().copied(),
            child: body,
            kind: JointType::Revolute,
            frame_parent,
            frame_child,
            axis: Vec3::Z,
        })
        .unwrap();
        links.push(body);
    }
    (b.build().unwrap(), links)
}

/// The same pendulum authored through ModelBuilder rows.
fn pendulum_model() -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), TILT);
    b.begin_articulation();
    let mut parent = BodyId::NONE;
    for i in 0..3 {
        let body = b.add_body(link_params(i));
        let (x_p, x_c) = link_frames(i);
        b.add_joint_revolute(parent, body, x_p, x_c, Vec3::Z)
            .unwrap();
        parent = body;
    }
    b.build().unwrap()
}

fn pose_gap(a: Transform, b: Transform) -> Real {
    let rotation = (a.rotation - b.rotation)
        .length()
        .min((a.rotation + b.rotation).length());
    (a.position - b.position).length().max(rotation)
}

#[test]
fn scene_and_builder_agree() {
    let (scene, links) = pendulum_scene();
    let model = pendulum_model();

    let compiled = scene.model();
    assert_eq!(compiled.body_count, model.body_count);
    assert_eq!(compiled.joint_count, model.joint_count);
    macro_rules! same {
        ($($field:ident),+) => {$(
            assert_eq!(
                compiled.$field.host().unwrap(),
                model.$field.host().unwrap(),
                stringify!($field)
            );
        )+};
    }
    same!(
        body_mass,
        body_inertia,
        body_com,
        initial_body_q,
        body_world,
        joint_type,
        joint_parent,
        joint_child,
        joint_x_p,
        joint_x_c,
        joint_axis,
        joint_coord_offset,
        joint_dof_offset,
        gravity
    );

    let mut handles = RigidWorld::from_scene(scene).unwrap();
    let mut rows = RigidWorld::from_model(&model).unwrap();
    let mut s0 = model.state().unwrap();
    let mut s1 = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let dt = 1.0 / 240.0;
    let mut worst: Real = 0.0;
    let mut swing: Real = 0.0;
    for _ in 0..1000 {
        handles.step(dt).unwrap();
        Solver::step(&mut rows, &model, &s0, &control, &contacts, dt, &mut s1).unwrap();
        std::mem::swap(&mut s0, &mut s1);
        let poses = s0.body_q.host().unwrap();
        for (i, &link) in links.iter().enumerate() {
            let pose = handles.scene.body_pose(link).unwrap();
            worst = worst.max(pose_gap(pose, poses[i]));
            swing = swing.max(pose.position.x.abs());
        }
    }
    eprintln!("scene and builder pose gap {worst:e}, swing {swing}");
    assert!(swing > 0.1, "pendulum never swung: {swing}");
    assert!(worst <= 1e-12, "entry points diverged by {worst:e}");
}

/// Shared static ground and one tumbling body of `shape` per `(world, tilt, gravity)`.
fn drop_world(
    worlds: &[(WorldId, Real, Vec3)],
    shape: &ColliderGeometry,
) -> (RigidWorld, Vec<BodyHandle>) {
    let mut b = RigidSceneBuilder::new();
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.5, 5.0),
    });
    ground.pose = Transform::from_translation(Vec3::new(0.0, -0.5, 0.0));
    b.insert_collider(ground).unwrap();
    let mut boxes = Vec::new();
    for &(world, tilt, gravity) in worlds {
        b.set_world_gravity(world, gravity).unwrap();
        let axis = Vec3::new(1.0, 0.0, 1.0).normalize();
        let body = b
            .insert_body(BodyDesc {
                params: BodyParams::new()
                    .with_spatial_inertia(SpatialInertia {
                        mass: 1.0,
                        com: Vec3::ZERO,
                        inertia: Mat3::from_diagonal(Vec3::splat(0.02 / 3.0)),
                    })
                    .with_pose(Transform::new(
                        Vec3::new(0.0, 0.6, 0.0),
                        Quat::from_axis_angle(axis, tilt),
                    ))
                    .with_world(world),
                ..BodyDesc::default()
            })
            .unwrap();
        let mut collider = ColliderDesc::new(shape.clone());
        collider.parent = Some(body);
        b.insert_collider(collider).unwrap();
        boxes.push(body);
    }
    (RigidWorld::from_scene(b.build().unwrap()).unwrap(), boxes)
}

/// Sixteen worlds of `shape` in one scene against sixteen single-world runs.
fn multi_world_drop(shape: ColliderGeometry) {
    let setups: Vec<(Real, Vec3)> = (0..16)
        .map(|w| {
            let w = w as Real;
            (0.05 * w, Vec3::new(0.15 * (w - 7.5), -(4.0 + 0.5 * w), 0.0))
        })
        .collect();
    let all: Vec<_> = setups
        .iter()
        .enumerate()
        .map(|(w, &(tilt, g))| (WorldId(w as u32), tilt, g))
        .collect();
    let (mut many, boxes) = drop_world(&all, &shape);
    assert_eq!(many.scene.world_count(), 16);
    for (w, &(_, g)) in setups.iter().enumerate() {
        assert_eq!(many.scene.body_gravity(boxes[w]).unwrap(), g);
    }
    let mut singles: Vec<_> = setups
        .iter()
        .map(|&(tilt, g)| drop_world(&[(WorldId(0), tilt, g)], &shape))
        .collect();
    let dt = 1.0 / 240.0;
    let mut worst: Real = 0.0;
    let mut touches = 0usize;
    for _ in 0..360 {
        many.step(dt).unwrap();
        for pair in many.contact_pairs() {
            let dynamic = pair.bodies.iter().filter(|b| b.is_some()).count();
            assert!(dynamic < 2, "cross-world contact between {:?}", pair.bodies);
            touches += 1;
        }
        for (w, (single, body)) in singles.iter_mut().enumerate() {
            single.step(dt).unwrap();
            let a = many.scene.body_pose(boxes[w]).unwrap();
            let b = single.scene.body_pose(body[0]).unwrap();
            worst = worst.max(pose_gap(a, b));
        }
    }
    assert!(touches > 0, "no box reached the shared ground");
    let spread = (boxes[0], boxes[15]);
    let (first, last) = (
        many.scene.body_pose(spread.0).unwrap().position,
        many.scene.body_pose(spread.1).unwrap().position,
    );
    assert!((first - last).length() > 0.1, "worlds did not diverge");
    eprintln!("multi-world pose gap {worst:e}, {touches} ground contacts");
    assert!(
        worst <= 1e-12,
        "a world differs from its single-world run by {worst:e}"
    );
}

#[test]
fn multi_world_scene() {
    multi_world_drop(ColliderGeometry::Ball { radius: 0.1 });
}

#[test]
fn multi_world_box_scene() {
    multi_world_drop(ColliderGeometry::Cuboid {
        half_extents: Vec3::splat(0.1),
    });
}

fn agm(mut a: Real, mut b: Real) -> Real {
    for _ in 0..64 {
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    a
}

#[test]
fn pendulum_period_matches_large_angle_series() {
    let (mass, arm, g, izz) = (1.0, 1.0, 9.81, 1e-2);
    let theta0 = (30.0 as Real).to_radians();
    let mut b = RigidSceneBuilder::new();
    b.set_gravity(Vec3::new(0.0, -g, 0.0)).unwrap();
    let rotation = Quat::from_rotation_z(theta0);
    let body = b
        .insert_body(BodyDesc {
            params: BodyParams::new()
                .with_spatial_inertia(SpatialInertia {
                    mass,
                    com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(Vec3::splat(izz)),
                })
                .with_pose(Transform::new(
                    rotation * Vec3::new(0.0, -arm, 0.0),
                    rotation,
                )),
            ..BodyDesc::default()
        })
        .unwrap();
    let joint = b
        .insert_joint(JointDesc {
            parent: None,
            child: body,
            kind: JointType::Revolute,
            frame_parent: Transform::IDENTITY,
            frame_child: Transform::from_translation(Vec3::new(0.0, arm, 0.0)),
            axis: Vec3::Z,
        })
        .unwrap();
    let mut world = RigidWorld::from_scene(b.build().unwrap()).unwrap();
    let angle = |world: &RigidWorld| {
        let scene = &world.scene;
        let j = scene.joint_index(joint).unwrap().index();
        let offset = scene.model().joint_coord_offset.host().unwrap()[j] as usize;
        scene.state().joint_q.host().unwrap()[offset]
    };
    assert!((angle(&world) - theta0).abs() < 1e-12, "{}", angle(&world));

    let pivot_inertia = izz + mass * arm * arm;
    let t0 = std::f64::consts::TAU * (pivot_inertia / (mass * g * arm)).sqrt();
    let k = theta0 * theta0;
    let series = t0 * (1.0 + k / 16.0 + 11.0 * k * k / 3072.0 + 173.0 * k * k * k / 737_280.0);
    let exact = t0 / agm(1.0, (0.5 * theta0).cos());
    assert!((series - exact).abs() / exact < 1e-6);

    let dt = 1e-3;
    let mut crossings = Vec::new();
    let mut previous = angle(&world);
    let mut time = 0.0;
    while crossings.len() < 4 && time < 20.0 {
        world.step(dt).unwrap();
        time += dt;
        let current = angle(&world);
        if previous < 0.0 && current >= 0.0 {
            crossings.push(time - dt * current / (current - previous));
        }
        previous = current;
    }
    assert_eq!(crossings.len(), 4, "pendulum stopped swinging");
    let period = (crossings[3] - crossings[0]) / 3.0;
    let error = (period - series).abs() / series;
    eprintln!("period {period} s, series {series} s, relative error {error:e}");
    assert!(
        error < 1e-3,
        "period {period} vs series {series}: {error:e}"
    );
}
