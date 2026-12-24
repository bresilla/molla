use molla_core::{BodyId, JointId, ShapeId, WorldId};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, CableParams, JointDesc, JointEquality, RigidScene, RigidSceneBuilder,
};
use molla_sim::{
    BodyParams, EllipsoidFluid, EqualityType, FixedTendon, FluidMedium, JointType, Keyframe, Model,
    ModelBuilder, SdfShape,
};

fn cube(half: Real) -> Vec<Vec3> {
    let mut points = Vec::new();
    for x in [-half, half] {
        for y in [-half, half] {
            for z in [-half, half] {
                points.push(Vec3::new(x, y, z));
            }
        }
    }
    points
}

/// A free box and cone, a revolute chain with a capsule, ellipsoid, hull and torus SDF, a
/// static plane and triangle, and Connect, Weld and Joint rows.
fn mixed_model() -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.5, -9.0, 0.25));
    let free = b.add_body(
        BodyParams::new()
            .with_mass(2.0)
            .with_inertia(Mat3::from_diagonal(Vec3::new(0.2, 0.3, 0.4)))
            .with_com(Vec3::new(0.1, 0.0, -0.05))
            .with_pose(Transform::new(
                Vec3::new(3.0, 1.0, 0.0),
                Quat::from_rotation_y(0.4),
            )),
    );
    b.add_shape_box(free, Vec3::new(0.3, 0.2, 0.1), Transform::IDENTITY)
        .unwrap();
    let upper = b.add_body(BodyParams::new().with_position(Vec3::new(0.0, -1.0, 0.0)));
    let lower = b.add_body(BodyParams::new().with_position(Vec3::new(0.0, -2.0, 0.0)));
    b.add_shape_capsule(
        upper,
        0.4,
        0.1,
        Transform::new(Vec3::new(0.0, 0.5, 0.0), Quat::from_rotation_x(0.2)),
    )
    .unwrap();
    let hull = b.add_hull(cube(0.2));
    b.add_shape_convex_hull(lower, hull, Transform::from_translation(Vec3::Y * 0.1))
        .unwrap();
    b.add_shape_plane(
        BodyId::NONE,
        Vec3::new(0.0, 0.8, 0.6),
        Transform::from_translation(Vec3::new(0.0, -4.0, 0.0)),
    )
    .unwrap();
    b.add_shape_cone(free, 0.25, 0.15, Transform::from_translation(Vec3::X * 0.2))
        .unwrap();
    b.add_shape_ellipsoid(
        upper,
        Vec3::new(0.1, 0.2, 0.15),
        Transform::from_translation(Vec3::new(0.0, -0.3, 0.0)),
    )
    .unwrap();
    let torus = b.add_sdf(SdfShape::Torus {
        major: 0.3,
        minor: 0.05,
    });
    b.add_shape_sdf(lower, torus, Transform::from_translation(Vec3::Z * 0.2))
        .unwrap();
    b.add_shape_triangle(
        BodyId::NONE,
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Transform::from_translation(Vec3::new(5.0, -3.0, 0.0)),
    )
    .unwrap();
    let shoulder = b
        .add_joint_revolute(
            BodyId::NONE,
            upper,
            Transform::IDENTITY,
            Transform::from_translation(Vec3::Y),
            Vec3::Z,
        )
        .unwrap();
    let elbow = b
        .add_joint_revolute(
            upper,
            lower,
            Transform::IDENTITY,
            Transform::from_translation(Vec3::Y),
            Vec3::Z,
        )
        .unwrap();
    b.set_joint_limits(elbow, &[-1.0], &[1.5]).unwrap();
    b.set_joint_armature(shoulder, &[0.05]).unwrap();
    b.add_equality_connect(
        free,
        lower,
        Vec3::new(0.2, 0.0, 0.0),
        Vec3::new(0.0, -0.3, 0.0),
    );
    b.add_equality_weld(
        BodyId::NONE,
        free,
        Vec3::new(3.0, 1.5, 0.0),
        Vec3::new(0.0, 0.5, 0.0),
        Quat::from_rotation_z(0.3),
    );
    b.add_equality_joint(elbow, shoulder, [0.1, -2.0, 0.0, 0.5, 0.0])
        .unwrap();
    b.build().unwrap()
}

#[test]
fn from_model_round_trip_keeps_rows() {
    let model = mixed_model();
    let (scene, import) = RigidScene::from_model(&model).unwrap();
    let compiled = scene.model();
    assert_eq!(import.bodies.len(), model.body_count);
    assert_eq!(import.colliders.len(), model.shape_count);
    assert_eq!(import.joints.len(), model.joint_count);
    assert_eq!(import.equalities.len(), model.equality_count);
    for (i, &handle) in import.bodies.iter().enumerate() {
        assert_eq!(scene.body_index(handle).unwrap().index(), i);
    }
    assert_eq!(compiled.body_count, model.body_count);
    macro_rules! same {
        ($($field:ident),*) => {$(
            assert_eq!(
                compiled.$field.host().unwrap(),
                model.$field.host().unwrap(),
                stringify!($field)
            );
        )*};
    }
    same!(
        body_mass,
        body_inv_mass,
        body_inertia,
        body_com,
        body_flags,
        body_world,
        initial_body_q,
        shape_body,
        shape_transform,
        shape_friction,
        shape_restitution,
        shape_collision_group,
        shape_collision_mask,
        gravity,
        equality_type,
        equality_body_a,
        equality_body_b,
        equality_anchor_a,
        equality_anchor_b,
        equality_relative_rotation,
        equality_enabled,
        equality_polycoef
    );
    assert_eq!(compiled.shape_count, model.shape_count);
    assert_eq!(
        format!("{:?}", compiled.shape_geometry),
        format!("{:?}", model.shape_geometry)
    );
    assert_eq!(compiled.hulls, model.hulls);
    assert_eq!(format!("{:?}", compiled.sdfs), format!("{:?}", model.sdfs));
    assert_eq!(compiled.shape_margin, model.shape_margin);
    assert_eq!(compiled.shape_gap, model.shape_gap);
    let driven = model.equality_joint_driven.host().unwrap()[2] as usize;
    let driver = model.equality_joint_driver.host().unwrap()[2] as usize;
    let dense = |row: usize| scene.joint_index(import.joints[row]).unwrap().0 as i32;
    assert_eq!(
        compiled.equality_joint_driven.host().unwrap()[2],
        dense(driven)
    );
    assert_eq!(
        compiled.equality_joint_driver.host().unwrap()[2],
        dense(driver)
    );
    assert_eq!(
        scene.joint_equality(import.joints[driven]).unwrap().driver,
        import.joints[driver]
    );
    for (row, &handle) in import.joints.iter().enumerate() {
        let j = scene.joint_index(handle).unwrap().index();
        assert_eq!(
            compiled.joint_type.host().unwrap()[j],
            model.joint_type.host().unwrap()[row]
        );
        assert_eq!(
            compiled.joint_x_p.host().unwrap()[j],
            model.joint_x_p.host().unwrap()[row]
        );
        assert_eq!(
            compiled.joint_x_c.host().unwrap()[j],
            model.joint_x_c.host().unwrap()[row]
        );
        let (a, b) = (
            compiled.joint_dof_offset.host().unwrap()[j] as usize,
            model.joint_dof_offset.host().unwrap()[row] as usize,
        );
        for field in [
            &compiled.joint_limit_lower,
            &compiled.joint_limit_upper,
            &compiled.joint_armature,
        ]
        .into_iter()
        .zip([
            &model.joint_limit_lower,
            &model.joint_limit_upper,
            &model.joint_armature,
        ]) {
            assert_eq!(field.0.host().unwrap()[a], field.1.host().unwrap()[b]);
        }
    }
}

#[test]
fn state_round_trips_through_the_import_map() {
    let model = mixed_model();
    let (mut scene, import) = RigidScene::from_model(&model).unwrap();
    let mut state = model.state().unwrap();
    let shoulder = model.joint_coord_offset.host().unwrap()[0] as usize;
    state.joint_q.host_mut().unwrap()[shoulder] = 0.3;
    state.joint_qd.host_mut().unwrap()[shoulder] = -0.7;
    scene
        .import_state(Some(&import), &state, &model.control())
        .unwrap();
    let mut out = model.state().unwrap();
    scene.export_state(Some(&import), &mut out).unwrap();
    assert_eq!(out.joint_q.host().unwrap()[shoulder], 0.3);
    assert_eq!(out.joint_qd.host().unwrap()[shoulder], -0.7);
    let upper = scene.body_pose(import.bodies[1]).unwrap();
    let expected = Quat::from_rotation_z(0.3) * Vec3::NEG_Y;
    assert!((upper.position - expected).length() < 1e-12);
    let revision = scene.revision();
    scene
        .import_state(Some(&import), &out, &model.control())
        .unwrap();
    assert_eq!(scene.revision(), revision);
}

#[test]
fn from_model_rejects_what_the_scene_cannot_hold() {
    for (set, what) in [
        (
            ModelBuilder::set_shape_margin as fn(&mut ModelBuilder, _, _) -> _,
            "shape margins",
        ),
        (ModelBuilder::set_shape_gap, "shape gaps"),
    ] {
        let mut margin = ModelBuilder::new();
        let plane = margin
            .add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
            .unwrap();
        set(&mut margin, plane, 0.01).unwrap();
        let err = RigidScene::from_model(&margin.build().unwrap())
            .err()
            .unwrap();
        assert!(err.to_string().contains(what), "{err}");
    }

    let mut friction = ModelBuilder::new();
    let body = friction.add_body(BodyParams::new());
    let joint = friction
        .add_joint_revolute(
            BodyId::NONE,
            body,
            Transform::IDENTITY,
            Transform::IDENTITY,
            Vec3::Z,
        )
        .unwrap();
    friction.set_joint_friction(joint, &[0.2]).unwrap();
    let err = RigidScene::from_model(&friction.build().unwrap())
        .err()
        .unwrap();
    assert!(err.to_string().contains("joint friction"), "{err}");

    let mut particles = ModelBuilder::new();
    particles.add_particle(Vec3::ZERO, 1.0, 0.1, WorldId(0));
    let err = RigidScene::from_model(&particles.build().unwrap())
        .err()
        .unwrap();
    assert!(err.to_string().contains("particles"), "{err}");
}

/// A box pendulum on one revolute joint.
fn pendulum() -> (ModelBuilder, BodyId, JointId, ShapeId) {
    let mut b = ModelBuilder::new();
    let body = b.add_body(BodyParams::new().with_position(Vec3::new(0.0, -1.0, 0.0)));
    let shape = b
        .add_shape_box(body, Vec3::splat(0.1), Transform::IDENTITY)
        .unwrap();
    let joint = b
        .add_joint_revolute(
            BodyId::NONE,
            body,
            Transform::IDENTITY,
            Transform::from_translation(Vec3::Y),
            Vec3::Z,
        )
        .unwrap();
    (b, body, joint, shape)
}

#[test]
fn from_model_rejects_a_model_layer() {
    let (plain, ..) = pendulum();
    assert!(RigidScene::from_model(&plain.build().unwrap()).is_ok());

    type Edit = fn(&mut ModelBuilder, BodyId, JointId, ShapeId);
    let cases: [(Edit, &str); 7] = [
        (
            |b, body, _, _| {
                b.add_site("tip", body, Transform::IDENTITY).unwrap();
            },
            "sites",
        ),
        (
            |b, _, _, _| {
                b.add_keyframe(Keyframe::from_joint_q("rest", vec![0.0]))
                    .unwrap();
            },
            "keyframes",
        ),
        (
            |b, _, joint, _| {
                b.add_fixed_tendon(FixedTendon::new("t", vec![(joint, 1.0)], WorldId(0)))
                    .unwrap();
            },
            "tendons",
        ),
        (
            |b, body, _, _| b.set_body_gravcomp(body, 0.5).unwrap(),
            "gravity compensation",
        ),
        (
            |b, _, _, _| {
                b.set_fluid_medium(FluidMedium {
                    density: 1.2,
                    ..FluidMedium::default()
                })
                .unwrap();
            },
            "a fluid medium",
        ),
        (
            |b, _, _, shape| b.set_shape_fluid(shape, EllipsoidFluid::default()).unwrap(),
            "shape fluid models",
        ),
        (
            |b, _, joint, _| b.set_joint_stiffness(joint, 3.0).unwrap(),
            "joint springs",
        ),
    ];
    for (edit, what) in cases {
        let (mut b, body, joint, shape) = pendulum();
        edit(&mut b, body, joint, shape);
        let err = RigidScene::from_model(&b.build().unwrap()).err().unwrap();
        assert!(err.to_string().contains(what), "{what}: {err}");
    }
}

fn body_in(world: u32, x: Real) -> BodyDesc {
    BodyDesc {
        params: BodyParams::new()
            .with_position(Vec3::new(x, 0.0, 0.0))
            .with_world(WorldId(world)),
        ..BodyDesc::default()
    }
}

fn hinge(
    parent: Option<molla_sim::runtime::BodyHandle>,
    child: molla_sim::runtime::BodyHandle,
) -> JointDesc {
    JointDesc {
        parent,
        child,
        kind: JointType::Revolute,
        frame_parent: Transform::IDENTITY,
        frame_child: Transform::from_translation(Vec3::Y),
        axis: Vec3::Z,
    }
}

#[test]
fn worlds_hold_their_own_gravity() {
    let mut builder = RigidSceneBuilder::new();
    let bodies: Vec<_> = (0..4)
        .map(|w| builder.insert_body(body_in(w, w as Real)).unwrap())
        .collect();
    builder
        .set_world_gravity(WorldId(2), Vec3::new(0.0, 0.0, -3.0))
        .unwrap();
    let mut scene = builder.build().unwrap();
    assert_eq!(scene.world_count(), 4);
    let g = Vec3::new(0.0, -9.81, 0.0);
    let gravity = |scene: &RigidScene| scene.model().gravity.host().unwrap().to_vec();
    assert_eq!(gravity(&scene), vec![g, g, Vec3::new(0.0, 0.0, -3.0), g]);
    let stamp = scene.model_stamp();
    scene
        .set_world_gravity(WorldId(1), Vec3::new(1.0, 0.0, 0.0))
        .unwrap();
    assert_eq!(scene.model_stamp(), stamp);
    assert_eq!(gravity(&scene)[1], Vec3::new(1.0, 0.0, 0.0));
    assert_eq!(gravity(&scene)[0], g);
    assert_eq!(
        scene.body_gravity(bodies[1]).unwrap(),
        Vec3::new(1.0, 0.0, 0.0)
    );
    assert_eq!(scene.world_gravity(WorldId(2)), Vec3::new(0.0, 0.0, -3.0));
    assert_eq!(scene.gravity(), g);
    scene.set_gravity(Vec3::Z).unwrap();
    assert_eq!(gravity(&scene), vec![Vec3::Z; 4]);
    assert_eq!(scene.world_gravity(WorldId(2)), Vec3::Z);
    assert!(scene.set_world_gravity(WorldId::NONE, Vec3::Z).is_err());

    let before = scene.revision();
    assert!(
        scene
            .insert_joint(hinge(Some(bodies[0]), bodies[1]))
            .is_err()
    );
    assert!(
        scene
            .insert_rigid_loop_joint(JointDesc {
                kind: JointType::Ball,
                ..hinge(Some(bodies[2]), bodies[3])
            })
            .is_err()
    );
    assert_eq!(scene.revision(), before);
    let a = scene.insert_joint(hinge(None, bodies[0])).unwrap();
    let b = scene.insert_joint(hinge(None, bodies[1])).unwrap();
    let coupling = JointEquality {
        driver: a,
        polycoef: [0.0, 1.0, 0.0, 0.0, 0.0],
    };
    assert!(scene.set_joint_equality(b, Some(coupling)).is_err());
    assert_eq!(scene.joint_equality(b), None);
}

#[test]
fn joint_equality_and_cable_compile_and_follow_removal() {
    let mut scene = RigidScene::new().unwrap();
    let a = scene.insert_body(body_in(0, 0.0)).unwrap();
    let b = scene.insert_body(body_in(0, 2.0)).unwrap();
    let c = scene.insert_body(body_in(0, 4.0)).unwrap();
    let driver = scene.insert_joint(hinge(None, a)).unwrap();
    let driven = scene.insert_joint(hinge(None, b)).unwrap();
    let cable = scene
        .insert_joint(JointDesc {
            kind: JointType::Cable,
            ..hinge(None, c)
        })
        .unwrap();
    let coupling = JointEquality {
        driver,
        polycoef: [0.0, -2.0, 0.0, 0.0, 0.0],
    };
    scene.set_joint_equality(driven, Some(coupling)).unwrap();
    assert_eq!(scene.joint_equality(driven), Some(coupling));
    assert_eq!(scene.joint_equalities().count(), 1);
    let model = scene.model();
    assert_eq!(model.equality_count, 1);
    assert_eq!(
        model.equality_type.host().unwrap()[0],
        EqualityType::Joint as u32
    );
    assert_eq!(
        model.equality_joint_driven.host().unwrap()[0],
        scene.joint_index(driven).unwrap().0 as i32
    );
    assert_eq!(
        &model.equality_polycoef.host().unwrap()[..5],
        &coupling.polycoef
    );

    let params = CableParams {
        stiffness_linear: 200.0,
        stiffness_bend: 5.0,
        damping_linear: 40.0,
        damping_bend: 1.0,
    };
    assert_eq!(scene.joint_cable(cable).unwrap(), CableParams::default());
    scene.set_joint_cable(cable, params).unwrap();
    assert_eq!(scene.joint_cable(cable).unwrap(), params);
    let j = scene.joint_index(cable).unwrap().index();
    assert_eq!(
        scene.model().joint_type.host().unwrap()[j],
        JointType::Cable as u32
    );
    assert_eq!(
        scene.model().joint_cable_stiffness_linear.host().unwrap()[j],
        200.0
    );
    assert_eq!(
        scene.model().joint_cable_damping_bend.host().unwrap()[j],
        1.0
    );
    assert!(
        scene
            .set_joint_cable(
                cable,
                CableParams {
                    stiffness_linear: -1.0,
                    ..params
                }
            )
            .is_err()
    );
    assert!(scene.set_joint_cable(driver, params).is_err());

    scene.remove_joint(driver).unwrap();
    assert_eq!(scene.joint_equality(driven), None);
    assert_eq!(scene.model().equality_count, 0);
}

#[test]
fn rigid_ball_and_fixed_loops_become_connect_and_weld_rows() {
    let mut scene = RigidScene::new().unwrap();
    let a = scene.insert_body(body_in(0, 0.0)).unwrap();
    let b = scene.insert_body(body_in(0, 1.0)).unwrap();
    let rotation = Quat::from_rotation_x(0.5);
    let ball = scene
        .insert_rigid_loop_joint(JointDesc {
            parent: Some(a),
            child: b,
            kind: JointType::Ball,
            frame_parent: Transform::from_translation(Vec3::X * 0.5),
            frame_child: Transform::from_translation(Vec3::X * -0.5),
            axis: Vec3::X,
        })
        .unwrap();
    scene
        .insert_rigid_loop_joint(JointDesc {
            parent: None,
            child: a,
            kind: JointType::Fixed,
            frame_parent: Transform::new(Vec3::Y, rotation),
            frame_child: Transform::IDENTITY,
            axis: Vec3::X,
        })
        .unwrap();
    let model = scene.model();
    assert_eq!(
        model.equality_type.host().unwrap(),
        &[EqualityType::Connect as u32, EqualityType::Weld as u32]
    );
    assert_eq!(model.equality_body_a.host().unwrap(), &[0, -1]);
    assert_eq!(model.equality_body_b.host().unwrap(), &[1, 0]);
    assert_eq!(model.equality_anchor_a.host().unwrap()[0], Vec3::X * 0.5);
    assert_eq!(model.equality_anchor_b.host().unwrap()[0], Vec3::X * -0.5);
    assert_eq!(
        model.equality_relative_rotation.host().unwrap()[1],
        rotation
    );
    scene.break_joints(&[ball]).unwrap();
    assert_eq!(scene.model().equality_count, 1);
}
