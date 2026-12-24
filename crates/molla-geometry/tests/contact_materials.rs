use molla_geometry::{CollisionPipeline, ShapePair, pair_contact};
use molla_math::{Transform, Vec3};
use molla_sim::{
    BodyParams, CoefficientCombineRule as Rule, ContactMaterial, Contacts, FrictionCoefficients,
    ModelBuilder,
};

#[test]
fn static_dynamic_pairs_resolve_legacy_values_and_survive_generation_and_reduction() {
    for rule in [Rule::Average, Rule::Min, Rule::Multiply, Rule::Max] {
        let mut builder = ModelBuilder::new();
        let a = builder.add_body(BodyParams::new());
        let b = builder.add_body(BodyParams::new().with_position(Vec3::X));
        let sa = builder
            .add_shape_sphere(a, 0.6, Transform::IDENTITY)
            .unwrap();
        let sb = builder
            .add_shape_sphere(b, 0.6, Transform::IDENTITY)
            .unwrap();
        builder.set_shape_material(sa, 0.9, 0.0).unwrap();
        builder.set_shape_material(sb, 0.4, 0.0).unwrap();
        builder
            .set_shape_contact_material(
                sa,
                ContactMaterial {
                    friction: Some(FrictionCoefficients {
                        mu_static: 0.8,
                        mu_dynamic: 0.2,
                    }),
                    friction_combine: rule,
                    ..Default::default()
                },
            )
            .unwrap();
        builder
            .set_shape_contact_material(
                sb,
                ContactMaterial {
                    friction_combine: rule,
                    ..Default::default()
                },
            )
            .unwrap();
        let model = builder.build().unwrap();
        let expected = FrictionCoefficients {
            mu_static: rule.combine(rule, 0.8, 0.4),
            mu_dynamic: rule.combine(rule, 0.2, 0.4),
        };
        assert_eq!(
            model
                .combined_shape_friction_coefficients(sa.index(), sb.index())
                .unwrap(),
            expected
        );
        assert_eq!(
            model
                .combined_shape_friction_coefficients(sb.index(), sa.index())
                .unwrap(),
            expected
        );
        let mut contacts = Contacts::with_capacity(0);
        CollisionPipeline::new()
            .collide(&model, &model.state().unwrap(), &mut contacts)
            .unwrap();
        assert_eq!(contacts.count, 1);
        assert_eq!(
            contacts.static_friction.host().unwrap()[0],
            expected.mu_static
        );
        assert_eq!(contacts.friction.host().unwrap()[0], expected.mu_dynamic);
    }
}

#[test]
fn invalid_friction_pairs_and_combination_overflow_fail_explicitly() {
    for pair in [
        FrictionCoefficients {
            mu_static: 0.2,
            mu_dynamic: 0.4,
        },
        FrictionCoefficients {
            mu_static: -1.0,
            mu_dynamic: 0.0,
        },
        FrictionCoefficients {
            mu_static: f64::INFINITY,
            mu_dynamic: 0.0,
        },
        FrictionCoefficients {
            mu_static: 0.2,
            mu_dynamic: f64::NAN,
        },
    ] {
        assert!(pair.validate().is_err());
    }
    let mut builder = ModelBuilder::new();
    let a = builder.add_body(BodyParams::new());
    let sa = builder
        .add_shape_sphere(a, 0.6, Transform::IDENTITY)
        .unwrap();
    builder
        .set_shape_contact_material(
            sa,
            ContactMaterial {
                friction: Some(FrictionCoefficients::uniform(1e200)),
                friction_combine: Rule::Multiply,
                ..Default::default()
            },
        )
        .unwrap();
    let b = builder.add_body(BodyParams::new().with_position(Vec3::X));
    let sb = builder
        .add_shape_sphere(b, 0.6, Transform::IDENTITY)
        .unwrap();
    builder
        .set_shape_contact_material(
            sb,
            ContactMaterial {
                friction: Some(FrictionCoefficients::uniform(1e200)),
                friction_combine: Rule::Multiply,
                ..Default::default()
            },
        )
        .unwrap();
    let model = builder.build().unwrap();
    assert!(
        model
            .combined_shape_friction_coefficients(sa.index(), sa.index())
            .is_err()
    );
    assert!(
        CollisionPipeline::new()
            .collide(
                &model,
                &model.state().unwrap(),
                &mut Contacts::with_capacity(0)
            )
            .is_err()
    );
}

#[test]
fn friction_combine_priority_is_symmetric_and_matches_narrow_phase() {
    let rules = [Rule::Average, Rule::Min, Rule::Multiply, Rule::Max];
    for a in rules {
        for b in rules {
            let expected = match a.max(b) {
                Rule::Average => 0.5,
                Rule::Min => 0.2,
                Rule::Multiply => 0.16,
                Rule::Max => 0.8,
            };
            assert!((a.combine(b, 0.2, 0.8) - expected).abs() < 1e-12);
            let mut builder = ModelBuilder::new();
            let ba = builder.add_body(BodyParams::new());
            let bb = builder.add_body(BodyParams::new().with_position(Vec3::X));
            let sa = builder
                .add_shape_sphere(ba, 0.6, Transform::IDENTITY)
                .unwrap();
            let sb = builder
                .add_shape_sphere(bb, 0.6, Transform::IDENTITY)
                .unwrap();
            builder.set_shape_material(sa, 0.2, 0.0).unwrap();
            builder.set_shape_material(sb, 0.8, 0.0).unwrap();
            builder
                .set_shape_contact_material(
                    sa,
                    ContactMaterial {
                        friction_combine: a,
                        ..ContactMaterial::default()
                    },
                )
                .unwrap();
            builder
                .set_shape_contact_material(
                    sb,
                    ContactMaterial {
                        friction_combine: b,
                        ..ContactMaterial::default()
                    },
                )
                .unwrap();
            let model = builder.build().unwrap();
            let state = model.state().unwrap();
            let mut manifold = Vec::new();
            pair_contact(
                &model,
                &state,
                ShapePair { a: sa.0, b: sb.0 },
                0.5,
                0.0,
                &mut manifold,
            );
            assert!((manifold[0].friction - expected).abs() < 1e-12);
            let mut contacts = Contacts::with_capacity(0);
            CollisionPipeline::new()
                .collide(&model, &state, &mut contacts)
                .unwrap();
            assert!((contacts.friction.host().unwrap()[0] - expected).abs() < 1e-12);
            assert_eq!(contacts.a_shape.host().unwrap()[0], sa.0);
            assert_eq!(contacts.b_shape.host().unwrap()[0], sb.0);
        }
    }
}

#[test]
fn membership_and_filter_are_checked_in_both_directions_using_all_32_bits() {
    for filter_b in [0, 1] {
        let mut builder = ModelBuilder::new();
        let a = builder.add_body(BodyParams::new());
        let b = builder.add_body(BodyParams::new());
        let sa = builder
            .add_shape_sphere(a, 0.5, Transform::IDENTITY)
            .unwrap();
        let sb = builder
            .add_shape_sphere(b, 0.5, Transform::IDENTITY)
            .unwrap();
        builder.set_shape_collision_groups(sa, 1, 1 << 31).unwrap();
        builder
            .set_shape_collision_groups(sb, 1 << 31, filter_b)
            .unwrap();
        let model = builder.build().unwrap();
        let mut contacts = Contacts::with_capacity(0);
        let count = CollisionPipeline::new()
            .collide(&model, &model.state().unwrap(), &mut contacts)
            .unwrap();
        assert_eq!(count, filter_b as usize);
    }
}

#[test]
fn callback_removes_only_selected_body_pairs_before_narrow_phase() {
    let mut builder = ModelBuilder::new();
    let bodies: Vec<_> = (0..3)
        .map(|_| builder.add_body(BodyParams::new()))
        .collect();
    for &body in &bodies {
        builder
            .add_shape_sphere(body, 0.5, Transform::IDENTITY)
            .unwrap();
    }
    let model = builder.build().unwrap();
    let mut pipeline = CollisionPipeline::new();
    let mut contacts = Contacts::with_capacity(0);
    pipeline
        .collide_filtered(&model, &model.state().unwrap(), &mut contacts, |a, b| {
            a == Some(bodies[0]) && b == Some(bodies[1])
        })
        .unwrap();
    assert_eq!(contacts.count, 2);
    assert_eq!(pipeline.last_narrow_phase_pairs(), 2);
    pipeline
        .collide_filtered(&model, &model.state().unwrap(), &mut contacts, |_, _| true)
        .unwrap();
    assert_eq!(contacts.count, 0);
    assert_eq!(pipeline.last_narrow_phase_pairs(), 0);
}

#[test]
fn sensors_are_opt_in_to_contact_generation() {
    let mut builder = ModelBuilder::new();
    let a = builder.add_body(BodyParams::new());
    let b = builder.add_body(BodyParams::new());
    let sa = builder
        .add_shape_sphere(a, 0.5, Transform::IDENTITY)
        .unwrap();
    builder
        .add_shape_sphere(b, 0.5, Transform::IDENTITY)
        .unwrap();
    builder
        .set_shape_flags(
            sa,
            molla_sim::ShapeFlags::COLLIDES | molla_sim::ShapeFlags::SENSOR,
        )
        .unwrap();
    let model = builder.build().unwrap();
    let state = model.state().unwrap();
    let mut contacts = Contacts::with_capacity(0);
    assert_eq!(
        CollisionPipeline::new()
            .collide(&model, &state, &mut contacts)
            .unwrap(),
        0
    );
    assert_eq!(
        molla_geometry::collide(&model, &state, &mut contacts, &mut Vec::new()).unwrap(),
        0
    );
    assert_eq!(
        CollisionPipeline::new()
            .with_sensor_overlaps(true)
            .collide(&model, &state, &mut contacts)
            .unwrap(),
        1
    );
}
