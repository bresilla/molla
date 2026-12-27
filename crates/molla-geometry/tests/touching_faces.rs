//! Faces that touch to rounding give their whole contact patch.

use molla_geometry::{CollisionPipeline, ShapePair, pair_contact};
use molla_math::{Transform, Vec3};
use molla_sim::{BodyParams, Contacts, ModelBuilder};

#[path = "touching_faces/scenes.rs"]
mod scenes;

#[test]
fn box_faces_touching_to_rounding_give_four_points() {
    let mut builder = ModelBuilder::new();
    let pairs = scenes::touching_boxes(&mut builder, &[-1e-12, 0.0, 1e-12]);
    let model = builder.build().unwrap();
    let state = model.state().unwrap();
    let mut wrong = Vec::new();
    for pair in &pairs {
        let mut out = Vec::new();
        let [a, b] = pair.shapes.map(|s| s.0);
        pair_contact(&model, &state, ShapePair { a, b }, 0.0, 0.0, &mut out);
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-13;
        let sound = out.iter().all(|c| {
            near(c.separation, pair.gap) && c.depth >= 0.0 && near(c.depth, (-pair.gap).max(0.0))
        });
        if out.len() != 4 || !sound {
            let seen: Vec<_> = out.iter().map(|c| (c.separation, c.depth)).collect();
            wrong.push((&pair.label, seen));
        }
    }
    assert!(wrong.is_empty(), "{} wrong, {:?}", wrong.len(), wrong[0]);
}

#[test]
fn box_faces_apart_by_more_than_rounding_do_not_touch() {
    let mut builder = ModelBuilder::new();
    let pairs = scenes::touching_boxes(&mut builder, &[1e-7]);
    let model = builder.build().unwrap();
    let state = model.state().unwrap();
    for pair in &pairs {
        let mut out = Vec::new();
        let [a, b] = pair.shapes.map(|s| s.0);
        pair_contact(&model, &state, ShapePair { a, b }, 0.0, 0.0, &mut out);
        assert!(out.is_empty(), "{}: {out:?}", pair.label);
    }
}

/// Collides cubes stacked face to face along each axis with no broad-phase margin, at
/// heights whose sums round either way or leave a gap of 1e-12, and requires four points
/// in every neighbouring pair. The last stack's first two faces round to different `f32`.
fn assert_stacks_keep_their_faces(pipeline: impl Fn() -> CollisionPipeline) {
    let gap = 1e-12;
    let split = 0.6 + 0.5 * f64::from(f32::EPSILON) - 0.5 * gap;
    for (axis, gap, start) in [Vec3::X, Vec3::Y, Vec3::Z]
        .into_iter()
        .flat_map(|axis| [(axis, 0.0, 0.0), (axis, gap, 0.0), (axis, gap, split)])
    {
        let mut builder = ModelBuilder::new();
        let count = 12;
        for i in 0..count {
            let at = axis * (start + 0.2 + (0.4 + gap) * i as f64);
            let body = builder.add_body(BodyParams::new().with_position(at));
            builder
                .add_shape_box(body, Vec3::splat(0.2), Transform::IDENTITY)
                .unwrap();
        }
        let mut model = builder.build().unwrap();
        model.contact_margin = 0.0;
        let state = model.state().unwrap();
        let mut contacts = Contacts::with_capacity(128);
        pipeline().collide(&model, &state, &mut contacts).unwrap();
        let n = contacts.count as usize;
        let (a, b) = (
            contacts.a_shape.host().unwrap(),
            contacts.b_shape.host().unwrap(),
        );
        for i in 0..count - 1 {
            let points = (0..n).filter(|&c| (a[c], b[c]) == (i, i + 1)).count();
            assert_eq!(points, 4, "axis {axis:?} gap {gap} start {start} pair {i}");
        }
        assert_eq!(
            n,
            4 * (count as usize - 1),
            "axis {axis:?} gap {gap} start {start}"
        );
    }
}

#[test]
fn every_pair_of_a_touching_stack_is_found_with_four_points() {
    assert_stacks_keep_their_faces(CollisionPipeline::new);
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn the_device_broad_phase_finds_every_pair_of_a_touching_stack() {
    let engine = molla_compute::Engine::new_gpu().unwrap();
    assert_stacks_keep_their_faces(|| {
        let mut pipeline = CollisionPipeline::new();
        pipeline
            .enable_full_gpu_broad_phase(&engine, 64, 256, false)
            .unwrap();
        pipeline
    });
}
