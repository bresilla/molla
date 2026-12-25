//! Box annotations against closed forms: a cube half hidden behind a wall whose edge lies in
//! the camera's vertical midplane has an occlusion ratio of one half, a loose box over its
//! whole silhouette and a tight box over its visible half; 3D bounds carry the body poses.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sensors::{
    CameraChannels, Intrinsics, PixelBox, SensorScene, ShapeLabel, TiledCamera, TiledCameraConfig,
};
use molla_sim::{BodyParams, ModelBuilder};

const BALL: Real = 0.7;

#[test]
#[ignore = "requires GPU"]
fn half_hidden_cube_has_half_occlusion_and_full_loose_box() {
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    let cube = b.add_body(BodyParams::new());
    b.add_shape_box(cube, Vec3::ONE, Transform::IDENTITY)
        .unwrap();
    b.add_shape_box(
        BodyId::NONE,
        Vec3::new(3.0, 6.0, 0.1),
        Transform::from_translation(Vec3::new(-3.0, 0.0, 3.0)),
    )
    .unwrap();
    let ball = b.add_body(BodyParams::new());
    let ball_local = Transform::new(Vec3::new(0.2, 0.0, 0.0), Quat::from_rotation_y(0.4));
    b.add_shape_sphere(ball, BALL, ball_local).unwrap();
    b.add_shape_plane(
        BodyId::NONE,
        Vec3::Z,
        Transform::from_translation(Vec3::new(0.0, 0.0, -20.0)),
    )
    .unwrap();
    let mut model = b.build().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    let ball_pose = Transform::new(Vec3::new(3.0, 2.0, -1.0), Quat::from_rotation_z(0.3));
    state.body_q.host_mut().unwrap()[1] = ball_pose;
    state.upload_to_device(device, queue).unwrap();
    let scene = SensorScene::from_model(&engine, &model, Default::default()).unwrap();
    let config = TiledCameraConfig {
        width: 96,
        height: 72,
        channels: CameraChannels::DEPTH,
        intrinsics: Some(Intrinsics {
            fx: 80.0,
            fy: 80.0,
            cx: 48.0,
            cy: 36.0,
        }),
        max_distance: 100.0,
        ..Default::default()
    };
    let mut camera = TiledCamera::new(&engine, config, 2).unwrap();
    camera
        .set_camera_pose(0, Transform::from_translation(Vec3::new(0.0, 0.0, 10.0)))
        .unwrap();
    camera
        .set_camera_look_at(1, Vec3::new(6.0, 3.0, 9.0), Vec3::ZERO, Vec3::Y)
        .unwrap();
    let labels = [
        ShapeLabel {
            shape_id: 0,
            class_id: 7,
        },
        ShapeLabel {
            shape_id: 1,
            class_id: 3,
        },
        ShapeLabel {
            shape_id: 2,
            class_id: 9,
        },
        ShapeLabel {
            shape_id: 3,
            class_id: 1,
        },
    ];
    let boxes = camera
        .annotate_boxes(&engine, &scene, &state, &labels)
        .unwrap();
    assert_eq!(boxes.len(), 8);
    for (i, entry) in boxes.iter().enumerate() {
        assert_eq!(entry.camera as usize, i / 4);
        assert_eq!(
            (entry.shape_id, entry.class_id),
            (labels[i % 4].shape_id, labels[i % 4].class_id)
        );
        let (Some(tight), Some(loose)) = (entry.tight, entry.loose) else {
            continue;
        };
        assert!(
            tight.pixels <= loose.pixels
                && loose.x_min <= tight.x_min
                && loose.y_min <= tight.y_min
                && tight.x_max <= loose.x_max
                && tight.y_max <= loose.y_max,
            "{entry:?}"
        );
    }

    let cube = boxes[0];
    eprintln!("cube: {cube:?}");
    let rect = |x_min, x_max, pixels| PixelBox {
        x_min,
        y_min: 27,
        x_max,
        y_max: 44,
        pixels,
    };
    assert_eq!(cube.loose, Some(rect(39, 56, 18 * 18)));
    assert_eq!(cube.tight, Some(rect(48, 56, 9 * 18)));
    assert_eq!(cube.occlusion_ratio(), Some(0.5));
    let cube3d = cube.box3d.unwrap();
    assert_eq!((cube3d.min, cube3d.max), (-Vec3::ONE, Vec3::ONE));
    assert!(cube3d.pose.position.length() < 1e-6);

    let wall = boxes[1];
    let wall_tight = wall.tight.unwrap();
    assert_eq!(wall.tight, wall.loose);
    assert_eq!(wall.occlusion_ratio(), Some(0.0));
    assert_eq!((wall_tight.x_min, wall_tight.x_max), (0, 47));
    let wall3d = wall.box3d.unwrap();
    assert!((wall3d.pose.position - Vec3::new(-3.0, 0.0, 3.0)).length() < 1e-6);
    assert_eq!(wall3d.max, Vec3::new(3.0, 6.0, 0.1));

    let ball3d = boxes[2].box3d.unwrap();
    let expected = ball_pose.compose(&ball_local);
    assert!((ball3d.pose.position - expected.position).length() < 1e-5);
    assert!(ball3d.pose.rotation.dot(expected.rotation).abs() > 1.0 - 1e-6);
    assert_eq!(
        (ball3d.min, ball3d.max),
        (Vec3::splat(-BALL), Vec3::splat(BALL))
    );
    let centre = ball3d.corners().iter().fold(Vec3::ZERO, |s, &c| s + c) / 8.0;
    assert!((centre - expected.position).length() < 1e-5);
    assert!(boxes[2].tight.is_some());
    assert_eq!(boxes[2].occlusion_ratio(), Some(0.0));

    let backdrop = boxes[3];
    assert!(backdrop.box3d.is_none());
    let hidden = backdrop.occlusion_ratio().unwrap();
    assert!(
        hidden > 0.05 && hidden < 0.95,
        "backdrop occlusion {hidden}"
    );
    assert_eq!(backdrop.loose.unwrap().pixels, 96 * 72);

    let side = &boxes[4..];
    assert!(side[0].tight.is_some() && side[0].occlusion_ratio().unwrap() < 0.5);

    let duplicate = [labels[0], labels[0]];
    assert!(
        camera
            .annotate_boxes(&engine, &scene, &state, &duplicate)
            .is_err()
    );
    let missing = [ShapeLabel {
        shape_id: 4,
        class_id: 0,
    }];
    assert!(
        camera
            .annotate_boxes(&engine, &scene, &state, &missing)
            .is_err()
    );
    assert!(
        camera
            .annotate_boxes(&engine, &scene, &state, &[])
            .unwrap()
            .is_empty()
    );
}
