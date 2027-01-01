//! Kernels on models with arrays that have no elements, and on models with stale arrays.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, Result};
use molla_kernels::{JacobianKernel, JacobianRequest, MassMatrixKernel, RaycastKernel};
use molla_math::{Real, Transform, Vec3};
use molla_sim::{BodyParams, Model, ModelBuilder, State};
use molla_storage::{Buffer, BufferUsage};

/// Two links in a row on the world, joined by fixed joints or by hinges.
fn arm(engine: &Engine, hinges: bool) -> (Model, State) {
    let mut builder = ModelBuilder::new();
    builder.begin_articulation();
    let mut parent = BodyId::NONE;
    for _ in 0..2 {
        let link = builder.add_body(BodyParams::new());
        let offset = Transform::from_translation(Vec3::X);
        if hinges {
            builder.add_joint_revolute(parent, link, offset, Transform::IDENTITY, Vec3::Z)
        } else {
            builder.add_joint_fixed(parent, link, offset, Transform::IDENTITY)
        }
        .unwrap();
        parent = link;
    }
    let mut model = builder.build().unwrap();
    let mut state = model.state().unwrap();
    upload(engine, &mut model);
    state
        .upload_to_device(engine.device().unwrap(), engine.queue().unwrap())
        .unwrap();
    (model, state)
}

fn upload(engine: &Engine, model: &mut Model) {
    model
        .upload_to_device(engine.device().unwrap(), engine.queue().unwrap())
        .unwrap();
}

fn mass(engine: &Engine, model: &Model, state: &State) -> Result<Vec<f32>> {
    let kernel = MassMatrixKernel::new(engine, model)?;
    let out = kernel.create_output_buffer(engine.device().unwrap());
    kernel.dispatch(engine, model, state, &out)?;
    kernel.read_back(engine, &out)
}

fn jacobian(engine: &Engine, model: &Model, state: &State) -> Result<Vec<f32>> {
    let kernel = JacobianKernel::new(engine, model)?;
    let len = 6 * kernel.dof_width(0);
    let out = kernel.create_output_buffer(engine.device().unwrap(), len);
    let request = JacobianRequest {
        articulation: 0,
        target_body: 1,
        output_offset: 0,
        body_q_offset: 0,
        point_local: [0.0; 4],
    };
    kernel.dispatch(engine, model, state, &[request], &out)?;
    kernel.read_back(engine, &out, len)
}

#[test]
#[ignore = "requires GPU"]
fn a_robot_with_only_fixed_joints_has_no_response() {
    let engine = Engine::new_gpu().expect("GPU required");
    let (model, state) = arm(&engine, false);
    assert_eq!((model.body_count, model.joint_dof_total), (2, 0));
    assert_eq!(
        mass(&engine, &model, &state).unwrap_or_else(|e| panic!("mass: {e}")),
        [0.0]
    );
    assert_eq!(
        jacobian(&engine, &model, &state).unwrap_or_else(|e| panic!("jacobian: {e}")),
        [0.0]
    );
}

#[test]
#[ignore = "requires GPU"]
fn stale_joint_arrays_are_refused_until_uploaded() {
    let engine = Engine::new_gpu().expect("GPU required");
    let (mut model, state) = arm(&engine, true);
    assert_eq!(mass(&engine, &model, &state).unwrap().len(), 4);
    assert_eq!(jacobian(&engine, &model, &state).unwrap().len(), 12);
    for array in ["lower", "upper", "armature"] {
        let buffer = match array {
            "lower" => &mut model.joint_limit_lower,
            "upper" => &mut model.joint_limit_upper,
            _ => &mut model.joint_armature,
        };
        buffer.host_mut().unwrap();
        assert!(mass(&engine, &model, &state).is_err(), "mass, {array}");
        assert_eq!(
            jacobian(&engine, &model, &state).is_err(),
            array != "armature",
            "jacobian, {array}"
        );
        upload(&engine, &mut model);
        assert!(mass(&engine, &model, &state).is_ok(), "mass, {array}");
        assert!(
            jacobian(&engine, &model, &state).is_ok(),
            "jacobian, {array}"
        );
    }
}

/// One ray down the z axis from 5 m: hit distance and shape.
fn cast(engine: &Engine, model: &Model) -> Result<(Real, i32)> {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let vector = |v| Buffer::from_vec(vec![v], BufferUsage::StorageReadWrite);
    let mut origin = vector(Vec3::Z * 5.0);
    let mut direction = vector(-Vec3::Z);
    let (mut point, mut normal) = (vector(Vec3::ZERO), vector(Vec3::ZERO));
    let mut t = Buffer::from_vec(vec![0.0], BufferUsage::StorageReadWrite);
    let mut shape = Buffer::from_vec(vec![0], BufferUsage::StorageReadWrite);
    for buffer in [&mut origin, &mut direction, &mut point, &mut normal] {
        buffer.ensure_device(device)?;
        buffer.upload(queue)?;
    }
    t.ensure_device(device)?;
    shape.ensure_device(device)?;
    RaycastKernel::new(device).dispatch(
        device,
        queue,
        model,
        1,
        &origin,
        &direction,
        &mut t,
        &mut shape,
        &mut point,
        &mut normal,
        100.0,
    )?;
    t.download(device, queue)?;
    shape.download(device, queue)?;
    Ok((t.host()?[0], shape.host()?[0]))
}

#[test]
#[ignore = "requires GPU"]
fn rays_cross_worlds_without_bodies_and_without_shapes() {
    let engine = Engine::new_gpu().expect("GPU required");
    let mut model = ModelBuilder::new().build().unwrap();
    upload(&engine, &mut model);
    assert_eq!(
        cast(&engine, &model)
            .unwrap_or_else(|e| panic!("empty: {e}"))
            .1,
        -1
    );

    let mut builder = ModelBuilder::new();
    builder
        .add_shape_sphere(BodyId::NONE, 1.0, Transform::IDENTITY)
        .unwrap();
    let mut model = builder.build().unwrap();
    upload(&engine, &mut model);
    let (t, shape) = cast(&engine, &model).unwrap_or_else(|e| panic!("no bodies: {e}"));
    assert_eq!(shape, 0);
    assert!((t - 4.0).abs() < 1e-5, "{t}");
}

#[test]
#[ignore = "requires GPU"]
fn stale_shape_and_body_arrays_are_refused_until_uploaded() {
    let engine = Engine::new_gpu().expect("GPU required");
    let mut builder = ModelBuilder::new();
    let body = builder.add_body(BodyParams::new());
    builder
        .add_shape_sphere(body, 1.0, Transform::IDENTITY)
        .unwrap();
    let mut model = builder.build().unwrap();
    upload(&engine, &mut model);
    assert_eq!(cast(&engine, &model).unwrap().1, 0);
    for array in 0..6 {
        match array {
            0 => {
                model.shape_geom_kind.host_mut().unwrap();
            }
            1 => {
                model.shape_geom_data.host_mut().unwrap();
            }
            2 => {
                model.shape_body.host_mut().unwrap();
            }
            3 => {
                model.shape_transform.host_mut().unwrap();
            }
            4 => {
                model.body_world.host_mut().unwrap();
            }
            _ => {
                model.initial_body_q.host_mut().unwrap();
            }
        }
        assert!(cast(&engine, &model).is_err(), "array {array}");
        upload(&engine, &mut model);
        assert_eq!(cast(&engine, &model).unwrap().1, 0, "array {array}");
    }
}
