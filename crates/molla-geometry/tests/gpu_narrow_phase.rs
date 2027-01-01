//! Stage 15 — geometry-owned GPU narrow-phase tests. Runs EPA and
//! mesh-BVH ray-cast on the device and compares against the CPU reference.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_geometry::{
    EPA_OUT_STRIDE, EPA_STATUS_FALLBACK, EPA_STATUS_OK, EPA_STATUS_UNCONVERGED, EpaKernel,
    GJK_SIMPLEX_STRIDE, GjkKernel, GjkResult, MeshBvh, MeshBvhGpu, MeshBvhRaycastKernel,
    decode_epa_out, epa as cpu_epa, gjk as cpu_gjk, shape_world_transform,
};
use molla_math::{Mat3, Quat, Real, SpatialInertia, Transform, Vec3 as V3};
use molla_sim::{BodyParams, ModelBuilder, ShapeGeometry};
use molla_storage::{Buffer, BufferUsage};

fn upload_body_q(
    state: &molla_sim::State,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Buffer<Transform> {
    let mut buf = Buffer::from_vec(state.body_q.host().unwrap().to_vec(), BufferUsage::Storage);
    buf.ensure_device(device).unwrap();
    buf.upload(queue).unwrap();
    buf
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn gpu_epa_box_box_matches_cpu_within_1mm() {
    // Two unit-half boxes, the second offset by 1.5 along +X (overlap 0.5).
    let mut b = ModelBuilder::new();
    let mass = 1.0;
    let inertia = Mat3::IDENTITY;
    let body_a = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass,
                com: V3::ZERO,
                inertia,
            })
            .with_position(V3::ZERO),
    );
    let sa = b
        .add_shape_box(body_a, V3::splat(1.0), Transform::IDENTITY)
        .unwrap();
    let body_b = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass,
                com: V3::ZERO,
                inertia,
            })
            .with_position(V3::new(1.5, 0.0, 0.0)),
    );
    let sb = b
        .add_shape_box(body_b, V3::splat(1.0), Transform::IDENTITY)
        .unwrap();
    let mut model = b.build().unwrap();

    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    let state = model.state().unwrap();
    let body_q_buf = upload_body_q(&state, &device, &queue);

    // CPU EPA baseline.
    let xf_a = shape_world_transform(&model, &state, sa.index());
    let xf_b = shape_world_transform(&model, &state, sb.index());
    let geom_a = ShapeGeometry::Box {
        half_extents: V3::splat(1.0),
    };
    let geom_b = ShapeGeometry::Box {
        half_extents: V3::splat(1.0),
    };
    let simplex = match cpu_gjk(geom_a, &xf_a, geom_b, &xf_b) {
        GjkResult::Overlap(s) => s,
        _ => panic!("expected overlap on CPU GJK"),
    };
    let cpu_contact = cpu_epa(geom_a, &xf_a, geom_b, &xf_b, &simplex).expect("cpu epa");

    // GPU GJK + EPA.
    let gjk_kernel = GjkKernel::new(&device);
    let epa_kernel = EpaKernel::new(&device);
    let pair_count = 1usize;
    let (mut pair_a, mut pair_b, mut overlap) =
        GjkKernel::alloc_io(&device, &queue, pair_count).unwrap();
    let mut simplex_buf = GjkKernel::alloc_simplex(&device, &queue, pair_count).unwrap();
    let mut epa_out = EpaKernel::alloc_out(&device, &queue, pair_count).unwrap();
    {
        pair_a.host_mut().unwrap()[0] = sa.index() as u32;
        pair_b.host_mut().unwrap()[0] = sb.index() as u32;
    }
    pair_a.upload(&queue).unwrap();
    pair_b.upload(&queue).unwrap();
    gjk_kernel
        .dispatch_with_simplex(
            &device,
            &queue,
            &model,
            body_q_buf.device_buffer().unwrap(),
            &pair_a,
            &pair_b,
            &mut overlap,
            &mut simplex_buf,
            pair_count as u32,
        )
        .unwrap();
    overlap.download(&device, &queue).unwrap();
    assert_eq!(overlap.host().unwrap()[0], 1, "GJK should report overlap");

    epa_kernel
        .dispatch(
            &device,
            &queue,
            &model,
            body_q_buf.device_buffer().unwrap(),
            &pair_a,
            &pair_b,
            &overlap,
            &simplex_buf,
            &mut epa_out,
            pair_count as u32,
        )
        .unwrap();
    epa_out.download(&device, &queue).unwrap();
    let host = epa_out.host().unwrap();
    let res = decode_epa_out(host, pair_count);
    let r = res[0];
    eprintln!(
        "CPU: depth={:.4} normal={:?}; GPU: status={} depth={:.4} normal={:?}",
        cpu_contact.depth, cpu_contact.normal, r.status, r.depth, r.normal
    );
    assert_eq!(r.status, EPA_STATUS_OK, "GPU EPA should succeed");
    let depth_err = (r.depth as Real - cpu_contact.depth).abs();
    let normal_err = (r.normal - cpu_contact.normal).length();
    assert!(
        depth_err < 1e-3,
        "depth diff: {} (cpu={}, gpu={})",
        depth_err,
        cpu_contact.depth,
        r.depth
    );
    assert!(
        normal_err < 1e-2,
        "normal diff: {} (cpu={:?}, gpu={:?})",
        normal_err,
        cpu_contact.normal,
        r.normal
    );
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn gpu_epa_axis_aligned_boxes_keep_the_face_normal() {
    let mut b = ModelBuilder::new();
    let mut pairs = Vec::new();
    let offsets = [-1.875, -1.125, -1.0, -0.5, 0.0, 0.5, 1.0, 1.125, 1.875];
    for up in [V3::X, V3::Y, V3::Z] {
        let (side, other) = (V3::new(up.y, up.z, up.x), V3::new(up.z, up.x, up.y));
        for k in [4, 8, 12] {
            let depth = (2.0 as Real).powi(-k);
            for u in offsets {
                for v in offsets {
                    let lower = b.add_body(BodyParams::new());
                    let upper = b.add_body(
                        BodyParams::new().with_position(up * (2.0 - depth) + side * u + other * v),
                    );
                    let sa = b
                        .add_shape_box(lower, V3::ONE, Transform::IDENTITY)
                        .unwrap();
                    let sb = b
                        .add_shape_box(upper, V3::ONE, Transform::IDENTITY)
                        .unwrap();
                    pairs.push((sa.index() as u32, sb.index() as u32, up, depth));
                }
            }
        }
    }
    let mut model = b.build().unwrap();
    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    let state = model.state().unwrap();
    let body_q_buf = upload_body_q(&state, &device, &queue);
    let gjk_kernel = GjkKernel::new(&device);
    let epa_kernel = EpaKernel::new(&device);
    let pair_count = pairs.len();
    let (mut pair_a, mut pair_b, mut overlap) =
        GjkKernel::alloc_io(&device, &queue, pair_count).unwrap();
    let mut simplex_buf = GjkKernel::alloc_simplex(&device, &queue, pair_count).unwrap();
    let mut epa_out = EpaKernel::alloc_out(&device, &queue, pair_count).unwrap();
    for (i, &(sa, sb, ..)) in pairs.iter().enumerate() {
        pair_a.host_mut().unwrap()[i] = sa;
        pair_b.host_mut().unwrap()[i] = sb;
    }
    pair_a.upload(&queue).unwrap();
    pair_b.upload(&queue).unwrap();
    gjk_kernel
        .dispatch_with_simplex(
            &device,
            &queue,
            &model,
            body_q_buf.device_buffer().unwrap(),
            &pair_a,
            &pair_b,
            &mut overlap,
            &mut simplex_buf,
            pair_count as u32,
        )
        .unwrap();
    epa_kernel
        .dispatch(
            &device,
            &queue,
            &model,
            body_q_buf.device_buffer().unwrap(),
            &pair_a,
            &pair_b,
            &overlap,
            &simplex_buf,
            &mut epa_out,
            pair_count as u32,
        )
        .unwrap();
    overlap.download(&device, &queue).unwrap();
    epa_out.download(&device, &queue).unwrap();
    let results = decode_epa_out(epa_out.host().unwrap(), pair_count);
    let geom = ShapeGeometry::Box {
        half_extents: V3::ONE,
    };
    for (i, &(sa, sb, up, depth)) in pairs.iter().enumerate() {
        let xf_a = shape_world_transform(&model, &state, sa as usize);
        let xf_b = shape_world_transform(&model, &state, sb as usize);
        let GjkResult::Overlap(simplex) = cpu_gjk(geom, &xf_a, geom, &xf_b) else {
            panic!("pair {i}: CPU GJK disjoint");
        };
        let cpu = cpu_epa(geom, &xf_a, geom, &xf_b, &simplex).unwrap();
        assert!((cpu.normal - up).length() < 1e-12, "pair {i}: cpu {cpu:?}");
        assert!((cpu.depth - depth).abs() < 1e-12, "pair {i}: cpu {cpu:?}");
        let gpu = results[i];
        assert_eq!(overlap.host().unwrap()[i], 1, "pair {i}");
        assert_eq!(gpu.status, EPA_STATUS_OK, "pair {i}");
        assert!(
            (gpu.normal - up).length() < 1e-5,
            "pair {i} {xf_b:?}: gpu {:?}",
            gpu.normal
        );
        assert!(
            (gpu.depth as Real - depth).abs() < 1e-6,
            "pair {i}: gpu {}",
            gpu.depth
        );
    }
}

struct Seed {
    label: &'static str,
    lower: V3,
    upper: V3,
    support: Vec<(V3, V3)>,
    depth: Real,
}

fn seeded_epa(seeds: &[Seed]) -> Vec<molla_geometry::EpaPairResult> {
    let mut b = ModelBuilder::new();
    let mut pairs = Vec::new();
    for seed in seeds {
        let lower = b.add_body(BodyParams::new().with_position(seed.lower));
        let upper = b.add_body(BodyParams::new().with_position(seed.upper));
        let sa = b
            .add_shape_box(lower, V3::ONE, Transform::IDENTITY)
            .unwrap();
        let sb = b
            .add_shape_box(upper, V3::ONE, Transform::IDENTITY)
            .unwrap();
        pairs.push((sa.index() as u32, sb.index() as u32));
    }
    let mut model = b.build().unwrap();
    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    let state = model.state().unwrap();
    let body_q_buf = upload_body_q(&state, &device, &queue);
    let count = seeds.len();
    let mut lanes = vec![[0.0_f32; 4]; count * GJK_SIMPLEX_STRIDE];
    for (i, seed) in seeds.iter().enumerate() {
        let base = i * GJK_SIMPLEX_STRIDE;
        for (k, &(a, b)) in seed.support.iter().enumerate() {
            for (lane, v) in [a - b, a, b].into_iter().enumerate() {
                lanes[base + 3 * k + lane] = [v.x as f32, v.y as f32, v.z as f32, 0.0];
            }
        }
        lanes[base + 2][3] = seed.support.len() as f32;
    }
    let (mut pair_a, mut pair_b, mut overlap) =
        GjkKernel::alloc_io(&device, &queue, count).unwrap();
    let simplex_buf = GjkKernel::alloc_simplex(&device, &queue, count).unwrap();
    let mut epa_out = EpaKernel::alloc_out(&device, &queue, count).unwrap();
    for (i, &(sa, sb)) in pairs.iter().enumerate() {
        pair_a.host_mut().unwrap()[i] = sa;
        pair_b.host_mut().unwrap()[i] = sb;
        overlap.host_mut().unwrap()[i] = 1;
    }
    pair_a.upload(&queue).unwrap();
    pair_b.upload(&queue).unwrap();
    overlap.upload(&queue).unwrap();
    queue.write_buffer(
        simplex_buf.device_buffer().unwrap(),
        0,
        bytemuck::cast_slice(&lanes),
    );
    EpaKernel::new(&device)
        .dispatch(
            &device,
            &queue,
            &model,
            body_q_buf.device_buffer().unwrap(),
            &pair_a,
            &pair_b,
            &overlap,
            &simplex_buf,
            &mut epa_out,
            count as u32,
        )
        .unwrap();
    epa_out.download(&device, &queue).unwrap();
    decode_epa_out(epa_out.host().unwrap(), count)
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn gpu_epa_from_crafted_seeds_finds_the_face_normal() {
    let tiny = (2.0 as Real).powi(-22);
    let planar = |lift: V3| {
        vec![
            (V3::new(0.125, 1.0, 1.0), V3::new(1.0, 1.0, 0.9375) + lift),
            (V3::new(2.125, 1.0, -1.0), V3::new(-1.0, 1.0, 2.9375) + lift),
            (V3::new(2.125, 1.0, 1.0), V3::new(-1.0, 1.0, 0.9375) + lift),
            (V3::new(1.125, -1.0, 0.0), V3::new(0.0, 1.0, 1.9375) + lift),
        ]
    };
    let seeds = [
        Seed {
            label: "coplanar supports",
            lower: V3::new(1.125, 0.0, 0.0),
            upper: V3::new(0.0, 0.0, 1.9375),
            support: planar(V3::ZERO),
            depth: 0.0625,
        },
        Seed {
            label: "origin just outside a touching seed",
            lower: V3::new(1.125, 0.0, 0.0),
            upper: V3::new(0.0, tiny, 2.0),
            support: planar(V3::new(0.0, tiny, 0.0625)),
            depth: 0.0,
        },
    ];
    for (seed, gpu) in seeds.iter().zip(seeded_epa(&seeds)) {
        assert_eq!(gpu.status, EPA_STATUS_OK, "{}", seed.label);
        assert!(
            (gpu.normal - V3::Z).length() < 1e-5,
            "{}: {:?}",
            seed.label,
            gpu.normal
        );
        assert!(
            (gpu.depth as Real - seed.depth).abs() < 1e-6,
            "{}: {}",
            seed.label,
            gpu.depth
        );
    }
}
/// Device GJK then EPA on `pairs` of `model`: the overlap flags and the
/// decoded EPA results.
fn device_gjk_epa(
    mut model: molla_sim::Model,
    pairs: &[(u32, u32)],
) -> (Vec<u32>, Vec<molla_geometry::EpaPairResult>) {
    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    let state = model.state().unwrap();
    let body_q_buf = upload_body_q(&state, &device, &queue);
    let count = pairs.len();
    let (mut pair_a, mut pair_b, mut overlap) =
        GjkKernel::alloc_io(&device, &queue, count).unwrap();
    let mut simplex_buf = GjkKernel::alloc_simplex(&device, &queue, count).unwrap();
    let mut epa_out = EpaKernel::alloc_out(&device, &queue, count).unwrap();
    for (i, &(sa, sb)) in pairs.iter().enumerate() {
        pair_a.host_mut().unwrap()[i] = sa;
        pair_b.host_mut().unwrap()[i] = sb;
    }
    pair_a.upload(&queue).unwrap();
    pair_b.upload(&queue).unwrap();
    let poses = body_q_buf.device_buffer().unwrap();
    GjkKernel::new(&device)
        .dispatch_with_simplex(
            &device,
            &queue,
            &model,
            poses,
            &pair_a,
            &pair_b,
            &mut overlap,
            &mut simplex_buf,
            count as u32,
        )
        .unwrap();
    EpaKernel::new(&device)
        .dispatch(
            &device,
            &queue,
            &model,
            poses,
            &pair_a,
            &pair_b,
            &overlap,
            &simplex_buf,
            &mut epa_out,
            count as u32,
        )
        .unwrap();
    overlap.download(&device, &queue).unwrap();
    epa_out.download(&device, &queue).unwrap();
    (
        overlap.host().unwrap().to_vec(),
        decode_epa_out(epa_out.host().unwrap(), count),
    )
}

/// Running-bond bricks 5.76e-5 into each other along their shared face,
/// each turned by up to 3e-5 rad: device EPA either finds that face or
/// leaves the pair unconverged, and never claims another face.
#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn gpu_epa_running_bond_bricks_claim_only_their_shared_face() {
    let half = V3::new(0.075, 0.075, 0.15);
    let mut b = ModelBuilder::new();
    let mut pairs = Vec::new();
    for k in 0..64 {
        let t = k as Real * 0.37;
        let turn = |s: Real| {
            Quat::from_rotation_x(3e-5 * (s * t).sin())
                * Quat::from_rotation_y(3e-5 * (1.3 * s * t).cos())
                * Quat::from_rotation_z(3e-5 * (0.7 * s * t).sin())
        };
        let lower = b.add_body(
            BodyParams::new().with_pose(Transform::new(V3::new(0.075, 0.225, -0.912), turn(1.0))),
        );
        let upper = b.add_body(BodyParams::new().with_pose(Transform::new(
            V3::new(0.075, 0.375 - 5.76e-5, -0.76),
            turn(-1.0),
        )));
        let sa = b.add_shape_box(lower, half, Transform::IDENTITY).unwrap();
        let sb = b.add_shape_box(upper, half, Transform::IDENTITY).unwrap();
        pairs.push((sa.index() as u32, sb.index() as u32));
    }
    let (overlap, results) = device_gjk_epa(b.build().unwrap(), &pairs);
    let mut unconverged = 0;
    for (i, gpu) in results.iter().enumerate() {
        assert_eq!(overlap[i], 1, "pair {i}");
        if gpu.status == EPA_STATUS_UNCONVERGED {
            unconverged += 1;
            continue;
        }
        assert_eq!(gpu.status, EPA_STATUS_OK, "pair {i}");
        assert!(
            (gpu.normal - V3::Y).length() < 1e-3,
            "pair {i}: {:?}",
            gpu.normal
        );
    }
    eprintln!("unconverged {unconverged} of {}", pairs.len());
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn gpu_epa_capsule_box_falls_back_for_degenerate_simplex() {
    // Engineered case: capsule whose centre coincides with the box
    // centre (depth >= half_extent). EPA should produce a valid
    // contact OR signal fallback when the symmetric simplex degenerates.
    let mut b = ModelBuilder::new();
    let mass = 1.0;
    let inertia = Mat3::IDENTITY;
    let body_a = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass,
                com: V3::ZERO,
                inertia,
            })
            .with_position(V3::ZERO),
    );
    let sa = b
        .add_shape_capsule(body_a, 0.4, 0.3, Transform::IDENTITY)
        .unwrap();
    let body_b = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass,
                com: V3::ZERO,
                inertia,
            })
            .with_position(V3::ZERO),
    );
    let sb = b
        .add_shape_box(body_b, V3::splat(0.5), Transform::IDENTITY)
        .unwrap();
    let mut model = b.build().unwrap();

    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    let state = model.state().unwrap();
    let body_q_buf = upload_body_q(&state, &device, &queue);

    let gjk_kernel = GjkKernel::new(&device);
    let epa_kernel = EpaKernel::new(&device);
    let pair_count = 1usize;
    let (mut pair_a, mut pair_b, mut overlap) =
        GjkKernel::alloc_io(&device, &queue, pair_count).unwrap();
    let mut simplex_buf = GjkKernel::alloc_simplex(&device, &queue, pair_count).unwrap();
    let mut epa_out = EpaKernel::alloc_out(&device, &queue, pair_count).unwrap();
    {
        pair_a.host_mut().unwrap()[0] = sa.index() as u32;
        pair_b.host_mut().unwrap()[0] = sb.index() as u32;
    }
    pair_a.upload(&queue).unwrap();
    pair_b.upload(&queue).unwrap();
    gjk_kernel
        .dispatch_with_simplex(
            &device,
            &queue,
            &model,
            body_q_buf.device_buffer().unwrap(),
            &pair_a,
            &pair_b,
            &mut overlap,
            &mut simplex_buf,
            pair_count as u32,
        )
        .unwrap();
    epa_kernel
        .dispatch(
            &device,
            &queue,
            &model,
            body_q_buf.device_buffer().unwrap(),
            &pair_a,
            &pair_b,
            &overlap,
            &simplex_buf,
            &mut epa_out,
            pair_count as u32,
        )
        .unwrap();
    overlap.download(&device, &queue).unwrap();
    let ov = overlap.host().unwrap()[0];
    epa_out.download(&device, &queue).unwrap();
    let host = epa_out.host().unwrap();
    let res = decode_epa_out(host, pair_count);
    let r = res[0];
    eprintln!(
        "capsule-box overlap={ov} status={} depth={} normal={:?}",
        r.status, r.depth, r.normal
    );
    // Either a valid contact (kernel converged) OR fallback (host CPU
    // EPA picks it up). Both are acceptable — what matters is no
    // garbage / no infinite loop.
    assert!(r.status == EPA_STATUS_OK || r.status == EPA_STATUS_FALLBACK);
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn gpu_mesh_bvh_raycast_hits_unit_cube_face() {
    // 12-tri unit cube centred at origin, ray from (-2, 0, 0) along +X.
    let v = vec![
        V3::new(-0.5, -0.5, -0.5),
        V3::new(0.5, -0.5, -0.5),
        V3::new(0.5, 0.5, -0.5),
        V3::new(-0.5, 0.5, -0.5),
        V3::new(-0.5, -0.5, 0.5),
        V3::new(0.5, -0.5, 0.5),
        V3::new(0.5, 0.5, 0.5),
        V3::new(-0.5, 0.5, 0.5),
    ];
    let i = vec![
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 7, 6],
        [0, 4, 5],
        [0, 5, 1],
        [3, 2, 6],
        [3, 6, 7],
        [0, 3, 7],
        [0, 7, 4],
        [1, 5, 6],
        [1, 6, 2],
    ];
    let bvh = MeshBvh::build(&v, &i, 4);

    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    let mesh_gpu = MeshBvhGpu::upload(&device, &queue, &bvh, &v, &i).unwrap();
    let kernel = MeshBvhRaycastKernel::new(&device);

    let ray_count = 1usize;
    let mut origin = Buffer::from_vec(vec![V3::new(-2.0, 0.0, 0.0)], BufferUsage::Storage);
    let mut dir = Buffer::from_vec(vec![V3::X], BufferUsage::Storage);
    origin.ensure_device(&device).unwrap();
    dir.ensure_device(&device).unwrap();
    origin.upload(&queue).unwrap();
    dir.upload(&queue).unwrap();
    let (mut hit_t, mut hit_tri, mut hit_normal) =
        MeshBvhRaycastKernel::alloc_hits(&device, &queue, ray_count).unwrap();
    kernel
        .dispatch(
            &device,
            &queue,
            &mesh_gpu,
            &origin,
            &dir,
            &mut hit_t,
            &mut hit_tri,
            &mut hit_normal,
            100.0,
            ray_count as u32,
        )
        .unwrap();
    hit_t.download(&device, &queue).unwrap();
    hit_tri.download(&device, &queue).unwrap();
    hit_normal.download(&device, &queue).unwrap();
    let t = hit_t.host().unwrap()[0];
    let tri = hit_tri.host().unwrap()[0];
    eprintln!("mesh-bvh ray hit: t={t}, tri={tri}");
    assert!(tri >= 0, "expected a triangle hit");
    assert!((t - 1.5).abs() < 1e-3, "expected t ≈ 1.5, got {t}");
}

#[allow(dead_code)]
fn assert_strides() {
    // Compile-time-ish reminder: keep host & shader strides in sync.
    assert_eq!(EPA_OUT_STRIDE, 16);
    assert_eq!(GJK_SIMPLEX_STRIDE, 12);
}
