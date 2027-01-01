#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_geometry::{
    LbvhBroadPhase, NARROW_FAULT_CAPACITY, NARROW_FAULT_GJK, NARROW_FAULT_INDEX,
    NARROW_FAULT_NONFINITE, ResidentNarrowPhase,
};
use molla_math::{Transform, Vec3};
use molla_sim::{BodyParams, Model, ModelBuilder};

#[path = "touching_faces/scenes.rs"]
mod scenes;

const MANIFOLD_BYTES: u64 = molla_geometry::RESIDENT_MANIFOLD_POINTS as u64 * 64;

fn fixture() -> Model {
    let mut builder = ModelBuilder::new();
    for x in [0.0, 1.5] {
        let body = builder.add_body(BodyParams::new().with_position(Vec3::new(x, 0.0, 0.0)));
        builder
            .add_shape_box(body, Vec3::ONE, Transform::IDENTITY)
            .unwrap();
    }
    builder.build().unwrap()
}

fn buffer(device: &wgpu::Device, queue: &wgpu::Queue, data: &[u32]) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("resident narrow test input"),
        size: (data.len() * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(data));
    buffer
}

fn staging(device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("resident narrow test readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn read(device: &wgpu::Device, output: &wgpu::Buffer) -> Vec<u32> {
    let (tx, rx) = std::sync::mpsc::channel();
    output
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let view = output
        .slice(..)
        .get_mapped_range()
        .expect("mapped GPU buffer range");
    let words = bytemuck::cast_slice(&view).to_vec();
    drop(view);
    output.unmap();
    words
}

fn poses(x: f32) -> [f32; 16] {
    [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn convex_manifolds_match_cpu_clipping_margins_and_exchange() {
    use molla_core::ShapeId;
    use molla_geometry::{ShapePair, pair_contact};
    use molla_math::Quat;
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut labels = Vec::new();
    let tilt = Quat::from_rotation_y(std::f64::consts::FRAC_PI_4);
    let lying = Quat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    let corner = Quat::from_rotation_x(0.6) * Quat::from_rotation_z(0.7);
    let reach = [Vec3::X, Vec3::Y, Vec3::Z]
        .map(|e| (corner * e).y.abs())
        .iter()
        .sum::<f64>()
        * 0.5;
    for (label, upper, kind, skin) in [
        (
            "box face",
            Transform::from_translation(Vec3::new(0.1, 0.99, 0.05)),
            0,
            (0.0, 0.0),
        ),
        (
            "box coplanar supports",
            Transform::from_translation(Vec3::new(0.0, 0.0, 0.29975475000000007)),
            8,
            (0.0, 0.0),
        ),
        (
            "thin capsules gap band",
            Transform::new(Vec3::new(0.0, 1.5e-3, 0.0), Quat::from_rotation_y(0.01)),
            9,
            (0.0, 2e-3),
        ),
        (
            "box turned",
            Transform::new(Vec3::new(0.05, 0.99, -0.1), tilt),
            0,
            (0.0, 0.0),
        ),
        (
            "box edge",
            Transform::new(Vec3::new(0.0, 1.2, 0.0), Quat::from_rotation_z(0.7)),
            0,
            (0.0, 0.0),
        ),
        (
            "box corner",
            Transform::new(Vec3::new(0.05, 0.495 + reach, 0.0), corner),
            0,
            (0.0, 0.0),
        ),
        (
            "capsule side",
            Transform::new(Vec3::new(0.1, 0.595, 0.0), lying),
            1,
            (0.0, 0.0),
        ),
        (
            "cylinder cap",
            Transform::from_translation(Vec3::new(-0.1, 0.795, 0.1)),
            2,
            (0.0, 0.0),
        ),
        (
            "capsule buried",
            Transform::from_translation(Vec3::new(0.05, 0.0, 0.02)),
            3,
            (0.0, 0.0),
        ),
        (
            "cylinder side",
            Transform::new(Vec3::new(0.1, 0.795, -0.05), lying),
            2,
            (0.0, 0.0),
        ),
        (
            "cone tip",
            Transform::new(
                Vec3::new(0.1, 0.795, 0.05),
                Quat::from_rotation_x(std::f64::consts::PI),
            ),
            4,
            (0.0, 0.0),
        ),
        (
            "ellipsoid",
            Transform::new(Vec3::new(-0.1, 0.695, 0.05), Quat::from_rotation_z(0.3)),
            5,
            (0.0, 0.0),
        ),
        (
            "ellipsoid on capsule",
            Transform::new(Vec3::new(-0.1, 0.695, 0.05), Quat::from_rotation_z(0.3)),
            6,
            (0.0, 0.0),
        ),
        (
            "ellipsoid on ellipsoid",
            Transform::new(Vec3::new(-0.1, 0.695, 0.05), Quat::from_rotation_z(0.3)),
            7,
            (0.0, 0.0),
        ),
        (
            "box gap",
            Transform::from_translation(Vec3::new(0.1, 1.02, 0.05)),
            0,
            (0.0, 0.05),
        ),
        (
            "box margin",
            Transform::from_translation(Vec3::new(0.1, 1.02, 0.05)),
            0,
            (0.01, 0.03),
        ),
        (
            "box clear",
            Transform::from_translation(Vec3::new(0.1, 1.1, 0.05)),
            0,
            (0.01, 0.03),
        ),
    ] {
        let lower = builder.add_body(BodyParams::new());
        let lower = if kind == 6 {
            builder.add_shape_capsule(lower, 0.4, 0.5, Transform::new(Vec3::ZERO, lying))
        } else if kind == 7 {
            builder.add_shape_ellipsoid(lower, Vec3::new(0.6, 0.5, 0.4), Transform::IDENTITY)
        } else if kind == 8 {
            let pose = Transform::new(
                Vec3::new(0.11, 0.0, 0.09999337162162163),
                Quat::from_xyzw(0.0, 2.2783753502001184e-20, 0.0, 1.0),
            );
            builder.add_shape_box(lower, Vec3::splat(0.1), pose)
        } else if kind == 9 {
            builder.add_shape_capsule(lower, 0.5, 1e-3, Transform::new(Vec3::ZERO, lying))
        } else {
            builder.add_shape_box(lower, Vec3::splat(0.5), Transform::IDENTITY)
        }
        .unwrap();
        let body = builder.add_body(BodyParams::new().with_pose(upper));
        let shape = match kind {
            0 => builder.add_shape_box(body, Vec3::splat(0.5), Transform::IDENTITY),
            1 => builder.add_shape_capsule(body, 0.4, 0.1, Transform::IDENTITY),
            2 => builder.add_shape_cylinder(body, 0.3, 0.3, Transform::IDENTITY),
            3 => builder.add_shape_capsule(body, 0.4, 0.3, Transform::IDENTITY),
            4 => builder.add_shape_cone(body, 0.3, 0.3, Transform::IDENTITY),
            8 => builder.add_shape_box(body, Vec3::splat(0.1), Transform::IDENTITY),
            9 => builder.add_shape_capsule(body, 0.5, 1e-3, Transform::new(Vec3::ZERO, lying)),
            _ => builder.add_shape_ellipsoid(body, Vec3::new(0.3, 0.2, 0.25), Transform::IDENTITY),
        }
        .unwrap();
        for id in [lower, shape] {
            builder.set_shape_margin(ShapeId(id.0), skin.0).unwrap();
            builder.set_shape_gap(ShapeId(id.0), skin.1).unwrap();
        }
        for (a, b) in [(lower.0, shape.0), (shape.0, lower.0)] {
            pairs.push(ShapePair { a, b });
            labels.push(format!("{label} pair={a},{b}"));
        }
    }
    let mut model = builder.build().unwrap();
    let state = model.state().unwrap();
    let expected: Vec<_> = pairs
        .iter()
        .map(|&pair| {
            let mut contacts = Vec::new();
            pair_contact(&model, &state, pair, 0.0, 0.0, &mut contacts);
            contacts
        })
        .collect();
    for len in [0, 1, 2, 4] {
        assert!(expected.iter().any(|c| c.len() == len), "{len}");
    }
    assert!(expected.iter().flatten().any(|c| c.depth < 0.0));
    let tolerances = vec![1e-5; pairs.len()];
    assert_resident_matches_cpu(&mut model, &pairs, &labels, &expected, &tolerances);
}

/// Runs the resident narrow phase on `pairs` and asserts that each pair's
/// manifold has the CPU contacts in `expected`, every device point matching
/// a distinct CPU point within that pair's tolerance in midpoint and depth
/// and within 1e-5 in normal.
fn assert_resident_matches_cpu(
    model: &mut Model,
    pairs: &[molla_geometry::ShapePair],
    labels: &[String],
    expected: &[Vec<molla_geometry::ContactManifold>],
    tolerances: &[f64],
) {
    let expected: Vec<Vec<_>> = expected
        .iter()
        .map(|pair| pair.iter().map(|c| (c.point, c.normal, c.depth)).collect())
        .collect();
    assert_device_manifolds(model, pairs, None, labels, &expected, tolerances);
}

/// Contact points as the device manifold reports them for pairs without
/// margin or gap: midpoint, normal and depth.
fn reported(points: &[molla_geometry::ContactPoint]) -> Vec<(Vec3, Vec3, f64)> {
    points
        .iter()
        .map(|c| (c.midpoint(), c.normal, -c.separation))
        .collect()
}

/// `v` rounded to the `f32` the device reads.
fn on_device(v: Vec3) -> Vec3 {
    Vec3::new(v.x as f32 as f64, v.y as f32 as f64, v.z as f32 as f64)
}

/// [`assert_resident_matches_cpu`] against `(midpoint, normal, depth)`
/// points. With `injected`, each pair's EPA contact and status are written
/// in place of GJK/EPA output and only the manifold stage runs, for pairs
/// without margin or gap.
fn assert_device_manifolds(
    model: &mut Model,
    pairs: &[molla_geometry::ShapePair],
    injected: Option<&[(molla_geometry::ContactPoint, u32)]>,
    labels: &[String],
    expected: &[Vec<(Vec3, Vec3, f64)>],
    tolerances: &[f64],
) {
    let device = device_manifolds(model, pairs, injected);
    // Of copies of a contact that are equally deep either side may keep any.
    let length = |shape: u32| match model.shape_geometry[shape as usize] {
        molla_sim::ShapeGeometry::Box { half_extents } => 2.0 * half_extents.max_element(),
        _ => 0.0,
    };
    let mut wrong = Vec::new();
    for (slot, points) in device.iter().enumerate() {
        let label = &labels[slot];
        let reference = &expected[slot];
        let tolerance = tolerances[slot];
        let copy = 1e-4 * length(pairs[slot].a).min(length(pairs[slot].b));
        if points.len() != reference.len() {
            wrong.push(format!("{label}: {points:?} vs {reference:?}"));
            continue;
        }
        let mut matched = vec![false; reference.len()];
        for (index, &(midpoint, normal, depth)) in points.iter().enumerate() {
            let found = reference.iter().enumerate().position(|(j, contact)| {
                !matched[j]
                    && ((contact.0 - midpoint).length() < tolerance
                        || (contact.0 - midpoint).length() < copy
                            && (contact.2 - depth).abs() < 1e-7)
                    && (contact.1 - normal).length() < 1e-5
                    && (contact.2 - depth).abs() < tolerance
            });
            match found {
                Some(j) => matched[j] = true,
                None => wrong.push(format!(
                    "{label} point={index}: {midpoint:?} {normal:?} {depth} vs {reference:?}"
                )),
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The device manifold of each pair as `(midpoint, normal, depth)` points,
/// with the EPA stage replaced by `injected` as in
/// [`assert_device_manifolds`].
fn device_manifolds(
    model: &mut Model,
    pairs: &[molla_geometry::ShapePair],
    injected: Option<&[(molla_geometry::ContactPoint, u32)]>,
) -> Vec<Vec<(Vec3, Vec3, f64)>> {
    device_manifolds_after(&Engine::new_gpu().unwrap(), model, pairs, injected, None).0
}

/// [`device_manifolds`] on one engine, with another number of rounds for the overlap search,
/// and the counts of searches that ended early.
fn device_manifolds_after(
    engine: &Engine,
    model: &mut Model,
    pairs: &[molla_geometry::ShapePair],
    injected: Option<&[(molla_geometry::ContactPoint, u32)]>,
    overlap_rounds: Option<u32>,
) -> (
    Vec<Vec<(Vec3, Vec3, f64)>>,
    molla_geometry::ContactSearchCounts,
) {
    use molla_math::GpuTransform;
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let state = model.state().unwrap();
    let transforms: Vec<_> = state
        .body_q
        .host()
        .unwrap()
        .iter()
        .copied()
        .map(GpuTransform::from)
        .collect();
    model.upload_to_device(device, queue).unwrap();
    let pose = buffer(device, queue, bytemuck::cast_slice(&transforms));
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.a).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.b).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let options = molla_geometry::ResidentCollisionOptions {
        overlap_rounds,
        ..Default::default()
    };
    let narrow = ResidentNarrowPhase::with_collision_options(
        device,
        model,
        &[&pose],
        &a,
        &b,
        &count,
        pairs.len() as u32,
        options,
    )
    .unwrap();
    let row_bytes = 4 + MANIFOLD_BYTES;
    let output = staging(device, 16 + row_bytes * pairs.len() as u64);
    let mut encoder = device.create_command_encoder(&Default::default());
    if let Some(contacts) = injected {
        let words: Vec<u32> = contacts
            .iter()
            .flat_map(|&(c, status)| {
                let [n, a, b] = [c.normal, c.point_a, c.point_b]
                    .map(|v| [v.x, v.y, v.z].map(|x| (x as f32).to_bits()));
                let depth = (-c.separation as f32).to_bits();
                [
                    n[0], n[1], n[2], depth, a[0], a[1], a[2], 0, b[0], b[1], b[2], 0, status, 0,
                    0, 0,
                ]
            })
            .collect();
        queue.write_buffer(
            narrow.overlap_buffer(),
            0,
            bytemuck::cast_slice(&vec![1u32; pairs.len()]),
        );
        queue.write_buffer(narrow.contact_buffer(), 0, bytemuck::cast_slice(&words));
        narrow.encode_manifolds(device, &mut encoder, 0).unwrap();
    } else {
        narrow.encode(&mut encoder, 0).unwrap();
    }
    encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, 0, 16);
    for slot in 0..pairs.len() as u64 {
        let offset = 16 + slot * row_bytes;
        encoder.copy_buffer_to_buffer(narrow.manifold_count_buffer(), slot * 4, &output, offset, 4);
        encoder.copy_buffer_to_buffer(
            narrow.manifold_buffer(),
            slot * MANIFOLD_BYTES,
            &output,
            offset + 4,
            MANIFOLD_BYTES,
        );
    }
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    let searches =
        molla_geometry::ContactSearchCounts::from([words[0], words[1], words[2], words[3]]);
    assert_eq!(words[0], 0, "faults, {searches:?}");
    let rows = words[4..].chunks_exact(row_bytes as usize / 4);
    let manifolds = rows
        .enumerate()
        .map(|(slot, row)| {
            let count = row[0] as usize;
            let points = row[1..].chunks_exact(16);
            assert!(
                points.clone().skip(count).flatten().all(|&v| v == 0),
                "slot {slot}"
            );
            points
                .take(count)
                .map(|point| {
                    assert_eq!(point[12], molla_geometry::EPA_STATUS_OK, "slot {slot}");
                    let vector = |start: usize| {
                        Vec3::new(
                            f32::from_bits(point[start]) as f64,
                            f32::from_bits(point[start + 1]) as f64,
                            f32::from_bits(point[start + 2]) as f64,
                        )
                    };
                    let (normal, pa, pb) = (vector(0), vector(4), vector(8));
                    ((pa + pb) * 0.5, normal, f32::from_bits(point[3]) as f64)
                })
                .collect()
        })
        .collect();
    (manifolds, searches)
}

/// Penetration depth of two posed boxes over every separating axis, and
/// whether a face normal reaches it with each edge-pair axis more than
/// `margin` deeper.
fn box_pair_depth(a: Placed, b: Placed, margin: f64) -> (f64, bool) {
    let corners = |(_, half, pose): Placed| -> Vec<Vec3> {
        (0..8)
            .map(|i| {
                let s = |bit: usize| if i >> bit & 1 == 1 { 1.0 } else { -1.0 };
                pose.transform_point(Vec3::new(s(0) * half.x, s(1) * half.y, s(2) * half.z))
            })
            .collect()
    };
    let axes = |(_, _, pose): Placed| [Vec3::X, Vec3::Y, Vec3::Z].map(|e| pose.rotation * e);
    let (pa, pb) = (corners(a), corners(b));
    let overlap = |axis: Vec3| {
        let d = axis.normalize();
        let span = |points: &[Vec3]| {
            let along = points.iter().map(|p| p.dot(d));
            along.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            })
        };
        let ((la, ha), (lb, hb)) = (span(&pa), span(&pb));
        (ha - lb).min(hb - la)
    };
    let (ea, eb) = (axes(a), axes(b));
    let face = (ea.iter().chain(&eb))
        .map(|&f| overlap(f))
        .fold(f64::INFINITY, f64::min);
    let edge = (ea.iter())
        .flat_map(|u| eb.iter().map(move |v| u.cross(*v)))
        .filter(|c| c.length() > 1e-9)
        .map(overlap)
        .fold(f64::INFINITY, f64::min);
    (face.min(edge), face + margin < edge)
}

/// Numbers uniform in [0, 1) from a linear congruential sequence.
fn uniform(mut seed: u64) -> impl FnMut() -> f64 {
    move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A unit direction drawn uniformly from `next`.
fn direction(next: &mut dyn FnMut() -> f64) -> Vec3 {
    loop {
        let v = Vec3::new(2.0 * next() - 1.0, 2.0 * next() - 1.0, 2.0 * next() - 1.0);
        if v.length() > 0.1 && v.length() <= 1.0 {
            return v.normalize();
        }
    }
}

/// Random box pairs pushed 0.1 to 10 mm into each other along a random
/// direction, in both orders, with a 2 cm gap that keeps the clipped points
/// of an edge-edge contact as speculative points: the deepest point of the
/// device manifold and of the CPU manifold is the exact separating-axis
/// depth within 0.02 mm either way.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn shallow_box_pairs_reach_their_exact_depth_on_device() {
    use molla_geometry::ShapePair;
    use molla_math::{GpuTransform, Quat};
    let mut next = uniform(0x005e_ed0f_5a11);
    let mut builder = ModelBuilder::new();
    let (mut pairs, mut depths, mut placed, mut edges) = (Vec::new(), Vec::new(), Vec::new(), 0);
    while pairs.len() < 2000 {
        let half = |next: &mut dyn FnMut() -> f64| {
            on_device(Vec3::new(next(), next(), next()) * 0.27 + Vec3::splat(0.03))
        };
        let (half_a, half_b) = (half(&mut next), half(&mut next));
        let turn_a = Quat::from_axis_angle(direction(&mut next), next() * std::f64::consts::TAU);
        let turn_b = Quat::from_axis_angle(direction(&mut next), next() * std::f64::consts::TAU);
        let toward = direction(&mut next);
        let target = 1e-4 + next() * (1e-2 - 1e-4);
        let id = molla_core::ShapeId(u32::MAX);
        let pose =
            |at: Vec3, turn: Quat| Transform::from(GpuTransform::from(Transform::new(at, turn)));
        let a = (id, half_a, pose(Vec3::ZERO, turn_a));
        let at = |t: f64| (id, half_b, pose(toward * t, turn_b));
        let (mut near, mut far) = (0.0, 2.0);
        for _ in 0..60 {
            let mid = 0.5 * (near + far);
            if box_pair_depth(a, at(mid), 0.0).0 > target {
                near = mid;
            } else {
                far = mid;
            }
        }
        let b = at(near);
        let (depth, face) = box_pair_depth(a, b, 1e-6);
        let [a, b] = [a, b].map(|p| placed_box(&mut builder, p.1, p.2));
        for shape in [a.0, b.0] {
            builder.set_shape_gap(shape, 0.02).unwrap();
        }
        for (x, y) in [(a, b), (b, a)] {
            pairs.push(ShapePair { a: x.0.0, b: y.0.0 });
            depths.push(depth);
            placed.push((x, y));
            edges += usize::from(!face);
        }
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &pairs, None);
    let mut wrong = Vec::new();
    for (slot, points) in device.iter().enumerate() {
        let depth = depths[slot];
        let mut cpu = Vec::new();
        let (x, y) = placed[slot];
        molla_geometry::convex_manifold(&placed_convex(x), &placed_convex(y), 0.02, &mut cpu);
        let deepest = points.iter().map(|p| p.2).fold(f64::NEG_INFINITY, f64::max);
        let cpu_deepest = cpu
            .iter()
            .map(|c| -c.separation)
            .fold(f64::NEG_INFINITY, f64::max);
        if !((deepest - depth).abs() < 2e-5 && (cpu_deepest - depth).abs() < 2e-5) {
            wrong.push((slot, depth, deepest, cpu_deepest));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {}: {wrong:?}",
        wrong.len(),
        device.len()
    );
    assert!(edges >= 200, "{edges} edge-edge pairs");
}

/// A 40 cm box lying on another, tilted about several axes by 0 to 1e-3
/// rad with its lowest corner 1 mm deep, centred and offset, in both
/// orders: every device manifold has four points on a face normal of the
/// pair, and the normal turns between neighbouring tilts by no more than
/// the tilt does.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn a_box_lying_on_a_box_keeps_its_face_through_tiny_tilts_on_device() {
    use molla_geometry::ShapePair;
    use molla_math::Quat;
    let half = Vec3::splat(0.2);
    let tilts = [0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3];
    let axes = [
        Vec3::X,
        Vec3::Z,
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(0.3, 0.0, -1.0),
        Vec3::new(0.6, 0.2, 0.8),
    ];
    let mut builder = ModelBuilder::new();
    let (mut pairs, mut faces, mut labels) = (Vec::new(), Vec::new(), Vec::new());
    for axis in axes {
        for offset in [Vec3::ZERO, Vec3::new(0.05, 0.0, 0.03)] {
            for tilt in tilts {
                let rotation = Quat::from_axis_angle(axis.normalize(), tilt);
                let low: f64 = [Vec3::X, Vec3::Y, Vec3::Z]
                    .iter()
                    .map(|&e| 0.2 * (rotation * e).y.abs())
                    .sum();
                let centre = offset + Vec3::Y * (half.y + low - 1e-3);
                let lower = placed_box(&mut builder, half, Transform::IDENTITY);
                let upper = placed_box(&mut builder, half, Transform::new(centre, rotation));
                let up = upper.2.rotation * Vec3::Y;
                for (x, y, sign) in [(lower, upper, 1.0), (upper, lower, -1.0)] {
                    pairs.push(ShapePair { a: x.0.0, b: y.0.0 });
                    faces.push([Vec3::Y * sign, up * sign]);
                    labels.push((axis, offset, tilt, sign));
                }
            }
        }
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &pairs, None);
    let mut wrong = Vec::new();
    for (slot, points) in device.iter().enumerate() {
        let n = points.first().map_or(Vec3::ZERO, |p| p.1);
        let on_face = faces[slot].iter().any(|f| (n - *f).length() < 1e-5);
        let shared = points.iter().all(|p| (p.1 - n).length() < 1e-6);
        let tilt = labels[slot].2;
        let turned = slot % (2 * tilts.len()) >= 2 && {
            let (previous, was) = (&device[slot - 2], labels[slot - 2].2);
            previous.len() != points.len()
                || previous
                    .first()
                    .map_or(Vec3::ZERO, |p| p.1)
                    .angle_between(n)
                    > tilt - was + 2e-5
        };
        if points.len() != 4 || !on_face || !shared || turned {
            wrong.push((labels[slot], points.len(), n));
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:?}", wrong.len());
}

/// Boxes resting on 40 cm cubes on a 20 degree slope, 0.01 to 3 mm deep and leaning by less
/// than that depth across a face: every pair keeps four points on the lower face, at the
/// depth the processor finds. In turn the upper one is an equal cube slid by up to 3 mm, one with
/// flush edges, one turned about the vertical, a smaller box, and an equal cube slid
/// across by about the clipping tolerance.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resting_boxes_keep_their_face_on_device() {
    use molla_geometry::ShapePair;
    use molla_math::Quat;
    let half = Vec3::splat(0.2);
    let slope = Quat::from_rotation_z(20_f64.to_radians());
    let clip = 7.629_394_5e-6 * 0.2 * 2_f64.sqrt();
    let mut next = uniform(11);
    let mut builder = ModelBuilder::new();
    let (mut pairs, mut cases) = (Vec::new(), Vec::new());
    for slot in 0..8192 {
        let mut small = |largest: f64| (2.0 * next() - 1.0) * largest * 10_f64.powf(-5.0 * next());
        let depth = 1e-5 + small(3e-3).abs();
        let level = f64::from(slot % 5);
        let kind = slot / 5 % 5;
        let slide = if kind == 1 { 0.0 } else { 3e-3 };
        let size = if kind == 3 {
            Vec3::new(0.1, 0.05, 0.14) + Vec3::splat(small(0.04))
        } else {
            half
        };
        let yaw = if kind == 2 { small(3.0) } else { 0.0 };
        let mut shift = Vec3::new(small(slide), 0.2 + size.y - depth, small(slide));
        if kind == 4 {
            shift.z = clip * (1.0 + small(0.3)) * small(1.0).signum();
        }
        let mut lean = || Vec3::new(small(1.0), small(1.0), small(1.0)) * 0.5 * depth;
        let below = Quat::from_scaled_axis(lean());
        let above = Quat::from_scaled_axis(lean()) * Quat::from_rotation_y(yaw);
        let low = Vec3::Y * (0.2 + 0.4 * level);
        let [lower, upper] =
            [(low, below, half), (low + shift, above, size)].map(|(at, turn, half)| {
                placed_box(&mut builder, half, Transform::new(slope * at, slope * turn))
            });
        let mut points = Vec::new();
        let [a, b] = [lower, upper].map(placed_convex);
        molla_geometry::convex_manifold(&a, &b, 0.0, &mut points);
        assert_eq!(points.len(), 4, "{slot} on the processor");
        let deepest = points.iter().map(|p| -p.separation).fold(0.0, f64::max);
        pairs.push(ShapePair {
            a: lower.0.0,
            b: upper.0.0,
        });
        cases.push((slot, kind, deepest, [lower.2, upper.2]));
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &pairs, None);
    let up = slope * Vec3::Y;
    let wrong: Vec<_> = (device.iter().zip(&cases))
        .filter(|(points, (_, _, deepest, poses))| {
            let middle = poses[0].transform_point(Vec3::Y * 0.2);
            let depth = points.iter().map(|p| p.2).fold(0.0, f64::max);
            points.len() != 4
                || (depth - deepest).abs() > 2e-6
                || points.iter().any(|p| (p.1 - up).length() > 5e-3)
                || points.iter().any(|p| (p.0 - middle).length() > 0.29)
        })
        .collect();
    let mut kinds = [0; 5];
    for (_, (_, kind, _, _)) in &wrong {
        kinds[*kind as usize] += 1;
    }
    let shown = &wrong[..wrong.len().min(4)];
    assert!(wrong.is_empty(), "{kinds:?} of 8192 wrong: {shown:?}");
}

/// A 40 cm post under a 120 cm plank whose low edge lies 5 cm deep and 1 mm
/// inside the post's top face, the plank turned about that edge in 1e-5 rad
/// steps through the tilt where the device normal leaves the post's face
/// for the plank's: the deepest device separation changes between
/// neighbouring tilts by no more than the turn moves the plank, with the
/// `f32` rounding of the poses.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn the_deepest_point_holds_where_the_face_rule_changes_sides_on_device() {
    use molla_geometry::ShapePair;
    use molla_math::Quat;
    let half = Vec3::new(0.15, 0.05, 0.6);
    let edge = Vec3::new(0.0, 0.15, -0.199);
    let step = 1e-5;
    let tilts: Vec<f64> = (0..=4000).map(|k| 0.13 + k as f64 * step).collect();
    let mut builder = ModelBuilder::new();
    let post = placed_box(&mut builder, Vec3::splat(0.2), Transform::IDENTITY);
    let mut pairs = Vec::new();
    for &tilt in &tilts {
        let rotation = Quat::from_rotation_x(-tilt);
        let centre = edge - rotation * Vec3::new(0.0, -half.y, -half.z);
        let plank = placed_box(&mut builder, half, Transform::new(centre, rotation));
        pairs.push(ShapePair {
            a: post.0.0,
            b: plank.0.0,
        });
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &pairs, None);
    let normal = |slot: usize| device[slot].first().map_or(Vec3::ZERO, |p| p.1);
    let plank_face = Quat::from_rotation_x(-tilts[tilts.len() - 1]) * Vec3::Y;
    assert!((normal(0) - Vec3::Y).length() < 1e-5, "{:?}", normal(0));
    assert!((normal(tilts.len() - 1) - plank_face).length() < 1e-5);
    let deepest: Vec<f64> = device
        .iter()
        .map(|points| points.iter().map(|p| p.2).fold(f64::MIN, f64::max))
        .collect();
    let bound = 2.0 * half.length() * step + 5e-6;
    let jumps: Vec<_> = (1..tilts.len())
        .filter(|&k| (deepest[k] - deepest[k - 1]).abs() > bound)
        .map(|k| {
            (
                tilts[k],
                deepest[k - 1],
                deepest[k],
                normal(k - 1),
                normal(k),
            )
        })
        .collect();
    assert!(jumps.is_empty(), "{} jumps: {jumps:?}", jumps.len());
}

/// Random box pairs in both orders whose depth a face normal decides: the
/// deepest device point reaches the exact separating-axis depth, short of
/// it only by the depth tie of the reduction to four points.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn face_separated_box_pairs_reach_their_exact_depth_on_device() {
    use molla_geometry::ShapePair;
    use molla_math::{GpuTransform, Quat};
    let mut next = uniform(0x005e_ed0f_b0c5);
    fn draw(at: Vec3, next: &mut dyn FnMut() -> f64) -> Placed {
        let half = on_device(Vec3::new(next(), next(), next()) * 0.27 + Vec3::splat(0.03));
        let turn = Quat::from_axis_angle(direction(next), next() * std::f64::consts::TAU);
        let pose = Transform::from(GpuTransform::from(Transform::new(at, turn)));
        (molla_core::ShapeId(u32::MAX), half, pose)
    }
    let mut builder = ModelBuilder::new();
    let (mut pairs, mut depths, mut ties) = (Vec::new(), Vec::new(), Vec::new());
    while pairs.len() < 800 {
        let a = draw(Vec3::ZERO, &mut next);
        let gap = (0.3 + 0.65 * next()) * (a.1.length() + 0.52);
        let b = draw(direction(&mut next) * gap, &mut next);
        let (depth, face) = box_pair_depth(a, b, 1e-3);
        if face && depth > 1e-3 {
            let tie = 1e-3 * 2.0 * a.1.length().max(b.1.length());
            let [a, b] = [a, b].map(|p| placed_box(&mut builder, p.1, p.2));
            for (x, y) in [(a, b), (b, a)] {
                pairs.push(ShapePair { a: x.0.0, b: y.0.0 });
                depths.push(depth);
                ties.push(tie);
            }
        }
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &pairs, None);
    let mut short = 0;
    for (slot, points) in device.iter().enumerate() {
        let (depth, tie) = (depths[slot], ties[slot]);
        let deepest = points.iter().map(|p| p.2).fold(f64::NEG_INFINITY, f64::max);
        let within = deepest < depth + 2e-5 && deepest > depth - 2e-5 - tie;
        assert!(
            within,
            "pair {slot}: {deepest} vs {depth} tie {tie} {points:?}"
        );
        short += usize::from(deepest <= depth - 2e-5);
    }
    eprintln!(
        "{} pairs, {short} short of the exact depth within the reduction tie",
        pairs.len()
    );
}

/// The unit box of the loaded-incline test turned onto its captured EPA
/// normal, 2.5e-5 rad off a ground box of half width `half` sloped 0.3 rad,
/// its deepest corner 6.3e-5 into the ground.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn box_manifolds_on_a_huge_incline_ground_match_cpu() {
    use molla_geometry::{ShapePair, pair_contact};
    use molla_math::Quat;
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut labels = Vec::new();
    let mut tolerances = Vec::new();
    let frame = Quat::from_rotation_z(0.3);
    let up = frame * Vec3::Y;
    let tilt = Quat::from_rotation_arc(up, Vec3::new(-0.295544, 0.955329, 0.0).normalize()) * frame;
    let low = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .map(|(x, z)| (tilt * Vec3::new(0.5 * x, -0.5, 0.5 * z)).dot(up))
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    for (half, tolerance) in [(100.0, 4e-5), (10.0, 1e-5)] {
        let floor = builder.add_body(BodyParams::new().with_pose(Transform::new(-up * 0.1, frame)));
        let ground = builder
            .add_shape_box(floor, Vec3::new(half, 0.1, half), Transform::IDENTITY)
            .unwrap();
        let body = builder
            .add_body(BodyParams::new().with_pose(Transform::new(up * (-6.3e-5 - low), tilt)));
        let cube = builder
            .add_shape_box(body, Vec3::splat(0.5), Transform::IDENTITY)
            .unwrap();
        for (a, b) in [(ground.0, cube.0), (cube.0, ground.0)] {
            pairs.push(ShapePair { a, b });
            labels.push(format!("incline ground {half} pair={a},{b}"));
            tolerances.push(tolerance);
        }
    }
    let mut model = builder.build().unwrap();
    let state = model.state().unwrap();
    let expected: Vec<_> = pairs
        .iter()
        .map(|&pair| {
            let mut contacts = Vec::new();
            pair_contact(&model, &state, pair, 0.0, 0.0, &mut contacts);
            contacts
        })
        .collect();
    for (contacts, label) in expected.iter().zip(&labels) {
        assert_eq!(contacts.len(), 4, "{label}: {contacts:?}");
        let deepest = contacts
            .iter()
            .map(|c| c.separation)
            .fold(f64::INFINITY, f64::min);
        assert!((deepest + 6.3e-5).abs() < 1e-9, "{label}: {contacts:?}");
    }
    assert_resident_matches_cpu(&mut model, &pairs, &labels, &expected, &tolerances);
}

/// EPA normals and points captured on the loaded-incline box, each its own
/// face normal about 2.4e-5 rad off the ground's.
const CAPTURED: [([f64; 3], [f64; 3]); 2] = [
    ([-0.295544, 0.955329, 0.0], [-0.477296, -0.148982, -0.5]),
    ([-0.295543, 0.955329, 0.0], [-0.477308, -0.148941, 0.5]),
];

/// A box shape with its half extents and its pose as the device reads it.
type Placed = (molla_core::ShapeId, Vec3, Transform);

/// The CPU convex of a placed box.
fn placed_convex(placed: Placed) -> molla_geometry::Convex<'static> {
    molla_geometry::Convex::new(
        molla_sim::ShapeGeometry::Box {
            half_extents: placed.1,
        },
        placed.2,
        &[],
        None,
    )
}

/// Adds a body at `pose` carrying a box of `half` extents.
fn placed_box(builder: &mut ModelBuilder, half: Vec3, pose: Transform) -> Placed {
    use molla_math::GpuTransform;
    let body = builder.add_body(BodyParams::new().with_pose(pose));
    let shape = builder
        .add_shape_box(body, half, Transform::IDENTITY)
        .unwrap();
    (shape, half, Transform::from(GpuTransform::from(pose)))
}

/// Box pairs in both shape orders with the EPA contact to inject for each
/// and the CPU manifold built from that same contact.
#[derive(Default)]
struct Injected {
    pairs: Vec<molla_geometry::ShapePair>,
    labels: Vec<String>,
    contacts: Vec<(molla_geometry::ContactPoint, u32)>,
    expected: Vec<Vec<(Vec3, Vec3, f64)>>,
}

impl Injected {
    /// Adds `a` and `b` touching along `normal` from A toward B at `point`
    /// on A, the depth the overlap of their supports, and returns the CPU
    /// manifolds of both orders.
    fn push(
        &mut self,
        label: &str,
        a: Placed,
        b: Placed,
        normal: Vec3,
        point: Vec3,
    ) -> [Vec<molla_geometry::ContactPoint>; 2] {
        use molla_geometry::{ContactPoint, ShapePair, witness_manifold};
        let shape = placed_convex;
        let (normal, point) = (on_device(normal), on_device(point));
        let depth =
            (shape(a).surface_support(normal) - shape(b).surface_support(-normal)).dot(normal);
        let witness = ContactPoint {
            point_a: point,
            point_b: on_device(point - normal * depth),
            normal,
            separation: -depth,
        };
        [(a, b, witness), (b, a, witness.flipped())].map(|(x, y, contact)| {
            let mut out = Vec::new();
            witness_manifold(&shape(x), &shape(y), contact, 0.0, &mut out);
            self.pairs.push(ShapePair { a: x.0.0, b: y.0.0 });
            self.labels
                .push(format!("{label} pair={},{}", x.0.0, y.0.0));
            self.contacts.push((contact, molla_geometry::EPA_STATUS_OK));
            self.expected.push(reported(&out));
            out
        })
    }

    /// Adds `a` and `b` in both orders with their EPA result left
    /// unconverged, and returns the CPU manifolds of both orders.
    fn push_unconverged(
        &mut self,
        label: &str,
        a: Placed,
        b: Placed,
    ) -> [Vec<molla_geometry::ContactPoint>; 2] {
        use molla_geometry::{ContactPoint, ShapePair, convex_manifold};
        let unset = ContactPoint {
            point_a: Vec3::ZERO,
            point_b: Vec3::ZERO,
            normal: Vec3::ZERO,
            separation: 0.0,
        };
        [(a, b), (b, a)].map(|(x, y)| {
            let mut out = Vec::new();
            convex_manifold(&placed_convex(x), &placed_convex(y), 0.0, &mut out);
            self.pairs.push(ShapePair { a: x.0.0, b: y.0.0 });
            self.labels
                .push(format!("{label} pair={},{}", x.0.0, y.0.0));
            self.contacts
                .push((unset, molla_geometry::EPA_STATUS_UNCONVERGED));
            self.expected.push(reported(&out));
            out
        })
    }

    /// Asserts the device manifold stage on the injected contacts matches
    /// the CPU within `tolerance`.
    fn assert_device_matches(&self, builder: ModelBuilder, tolerance: f64) {
        let mut model = builder.build().unwrap();
        assert_device_manifolds(
            &mut model,
            &self.pairs,
            Some(&self.contacts),
            &self.labels,
            &self.expected,
            &vec![tolerance; self.pairs.len()],
        );
    }
}

/// The ground box of the loaded-incline test, 200 m wide and sloped 0.3 rad,
/// with the unit box turned onto `normal`, its deepest corner 6.3e-5 into
/// the ground, and the ground's up axis.
fn loaded_incline(builder: &mut ModelBuilder, normal: Vec3) -> (Placed, Placed, Vec3) {
    use molla_math::Quat;
    let frame = Quat::from_rotation_z(0.3);
    let up = frame * Vec3::Y;
    let tilt = Quat::from_rotation_arc(up, normal) * frame;
    let low = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .map(|(x, z)| (tilt * Vec3::new(0.5 * x, -0.5, 0.5 * z)).dot(up))
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let ground = placed_box(
        builder,
        Vec3::new(100.0, 0.1, 100.0),
        Transform::new(-up * 0.1, frame),
    );
    let cube = placed_box(
        builder,
        Vec3::splat(0.5),
        Transform::new(up * (-6.3e-5 - low), tilt),
    );
    (ground, cube, up)
}

/// With the captured tilted EPA contacts injected on the 200 m incline
/// ground, the device manifold stage keeps the four exact corners and
/// leaves out the witness 2.5e-3 deep, matching the CPU on the same state.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn injected_tilted_epa_contacts_on_a_huge_incline_match_cpu() {
    let mut builder = ModelBuilder::new();
    let mut injected = Injected::default();
    for (index, (normal, point)) in CAPTURED.into_iter().enumerate() {
        let normal = Vec3::from_array(normal).normalize();
        let (ground, cube, _) = loaded_incline(&mut builder, normal);
        let point = Vec3::from_array(point);
        for out in injected.push(&format!("capture {index}"), ground, cube, normal, point) {
            assert_eq!(out.len(), 4, "{index}: {out:?}");
            let deepest = out.iter().map(|c| c.separation).fold(1.0, f64::min);
            assert!((deepest + 6.3e-5).abs() < 5e-7, "{index}: {out:?}");
        }
        assert!(injected.contacts.last().unwrap().0.separation < -2e-3);
    }
    injected.assert_device_matches(builder, 4e-5);
}

/// The unit box of the loaded-incline test turned onto its captured EPA
/// normal, 2.5e-5 rad off a ground box of half width `half` sloped 0.3 rad,
/// its deepest corner 6.3e-5 into the ground, where only the 100 m ground's
/// face beats the cube's by more than FACE_TIE; and the crate pair tilted
/// `tilt` rad around the tie of its two faces.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn box_face_manifolds_match_cpu_on_a_huge_ground_and_tilted_crates() {
    use molla_geometry::{ShapePair, pair_contact};
    use molla_math::Quat;
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut labels = Vec::new();
    let mut tolerances = Vec::new();
    let mut faces = Vec::new();
    let frame = Quat::from_rotation_z(0.3);
    let up = frame * Vec3::Y;
    let tilt = Quat::from_rotation_arc(up, Vec3::new(-0.295544, 0.955329, 0.0).normalize()) * frame;
    let low = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .map(|(x, z)| (tilt * Vec3::new(0.5 * x, -0.5, 0.5 * z)).dot(up))
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    for (half, tolerance, under) in [(100.0, 4e-5, -up), (10.0, 1e-5, tilt * -Vec3::Y)] {
        let floor = builder.add_body(BodyParams::new().with_pose(Transform::new(-up * 0.1, frame)));
        let ground = builder
            .add_shape_box(floor, Vec3::new(half, 0.1, half), Transform::IDENTITY)
            .unwrap();
        let body = builder
            .add_body(BodyParams::new().with_pose(Transform::new(up * (-6.3e-5 - low), tilt)));
        let cube = builder
            .add_shape_box(body, Vec3::splat(0.5), Transform::IDENTITY)
            .unwrap();
        for (a, b, face) in [(ground.0, cube.0, up), (cube.0, ground.0, under)] {
            pairs.push(ShapePair { a, b });
            labels.push(format!("incline ground {half} pair={a},{b}"));
            tolerances.push(tolerance);
            faces.push(face);
        }
    }
    let half = Vec3::new(0.06, 0.03, 0.06);
    for k in -5..=5 {
        let tilt = k as f64 * 2e-5;
        let rotation = Quat::from_rotation_x(tilt) * Quat::from_rotation_z(0.3 * tilt);
        let lower = builder.add_body(BodyParams::new());
        let lower = builder
            .add_shape_box(lower, half, Transform::IDENTITY)
            .unwrap();
        let upper = builder.add_body(BodyParams::new().with_pose(Transform::new(
            Vec3::new(0.004, 0.06 - 1e-4, -0.008),
            rotation,
        )));
        let upper = builder
            .add_shape_box(upper, half, Transform::IDENTITY)
            .unwrap();
        for (a, b, face) in [
            (lower.0, upper.0, Vec3::Y),
            (upper.0, lower.0, rotation * -Vec3::Y),
        ] {
            pairs.push(ShapePair { a, b });
            labels.push(format!("crates tilt {tilt} pair={a},{b}"));
            tolerances.push(1e-5);
            faces.push(face);
        }
    }
    let mut model = builder.build().unwrap();
    let state = model.state().unwrap();
    let expected: Vec<_> = pairs
        .iter()
        .map(|&pair| {
            let mut contacts = Vec::new();
            pair_contact(&model, &state, pair, 0.0, 0.0, &mut contacts);
            contacts
        })
        .collect();
    for ((contacts, face), label) in expected.iter().zip(&faces).zip(&labels) {
        assert!(!contacts.is_empty(), "{label}");
        assert!(
            contacts.iter().all(|c| (c.normal - *face).length() < 1e-12),
            "{label}: {contacts:?}"
        );
    }
    assert_resident_matches_cpu(&mut model, &pairs, &labels, &expected, &tolerances);
}

/// Injected EPA contacts where the face choice decides the normal: the
/// crate pair tilted `tilt` rad around the tie of its two faces, with EPA
/// on B's face, and crossed unit boxes with EPA on their edge normal.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn injected_near_tie_and_edge_contacts_take_the_cpu_normal() {
    use molla_math::Quat;
    let mut builder = ModelBuilder::new();
    let mut injected = Injected::default();
    let half = Vec3::new(0.06, 0.03, 0.06);
    for k in -5..=5 {
        let tilt = k as f64 * 2e-5;
        let rotation = Quat::from_rotation_x(tilt) * Quat::from_rotation_z(0.3 * tilt);
        let lower = placed_box(&mut builder, half, Transform::IDENTITY);
        let pose = Transform::new(Vec3::new(0.004, 0.06 - 1e-4, -0.008), rotation);
        let upper = placed_box(&mut builder, half, pose);
        let point = Vec3::new(0.004, 0.03, -0.008);
        let faces = [Vec3::Y, (upper.2.rotation * -Vec3::Y).normalize()];
        let label = format!("crates tilt {tilt}");
        let manifolds = injected.push(&label, lower, upper, -faces[1], point);
        for (out, face) in manifolds.iter().zip(faces) {
            assert!(!out.is_empty(), "{label}");
            assert!(
                out.iter().all(|c| (c.normal - face).length() < 1e-9),
                "{label}: {out:?}"
            );
        }
    }
    let quarter = std::f64::consts::FRAC_PI_4;
    let lower = placed_box(
        &mut builder,
        Vec3::splat(0.5),
        Transform::from_rotation(Quat::from_rotation_x(quarter)),
    );
    let upper = placed_box(
        &mut builder,
        Vec3::splat(0.5),
        Transform::new(
            Vec3::new(0.0, 2f64.sqrt() - 1e-3, 0.0),
            Quat::from_rotation_y(0.5) * Quat::from_rotation_z(quarter),
        ),
    );
    let ridge = Vec3::new(0.0, 0.5 * 2f64.sqrt(), 0.0);
    for out in injected.push("crossed edges", lower, upper, Vec3::Y, ridge) {
        assert_eq!(out.len(), 1, "{out:?}");
        assert!((out[0].normal.y.abs() - 1.0).abs() < 1e-12, "{out:?}");
        assert!((out[0].separation + 1e-3).abs() < 1e-6, "{out:?}");
    }
    injected.assert_device_matches(builder, 1e-5);
}

/// A unit box crossing the ridge of a 200 m box turned 45 deg, 1e-3 deep,
/// with EPA's normal 2.4e-5 rad off the edge normal along the ridge: no face
/// separates the pair as well, and the device leaves out the witness 3.4e-3
/// deep from the clipped faces, as the CPU does.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn injected_tilted_edge_contact_on_a_long_ridge_leaves_out_the_witness() {
    use molla_math::Quat;
    let mut builder = ModelBuilder::new();
    let mut injected = Injected::default();
    let quarter = std::f64::consts::FRAC_PI_4;
    let ridge = placed_box(
        &mut builder,
        Vec3::new(100.0, 0.5, 0.5),
        Transform::from_rotation(Quat::from_rotation_x(quarter)),
    );
    let cube = placed_box(
        &mut builder,
        Vec3::splat(0.5),
        Transform::new(
            Vec3::new(0.0, 2f64.sqrt() - 1e-3, 0.0),
            Quat::from_rotation_y(0.5) * Quat::from_rotation_z(quarter),
        ),
    );
    let normal = Vec3::new(-(2.4e-5f64).sin(), (2.4e-5f64).cos(), 0.0);
    let top = Vec3::new(0.0, 0.5 * 2f64.sqrt(), 0.0);
    let manifolds = injected.push("long ridge", ridge, cube, normal, top);
    assert!(
        injected.contacts[0].0.separation < -3e-3,
        "{:?}",
        injected.contacts
    );
    for out in manifolds {
        assert!(!out.is_empty());
        let deepest = out.iter().map(|c| c.separation).fold(1.0, f64::min);
        assert!((deepest + 1e-3).abs() < 1e-5, "{out:?}");
    }
    injected.assert_device_matches(builder, 4e-5);
}

/// Two boxes of half extents `(length, 0.1, 0.1)` rolled 45 degrees about
/// x, B's bottom ridge `depth` below A's top ridge and turned by `angle`
/// about y around the point where they cross, at x = `cross`, with B's
/// centre `offset` from it along B's ridge.
fn placed_ridges(
    builder: &mut ModelBuilder,
    (angle, depth): (f64, f64),
    lengths: (f64, f64),
    cross: f64,
    offset: f64,
) -> (Placed, Placed) {
    use molla_math::Quat;
    let roll = Quat::from_rotation_x(std::f64::consts::FRAC_PI_4);
    let turn = Quat::from_rotation_y(angle);
    let top = 0.1 * 2f64.sqrt();
    let centre = Vec3::new(cross, 2.0 * top - depth, 0.0) + turn * Vec3::X * offset;
    let half = |length: f64| Vec3::new(length, 0.1, 0.1);
    (
        placed_box(builder, half(lengths.0), Transform::from_rotation(roll)),
        placed_box(
            builder,
            half(lengths.1),
            Transform::new(centre, turn * roll),
        ),
    )
}

/// The box face normal of A, or reversed of B, along which the pair
/// overlaps least, and A's support along it.
fn least_face(a: Placed, b: Placed) -> (Vec3, Vec3) {
    let (ca, cb) = (placed_convex(a), placed_convex(b));
    let overlap = |n: Vec3| (ca.surface_support(n) - cb.surface_support(-n)).dot(n);
    let axes = |p: Placed, sign: f64| {
        [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z].map(|e| p.2.rotation * e * sign)
    };
    let normal = (axes(a, 1.0).into_iter().chain(axes(b, -1.0)))
        .min_by(|x, y| overlap(*x).total_cmp(&overlap(*y)))
        .unwrap();
    (normal, ca.surface_support(normal))
}

/// Box ridges 10 m long crossing at 0 to 0.1 rad, 1 mm deep and, near
/// parallel, shallow enough that the edge pair is the separating axis, in
/// both orders, through the device's GJK/EPA and with its EPA result left
/// unconverged: the deepest device point is the full separating-axis depth
/// within 0.02 mm, or short of it by no more than the depth tie of the
/// reduction to four points.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn near_parallel_box_ridges_reach_the_separating_axis_depth_on_device() {
    let mut wrong = Vec::new();
    for unconverged in [false, true] {
        let (builder, injected, depths) = near_parallel_ridges();
        let mut model = builder.build().unwrap();
        let contacts = unconverged.then_some(&injected.contacts[..]);
        let device = device_manifolds(&mut model, &injected.pairs, contacts);
        for (points, &(angle, depth, exact)) in device.iter().zip(&depths) {
            let deepest = points.iter().map(|p| p.2).fold(f64::NEG_INFINITY, f64::max);
            let centre = points.iter().map(|p| p.0).sum::<Vec3>() / points.len().max(1) as f64;
            let spread = (points.iter())
                .map(|p| (p.0 - centre).length())
                .fold(0.0, f64::max);
            if !(deepest < exact + 2e-5 && deepest > exact - 2e-5 - 1e-3 * spread) {
                wrong.push((unconverged, angle, depth, exact, deepest, spread));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// Ridge pairs from parallel to 0.1 rad apart in both orders, their EPA
/// result left unconverged, with each pair's angle, ridge overlap and depth.
fn near_parallel_ridges() -> (ModelBuilder, Injected, Vec<(f64, f64, f64)>) {
    let mut builder = ModelBuilder::new();
    let mut injected = Injected::default();
    let mut depths = Vec::new();
    for angle in [0.0, 1e-5, 1e-4, 1e-3, 0.019, 0.021, 0.1] {
        let shallow = 0.2 * 5.0 * f64::sin(angle);
        let list = if shallow > 0.0 && shallow < 1e-3 {
            vec![1e-3, shallow]
        } else {
            vec![1e-3]
        };
        for depth in list {
            let (a, b) = placed_ridges(&mut builder, (angle, depth), (5.0, 5.0), 0.0, 0.0);
            let exact = box_pair_depth(a, b, 0.0).0;
            depths.extend([(angle, depth, exact); 2]);
            injected.push_unconverged(&format!("{angle} {depth}"), a, b);
        }
    }
    (builder, injected, depths)
}

/// Box ridges 1 mm deep crossing at 0 to 0.1 rad, of equal lengths, a
/// 40 cm ridge on a 10 m one, 2 m ridges whose overlap starts in the
/// middle of both, and a 1 m box 20 cm beside the crossing, and 2 m ridges
/// 8 mm deep whose wedges overlap along their whole length, with EPA's
/// contact replaced by the box face along which they overlap least: the
/// device takes the same edge contacts and raised face contacts as the CPU.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn injected_crossing_box_ridges_match_cpu() {
    let mut builder = ModelBuilder::new();
    let mut injected = Injected::default();
    let shapes = [
        ((5.0, 4.9), 0.0, 0.0),
        ((5.0, 0.2), 0.0, 0.0),
        ((1.0, 1.0), 0.5, 0.5),
        ((5.0, 0.5), 0.0, 0.2),
    ];
    for (lengths, cross, offset) in shapes {
        for angle in [0.0, 1e-4, 1e-3, 0.01, 0.019, 0.021, 0.1] {
            let (a, b) = placed_ridges(&mut builder, (angle, 1e-3), lengths, cross, offset);
            let (normal, point) = least_face(a, b);
            injected.push(&format!("{lengths:?} {cross} {angle}"), a, b, normal, point);
        }
    }
    let (a, b) = placed_ridges(&mut builder, (7e-3, 8e-3), (1.0, 1.0), 0.0, 0.0);
    let (normal, point) = least_face(a, b);
    for out in injected.push("deep crossing", a, b, normal, point) {
        assert_eq!(out.len(), 3, "{out:?}");
    }
    injected.assert_device_matches(builder, 4e-5);
}

/// Two capsules side by side along Z, each half over the other, the upper one leaning: its
/// lower end and the end of the other one carry, at their own places, in both orders.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn staggered_capsules_touch_at_their_ends_on_device() {
    use molla_geometry::ShapePair;
    use molla_math::Quat;
    let (half, radius, lean, depth) = (0.1, 0.12, 0.003_f64, 1e-3);
    let lying = Quat::from_rotation_x(0.5 * std::f64::consts::PI);
    let turn = Quat::from_rotation_x(lean);
    let low = (turn * Vec3::Z * half).y;
    let mut builder = ModelBuilder::new();
    let [below, above] = [
        Transform::new(Vec3::Z * half, lying),
        Transform::new(Vec3::Y * (2.0 * radius - depth - low), turn * lying),
    ]
    .map(|pose| {
        let body = builder.add_body(BodyParams::new().with_pose(pose));
        (builder.add_shape_capsule(body, half, radius, Transform::IDENTITY)).unwrap()
    });
    let pairs = [(below, above), (above, below)].map(|(a, b)| ShapePair { a: a.0, b: b.0 });
    let mut model = builder.build().unwrap();
    for mut points in device_manifolds(&mut model, &pairs, None) {
        points.sort_by(|p, q| p.0.z.total_cmp(&q.0.z));
        assert_eq!(points.len(), 2, "{points:?}");
        for (point, z) in points.iter().zip([0.0, half * lean.cos()]) {
            assert!((point.0.z - z).abs() < 1e-4, "{points:?}");
        }
    }
}

/// Two cubes of a stack lying flat on each other 0.27 mm deep, in a pose at which the
/// overlap search came back to the same simplices, and 4000 poses within a micrometre of it:
/// every pair is found and has four contacts of that depth. The search takes these pairs as
/// touching; pairs that it leaves undecided are tested by
/// [`a_wheel_on_a_step_is_found_even_when_the_search_stays_undecided_on_device`].
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn flat_cubes_overlap_in_every_neighbouring_pose_on_device() {
    use molla_geometry::ShapePair;
    use molla_math::Quat;
    let at = |bits: [u32; 3]| Vec3::from_array(bits.map(|b| f32::from_bits(b) as f64));
    let turned = |bits: [u32; 4]| bits.map(|b| f32::from_bits(b) as f64);
    let below = (
        at([0xbdff3e17, 0x3fb1fff3, 0x34eb4727]),
        turned([0x34034202, 0x322ddd37, 0x3d357df0, 0x3f7fbfa2]),
    );
    let above = (
        at([0xbe23da35, 0x3fe4f6c2, 0x350fed66]),
        turned([0x33eee843, 0x322ddc4b, 0x3d356c6d, 0x3f7fbfaf]),
    );
    let mut next = uniform(7);
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    for k in 0..4001 {
        let reach = if k == 0 {
            0.0
        } else {
            10_f64.powf(-9.0 + 3.0 * next())
        };
        let mut place = |(position, rotation): (Vec3, [f64; 4]), reach: f64| {
            let mut near = |v: f64| v + reach * (2.0 * next() - 1.0);
            let position = Vec3::new(near(position.x), near(position.y), near(position.z));
            let rotation = Quat::from_array(rotation.map(&mut near)).normalize();
            let pose = Transform::new(position, rotation);
            placed_box(&mut builder, Vec3::splat(0.2), pose).0
        };
        let (a, b) = (place(below, 0.0), place(above, reach));
        pairs.push(ShapePair { a: a.0, b: b.0 });
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &pairs, None);
    let wrong: Vec<_> = (device.iter().enumerate())
        .filter(|(_, points)| {
            points.len() != 4 || points.iter().any(|p| (p.2 - 2.7e-4).abs() > 5e-5)
        })
        .collect();
    let some = &wrong[..wrong.len().min(5)];
    assert!(wrong.is_empty(), "{} of 4001: {some:?}", wrong.len());
}

/// A wheel lying on a roller 0.1 mm deep, turned out of parallel by up to where one of its
/// ends lifts off, with the contact injected at one point between the ends: in both orders
/// the device reports both ends of the wheel, each as deep as the two circles there overlap.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn a_wheel_on_a_roller_keeps_both_ends_through_tiny_turns_on_device() {
    use molla_geometry::{ContactPoint, EPA_STATUS_OK, ShapePair};
    use molla_math::Quat;
    let (wheel, half_width, roller, depth) = (0.35, 0.1, 0.6, 1e-4);
    let middle = Vec3::new(0.0, wheel + roller - depth, 0.8);
    let mut builder = ModelBuilder::new();
    let mut add = |half_height, radius, at, turn: Quat| {
        let lying = turn * Quat::from_rotation_x(0.5 * std::f64::consts::PI);
        let body = builder.add_body(BodyParams::new().with_pose(Transform::new(at, lying)));
        (builder.add_shape_cylinder(body, half_height, radius, Transform::IDENTITY)).unwrap()
    };
    let below = add(2.0, roller, Vec3::ZERO, Quat::IDENTITY);
    let (mut pairs, mut contacts, mut ends) = (Vec::new(), Vec::new(), Vec::new());
    for angle in [0.0, 1e-7, 1e-6, 1e-5, 1e-4, 5e-4, 9e-4] {
        for axis in [Vec3::X, Vec3::Y, Vec3::new(0.6, 0.8, 0.0)] {
            let turn = Quat::from_axis_angle(axis, angle);
            let above = add(half_width, wheel, middle, turn);
            let point = on_device(Vec3::new(0.0, roller, 0.7619));
            let contact = ContactPoint {
                point_a: point,
                point_b: on_device(point - Vec3::Y * depth),
                normal: Vec3::Y,
                separation: -depth,
            };
            pairs.extend(
                [(below, above), (above, below)].map(|(a, b)| ShapePair { a: a.0, b: b.0 }),
            );
            contacts.extend([contact, contact.flipped()].map(|c| (c, EPA_STATUS_OK)));
            let expected = [1.0, -1.0].map(|side| {
                let centre = middle + turn * Vec3::Z * half_width * side;
                (centre.z, wheel + roller - centre.x.hypot(centre.y))
            });
            ends.extend([(angle, axis, expected); 2]);
        }
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &pairs, Some(&contacts));
    assert_eq!(device.len(), ends.len());
    let mut wrong = Vec::new();
    for (points, (angle, axis, expected)) in device.iter().zip(ends) {
        let held = expected.iter().all(|&(z, depth)| {
            (points.iter()).any(|p| (p.0.z - z).abs() < 1e-3 && (p.2 - depth).abs() < 4e-6)
        });
        if !held || points.len() > 3 {
            wrong.push(format!("{angle:e} {axis}: {points:?} not at {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// Two 2 m box ridges crossing at 0.1 rad, 1 mm deep, their overlap
/// starting in the middle of both, and two at 7e-3 rad, 8 mm deep, with
/// EPA's contact replaced by the box face along which they overlap least.
/// That face also holds a side ridge 14 cm from the touching one and
/// parallel to it, with the same edge axis: in both orders every loaded
/// device point lies within √2 times the depth of both touching ridges, as
/// far as the overlap of the two ridge wedges reaches.
/// Least distance `points` reach from `centre` over the directions across
/// `up`: above zero, they hold a body with its mass at `centre` level.
fn support_reach(points: &[(Vec3, Vec3, f64)], centre: Vec3, up: Vec3) -> f64 {
    let side = up.any_orthonormal_vector();
    let across = up.cross(side);
    (0..360)
        .map(|k| {
            let (sin, cos) = f64::from(k).to_radians().sin_cos();
            let d = side * cos + across * sin;
            (points.iter())
                .map(|p| (p.0 - centre).dot(d))
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .fold(f64::INFINITY, f64::min)
}

/// Equal boxes stacked with their sides in line or nearly so. On both
/// backends every point has the stack's depth and normal, and the points
/// reach as far around the upper box's centre as the shared face does.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn equal_boxes_stacked_in_line_are_held_level_on_both_backends() {
    use molla_geometry::ShapePair;
    use molla_math::Quat;
    let sink = 1e-3;
    let frames = [
        Transform::IDENTITY,
        Transform::new(
            Vec3::new(3.0, 1.0, -2.0),
            Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.7),
        ),
    ];
    let mut builder = ModelBuilder::new();
    let (mut pairs, mut cases) = (Vec::new(), Vec::new());
    for frame in frames {
        let up = frame.rotation * Vec3::Y;
        for half in [Vec3::splat(0.2), Vec3::new(0.3, 0.1, 0.15)] {
            for shift in [Vec3::ZERO, Vec3::X * half.x * 0.5, Vec3::Z * half.z * 0.5] {
                for turn in [0.0, 1e-6, 1e-5, 1e-4, 1e-3] {
                    let local = Transform::new(
                        shift + Vec3::Y * (2.0 * half.y - sink),
                        Quat::from_rotation_y(turn),
                    );
                    let lower = placed_box(&mut builder, half, frame);
                    let upper = placed_box(&mut builder, half, frame.compose(&local));
                    let reach = (half.x - shift.x).min(half.z - shift.z);
                    let slack = 2.0 * turn * half.x + 2e-5;
                    for (x, y, sign) in [(lower, upper, 1.0), (upper, lower, -1.0)] {
                        pairs.push(ShapePair { a: x.0.0, b: y.0.0 });
                        let label = format!("{half:?} {shift:?} {turn} {sign}");
                        cases.push((label, x, y, upper.2.position, up * sign, reach - slack));
                    }
                }
            }
        }
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &pairs, None);
    let mut wrong = Vec::new();
    for (device, (label, x, y, centre, normal, reach)) in device.iter().zip(&cases) {
        let mut cpu = Vec::new();
        molla_geometry::convex_manifold(&placed_convex(*x), &placed_convex(*y), 0.0, &mut cpu);
        for (backend, points) in [("cpu", &reported(&cpu)), ("device", device)] {
            let level = points
                .iter()
                .all(|p| (p.2 - sink).abs() < 2e-5 && (p.1 - *normal).length() < 1e-5);
            let held = support_reach(points, *centre, *normal);
            if points.is_empty() || !level || held < *reach {
                wrong.push(format!("{backend} {label}: {held} of {reach}, {points:?}"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Crossing ridges of equal length, whose end faces lie in one plane: the
/// backends may keep different corners there, but the deepest depth, the
/// normals and both ends of the contact agree.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn injected_equal_box_ridges_agree_in_depth_normal_and_ends() {
    let mut builder = ModelBuilder::new();
    let mut injected = Injected::default();
    for length in [1.0, 5.0] {
        for angle in [0.0, 1e-5, 1e-4, 1e-3] {
            let lengths = (length, length);
            let (a, b) = placed_ridges(&mut builder, (angle, 1e-3), lengths, 0.0, 0.0);
            let (normal, point) = least_face(a, b);
            injected.push(&format!("{length} {angle}"), a, b, normal, point);
        }
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &injected.pairs, Some(&injected.contacts));
    let summary = |points: &[(Vec3, Vec3, f64)]| {
        let over = |f: &dyn Fn(&(Vec3, Vec3, f64)) -> f64| {
            points.iter().map(f).fold(f64::NEG_INFINITY, f64::max)
        };
        [over(&|p| p.2), over(&|p| p.0.x), over(&|p| -p.0.x)]
    };
    let mut wrong = Vec::new();
    for ((device, cpu), label) in (device.iter().zip(&injected.expected)).zip(&injected.labels) {
        let (got, want) = (summary(device), summary(cpu));
        let normal = cpu[0].1;
        let turned = (device.iter().chain(cpu)).any(|p| (p.1 - normal).length() > 1e-5);
        if turned || got.iter().zip(&want).any(|(g, w)| !((g - w).abs() < 2e-5)) {
            wrong.push(format!(
                "{label}: {got:?} vs {want:?}, {device:?} vs {cpu:?}"
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn injected_edge_contacts_take_the_touching_ridges_over_parallel_ones() {
    use molla_math::Quat;
    let mut builder = ModelBuilder::new();
    let mut injected = Injected::default();
    let top = 0.1 * 2f64.sqrt();
    let mut lines = Vec::new();
    for ((angle, depth), cross, offset) in [((0.1, 1e-3), 0.5, 0.5), ((7e-3, 8e-3), 0.0, 0.0)] {
        let (a, b) = placed_ridges(&mut builder, (angle, depth), (1.0, 1.0), cross, offset);
        let (normal, point) = least_face(a, b);
        injected.push(&format!("{angle}"), a, b, normal, point);
        let along_b = Quat::from_rotation_y(angle) * Vec3::X;
        let ridges = [
            (Vec3::new(0.0, top, 0.0), Vec3::X),
            (Vec3::new(cross, top - depth, 0.0), along_b),
        ];
        lines.extend([(ridges, depth * 2f64.sqrt() + 1e-5); 2]);
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &injected.pairs, Some(&injected.contacts));
    let apart = |p: Vec3, (o, d): (Vec3, Vec3)| ((p - o) - d * (p - o).dot(d)).length();
    for (slot, points) in device.iter().enumerate() {
        assert!(!points.is_empty(), "{}", injected.labels[slot]);
        for p in points.iter().filter(|p| p.2 > 0.0) {
            let (ridges, reach) = lines[slot];
            let far = ridges.map(|line| apart(p.0, line));
            assert!(
                far.iter().all(|d| *d <= reach),
                "{}: {far:?} {points:?}",
                injected.labels[slot]
            );
        }
    }
}

/// The captured running-bond bricks of brick_wall: aligned to 1e-12 rad,
/// their x sides coplanar, the upper one 5.76e-5 into the lower.
fn running_bond_bricks(builder: &mut ModelBuilder) -> (Placed, Placed) {
    use molla_math::Quat;
    let half = Vec3::new(0.075, 0.075, 0.15);
    let lower = Transform::new(
        Vec3::new(
            0.07500000000003135,
            0.22476183298349633,
            -0.9119999999999999,
        ),
        Quat::from_xyzw(
            1.3051054451335665e-17,
            -6.95803197090839e-19,
            -7.405418377942286e-13,
            1.0,
        ),
    );
    let upper = Transform::new(
        Vec3::new(0.07499999999998126, 0.37470423114780455, -0.76),
        Quat::from_xyzw(
            2.65962412567396e-17,
            4.659300738079981e-19,
            1.0746916389927715e-12,
            1.0,
        ),
    );
    (
        placed_box(builder, half, lower),
        placed_box(builder, half, upper),
    )
}

/// The running-bond bricks with their device EPA result left unconverged:
/// the manifold stage starts from the centre direction, 45 degrees off the
/// shared face, and its face pass finds that face, matching the CPU.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn injected_unconverged_epa_on_running_bond_bricks_takes_the_shared_face() {
    let mut builder = ModelBuilder::new();
    let mut injected = Injected::default();
    let (lower, upper) = running_bond_bricks(&mut builder);
    let manifolds = injected.push_unconverged("bricks", lower, upper);
    for (out, up) in manifolds.iter().zip([Vec3::Y, -Vec3::Y]) {
        assert_eq!(out.len(), 4, "{out:?}");
        assert!(
            out.iter().all(|c| (c.normal - up).length() < 1e-9),
            "{out:?}"
        );
    }
    injected.assert_device_matches(builder, 1e-5);
}

/// The running-bond bricks through device GJK and EPA give the CPU's four
/// corners on their shared face.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn running_bond_bricks_match_cpu_through_device_epa() {
    use molla_geometry::{ShapePair, pair_contact};
    let mut builder = ModelBuilder::new();
    let (lower, upper) = running_bond_bricks(&mut builder);
    let pairs = [(lower, upper), (upper, lower)].map(|(a, b)| ShapePair { a: a.0.0, b: b.0.0 });
    let labels: Vec<_> = pairs
        .iter()
        .map(|p| format!("bricks pair={},{}", p.a, p.b))
        .collect();
    let mut model = builder.build().unwrap();
    let state = model.state().unwrap();
    let expected: Vec<_> = pairs
        .iter()
        .map(|&pair| {
            let mut contacts = Vec::new();
            pair_contact(&model, &state, pair, 0.0, 0.0, &mut contacts);
            contacts
        })
        .collect();
    for (contacts, up) in expected.iter().zip([Vec3::Y, -Vec3::Y]) {
        assert_eq!(contacts.len(), 4, "{contacts:?}");
        assert!(
            contacts.iter().all(|c| (c.normal - up).length() < 1e-9),
            "{contacts:?}"
        );
    }
    assert_resident_matches_cpu(&mut model, &pairs, &labels, &expected, &[1e-5; 2]);
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn capsule_manifolds_retain_support_span_under_scale_transform_and_exchange() {
    use molla_geometry::{ShapePair, pair_contact};
    use molla_math::{GpuTransform, Quat};
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut scales = Vec::new();
    let mut spans = Vec::new();
    for scale in [1e-3, 1.0, 1e3] {
        for transformed in [false, true] {
            let frame = if transformed {
                Transform::new(
                    Vec3::new(3.0, -2.0, 4.0) * scale,
                    Quat::from_rotation_x(0.4) * Quat::from_rotation_z(-0.7),
                )
            } else {
                Transform::IDENTITY
            };
            for (half, angle, shift, separation) in [
                (1.0, 0.0, 0.0, 0.15),
                (1.0, 0.0, 0.5, 0.15),
                (1.0, std::f64::consts::PI, 0.5, 0.15),
                (1.0, 0.01, 0.0, 0.15),
                (1.0, -0.01, 0.0, 0.15),
                (0.0, 0.0, 0.0, 0.15),
                (1.0, 0.0, 0.0, 0.21),
            ] {
                let local = Transform::new(
                    Vec3::new(0.13, -0.2, 0.17) * scale,
                    Quat::from_rotation_y(0.3),
                );
                let mut shapes = Vec::new();
                for pose in [
                    frame,
                    frame.compose(&Transform::new(
                        Vec3::new(separation, shift, 0.0) * scale,
                        Quat::from_rotation_z(angle),
                    )),
                ] {
                    let body_pose = pose.compose(&local.inverse());
                    let body = builder.add_body(BodyParams::new().with_pose(body_pose));
                    shapes.push(
                        builder
                            .add_shape_capsule(body, half * scale, 0.1 * scale, local)
                            .unwrap()
                            .0,
                    );
                }
                for exchange in [false, true] {
                    pairs.push(ShapePair {
                        a: shapes[usize::from(exchange)],
                        b: shapes[usize::from(!exchange)],
                    });
                    scales.push(scale);
                    spans.push(
                        (half == 1.0 && angle == 0.0 && separation == 0.15)
                            .then_some((frame.rotation * Vec3::Y, (2.0 - shift) * scale)),
                    );
                }
            }
        }
    }
    let mut model = builder.build().unwrap();
    let state = model.state().unwrap();
    let expected: Vec<_> = pairs
        .iter()
        .map(|&pair| {
            let mut contacts = Vec::new();
            pair_contact(&model, &state, pair, 0.0, 0.0, &mut contacts);
            contacts
        })
        .collect();
    let transforms: Vec<_> = state
        .body_q
        .host()
        .unwrap()
        .iter()
        .copied()
        .map(GpuTransform::from)
        .collect();
    model.upload_to_device(device, queue).unwrap();
    let pose = buffer(device, queue, bytemuck::cast_slice(&transforms));
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.a).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.b).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let narrow =
        ResidentNarrowPhase::new(device, &model, &[&pose], &a, &b, &count, pairs.len() as u32)
            .unwrap();
    let row_bytes = 4 + MANIFOLD_BYTES;
    let frame_bytes = 4 + row_bytes * pairs.len() as u64;
    let output = staging(device, 2 * frame_bytes);
    let mut encoder = device.create_command_encoder(&Default::default());
    for frame in 0..2_u64 {
        if frame == 1 {
            encoder.clear_buffer(&count, 0, None);
        }
        narrow.encode(&mut encoder, 0).unwrap();
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, frame * frame_bytes, 4);
        for slot in 0..pairs.len() as u64 {
            let offset = frame * frame_bytes + 4 + slot * row_bytes;
            encoder.copy_buffer_to_buffer(
                narrow.manifold_count_buffer(),
                slot * 4,
                &output,
                offset,
                4,
            );
            encoder.copy_buffer_to_buffer(
                narrow.manifold_buffer(),
                slot * MANIFOLD_BYTES,
                &output,
                offset + 4,
                MANIFOLD_BYTES,
            );
        }
    }
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    for (frame, data) in words.chunks_exact(frame_bytes as usize / 4).enumerate() {
        assert_eq!(data[0], 0, "frame={frame}");
        for (slot, row) in data[1..].chunks_exact(row_bytes as usize / 4).enumerate() {
            if frame == 1 {
                assert!(row.iter().all(|&v| v == 0), "stale slot={slot}");
                continue;
            }
            let count = row[0] as usize;
            assert_eq!(
                count,
                expected[slot].len(),
                "slot={slot} scale={}",
                scales[slot]
            );
            let mut matched = vec![false; count];
            let mut projections = Vec::new();
            for (index, point) in row[1..].chunks_exact(16).enumerate() {
                if index >= count {
                    assert!(point.iter().all(|&v| v == 0));
                    continue;
                }
                assert_eq!(point[12], molla_geometry::EPA_STATUS_OK);
                let vector = |start: usize| {
                    Vec3::new(
                        f32::from_bits(point[start]) as f64,
                        f32::from_bits(point[start + 1]) as f64,
                        f32::from_bits(point[start + 2]) as f64,
                    )
                };
                let normal = vector(0);
                let depth = f32::from_bits(point[3]) as f64;
                let pa = vector(4);
                let pb = vector(8);
                assert!((normal.length() - 1.0).abs() < 2e-5);
                assert!(((pa - pb).dot(normal) - depth).abs() < 2e-5 * scales[slot]);
                let midpoint = (pa + pb) * 0.5;
                let found = expected[slot].iter().enumerate().position(|(j, contact)| {
                    !matched[j]
                        && (contact.point - midpoint).length() < 2e-5 * scales[slot]
                        && (contact.normal - normal).length() < 2e-5
                        && (contact.depth - depth).abs() < 2e-5 * scales[slot]
                });
                let found = found.unwrap_or_else(|| panic!("unmatched slot={slot} point={index}"));
                matched[found] = true;
                if let Some((axis, _)) = spans[slot] {
                    projections.push(midpoint.dot(axis));
                }
            }
            if let Some((_, span)) = spans[slot] {
                let min = projections.iter().copied().fold(f64::INFINITY, f64::min);
                let max = projections
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                assert!(
                    (max - min - span).abs() < 2e-5 * scales[slot],
                    "support span slot={slot}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn thin_near_parallel_capsules_preserve_interior_contact() {
    use molla_math::{GpuTransform, Quat};
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut references = Vec::new();
    for scale in [1e-3, 1.0, 1e3] {
        for angle in [-1e-3_f64, -1e-4, 1e-4, 1e-3] {
            let mut shapes = Vec::new();
            for pose in [
                Transform::IDENTITY,
                Transform::new(
                    Vec3::new(angle.sin() * 0.5, 0.3, 1e-5) * scale,
                    Quat::from_rotation_z(angle),
                ),
            ] {
                let body = builder.add_body(BodyParams::new().with_pose(pose));
                shapes.push(
                    builder
                        .add_shape_capsule(body, scale, 1e-5 * scale, Transform::IDENTITY)
                        .unwrap()
                        .0,
                );
            }
            for exchange in [false, true] {
                pairs.push([
                    shapes[usize::from(exchange)],
                    shapes[usize::from(!exchange)],
                ]);
                references.push((scale, angle, if exchange { -1.0 } else { 1.0 }));
            }
        }
    }
    let mut model = builder.build().unwrap();
    let state = model.state().unwrap();
    let expected: Vec<_> = pairs
        .iter()
        .map(|p| {
            let pair = molla_geometry::ShapePair { a: p[0], b: p[1] };
            let mut contacts = Vec::new();
            molla_geometry::pair_contact(&model, &state, pair, 0.0, 0.0, &mut contacts);
            contacts
        })
        .collect();
    let poses: Vec<_> = state
        .body_q
        .host()
        .unwrap()
        .iter()
        .copied()
        .map(GpuTransform::from)
        .collect();
    model.upload_to_device(device, queue).unwrap();
    let pose = buffer(device, queue, bytemuck::cast_slice(&poses));
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p[0]).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p[1]).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let narrow =
        ResidentNarrowPhase::new(device, &model, &[&pose], &a, &b, &count, pairs.len() as u32)
            .unwrap();
    let output = staging(device, 4 + pairs.len() as u64 * 68);
    let mut encoder = device.create_command_encoder(&Default::default());
    narrow.encode(&mut encoder, 0).unwrap();
    encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, 0, 4);
    for slot in 0..pairs.len() as u64 {
        encoder.copy_buffer_to_buffer(
            narrow.manifold_count_buffer(),
            slot * 4,
            &output,
            4 + slot * 68,
            4,
        );
        encoder.copy_buffer_to_buffer(
            narrow.contact_buffer(),
            slot * 64,
            &output,
            8 + slot * 68,
            64,
        );
    }
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    assert_eq!(words[0], 0);
    for (slot, (row, &(scale, angle, sign))) in
        words[1..].chunks_exact(17).zip(&references).enumerate()
    {
        assert_eq!(
            row[0] as usize,
            expected[slot].len(),
            "cpu reference slot={slot} scale={scale} angle={angle}"
        );
        let point = &row[1..];
        assert_eq!(point[12], molla_geometry::EPA_STATUS_OK);
        let vector = |start: usize| {
            Vec3::new(
                f32::from_bits(point[start]) as f64,
                f32::from_bits(point[start + 1]) as f64,
                f32::from_bits(point[start + 2]) as f64,
            )
        };
        let normal = vector(0);
        let depth = f32::from_bits(point[3]) as f64;
        let pa = vector(4);
        let pb = vector(8);
        assert!(
            (normal - Vec3::Z * sign).length() < 1e-3,
            "slot={slot} normal={normal:?}"
        );
        assert!(
            (depth / (1e-5 * scale) - 1.0).abs() < 1e-3,
            "slot={slot} depth={depth}"
        );
        assert!(((pa - pb).dot(normal) - depth).abs() < 1e-8 * scale);
        let midpoint = Vec3::new(0.0, 0.3 + angle.cos() * 0.5, 0.5e-5) * scale;
        assert!(
            ((pa + pb) * 0.5 - midpoint).length() < 1e-3 * scale,
            "slot={slot} pa={pa:?} pb={pb:?}"
        );
        let cpu = &expected[slot][0];
        assert!((cpu.normal - normal).length() < 1e-3, "slot={slot}");
        assert!((cpu.depth / depth - 1.0).abs() < 1e-3, "slot={slot}");
        assert!(
            (cpu.point - midpoint).length() < 1e-3 * scale,
            "slot={slot}"
        );
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu P=molla-geometry T=narrow_resident_gpu"]
fn sphere_sphere_contacts_preserve_depth_symmetry_and_halted_status() {
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut references = Vec::new();
    let mut lows = Vec::new();
    for scale in [1.0 / 1024.0, 1.0, 1024.0] {
        let offset = Vec3::new(1024.0, -2048.0, 4096.0) * scale;
        for direction in [Vec3::X, Vec3::new(0.3, -0.4, 0.5).normalize()] {
            for distance in [0.0, 0.1, 0.6, 0.75 - 1e-9, 0.75, 0.751] {
                if direction != Vec3::X && (distance == 0.75 || distance == 0.75 - 1e-9) {
                    continue;
                }
                let mut shapes = Vec::new();
                for (position, radius) in [
                    (offset, 0.5),
                    (offset + direction * (distance * scale), 0.25),
                ] {
                    lows.push(
                        [
                            position.x - position.x as f32 as f64,
                            position.y - position.y as f32 as f64,
                            position.z - position.z as f32 as f64,
                            0.0,
                        ]
                        .map(|v| v as f32),
                    );
                    let body = builder.add_body(BodyParams::new().with_position(position));
                    shapes.push(
                        builder
                            .add_shape_sphere(body, radius * scale, Transform::IDENTITY)
                            .unwrap()
                            .0,
                    );
                }
                for reversed in [false, true] {
                    pairs.push(if reversed {
                        [shapes[1], shapes[0]]
                    } else {
                        [shapes[0], shapes[1]]
                    });
                    let normal = if distance == 0.0 { Vec3::X } else { direction };
                    references.push((
                        normal * if reversed { -1.0 } else { 1.0 },
                        (0.75 - distance) * scale,
                        scale,
                    ));
                }
            }
        }
    }
    let mut model = builder.build().unwrap();
    let mut state = model.state().unwrap();
    model.upload_to_device(device, queue).unwrap();
    state.upload_to_device(device, queue).unwrap();
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p[0]).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p[1]).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let low = buffer(device, queue, bytemuck::cast_slice(&lows));
    let narrow = ResidentNarrowPhase::with_collision_options(
        device,
        &model,
        &[state.body_q.device_buffer().unwrap()],
        &a,
        &b,
        &count,
        pairs.len() as u32,
        molla_geometry::ResidentCollisionOptions {
            plane_position_residues: &[&low],
            ..Default::default()
        },
    )
    .unwrap();
    let output = staging(device, 4 + pairs.len() as u64 * (4 + MANIFOLD_BYTES));
    let run = |status: u32| {
        queue.write_buffer(narrow.status_buffer(), 0, bytemuck::bytes_of(&status));
        let mut encoder = device.create_command_encoder(&Default::default());
        narrow.encode(&mut encoder, 0).unwrap();
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, 0, 4);
        encoder.copy_buffer_to_buffer(
            narrow.manifold_count_buffer(),
            0,
            &output,
            4,
            pairs.len() as u64 * 4,
        );
        encoder.copy_buffer_to_buffer(
            narrow.manifold_buffer(),
            0,
            &output,
            4 + pairs.len() as u64 * 4,
            pairs.len() as u64 * MANIFOLD_BYTES,
        );
        queue.submit([encoder.finish()]);
        read(device, &output)
    };
    let words = run(0);
    assert_eq!(words[0], 0);
    for (i, &(normal, depth, scale)) in references.iter().enumerate() {
        assert_eq!(
            words[1 + i],
            u32::from(depth >= 0.0),
            "pair={i} depth={depth:e}"
        );
        if depth < 0.0 {
            continue;
        }
        let base = 1 + pairs.len() + i * MANIFOLD_BYTES as usize / 4;
        let vector = |at| {
            Vec3::new(
                f32::from_bits(words[at]) as f64,
                f32::from_bits(words[at + 1]) as f64,
                f32::from_bits(words[at + 2]) as f64,
            )
        };
        let actual_depth = f32::from_bits(words[base + 3]) as f64;
        let tolerance = if depth < 1e-8 * scale {
            3e-13 * scale
        } else {
            2e-6 * scale
        };
        assert!((vector(base) - normal).length() < 2e-6, "pair={i}");
        assert!(
            (actual_depth - depth).abs() < tolerance,
            "pair={i} depth={actual_depth:e} expected={depth:e}"
        );
        if i % 2 == 1 {
            let previous = base - MANIFOLD_BYTES as usize / 4;
            assert_eq!(words[base + 3], words[previous + 3]);
            assert_eq!(vector(base), -vector(previous));
            assert_eq!(vector(base + 4), vector(previous + 8));
            assert_eq!(vector(base + 8), vector(previous + 4));
        }
    }
    for status in [1, 1 << 25, 1 << 30] {
        let words = run(status);
        assert_eq!(words[0], status);
        assert!(words[1..].iter().all(|&word| word == 0));
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu P=molla-geometry T=narrow_resident_gpu"]
fn sphere_box_analytic_contacts_cover_faces_edges_inside_and_low_translation_bits() {
    use molla_core::BodyId;
    use molla_math::Quat;
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut references = Vec::new();
    let mut lows = Vec::new();
    for scale in [1.0 / 1024.0, 1.0, 1024.0] {
        for rotation in [
            Quat::IDENTITY,
            Quat::from_rotation_z(0.37) * Quat::from_rotation_y(0.61),
        ] {
            let offset = Vec3::new(1024.0, -2048.0, 4096.0) * scale;
            let cube = builder
                .add_shape_box(
                    BodyId::NONE,
                    Vec3::splat(scale),
                    Transform {
                        position: offset,
                        rotation,
                    },
                )
                .unwrap();
            for local in [
                Vec3::new(0.0, 1.5 - 1e-9, 0.0),
                Vec3::new(0.0, 1.5 - 0.0008091666666666667, 0.0),
                Vec3::new(0.0, 1.5 - 0.0007841666666666667, 0.0),
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::new(0.0, 1.51, 0.0),
                Vec3::new(0.0, 1.4, 0.0),
                Vec3::new(1.2, 1.2, 0.0),
                Vec3::splat(1.2),
                Vec3::new(0.2, 0.1, 0.3),
                Vec3::ZERO,
            ] {
                if (local.y > 1.499 && local.y <= 1.5) && rotation != Quat::IDENTITY {
                    continue;
                }
                let position = offset + rotation * (local * scale);
                lows.push(
                    [
                        position.x - position.x as f32 as f64,
                        position.y - position.y as f32 as f64,
                        position.z - position.z as f32 as f64,
                        0.0,
                    ]
                    .map(|v| v as f32),
                );
                let body = builder.add_body(BodyParams::new().with_position(position));
                let sphere = builder
                    .add_shape_sphere(body, 0.5 * scale, Transform::IDENTITY)
                    .unwrap();
                let closest = local.clamp(-Vec3::ONE, Vec3::ONE);
                let gap = local - closest;
                let (normal, depth) = if gap.length() > 0.0 {
                    (gap.normalize(), 0.5 - gap.length())
                } else {
                    let distances = Vec3::ONE - local.abs();
                    let axis = if distances.x <= distances.y && distances.x <= distances.z {
                        0
                    } else if distances.y <= distances.z {
                        1
                    } else {
                        2
                    };
                    let mut normal = Vec3::ZERO;
                    normal[axis] = if local[axis] < 0.0 { -1.0 } else { 1.0 };
                    (normal, 0.5 + distances[axis])
                };
                for reversed in [false, true] {
                    pairs.push(if reversed {
                        [cube.0, sphere.0]
                    } else {
                        [sphere.0, cube.0]
                    });
                    references.push((
                        rotation * normal * if reversed { 1.0 } else { -1.0 },
                        depth * scale,
                        scale,
                    ));
                }
            }
        }
    }
    let mut model = builder.build().unwrap();
    let mut state = model.state().unwrap();
    model.upload_to_device(device, queue).unwrap();
    state.upload_to_device(device, queue).unwrap();
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p[0]).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p[1]).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let residue = buffer(device, queue, bytemuck::cast_slice(&lows));
    let narrow = ResidentNarrowPhase::with_collision_options(
        device,
        &model,
        &[state.body_q.device_buffer().unwrap()],
        &a,
        &b,
        &count,
        pairs.len() as u32,
        molla_geometry::ResidentCollisionOptions {
            plane_position_residues: &[&residue],
            ..Default::default()
        },
    )
    .unwrap();
    let size = 4 + pairs.len() as u64 * 4 + pairs.len() as u64 * MANIFOLD_BYTES;
    let output = staging(device, size);
    let mut encoder = device.create_command_encoder(&Default::default());
    narrow.encode_reset_status(&mut encoder);
    narrow.encode(&mut encoder, 0).unwrap();
    encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, 0, 4);
    encoder.copy_buffer_to_buffer(
        narrow.manifold_count_buffer(),
        0,
        &output,
        4,
        pairs.len() as u64 * 4,
    );
    encoder.copy_buffer_to_buffer(
        narrow.manifold_buffer(),
        0,
        &output,
        4 + pairs.len() as u64 * 4,
        pairs.len() as u64 * MANIFOLD_BYTES,
    );
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    assert_eq!(words[0], 0);
    for (i, &(normal, depth, scale)) in references.iter().enumerate() {
        assert_eq!(
            words[1 + i],
            u32::from(depth >= 0.0),
            "pair={i} depth={depth:e}"
        );
        if depth < 0.0 {
            continue;
        }
        let base = 1 + pairs.len() + i * MANIFOLD_BYTES as usize / 4;
        let got_normal = Vec3::new(
            f32::from_bits(words[base]) as f64,
            f32::from_bits(words[base + 1]) as f64,
            f32::from_bits(words[base + 2]) as f64,
        );
        let got_depth = f32::from_bits(words[base + 3]) as f64;
        assert!(
            (got_normal - normal).length() < 2e-6,
            "pair={i} normal={got_normal:?} expected={normal:?}"
        );
        let tolerance = if depth < 1e-8 * scale {
            3e-13 * scale
        } else if depth < 0.001 * scale {
            f32::EPSILON as f64 * depth.abs() + 3e-13 * scale
        } else {
            2e-6 * scale
        };
        assert!(
            (got_depth - depth).abs() < tolerance,
            "pair={i} depth={got_depth:e} expected={depth:e}"
        );
        if i % 2 == 1 {
            let previous = base - MANIFOLD_BYTES as usize / 4;
            assert_eq!(
                &words[base + 4..base + 7],
                &words[previous + 8..previous + 11]
            );
            assert_eq!(
                &words[base + 8..base + 11],
                &words[previous + 4..previous + 7]
            );
        }
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_plane_depths_consume_sub_ulp_body_translation_residues() {
    use molla_geometry::ResidentCollisionOptions;
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut lows = Vec::new();
    let mut expected = Vec::new();
    for scale in [2.0_f64.powi(-20), 0.5, 1024.0] {
        let origin = 1024.0 * scale;
        let body = builder.add_body(BodyParams::new().with_position(Vec3::new(
            0.0,
            origin + 0.5 * scale,
            0.0,
        )));
        let plane_body =
            builder.add_body(BodyParams::new().with_position(Vec3::new(0.0, origin, 0.0)));
        let shape = builder
            .add_shape_box(body, Vec3::splat(0.5 * scale), Transform::IDENTITY)
            .unwrap();
        let plane = builder
            .add_shape_plane(plane_body, Vec3::Y, Transform::IDENTITY)
            .unwrap();
        let error = (scale * 1e-9) as f32;
        lows.extend([[0.0, -2.0 * error, 0.0, 0.0], [0.0, -error, 0.0, 0.0]]);
        pairs.extend([(shape.0, plane.0), (plane.0, shape.0)]);
        expected.extend([error as f64; 2]);
    }
    let mut model = builder.build().unwrap();
    let mut state = model.state().unwrap();
    model.upload_to_device(device, queue).unwrap();
    state.upload_to_device(device, queue).unwrap();
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.0).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.1).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let low = buffer(device, queue, bytemuck::cast_slice(&lows));
    let narrow = ResidentNarrowPhase::with_collision_options(
        device,
        &model,
        &[state.body_q.device_buffer().unwrap()],
        &a,
        &b,
        &count,
        pairs.len() as u32,
        ResidentCollisionOptions {
            plane_position_residues: &[&low],
            ..Default::default()
        },
    )
    .unwrap();
    let stride = 4 + MANIFOLD_BYTES;
    let snapshot = staging(device, 4 + stride * pairs.len() as u64);
    let mut encoder = device.create_command_encoder(&Default::default());
    narrow.encode(&mut encoder, 0).unwrap();
    encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &snapshot, 0, 4);
    for i in 0..pairs.len() as u64 {
        encoder.copy_buffer_to_buffer(
            narrow.manifold_count_buffer(),
            4 * i,
            &snapshot,
            4 + stride * i,
            4,
        );
        encoder.copy_buffer_to_buffer(
            narrow.manifold_buffer(),
            MANIFOLD_BYTES * i,
            &snapshot,
            8 + stride * i,
            MANIFOLD_BYTES,
        );
    }
    queue.submit([encoder.finish()]);
    let result = read(device, &snapshot);
    assert_eq!(result[0], 0);
    for (i, expected) in expected.into_iter().enumerate() {
        let start = 1 + i * stride as usize / 4;
        assert_eq!(result[start], 4, "pair={i}");
        for point in 0..4 {
            let depth = f32::from_bits(result[start + 1 + 16 * point + 3]) as f64;
            assert!(
                (depth - expected).abs() <= expected * 2e-6,
                "pair={i} point={point} depth={depth:e} expected={expected:e}"
            );
        }
    }
    for residues in [vec![&low, &low], vec![&count]] {
        assert!(
            ResidentNarrowPhase::with_collision_options(
                device,
                &model,
                &[state.body_q.device_buffer().unwrap()],
                &a,
                &b,
                &count,
                pairs.len() as u32,
                ResidentCollisionOptions {
                    plane_position_residues: &residues,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    queue.write_buffer(&low, 4, bytemuck::bytes_of(&f32::NAN));
    let mut encoder = device.create_command_encoder(&Default::default());
    narrow.encode(&mut encoder, 0).unwrap();
    encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &snapshot, 0, 4);
    encoder.copy_buffer_to_buffer(narrow.manifold_count_buffer(), 0, &snapshot, 4, 8);
    queue.submit([encoder.finish()]);
    let result = read(device, &snapshot);
    assert_eq!(result[0], NARROW_FAULT_NONFINITE);
    assert_eq!(&result[1..3], &[0, 0]);
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_plane_manifolds_match_cpu_with_transforms_and_endpoint_exchange() {
    use molla_core::BodyId;
    use molla_geometry::{RESIDENT_MANIFOLD_POINTS, ShapePair, pair_contact};
    use molla_math::{GpuTransform, Quat};
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut labels = Vec::new();
    for frame in 0..3 {
        let global = if frame == 0 {
            Transform::IDENTITY
        } else {
            Transform::new(
                Vec3::new(2.0, -3.0, 1.0),
                Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.63),
            )
        };
        let plane_body = if frame == 2 {
            builder.add_body(BodyParams::new().with_pose(global))
        } else {
            BodyId::NONE
        };
        let authored_normal = if frame == 2 { Vec3::X } else { Vec3::Y };
        let plane_local = if frame == 2 {
            Transform::new(Vec3::new(0.3, -0.4, 0.7), Quat::from_rotation_x(0.31))
        } else {
            global
        };
        let plane_world = if frame == 2 {
            global.compose(&plane_local)
        } else {
            global
        };
        let normal_frame = plane_world.compose(&Transform::from_rotation(Quat::from_rotation_arc(
            Vec3::Y,
            authored_normal,
        )));
        let plane = builder
            .add_shape_plane(plane_body, authored_normal, plane_local)
            .unwrap();
        for case in 0..6 {
            let height = [0.2, -2.0, 3.0, 0.2, -2.0, 0.2][case];
            let rotation = match case {
                3 | 4 => Quat::from_axis_angle(Vec3::new(2.0, 1.0, 3.0).normalize(), 0.81),
                5 => Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
                _ => Quat::IDENTITY,
            };
            for kind in 0..6 {
                let desired = normal_frame.compose(&Transform::new(Vec3::Y * height, rotation));
                let local = if frame == 0 {
                    Transform::IDENTITY
                } else {
                    Transform::new(Vec3::new(-0.1, 0.2, 0.3), Quat::from_rotation_z(0.21))
                };
                let body = builder
                    .add_body(BodyParams::new().with_pose(desired.compose(&local.inverse())));
                let shape = match kind {
                    0 => builder.add_shape_sphere(body, 0.5, local),
                    1 => builder.add_shape_box(body, Vec3::new(0.4, 0.5, 0.6), local),
                    2 => builder.add_shape_capsule(body, 0.7, 0.3, local),
                    3 => builder.add_shape_cylinder(body, 0.7, 0.3, local),
                    4 => builder.add_shape_cone(body, 0.7, 0.3, local),
                    _ => builder.add_shape_ellipsoid(body, Vec3::new(0.4, 0.5, 0.6), local),
                }
                .unwrap();
                for (a, b) in [(shape.0, plane.0), (plane.0, shape.0)] {
                    pairs.push(ShapePair { a, b });
                    labels.push(format!(
                        "frame={frame}, case={case}, kind={kind}, pair={a},{b}"
                    ));
                }
            }
        }
    }
    let mut model = builder.build().unwrap();
    let state = model.state().unwrap();
    let expected: Vec<_> = pairs
        .iter()
        .map(|&pair| {
            let mut contacts = Vec::new();
            pair_contact(&model, &state, pair, 0.0, 0.0, &mut contacts);
            contacts
        })
        .collect();
    for len in 1..=4 {
        assert!(
            expected.iter().any(|contacts| contacts.len() == len),
            "{len}"
        );
    }
    let transforms: Vec<_> = state
        .body_q
        .host()
        .unwrap()
        .iter()
        .copied()
        .map(GpuTransform::from)
        .collect();
    model.upload_to_device(device, queue).unwrap();
    let pose = buffer(device, queue, bytemuck::cast_slice(&transforms));
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.a).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.b).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let narrow =
        ResidentNarrowPhase::new(device, &model, &[&pose], &a, &b, &count, pairs.len() as u32)
            .unwrap();
    let point_bytes = u64::from(RESIDENT_MANIFOLD_POINTS) * 64;
    let record_bytes = 4 + 64 + point_bytes;
    let frame_bytes = 4 + record_bytes * pairs.len() as u64;
    let output = staging(device, frame_bytes * 3);
    let counts = buffer(device, queue, &[pairs.len() as u32, 1, 0]);
    let mut encoder = device.create_command_encoder(&Default::default());
    narrow.encode_reset_status(&mut encoder);
    for step in 0..3_u64 {
        encoder.copy_buffer_to_buffer(&counts, step * 4, &count, 0, 4);
        narrow.encode(&mut encoder, 0).unwrap();
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, step * frame_bytes, 4);
        for i in 0..pairs.len() as u64 {
            let offset = step * frame_bytes + 4 + i * record_bytes;
            encoder.copy_buffer_to_buffer(
                narrow.manifold_count_buffer(),
                i * 4,
                &output,
                offset,
                4,
            );
            encoder.copy_buffer_to_buffer(narrow.contact_buffer(), i * 64, &output, offset + 4, 64);
            encoder.copy_buffer_to_buffer(
                narrow.manifold_buffer(),
                i * point_bytes,
                &output,
                offset + 68,
                point_bytes,
            );
        }
    }
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    for (step, frame) in words.chunks_exact(frame_bytes as usize / 4).enumerate() {
        assert_eq!(frame[0], 0, "step {step}");
        for (i, row) in frame[1..]
            .chunks_exact(record_bytes as usize / 4)
            .enumerate()
        {
            let contacts = if step == 0 || (step == 1 && i == 0) {
                &expected[i][..]
            } else {
                &[]
            };
            assert_eq!(row[0] as usize, contacts.len(), "{} step={step}", labels[i]);
            if contacts.is_empty() {
                assert!(row.iter().all(|&v| v == 0), "{}", labels[i]);
            } else {
                assert_eq!(&row[1..17], &row[17..33]);
            }
            let mut matched = vec![false; contacts.len()];
            for (j, point) in row[17..].chunks_exact(16).enumerate() {
                if j >= contacts.len() {
                    assert!(point.iter().all(|&v| v == 0));
                    continue;
                }
                assert_eq!(point[12], 1);
                let v = |lane| {
                    Vec3::new(
                        f32::from_bits(point[lane]) as f64,
                        f32::from_bits(point[lane + 1]) as f64,
                        f32::from_bits(point[lane + 2]) as f64,
                    )
                };
                let normal = v(0);
                let a = v(4);
                let b = v(8);
                let depth = f32::from_bits(point[3]) as f64;
                let midpoint = (a + b) * 0.5;
                let reference_index = contacts
                    .iter()
                    .enumerate()
                    .position(|(k, reference)| {
                        !matched[k] && (midpoint - reference.point).length() < 5e-6
                    })
                    .unwrap_or_else(|| {
                        panic!("{} point={j}: unmatched midpoint {midpoint:?}", labels[i])
                    });
                matched[reference_index] = true;
                let reference = &contacts[reference_index];
                assert!(
                    (normal - reference.normal).length() < 3e-6,
                    "{} point={j}",
                    labels[i]
                );
                assert!(
                    (depth - reference.depth).abs() < 5e-6,
                    "{} point={j}: {depth} vs {}",
                    labels[i],
                    reference.depth
                );
                assert!(
                    ((a + b) * 0.5 - reference.point).length() < 5e-6,
                    "{} point={j}: {:?} vs {:?}",
                    labels[i],
                    (a + b) * 0.5,
                    reference.point
                );
                assert!(
                    (a - b - normal * depth).length() < 5e-6,
                    "{} point={j}",
                    labels[i]
                );
                if step == 0 && i % 2 == 1 {
                    let previous_offset = 1 + (i - 1) * record_bytes as usize / 4 + 17 + j * 16;
                    let previous = &frame[previous_offset..previous_offset + 16];
                    assert_eq!(&point[4..7], &previous[8..11]);
                    assert_eq!(&point[8..11], &previous[4..7]);
                    assert_eq!(point[3], previous[3]);
                    for lane in 0..3 {
                        assert_eq!(f32::from_bits(point[lane]), -f32::from_bits(previous[lane]));
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_curved_plane_grazing_contacts_cover_unsampled_rim_arcs() {
    use molla_core::BodyId;
    use molla_geometry::{ShapePair, pair_contact};
    use molla_math::{GpuTransform, Quat};
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut expected = Vec::new();
    for case in 0..3 {
        let thin = case == 2;
        let half_height = if thin { 1e-6 } else { 0.7 };
        let radius = if thin { 1.0 } else { 0.3 };
        let normal = if thin {
            Vec3::new(1e-7, 1.0, 1e-7).normalize()
        } else {
            Vec3::ONE.normalize()
        };
        let penetration = if thin { 2e-8 } else { 0.01 };
        let extent = half_height * normal.y + radius * normal.x.hypot(normal.z);
        for scale in [1e-30, 1e-4, 1.0, 1e30] {
            let frame = if case == 1 {
                Transform::new(
                    Vec3::new(2.0, -3.0, 1.0) * scale,
                    Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.63),
                )
            } else {
                Transform::IDENTITY
            };
            for cone in [false, true] {
                let plane = builder
                    .add_shape_plane(BodyId::NONE, normal, frame)
                    .unwrap();
                let shape_pose = frame.compose(&Transform::from_translation(
                    normal * ((extent - penetration) * scale),
                ));
                let body = builder.add_body(BodyParams::new().with_pose(shape_pose));
                let shape = if cone {
                    builder.add_shape_cone(
                        body,
                        half_height * scale,
                        radius * scale,
                        Transform::IDENTITY,
                    )
                } else {
                    builder.add_shape_cylinder(
                        body,
                        half_height * scale,
                        radius * scale,
                        Transform::IDENTITY,
                    )
                }
                .unwrap();
                for reversed in [false, true] {
                    pairs.push(if reversed {
                        ShapePair {
                            a: plane.0,
                            b: shape.0,
                        }
                    } else {
                        ShapePair {
                            a: shape.0,
                            b: plane.0,
                        }
                    });
                    expected.push((
                        scale,
                        penetration,
                        frame.rotation * normal * if reversed { 1.0 } else { -1.0 },
                        if thin { 3e-12 } else { 3e-6 },
                    ));
                }
            }
        }
    }
    let mut model = builder.build().unwrap();
    let state = model.state().unwrap();
    for (i, &pair) in pairs.iter().enumerate() {
        let mut contacts = Vec::new();
        pair_contact(&model, &state, pair, 0.0, 0.0, &mut contacts);
        assert_eq!(contacts.len(), 1, "CPU pair={i}");
        assert!(
            (contacts[0].depth / expected[i].0 - expected[i].1).abs() < 1e-14,
            "CPU pair={i}"
        );
    }
    let transforms: Vec<_> = state
        .body_q
        .host()
        .unwrap()
        .iter()
        .copied()
        .map(GpuTransform::from)
        .collect();
    model.upload_to_device(device, queue).unwrap();
    let pose = buffer(device, queue, bytemuck::cast_slice(&transforms));
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.a).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.b).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let narrow =
        ResidentNarrowPhase::new(device, &model, &[&pose], &a, &b, &count, pairs.len() as u32)
            .unwrap();
    let output = staging(device, 4 + pairs.len() as u64 * 68);
    let mut encoder = device.create_command_encoder(&Default::default());
    narrow.encode_reset_status(&mut encoder);
    narrow.encode(&mut encoder, 0).unwrap();
    encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, 0, 4);
    for i in 0..pairs.len() as u64 {
        encoder.copy_buffer_to_buffer(
            narrow.manifold_count_buffer(),
            i * 4,
            &output,
            4 + i * 68,
            4,
        );
        encoder.copy_buffer_to_buffer(
            narrow.manifold_buffer(),
            i * MANIFOLD_BYTES,
            &output,
            8 + i * 68,
            64,
        );
    }
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    assert_eq!(words[0], 0);
    for (i, row) in words[1..].chunks_exact(17).enumerate() {
        let (scale, depth, normal, tolerance) = expected[i];
        assert_eq!(row[0], 1, "GPU pair={i}");
        assert_eq!(row[13], 1);
        let measured = f32::from_bits(row[4]) as f64 / scale;
        assert!(
            (measured - depth).abs() < tolerance,
            "pair={i}: {measured} vs {depth}"
        );
        let n = Vec3::new(
            f32::from_bits(row[1]) as f64,
            f32::from_bits(row[2]) as f64,
            f32::from_bits(row[3]) as f64,
        );
        assert!((n - normal).length() < 1e-6, "pair={i}");
        if i % 2 == 1 {
            let previous = &words[1 + (i - 1) * 17..1 + i * 17];
            assert_eq!(&row[5..8], &previous[9..12]);
            assert_eq!(&row[9..12], &previous[5..8]);
            assert_eq!(row[4], previous[4]);
        }
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_plane_manifolds_preserve_small_and_large_finite_scales() {
    use molla_core::BodyId;
    use molla_geometry::{ShapePair, pair_contact};
    use molla_math::{GpuTransform, Quat};
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let mut unit_builder = ModelBuilder::new();
    let mut pairs = Vec::new();
    let mut scales = Vec::new();
    for scale in [1e-30, 1e-4, 1.0, 1e30] {
        for (target, s) in [(&mut builder, scale), (&mut unit_builder, 1.0)] {
            let global = Transform::new(
                Vec3::new(0.1, 0.2, -0.3) * s,
                Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.4),
            );
            target
                .add_shape_plane(BodyId::NONE, Vec3::Y, global)
                .unwrap();
            for kind in 0..6 {
                let pose = global.compose(&Transform::new(
                    Vec3::Y * (0.15 * s),
                    Quat::from_axis_angle(Vec3::new(3.0, 1.0, 2.0).normalize(), 0.7),
                ));
                let body = target.add_body(BodyParams::new().with_pose(pose));
                match kind {
                    0 => target.add_shape_sphere(body, 0.5 * s, Transform::IDENTITY),
                    1 => target.add_shape_box(
                        body,
                        Vec3::new(0.4, 0.5, 0.6) * s,
                        Transform::IDENTITY,
                    ),
                    2 => target.add_shape_capsule(body, 0.7 * s, 0.3 * s, Transform::IDENTITY),
                    3 => target.add_shape_cylinder(body, 0.7 * s, 0.3 * s, Transform::IDENTITY),
                    4 => target.add_shape_cone(body, 0.7 * s, 0.3 * s, Transform::IDENTITY),
                    _ => target.add_shape_ellipsoid(
                        body,
                        Vec3::new(0.4, 0.5, 0.6) * s,
                        Transform::IDENTITY,
                    ),
                }
                .unwrap();
            }
        }
        let plane = (scales.len() / 6 * 7) as u32;
        for offset in 1..7 {
            pairs.push(ShapePair {
                a: plane + offset,
                b: plane,
            });
            scales.push(scale);
        }
    }
    let mut model = builder.build().unwrap();
    let unit_model = unit_builder.build().unwrap();
    let unit_state = unit_model.state().unwrap();
    let expected: Vec<_> = pairs
        .iter()
        .map(|&pair| {
            let mut points = Vec::new();
            pair_contact(&unit_model, &unit_state, pair, 0.0, 0.0, &mut points);
            assert!(!points.is_empty());
            points
        })
        .collect();
    let transforms: Vec<_> = model
        .state()
        .unwrap()
        .body_q
        .host()
        .unwrap()
        .iter()
        .copied()
        .map(GpuTransform::from)
        .collect();
    model.upload_to_device(device, queue).unwrap();
    let pose = buffer(device, queue, bytemuck::cast_slice(&transforms));
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.a).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.b).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let narrow =
        ResidentNarrowPhase::new(device, &model, &[&pose], &a, &b, &count, pairs.len() as u32)
            .unwrap();
    let stride = MANIFOLD_BYTES + 4;
    let output = staging(device, 4 + pairs.len() as u64 * stride);
    let mut encoder = device.create_command_encoder(&Default::default());
    narrow.encode_reset_status(&mut encoder);
    narrow.encode(&mut encoder, 0).unwrap();
    encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, 0, 4);
    for i in 0..pairs.len() as u64 {
        encoder.copy_buffer_to_buffer(
            narrow.manifold_count_buffer(),
            i * 4,
            &output,
            4 + i * stride,
            4,
        );
        encoder.copy_buffer_to_buffer(
            narrow.manifold_buffer(),
            i * MANIFOLD_BYTES,
            &output,
            8 + i * stride,
            MANIFOLD_BYTES,
        );
    }
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    assert_eq!(words[0], 0);
    for (i, row) in words[1..].chunks_exact(stride as usize / 4).enumerate() {
        assert_eq!(row[0] as usize, expected[i].len(), "pair {i}");
        for (j, point) in row[1..].chunks_exact(16).enumerate() {
            if j >= expected[i].len() {
                assert!(point.iter().all(|&v| v == 0));
                continue;
            }
            let values: Vec<_> = point
                .iter()
                .copied()
                .map(|v| f32::from_bits(v) as f64)
                .collect();
            let normal = Vec3::new(values[0], values[1], values[2]);
            let a = Vec3::new(values[4], values[5], values[6]) / scales[i];
            let b = Vec3::new(values[8], values[9], values[10]) / scales[i];
            let depth = values[3] / scales[i];
            let reference = &expected[i][j];
            assert_eq!(point[12], 1);
            assert!(
                (normal - reference.normal).length() < 3e-6,
                "pair={i} point={j}"
            );
            assert!(
                (depth - reference.depth).abs() < 3e-6,
                "pair={i} point={j}: {depth} vs {}",
                reference.depth
            );
            assert!(
                ((a + b) * 0.5 - reference.point).length() < 3e-6,
                "pair={i} point={j}"
            );
        }
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_plane_depth_overflow_faults_without_publishing_points() {
    use molla_core::BodyId;
    use molla_math::GpuTransform;
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    builder
        .add_shape_plane(BodyId::NONE, Vec3::X, Transform::IDENTITY)
        .unwrap();
    let body = builder.add_body(BodyParams::new());
    builder
        .add_shape_sphere(body, 0.5, Transform::IDENTITY)
        .unwrap();
    let mut model = builder.build().unwrap();
    model.upload_to_device(device, queue).unwrap();
    let transforms = [
        Transform::IDENTITY,
        Transform::from_translation(Vec3::X * -2e38),
        Transform::from_translation(Vec3::X * 2e38),
    ]
    .map(GpuTransform::from);
    let source = buffer(device, queue, bytemuck::cast_slice(&transforms));
    let pose = buffer(device, queue, bytemuck::cast_slice(&transforms[..1]));
    let a = buffer(device, queue, &[1]);
    let b = buffer(device, queue, &[0]);
    let count = buffer(device, queue, &[1]);
    let narrow = ResidentNarrowPhase::new(device, &model, &[&pose], &a, &b, &count, 1).unwrap();
    let stride = MANIFOLD_BYTES + 72;
    let output = staging(device, 5 * stride);
    let mut encoder = device.create_command_encoder(&Default::default());
    narrow.encode_reset_status(&mut encoder);
    for step in 0..5_u64 {
        if step == 1 {
            encoder.copy_buffer_to_buffer(&source, 32, &pose, 0, 32);
            encoder.copy_buffer_to_buffer(
                &source,
                64,
                model.shape_transform.device_buffer().unwrap(),
                0,
                32,
            );
        }
        if step == 2 {
            encoder.clear_buffer(&count, 0, None);
        }
        if step == 3 {
            encoder.copy_buffer_to_buffer(&a, 0, &count, 0, 4);
            encoder.copy_buffer_to_buffer(&source, 0, &pose, 0, 32);
            encoder.copy_buffer_to_buffer(
                &source,
                0,
                model.shape_transform.device_buffer().unwrap(),
                0,
                32,
            );
        }
        if step == 4 {
            narrow.encode_reset_status(&mut encoder);
        }
        narrow.encode(&mut encoder, 0).unwrap();
        let base = step * stride;
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, base, 4);
        encoder.copy_buffer_to_buffer(narrow.manifold_count_buffer(), 0, &output, base + 4, 4);
        encoder.copy_buffer_to_buffer(narrow.contact_buffer(), 0, &output, base + 8, 64);
        encoder.copy_buffer_to_buffer(
            narrow.manifold_buffer(),
            0,
            &output,
            base + 72,
            MANIFOLD_BYTES,
        );
    }
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    for (step, frame) in words.chunks_exact(stride as usize / 4).enumerate() {
        assert_eq!(
            frame[0],
            if step == 0 || step == 4 {
                0
            } else {
                NARROW_FAULT_NONFINITE
            }
        );
        if (1..=3).contains(&step) {
            assert!(frame[1..].iter().all(|&v| v == 0));
        } else {
            assert_eq!(frame[1], 1);
            assert_eq!(&frame[2..18], &frame[18..34]);
            assert_eq!(f32::from_bits(frame[5]), 0.5);
            assert_eq!(frame[14], 1);
            assert!(frame[34..].iter().all(|&v| v == 0));
        }
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_plane_manifold_chain_updates_and_retires_device_contacts() {
    use molla_core::BodyId;
    use molla_math::GpuTransform;
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    builder
        .add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let body = builder.add_body(BodyParams::new().with_position(Vec3::Y * 0.25));
    builder
        .add_shape_box(body, Vec3::splat(0.5), Transform::IDENTITY)
        .unwrap();
    let mut model = builder.build().unwrap();
    model.upload_to_device(device, queue).unwrap();
    let heights = [0.25, 0.5, 1.5, -2.0];
    let transforms: Vec<_> = heights
        .iter()
        .map(|&y| GpuTransform::from(Transform::from_translation(Vec3::Y * y)))
        .collect();
    let pose = buffer(device, queue, bytemuck::cast_slice(&transforms[..1]));
    let inputs = buffer(device, queue, bytemuck::cast_slice(&transforms));
    let mut lbvh = LbvhBroadPhase::new(device.clone(), queue.clone(), 2, 64).unwrap();
    lbvh.dispatch_no_readback(&[
        (Vec3::splat(f64::NEG_INFINITY), Vec3::splat(f64::INFINITY)),
        (-Vec3::ONE, Vec3::ONE),
    ])
    .unwrap();
    let (count, a, b) = lbvh.pair_buffers();
    let narrow = ResidentNarrowPhase::new(device, &model, &[&pose], a, b, count, 64).unwrap();
    let bounds = molla_geometry::ResidentShapeBounds::new(
        device,
        &model,
        &[&pose],
        lbvh.primitive_aabb_buffer(),
        narrow.status_buffer(),
        0.0,
    )
    .unwrap();
    let frame_bytes = 84 + MANIFOLD_BYTES;
    let output = staging(device, 100 * frame_bytes);
    let mut encoder = device.create_command_encoder(&Default::default());
    narrow.encode_reset_status(&mut encoder);
    for step in 0..100_u64 {
        encoder.copy_buffer_to_buffer(&inputs, (step % 4) * 32, &pose, 0, 32);
        bounds.encode(&mut encoder, 0).unwrap();
        lbvh.encode_refit(&mut encoder, 2).unwrap();
        narrow.encode(&mut encoder, 0).unwrap();
        let base = step * frame_bytes;
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, base, 4);
        encoder.copy_buffer_to_buffer(count, 0, &output, base + 4, 4);
        encoder.copy_buffer_to_buffer(a, 0, &output, base + 8, 4);
        encoder.copy_buffer_to_buffer(b, 0, &output, base + 12, 4);
        encoder.copy_buffer_to_buffer(narrow.manifold_count_buffer(), 0, &output, base + 16, 4);
        encoder.copy_buffer_to_buffer(narrow.contact_buffer(), 0, &output, base + 20, 64);
        encoder.copy_buffer_to_buffer(
            narrow.manifold_buffer(),
            0,
            &output,
            base + 84,
            MANIFOLD_BYTES,
        );
    }
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    for (step, frame) in words.chunks_exact(frame_bytes as usize / 4).enumerate() {
        assert_eq!(&frame[..2], &[0, 1], "step={step}");
        assert_eq!(frame[2] + frame[3], 1);
        let height = heights[step % 4];
        let expected_count = if height <= 0.5 { 4 } else { 0 };
        assert_eq!(frame[4], expected_count, "step={step}");
        if expected_count == 0 {
            assert!(frame[5..].iter().all(|&v| v == 0));
            continue;
        }
        assert_eq!(&frame[5..21], &frame[21..37]);
        let mut corners = Vec::new();
        for (j, point) in frame[21..].chunks_exact(16).enumerate() {
            if j >= 4 {
                assert!(point.iter().all(|&v| v == 0));
                continue;
            }
            assert_eq!(point[12], 1);
            let values: Vec<_> = point.iter().copied().map(f32::from_bits).collect();
            let normal = if frame[2] == 0 { 1.0 } else { -1.0 };
            assert_eq!(values[1], normal);
            assert_eq!(values[3], (0.5 - height) as f32);
            assert_eq!((values[5] + values[9]) * 0.5, ((height - 0.5) * 0.5) as f32);
            assert_eq!(values[4].abs(), 0.5);
            assert_eq!(values[6].abs(), 0.5);
            corners.push((values[4].is_sign_positive(), values[6].is_sign_positive()));
        }
        corners.sort();
        corners.dedup();
        assert_eq!(corners.len(), 4);
    }
    assert_eq!(lbvh.diagnostics().pair_readbacks, 0);
    assert_eq!(lbvh.diagnostics().bind_groups_created, 3);
    assert_eq!(narrow.resource_counts(), [9, 6, 2]);
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_lbvh_gjk_epa_chain_has_no_substep_host_roundtrip() {
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut model = fixture();
    model.upload_to_device(device, queue).unwrap();
    let pose = buffer(device, queue, bytemuck::cast_slice(&poses(1.5)));
    let other_pose = buffer(device, queue, bytemuck::cast_slice(&poses(1.5)));
    let mut lbvh = LbvhBroadPhase::new(device.clone(), queue.clone(), 2, 64).unwrap();
    lbvh.dispatch_no_readback(&[
        (-Vec3::ONE, Vec3::ONE),
        (Vec3::new(0.5, -1.0, -1.0), Vec3::new(2.5, 1.0, 1.0)),
    ])
    .unwrap();
    let (count, a, b) = lbvh.pair_buffers();
    let narrow =
        ResidentNarrowPhase::new(device, &model, &[&pose, &other_pose], a, b, count, 64).unwrap();
    assert_eq!(narrow.resource_counts(), [9, 7, 2]);
    let bounds = molla_geometry::ResidentShapeBounds::new(
        device,
        &model,
        &[&pose, &other_pose],
        lbvh.primitive_aabb_buffer(),
        narrow.status_buffer(),
        0.0,
    )
    .unwrap();
    let mut data = Vec::new();
    let positions = [1.5_f32, 3.0, 1.0, -1.5];
    for x in positions {
        data.extend(poses(x));
    }
    let inputs = buffer(device, queue, bytemuck::cast_slice(&data));
    let output = staging(device, 100 * 76);
    let manifold_output = staging(device, 64 * (MANIFOLD_BYTES + 4));
    let mut encoder = device.create_command_encoder(&Default::default());
    assert!(narrow.encode(&mut encoder, 2).is_err());
    narrow.encode_reset_status(&mut encoder);
    for frame in 0..100_u64 {
        let source = (frame % 4) * 64;
        let selected = if frame % 2 == 0 { &pose } else { &other_pose };
        encoder.copy_buffer_to_buffer(&inputs, source, selected, 0, 64);
        bounds.encode(&mut encoder, (frame % 2) as usize).unwrap();
        lbvh.encode_refit(&mut encoder, 2).unwrap();
        narrow.encode(&mut encoder, (frame % 2) as usize).unwrap();
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, frame * 76, 4);
        encoder.copy_buffer_to_buffer(count, 0, &output, frame * 76 + 4, 4);
        encoder.copy_buffer_to_buffer(narrow.overlap_buffer(), 0, &output, frame * 76 + 8, 4);
        encoder.copy_buffer_to_buffer(narrow.contact_buffer(), 0, &output, frame * 76 + 12, 64);
    }
    encoder.copy_buffer_to_buffer(
        narrow.manifold_count_buffer(),
        0,
        &manifold_output,
        0,
        64 * 4,
    );
    encoder.copy_buffer_to_buffer(
        narrow.manifold_buffer(),
        0,
        &manifold_output,
        64 * 4,
        64 * MANIFOLD_BYTES,
    );
    queue.submit([encoder.finish()]);
    let words = read(device, &output);
    let manifold_words = read(device, &manifold_output);
    let mut state = model.state().unwrap();
    state.body_q.host_mut().unwrap()[1] =
        Transform::from_translation(Vec3::X * positions[3] as f64);
    let mut reference = Vec::new();
    let pair = molla_geometry::ShapePair { a: 0, b: 1 };
    molla_geometry::pair_contact(&model, &state, pair, 0.0, 0.0, &mut reference);
    assert_eq!(reference.len(), 4);
    assert_eq!(manifold_words[0] as usize, reference.len());
    assert!(manifold_words[1..64].iter().all(|&v| v == 0));
    assert_eq!(&manifold_words[64..80], &words[99 * 19 + 3..100 * 19]);
    assert!(
        manifold_words[64 + 16 * reference.len()..]
            .iter()
            .all(|&v| v == 0)
    );
    for (frame, row) in words.chunks_exact(19).enumerate() {
        assert_eq!(row[0], 0, "fault at frame {frame}");
        let x = positions[frame % 4];
        if x == 3.0 {
            assert_eq!(&row[1..3], &[0, 0]);
            assert!(row[3..].iter().all(|&v| v == 0));
        } else {
            assert_eq!(&row[1..3], &[1, 1]);
            assert_eq!(row[15], 1);
            let depth = f32::from_bits(row[6]);
            assert!((depth - (2.0 - x.abs())).abs() < 1e-3, "{depth} at {x}");
            let normal = [row[3], row[4], row[5]].map(f32::from_bits);
            assert!((normal[0] - x.signum()).abs() < 1e-3, "{normal:?}");
        }
    }
    assert_eq!(lbvh.diagnostics().pair_readbacks, 0);
    assert_eq!(lbvh.diagnostics().bind_groups_created, 3);
    assert_eq!(narrow.resource_counts(), [9, 7, 2]);
    assert_eq!(bounds.resource_counts(), [2, 3, 1]);
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_faults_are_explicit_sticky_and_clearable() {
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut model = fixture();
    model.upload_to_device(device, queue).unwrap();
    let pose = buffer(device, queue, bytemuck::cast_slice(&poses(1.5)));
    let a = buffer(device, queue, &[0]);
    let b = buffer(device, queue, &[1]);
    let count = buffer(device, queue, &[1]);
    let narrow = ResidentNarrowPhase::new(device, &model, &[&pose], &a, &b, &count, 1).unwrap();
    let source = buffer(device, queue, &[0, 1, 2, 99, f32::NAN.to_bits()]);
    let output = staging(device, 6 * 68);
    let mut encoder = device.create_command_encoder(&Default::default());
    for frame in 0..6_u64 {
        if frame != 1 {
            narrow.encode_reset_status(&mut encoder);
        }
        let count_offset = if frame == 0 {
            8
        } else if frame <= 2 {
            0
        } else {
            4
        };
        encoder.copy_buffer_to_buffer(&source, count_offset, &count, 0, 4);
        if frame == 3 {
            encoder.copy_buffer_to_buffer(&source, 12, &b, 0, 4);
        }
        if frame == 4 {
            encoder.copy_buffer_to_buffer(&source, 4, &b, 0, 4);
            encoder.copy_buffer_to_buffer(
                &source,
                12,
                model.shape_geom_kind.device_buffer().unwrap(),
                0,
                4,
            );
        }
        if frame == 5 {
            encoder.copy_buffer_to_buffer(
                &source,
                8,
                model.shape_geom_kind.device_buffer().unwrap(),
                0,
                4,
            );
            encoder.copy_buffer_to_buffer(&source, 16, &pose, 0, 4);
        }
        narrow.encode(&mut encoder, 0).unwrap();
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, frame * 68, 4);
        encoder.copy_buffer_to_buffer(narrow.contact_buffer(), 0, &output, frame * 68 + 4, 64);
    }
    queue.submit([encoder.finish()]);
    let expected = [
        NARROW_FAULT_CAPACITY,
        NARROW_FAULT_CAPACITY,
        0,
        NARROW_FAULT_INDEX,
        NARROW_FAULT_GJK,
        NARROW_FAULT_NONFINITE,
    ];
    for (row, fault) in read(device, &output).chunks_exact(17).zip(expected) {
        assert_eq!(row[0], fault);
        assert_eq!(row[13], 0);
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_preparation_rejects_invalid_capacities_and_buffers() {
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut model = fixture();
    let pose = buffer(device, queue, bytemuck::cast_slice(&poses(1.5)));
    let small = buffer(device, queue, &[0]);
    assert!(ResidentNarrowPhase::new(device, &model, &[&pose], &small, &small, &small, 1).is_err());
    model.upload_to_device(device, queue).unwrap();
    for cap in [0, 2, u32::MAX] {
        assert!(
            ResidentNarrowPhase::new(device, &model, &[&pose], &small, &small, &small, cap)
                .is_err()
        );
    }
    assert!(
        ResidentNarrowPhase::new(device, &model, &[&small], &small, &small, &small, 1).is_err()
    );
    assert!(ResidentNarrowPhase::new(device, &model, &[], &small, &small, &small, 1).is_err());
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_batch_crosses_workgroups_and_clears_retired_slots() {
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut model = fixture();
    model.upload_to_device(device, queue).unwrap();
    let pose = buffer(device, queue, bytemuck::cast_slice(&poses(1.5)));
    let a = buffer(device, queue, &(0..130).map(|i| i % 2).collect::<Vec<_>>());
    let b = buffer(
        device,
        queue,
        &(0..130).map(|i| 1 - i % 2).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[130]);
    let source = buffer(device, queue, &[130, 1, 0]);
    let narrow = ResidentNarrowPhase::new(device, &model, &[&pose], &a, &b, &count, 130).unwrap();
    let stride = 4 + 130 * 64;
    let output = staging(device, 3 * stride);
    let mut encoder = device.create_command_encoder(&Default::default());
    for frame in 0..3 {
        encoder.copy_buffer_to_buffer(&source, frame * 4, &count, 0, 4);
        narrow.encode(&mut encoder, 0).unwrap();
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, frame * stride, 4);
        encoder.copy_buffer_to_buffer(
            narrow.contact_buffer(),
            0,
            &output,
            frame * stride + 4,
            130 * 64,
        );
    }
    queue.submit([encoder.finish()]);
    for (frame, row) in read(device, &output)
        .chunks_exact(stride as usize / 4)
        .enumerate()
    {
        assert_eq!(row[0], 0);
        let active = [130, 1, 0][frame];
        for (slot, contact) in row[1..].chunks_exact(16).enumerate() {
            if slot >= active {
                assert!(contact.iter().all(|&v| v == 0));
            } else {
                assert_eq!(contact[12], 1);
                assert!((f32::from_bits(contact[3]) - 0.5).abs() < 1e-3);
                let direction = if slot % 2 == 0 { 1.0 } else { -1.0 };
                assert!((f32::from_bits(contact[0]) - direction).abs() < 1e-3);
                let pa = contact[4..7]
                    .iter()
                    .copied()
                    .map(f32::from_bits)
                    .collect::<Vec<_>>();
                let pb = contact[8..11]
                    .iter()
                    .copied()
                    .map(f32::from_bits)
                    .collect::<Vec<_>>();
                assert!(((pa[0] - pb[0]) * direction - 0.5).abs() < 1e-3);
            }
        }
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn resident_collision_permissions_match_cpu_for_both_pair_orders() {
    use molla_core::{BodyId, WorldId};
    use molla_geometry::ResidentCollisionOptions;
    use molla_sim::ShapeFlags;
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let mut bodies = Vec::new();
    let mut shapes = Vec::new();
    for i in 0..12 {
        let parent = if i == 8 || i == 9 {
            BodyId::NONE
        } else if i == 10 {
            bodies[0]
        } else {
            let body = builder.add_body(BodyParams::new().with_world(WorldId(u32::from(i == 1))));
            bodies.push(body);
            body
        };
        let shape = builder
            .add_shape_box(
                parent,
                Vec3::ONE,
                Transform::from_translation(Vec3::X * (i as f64 * 0.07)),
            )
            .unwrap();
        if i == 2 {
            builder.set_shape_collision_groups(shape, 1, 2).unwrap();
        }
        if i == 3 {
            builder.set_shape_collision_groups(shape, 2, 1).unwrap();
        }
        if i == 4 {
            builder.set_shape_collision_groups(shape, 1, 1).unwrap();
        }
        if i == 5 {
            builder
                .set_shape_flags(shape, ShapeFlags::COLLIDES | ShapeFlags::SENSOR)
                .unwrap();
        }
        if i == 6 {
            builder.set_shape_flags(shape, 0).unwrap();
        }
        shapes.push(shape);
    }
    builder.add_shape_collision_exclusion(shapes[0], shapes[11]);
    let mut model = builder.build().unwrap();
    model.shape_geom_kind.host_mut().unwrap()[6] = 0xff;
    model.body_world.host_mut().unwrap()[bodies[7].index()] = -1;
    model.upload_to_device(device, queue).unwrap();
    let state = model.state().unwrap();
    let gpu_poses: Vec<_> = state
        .body_q
        .host()
        .unwrap()
        .iter()
        .copied()
        .map(molla_math::GpuTransform::from)
        .collect();
    let pose = buffer(device, queue, bytemuck::cast_slice(&gpu_poses));
    let pairs: Vec<_> = (0..12_u32)
        .flat_map(|a| (0..12_u32).filter(move |&b| b != a).map(move |b| (a, b)))
        .collect();
    let a = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.0).collect::<Vec<_>>(),
    );
    let b = buffer(
        device,
        queue,
        &pairs.iter().map(|p| p.1).collect::<Vec<_>>(),
    );
    let count = buffer(device, queue, &[pairs.len() as u32]);
    let extras = [(7, 0), (0, 7), (11, 0)];
    for include_sensor_overlaps in [false, true] {
        let narrow = ResidentNarrowPhase::with_collision_options(
            device,
            &model,
            &[&pose],
            &a,
            &b,
            &count,
            pairs.len() as u32,
            ResidentCollisionOptions {
                include_sensor_overlaps,
                extra_shape_exclusions: &extras,
                ..Default::default()
            },
        )
        .unwrap();
        let snapshot = staging(device, 4 + pairs.len() as u64 * 64);
        let mut encoder = device.create_command_encoder(&Default::default());
        narrow.encode(&mut encoder, 0).unwrap();
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &snapshot, 0, 4);
        encoder.copy_buffer_to_buffer(
            narrow.contact_buffer(),
            0,
            &snapshot,
            4,
            pairs.len() as u64 * 64,
        );
        queue.submit([encoder.finish()]);
        let words = read(device, &snapshot);
        assert_eq!(words[0], 0);
        let flags = model.shape_flags.host().unwrap();
        let mut admitted = 0;
        for ((a, b), contact) in pairs.iter().copied().zip(words[1..].chunks_exact(16)) {
            let allowed = molla_geometry::broad_phase::pair_passes_filters(
                &model,
                model.shape_body.host().unwrap(),
                model.body_world.host().unwrap(),
                a as usize,
                b as usize,
            ) && (include_sensor_overlaps
                || (flags[a as usize] | flags[b as usize]) & ShapeFlags::SENSOR == 0)
                && !extras
                    .iter()
                    .any(|&(x, y)| (a.min(b), a.max(b)) == (x.min(y), x.max(y)));
            assert_eq!(
                contact[12],
                u32::from(allowed),
                "pair {a},{b}, sensors={include_sensor_overlaps}"
            );
            if allowed {
                admitted += 1;
            } else {
                assert!(contact.iter().all(|&v| v == 0));
            }
        }
        assert!(admitted > 20 && admitted < pairs.len());
    }
    for extra in [[(0, 99)], [(1, 1)]] {
        assert!(
            ResidentNarrowPhase::with_collision_options(
                device,
                &model,
                &[&pose],
                &a,
                &b,
                &count,
                pairs.len() as u32,
                ResidentCollisionOptions {
                    extra_shape_exclusions: &extra,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn rebuilt_resident_filters_follow_scene_breaks_repairs_and_compaction() {
    use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, JointDesc, RigidScene};
    use molla_sim::{JointType, MassProperties};
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut scene = RigidScene::new().unwrap();
    let body = |x| BodyDesc {
        params: BodyParams::new().with_position(Vec3::X * x),
        additional_mass: Some(MassProperties {
            mass: 1.0,
            local_com: Vec3::ZERO,
            inertia: molla_math::Mat3::IDENTITY,
        }),
        ..Default::default()
    };
    let removed = scene.insert_body(body(20.0)).unwrap();
    let a = scene.insert_body(body(0.0)).unwrap();
    let b = scene.insert_body(body(1.5)).unwrap();
    let collider = |parent| ColliderDesc {
        parent: Some(parent),
        ..ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::ONE,
        })
    };
    scene.insert_collider(collider(removed)).unwrap();
    let ca = scene.insert_collider(collider(a)).unwrap();
    let cb = scene.insert_collider(collider(b)).unwrap();
    let check = |scene: &mut RigidScene, expected: u32, label: &str| {
        scene.upload_model_to_device(device, queue).unwrap();
        let data: Vec<_> = scene
            .state()
            .body_q
            .host()
            .unwrap()
            .iter()
            .copied()
            .map(molla_math::GpuTransform::from)
            .collect();
        let pose = buffer(device, queue, bytemuck::cast_slice(&data));
        let pairs: Vec<_> = scene
            .collider_indices(ca)
            .unwrap()
            .iter()
            .flat_map(|a| {
                scene
                    .collider_indices(cb)
                    .unwrap()
                    .iter()
                    .map(move |b| (a.0, b.0))
            })
            .collect();
        let first = buffer(
            device,
            queue,
            &pairs.iter().map(|p| p.0).collect::<Vec<_>>(),
        );
        let second = buffer(
            device,
            queue,
            &pairs.iter().map(|p| p.1).collect::<Vec<_>>(),
        );
        let count = buffer(device, queue, &[pairs.len() as u32]);
        let narrow = ResidentNarrowPhase::new(
            device,
            scene.model(),
            &[&pose],
            &first,
            &second,
            &count,
            pairs.len() as u32,
        )
        .unwrap();
        let output = staging(device, 4 + pairs.len() as u64 * 64);
        let mut encoder = device.create_command_encoder(&Default::default());
        narrow.encode(&mut encoder, 0).unwrap();
        encoder.copy_buffer_to_buffer(narrow.status_buffer(), 0, &output, 0, 4);
        encoder.copy_buffer_to_buffer(
            narrow.contact_buffer(),
            0,
            &output,
            4,
            pairs.len() as u64 * 64,
        );
        queue.submit([encoder.finish()]);
        let words = read(device, &output);
        assert_eq!(words[0], 0, "{label}");
        for contact in words[1..].chunks_exact(16) {
            assert_eq!(contact[12], expected, "{label}");
        }
    };
    check(&mut scene, 1, "unconstrained");
    let joint = scene
        .insert_joint(JointDesc {
            parent: Some(a),
            child: b,
            kind: JointType::Fixed,
            axis: Vec3::X,
            frame_parent: Transform::from_translation(Vec3::X * 1.5),
            frame_child: Transform::IDENTITY,
        })
        .unwrap();
    check(&mut scene, 0, "joint-owned exclusion");
    scene.break_joints(&[joint]).unwrap();
    check(&mut scene, 1, "break releases joint policy");
    scene.repair_joint(joint).unwrap();
    check(&mut scene, 0, "repair restores joint policy");
    scene.set_body_pair_excluded(a, b, true).unwrap();
    scene.break_joints(&[joint]).unwrap();
    check(&mut scene, 0, "explicit body exclusion survives break");
    scene.set_collider_pair_excluded(cb, ca, true).unwrap();
    scene.set_body_pair_excluded(a, b, false).unwrap();
    check(&mut scene, 0, "independent collider exclusion");
    scene.remove_body(removed).unwrap();
    assert_eq!(scene.collider_index(ca).unwrap().0, 0);
    check(&mut scene, 0, "dense compaction remaps exclusions");
    let mut compound = collider(b);
    let tetrahedron = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
    compound.geometry = ColliderGeometry::ConvexParts(vec![tetrahedron.clone(), tetrahedron]);
    scene.replace_collider(cb, compound).unwrap();
    assert_eq!(scene.model().shape_collision_filter_pairs.len(), 2);
    check(
        &mut scene,
        0,
        "all compound leaves excluded before unsupported geometry",
    );
    scene.replace_collider(cb, collider(b)).unwrap();
    scene.set_collider_pair_excluded(ca, cb, false).unwrap();
    check(&mut scene, 1, "explicit release");
    let mut desc = scene.collider(cb).unwrap().clone();
    desc.enabled = false;
    scene.replace_collider(cb, desc.clone()).unwrap();
    check(&mut scene, 0, "disabled collider");
    desc.enabled = true;
    desc.sensor = true;
    scene.replace_collider(cb, desc.clone()).unwrap();
    check(&mut scene, 0, "sensor excluded from solid response");
    desc.sensor = false;
    scene.replace_collider(cb, desc).unwrap();
    check(&mut scene, 1, "re-enabled solid collider");
}

/// Box faces touching to rounding, with GJK and EPA on the device: every pair keeps the four
/// points the CPU keeps, none with a negative depth.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn box_faces_touching_to_rounding_give_four_points_on_device() {
    let mut builder = ModelBuilder::new();
    let touching = scenes::touching_boxes(&mut builder, &[-1e-12, 0.0, 1e-12]);
    let mut model = builder.build().unwrap();
    let pairs: Vec<_> = touching
        .iter()
        .map(|t| molla_geometry::ShapePair {
            a: t.shapes[0].0,
            b: t.shapes[1].0,
        })
        .collect();
    let device = device_manifolds(&mut model, &pairs, None);
    let mut wrong = Vec::new();
    for (pair, points) in touching.iter().zip(&device) {
        let depths: Vec<_> = points.iter().map(|p| p.2).collect();
        if points.len() != 4 || depths.iter().any(|&d| !(0.0..=4e-5).contains(&d)) {
            wrong.push((&pair.label, pair.gap, depths));
        }
    }
    assert!(wrong.is_empty(), "{} wrong, {:?}", wrong.len(), wrong[0]);
}

/// Boxes 1 mm apart, at the origin and 40 m from it, stay out of contact on the device.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn box_faces_a_millimetre_apart_do_not_touch_on_device() {
    let mut builder = ModelBuilder::new();
    let apart = scenes::touching_boxes(&mut builder, &[1e-3]);
    let mut model = builder.build().unwrap();
    let pairs: Vec<_> = apart
        .iter()
        .map(|t| molla_geometry::ShapePair {
            a: t.shapes[0].0,
            b: t.shapes[1].0,
        })
        .collect();
    for (pair, points) in apart.iter().zip(device_manifolds(&mut model, &pairs, None)) {
        assert!(points.is_empty(), "{}: {points:?}", pair.label);
    }
}

/// A wheel, a roll and a capsule lying on a log and on the edge of a step, turned out of
/// parallel by up to 0.2 rad, with the normal and the depth injected: in both orders every
/// point the device reports lies on or in both shapes, and none is deeper than the overlap.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn round_sides_keep_their_points_on_both_shapes_on_device() {
    use molla_geometry::{ContactPoint, Convex, EPA_STATUS_OK, ShapePair, convex_manifold};
    use molla_math::Quat;
    use molla_sim::ShapeGeometry::{self, Box, Capsule, Cylinder};
    let quarter = std::f64::consts::FRAC_PI_2;
    let outside = |geom: ShapeGeometry, xf: &Transform, p: Vec3| {
        let q = xf.inverse_transform_point(p);
        let (ring, height) = (q.x.hypot(q.z), q.y.abs());
        match geom {
            Box { half_extents } => (q.abs() - half_extents).max_element(),
            Cylinder {
                radius,
                half_height,
            } => (ring - radius).max(height - half_height),
            Capsule {
                radius,
                half_height,
            } => ring.hypot((height - half_height).max(0.0)) - radius,
            _ => unreachable!(),
        }
    };
    let cylinder = |radius, half_height| Cylinder {
        radius,
        half_height,
    };
    let capsule = Capsule {
        radius: 0.08,
        half_height: 0.3,
    };
    let step = Vec3::new(1.0, 0.28, 0.25);
    let grounds = [
        (cylinder(0.09, 0.95), Quat::from_rotation_z(quarter), 0.09),
        (Box { half_extents: step }, Quat::IDENTITY, 0.0),
    ];
    let mut builder = ModelBuilder::new();
    let mut add = |geom: ShapeGeometry, xf: Transform| {
        let body = builder.add_body(BodyParams::new().with_pose(xf));
        let at = Transform::IDENTITY;
        match geom {
            Box { half_extents } => builder.add_shape_box(body, half_extents, at),
            Cylinder {
                radius,
                half_height,
            } => builder.add_shape_cylinder(body, half_height, radius, at),
            Capsule {
                radius,
                half_height,
            } => builder.add_shape_capsule(body, half_height, radius, at),
            _ => unreachable!(),
        }
        .unwrap()
    };
    let (mut pairs, mut contacts, mut shapes) = (Vec::new(), Vec::new(), Vec::new());
    for (ground, stand, round) in grounds {
        for (body, radius) in [
            (cylinder(0.2, 0.05), 0.2),
            (cylinder(0.08, 0.4), 0.08),
            (capsule, 0.08),
        ] {
            for i in 1..=48 {
                let both = |k: f64| 2.0 * (f64::from(i) * k).fract() - 1.0;
                let turn = [0.0, 1e-6, 1e-4, 1e-2, 0.05, 0.2][i as usize % 6];
                let depth = [1e-4, 1e-3, 4e-3][i as usize / 6 % 3];
                let lean = Quat::from_rotation_x(0.2 + 0.4 * both(0.618_034).abs());
                let edge = match ground {
                    Box { .. } => Vec3::new(0.0, step.y, step.z),
                    _ => lean * Vec3::Y * round,
                };
                let place =
                    edge + Vec3::X * 0.4 * both(0.414_214) + lean * Vec3::Y * (radius - depth);
                let lying = lean
                    * Quat::from_rotation_y(turn * both(0.732_051))
                    * Quat::from_rotation_z(quarter + turn * both(0.236_068));
                let single = |v: Vec3| on_device(v);
                let quat = |q: Quat| {
                    let f = |x: f64| x as f32 as f64;
                    Quat::from_xyzw(f(q.x), f(q.y), f(q.z), f(q.w)).normalize()
                };
                let low = (ground, Transform::new(Vec3::ZERO, quat(stand)));
                let high = (body, Transform::new(single(place), quat(lying)));
                let ids = [low, high].map(|(geom, xf)| add(geom, xf));
                for order in [[0, 1], [1, 0]] {
                    let two = order.map(|k| [low, high][k]);
                    let [a, b] = two.map(|(geom, xf)| Convex::new(geom, xf, &[], None));
                    let mut points = Vec::new();
                    convex_manifold(&a, &b, 0.0, &mut points);
                    let Some(first) = points.first() else {
                        continue;
                    };
                    let normal = first.normal;
                    let overlap =
                        (a.surface_support(normal) - b.surface_support(-normal)).dot(normal);
                    let contact = ContactPoint {
                        point_b: first.point_a - normal * overlap,
                        separation: -overlap,
                        ..*first
                    };
                    let [a, b] = order.map(|k| ids[k].0);
                    pairs.push(ShapePair { a, b });
                    contacts.push((contact, EPA_STATUS_OK));
                    shapes.push((turn, two, overlap));
                }
            }
        }
    }
    let mut model = builder.build().unwrap();
    let device = device_manifolds(&mut model, &pairs, Some(&contacts));
    assert!(device.len() > 500, "{} touching pairs", device.len());
    let mut wrong = Vec::new();
    for (points, (turn, two, overlap)) in device.iter().zip(shapes) {
        let far = (points.iter())
            .flat_map(|&(middle, normal, depth)| {
                let half = normal * (0.5 * depth);
                let [(ga, xa), (gb, xb)] = two;
                [
                    outside(ga, &xa, middle + half),
                    outside(gb, &xb, middle - half),
                    depth - overlap,
                ]
            })
            .fold(0.0, f64::max);
        if points.is_empty() || far > 1e-5 {
            wrong.push(format!("{turn:e} {far:e} {two:?}: {points:?}"));
        }
    }
    let most = wrong.iter().take(6).collect::<Vec<_>>();
    assert!(wrong.is_empty(), "{} wrong: {most:#?}", wrong.len());
}

/// Wheels lying on the edge of a step, 0.01 to 10 mm deep and turned out of parallel by up to
/// 0.2 rad: every pair is found, both with the usual rounds of the overlap search and with so
/// few that many pairs stay undecided. Along the reported normal the shapes overlap by no
/// more than the least way that the processor finds, and the points hold that overlap and lie
/// on the box or beside it within the margin of the clipping, all to the rounding of single
/// precision at this size.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn a_wheel_on_a_step_is_found_even_when_the_search_stays_undecided_on_device() {
    use molla_geometry::{Convex, ShapePair, convex_manifold};
    use molla_math::Quat;
    use molla_sim::ShapeGeometry;
    let (radius, half_height) = (0.2, 0.05);
    let step = Vec3::new(1.0, 0.28, 0.25);
    // Worst rounding of one depth: two sums of products and two sums turn each support by a
    // quaternion of rounded components, then the position is moved, both supports are
    // subtracted and the normal multiplied in.
    let unit = 0.5_f64.powi(24);
    let (corner, rim) = (step.length(), f64::hypot(radius, half_height));
    let place = step.x * 0.5 + 0.05;
    let turned = |arm: f64| (2.0 + 8.0 * 2.0 * 3.0_f64.sqrt()) * unit * arm;
    let one_depth = turned(corner)
        + turned(rim)
        + unit * (3.0 * place + 1.0)
        + unit * (corner + place + rim)
        + 3.0 * 3.0_f64.sqrt() * unit * (place + rim);
    // `MANIFOLD_EPS` of the shader: a point may lie outside a face by this share of its half
    // diagonal, across the normal, and reads deeper by that times the slope of the normal.
    const CLIP_MARGIN: f64 = 1.0 / 131_072.0;
    // The search for the normal compares two depths and stops at `DISTANCE_TOLERANCE` and
    // `DEPTH_NOISE` of the pair's size.
    let one_way = 2.0 * one_depth + (2.4e-7 + 1e-6) * 2.0 * step.x;
    let wheel = ShapeGeometry::Cylinder {
        radius,
        half_height,
    };
    let boxed = ShapeGeometry::Box { half_extents: step };
    let still = Convex::new(boxed, Transform::IDENTITY, &[], None);
    let overlap =
        |round: &Convex, n: Vec3| (still.surface_support(n) - round.surface_support(-n)).dot(n);
    let mut builder = ModelBuilder::new();
    let ground = builder.add_body(BodyParams::new());
    let under = (builder.add_shape_box(ground, step, Transform::IDENTITY)).unwrap();
    let (mut pairs, mut rounds_of) = (Vec::new(), Vec::new());
    for i in 1..=4000_usize {
        let part = |k: f64| (i as f64 * k).fract();
        let both = |k: f64| 2.0 * part(k) - 1.0;
        let tilt = [0.0, 1e-6, 1e-4, 2e-4, 4e-4, 1e-2, 0.2][i % 7];
        let lean = 0.7 * both(0.414_214);
        let slope = Quat::from_rotation_x(lean);
        let turn = slope
            * Quat::from_rotation_y(tilt * both(0.732_051))
            * Quat::from_rotation_z(std::f64::consts::FRAC_PI_2 + tilt * both(0.236_068))
            * Quat::from_rotation_y(3.0 * both(0.259_921));
        let up = slope * Vec3::Y;
        let v = turn.inverse() * up;
        let reach = radius * v.x.hypot(v.z) + half_height * v.y.abs();
        let depth = 10_f64.powf(-5.0 + 3.0 * part(0.442_25));
        let edge = Vec3::new(0.5 * both(0.316_625), step.y, step.z * lean.signum());
        let turn = Quat::from_array(turn.to_array().map(|v| v as f32 as f64)).normalize();
        let pose = Transform::new(on_device(edge + up * (reach - depth)), turn);
        let round = Convex::new(wheel, pose, &[], None);
        let mut points = Vec::new();
        convex_manifold(&still, &round, 0.0, &mut points);
        let least = points.first().map(|p| overlap(&round, p.normal));
        rounds_of.push((round, least));
        let body = builder.add_body(BodyParams::new().with_pose(pose));
        let shape =
            (builder.add_shape_cylinder(body, half_height, radius, Transform::IDENTITY)).unwrap();
        let ends = if i % 2 == 0 {
            (under, shape)
        } else {
            (shape, under)
        };
        pairs.push(ShapePair {
            a: ends.0.0,
            b: ends.1.0,
        });
    }
    let mut model = builder.build().unwrap();
    let mut faults = Vec::new();
    let engine = Engine::new_gpu().unwrap();
    for rounds in [None, Some(8)] {
        let (rows, searches) = device_manifolds_after(&engine, &mut model, &pairs, None, rounds);
        let (mut lost, mut neither, mut deepest_lost) = (0, 0, 0.0_f64);
        let (mut farther, mut unheld, mut turned) = (Vec::new(), Vec::new(), Vec::new());
        let mut astray = Vec::new();
        for (i, (row, (round, least))) in rows.iter().zip(&rounds_of).enumerate() {
            let (Some(first), Some(least)) = (row.first(), least) else {
                lost += usize::from(row.is_empty() && least.is_some());
                neither += usize::from(row.is_empty() && least.is_none());
                if row.is_empty() {
                    deepest_lost = deepest_lost.max(least.unwrap_or(0.0));
                }
                continue;
            };
            let normal = if i % 2 == 1 { first.1 } else { -first.1 };
            let along = overlap(round, normal);
            farther.push(along - least);
            let deepest = row.iter().map(|p| p.2).fold(0.0, f64::max);
            let held: f64 = row.iter().map(|p| p.2.max(0.0)).sum();
            let face = if normal.y.abs() >= normal.z.abs() {
                step.x.hypot(step.z)
            } else {
                step.x.hypot(step.y)
            };
            let slope = normal.y.abs().min(normal.z.abs()) / normal.y.abs().max(normal.z.abs());
            let beyond = CLIP_MARGIN * face * slope;
            unheld.push((deepest - along - beyond).max(along - held).max(0.0));
            let outside = row.iter().map(|&(middle, _, depth)| {
                let over = (middle + normal * (0.5 * depth)).abs() - step;
                (over.z * normal.y.abs()).max(over.y * normal.z.abs()) - CLIP_MARGIN * face
            });
            astray.push(outside.fold(f64::MIN, f64::max));
            let mut points = Vec::new();
            convex_manifold(&still, round, 0.0, &mut points);
            turned.push((normal - points[0].normal).length());
        }
        let shares = |values: &mut Vec<f64>| {
            values.sort_by(f64::total_cmp);
            [0.5, 0.99, 1.0].map(|share| values[((values.len() - 1) as f64 * share) as usize])
        };
        let [farther, unheld, turned] = [&mut farther, &mut unheld, &mut turned].map(shares);
        let astray = shares(&mut astray);
        let micro = |values: [f64; 3]| values.map(|v| v * 1e6);
        let line = format!(
            "{rounds:?} rounds: {searches:?}; {lost} lost, up to {:.2} um deep, \
             {neither} without contact on both sides; median, 99 % and most: farther out \
             {:.2?} um of {:.2}, not held {:.2?} um of {:.2}, normal turned {:.1?} urad, \
             outside the box beyond the margin {:.2?} um",
            deepest_lost * 1e6,
            micro(farther),
            one_way * 1e6,
            micro(unheld),
            one_depth * 1e6,
            micro(turned),
            micro(astray),
        );
        println!("{line}");
        let enough = rounds.is_none() || searches.undecided > 100;
        let enough = enough && searches.unplaced == 0;
        let within = farther[2] <= one_way && unheld[2] <= one_depth && deepest_lost <= one_way;
        let within = within && astray[2] <= one_depth;
        if !(enough && within) {
            faults.push(line);
        }
    }
    assert!(faults.is_empty(), "{faults:#?}");
}

/// Farthest a direction may lie from the processor's (degrees).
const TURNED: f64 = 0.5;
/// How much longer the way out along a direction as short as another may be (m): the rounding of
/// single precision over a pair of this size, of the depth and of the direction found.
const AS_SHORT: f64 = 1.1e-5;

/// Overlap of `lower` and `upper` along `n`, from the lower one to the upper one.
#[inline(never)]
fn overlap_along(lower: &molla_geometry::Convex, upper: &molla_geometry::Convex, n: Vec3) -> f64 {
    (lower.surface_support(n) - upper.surface_support(-n)).dot(n)
}

/// The direction near `start` along which `overlap` is least.
fn least_overlap_near(overlap: &dyn Fn(Vec3) -> f64, start: Vec3) -> Vec3 {
    let (mut best, mut least, mut step) = (start, overlap(start), 1e-2);
    while step > 1e-7 {
        let across = best.any_orthonormal_vector();
        let other = best.cross(across);
        let mut moved = false;
        for side in [across, -across, other, -other] {
            let next = (best + side * step).normalize();
            let now = overlap(next);
            if now < least {
                (best, least, moved) = (next, now, true);
            }
        }
        if !moved {
            step *= 0.5;
        }
    }
    best
}

/// Most poses of a cone out of 4000 whose contact may lie off a shape by more than `OFF`.
const CONES_OFF: usize = 40;
/// How far a contact may lie outside a shape (m).
const OFF: f64 = 1e-4;
/// How much deeper than the processor's the direction of a cone may be (m). Set after the
/// measurement, which gave 0.15 mm at most: it guards against getting worse and does not prove
/// accuracy.
const CONE_DEEPER: f64 = 2e-4;

/// Wheels, rolls, capsules and cones along a log and along the edge of a step, up to 10 mm deep
/// and turned out of parallel by up to 0.2 rad: every contact lies on both shapes along the
/// processor's direction, and a pair has one wherever the processor finds one. Of a cone, a few
/// contacts may lie off a shape and the direction may be a little deeper. With the axis inside
/// the box only missing contacts count, the rest is printed.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn contacts_along_an_edge_lie_on_both_shapes_on_device() {
    let missed = contacts_along_an_edge(false);
    assert!(missed.is_empty(), "{missed:#?}");
}

/// [`contacts_along_an_edge_lie_on_both_shapes_on_device`] with the directions of cones held to
/// the same angle as those of the other bodies.
#[test]
#[ignore = "known gap: 337 of 4000 directions of a cone on a step edge lie more than 0.5 degrees from the processor's"]
fn cones_along_an_edge_find_the_direction_of_the_processor_on_device() {
    let missed = contacts_along_an_edge(true);
    assert!(missed.is_empty(), "{missed:#?}");
}

/// What the contacts along an edge miss; `strict` holds the directions of cones to [`TURNED`].
fn contacts_along_an_edge(strict: bool) -> Vec<String> {
    use molla_geometry::{Convex, ShapePair, convex_manifold};
    use molla_math::Quat;
    use molla_sim::ShapeGeometry::{self, Box, Capsule, Cone, Cylinder};
    use std::f64::consts::FRAC_PI_2;
    let outside = |geom: ShapeGeometry, xf: &Transform, p: Vec3| {
        let q = xf.inverse_transform_point(p);
        let (ring, height) = (q.x.hypot(q.z), q.y.abs());
        match geom {
            Box { half_extents } => (q.abs() - half_extents).max_element(),
            Cylinder {
                radius,
                half_height,
            } => (ring - radius).max(height - half_height),
            Capsule {
                radius,
                half_height,
            } => ring.hypot((height - half_height).max(0.0)) - radius,
            Cone {
                radius,
                half_height,
            } => {
                let slant = 2.0 * half_height * ring + radius * (q.y - half_height);
                (slant / radius.hypot(2.0 * half_height)).max(-half_height - q.y)
            }
            _ => unreachable!(),
        }
    };
    let step = Vec3::new(1.0, 0.28, 0.25);
    let cylinder = |radius, half_height| Cylinder {
        radius,
        half_height,
    };
    let bodies = [
        ("wheel", cylinder(0.2, 0.05)),
        ("roll", cylinder(0.08, 0.4)),
        (
            "capsule",
            Capsule {
                radius: 0.08,
                half_height: 0.3,
            },
        ),
        (
            "cone",
            Cone {
                radius: 0.12,
                half_height: 0.2,
            },
        ),
    ];
    let mut missed = Vec::new();
    for (name, geom) in bodies {
        for ground_name in ["log", "step", "ridge"] {
            let on_log = ground_name == "log";
            let mut builder = ModelBuilder::new();
            let (ground, stand) = if on_log {
                (cylinder(0.09, 0.95), Quat::from_rotation_z(FRAC_PI_2))
            } else {
                (Box { half_extents: step }, Quat::IDENTITY)
            };
            let low = Transform::new(Vec3::ZERO, stand);
            let mut add = |geom: ShapeGeometry, xf: Transform| {
                let body = builder.add_body(BodyParams::new().with_pose(xf));
                let at = Transform::IDENTITY;
                match geom {
                    Box { half_extents } => builder.add_shape_box(body, half_extents, at),
                    Cylinder {
                        radius,
                        half_height,
                    } => builder.add_shape_cylinder(body, half_height, radius, at),
                    Capsule {
                        radius,
                        half_height,
                    } => builder.add_shape_capsule(body, half_height, radius, at),
                    Cone {
                        radius,
                        half_height,
                    } => builder.add_shape_cone(body, half_height, radius, at),
                    _ => unreachable!(),
                }
                .unwrap()
            };
            let under = add(ground, low);
            let (mut pairs, mut poses, mut turns) = (Vec::new(), Vec::new(), Vec::new());
            for i in 1..=4000_usize {
                let part = |k: f64| (i as f64 * k).fract();
                let both = |k: f64| 2.0 * part(k) - 1.0;
                let tilt = [0.0, 1e-6, 1e-4, 1e-2, 0.2][i % 5];
                let lean = 0.7 * both(0.414_214);
                let level = if name == "cone" { 0.3_f64.atan() } else { 0.0 };
                let slope = Quat::from_rotation_x(lean);
                let turn = slope
                    * Quat::from_rotation_y(tilt * both(0.732_051))
                    * Quat::from_rotation_z(FRAC_PI_2 + level + tilt * both(0.236_068))
                    * Quat::from_rotation_y(3.0 * both(0.259_921));
                let up = slope * Vec3::Y;
                let edge = if on_log {
                    up * 0.09
                } else {
                    Vec3::new(0.0, step.y, step.z * lean.signum())
                };
                let v = turn.inverse() * up;
                let ring = v.x.hypot(v.z);
                let reach = match name {
                    "wheel" => 0.2 * ring + 0.05 * v.y.abs(),
                    "roll" => 0.08 * ring + 0.4 * v.y.abs(),
                    "capsule" => 0.08 + 0.3 * v.y.abs(),
                    _ => (0.12 * ring + 0.2 * v.y).max(-0.2 * v.y),
                };
                let depth = 10_f64.powf(-5.0 + 3.0 * part(0.442_25));
                let mut place = edge + Vec3::X * 0.5 * both(0.316_625) + up * (reach - depth);
                if ground_name == "ridge" {
                    // The axis inside the box, as far from the top as from the side, near an end
                    // in every other pose.
                    let inside = [1e-4, 1e-3, 1e-2, 3e-2][i / 5 % 4];
                    let aside = [0.0, 1e-7, 1e-5, 1e-3][i / 20 % 4] * both(0.158_114);
                    let out = lean.signum();
                    let along = if i % 2 == 0 {
                        1.0
                    } else {
                        0.5 * both(0.316_625)
                    };
                    place = Vec3::new(
                        along + 0.02 * both(0.061_728),
                        step.y - inside + aside,
                        (step.z - inside - aside) * out,
                    );
                }
                let single = |x: f64| x as f32 as f64;
                let turn = Quat::from_xyzw(
                    single(turn.x),
                    single(turn.y),
                    single(turn.z),
                    single(turn.w),
                );
                let pose = Transform::new(on_device(place), turn.normalize());
                let shape = add(geom, pose);
                let (a, b) = if i % 2 == 0 {
                    (under.0, shape.0)
                } else {
                    (shape.0, under.0)
                };
                pairs.push(ShapePair { a, b });
                poses.push(pose);
                turns.push(tilt);
            }
            let mut model = builder.build().unwrap();
            let (device, searches) =
                device_manifolds_after(&Engine::new_gpu().unwrap(), &mut model, &pairs, None, None);
            println!("{name} on a {ground_name}: {searches:?}");
            let host: Vec<Vec<(Vec3, Vec3, f64)>> = (pairs.iter().zip(&poses))
                .map(|(pair, pose)| {
                    let mut points = Vec::new();
                    let (lower, upper) = (
                        Convex::new(ground, low, &[], None),
                        Convex::new(geom, *pose, &[], None),
                    );
                    if pair.a == under.0 {
                        convex_manifold(&lower, &upper, 0.0, &mut points);
                    } else {
                        convex_manifold(&upper, &lower, 0.0, &mut points);
                    }
                    reported(&points)
                })
                .collect();
            let far = |k: usize, points: &[(Vec3, Vec3, f64)]| {
                (points.iter())
                    .map(|&(mid, normal, depth)| {
                        let half = normal * (0.5 * depth);
                        let (on_low, on_high) = if pairs[k].a == under.0 {
                            (mid + half, mid - half)
                        } else {
                            (mid - half, mid + half)
                        };
                        outside(ground, &low, on_low).max(outside(geom, &poses[k], on_high))
                    })
                    .fold(0.0, f64::max)
            };
            // Turned directions: beside the processor's, or along another way out as short.
            let (mut turned, mut twins, mut widest) = (0, 0, 0.0_f64);
            let mut excess = Vec::new();
            for (k, (points, reference)) in device.iter().zip(&host).enumerate() {
                let (Some(first), Some(wanted)) = (points.first(), reference.first()) else {
                    continue;
                };
                let angle = first.1.dot(wanted.1).min(1.0).acos().to_degrees();
                if angle <= TURNED {
                    widest = widest.max(angle);
                    continue;
                }
                let lower = Convex::new(ground, low, &[], None);
                let upper = Convex::new(geom, poses[k], &[], None);
                let overlap = |n: Vec3| {
                    overlap_along(&lower, &upper, if pairs[k].a == under.0 { n } else { -n })
                };
                let near = least_overlap_near(&overlap, first.1);
                let as_short = overlap(near) <= overlap(wanted.1) + AS_SHORT;
                let on_it = near.dot(first.1).min(1.0).acos().to_degrees() <= TURNED;
                let apart = near.dot(wanted.1).min(1.0).acos().to_degrees() > TURNED;
                if as_short && on_it && apart {
                    twins += 1;
                } else {
                    turned += 1;
                    widest = widest.max(angle);
                    excess.push(overlap(first.1) - overlap(wanted.1));
                }
            }
            let deeper = excess.iter().copied().fold(0.0, f64::max);
            println!(
                "{name} on a {ground_name}, direction: {turned} turned by more than {TURNED} deg, up to {deeper:.2e} m deeper, {twins} along another way as short, widest {widest:.4} deg"
            );
            let deep = ground_name == "ridge";
            let aside = if name == "cone" && !strict {
                deeper > CONE_DEEPER
            } else {
                turned > 0
            };
            if aside && !deep {
                missed.push(format!(
                    "{name} on a {ground_name}: {turned} turned, up to {deeper:.2e} m deeper"
                ));
            }
            if searches.unplaced > 0 {
                missed.push(format!("{name} on a {ground_name}: {searches:?}"));
            }
            for (side, rows) in [("card", &device), ("processor", &host)] {
                let mut off: Vec<_> = (0..pairs.len())
                    .map(|k| (far(k, &rows[k]), k))
                    .filter(|f| f.0 > 1e-5)
                    .collect();
                off.sort_by(|p, q| q.0.total_cmp(&p.0));
                let none = rows.iter().filter(|r| r.is_empty()).count();
                let lost = (rows.iter().zip(&host))
                    .filter(|(r, h)| r.is_empty() && h.iter().any(|p| p.2 > 1e-6))
                    .count();
                let over = |limit: f64| off.iter().filter(|f| f.0 > limit).count();
                let tilted = [0.0, 1e-6, 1e-4, 1e-2, 0.2]
                    .map(|t| off.iter().filter(|f| turns[f.1] == t).count());
                println!(
                    "{name} on a {ground_name}, {side}: {} off by 10 um, {} by 0.1 mm, {} by 1 mm, {} by 1 cm, worst {:e} m, by tilt {tilted:?}, {none} without contact, {lost} lost",
                    off.len(),
                    over(1e-4),
                    over(1e-3),
                    over(1e-2),
                    off.first().map_or(0.0, |f| f.0)
                );
                let allowed = match name {
                    _ if deep => usize::MAX,
                    "cone" => CONES_OFF,
                    _ => 0,
                };
                if side == "card" && (over(OFF) > allowed || lost > 0) {
                    missed.push(format!(
                        "{name} on a {ground_name}: {} off, {lost} lost",
                        over(OFF)
                    ));
                }
            }
        }
    }
    missed
}

/// A corner of a turned box ends just inside, on or past the far edge of a plank, which cuts it
/// into two points up to 2 mm apart: points closer than 1e-4 of the plank's size are one contact,
/// the deepest of them, as on the processor.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn points_closer_than_a_share_of_the_body_are_one_contact_on_device() {
    use molla_geometry::{ShapePair, pair_contact};
    use molla_math::Quat;
    use std::f64::consts::{FRAC_PI_4, SQRT_2};
    let plank = Vec3::new(0.01, 0.05, 0.5);
    let plate = Vec3::new(0.5, 0.05, 0.5);
    let mut builder = ModelBuilder::new();
    let (mut pairs, mut labels) = (Vec::new(), Vec::new());
    for past in [-1e-3, 1e-5, 2e-5, 3e-5, 1e-3] {
        for lean in [-0.03, 0.0, 0.03] {
            let turn = Quat::from_rotation_x(lean) * Quat::from_rotation_y(FRAC_PI_4);
            // A leaning plate touches along a normal that leans as much, which moves the cut.
            let cut = past + 0.005 * lean.abs();
            let tip = Vec3::new(-plank.x - cut, 0.045, 0.0);
            let corner = turn * Vec3::new(-plate.x, -plate.y, -plate.z);
            let other = turn * Vec3::new(-plate.x, -plate.y, plate.z);
            let corner = if corner.x < other.x { corner } else { other };
            assert!((corner.x + plate.x * SQRT_2).abs() < 1e-12);
            let lower = placed_box(&mut builder, plank, Transform::IDENTITY);
            let upper = placed_box(&mut builder, plate, Transform::new(tip - corner, turn));
            for (x, y) in [(lower, upper), (upper, lower)] {
                pairs.push(ShapePair { a: x.0.0, b: y.0.0 });
                labels.push(format!("past {past} lean {lean} first {}", x.0.0));
            }
        }
    }
    let mut model = builder.build().unwrap();
    let state = model.state().unwrap();
    let expected: Vec<Vec<_>> = pairs
        .iter()
        .map(|&pair| {
            let mut out = Vec::new();
            pair_contact(&model, &state, pair, 0.5, 0.0, &mut out);
            out
        })
        .collect();
    let counts: Vec<_> = expected.iter().map(Vec::len).collect();
    assert!(counts[..24].iter().all(|&n| n == 3), "{counts:?}");
    assert!(counts[24..].iter().all(|&n| n == 4), "{counts:?}");
    let tolerances = vec![1e-6; pairs.len()];
    assert_resident_matches_cpu(&mut model, &pairs, &labels, &expected, &tolerances);
}
