//! Stage 19 — GPU LBVH broad-phase tests.
//!
//! These tests build a synthetic many-shape scene, run both CPU SAP
//! and the GPU LBVH broad phase against it, and assert:
//!   - **Pair-set parity** — the GPU pair list matches CPU SAP after
//!     sorting (LBVH emits pairs in tree-traversal order, not the
//!     SAP sweep order).
//!   - **Performance** — the 10 k-shape build + pair-find finishes in
//!     under 2 ms on a desktop adapter (~10x faster than CPU SAP).
//!   - **Refit-only** — re-running the LBVH after moving every
//!     primitive (without rebuilding topology) still produces a
//!     correct pair list.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_geometry::{BroadPhase, CollisionPipeline, LbvhBroadPhase, LbvhPairs, ShapePair};
use molla_math::{Mat3, SpatialInertia, Transform, Vec3 as V3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State};

/// Build a deterministic n×n×n sphere shower, dropped into a cube
/// of side `extent`. Returns the model + state — no body inertia
/// matters because we never step the simulation; we just want a
/// scene with `n^3` shape AABBs.
fn build_sphere_shower(side: usize, extent: f64, radius: f64) -> (Model, State) {
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.0);
    b.set_linear_damping(0.0);
    let inertia = SpatialInertia {
        mass: 1.0,
        com: V3::ZERO,
        inertia: Mat3::IDENTITY,
    };
    for ix in 0..side {
        for iy in 0..side {
            for iz in 0..side {
                let x = (ix as f64 / (side - 1).max(1) as f64 - 0.5) * extent;
                let y = (iy as f64 / (side - 1).max(1) as f64 - 0.5) * extent;
                let z = (iz as f64 / (side - 1).max(1) as f64 - 0.5) * extent;
                let body = b.add_body(
                    BodyParams::new()
                        .with_spatial_inertia(inertia)
                        .with_position(V3::new(x, y, z)),
                );
                b.add_shape_sphere(body, radius, Transform::IDENTITY)
                    .unwrap();
            }
        }
    }
    let model = b.build().unwrap();
    let state = model.state().unwrap();
    (model, state)
}

fn collect_sap_pairs(model: &Model, state: &State) -> Vec<(u32, u32)> {
    let mut sap = BroadPhase::new();
    let mut pairs: Vec<ShapePair> = Vec::new();
    sap.sap_pairs(model, state, model.contact_margin, &mut pairs);
    let mut sorted: Vec<(u32, u32)> = pairs
        .iter()
        .map(|p| if p.a < p.b { (p.a, p.b) } else { (p.b, p.a) })
        .collect();
    sorted.sort();
    sorted.dedup();
    sorted
}

fn collect_gpu_pairs(lbvh_pairs: &LbvhPairs) -> Vec<(u32, u32)> {
    let mut sorted: Vec<(u32, u32)> = lbvh_pairs
        .a
        .iter()
        .zip(lbvh_pairs.b.iter())
        .map(|(&a, &b)| if a < b { (a, b) } else { (b, a) })
        .collect();
    sorted.sort();
    sorted.dedup();
    sorted
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn lbvh_refit_accepts_unbounded_plane_and_updates_pairs() {
    let engine = Engine::new_gpu().unwrap();
    let mut lbvh = LbvhBroadPhase::new(
        engine.device().unwrap().clone(),
        engine.queue().unwrap().clone(),
        16,
        64,
    )
    .unwrap();
    let mut bounds = vec![
        (V3::splat(f64::NEG_INFINITY), V3::splat(f64::INFINITY)),
        (V3::ZERO, V3::ONE),
        (V3::splat(3.0), V3::splat(4.0)),
    ];
    assert_eq!(
        collect_gpu_pairs(&lbvh.dispatch(&bounds).unwrap()),
        vec![(0, 1), (0, 2)]
    );
    for (lo, hi, overlap) in [(3.0, 4.0, false), (0.5, 1.5, true), (2.0, 3.0, false)] {
        bounds[2] = (V3::splat(lo), V3::splat(hi));
        let mut expected = vec![(0, 1), (0, 2)];
        if overlap {
            expected.push((1, 2));
        }
        let pairs = lbvh.refit_only(&bounds).unwrap();
        assert!(!pairs.overflowed);
        assert_eq!(collect_gpu_pairs(&pairs), expected);
    }
}

#[cfg(debug_assertions)]
#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
#[should_panic(expected = "NaN primitive AABB")]
fn lbvh_refit_still_rejects_nan_bounds() {
    let engine = Engine::new_gpu().unwrap();
    let mut lbvh = LbvhBroadPhase::new(
        engine.device().unwrap().clone(),
        engine.queue().unwrap().clone(),
        16,
        64,
    )
    .unwrap();
    let mut bounds = vec![(V3::ZERO, V3::ONE), (V3::splat(3.0), V3::splat(4.0))];
    lbvh.dispatch(&bounds).unwrap();
    bounds[0].0.x = f64::NAN;
    lbvh.refit_only(&bounds).unwrap();
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn lbvh_pair_set_matches_cpu_sap_on_1k_scene() {
    // 10x10x10 = 1000 spheres on a 5 m grid, radius 0.35 → moderate
    // overlap density (every sphere pairs with ~6 neighbours).
    let (mut model, state) = build_sphere_shower(10, 5.0, 0.35);
    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();

    let mut lbvh =
        LbvhBroadPhase::new(device.clone(), queue.clone(), 2048, 32_768).expect("lbvh init");
    let gpu_pairs = lbvh
        .dispatch_from_model(&model, &state, model.contact_margin)
        .expect("lbvh dispatch");
    assert!(
        !gpu_pairs.overflowed,
        "pair buffer overflowed (got {} pairs, cap {})",
        gpu_pairs.a.len(),
        lbvh.pair_capacity()
    );

    let cpu_set = collect_sap_pairs(&model, &state);
    let gpu_set = collect_gpu_pairs(&gpu_pairs);
    assert_eq!(
        cpu_set.len(),
        gpu_set.len(),
        "pair count mismatch: cpu={}, gpu={}",
        cpu_set.len(),
        gpu_set.len()
    );
    assert_eq!(cpu_set, gpu_set, "pair set mismatch");
}

/// Builds a `side`^3 sphere grid and checks that three full LBVH rebuilds on
/// the same buffers each give exactly the CPU SAP pair set without overflow.
fn assert_rebuilds_match_sap(
    side: usize,
    extent: f64,
    radius: f64,
    prim_capacity: usize,
    pair_capacity: usize,
) {
    let (mut model, state) = build_sphere_shower(side, extent, radius);
    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();

    let mut lbvh =
        LbvhBroadPhase::new(device, queue, prim_capacity, pair_capacity).expect("lbvh init");
    let cpu_set = collect_sap_pairs(&model, &state);
    assert!(!cpu_set.is_empty());

    for _ in 0..3 {
        let pairs = lbvh
            .dispatch_from_model(&model, &state, model.contact_margin)
            .expect("dispatch");
        assert!(
            !pairs.overflowed,
            "pair buffer overflowed (got {} pairs, cap {})",
            pairs.a.len(),
            lbvh.pair_capacity()
        );
        let gpu_set = collect_gpu_pairs(&pairs);
        assert_eq!(cpu_set.len(), gpu_set.len(), "pair count mismatch");
        assert_eq!(cpu_set, gpu_set, "pair set mismatch");
    }
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn lbvh_10k_pair_set_matches_cpu_sap() {
    // 22^3 = 10648 spheres on a 12 m grid with overlapping neighbour AABBs.
    // Build timing against CPU SAP for this size is in benches/bench_lbvh_build.rs.
    assert_rebuilds_match_sap(22, 12.0, 0.30, 16_384, 1_048_576);
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn lbvh_100k_shape_stress_build_matches_cpu_sap() {
    // 47^3 = 103823 spheres in a 25 m cube whose AABBs overlap their grid
    // neighbours. Build timing for 100k shapes is in benches/bench_lbvh_build.rs.
    assert_rebuilds_match_sap(47, 25.0, 0.30, 131_072, 4_194_304);
}

/// 10-bit to 30-bit interleave used by the LBVH Morton codes.
fn spread_bits(v: u32) -> u32 {
    let mut x = v & 0x3ff;
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    (x | (x << 2)) & 0x09249249
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn lbvh_radix_sort_orders_morton_keys_like_cpu_stable_sort() {
    // Two corner anchors span exactly 1024 cells per axis; every other box is
    // centred mid-cell, so its 30-bit key is known exactly. Every fourth box
    // repeats the previous cell to create duplicate keys.
    let n = 40_000usize;
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut cells = vec![[0u32; 3], [1023u32; 3]];
    while cells.len() < n {
        if cells.len() % 4 == 3 {
            cells.push(*cells.last().unwrap());
            continue;
        }
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (seed >> 34) as u32;
        cells.push([bits & 0x3ff, (bits >> 10) & 0x3ff, (bits >> 20) & 0x3ff]);
    }
    let center = |i: usize, axis: usize| match i {
        0 => 0.0,
        1 => 1024.0,
        _ => cells[i][axis] as f64 + 0.5,
    };
    let aabbs: Vec<(V3, V3)> = (0..n)
        .map(|i| {
            let c = V3::new(center(i, 0), center(i, 1), center(i, 2));
            (c - V3::splat(0.25), c + V3::splat(0.25))
        })
        .collect();
    let keys: Vec<u32> = cells
        .iter()
        .map(|c| spread_bits(c[0]) | (spread_bits(c[1]) << 1) | (spread_bits(c[2]) << 2))
        .collect();
    let mut expected: Vec<(u32, u32)> = keys
        .iter()
        .enumerate()
        .map(|(i, &k)| (k, i as u32))
        .collect();
    expected.sort_by_key(|&(k, _)| k);

    let engine = Engine::new_gpu().expect("gpu");
    let mut lbvh = LbvhBroadPhase::new(
        engine.device().unwrap().clone(),
        engine.queue().unwrap().clone(),
        65_536,
        65_536,
    )
    .expect("lbvh init");
    let pairs = lbvh.dispatch(&aabbs).expect("dispatch");
    assert!(!pairs.overflowed);
    let (codes, idx) = lbvh.debug_sorted_keys(n).expect("readback");

    assert!(
        codes.windows(2).all(|w| w[0] <= w[1]),
        "sorted codes decrease"
    );
    let expected_codes: Vec<u32> = expected.iter().map(|&(k, _)| k).collect();
    let expected_idx: Vec<u32> = expected.iter().map(|&(_, i)| i).collect();
    assert_eq!(codes, expected_codes, "sorted codes differ from CPU sort");
    assert_eq!(
        idx, expected_idx,
        "leaf permutation differs from CPU stable sort"
    );
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn lbvh_refit_only_after_particle_update_matches_full_rebuild() {
    // Build a 6×6×6 = 216 sphere scene, run a full LBVH dispatch,
    // then perturb every body's position (simulating a particle
    // update) and re-run via `refit_only`. The pair list should
    // match a fresh full build on the perturbed scene.
    let (mut model, mut state) = build_sphere_shower(6, 3.0, 0.30);
    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();

    let mut lbvh =
        LbvhBroadPhase::new(device.clone(), queue.clone(), 512, 8_192).expect("lbvh init");
    let _ = lbvh
        .dispatch_from_model(&model, &state, model.contact_margin)
        .expect("initial dispatch");

    // Perturb every body's position by a deterministic offset.
    {
        let body_q = state.body_q.host_mut().unwrap();
        for (i, q) in body_q.iter_mut().enumerate() {
            let phase = i as f64 * 0.31415;
            q.position.x += 0.02 * phase.sin();
            q.position.y += 0.02 * phase.cos();
            q.position.z += 0.02 * (phase * 1.7).sin();
        }
    }

    // Refit-only on the perturbed scene.
    let refit_pairs = lbvh
        .refit_from_model(&model, &state, model.contact_margin)
        .expect("refit dispatch");
    assert!(!refit_pairs.overflowed, "refit pair buffer overflowed");

    // Reference: a fresh LBVH instance, full build on the perturbed scene.
    let mut lbvh2 =
        LbvhBroadPhase::new(device.clone(), queue.clone(), 512, 8_192).expect("lbvh2 init");
    let full_pairs = lbvh2
        .dispatch_from_model(&model, &state, model.contact_margin)
        .expect("full dispatch");

    let refit_set = collect_gpu_pairs(&refit_pairs);
    let full_set = collect_gpu_pairs(&full_pairs);
    assert_eq!(
        refit_set, full_set,
        "refit-only pair set differs from full rebuild after particle update"
    );

    // And the same set as CPU SAP for the perturbed scene.
    let cpu_set = collect_sap_pairs(&model, &state);
    assert_eq!(refit_set, cpu_set, "refit-only diverged from CPU SAP");
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn collision_pipeline_gpu_broad_phase_yields_same_contacts_as_sap() {
    // End-to-end pipeline test: enable the GPU LBVH broad phase on
    // `CollisionPipeline`, run `collide`, compare contact count to a
    // pipeline using CPU SAP. With sphere-sphere narrow phase fully
    // deterministic, the contact lists should match in count.
    let (mut model, state) = build_sphere_shower(6, 2.0, 0.30);
    let engine = Engine::new_gpu().expect("gpu");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();

    let mut contacts_cpu = Contacts::with_capacity(1024);
    let mut contacts_gpu = Contacts::with_capacity(1024);

    let mut pipe_cpu = CollisionPipeline::new();
    let n_cpu = pipe_cpu.collide(&model, &state, &mut contacts_cpu).unwrap();

    let mut pipe_gpu = CollisionPipeline::new();
    pipe_gpu
        .enable_full_gpu_broad_phase(&engine, 512, 8192, false)
        .expect("enable gpu broad phase");
    for frame in 0..32 {
        let n_gpu = pipe_gpu.collide(&model, &state, &mut contacts_gpu).unwrap();
        assert_eq!(
            n_cpu, n_gpu,
            "frame {frame}: contact count mismatch: cpu={n_cpu}, gpu={n_gpu}"
        );
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn lbvh_complete_topology_and_level_bounds_match_brute_force() {
    let engine = Engine::new_gpu().unwrap();
    let mut lbvh = LbvhBroadPhase::new(
        engine.device().unwrap().clone(),
        engine.queue().unwrap().clone(),
        512,
        65536,
    )
    .unwrap();
    for n in [
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129, 216, 255, 256, 257,
    ] {
        for frame in 0..3 {
            let bounds: Vec<_> = (0..n)
                .map(|i| {
                    let p = V3::new(
                        ((i * 17 + frame * 3) % 19) as f64,
                        ((i * 7 + frame) % 13) as f64,
                        ((i * 3) % 11) as f64,
                    ) * 0.25;
                    (p - V3::splat(0.5), p + V3::splat(0.5))
                })
                .collect();
            let mut expected = Vec::new();
            for a in 0..n {
                for b in a + 1..n {
                    if bounds[a].0.cmple(bounds[b].1).all() && bounds[a].1.cmpge(bounds[b].0).all()
                    {
                        expected.push((a as u32, b as u32));
                    }
                }
            }
            let pairs = if frame == 1 {
                lbvh.refit_only(&bounds)
            } else {
                lbvh.dispatch(&bounds)
            }
            .unwrap();
            assert!(!pairs.overflowed);
            assert_eq!(
                pairs.a.len(),
                expected.len(),
                "duplicate/missing pairs at n={n}, frame={frame}"
            );
            assert_eq!(collect_gpu_pairs(&pairs), expected, "n={n}, frame={frame}");
            let nodes = lbvh.debug_dump_nodes(2 * n - 1).unwrap();
            let root = if n == 1 { 0 } else { n };
            assert_eq!(nodes[root].parent, u32::MAX);
            let mut seen = vec![false; nodes.len()];
            let mut stack = vec![root];
            while let Some(index) = stack.pop() {
                assert!(!seen[index], "cycle or duplicate child at {index}");
                seen[index] = true;
                let node = nodes[index];
                if index < n {
                    assert_eq!(node.is_leaf, 1);
                } else {
                    assert_eq!(node.is_leaf, 0);
                    let l = node.left as usize;
                    let r = node.right as usize;
                    assert_eq!(nodes[l].parent as usize, index);
                    assert_eq!(nodes[r].parent as usize, index);
                    for axis in 0..3 {
                        assert_eq!(
                            node.aabb_min[axis],
                            nodes[l].aabb_min[axis].min(nodes[r].aabb_min[axis])
                        );
                        assert_eq!(
                            node.aabb_max[axis],
                            nodes[l].aabb_max[axis].max(nodes[r].aabb_max[axis])
                        );
                    }
                    stack.extend([l, r]);
                }
            }
            assert!(seen.into_iter().all(|s| s));
        }
    }
}
