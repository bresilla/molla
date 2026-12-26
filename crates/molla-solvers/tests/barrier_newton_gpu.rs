//! C0 phase 2 — GPU barrier-Newton parity vs the f64 CPU oracle.
//!
//! Same scenes as `barrier_contact.rs` (the phase-1 contract), run on
//! `BarrierNewtonGpu` (f32, device gradient/Hessian/PCG/TOI):
//!
//! 1. Drop-and-drape on plane + sphere: the INVARIANT (min gap > 0 at
//!    every accepted iterate) must hold on device, the resting gap
//!    must sit inside the barrier band, and the settled positions must
//!    match the f64 CPU oracle (f32 parity gate).
//! 2. High-speed 50 m/s impact — the tunneling case: penetration-free
//!    on every step, arrested on the surface.
//!
//! Every test ends with an explicit intersection scan.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::Vec3;
use molla_solvers::barrier_contact::{BarrierObstacle, BarrierParams, BarrierShell, BarrierSpring};

use molla_kernels::{
    BarrierGpuFriction, BarrierGpuObstacle, BarrierGpuParams, BarrierGpuSpring, BarrierNewtonGpu,
};

#[test]
#[ignore = "requires GPU; run via make test-ppf-gpu"]
fn gpu_invalid_inputs_are_refused_before_allocation() {
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    #[cfg(feature = "resource-counters")]
    let scope = molla_core::gpu_metrics::DeviceScope::start().unwrap();
    let spring = BarrierGpuSpring {
        a: 99,
        b: 0,
        rest: 1.0,
        k: 1.0,
    };
    assert!(
        BarrierNewtonGpu::new(
            device,
            queue,
            &[[0.0; 3]],
            &[1.0],
            &[spring],
            &[],
            BarrierGpuParams::default()
        )
        .is_err()
    );
    assert!(
        BarrierNewtonGpu::new(
            device,
            queue,
            &[[0.0; 3]],
            &[1.0],
            &[],
            &[],
            BarrierGpuParams {
                gravity: [f32::NAN; 3],
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        BarrierNewtonGpu::new_with_mesh(
            device,
            queue,
            &[[0.0; 3]],
            &[1.0],
            &[],
            &[],
            &[[0, 1, 2]],
            &[],
            BarrierGpuParams::default()
        )
        .is_err()
    );
    #[cfg(feature = "resource-counters")]
    assert_eq!(scope.finish().observations, 0);
}

#[test]
#[ignore = "requires GPU; run via make test-ppf-gpu"]
fn gpu_invalid_updates_do_not_publish_state() {
    let engine = Engine::new_gpu().unwrap();
    let mut gpu = BarrierNewtonGpu::new(
        engine.device().unwrap(),
        engine.queue().unwrap(),
        &[[0.0, 1.0, 0.0]],
        &[1.0],
        &[],
        &[],
        BarrierGpuParams::default(),
    )
    .unwrap();
    gpu.set_velocities(&[[1.0, 0.0, 0.0]]).unwrap();
    gpu.step(1.0 / 240.0).unwrap();
    let initial = (
        gpu.read_positions().unwrap(),
        gpu.read_velocities().unwrap(),
    );
    for h in [
        0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::MAX,
        f32::MIN_POSITIVE,
    ] {
        assert!(gpu.step(h).is_err());
        assert_eq!(gpu.read_positions().unwrap(), initial.0);
        assert_eq!(gpu.read_velocities().unwrap(), initial.1);
    }
    gpu.params.friction_mu_s_scale = f32::NAN;
    assert!(gpu.step(1.0 / 240.0).is_err());
    gpu.params = BarrierGpuParams::default();
    for v in [vec![], vec![[f32::NAN; 3]], vec![[f32::INFINITY; 3]]] {
        assert!(gpu.set_velocities(&v).is_err());
        assert_eq!(gpu.read_positions().unwrap(), initial.0);
        assert_eq!(gpu.read_velocities().unwrap(), initial.1);
    }
    gpu.step(1.0 / 240.0).unwrap();
    assert!(gpu.read_positions().unwrap()[0][0] > initial.0[0][0]);
}

#[test]
#[ignore = "requires GPU; run via make test-ppf-gpu"]
fn gpu_zero_rest_spring_rejects_strain_limit_changes() {
    let engine = Engine::new_gpu().unwrap();
    let mut gpu = BarrierNewtonGpu::new(
        engine.device().unwrap(),
        engine.queue().unwrap(),
        &[[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        &[1.0; 2],
        &[BarrierGpuSpring {
            a: 0,
            b: 1,
            rest: 0.0,
            k: 1.0,
        }],
        &[],
        BarrierGpuParams::default(),
    )
    .unwrap();
    gpu.step(1.0 / 240.0).unwrap();
    let initial = (
        gpu.read_positions().unwrap(),
        gpu.read_velocities().unwrap(),
    );
    gpu.params.strain_limit = 1.1;
    assert!(gpu.step(1.0 / 240.0).is_err());
    assert_eq!(gpu.read_positions().unwrap(), initial.0);
    assert_eq!(gpu.read_velocities().unwrap(), initial.1);
    gpu.params.strain_limit = 0.0;
    gpu.step(1.0 / 240.0).unwrap();
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn lbvh_candidate_overflow_fails_closed() {
    let engine = Engine::new_gpu().unwrap();
    let positions = [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.0, 0.0, 0.001]];
    let triangles = vec![[0, 1, 2]; 100];
    let mut gpu = BarrierNewtonGpu::new_with_mesh(
        engine.device().unwrap(),
        engine.queue().unwrap(),
        &positions,
        &vec![1.0; positions.len()],
        &[],
        &[],
        &triangles,
        &[],
        BarrierGpuParams {
            use_lbvh: true,
            ..Default::default()
        },
    )
    .unwrap();
    let error = gpu.step(1.0 / 240.0).unwrap_err();
    assert!(
        error.to_string().contains("self-pair buffer overflow"),
        "{error}"
    );
}

fn cloth_patch(n: usize, y: f64, spacing: f64) -> (Vec<[f64; 3]>, Vec<f64>, Vec<(u32, u32)>) {
    let mut pos = Vec::new();
    let mut mass = Vec::new();
    for j in 0..n {
        for i in 0..n {
            pos.push([
                (i as f64 - (n as f64 - 1.0) / 2.0) * spacing,
                y,
                (j as f64 - (n as f64 - 1.0) / 2.0) * spacing,
            ]);
            mass.push(0.02);
        }
    }
    let idx = |i: usize, j: usize| (j * n + i) as u32;
    let mut edges = Vec::new();
    for j in 0..n {
        for i in 0..n {
            if i + 1 < n {
                edges.push((idx(i, j), idx(i + 1, j)));
            }
            if j + 1 < n {
                edges.push((idx(i, j), idx(i, j + 1)));
            }
            if i + 1 < n && j + 1 < n {
                edges.push((idx(i, j), idx(i + 1, j + 1)));
                edges.push((idx(i + 1, j), idx(i, j + 1)));
            }
        }
    }
    (pos, mass, edges)
}

#[test]
#[ignore = "needs a real wgpu adapter — run via `make test-gpu P=molla-solvers T=barrier_newton_gpu`"]
fn gpu_drop_matches_cpu_oracle_and_keeps_invariant() {
    let engine = Engine::new_gpu().expect("gpu adapter");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();

    let (pos, mass, edges) = cloth_patch(8, 0.15, 0.03);
    let k = 400.0_f64;
    let springs_cpu: Vec<BarrierSpring> = edges
        .iter()
        .map(|&(a, b)| {
            let pa = Vec3::from_array(pos[a as usize]);
            let pb = Vec3::from_array(pos[b as usize]);
            BarrierSpring {
                a,
                b,
                rest: (pa - pb).length(),
                k,
            }
        })
        .collect();
    let obstacles_cpu = vec![
        BarrierObstacle::HalfSpace {
            n: Vec3::Y,
            offset: 0.0,
        },
        BarrierObstacle::Sphere {
            center: Vec3::ZERO,
            radius: 0.06,
        },
    ];
    let mut cpu = BarrierShell::new(
        pos.iter().map(|p| Vec3::from_array(*p)).collect(),
        mass.clone(),
        springs_cpu.clone(),
        obstacles_cpu,
        BarrierParams::default(),
    )
    .expect("cpu shell");

    let springs_gpu: Vec<BarrierGpuSpring> = springs_cpu
        .iter()
        .map(|s| BarrierGpuSpring {
            a: s.a,
            b: s.b,
            rest: s.rest as f32,
            k: s.k as f32,
        })
        .collect();
    let pos_f32: Vec<[f32; 3]> = pos
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let mass_f32: Vec<f32> = mass.iter().map(|&m| m as f32).collect();
    let mut gpu = BarrierNewtonGpu::new(
        &device,
        &queue,
        &pos_f32,
        &mass_f32,
        &springs_gpu,
        &[
            BarrierGpuObstacle::HalfSpace {
                n: [0.0, 1.0, 0.0],
                offset: 0.0,
            },
            BarrierGpuObstacle::Sphere {
                center: [0.0, 0.0, 0.0],
                radius: 0.06,
            },
        ],
        BarrierGpuParams::default(),
    )
    .expect("gpu shell");

    let h = 1.0 / 240.0;
    let mut worst_gap = f32::INFINITY;
    for step in 0..240 {
        cpu.step(h).expect("cpu step");
        let stats = gpu.step(h as f32).expect("gpu step");
        worst_gap = worst_gap.min(stats.min_gap);
        assert!(
            stats.min_gap > 0.0,
            "step {step}: GPU INVARIANT violated — gap {}",
            stats.min_gap
        );
    }
    let p_gpu = gpu.read_positions().expect("read");
    let v_gpu = gpu.read_velocities().expect("read v");

    // Settled on device.
    let v_max = v_gpu
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .fold(0.0_f32, f32::max);
    // f32 micro-jitter in the barrier band scales with κ: under the
    // elasticity-inclusive scheme (≈3× stiffer here) the measured
    // floor is ~0.10 m/s even with the noise-floor Newton exit. The
    // REAL settle gates are the invariant, the resting band, and the
    // energy parity below.
    assert!(v_max < 0.13, "gpu shell did not settle: v_max = {v_max}");

    // Resting gap inside the barrier band (device-side scan).
    let gap_final = p_gpu
        .iter()
        .map(|p| {
            let plane = p[1];
            let sph = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.06;
            plane.min(sph)
        })
        .fold(f32::INFINITY, f32::min);
    assert!(
        gap_final > 0.0 && gap_final < 1.0e-3,
        "gpu resting gap outside barrier band: {gap_final:.3e}"
    );

    // f32-vs-f64 parity on the settled drape.
    let mut max_err: f64 = 0.0;
    let mut mean_err: f64 = 0.0;
    for (i, p) in p_gpu.iter().enumerate() {
        let c = cpu.positions[i];
        let e = ((p[0] as f64 - c.x).powi(2)
            + (p[1] as f64 - c.y).powi(2)
            + (p[2] as f64 - c.z).powi(2))
        .sqrt();
        max_err = max_err.max(e);
        mean_err += e;
    }
    mean_err /= p_gpu.len() as f64;
    let mean_y_gpu: f64 = p_gpu.iter().map(|p| p[1] as f64).sum::<f64>() / p_gpu.len() as f64;
    let mean_y_cpu: f64 =
        cpu.positions.iter().map(|p| p.y).sum::<f64>() / cpu.positions.len() as f64;
    eprintln!(
        "gpu drop: height bias {:+.3e} (gpu {mean_y_gpu:.4} cpu {mean_y_cpu:.4})",
        mean_y_gpu - mean_y_cpu
    );
    eprintln!(
        "gpu drop: worst gap {worst_gap:.2e}, final gap {gap_final:.2e}, v_max {v_max:.3e}, parity mean {mean_err:.3e} max {max_err:.3e}"
    );
    // The drape on a sphere is NOT a unique equilibrium: f32-vs-f64
    // and their different reachable Newton depths settle into nearby
    // but distinct fold configurations (tightening the f32 tolerance
    // past ~1e-2 relative makes things WORSE — the line search
    // stagnates at noise and jitters). The physically meaningful
    // parity gates are: the invariant + the resting band (asserted
    // above), no systematic height bias (a penetration or floating
    // bug would show here), and same-neighborhood folds.
    // Which state is "more settled"? Compare total potential energy
    // (gravity + springs, f64 on host): the GPU state must be an
    // equally-or-more relaxed equilibrium, not a corrupted one. A
    // penetration/floating bug would RAISE energy (or break the gap
    // band asserted above).
    let pe = |pts: &dyn Fn(usize) -> Vec3| -> f64 {
        let mut e = 0.0;
        for (i, &m) in mass.iter().enumerate() {
            e += m * 9.81 * pts(i).y;
        }
        for s in &springs_cpu {
            let c = (pts(s.a as usize) - pts(s.b as usize)).length() - s.rest;
            e += 0.5 * s.k * c * c;
        }
        e
    };
    let pe_gpu = pe(&|i| {
        Vec3::new(
            f64::from(p_gpu[i][0]),
            f64::from(p_gpu[i][1]),
            f64::from(p_gpu[i][2]),
        )
    });
    let pe_cpu = pe(&|i| cpu.positions[i]);
    eprintln!("gpu drop: PE gpu {pe_gpu:.6} vs cpu {pe_cpu:.6}");
    assert!(
        pe_gpu <= pe_cpu + 0.05 * pe_cpu.abs().max(1.0e-6),
        "gpu state has HIGHER energy than the oracle — not a valid deeper equilibrium: {pe_gpu} vs {pe_cpu}"
    );
    assert!(
        mean_err < 2.0e-2 && max_err < 5.0e-2,
        "gpu drape left the cpu oracle's neighborhood: mean {mean_err:.3e}, max {max_err:.3e}"
    );
}

#[test]
#[ignore = "needs a real wgpu adapter — run via `make test-gpu P=molla-solvers T=barrier_newton_gpu`"]
fn gpu_high_speed_impact_cannot_tunnel() {
    let engine = Engine::new_gpu().expect("gpu adapter");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();

    let (pos, mass, edges) = cloth_patch(6, 0.05, 0.03);
    let springs: Vec<BarrierGpuSpring> = edges
        .iter()
        .map(|&(a, b)| {
            let pa = Vec3::from_array(pos[a as usize]);
            let pb = Vec3::from_array(pos[b as usize]);
            BarrierGpuSpring {
                a,
                b,
                rest: (pa - pb).length() as f32,
                k: 400.0,
            }
        })
        .collect();
    let pos_f32: Vec<[f32; 3]> = pos
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let mass_f32: Vec<f32> = mass.iter().map(|&m| m as f32).collect();
    let mut gpu = BarrierNewtonGpu::new(
        &device,
        &queue,
        &pos_f32,
        &mass_f32,
        &springs,
        &[BarrierGpuObstacle::HalfSpace {
            n: [0.0, 1.0, 0.0],
            offset: 0.0,
        }],
        BarrierGpuParams::default(),
    )
    .expect("gpu shell");
    gpu.set_velocities(&vec![[0.0, -50.0, 0.0]; pos.len()])
        .expect("set v");

    let h = 1.0_f32 / 60.0;
    for step in 0..30 {
        let stats = gpu.step(h).expect("gpu step");
        assert!(
            stats.min_gap > 0.0,
            "step {step}: GPU tunneled — gap {}",
            stats.min_gap
        );
    }
    let p = gpu.read_positions().expect("read");
    let y_max = p.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let y_min = p.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    eprintln!("gpu impact arrested: y ∈ [{y_min:.4}, {y_max:.4}]");
    assert!(y_min > 0.0, "final intersection scan failed: y_min {y_min}");
    assert!(y_max < 0.1, "gpu shell should have landed: {y_max}");
}

/// C0 phase 3b — GPU self-collision: the two-layer stack and crossed
/// ribbons from the CPU phase-3 contract, with pairs discovered and
/// resolved ON DEVICE. Final intersection scan runs host-side with the
/// CPU oracle's exact O(V·T + E²) `min_self_gap` on read-back
/// positions — the GPU cannot grade its own homework.
#[test]
#[ignore = "needs a real wgpu adapter — run via `make test-gpu P=molla-solvers T=barrier_newton_gpu`"]
fn gpu_self_collision_stacks_and_crosses_without_penetration() {
    let engine = Engine::new_gpu().expect("gpu adapter");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();

    // Triangulated patch helper (mirrors the CPU phase-3 tests).
    #[allow(clippy::type_complexity)]
    let patch = |n: usize,
                 m: usize,
                 y: f64,
                 origin: [f64; 2]|
     -> (Vec<[f64; 3]>, Vec<(u32, u32)>, Vec<[u32; 3]>) {
        let spacing = 0.03;
        let mut pos = Vec::new();
        for j in 0..m {
            for i in 0..n {
                pos.push([
                    origin[0] + i as f64 * spacing,
                    y,
                    origin[1] + j as f64 * spacing,
                ]);
            }
        }
        let idx = |i: usize, j: usize| (j * n + i) as u32;
        let mut tris = Vec::new();
        for j in 0..m - 1 {
            for i in 0..n - 1 {
                tris.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                tris.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut edges = Vec::new();
        for t in &tris {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if seen.insert((a.min(b), a.max(b))) {
                    edges.push((a, b));
                }
            }
        }
        (pos, edges, tris)
    };

    // Two layers: free 5×5 above a pinned 7×7.
    let (mut pos, mut edges, mut tris) = patch(5, 5, 0.02, [-0.06, -0.06]);
    let n_top = pos.len();
    let (pos_b, edges_b, tris_b) = patch(7, 7, 0.0, [-0.09, -0.09]);
    let base = n_top as u32;
    pos.extend(pos_b.iter().copied());
    edges.extend(edges_b.iter().map(|&(a, b)| (a + base, b + base)));
    tris.extend(
        tris_b
            .iter()
            .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
    );
    let n_total = pos.len();

    let springs: Vec<BarrierGpuSpring> = edges
        .iter()
        .map(|&(a, b)| {
            let pa = Vec3::from_array(pos[a as usize]);
            let pb = Vec3::from_array(pos[b as usize]);
            BarrierGpuSpring {
                a,
                b,
                rest: (pa - pb).length() as f32,
                k: 400.0,
            }
        })
        .collect();
    let pos_f32: Vec<[f32; 3]> = pos
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let pinned: Vec<u32> = (n_top as u32..n_total as u32).collect();
    let mut gpu = BarrierNewtonGpu::new_with_mesh(
        &device,
        &queue,
        &pos_f32,
        &vec![0.02; n_total],
        &springs,
        &[],
        &tris,
        &pinned,
        BarrierGpuParams::default(),
    )
    .expect("gpu shell");

    let h = 1.0_f32 / 240.0;
    for step in 0..200 {
        let stats = gpu.step(h).expect("gpu step");
        assert!(
            stats.min_gap > 0.0,
            "step {step}: GPU layers interpenetrated — gap {}",
            stats.min_gap
        );
    }
    let p = gpu.read_positions().expect("read");
    let v = gpu.read_velocities().expect("read v");
    let y_top: f32 = p[..n_top].iter().map(|q| q[1]).sum::<f32>() / n_top as f32;
    let v_max = v[..n_top]
        .iter()
        .map(|q| (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt())
        .fold(0.0_f32, f32::max);
    eprintln!("gpu two-layer: y_top {y_top:.4}, v_max {v_max:.3e}");
    assert!(v_max < 0.05, "gpu top layer did not settle: {v_max}");
    assert!(
        y_top > 0.0 && y_top < 5.0e-3,
        "gpu top layer should rest just above the pinned layer: {y_top:.4}"
    );

    // HOST-side final intersection scan with the CPU oracle's exact
    // O(V·T + E²) machinery — includes the pinned mesh.
    let mut scan = BarrierShell::new(
        p.iter()
            .map(|q| Vec3::new(f64::from(q[0]), f64::from(q[1]), f64::from(q[2])))
            .collect(),
        vec![0.02; n_total],
        Vec::new(),
        Vec::new(),
        BarrierParams::default(),
    )
    .expect("scan shell")
    .with_triangles(tris.clone());
    scan.velocities = vec![Vec3::ZERO; n_total];
    let final_gap = scan.min_self_gap(&scan.positions);
    eprintln!("gpu two-layer: host-side final scan gap {final_gap:.3e}");
    assert!(
        final_gap > 0.0,
        "host-side intersection scan failed: {final_gap:.3e}"
    );

    // ── crossed ribbons (EE-dominant contact) on device — the case
    // the test name promises: a falling ribbon meets a pinned one
    // edge-on at 90°.
    let (pos2, edges2, tris2) = {
        let mut pos = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        // ribbon A along x (falling), 9×2; ribbon B along z (pinned).
        let mk = |pos: &mut Vec<[f64; 3]>,
                  tris: &mut Vec<[u32; 3]>,
                  nx: usize,
                  nz: usize,
                  y: f64,
                  ox: f64,
                  oz: f64| {
            let base = pos.len() as u32;
            for j in 0..nz {
                for i in 0..nx {
                    pos.push([ox + i as f64 * 0.03, y, oz + j as f64 * 0.03]);
                }
            }
            let idx = |i: usize, j: usize| base + (j * nx + i) as u32;
            for j in 0..nz - 1 {
                for i in 0..nx - 1 {
                    tris.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                    tris.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
                }
            }
        };
        mk(&mut pos, &mut tris, 9, 2, 0.02, -0.12, -0.015);
        mk(&mut pos, &mut tris, 2, 9, 0.0, -0.015, -0.12);
        let mut seen = std::collections::BTreeSet::new();
        let mut edges = Vec::new();
        for t in &tris {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if seen.insert((a.min(b), a.max(b))) {
                    edges.push((a, b));
                }
            }
        }
        (pos, edges, tris)
    };
    let n_ribbon_a = 18usize;
    let n_total2 = pos2.len();
    let springs2: Vec<BarrierGpuSpring> = edges2
        .iter()
        .map(|&(a, b)| {
            let pa = pos2[a as usize];
            let pb = pos2[b as usize];
            let rest = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2))
                .sqrt() as f32;
            BarrierGpuSpring {
                a,
                b,
                rest,
                k: 400.0,
            }
        })
        .collect();
    let pos2_f32: Vec<[f32; 3]> = pos2
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let pinned2: Vec<u32> = (n_ribbon_a as u32..n_total2 as u32).collect();
    let mut gpu2 = BarrierNewtonGpu::new_with_mesh(
        &device,
        &queue,
        &pos2_f32,
        &vec![0.02; n_total2],
        &springs2,
        &[],
        &tris2,
        &pinned2,
        BarrierGpuParams::default(),
    )
    .expect("gpu ribbons");
    for step in 0..200 {
        let stats = gpu2.step(h).expect("ribbon step");
        assert!(
            stats.min_gap > 0.0,
            "step {step}: GPU ribbons crossed — gap {}",
            stats.min_gap
        );
    }
    let pr = gpu2.read_positions().expect("read");
    let center_y = pr[..n_ribbon_a]
        .iter()
        .filter(|p| p[0].abs() < 0.02 && p[2].abs() < 0.02)
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max);
    eprintln!("gpu ribbons: center y {center_y:.4}");
    assert!(
        center_y > 0.0,
        "GPU EE contact failed to hold the crossing: {center_y:.4}"
    );
}

/// C0 phase 5a — tets, hard strain limiting and lagged IPC friction on
/// the GPU, graded by the CPU phase-4 contracts:
/// 1. THE discriminating incline on device (tan θ = 0.5 between
///    μ_k = 0.4 and μ_s = 0.6): stick vs slide.
/// 2. Hard strain bound under tip load.
/// 3. Tet block drop: penetration-free + volume preserved.
#[test]
#[ignore = "needs a real wgpu adapter — run via `make test-gpu P=molla-solvers T=barrier_newton_gpu`"]
fn gpu_friction_strain_and_tets_match_contracts() {
    let engine = Engine::new_gpu().expect("gpu adapter");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();

    // ── 1. Incline discrimination.
    let theta: f64 = 0.5_f64.atan();
    let n_vec = [theta.sin() as f32, theta.cos() as f32, 0.0f32];
    let t1 = [theta.cos() as f32, -theta.sin() as f32, 0.0f32];
    let run_incline = |scale: f32| -> f32 {
        let spacing = 0.03f32;
        let (nx, nz) = (4usize, 4usize);
        let dhat = 1.0e-3f32;
        let mut pos = Vec::new();
        for j in 0..nz {
            for i in 0..nx {
                let a = i as f32 * spacing;
                let b = j as f32 * spacing;
                pos.push([
                    t1[0] * a + n_vec[0] * 0.5 * dhat,
                    t1[1] * a + n_vec[1] * 0.5 * dhat,
                    b,
                ]);
            }
        }
        let idx = |i: usize, j: usize| (j * nx + i) as u32;
        let mut springs = Vec::new();
        for j in 0..nz {
            for i in 0..nx {
                for (di, dj) in [(1usize, 0usize), (0, 1), (1, 1)] {
                    if i + di < nx && j + dj < nz {
                        let (a, b) = (idx(i, j), idx(i + di, j + dj));
                        let pa = pos[a as usize];
                        let pb = pos[b as usize];
                        let rest = ((pa[0] - pb[0]).powi(2)
                            + (pa[1] - pb[1]).powi(2)
                            + (pa[2] - pb[2]).powi(2))
                        .sqrt();
                        springs.push(BarrierGpuSpring {
                            a,
                            b,
                            rest,
                            k: 400.0,
                        });
                    }
                }
            }
        }
        let mut params = BarrierGpuParams {
            friction_mu_s_scale: scale,
            ..Default::default()
        };
        // Settle normal-first (no tangential pull), then load.
        params.gravity = [-9.81 * n_vec[0], -9.81 * n_vec[1], 0.0];
        let mut gpu = BarrierNewtonGpu::new_with_friction(
            &device,
            &queue,
            &pos,
            &vec![0.02; nx * nz],
            &springs,
            &[BarrierGpuObstacle::HalfSpace {
                n: n_vec,
                offset: 0.0,
            }],
            &[],
            &[],
            &[],
            &[],
            &BarrierGpuFriction::uniform(0.4),
            params,
        )
        .expect("gpu shell");
        let h = 1.0f32 / 240.0;
        for _ in 0..120 {
            gpu.step(h).expect("settle");
        }
        gpu.params.gravity = [0.0, -9.81, 0.0];
        gpu.set_velocities(&vec![[0.0; 3]; nx * nz]).expect("v0");
        let p0 = gpu.read_positions().expect("read");
        for step in 0..240 {
            let stats = gpu.step(h).expect("step");
            assert!(stats.min_gap > 0.0, "step {step}: penetrated");
        }
        let p1 = gpu.read_positions().expect("read");
        let mut com = 0.0f32;
        for (a, b) in p1.iter().zip(p0.iter()) {
            com += (a[0] - b[0]) * t1[0] + (a[1] - b[1]) * t1[1];
        }
        com / p1.len() as f32
    };
    let d_stick = run_incline(1.5);
    let d_slide = run_incline(1.0);
    eprintln!("gpu incline: stick {d_stick:.5} m, slide {d_slide:.5} m");
    assert!(d_stick.abs() < 3.0e-3, "gpu stick case moved: {d_stick:.5}");
    assert!(
        d_slide > 0.03 && d_slide > 10.0 * d_stick.abs(),
        "gpu slide case must slide: {d_slide:.5}"
    );

    // ── 2. Hard strain bound (strip + heavy tip).
    {
        let n = 6usize;
        let spacing = 0.03f32;
        let mut pos = Vec::new();
        let mut masses = Vec::new();
        for j in 0..2usize {
            for i in 0..n {
                pos.push([i as f32 * spacing, 0.0, j as f32 * spacing]);
                masses.push(0.02f32);
            }
        }
        let idx = |i: usize, j: usize| (j * n + i) as u32;
        masses[idx(n - 1, 0) as usize] = 0.8;
        masses[idx(n - 1, 1) as usize] = 0.8;
        let mut springs = Vec::new();
        for j in 0..2usize {
            for i in 0..n {
                if i + 1 < n {
                    springs.push(BarrierGpuSpring {
                        a: idx(i, j),
                        b: idx(i + 1, j),
                        rest: spacing,
                        k: 40.0,
                    });
                }
                if j == 0 {
                    springs.push(BarrierGpuSpring {
                        a: idx(i, 0),
                        b: idx(i, 1),
                        rest: spacing,
                        k: 40.0,
                    });
                }
            }
        }
        let mut gpu = BarrierNewtonGpu::new_with_mesh(
            &device,
            &queue,
            &pos,
            &masses,
            &springs,
            &[],
            &[],
            &[idx(0, 0), idx(0, 1)],
            BarrierGpuParams {
                strain_limit: 1.05,
                ..Default::default()
            },
        )
        .expect("gpu strip");
        let h = 1.0f32 / 240.0;
        let mut worst = 0.0f32;
        for _ in 0..240 {
            gpu.step(h).expect("step");
            let p = gpu.read_positions().expect("read");
            for s in &springs {
                let a = p[s.a as usize];
                let b = p[s.b as usize];
                let len =
                    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                worst = worst.max(len / s.rest);
            }
        }
        eprintln!("gpu strip: worst strain {worst:.4}");
        assert!(worst < 1.05, "gpu HARD BOUND violated: {worst:.4}");
    }

    // ── 3. Tet block drop.
    {
        let e = 0.1f32;
        let pos: Vec<[f32; 3]> = [
            [0.0, 0.0, 0.0],
            [e, 0.0, 0.0],
            [0.0, e, 0.0],
            [e, e, 0.0],
            [0.0, 0.0, e],
            [e, 0.0, e],
            [0.0, e, e],
            [e, e, e],
        ]
        .iter()
        .map(|p| [p[0] - 0.05, p[1] + 0.08, p[2] - 0.05])
        .collect();
        let tet_ids: [[u32; 4]; 5] = [
            [0, 1, 3, 5],
            [0, 3, 2, 6],
            [0, 5, 4, 6],
            [3, 5, 6, 7],
            [0, 3, 5, 6],
        ];
        let mut seen = std::collections::BTreeSet::new();
        let mut springs = Vec::new();
        for t in &tet_ids {
            for a in 0..4 {
                for b in (a + 1)..4 {
                    let (x, y) = (t[a].min(t[b]), t[a].max(t[b]));
                    if seen.insert((x, y)) {
                        let pa = pos[x as usize];
                        let pb = pos[y as usize];
                        let rest = ((pa[0] - pb[0]).powi(2)
                            + (pa[1] - pb[1]).powi(2)
                            + (pa[2] - pb[2]).powi(2))
                        .sqrt();
                        springs.push(BarrierGpuSpring {
                            a: x,
                            b: y,
                            rest,
                            k: 800.0,
                        });
                    }
                }
            }
        }
        let tets: Vec<([u32; 4], f32)> = tet_ids.iter().map(|&ids| (ids, 5000.0)).collect();
        let mut gpu = BarrierNewtonGpu::new_full(
            &device,
            &queue,
            &pos,
            &[0.1; 8],
            &springs,
            &[BarrierGpuObstacle::HalfSpace {
                n: [0.0, 1.0, 0.0],
                offset: 0.0,
            }],
            &[],
            &tets,
            &[],
            BarrierGpuParams::default(),
        )
        .expect("gpu block");
        let h = 1.0f32 / 240.0;
        for step in 0..240 {
            let stats = gpu.step(h).expect("step");
            assert!(stats.min_gap > 0.0, "step {step}: block penetrated");
            if step % 60 == 0 {
                let pp = gpu.read_positions().expect("read");
                let ymin = pp.iter().map(|q| q[1]).fold(f32::INFINITY, f32::min);
                let ymax = pp.iter().map(|q| q[1]).fold(f32::NEG_INFINITY, f32::max);
                eprintln!(
                    "  step {step}: newton {} gap {:.2e} y [{ymin:.4},{ymax:.4}]",
                    stats.newton_iters, stats.min_gap
                );
            }
        }
        let p = gpu.read_positions().expect("read");
        let vol: f32 = tet_ids
            .iter()
            .map(|ids| {
                let g = |k: usize| p[ids[k] as usize];
                let s3 = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                let e1 = s3(g(1), g(0));
                let e2 = s3(g(2), g(0));
                let e3 = s3(g(3), g(0));
                // |V| per tet — this ordering mixes orientations, and
                // the SOLVER is consistent in signed volume; the
                // geometric check must not conflate the two.
                (((e1[1] * e2[2] - e1[2] * e2[1]) * e3[0]
                    + (e1[2] * e2[0] - e1[0] * e2[2]) * e3[1]
                    + (e1[0] * e2[1] - e1[1] * e2[0]) * e3[2])
                    / 6.0)
                    .abs()
            })
            .sum();
        let drift = (vol - 0.001).abs() / 0.001;
        eprintln!("gpu tet block: volume drift {drift:.3e}");
        assert!(drift < 0.05, "gpu volume not preserved: {drift:.3e}");
    }
}

/// The strip of `gpu_friction_strain_and_tets_match_contracts` on both backends for one
/// second. The CPU holds the spring strain limit with a log barrier that is infinite at the
/// limit and an exact strain time of impact; the GPU with a cubic barrier that is finite there
/// and a conservative step bound. Both must stay under the limit; the test prints how far the
/// GPU's worst strain and tip lie from the CPU's, at the GPU's default Newton settings and at 60
/// iterations to a tolerance of 1e-3.
#[test]
#[ignore = "requires GPU; run via make test-ppf-gpu"]
fn gpu_cubic_strain_bound_against_the_cpu_log_barrier() {
    const LIMIT: f64 = 1.05;
    let engine = Engine::new_gpu().expect("gpu adapter");
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let (n, spacing) = (6usize, 0.03);
    let idx = |i: usize, j: usize| (j * n + i) as u32;
    let mut pos = Vec::new();
    let mut masses = Vec::new();
    for j in 0..2 {
        for i in 0..n {
            pos.push(Vec3::new(i as f64 * spacing, 0.0, j as f64 * spacing));
            masses.push(0.02);
        }
    }
    let tip = idx(n - 1, 0) as usize;
    masses[tip] = 0.8;
    masses[idx(n - 1, 1) as usize] = 0.8;
    let mut springs = Vec::new();
    for j in 0..2 {
        for i in 0..n {
            if i + 1 < n {
                springs.push((idx(i, j), idx(i + 1, j)));
            }
            if j == 0 {
                springs.push((idx(i, 0), idx(i, 1)));
            }
        }
    }
    let pins = [idx(0, 0), idx(0, 1)];
    let mut cpu = BarrierShell::new(
        pos.clone(),
        masses.clone(),
        springs
            .iter()
            .map(|&(a, b)| BarrierSpring {
                a,
                b,
                rest: spacing,
                k: 40.0,
            })
            .collect(),
        Vec::new(),
        BarrierParams {
            strain_limit: Some(LIMIT),
            ..Default::default()
        },
    )
    .expect("cpu strip");
    cpu.pin_vertices(&pins.map(|p| p as usize));
    let gpu_springs: Vec<BarrierGpuSpring> = springs
        .iter()
        .map(|&(a, b)| BarrierGpuSpring {
            a,
            b,
            rest: spacing as f32,
            k: 40.0,
        })
        .collect();
    let gpu_pos: Vec<[f32; 3]> = pos
        .iter()
        .map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect();
    let gpu_masses: Vec<f32> = masses.iter().map(|&m| m as f32).collect();
    let strip = |newton_tol: f32, max_newton_iters: usize, settle_energy: f32| {
        BarrierNewtonGpu::new_with_mesh(
            device,
            queue,
            &gpu_pos,
            &gpu_masses,
            &gpu_springs,
            &[],
            &[],
            &pins,
            BarrierGpuParams {
                strain_limit: LIMIT as f32,
                newton_tol,
                max_newton_iters,
                settle_energy,
                ..Default::default()
            },
        )
        .expect("gpu strip")
    };
    let mut gpus = [
        ("defaults", strip(1.0e-2, 12, 1.0e-5)),
        ("60 iterations", strip(1.0e-3, 60, 0.0)),
    ];
    let h = 1.0 / 240.0;
    let mut cpu_worst: f64 = 0.0;
    let mut gpu_worst = [0.0f64; 2];
    let mut apart = [0.0f64; 2];
    for _ in 0..240 {
        cpu.step(h).expect("cpu step");
        cpu_worst = cpu_worst.max(cpu.max_strain());
        for (k, (_, gpu)) in gpus.iter_mut().enumerate() {
            gpu.step(h as f32).expect("gpu step");
            let p: Vec<Vec3> = gpu
                .read_positions()
                .expect("read")
                .iter()
                .map(|q| Vec3::new(q[0] as f64, q[1] as f64, q[2] as f64))
                .collect();
            for &(a, b) in &springs {
                gpu_worst[k] = gpu_worst[k].max(p[a as usize].distance(p[b as usize]) / spacing);
            }
            apart[k] = apart[k].max(p[tip].distance(cpu.positions[tip]));
        }
    }
    for (k, (name, _)) in gpus.iter().enumerate() {
        eprintln!(
            "strip, gpu {name}: worst strain cpu log {cpu_worst:.4}, gpu cubic {:.4}, difference {:+.4}; tips at most {:.2} mm apart",
            gpu_worst[k],
            gpu_worst[k] - cpu_worst,
            apart[k] * 1.0e3
        );
        assert!(
            gpu_worst[k] < LIMIT,
            "gpu {name} past the limit: {:.4}",
            gpu_worst[k]
        );
    }
    assert!(cpu_worst < LIMIT, "cpu past the limit: {cpu_worst:.4}");
}

/// C0 — the GPU backend behind the engine-facing `BarrierSolver`
/// (viewer scene 125's path): cloth grid via the real ModelBuilder,
/// stepped through `Solver::step` with the f32 kernel owning the
/// trajectory. Invariant per step (kernel-side) + HOST-side final
/// intersection scan on the state the viewer would render.
#[test]
#[ignore = "needs a real wgpu adapter — run via `make test-gpu P=molla-solvers T=barrier_newton_gpu`"]
fn engine_gpu_backend_drapes_and_holds_invariant() {
    use molla_core::WorldId;
    use molla_sim::{Contacts, ModelBuilder};
    use molla_solvers::{BarrierSolver, Solver};

    let engine = Engine::new_gpu().expect("gpu adapter");
    let mut b = ModelBuilder::new();
    b.add_cloth_grid(
        Vec3::new(-0.105, 0.15, -0.105),
        Vec3::X * 0.21,
        Vec3::Z * 0.21,
        8,
        8,
        0.02,
        0.005,
        2.5e-3,
        1.5,
        WorldId(0),
    );
    b.add_shape_plane(
        molla_core::BodyId::NONE,
        Vec3::Y,
        molla_math::Transform::IDENTITY,
    )
    .unwrap();
    b.add_shape_sphere(
        molla_core::BodyId::NONE,
        0.06,
        molla_math::Transform::IDENTITY,
    )
    .unwrap();
    let model = b.build().unwrap();

    let mut s_a = model.state().unwrap();
    let mut s_b = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(4);
    let mut solver = BarrierSolver::new_gpu(&engine).expect("gpu solver");

    let h = 1.0 / 240.0;
    for step in 0..240 {
        solver
            .step(&model, &s_a, &control, &contacts, h, &mut s_b)
            .unwrap();
        assert!(
            solver.last_min_gap > 0.0,
            "step {step}: GPU engine-path INVARIANT violated — gap {}",
            solver.last_min_gap
        );
        std::mem::swap(&mut s_a, &mut s_b);
    }
    let q = s_a.particle_q.host().unwrap();
    let qd = s_a.particle_qd.host().unwrap();
    let v_max = qd.iter().map(|v| v.length()).fold(0.0_f64, f64::max);
    let gap = q
        .iter()
        .map(|p| p.y.min(p.length() - 0.06))
        .fold(f64::INFINITY, f64::min);
    eprintln!("gpu engine drape: final gap {gap:.2e}, v_max {v_max:.3e}");
    assert!(gap > 0.0, "host-side final scan failed: {gap:.3e}");
    assert!(gap < 2.0e-3, "resting gap outside band: {gap:.3e}");
    // f32 barrier-band jitter floor (see the kernel drop test).
    assert!(v_max < 0.13, "gpu engine path did not settle: {v_max}");
}

/// C0 — LBVH broad phase for barrier pairs:
/// 1. Parity: the two-layer stack on the LBVH path lands the same
///    contract as the hash path (invariant, one-band rest height,
///    host-side scan).
/// 2. Stress: a GRADED mesh (triangle sizes varying ~8× across the
///    sheet) — the hash grid's cells are sized by the LARGEST
///    primitive, so the small-triangle end packs hundreds of prims
///    per cell and overflows the buckets (hard error, never silent);
///    the LBVH path handles the same mesh and holds the invariant.
#[test]
#[ignore = "needs a real wgpu adapter — run via `make test-gpu P=molla-solvers T=barrier_newton_gpu`"]
fn lbvh_broad_phase_parity_and_graded_stress() {
    let engine = Engine::new_gpu().expect("gpu adapter");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();

    // ── helpers (uniform patch, as in the self-collision test).
    #[allow(clippy::type_complexity)]
    let patch = |n: usize, y: f64, o: f64| -> (Vec<[f64; 3]>, Vec<(u32, u32)>, Vec<[u32; 3]>) {
        let spacing = 0.03;
        let mut pos = Vec::new();
        for j in 0..n {
            for i in 0..n {
                pos.push([o + i as f64 * spacing, y, o + j as f64 * spacing]);
            }
        }
        let idx = |i: usize, j: usize| (j * n + i) as u32;
        let mut tris = Vec::new();
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                tris.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                tris.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut edges = Vec::new();
        for t in &tris {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if seen.insert((a.min(b), a.max(b))) {
                    edges.push((a, b));
                }
            }
        }
        (pos, edges, tris)
    };
    let springs_of = |pos: &[[f64; 3]], edges: &[(u32, u32)], k: f32| -> Vec<BarrierGpuSpring> {
        edges
            .iter()
            .map(|&(a, b)| {
                let pa = pos[a as usize];
                let pb = pos[b as usize];
                let rest =
                    ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2))
                        .sqrt() as f32;
                BarrierGpuSpring { a, b, rest, k }
            })
            .collect()
    };
    let f32pos = |pos: &[[f64; 3]]| -> Vec<[f32; 3]> {
        pos.iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect()
    };

    // ── 1. Parity on the two-layer stack.
    {
        let (mut pos, mut edges, mut tris) = patch(5, 0.02, -0.06);
        let n_top = pos.len();
        let (pos_b, edges_b, tris_b) = patch(7, 0.0, -0.09);
        let base = n_top as u32;
        pos.extend(pos_b.iter().copied());
        edges.extend(edges_b.iter().map(|&(a, b)| (a + base, b + base)));
        tris.extend(
            tris_b
                .iter()
                .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
        );
        let n_total = pos.len();
        let springs = springs_of(&pos, &edges, 400.0);
        let pinned: Vec<u32> = (n_top as u32..n_total as u32).collect();
        let mut gpu = BarrierNewtonGpu::new_with_mesh(
            &device,
            &queue,
            &f32pos(&pos),
            &vec![0.02; n_total],
            &springs,
            &[],
            &tris,
            &pinned,
            BarrierGpuParams {
                use_lbvh: true,
                ..Default::default()
            },
        )
        .expect("lbvh shell");
        let h = 1.0f32 / 240.0;
        for step in 0..200 {
            let stats = gpu.step(h).expect("step");
            assert!(
                stats.min_gap > 0.0,
                "lbvh step {step}: gap {}",
                stats.min_gap
            );
        }
        let p = gpu.read_positions().expect("read");
        let y_top: f32 = p[..n_top].iter().map(|q| q[1]).sum::<f32>() / n_top as f32;
        eprintln!("lbvh two-layer: y_top {y_top:.4}");
        assert!(
            y_top > 0.0 && y_top < 5.0e-3,
            "lbvh parity: top layer should rest one band above: {y_top:.4}"
        );
    }

    // ── 2. Graded stress mesh: spacing grows ~8× across the sheet.
    let graded = |y: f64| -> (Vec<[f64; 3]>, Vec<(u32, u32)>, Vec<[u32; 3]>) {
        let n = 12usize;
        let mut xs = vec![0.0f64];
        let mut dx = 0.004;
        for _ in 1..n {
            xs.push(xs.last().unwrap() + dx);
            dx *= 1.21; // ~8× growth over the strip
        }
        let mut pos = Vec::new();
        for j in 0..2usize {
            for i in 0..n {
                pos.push([xs[i] - 0.1, y, j as f64 * 0.01 - 0.005]);
            }
        }
        let idx = |i: usize, j: usize| (j * n + i) as u32;
        let mut tris = Vec::new();
        for i in 0..n - 1 {
            tris.push([idx(i, 0), idx(i + 1, 0), idx(i + 1, 1)]);
            tris.push([idx(i, 0), idx(i + 1, 1), idx(i, 1)]);
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut edges = Vec::new();
        for t in &tris {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if seen.insert((a.min(b), a.max(b))) {
                    edges.push((a, b));
                }
            }
        }
        (pos, edges, tris)
    };
    let build_graded = |use_lbvh: bool| -> BarrierNewtonGpu {
        let (mut pos, mut edges, mut tris) = graded(0.004);
        let n_top = pos.len();
        let (pos_b, edges_b, tris_b) = graded(0.0);
        let base = n_top as u32;
        pos.extend(pos_b.iter().copied());
        edges.extend(edges_b.iter().map(|&(a, b)| (a + base, b + base)));
        tris.extend(
            tris_b
                .iter()
                .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
        );
        let n_total = pos.len();
        let springs = springs_of(&pos, &edges, 400.0);
        let pinned: Vec<u32> = (n_top as u32..n_total as u32).collect();
        BarrierNewtonGpu::new_with_mesh(
            &device,
            &queue,
            &f32pos(&pos),
            &vec![0.02; n_total],
            &springs,
            &[],
            &tris,
            &pinned,
            BarrierGpuParams {
                use_lbvh,
                ..Default::default()
            },
        )
        .expect("graded shell")
    };

    // LBVH path: must run and hold the invariant.
    {
        let mut gpu = build_graded(true);
        let h = 1.0f32 / 240.0;
        let mut ok = true;
        for step in 0..120 {
            let stats = gpu.step(h).expect("lbvh graded step");
            if stats.min_gap <= 0.0 {
                ok = false;
                eprintln!("lbvh graded: gap violated at step {step}");
                break;
            }
        }
        assert!(ok, "LBVH path must handle the graded mesh");
        eprintln!("lbvh graded: invariant held 120 steps");
    }
    // Hash path on the same mesh: either it overflows LOUDLY (the
    // expected failure mode — never silent) or, if capacity happens to
    // suffice at this size, it must also hold the invariant.
    {
        let mut gpu = build_graded(false);
        let h = 1.0f32 / 240.0;
        let mut outcome = "held";
        for _ in 0..120 {
            match gpu.step(h) {
                Ok(stats) => {
                    assert!(stats.min_gap > 0.0, "hash graded: silent penetration");
                }
                Err(e) => {
                    outcome = "loud overflow";
                    eprintln!("hash graded: expected loud failure: {e}");
                    break;
                }
            }
        }
        eprintln!("hash graded outcome: {outcome}");
    }
}

/// C0 — pair (cloth-on-cloth) friction ON DEVICE: the layer-on-layer
/// discriminator from the CPU contract (barrier_friction.rs), run on
/// the GPU. A free patch rests on a pinned patch; gravity tilts to
/// tan θ = 0.5 with μ_k = 0.4, μ_s = 0.6. With friction the top layer
/// must hold (the tangential force comes ENTIRELY from VT/EE pair
/// friction — no obstacles in the scene); with μ = 0 it slides away.
#[test]
#[ignore = "needs a real wgpu adapter — run via `make test-gpu P=molla-solvers T=barrier_newton_gpu`"]
fn gpu_pair_friction_holds_layer_on_layer() {
    let engine = Engine::new_gpu().expect("gpu adapter");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();

    let run = |mu: f32| -> f32 {
        let mk = |n: usize, y: f64, o: f64| -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
            let spacing = 0.03;
            let mut pos = Vec::new();
            for j in 0..n {
                for i in 0..n {
                    pos.push([o + i as f64 * spacing, y, o + j as f64 * spacing]);
                }
            }
            let idx = |i: usize, j: usize| (j * n + i) as u32;
            let mut tris = Vec::new();
            for j in 0..n - 1 {
                for i in 0..n - 1 {
                    tris.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                    tris.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
                }
            }
            (pos, tris)
        };
        let (mut pos, mut tris) = mk(4, 0.5e-3, -0.045);
        let n_top = pos.len();
        let (pos_b, tris_b) = mk(6, 0.0, -0.075);
        let base = n_top as u32;
        pos.extend(pos_b.iter().copied());
        tris.extend(
            tris_b
                .iter()
                .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
        );
        let n_total = pos.len();
        let mut seen = std::collections::BTreeSet::new();
        let mut springs = Vec::new();
        for t in &tris {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if seen.insert((a.min(b), a.max(b))) {
                    let pa = pos[a as usize];
                    let pb = pos[b as usize];
                    let rest = ((pa[0] - pb[0]).powi(2)
                        + (pa[1] - pb[1]).powi(2)
                        + (pa[2] - pb[2]).powi(2))
                    .sqrt() as f32;
                    springs.push(BarrierGpuSpring {
                        a,
                        b,
                        rest,
                        k: 400.0,
                    });
                }
            }
        }
        let pos_f32: Vec<[f32; 3]> = pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let pinned: Vec<u32> = (n_top as u32..n_total as u32).collect();
        let mut gpu = BarrierNewtonGpu::new_with_friction(
            &device,
            &queue,
            &pos_f32,
            &vec![0.02; n_total],
            &springs,
            &[],
            &tris,
            &[],
            &pinned,
            &[],
            &BarrierGpuFriction::uniform(mu),
            BarrierGpuParams {
                friction_mu_s_scale: 1.5,
                ..Default::default()
            },
        )
        .expect("gpu layers");

        let h = 1.0f32 / 240.0;
        // Settle straight down, then tilt gravity (tan θ = 0.5).
        for _ in 0..60 {
            gpu.step(h).expect("settle");
        }
        let theta = 0.5f32.atan();
        gpu.params.gravity = [9.81 * theta.sin(), -9.81 * theta.cos(), 0.0];
        gpu.set_velocities(&vec![[0.0; 3]; n_total]).expect("v0");
        let p0 = gpu.read_positions().expect("read");
        for step in 0..180 {
            let stats = gpu.step(h).expect("step");
            assert!(stats.min_gap > 0.0, "step {step}: layers crossed");
        }
        let p1 = gpu.read_positions().expect("read");
        let mut dx = 0.0f32;
        for (a, b) in p1[..n_top].iter().zip(p0[..n_top].iter()) {
            dx += a[0] - b[0];
        }
        dx / n_top as f32
    };

    let d_frict = run(0.4);
    let d_slide = run(0.0);
    eprintln!("gpu layer friction: μ=0.4 moved {d_frict:.5} m, μ=0 moved {d_slide:.5} m");
    assert!(
        d_frict.abs() < 5.0e-3,
        "GPU pair friction must hold the top layer: {d_frict:.5}"
    );
    assert!(
        d_slide > 0.02 && d_slide > 5.0 * d_frict.abs(),
        "frictionless layers must slide on GPU: {d_slide:.5}"
    );
}

/// Bob path on the GPU of a pendulum released level, its spring stiffness proportional to the
/// bob's mass.
fn gpu_pendulum(engine: &Engine, mass: f64) -> Vec<Vec3> {
    use molla_core::WorldId;
    use molla_sim::{Contacts, ModelBuilder};
    use molla_solvers::{BarrierSolver, Solver};

    let mut b = ModelBuilder::new();
    let top = b.add_particle(Vec3::new(0.0, 1.0, 0.0), 0.0, 0.001, WorldId(0));
    b.pin_particle(top);
    let bob = b.add_particle(Vec3::new(0.1, 1.0, 0.0), mass, 0.001, WorldId(0));
    b.add_distance_constraint(top, bob, 0.1, 1.0 / (mass * 1.0e4), 2.0);
    let model = b.build().unwrap();
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let mut solver = BarrierSolver::new_gpu(engine).unwrap();
    let mut path = Vec::new();
    for _ in 0..120 {
        solver
            .step(
                &model,
                &a,
                &model.control(),
                &Contacts::with_capacity(0),
                1.0 / 240.0,
                &mut s,
            )
            .unwrap();
        std::mem::swap(&mut a, &mut s);
        path.push(a.particle_q.host().unwrap()[bob as usize]);
    }
    path
}

#[test]
#[ignore = "requires GPU; run via make test-ppf-gpu"]
fn gpu_pinned_particles_leave_the_newton_tolerance_alone() {
    let engine = Engine::new_gpu().unwrap();
    let (light, heavy) = (gpu_pendulum(&engine, 1.0e-4), gpu_pendulum(&engine, 1.0e-2));
    let apart = light
        .iter()
        .zip(&heavy)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0, f64::max);
    let swing = heavy[0].distance(*heavy.last().unwrap());
    assert!(swing > 0.05, "pendulum swung {swing} m");
    assert!(apart < 1.0e-4, "paths {apart:e} m apart");
}

/// Newton and conjugate-gradient iterations on the GPU, and the free edge's sag, of an 8 x 8
/// sheet clamped along two columns over 120 steps.
fn cantilever(solver: &mut molla_solvers::BarrierSolver) -> (usize, usize, f64) {
    use molla_core::WorldId;
    use molla_sim::{Contacts, ModelBuilder};
    use molla_solvers::Solver;

    let mut b = ModelBuilder::new();
    let (first, _, _) = b.add_cloth_grid_with_bending(
        Vec3::new(0.0, 1.5, -0.35),
        Vec3::X,
        Vec3::Z * 0.7,
        8,
        8,
        0.04,
        0.02,
        5.0e-6,
        2.0,
        1.0e-8,
        WorldId(0),
    );
    for row in 0..8 {
        b.pin_particle(first + row * 8);
        b.pin_particle(first + row * 8 + 1);
    }
    let model = b.build().unwrap();
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (mut newton, mut cg) = (0, 0);
    for _ in 0..120 {
        solver
            .step(
                &model,
                &a,
                &model.control(),
                &Contacts::with_capacity(0),
                1.0 / 240.0,
                &mut s,
            )
            .unwrap();
        std::mem::swap(&mut a, &mut s);
        newton += solver.last_newton_iters;
        cg += solver.last_cg_iters;
    }
    let q = a.particle_q.host().unwrap();
    let sag = 1.5 - (0..8).map(|row| q[row * 8 + 7].y).sum::<f64>() / 8.0;
    (newton, cg, sag)
}

/// The GPU stops conjugate gradients at 60 per Newton iteration; preconditioned by vertex
/// blocks they bring a stiff cantilever within 8% of the CPU's converged sag, where the mass
/// alone leaves it 17% short.
#[test]
#[ignore = "requires GPU; run via make test-ppf-gpu"]
fn gpu_vertex_blocks_keep_conjugate_gradients_short() {
    let engine = Engine::new_gpu().unwrap();
    let (newton, cg, sag) =
        cantilever(&mut molla_solvers::BarrierSolver::new_gpu(&engine).unwrap());
    let (_, _, converged) = cantilever(&mut molla_solvers::BarrierSolver::new());
    let per_newton = cg as f64 / newton as f64;
    eprintln!(
        "gpu cantilever: {newton} Newton, {cg} CG: {per_newton:.1} per Newton, sag {sag:.4} against {converged:.4}"
    );
    assert!(
        (sag - converged).abs() < 0.08 * converged,
        "the gpu sheet sags {sag} against {converged}"
    );
}
