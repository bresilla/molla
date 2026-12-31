use super::*;
use molla_compute::Engine;

const EPSILON: f64 = f32::EPSILON as f64;
/// Interactive tolerance of the runtime friction stage.
const TOLERANCE: f32 = 2e-3;
/// Island width over [`POLISH_SLOTS`]: the same problem padded with zero-cap disks keeps
/// its PGS iterate, the reference for bit-identical results.
const PADDED: usize = POLISH_SLOTS as usize + 2;
/// Iteration limit of the runtime friction stage.
const ITERATIONS: u32 = 128;

fn buffer(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::Buffer {
    let buffer = storage(device, "polish test input", bytes.len().max(4) as u64);
    molla_core::gpu_write_buffer!(queue, &buffer, 0, bytes);
    buffer
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, source: &wgpu::Buffer) -> Vec<u8> {
    let staging = molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some("polish test readback"),
            size: source.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = molla_core::gpu_readback!(staging.slice(..)).to_vec();
    staging.unmap();
    bytes
}

/// One pure-disk island of `width` slots holding `gram` and `free` over its first disks
/// and zero-cap disks after them, `caps` static and dynamic, stopping after `iterations`;
/// returns status, disk solutions and polish counts.
fn solve(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: usize,
    gram: &[f32],
    free: &[f32],
    caps: &[[f32; 2]],
    iterations: u32,
) -> (u32, Vec<CoulombDiskSolution>, FrictionPolishCounts) {
    let n = free.len();
    let stride = 2 * width;
    let mut grams = vec![0_f32; stride * stride];
    let mut velocity = vec![0_f32; stride];
    for r in 0..n {
        grams[r * stride..r * stride + n].copy_from_slice(&gram[r * n..r * n + n]);
    }
    velocity[..n].copy_from_slice(free);
    let mut data = vec![CoulombDiskInput::default(); width];
    for (c, &[cap, sliding]) in caps.iter().enumerate() {
        data[c].static_cap = cap;
        data[c].dynamic_cap = sliding;
    }
    let config = CoulombDiskConfig {
        island_capacity: 1,
        contacts_per_island: width as u32,
        max_iterations: iterations,
        velocity_tolerance: TOLERANCE,
    };
    let status = buffer(device, queue, &[0; 4]);
    let solver = ResidentCoulombDisks::new(
        device,
        &buffer(device, queue, bytemuck::cast_slice(&grams)),
        &buffer(device, queue, bytemuck::cast_slice(&velocity)),
        &buffer(device, queue, bytemuck::cast_slice(&data)),
        &buffer(device, queue, bytemuck::bytes_of(&(width as u32))),
        &buffer(device, queue, bytemuck::bytes_of(&1_u32)),
        &status,
        config,
    )
    .unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    solver.encode(&mut encoder);
    queue.submit([encoder.finish()]);
    let rows = read(device, queue, solver.solution_buffer())[..width * 32]
        .chunks_exact(32)
        .map(bytemuck::pod_read_unaligned)
        .collect();
    let counts: [u32; 5] =
        bytemuck::pod_read_unaligned(&read(device, queue, solver.polish_count_buffer()));
    let status: u32 = bytemuck::pod_read_unaligned(&read(device, queue, &status));
    (status, rows, counts.into())
}

/// Solves of the same disks at their own width and padded past [`POLISH_SLOTS`].
fn twin(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    gram: &[f32],
    free: &[f32],
    caps: &[f32],
) -> [(u32, Vec<CoulombDiskSolution>, FrictionPolishCounts); 2] {
    let caps: Vec<_> = caps.iter().map(|&cap| [cap; 2]).collect();
    [caps.len(), PADDED].map(|width| solve(device, queue, width, gram, free, &caps, ITERATIONS))
}

fn bits(rows: &[CoulombDiskSolution], disks: usize) -> Vec<[u32; 2]> {
    rows[..disks]
        .iter()
        .map(|r| r.impulse.map(f32::to_bits))
        .collect()
}

fn counts(accepted: u32, rejected: u32, exact: u32, oversized: u32) -> FrictionPolishCounts {
    FrictionPolishCounts {
        accepted,
        rejected,
        exact,
        oversized,
        held_open: 0,
    }
}

#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn polish_keeps_exact_single_pad_and_unique_island_iterates_bit_for_bit() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    // One pad whose stick step lands exactly on (0.5, -0.25).
    let single = twin(device, queue, &[2.0, 0.0, 0.0, 2.0], &[-1.0, 0.5], &[10.0]);
    assert_eq!(
        bits(&single[0].1, 1),
        vec![[0.5_f32.to_bits(), (-0.25_f32).to_bits()]]
    );
    // Two uncoupled pads: one PGS sweep meets the solve to rounding.
    let unique = twin(
        device,
        queue,
        &[
            2.0, 0.5, 0.0, 0.0, 0.5, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 4.0,
        ],
        &[-1.0, 0.3, 0.7, -0.2],
        &[10.0, 10.0],
    );
    for (name, [own, padded], disks) in [("single", single, 1), ("unique", unique, 2)] {
        assert_eq!((own.0, padded.0), (0, 0), "{name}");
        assert_eq!(own.2, counts(0, 0, 1, 0), "{name}");
        assert_eq!(padded.2, counts(0, 0, 0, 1), "{name}");
        assert_eq!(bits(&own.1, disks), bits(&padded.1, disks), "{name}");
    }
}

#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn polish_rejected_outside_the_cone_keeps_the_iterate_bit_for_bit() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    // Coupled x lanes: the PGS creeps up to the first pad's cap and stops inside it at a
    // slip under the tolerance, while the exact stick impulse lies past the cap.
    let (c, a, b, cap) = (-0.9_f32, 0.1_f32, 1.0_f32, 5.26_f32);
    let gram = [
        1.0, 0.0, c, 0.0, 0.0, 1.0, 0.0, 0.0, c, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let free = [-a, 0.0, -b, 0.0];
    let exact = (f64::from(a) - f64::from(c) * f64::from(b)) / (1.0 - f64::from(c).powi(2));
    assert!(exact > f64::from(cap));
    let [own, padded] = twin(device, queue, &gram, &free, &[cap, 100.0]);
    assert_eq!((own.0, padded.0), (0, 0));
    assert_eq!(own.2, counts(0, 1, 0, 0));
    assert_eq!(padded.2, counts(0, 0, 0, 1));
    assert_eq!(bits(&own.1, 2), bits(&padded.1, 2));
    let first = own.1[0];
    assert!(
        first.impulse[0] < cap && first.slip[0].abs() <= TOLERANCE,
        "{first:?}"
    );
    eprintln!(
        "rejected polish: pgs impulse {} slip {:e}, exact {exact}, cap {cap}",
        first.impulse[0], first.slip[0]
    );
}

#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn creep_under_the_tolerance_keeps_a_pad_sticking() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    // The coupled pads of the rejection case with room in the first cone: the PGS stops
    // with the first pad creeping between the capture speed and the tolerance.
    let (c, a, b) = (-0.9_f32, 0.1_f32, 1.0_f32);
    let gram = [
        1.0, 0.0, c, 0.0, 0.0, 1.0, 0.0, 0.0, c, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let free = [-a, 0.0, -b, 0.0];
    let (cap, sliding) = (5.3_f32, 2.0_f32);
    let (status, rows, polish) = solve(
        device,
        queue,
        2,
        &gram,
        &free,
        &[[cap, sliding], [100.0; 2]],
        ITERATIONS,
    );
    assert_eq!(status, 0);
    assert_eq!(polish, counts(1, 0, 0, 0));
    let (c, a, b) = (f64::from(c), f64::from(a), f64::from(b));
    let exact = [(a - c * b) / (1.0 - c * c), (b - c * a) / (1.0 - c * c)];
    let impulse = [rows[0].impulse[0], rows[1].impulse[0]].map(f64::from);
    // Half-ulp model: four rounded products of the 2x2 solve, relative to the impulse.
    let bound = 4.0 * 0.5 * EPSILON * exact[1] / (1.0 - c * c);
    let error = (impulse[0] - exact[0])
        .abs()
        .max((impulse[1] - exact[1]).abs());
    eprintln!(
        "captured pad: impulse {impulse:?}, exact {exact:?}, error {error:e} (bound {bound:e})"
    );
    assert!(error <= bound, "{error:e} > {bound:e}");
    // The slip carries the impulse error through its Gram row, plus half an ulp per term.
    let terms = a + impulse[0] + c.abs() * impulse[1];
    let creep = (1.0 + c.abs()) * bound + 3.0 * 0.5 * EPSILON * terms;
    let slip = f64::from(rows[0].slip[0]).abs();
    assert!(slip <= creep, "slip {slip:e} > {creep:e}");
}

#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn held_pad_of_lower_dynamic_friction_is_swept_below_the_capture_slip() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    // The slip of the coupled pads of the capture case falls by 0.81 a sweep; the padded width
    // keeps the exact polish away.
    let c = -0.9_f32;
    let gram = [
        1.0, 0.0, c, 0.0, 0.0, 1.0, 0.0, 0.0, c, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let free = [-0.1, 0.0, -1.0, 0.0];
    let run = |dynamic: f32, iterations: u32| {
        let caps = [[10.0, dynamic]; 2];
        let (status, rows, counts) = solve(device, queue, PADDED, &gram, &free, &caps, iterations);
        assert_eq!(status, 0);
        for row in &rows[..2] {
            assert_eq!((row.regime, row.applied_cap), (2, 10.0), "{row:?}");
        }
        (rows[0].residual, rows[0].iterations, counts.held_open)
    };
    const CAPTURE: f32 = 1e-4;
    // Equal friction ends at the tolerance, where the next step would take the slip for motion.
    let equal = run(10.0, ITERATIONS);
    assert!(equal.0 > CAPTURE && equal.0 <= TOLERANCE, "{equal:?}");
    assert_eq!(equal.2, 0);
    let held = run(2.0, ITERATIONS);
    assert!(held.0 <= 0.5 * CAPTURE && held.1 > equal.1, "{held:?}");
    assert_eq!(held.2, 0);
    // Out of sweeps between the two stops: counted, still held and no worse than before.
    let open = run(2.0, 40);
    assert!(open.0 > 0.5 * CAPTURE && open.0 <= equal.0, "{open:?}");
    assert_eq!((open.1, open.2), (40, 1));
}

#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn polish_finishes_an_island_the_iterations_left_unconverged() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    // The coupled pads of the capture case cut off after eight iterations, still slipping
    // past the tolerance but under the interactive fallback.
    let (c, a, b) = (-0.9_f32, 0.1_f32, 1.0_f32);
    let gram = [
        1.0, 0.0, c, 0.0, 0.0, 1.0, 0.0, 0.0, c, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let free = [-a, 0.0, -b, 0.0];
    let [own, padded] =
        [2, PADDED].map(|width| solve(device, queue, width, &gram, &free, &[[10.0; 2]; 2], 8));
    assert_eq!((own.0, padded.0), (0, 0));
    assert_eq!(own.2, counts(1, 0, 0, 0));
    assert_eq!(padded.2, counts(0, 0, 0, 1));
    let creep = padded.1[0].slip[0].abs();
    assert!(creep > TOLERANCE, "the iterate converged: {creep:e}");
    let (c, a, b) = (f64::from(c), f64::from(a), f64::from(b));
    let exact = [(a - c * b) / (1.0 - c * c), (b - c * a) / (1.0 - c * c)];
    let impulse = [own.1[0].impulse[0], own.1[1].impulse[0]].map(f64::from);
    // Half-ulp model: four rounded products of the 2x2 solve, relative to the impulse.
    let bound = 4.0 * 0.5 * EPSILON * exact[1] / (1.0 - c * c);
    let error = (impulse[0] - exact[0])
        .abs()
        .max((impulse[1] - exact[1]).abs());
    eprintln!(
        "unconverged island: iterate slip {creep:e}, polished {impulse:?}, exact {exact:?}, \
         error {error:e} (bound {bound:e})"
    );
    assert!(error <= bound, "{error:e} > {bound:e}");
}

#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn polish_splits_redundant_pads_by_their_gram_diagonals() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    // Two pads whose x lanes push one direction with arms 1 and 2: only a1 l1 + a2 l2 is
    // fixed, and the split minimises the impulse norm weighted by each pad's Gram diagonal.
    let arm = [1.0_f32, 2.0];
    let gram = [
        arm[0] * arm[0],
        0.0,
        arm[0] * arm[1],
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        arm[1] * arm[0],
        0.0,
        arm[1] * arm[1],
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ];
    let free = [-arm[0], 0.0, -arm[1], 0.0];
    let [own, padded] = twin(device, queue, &gram, &free, &[10.0; 2]);
    assert_eq!((own.0, padded.0), (0, 0));
    assert_eq!(own.2, counts(1, 0, 0, 0));
    let weight = arm.map(|a| 0.5 * (f64::from(a * a) + 1.0));
    let total: f64 = (0..2).map(|i| f64::from(arm[i]).powi(2) / weight[i]).sum();
    let exact: [f64; 2] = std::array::from_fn(|i| f64::from(arm[i]) / weight[i] / total);
    let impulse = [own.1[0].impulse, own.1[1].impulse].map(|v| v.map(f64::from));
    let n = free.len() as f64;
    let spread = (weight[1] / weight[0]).sqrt();
    // Gram-Schmidt keeps each basis row orthogonal to n half-ulps per sweep, two sweeps,
    // stretched by the spread of the weights.
    let bound = 2.0 * n * 0.5 * EPSILON * n * exact[0].max(exact[1]) * spread;
    let error = (0..2)
        .map(|i| (impulse[i][0] - exact[i]).abs().max(impulse[i][1].abs()))
        .fold(0.0, f64::max);
    eprintln!(
        "weighted split: impulse {impulse:?}, exact {exact:?}, error {error:e} (bound {bound:e}), \
         iterate {:?}",
        [padded.1[0].impulse, padded.1[1].impulse]
    );
    assert!(error <= bound, "{error:e} > {bound:e}");
}

/// Gram and free velocity of four pads at (±0.4, -0.4, ±0.4) under a 2 kg body of
/// inertia I/3, tangent axes x and z, moving at `v0` (linear, angular).
fn four_pads(v0: [f64; 6]) -> (Vec<f32>, Vec<f32>, Vec<[f64; 6]>) {
    let (mass, inertia) = (2.0, 1.0 / 3.0);
    let mut rows = Vec::new();
    for x in [-0.4, 0.4] {
        for z in [-0.4, 0.4] {
            let r = [x, -0.4, z];
            for axis in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] {
                let moment = [
                    r[1] * axis[2] - r[2] * axis[1],
                    r[2] * axis[0] - r[0] * axis[2],
                    r[0] * axis[1] - r[1] * axis[0],
                ];
                rows.push([axis[0], axis[1], axis[2], moment[0], moment[1], moment[2]]);
            }
        }
    }
    let weight = |k: usize| if k < 3 { 1.0 / mass } else { 1.0 / inertia };
    let gram = rows
        .iter()
        .flat_map(|a| {
            rows.iter()
                .map(|b| (0..6).map(|k| a[k] * b[k] * weight(k)).sum::<f64>() as f32)
                .collect::<Vec<_>>()
        })
        .collect();
    let free = rows
        .iter()
        .map(|a| (0..6).map(|k| a[k] * v0[k]).sum::<f64>() as f32)
        .collect();
    (gram, free, rows)
}

/// Eigenvalues and eigenvectors (columns) of a symmetric matrix by cyclic Jacobi sweeps.
fn symmetric_eigen(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix.to_vec();
    let mut v: Vec<f64> = (0..n * n)
        .map(|i| if i / n == i % n { 1.0 } else { 0.0 })
        .collect();
    for _ in 0..64 {
        for p in 0..n {
            for q in p + 1..n {
                if a[p * n + q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * a[p * n + q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn polish_splits_four_mirror_pads_by_least_force() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let (gram, free, _) = four_pads([0.01, 0.0, 0.0, 0.0, 0.0, 0.003]);
    let n = free.len();
    let [own, padded] = twin(device, queue, &gram, &free, &[100.0; 4]);
    assert_eq!((own.0, padded.0), (0, 0));
    assert_eq!(own.2, counts(1, 0, 0, 0));
    let impulse = |rows: &[CoulombDiskSolution]| -> Vec<f64> {
        rows[..4]
            .iter()
            .flat_map(|r| r.impulse.map(f64::from))
            .collect()
    };
    let (polished, iterate) = (impulse(&own.1), impulse(&padded.1));
    let g = |i: usize, j: usize| f64::from(gram[i * n + j]);
    // Half-ulp model: each fma of a slip sum rounds by at most half an ulp of its magnitude.
    let scale = (0..n)
        .map(|i| {
            f64::from(free[i]).abs() + (0..n).map(|j| (g(i, j) * polished[j]).abs()).sum::<f64>()
        })
        .fold(0.0, f64::max);
    let slip = (0..n)
        .map(|i| (f64::from(free[i]) + (0..n).map(|j| g(i, j) * polished[j]).sum::<f64>()).abs())
        .fold(0.0, f64::max);
    let floor = n as f64 * 0.5 * EPSILON * scale;
    let gram64: Vec<f64> = gram.iter().map(|&v| f64::from(v)).collect();
    let (values, vectors) = symmetric_eigen(&gram64, n);
    // Rounding G to f32 moves its eigenvalues by at most n half-ulps of its largest entry.
    let entry = gram64.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let rounding = n as f64 * 0.5 * EPSILON * entry;
    let null: Vec<usize> = (0..n).filter(|&k| values[k].abs() <= rounding).collect();
    let smallest = (0..n)
        .filter(|k| !null.contains(k))
        .map(|k| values[k])
        .fold(f64::INFINITY, f64::min);
    let null_part = |x: &[f64]| -> f64 {
        null.iter()
            .map(|&k| {
                (0..n)
                    .map(|i| vectors[i * n + k] * x[i])
                    .sum::<f64>()
                    .powi(2)
            })
            .sum::<f64>()
            .sqrt()
    };
    let magnitude = polished.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // Gram-Schmidt keeps each basis row orthogonal to n half-ulps per sweep, two sweeps.
    let orthogonal = 2.0 * n as f64 * 0.5 * EPSILON * magnitude * n as f64;
    // Mirror z -> -z swaps pads (x, -z) and (x, z): x impulses equal, z impulses opposite.
    let mirror = |x: &[f64]| -> f64 {
        [(0, 1), (2, 3)]
            .into_iter()
            .map(|(p, q)| {
                (x[2 * p] - x[2 * q])
                    .abs()
                    .max((x[2 * p + 1] + x[2 * q + 1]).abs())
            })
            .fold(0.0, f64::max)
    };
    let mirror_bound = 2.0 * floor / smallest + 2.0 * orthogonal;
    eprintln!(
        "mirror pads: slip {slip:e} (floor {floor:e}), null part {:e} (bound {orthogonal:e}), \
         mirror error {:e} against iterate {:e} (bound {mirror_bound:e}), sum z {:e}",
        null_part(&polished),
        mirror(&polished),
        mirror(&iterate),
        polished.iter().skip(1).step_by(2).sum::<f64>()
    );
    assert!(slip <= floor, "slip {slip:e} > {floor:e}");
    assert!(null_part(&polished) <= orthogonal);
    assert!(mirror(&polished) <= mirror_bound);
    assert!(
        mirror(&iterate) > mirror_bound,
        "the PGS iterate already splits evenly"
    );
}

/// Four pads sliding at their caps under a yawing slide: the PGS stops with each force up
/// to the tolerance off its slip, the polish turns every force against its slip.
#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn polish_turns_sliding_pads_against_their_slip() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let (gram, free, _) = four_pads([1.0, 0.0, 0.2, 0.0, 0.5, 0.0]);
    let n = free.len();
    let cap = 1e-3;
    let [own, padded] = twin(device, queue, &gram, &free, &[cap; 4]);
    assert_eq!((own.0, padded.0), (0, 0));
    assert_eq!(own.2, counts(1, 0, 0, 0));
    // Slip across the force, and the half-ulp floor of the slip sums it comes from.
    let across = |rows: &[CoulombDiskSolution]| -> f64 {
        rows[..4]
            .iter()
            .map(|r| {
                let (l, s) = (r.impulse.map(f64::from), r.slip.map(f64::from));
                (l[0] * s[1] - l[1] * s[0]).abs() / l[0].hypot(l[1])
            })
            .fold(0.0, f64::max)
    };
    let scale = (0..n)
        .map(|i| {
            let row = (0..n)
                .map(|j| f64::from(gram[i * n + j]).abs())
                .sum::<f64>();
            f64::from(free[i]).abs() + row * f64::from(cap)
        })
        .fold(0.0, f64::max);
    // Each of the two turns shrinks the PGS direction error, at most the tolerance, by the
    // coupling of a force to the other slips over the slowest slip.
    let slowest = own.1[..4]
        .iter()
        .map(|r| f64::from(r.slip[0]).hypot(f64::from(r.slip[1])))
        .fold(f64::INFINITY, f64::min);
    let coupling = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| f64::from(gram[i * n + j]).abs())
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
        * f64::from(cap)
        / slowest;
    let floor = n as f64 * 0.5 * EPSILON * scale + coupling.powi(2) * f64::from(TOLERANCE);
    let (polished, iterate) = (across(&own.1), across(&padded.1));
    eprintln!(
        "sliding pads: slip across the force {polished:e} (floor {floor:e}) against iterate {iterate:e}"
    );
    assert!(polished <= floor, "{polished:e} > {floor:e}");
    for row in &own.1[..4] {
        let (l, s) = (row.impulse.map(f64::from), row.slip.map(f64::from));
        assert!(l[0] * s[0] + l[1] * s[1] < 0.0);
        let magnitude = l[0].hypot(l[1]);
        assert!((magnitude - f64::from(cap)).abs() <= 2.0 * EPSILON * f64::from(cap));
    }
}

/// One pad sticks while three slide at their caps: the sticking pad's force is solved
/// against the turned sliding forces, so its slip stays at rounding.
#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn polish_solves_a_sticking_pad_against_the_turned_slides() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let (gram, free, _) = four_pads([1.0, 0.0, 0.2, 0.0, 0.5, 0.0]);
    let n = free.len();
    let caps = [100.0, 0.05, 0.05, 0.05];
    let [own, padded] = twin(device, queue, &gram, &free, &caps);
    assert_eq!((own.0, padded.0), (0, 0));
    assert_eq!(own.2, counts(1, 0, 0, 0));
    let impulse: Vec<f64> = own.1[..4]
        .iter()
        .flat_map(|r| r.impulse.map(f64::from))
        .collect();
    let g = |i: usize, j: usize| f64::from(gram[i * n + j]);
    let slip: Vec<f64> = (0..n)
        .map(|i| f64::from(free[i]) + (0..n).map(|j| g(i, j) * impulse[j]).sum::<f64>())
        .collect();
    // Half-ulp model: each fma of a slip sum rounds by at most half an ulp of its magnitude.
    let scale = (0..n)
        .map(|i| {
            f64::from(free[i]).abs() + (0..n).map(|j| (g(i, j) * impulse[j]).abs()).sum::<f64>()
        })
        .fold(0.0, f64::max);
    let floor = n as f64 * 0.5 * EPSILON * scale;
    let stuck = slip[0].hypot(slip[1]);
    let iterate =
        |rows: &[CoulombDiskSolution]| f64::from(rows[0].slip[0]).hypot(f64::from(rows[0].slip[1]));
    eprintln!(
        "sticking pad: slip {stuck:e} (floor {floor:e}), PGS iterate {:e}; sliding slips {:?}",
        iterate(&padded.1),
        (1..4)
            .map(|c| slip[2 * c].hypot(slip[2 * c + 1]))
            .collect::<Vec<_>>()
    );
    assert!(stuck <= floor, "{stuck:e} > {floor:e}");
    for c in 1..4 {
        let (l, s) = (
            [impulse[2 * c], impulse[2 * c + 1]],
            [slip[2 * c], slip[2 * c + 1]],
        );
        assert!(l[0] * s[0] + l[1] * s[1] < 0.0);
        assert!((l[0].hypot(l[1]) - caps[c] as f64).abs() <= 2.0 * EPSILON * caps[c] as f64);
    }
}

/// Four pads whose first slot is a soft contact normal: a gated solve with first caps,
/// then its repeat with other caps, against a first solve with those caps.
#[test]
#[ignore = "requires GPU; run via make test-primitives-friction-gpu"]
fn repeated_solve_matches_a_first_one_bit_for_bit() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let (mut gram, mut free, _) = four_pads([-0.6, -0.3, 0.4, 0.2, 0.5, -0.1]);
    for i in 0..8 {
        gram[8 + i] = 0.0;
        gram[8 * i + 1] = 0.0;
    }
    free[1] = 0.0;
    // The largest entry lies on the second tangent axis of a disk.
    for i in 0..8 {
        gram[24 + i] *= 1.5;
        gram[8 * i + 3] *= 1.5;
    }
    free[3] *= 1.5;
    let caps = |cap: f32| {
        let mut data = [CoulombDiskInput::default(); 4];
        for (c, disk) in data.iter_mut().enumerate().skip(1) {
            disk.static_cap = cap * c as f32;
            disk.dynamic_cap = 0.8 * disk.static_cap;
        }
        data
    };
    for iterations in [1, 2, ITERATIONS] {
        let run = |first: Option<[CoulombDiskInput; 4]>, last: [CoulombDiskInput; 4]| {
            let data = buffer(device, queue, bytemuck::cast_slice(&first.unwrap_or(last)));
            let status = buffer(device, queue, &[0; 4]);
            let skipped = buffer(device, queue, &[0; 4]);
            let solver = ResidentCoulombDisks::with_block_kinds(
                device,
                &buffer(device, queue, bytemuck::cast_slice(&gram)),
                &buffer(device, queue, bytemuck::cast_slice(&free)),
                &data,
                &buffer(device, queue, bytemuck::bytes_of(&4_u32)),
                &buffer(device, queue, bytemuck::bytes_of(&1_u32)),
                &status,
                Some(&buffer(
                    device,
                    queue,
                    bytemuck::cast_slice(&[4_u32, 0, 0, 0]),
                )),
                Some(&skipped),
                CoulombDiskConfig {
                    island_capacity: 1,
                    contacts_per_island: 4,
                    max_iterations: iterations,
                    velocity_tolerance: TOLERANCE,
                },
            )
            .unwrap();
            let solve = || {
                let mut encoder = device.create_command_encoder(&Default::default());
                solver.encode(&mut encoder);
                queue.submit([encoder.finish()]);
                read(device, queue, solver.solution_buffer())
            };
            let mut rows = solve();
            if first.is_some() {
                molla_core::gpu_write_buffer!(queue, &data, 0, bytemuck::cast_slice(&last));
                molla_core::gpu_write_buffer!(queue, &skipped, 0, bytemuck::bytes_of(&2_u32));
                rows = solve();
            }
            (rows, read(device, queue, &status))
        };
        let repeated = run(Some(caps(0.3)), caps(0.05));
        let first = run(None, caps(0.05));
        assert_ne!(first.0, run(None, caps(0.3)).0, "{iterations}");
        assert_eq!(repeated, first, "{iterations}");
    }
}
