#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_kernels::soft_rigid_contact::SoftRigidContactGpu;
use molla_kernels::soft_rigid_solve::{
    SoftRigidSolveBindings, SoftRigidSolveKernel, SoftRigidSolveProfile, SoftRigidSolveSettings,
};
use molla_kernels::{JacobianKernel, JacobianRequest, MassMatrixKernel};
use molla_math::{Mat3, Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Model, ModelBuilder, State, eval_fk};
use molla_solvers::soft_rigid_contact::{SoftRigidContact, SoftRigidContactConfig, solve_cpu};
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;

#[path = "common/fem_rotor.rs"]
mod fem_rotor;
#[path = "common/gpu_readback.rs"]
#[allow(dead_code)]
mod readback;

fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
    struct WakeThread(std::thread::Thread);
    impl std::task::Wake for WakeThread {
        fn wake(self: std::sync::Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = std::task::Waker::from(std::sync::Arc::new(WakeThread(std::thread::current())));
    let mut context = std::task::Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            std::task::Poll::Ready(value) => return value,
            std::task::Poll::Pending => std::thread::park(),
        }
    }
}

fn buffer<T: bytemuck::Pod>(device: &wgpu::Device, values: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("contact preparation fixture"),
        contents: bytemuck::cast_slice(values),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    })
}

fn check_static_schedule(inputs: &[Vec<u8>], bytes: &[u8]) {
    let contacts: &[SoftRigidContactGpu] = bytemuck::cast_slice(&inputs[3]);
    let words: &[u32] = bytemuck::cast_slice(bytes);
    let base = contacts.len() + 1 + contacts.len().div_ceil(64);
    let enabled: Vec<_> = contacts
        .iter()
        .enumerate()
        .filter(|(_, c)| matches!(c.ids[3], 1 | 3 | 5))
        .collect();
    let nodes = |c: &SoftRigidContactGpu| {
        [c.ids[0], c.support[0], c.support[1]]
            .into_iter()
            .take(c.support[2] as usize)
    };
    let mut levels = vec![0u32; inputs[0].len() / 16];
    let dynamic: Vec<_> = enabled
        .iter()
        .filter(|(_, c)| c.ids[1] != u32::MAX)
        .map(|(r, c)| {
            for n in nodes(c) {
                levels[n as usize] = u32::MAX;
            }
            *r as u32
        })
        .collect();
    let mut layers = vec![Vec::new(); 64];
    let mut supported = true;
    for &(r, c) in &enabled {
        if c.ids[1] != u32::MAX {
            continue;
        }
        let level = nodes(c).map(|n| levels[n as usize]).max().unwrap();
        if level >= 64 {
            supported = false;
            break;
        }
        layers[level as usize].push(r as u32);
        for n in nodes(c) {
            levels[n as usize] = level + 1;
        }
    }
    assert_eq!(words[base], u32::from(supported));
    if !supported {
        return;
    }
    let count = layers
        .iter()
        .rposition(|v| !v.is_empty())
        .map_or(0, |n| n + 1);
    assert_eq!(words[base + 1] as usize, dynamic.len());
    assert_eq!(words[base + 2] as usize, count);
    let dynamic_start = base + 132 + levels.len() + contacts.len();
    assert_eq!(
        &words[dynamic_start..dynamic_start + dynamic.len()],
        dynamic
    );
    let static_start = dynamic_start + contacts.len();
    let mut offset = 0usize;
    for (level, rows) in layers.iter().enumerate() {
        assert_eq!(words[base + 3 + level] as usize, offset);
        assert_eq!(
            &words[static_start + offset..static_start + offset + rows.len()],
            rows
        );
        offset += rows.len();
    }
    assert_eq!(words[base + 67] as usize, offset);
}

#[test]
#[ignore = "requires GPU timestamp queries through make test-gpu"]
fn separated_static_layers_cover_overlap_depth_and_wide_supports() {
    for mode in [
        "wide",
        "overlap",
        "depth64",
        "depth65",
        "static_only",
        "dynamic_only",
    ] {
        let point = SoftRigidContactGpu {
            normal_gap: [0.0, 1.0, 0.0, -0.00001],
            material: [0.6, 0.0, 0.0, 0.0],
            ids: [0, 0, 0, 1],
            support: [0, 0, 1, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        let mut contacts = Vec::new();
        if mode != "static_only" {
            contacts.push(point);
        }
        if mode != "dynamic_only" {
            let first = if mode == "overlap" { 0 } else { 1 };
            for node in first..130 {
                contacts.push(SoftRigidContactGpu {
                    ids: [node, u32::MAX, 0, 1],
                    ..point
                });
            }
            if mode.starts_with("depth") {
                let depth = if mode == "depth64" { 64 } else { 65 };
                for _ in 1..depth {
                    contacts.push(SoftRigidContactGpu {
                        ids: [1, u32::MAX, 0, 1],
                        ..point
                    });
                }
            } else {
                for node in (1..128).step_by(3) {
                    contacts.push(SoftRigidContactGpu {
                        normal_gap: [0.6, 0.8, 0.0, -0.00002],
                        ids: [node, u32::MAX, 0, 1],
                        support: [node + 1, 0, 2, 0],
                        weights: [0.4, 0.6, 0.0, 0.0],
                        ..point
                    });
                    contacts.push(SoftRigidContactGpu {
                        normal_gap: [0.0, 0.0, 1.0, -0.00003],
                        ids: [node, u32::MAX, 0, 1],
                        support: [node + 1, node + 2, 3, 0],
                        weights: [0.2, 0.3, 0.5, 0.0],
                        ..point
                    });
                }
            }
        }
        let bytes = |v: &[f32]| bytemuck::cast_slice(v).to_vec();
        eprintln!("separated static fixture: {mode}");
        replay_inputs(
            true,
            12,
            vec![
                bytes(&[0.2, 0.1, 0.3, 0.0].repeat(130)),
                bytes(&[0.2, -0.3, -0.1, 0.0].repeat(130)),
                bytes(&[0.7; 130]),
                bytemuck::cast_slice(&contacts).to_vec(),
                bytes(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
                bytes(&[0.0; 4]),
                bytes(&[0.2, 0.3, 0.4, 0.1, 0.2, 0.3]),
                bytes(&[2.0]),
                bytes(&[0.2]),
                bytes(&[0.0; 8]),
            ],
        );
    }
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn captured_contact_preparation_completes() {
    replay(false, 1);
}

#[test]
#[ignore = "requires a real GPU with timestamp queries through make test-gpu"]
fn captured_full_contact_profile_preserves_solver_outputs() {
    replay(true, 12);
}

#[test]
#[ignore = "requires a real GPU with timestamp queries through make test-gpu"]
fn captured_single_sweep_profile_preserves_solver_outputs() {
    replay(true, 1);
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn cooperative_contact_checks_workgroup_limits_and_dimensions() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&Default::default())).unwrap();
    for (invocations, width, storage, supported) in [
        (64, 64, 2060, true),
        (64, 64, 2059, false),
        (32, 64, 2060, false),
        (64, 32, 2060, false),
        (64, 64, 1024, false),
    ] {
        let mut descriptor = wgpu::DeviceDescriptor::default();
        molla_solvers::fem_rigid_gpu::request_fem_device_limits(
            &mut descriptor.required_limits,
            &adapter.limits(),
        )
        .unwrap();
        descriptor
            .required_limits
            .max_compute_invocations_per_workgroup = invocations;
        descriptor.required_limits.max_compute_workgroup_size_x = width;
        descriptor
            .required_limits
            .max_compute_workgroup_storage_size = storage;
        let (device, _) = block_on(adapter.request_device(&descriptor)).unwrap();
        if storage == 1024 {
            assert!(SoftRigidSolveKernel::new_serial(&device, 64, 1).is_ok());
        }
        for (dofs, rows) in [
            (1, 0),
            (31, 1),
            (32, 1),
            (33, 1),
            (64, 1),
            (0, 1),
            (65, 1),
            (1, u32::MAX),
        ] {
            let valid = supported && (1..=64).contains(&dofs) && rows != u32::MAX;
            assert_eq!(
                SoftRigidSolveKernel::new(&device, dofs, rows).is_ok(),
                valid
            );
            assert_eq!(
                SoftRigidSolveKernel::new_cooperative(&device, dofs, rows).is_ok(),
                valid,
                "invocations={invocations}, width={width}, storage={storage}, dofs={dofs}, rows={rows}"
            );
            assert_eq!(
                SoftRigidSolveKernel::new_separated_static(&device, dofs, rows, 3).is_ok(),
                valid
            );
        }
        assert!(SoftRigidSolveKernel::new_separated_static(&device, 1, 1, u32::MAX).is_err());
    }
}

/// Inputs of the first contact solve of a falling tetrahedron between the ground and a slab
/// carried by the rotor, recorded by the solver's own contact snapshot.
fn recorded_inputs() -> Vec<Vec<u8>> {
    let engine = std::sync::Arc::new(Engine::new_gpu().unwrap());
    let mut scene = fem_rotor::scene();
    scene
        .soft_state
        .particle_qd
        .host_mut()
        .unwrap()
        .fill(Vec3::NEG_Y * 0.01);
    for body in [u32::MAX, 0] {
        scene
            .shapes
            .push(molla_solvers::fem_rigid_gpu::SoftRigidShapeGpu {
                position: [0.0, -0.1, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                data: [10.0, 0.1, 10.0, 0.85],
                ids: [1, body, 0, 0],
            });
    }
    let config = fem_rotor::config();
    let mut system =
        molla_solvers::fem_rigid_gpu::FemRigidGpuSystem::new(engine.clone(), scene, config)
            .unwrap();
    system.set_drive_effort(0, 0.25).unwrap();
    system.configure_contact_snapshot(true).unwrap();
    system.step(config.max_substep).unwrap();
    let inputs: Vec<_> = system
        .contact_snapshot()
        .unwrap()
        .buffers()
        .map(|(_, buffer)| readback::read(&engine, buffer, buffer.size() as usize))
        .collect();
    let contacts: &[SoftRigidContactGpu] = bytemuck::cast_slice(&inputs[3]);
    for ground in [true, false] {
        assert!(
            contacts
                .iter()
                .any(|c| c.ids[3] != 0 && (c.ids[1] == u32::MAX) == ground)
        );
    }
    inputs
}

fn replay(profile: bool, iterations: u32) {
    replay_inputs(profile, iterations, recorded_inputs());
}

/// The recorded contacts spread in order over a capacity of 385683 slots. The capture tests
/// run a few contacts only: a scene with that many active contacts has no test in this file.
#[test]
#[ignore = "requires a real GPU with timestamp queries through make test-gpu"]
fn sparse_contacts_in_a_wide_capacity_preserve_solver_outputs() {
    const SLOTS: usize = 385_683;
    let mut inputs = recorded_inputs();
    let recorded: Vec<SoftRigidContactGpu> = bytemuck::cast_slice(&inputs[3]).to_vec();
    let enabled: Vec<_> = recorded.iter().filter(|c| c.ids[3] != 0).collect();
    let mut contacts = vec![
        SoftRigidContactGpu {
            ids: [0; 4],
            ..recorded[0]
        };
        SLOTS
    ];
    for (i, contact) in enabled.iter().enumerate() {
        contacts[i * (SLOTS - 1) / (enabled.len() - 1)] = **contact;
    }
    inputs[3] = bytemuck::cast_slice(&contacts).to_vec();
    replay_inputs(true, 12, inputs);
}

#[test]
#[ignore = "requires a real GPU with timestamp queries through make test-gpu"]
fn cooperative_contact_dof_boundaries_match_serial_bitwise() {
    for dofs in [1, 29, 31, 32, 33, 64] {
        let mut jacobians = vec![0.0_f32; 12 * dofs];
        let mut mass = vec![0.0_f32; dofs * dofs];
        for i in 0..dofs {
            for j in 0..dofs {
                mass[i * dofs + j] = if i == j { 2.0 + i as f32 * 0.1 } else { 0.01 };
            }
            for body in 0..2 {
                for axis in 0..6 {
                    jacobians[(body * 6 + axis) * dofs + i] =
                        ((i * 7 + axis * 3 + body * 11) % 17) as f32 * 0.02 - 0.15;
                }
            }
        }
        let point = SoftRigidContactGpu {
            normal_gap: [0.0, 1.0, 0.0, -0.00001],
            material: [0.6, 0.0, 0.0, 0.0],
            ids: [0, 0, 0, 1],
            support: [0, 0, 1, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        let mut contacts = vec![
            SoftRigidContactGpu {
                ids: [0; 4],
                ..point
            };
            131
        ];
        contacts[0] = point;
        contacts[63] = SoftRigidContactGpu {
            normal_gap: [0.0, 0.0, 1.0, -0.00002],
            ids: [0, 1, 0, 1],
            support: [1, 0, 2, 0],
            weights: [0.35, 0.65, 0.0, 0.0],
            ..point
        };
        contacts[64] = SoftRigidContactGpu {
            ids: [0, u32::MAX, 0, 1],
            support: [1, 2, 3, 0],
            weights: [0.2, 0.3, 0.5, 0.0],
            ..point
        };
        contacts[130] = SoftRigidContactGpu {
            ids: [0, 1, 0, 3],
            material: [0.02, -0.01, 0.03, 0.0],
            support: [0; 4],
            weights: [0.0; 4],
            ..point
        };
        let bytes = |values: &[f32]| bytemuck::cast_slice(values).to_vec();
        replay_inputs(
            true,
            12,
            vec![
                bytes(&[0.2, 0.0, 0.1, 0.0, 0.3, 0.1, 0.2, 0.0, 0.1, 0.2, 0.0, 0.0]),
                bytes(&[
                    0.3, -0.8, -0.6, 0.0, -0.2, -0.5, 0.1, 0.0, 0.1, -0.3, 0.2, 0.0,
                ]),
                bytes(&[1.0, 2.0, 0.5]),
                bytemuck::cast_slice(&contacts).to_vec(),
                bytes(&[
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ]),
                bytes(&[0.0; 8]),
                bytes(&jacobians),
                bytes(&mass),
                bytes(&(0..dofs).map(|i| 0.1 + i as f32 * 0.01).collect::<Vec<_>>()),
                bytes(&[0.0; 16]),
            ],
        );
    }
}

fn replay_inputs(profile: bool, iterations: u32, inputs: Vec<Vec<u8>>) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&Default::default())).unwrap();
    eprintln!("contact replay adapter: {:?}", adapter.get_info());
    let mut descriptor = wgpu::DeviceDescriptor::default();
    if profile {
        assert!(adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY));
        descriptor.required_features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    molla_solvers::fem_rigid_gpu::request_fem_device_limits(
        &mut descriptor.required_limits,
        &adapter.limits(),
    )
    .unwrap();
    let (device, queue) = block_on(adapter.request_device(&descriptor)).unwrap();
    let (device, queue) = (&device, &queue);
    if !profile {
        assert!(SoftRigidSolveProfile::new(device).is_err());
    }
    let buffers: Vec<_> = inputs.iter().map(|bytes| buffer(device, bytes)).collect();
    let dofs = (buffers[8].size() / 4) as u32;
    let particles = (buffers[0].size() / 16) as u32;
    let bodies = (buffers[4].size() / 32) as u32;
    let rows = (buffers[3].size() / 80) as u32;
    let _featherstone = {
        let mut builder = molla_sim::ModelBuilder::new();
        builder.begin_articulation();
        let body = builder.add_body(molla_sim::BodyParams::new());
        builder
            .add_joint_revolute(
                molla_core::BodyId::NONE,
                body,
                molla_math::Transform::IDENTITY,
                molla_math::Transform::IDENTITY,
                molla_math::Vec3::X,
            )
            .unwrap();
        molla_kernels::FeatherstoneKernel::new(device, queue, &builder.build().unwrap())
    };
    assert_eq!(buffers[7].size(), dofs as u64 * dofs as u64 * 4);
    let kernel = SoftRigidSolveKernel::new_serial(device, dofs, rows).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    let bindings = || SoftRigidSolveBindings {
        positions: &buffers[0],
        velocities: &buffers[1],
        inverse_mass: &buffers[2],
        contacts: &buffers[3],
        body_poses: &buffers[4],
        body_com: &buffers[5],
        jacobians: &buffers[6],
        mass_matrix: &buffers[7],
        rigid_velocities: &buffers[8],
        body_velocities: &buffers[9],
        particle_count: particles,
        body_count: bodies,
    };
    let settings = SoftRigidSolveSettings {
        iterations,
        dt: 1.0 / 19200.0,
        penetration_recovery: 0.2,
        max_recovery_speed: 0.5,
    };
    if profile {
        kernel
            .encode(device, &mut encoder, bindings(), settings)
            .unwrap();
    } else {
        kernel
            .encode_preparation(device, &mut encoder, bindings(), settings)
            .unwrap();
    }
    let start = Instant::now();
    eprintln!(
        "captured contact submit: full={profile}, dofs={dofs}, rows={rows}, particles={particles}, bodies={bodies}"
    );
    let submission = queue.submit([encoder.finish()]);
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(30)),
        })
        .expect("captured contact preparation exceeded 30 seconds");
    eprintln!("captured contact completed in {:?}", start.elapsed());
    let read = |source: &wgpu::Buffer| {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("captured contact acceptance"),
            size: source.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        staging
            .slice(..)
            .get_mapped_range()
            .expect("mapped GPU buffer range")
            .to_vec()
    };
    assert_eq!(read(kernel.status()), 0u32.to_le_bytes());
    let bytes = read(kernel.row_state());
    let rows: &[[f32; 8]] = bytemuck::cast_slice(&bytes);
    assert!(rows.iter().flatten().all(|v| v.is_finite()));
    assert!(rows.iter().any(|r| r[0] > 0.0));
    if profile {
        let expected = [
            read(&buffers[1]),
            read(&buffers[8]),
            read(&buffers[9]),
            bytes,
        ];
        let cooperative =
            SoftRigidSolveKernel::new_cooperative(device, dofs, (buffers[3].size() / 80) as u32)
                .unwrap();
        let separated = SoftRigidSolveKernel::new_separated_static(
            device,
            dofs,
            (buffers[3].size() / 80) as u32,
            particles,
        )
        .unwrap();
        for (mode, kernel) in [
            ("serial", &kernel),
            ("cooperative", &cooperative),
            ("separated", &separated),
        ]
        .into_iter()
        .cycle()
        .take(if iterations == 1 { 9 } else { 3 })
        {
            for (destination, bytes) in buffers.iter().zip(&inputs) {
                queue.write_buffer(destination, 0, bytes);
            }
            let profile = SoftRigidSolveProfile::new(device).unwrap();
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut empty = bindings();
            empty.body_count = 0;
            assert!(
                kernel
                    .encode_profiled(device, &mut encoder, empty, settings, &profile)
                    .is_err()
            );
            if mode == "separated" {
                let mut wrong = bindings();
                wrong.particle_count += 1;
                assert!(
                    kernel
                        .encode(device, &mut encoder, wrong, settings)
                        .is_err()
                );
            }
            kernel
                .encode_profiled(device, &mut encoder, bindings(), settings, &profile)
                .unwrap();
            let submitted = Instant::now();
            let submission = queue.submit([encoder.finish()]);
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(Duration::from_secs(30)),
                })
                .expect("profiled contact solve exceeded 30 seconds");
            let elapsed = submitted.elapsed();
            assert_eq!(read(kernel.status()), 0u32.to_le_bytes());
            for (field, (actual, expected)) in [
                read(&buffers[1]),
                read(&buffers[8]),
                read(&buffers[9]),
                read(kernel.row_state()),
            ]
            .iter()
            .zip(&expected)
            .enumerate()
            {
                let difference = actual
                    .chunks_exact(4)
                    .zip(expected.chunks_exact(4))
                    .enumerate()
                    .find(|(_, (a, b))| a != b)
                    .map(|(index, (a, b))| {
                        (
                            index,
                            f32::from_le_bytes(a.try_into().unwrap()),
                            f32::from_le_bytes(b.try_into().unwrap()),
                        )
                    });
                assert!(
                    actual == expected,
                    "{mode} contact state mismatch field={field}, first word={difference:?}"
                );
                assert!(
                    actual
                        .chunks_exact(4)
                        .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite())
                );
            }
            let ticks = read(profile.ticks());
            let ticks: Vec<_> = ticks
                .chunks_exact(8)
                .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert_eq!(ticks.len(), 14);
            let mut total = 0.0;
            for (pass, pair) in [
                "factor", "prepare", "count", "offset", "scatter", "solve", "recover",
            ]
            .iter()
            .zip(ticks.chunks_exact(2))
            {
                let milliseconds = pair[1].wrapping_sub(pair[0]) as f64
                    * queue.get_timestamp_period() as f64
                    / 1e6;
                assert!(milliseconds.is_finite() && (0.0..30000.0).contains(&milliseconds));
                total += milliseconds;
                eprintln!("{mode} contact GPU pass {pass}: {milliseconds:.6}ms");
            }
            assert!(total > 0.0);
            let active = read(kernel.active_rows());
            if mode == "separated" {
                check_static_schedule(&inputs, &active);
                let base = buffers[3].size() as usize / 80;
                let base = base + 1 + base.div_ceil(64);
                let words: &[u32] = bytemuck::cast_slice(&active);
                eprintln!(
                    "separated enabled={}, dynamic={}, static_layers={}",
                    words[base],
                    words[base + 1],
                    words[base + 2]
                );
            }
            let active = u32::from_le_bytes(active[..4].try_into().unwrap());
            assert!(active > 0 && active <= (buffers[3].size() / 80) as u32);
            eprintln!(
                "contact active rows={active}, sweeps={}",
                settings.iterations
            );
            eprintln!(
                "{mode} contact GPU total={total:.6}ms, submit/wait={elapsed:?}; outputs bitwise identical"
            );
            if iterations == 1 {
                continue;
            }
            for (destination, bytes) in buffers.iter().zip(&inputs) {
                queue.write_buffer(destination, 0, bytes);
            }
            let mut encoder = device.create_command_encoder(&Default::default());
            kernel
                .encode(
                    device,
                    &mut encoder,
                    bindings(),
                    SoftRigidSolveSettings {
                        iterations: 4,
                        ..settings
                    },
                )
                .unwrap();
            kernel
                .encode_continuation(
                    device,
                    &mut encoder,
                    bindings(),
                    SoftRigidSolveSettings {
                        iterations: 8,
                        ..settings
                    },
                )
                .unwrap();
            queue.submit([encoder.finish()]);
            assert_eq!(read(kernel.status()), 0u32.to_le_bytes());
            for (actual, expected) in [
                read(&buffers[1]),
                read(&buffers[8]),
                read(&buffers[9]),
                read(kernel.row_state()),
            ]
            .iter()
            .zip(&expected)
            {
                assert_eq!(
                    actual, expected,
                    "{mode} continued sweeps changed contact outputs"
                );
            }
            eprintln!("{mode} continued 4+8 sweeps match uninterrupted 12 sweeps bitwise");
        }
    }
}

fn read_back<T: bytemuck::Pod>(engine: &Engine, buffer: &wgpu::Buffer, count: usize) -> Vec<T> {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let size = (std::mem::size_of::<T>() * count) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("contact oracle readback"),
        size,
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let range = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&range).to_vec()
}

/// Articulated rigid fixture with `dofs` coordinates: one fixed-base revolute carrier for 1,
/// otherwise a free carrier carrying a chain of `dofs - 6` revolute links along y.
fn oracle_rigid(dofs: usize) -> (Model, State) {
    let mut builder = ModelBuilder::new();
    builder.begin_articulation();
    let carrier = builder.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
        mass: 750.0,
        com: Vec3::new(0.02, 0.03, -0.04),
        inertia: Mat3::from_diagonal(Vec3::new(90.0, 120.0, 140.0)),
    }));
    if dofs == 1 {
        let hinge = Transform::from_translation(Vec3::new(0.0, 0.5, 0.0));
        builder
            .add_joint_revolute(BodyId::NONE, carrier, hinge, Transform::IDENTITY, Vec3::X)
            .unwrap();
    } else {
        builder
            .add_joint_free(
                BodyId::NONE,
                carrier,
                Transform::IDENTITY,
                Transform::IDENTITY,
            )
            .unwrap();
        let mut parent = carrier;
        for link in 0..dofs - 6 {
            let body = builder.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 8.0 / (1 + link % 4) as Real,
                com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(0.3 / (1 + link % 4) as Real)),
            }));
            let offset = Vec3::new(0.0, if link == 0 { 0.5 } else { 0.05 }, 0.0);
            let axis = [Vec3::X, Vec3::Z, Vec3::Y][link % 3];
            builder
                .add_joint_revolute(
                    parent,
                    body,
                    Transform::from_translation(offset),
                    Transform::IDENTITY,
                    axis,
                )
                .unwrap();
            parent = body;
        }
    }
    let model = builder.build().unwrap();
    let mut state = model.state().unwrap();
    let coordinates = if dofs == 1 { 0 } else { 7 };
    for (i, q) in state.joint_q.host_mut().unwrap()[coordinates..]
        .iter_mut()
        .enumerate()
    {
        *q = 0.37 - 0.05 * (i % 7) as Real;
    }
    for (i, qd) in state.joint_qd.host_mut().unwrap().iter_mut().enumerate() {
        *qd = 0.1 * ((i % 5) as Real - 2.0) + if i == dofs - 1 { 0.7 } else { 0.0 };
    }
    eval_fk(&model, &mut state).unwrap();
    molla_sim::eval_body_velocities(&model, &mut state).unwrap();
    (model, state)
}

fn oracle_response(engine: &Engine, model: &Model, state: &State) -> [wgpu::Buffer; 2] {
    let mass = MassMatrixKernel::new(engine, model).unwrap();
    let m = mass.create_output_buffer(engine.device().unwrap());
    mass.dispatch(engine, model, state, &m).unwrap();
    let jacobian = JacobianKernel::new(engine, model).unwrap();
    let n = model.joint_dof_total;
    let j = jacobian.create_output_buffer(engine.device().unwrap(), model.body_count * 6 * n);
    let coms = model.body_com.host().unwrap();
    let requests: Vec<_> = coms
        .iter()
        .enumerate()
        .map(|(body, p)| JacobianRequest {
            articulation: 0,
            target_body: body as u32,
            output_offset: (body * 6 * n) as u32,
            body_q_offset: 0,
            point_local: [p.x as f32, p.y as f32, p.z as f32, 0.0],
        })
        .collect();
    jacobian
        .dispatch(engine, model, state, &requests, &j)
        .unwrap();
    [m, j]
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn production_contact_kernels_match_cpu_oracle_at_1_7_and_64_dofs() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let dt = 1.0 / 2400.0;
    for dofs in [1, 7, 64] {
        for kernel in ["cooperative", "separated static", "blocked"] {
            let (rigid, mut gpu_rigid) = oracle_rigid(dofs);
            let tip = rigid.body_count - 1;
            let poses = gpu_rigid.body_q.host().unwrap().to_vec();
            let mut builder = ModelBuilder::new();
            for p in [
                poses[tip].position + Vec3::new(0.1, 0.3, -0.02),
                poses[tip.min(1)].position + Vec3::new(0.1, 0.0, 0.3),
                Vec3::new(0.1, 0.0, 0.2),
            ] {
                builder.add_particle(p, 0.2, 0.0, WorldId(0));
            }
            let soft = builder.build().unwrap();
            let mut gpu_soft = soft.state().unwrap();
            for v in gpu_soft.particle_qd.host_mut().unwrap() {
                *v = Vec3::new(0.3, -0.8, -0.6);
            }
            let contacts = [
                (0, Some(tip), Vec3::Z, 0.0),
                (1, Some(tip.min(1)), Vec3::Y, -0.0001),
                (2, None, Vec3::Y, 0.0),
            ]
            .map(|(particle, body, normal, separation)| SoftRigidContact {
                particle,
                body,
                normal,
                separation,
                friction: 0.4,
            });
            let mut cpu_soft = gpu_soft.clone_host().unwrap();
            let mut cpu_rigid = gpu_rigid.clone_host().unwrap();
            let config = SoftRigidContactConfig {
                iterations: 60,
                ..Default::default()
            };
            let report = solve_cpu(
                &soft,
                &mut cpu_soft,
                &rigid,
                &mut cpu_rigid,
                &contacts,
                dt,
                config,
            )
            .unwrap();
            let mut soft = soft;
            let mut rigid = rigid;
            soft.upload_to_device(device, queue).unwrap();
            rigid.upload_to_device(device, queue).unwrap();
            gpu_soft.upload_to_device(device, queue).unwrap();
            gpu_rigid.upload_to_device(device, queue).unwrap();
            let [mass, jacobians] = oracle_response(&engine, &rigid, &gpu_rigid);
            let rows: Vec<_> = contacts
                .iter()
                .map(|c| SoftRigidContactGpu {
                    normal_gap: [
                        c.normal.x as f32,
                        c.normal.y as f32,
                        c.normal.z as f32,
                        c.separation as f32,
                    ],
                    material: [c.friction as f32, 0.0, 0.0, 0.0],
                    support: [0, 0, 1, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    ids: [
                        c.particle as u32,
                        c.body.map_or(u32::MAX, |b| b as u32),
                        0,
                        1,
                    ],
                })
                .collect();
            let contact_buffer = buffer(device, &rows);
            let (n, count) = (dofs as u32, rows.len() as u32);
            let particles = soft.particle_count as u32;
            let solve = match kernel {
                "cooperative" => SoftRigidSolveKernel::new(device, n, count),
                "separated static" => {
                    SoftRigidSolveKernel::new_separated_static(device, n, count, particles)
                }
                _ => SoftRigidSolveKernel::new_blocked_contacts(device, n, count, particles),
            }
            .unwrap();
            let mut encoder = device.create_command_encoder(&Default::default());
            solve
                .encode(
                    device,
                    &mut encoder,
                    SoftRigidSolveBindings {
                        positions: gpu_soft.particle_q.device_buffer().unwrap(),
                        velocities: gpu_soft.particle_qd.device_buffer().unwrap(),
                        inverse_mass: soft.particle_inv_mass.device_buffer().unwrap(),
                        contacts: &contact_buffer,
                        body_poses: gpu_rigid.body_q.device_buffer().unwrap(),
                        body_com: rigid.body_com.device_buffer().unwrap(),
                        jacobians: &jacobians,
                        mass_matrix: &mass,
                        rigid_velocities: gpu_rigid.joint_qd.device_buffer().unwrap(),
                        body_velocities: gpu_rigid.body_qd.device_buffer().unwrap(),
                        particle_count: particles,
                        body_count: rigid.body_count as u32,
                    },
                    SoftRigidSolveSettings {
                        iterations: 60,
                        dt: dt as f32,
                        penetration_recovery: 0.2,
                        max_recovery_speed: 0.5,
                    },
                )
                .unwrap();
            queue.submit([encoder.finish()]);
            assert_eq!(read_back::<u32>(&engine, solve.status(), 1), [0]);
            let near = |gpu: f32, cpu: Real| (gpu as Real - cpu).abs() <= 3e-5 * (1.0 + cpu.abs());
            let particle_qd = gpu_soft.particle_qd.device_buffer().unwrap();
            let soft_after = read_back::<[f32; 4]>(&engine, particle_qd, 3);
            for (gpu, cpu) in soft_after.iter().zip(cpu_soft.particle_qd.host().unwrap()) {
                assert!(
                    (0..3).all(|k| near(gpu[k], cpu[k])),
                    "{dofs} dofs {kernel}: particle GPU={gpu:?} CPU={cpu:?}"
                );
            }
            let joint_qd = gpu_rigid.joint_qd.device_buffer().unwrap();
            let rigid_after = read_back::<f32>(&engine, joint_qd, dofs);
            let mut worst = 0.0 as Real;
            for (dof, (gpu, cpu)) in rigid_after
                .iter()
                .zip(cpu_rigid.joint_qd.host().unwrap())
                .enumerate()
            {
                worst = worst.max((*gpu as Real - cpu).abs() / (1.0 + cpu.abs()));
                assert!(
                    near(*gpu, *cpu),
                    "{dofs} dofs {kernel}: dof {dof} GPU={gpu} CPU={cpu}"
                );
            }
            let state = read_back::<f32>(&engine, solve.row_state(), rows.len() * 8);
            for (r, contact) in contacts.iter().enumerate() {
                let normal = report.impulses[r].dot(contact.normal);
                assert!(
                    near(state[r * 8 + 4], normal),
                    "{dofs} dofs {kernel}: row {r} normal impulse GPU={} CPU={normal}",
                    state[r * 8 + 4]
                );
            }
            eprintln!("{dofs} dofs {kernel}: worst rigid rate error {worst:e} of 3e-5");
        }
    }
}
