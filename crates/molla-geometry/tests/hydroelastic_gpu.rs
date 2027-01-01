//! GPU `HydroelasticKernel` (pressure field + anchor reduction) vs the
//! CPU hydroelastic contact model.
//!
//! Run with: `make test-gpu P=molla-geometry T=hydroelastic_gpu`.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_geometry::{
    HydroelasticConfig, HydroelasticKernel, SdfGrid, SurfaceSample, bake_mesh_to_sdf,
    compute_hydroelastic_contact, manifold_to_samples, reduce_with_anchor, sample_sphere_surface,
};
use molla_math::{Real, Transform, Vec3};
use molla_sim::TriMesh;
use molla_storage::{Buffer, BufferElement, BufferUsage};

/// Unit cube centred at the origin, used as the soft body.
fn unit_cube_mesh() -> TriMesh {
    let v = vec![
        Vec3::new(-0.5, -0.5, -0.5),
        Vec3::new(0.5, -0.5, -0.5),
        Vec3::new(0.5, 0.5, -0.5),
        Vec3::new(-0.5, 0.5, -0.5),
        Vec3::new(-0.5, -0.5, 0.5),
        Vec3::new(0.5, -0.5, 0.5),
        Vec3::new(0.5, 0.5, 0.5),
        Vec3::new(-0.5, 0.5, 0.5),
    ];
    let i = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 6, 2],
        [3, 7, 6],
        [0, 7, 3],
        [0, 4, 7],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let mut m = TriMesh {
        vertices: v,
        indices: i,
    };
    m.build_bvh(4);
    m
}

fn resident<T: BufferElement>(engine: &Engine, host: Vec<T>) -> Buffer<T> {
    let mut b = Buffer::from_vec(host, BufferUsage::Storage);
    b.ensure_device(&**engine.device().unwrap()).unwrap();
    b.upload(engine.queue().unwrap()).unwrap();
    b
}

/// Device-resident rigid samples and soft SDF, as bound by
/// [`HydroelasticKernel::dispatch`].
struct Inputs {
    pos: Buffer<Vec3>,
    normal: Buffer<Vec3>,
    area: Buffer<Real>,
    sdf: Buffer<Real>,
}

impl Inputs {
    fn upload(engine: &Engine, sdf: &SdfGrid, samples: &[SurfaceSample]) -> Self {
        Self {
            pos: resident(engine, samples.iter().map(|s| s.position).collect()),
            normal: resident(engine, samples.iter().map(|s| s.normal).collect()),
            area: resident(engine, samples.iter().map(|s| s.area).collect()),
            sdf: resident(engine, sdf.data.clone()),
        }
    }
}

fn dispatch(
    engine: &Engine,
    kernel: &mut HydroelasticKernel,
    inputs: &Inputs,
    sdf: &SdfGrid,
    rigid_pose: Transform,
    cfg: &HydroelasticConfig,
) {
    kernel
        .dispatch(
            engine.device().unwrap(),
            engine.queue().unwrap(),
            Transform::IDENTITY,
            rigid_pose,
            sdf,
            &inputs.pos,
            &inputs.normal,
            &inputs.area,
            &inputs.sdf,
            cfg,
        )
        .unwrap();
}

/// Summed per-sample GPU force matches the CPU manifold for a sphere
/// pressed into a soft cube.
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

/// Device on the default adapter: its own limits with `storage` bytes of workgroup
/// memory, or the WebGPU default limits when `storage` is `None`.
fn device_with_workgroup_storage(storage: Option<u32>) -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&Default::default())).unwrap();
    let mut descriptor = wgpu::DeviceDescriptor::default();
    if let Some(storage) = storage {
        descriptor.required_limits = adapter.limits();
        descriptor
            .required_limits
            .max_compute_workgroup_storage_size = storage;
    }
    block_on(adapter.request_device(&descriptor)).unwrap()
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn gpu_matches_cpu_pressure_field() {
    let engine = Engine::new_gpu().expect("gpu");
    let mesh = unit_cube_mesh();
    let sdf = bake_mesh_to_sdf(&mesh, 32, 0.05);
    let radius: Real = 0.15;
    let samples = sample_sphere_surface(radius, 64);
    let pen = 0.02;
    let sphere_pose = Transform::from_translation(Vec3::new(0.0, 0.5 + radius - pen, 0.0));
    let cfg = HydroelasticConfig {
        hydroelastic_modulus: 1.0e5,
        ..HydroelasticConfig::default()
    };

    let cpu_manifold =
        compute_hydroelastic_contact(&sdf, &samples, Transform::IDENTITY, sphere_pose, &cfg);

    let inputs = Inputs::upload(&engine, &sdf, &samples);
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut kernel = HydroelasticKernel::new(device, queue, samples.len() as u32).unwrap();
    dispatch(&engine, &mut kernel, &inputs, &sdf, sphere_pose, &cfg);
    kernel.contact_normal_force.download(device, queue).unwrap();

    let gpu_total: Real = kernel.contact_normal_force.host().unwrap().iter().sum();
    let cpu_total: Real = cpu_manifold.contacts.iter().map(|c| c.normal_force()).sum();
    assert!(cpu_total > 0.1, "CPU baseline too low: {cpu_total} N");
    let abs = (gpu_total - cpu_total).abs();
    let rel = abs / cpu_total.max(1.0e-6);
    assert!(
        rel < 0.10 || abs < 0.05,
        "GPU vs CPU hydroelastic mismatch: gpu = {gpu_total:.4} N, cpu = {cpu_total:.4} N ({:.1}% rel)",
        rel * 100.0
    );
}

/// GPU anchor reduction preserves the CPU `reduce_with_anchor` net force
/// and net moment for an off-axis sphere pressed into a soft cube, on a
/// reused kernel.
#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn sphere_on_plane_anchor_gpu_parity() {
    let engine = Engine::new_gpu().expect("gpu");
    let mesh = unit_cube_mesh();
    let sdf = bake_mesh_to_sdf(&mesh, 32, 0.05);
    let radius: Real = 0.15;
    let samples = sample_sphere_surface(radius, 256);
    let pen = 0.02;
    let sphere_pose = Transform::from_translation(Vec3::new(0.05, 0.5 + radius - pen, -0.03));
    let cfg = HydroelasticConfig {
        hydroelastic_modulus: 2.0e5,
        ..HydroelasticConfig::default()
    };

    let cpu_manifold =
        compute_hydroelastic_contact(&sdf, &samples, Transform::IDENTITY, sphere_pose, &cfg);
    let cpu_patch = manifold_to_samples(&cpu_manifold);
    assert!(!cpu_patch.is_empty(), "no penetrating samples");
    let cpu_anchor =
        reduce_with_anchor(&cpu_patch).expect("CPU anchor reduction on a penetrating manifold");

    let inputs = Inputs::upload(&engine, &sdf, &samples);
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut kernel = HydroelasticKernel::new(device, queue, samples.len() as u32).unwrap();
    dispatch(&engine, &mut kernel, &inputs, &sdf, sphere_pose, &cfg);
    let _ = kernel.reduce_to_anchor(device, queue).unwrap();
    dispatch(&engine, &mut kernel, &inputs, &sdf, sphere_pose, &cfg);
    let gpu_anchor = kernel
        .reduce_to_anchor(device, queue)
        .unwrap()
        .expect("GPU anchor reduction must produce a non-empty pair");

    let f_cpu = cpu_anchor.net_force();
    let f_gpu = gpu_anchor.net_force();
    let m_cpu = cpu_anchor.net_moment();
    let m_gpu = gpu_anchor.net_moment();
    let f_err = (f_gpu - f_cpu).length() / f_cpu.length().max(1.0e-12);
    let m_err = (m_gpu - m_cpu).length() / m_cpu.length().max(1.0e-12);
    eprintln!(
        "anchor: cpu centroid {:.4} N at {:?}, anchor {:.4} N at {:?}; gpu centroid {:.4} N at {:?}, anchor {:.4} N at {:?}",
        cpu_anchor.centroid.force_magnitude,
        cpu_anchor.centroid.point,
        cpu_anchor.anchor.force_magnitude,
        cpu_anchor.anchor.point,
        gpu_anchor.centroid.force_magnitude,
        gpu_anchor.centroid.point,
        gpu_anchor.anchor.force_magnitude,
        gpu_anchor.anchor.point,
    );
    assert!(
        f_err < 1.0e-4,
        "GPU vs CPU net-force mismatch: cpu = {f_cpu:?} N, gpu = {f_gpu:?} N (rel = {f_err:e}, budget 1e-4)"
    );
    assert!(
        m_err < 1.0e-3,
        "GPU vs CPU net-moment mismatch: cpu = {m_cpu:?} N·m, gpu = {m_gpu:?} N·m (rel = {m_err:e}, budget 1e-3)"
    );
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-gpu"]
fn anchor_reduction_names_its_workgroup_memory_limit() {
    for (storage, allowed) in [
        (Some(18_432), None),
        (Some(18_431), Some(18_431)),
        (None, Some(16_384)),
    ] {
        let (device, queue) = device_with_workgroup_storage(storage);
        let built = HydroelasticKernel::new(&device, &queue, 4);
        match allowed {
            None => assert!(built.is_ok(), "{storage:?} bytes rejected"),
            Some(allows) => assert_eq!(
                built.err().map(|error| error.to_string()),
                Some(format!(
                    "gpu backend error: hydroelastic anchor reduction needs 18432 bytes of workgroup memory, this device allows {allows}"
                ))
            ),
        }
    }
}
