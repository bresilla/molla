//! The shader's wind against the processor's, and the time it takes.

use molla_compute::Engine;
use molla_math::{Real, Vec3};
use molla_wind::{GpuWind, Gust, GustShape, WGSL, Wind, WindSpec};
use wgpu::util::DeviceExt;

const MAIN: &str = "
@group(0) @binding(0) var<uniform> wind: WindField;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> air: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&points) { air[id.x] = vec4<f32>(wind_at(points[id.x].xyz), 0.0); }
}";

struct Sampler {
    engine: Engine,
    pipeline: wgpu::ComputePipeline,
}

impl Sampler {
    fn new() -> Self {
        let engine = Engine::new_gpu().expect("GPU adapter");
        let device = engine.device().unwrap();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wind"),
            source: wgpu::ShaderSource::Wgsl(format!("{WGSL}{MAIN}").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wind"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { engine, pipeline }
    }

    /// Velocities at `points`, and the time of `repeats` passes with the last readback (s).
    fn run(&self, wind: &GpuWind, points: &[[f32; 4]], repeats: usize) -> (Vec<[f32; 4]>, Real) {
        let (device, queue) = (self.engine.device().unwrap(), self.engine.queue().unwrap());
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let bytes: &[u8] = bytemuck::cast_slice(points);
        let field = buffer(bytemuck::bytes_of(wind), wgpu::BufferUsages::UNIFORM);
        let input = buffer(bytes, wgpu::BufferUsages::STORAGE);
        let output = buffer(
            bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let back = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let entries = [&field, &input, &output];
        let entries: Vec<_> = (0u32..)
            .zip(entries)
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let start = std::time::Instant::now();
        let mut commands = device.create_command_encoder(&Default::default());
        for _ in 0..repeats {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(points.len().div_ceil(64) as u32, 1, 1);
        }
        commands.copy_buffer_to_buffer(&output, 0, &back, 0, bytes.len() as u64);
        queue.submit([commands.finish()]);
        back.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        let time = start.elapsed().as_secs_f64();
        let view = back.slice(..).get_mapped_range().unwrap();
        (bytemuck::cast_slice(&view).to_vec(), time)
    }
}

fn points(count: usize) -> Vec<Vec3> {
    (0..count)
        .map(|i| {
            let part = |k: Real| (i as Real * k).fract();
            Vec3::new(
                200.0 * part(0.618_034) - 100.0,
                30.0 * part(0.754_878).powi(2) - 0.5,
                200.0 * part(0.569_840) - 100.0,
            )
        })
        .collect()
}

fn spec(waves: usize) -> WindSpec {
    let gust = |shape| Gust {
        shape,
        wind: Vec3::new(4.0, 0.0, -3.0),
        velocity: Vec3::new(8.0, 0.0, -6.0),
        arrival: 3590.0,
        length: 40.0,
        height: 20.0,
    };
    WindSpec {
        waves,
        gusts: vec![gust(GustShape::Front), gust(GustShape::Pulse)],
        ..WindSpec::new(Vec3::new(8.0, 0.0, -6.0), Vec3::Y)
    }
}

fn pack(p: &[Vec3], origin: Vec3) -> Vec<[f32; 4]> {
    p.iter()
        .map(|p| *p - origin)
        .map(|p| [p.x as f32, p.y as f32, p.z as f32, 0.0])
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn the_shader_gives_the_same_wind() {
    let sampler = Sampler::new();
    let points = points(20_000);
    // An hour after the start and far from the world origin.
    let (time, origin) = (3600.0, Vec3::new(35_990.0 * 0.8, 1.0, -35_990.0 * 0.6));
    let shifted: Vec<Vec3> = points
        .iter()
        .map(|p| *p + origin * (Vec3::ONE - Vec3::Y))
        .collect();
    for waves in [128, 256] {
        let wind = Wind::new(spec(waves)).unwrap();
        let strength = 0.15 * 10.0;
        for (points, origin, time) in [(&points, Vec3::ZERO, 2.0), (&shifted, origin, time)] {
            let (air, _) = sampler.run(&wind.gpu(time, origin), &pack(points, origin), 1);
            let worst = points
                .iter()
                .zip(&air)
                .map(|(p, a)| {
                    let a = Vec3::new(a[0].into(), a[1].into(), a[2].into());
                    (a - wind.at(*p, time)).length()
                })
                .fold(0.0, Real::max);
            println!(
                "{waves} waves: largest difference {:.2e} of the gusts",
                worst / strength
            );
            assert!(worst < 1e-4 * strength, "{waves} waves: {worst:e} m/s");
        }
    }
    let uniform = Vec3::new(0.1, -1.0 / 3.0, 7.7e5);
    let (air, _) = sampler.run(
        &Wind::from(uniform).gpu(9.0, Vec3::ONE),
        &pack(&points, Vec3::ZERO),
        1,
    );
    let expected = [uniform.x as f32, uniform.y as f32, uniform.z as f32, 0.0];
    assert!(air.iter().all(|a| *a == expected));
}

#[test]
#[ignore = "needs a GPU"]
fn time_of_a_million_samples() {
    let sampler = Sampler::new();
    let million = pack(&points(1 << 20), Vec3::ZERO);
    for waves in [128, 256] {
        let wind = Wind::new(WindSpec {
            waves,
            ..WindSpec::new(Vec3::X * 10.0, Vec3::Y)
        })
        .unwrap()
        .gpu(1.0, Vec3::ZERO);
        let time = |repeats| {
            let mut times: Vec<Real> = (0..7)
                .map(|_| sampler.run(&wind, &million, repeats).1)
                .collect();
            times.sort_by(Real::total_cmp);
            times[3]
        };
        let (one, many) = (time(1), time(33));
        println!(
            "{waves} waves: {:.3} ms for 2^20 samples",
            (many - one) / 32.0 * 1e3
        );
    }
}
