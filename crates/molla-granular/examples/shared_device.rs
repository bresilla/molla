//! A renderer draws the grains straight from the solver's buffer: both use one device, and no grain
//! comes back to the processor. Run with `cargo run --release -p molla-granular --example shared_device`.

use molla_compute::Engine;
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, MaterialId};
use std::error::Error;
use std::sync::Arc;

const SIDE: u32 = 256;
const LOOK: &str = "
@group(0) @binding(0) var<storage, read> grains: array<vec4<f32>>;

@vertex
fn place(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = grains[i].xyz;
    return vec4<f32>(2.0 * p.x - 1.0, 2.0 * p.y - 1.0, p.z, 1.0);
}

@fragment
fn paint() -> @location(0) vec4<f32> {
    return vec4<f32>(0.8, 0.5, 0.2, 1.0);
}
";

/// What a renderer brings along: its device, its picture and its pipeline.
struct Renderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    picture: wgpu::Texture,
    pipeline: wgpu::RenderPipeline,
}

impl Renderer {
    fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let picture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("picture"),
            size: wgpu::Extent3d {
                width: SIDE,
                height: SIDE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grains"),
            source: wgpu::ShaderSource::Wgsl(LOOK.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("grains"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("place"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::PointList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("paint"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            device,
            queue,
            picture,
            pipeline,
        }
    }

    /// Draws the first `count` grains of `places`. The buffer changes with the order of the grains,
    /// so the binding is made anew for every picture.
    fn draw(&self, places: &wgpu::Buffer, count: u32) {
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grains"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: places.as_entire_binding(),
            }],
        });
        let view = self.picture.create_view(&Default::default());
        let mut commands = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..count, 0..1);
        }
        self.queue.submit([commands.finish()]);
    }

    /// Share of the picture that shows grains.
    fn covered(&self) -> Result<f64, Box<dyn Error>> {
        let bytes = u64::from(4 * SIDE * SIDE);
        let copy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("picture"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut commands = self.device.create_command_encoder(&Default::default());
        commands.copy_texture_to_buffer(
            self.picture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &copy,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * SIDE),
                    rows_per_image: None,
                },
            },
            self.picture.size(),
        );
        self.queue.submit([commands.finish()]);
        let pixels: Vec<[u8; 4]> = molla_compute::read_mapped(&self.device, &copy, ..)?;
        let lit = pixels.iter().filter(|p| p[0] > 0).count();
        Ok(lit as f64 / pixels.len() as f64)
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // The renderer would bring its own device; here molla's helper picks one.
    let owner = molla_granular::engine()?;
    let (device, queue) = (
        owner.device().ok_or("no device")?.clone(),
        owner.queue().ok_or("no queue")?.clone(),
    );
    let renderer = Renderer::new(device.clone(), queue.clone());

    let engine = Engine::from_device(device, queue, None);
    let mut config = GranularConfig::new([0.0; 3], [1.0; 3]).with_grain_spacing(0.01);
    config.max_particles = 1 << 18;
    let mut sand = GranularWorld::new(&engine, config, GranularMaterial::dry_sand())?;
    sand.spawn_box(
        [0.3, 0.02, 0.3],
        [0.7, 0.8, 0.7],
        MaterialId(0),
        0,
        [0.0; 3],
    )?;
    let mut shares = Vec::new();
    for _ in 0..3 {
        renderer.draw(sand.position_buffer(), sand.particle_count());
        shares.push(renderer.covered()?);
        for _ in 0..15 {
            sand.step(1.0 / 60.0)?;
        }
    }
    println!(
        "{} grains drawn without reading them; they cover {shares:.3?} of the picture",
        sand.particle_count()
    );
    if shares.iter().any(|s| *s < 0.05) || shares[2] == shares[0] {
        return Err("the picture does not show the falling sand".into());
    }
    Ok(())
}
