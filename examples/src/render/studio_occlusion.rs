//! Screen-space ambient occlusion: a depth pass of the solid geometry, then two fullscreen passes.
use super::grains;
use eframe::wgpu;

/// Format of the visibility textures: ambient visibility and view depth.
const VISIBILITY: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub(super) const SHADER: &str = include_str!("studio_occlusion.wgsl");

/// Textures of one view size.
struct Targets {
    size: [u32; 2],
    depth: wgpu::TextureView,
    noisy: wgpu::TextureView,
    visibility: wgpu::TextureView,
    scene: wgpu::BindGroup,
    blur: wgpu::BindGroup,
}

pub struct Occlusion {
    depth_pipeline: wgpu::RenderPipeline,
    grain_pipeline: wgpu::RenderPipeline,
    occlude: wgpu::RenderPipeline,
    smooth: wgpu::RenderPipeline,
    camera: wgpu::BindGroup,
    targets: Targets,
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    [width, height]: [u32; 2],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

impl Targets {
    fn new(
        device: &wgpu::Device,
        occlude: &wgpu::RenderPipeline,
        smooth: &wgpu::RenderPipeline,
        uniform: &wgpu::Buffer,
        size: [u32; 2],
    ) -> Self {
        let depth = texture(device, "occlusion depth", size, DEPTH);
        let noisy = texture(device, "raw ambient visibility", size, VISIBILITY);
        let visibility = texture(device, "ambient visibility", size, VISIBILITY);
        let scene = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("occlusion depth"),
            layout: &occlude.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                view_entry(1, &depth),
            ],
        });
        let blur = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raw ambient visibility"),
            layout: &smooth.get_bind_group_layout(0),
            entries: &[view_entry(2, &noisy)],
        });
        Self {
            size,
            depth,
            noisy,
            visibility,
            scene,
            blur,
        }
    }
}

impl Occlusion {
    /// Passes reading the camera in `uniform`; `surfaces` holds the `depth_vertex` stage and
    /// `vertices` its layout.
    pub fn new(
        device: &wgpu::Device,
        surfaces: &wgpu::ShaderModule,
        vertices: &[wgpu::VertexBufferLayout<'_>],
        uniform: &wgpu::Buffer,
        camera_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("occlusion depth"),
            bind_group_layouts: &[Some(camera_layout)],
            immediate_size: 0,
        });
        let depth_pass = |entry, buffers: &[wgpu::VertexBufferLayout<'_>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&depth_layout),
                vertex: wgpu::VertexState {
                    module: surfaces,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: None,
                multiview_mask: None,
                cache: None,
            })
        };
        let depth_pipeline = depth_pass("depth_vertex", vertices);
        let grain_pipeline = depth_pass("grain_depth_vertex", &[grains::LAYOUT]);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ambient occlusion"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let fullscreen = |entry| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vertex"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(VISIBILITY.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let occlude = fullscreen("occlude");
        let smooth = fullscreen("smooth_over");
        let camera = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("occlusion camera"),
            layout: camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let targets = Targets::new(device, &occlude, &smooth, uniform, [1, 1]);
        Self {
            depth_pipeline,
            grain_pipeline,
            occlude,
            smooth,
            camera,
            targets,
        }
    }

    /// Filtered ambient visibility and view depth.
    pub fn visibility(&self) -> &wgpu::TextureView {
        &self.targets.visibility
    }

    /// Match the textures to a view of `size` pixels; true when they were replaced.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        uniform: &wgpu::Buffer,
        size: [u32; 2],
    ) -> bool {
        let size = size.map(|v| v.max(1));
        if size == self.targets.size {
            return false;
        }
        self.targets = Targets::new(device, &self.occlude, &self.smooth, uniform, size);
        true
    }

    /// Record the depth pass over the `solid` ranges of `vertices` and `grains`, then the occlusion passes.
    pub fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        vertices: &wgpu::Buffer,
        solid: &[std::ops::Range<u32>],
        grains: grains::Batch,
    ) {
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occlusion depth"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.depth_pipeline);
            pass.set_bind_group(0, &self.camera, &[]);
            pass.set_vertex_buffer(0, vertices.slice(..));
            for range in solid {
                pass.draw(range.clone(), 0..1);
            }
            pass.set_pipeline(&self.grain_pipeline);
            grains.draw(&mut pass);
        }
        let passes = [
            (&self.occlude, &self.targets.scene, &self.targets.noisy),
            (&self.smooth, &self.targets.blur, &self.targets.visibility),
        ];
        for (pipeline, bindings, target) in passes {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ambient occlusion"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bindings, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
