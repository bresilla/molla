//! Mean light of the pictures that make one video frame, added up on the graphics card.

use eframe::{egui, wgpu};

/// Shader of both steps.
pub(super) const EXPOSURE: &str = include_str!("exposure.wgsl");
const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// Areas of a frame that can be kept sharp.
const AREAS: usize = 16;

/// Two textures that take turns: one is read while the other is written.
struct Pair {
    views: [wgpu::TextureView; 2],
    now: usize,
}

impl Pair {
    fn new(device: &wgpu::Device, size: wgpu::Extent3d) -> Self {
        let view = |_| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("light of a frame"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: LIGHT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        Self {
            views: [0, 1].map(view),
            now: 0,
        }
    }

    fn old(&self) -> &wgpu::TextureView {
        &self.views[self.now]
    }

    fn new_one(&self) -> &wgpu::TextureView {
        &self.views[1 - self.now]
    }
}

pub(super) struct Exposure {
    layout: wgpu::BindGroupLayout,
    add: wgpu::RenderPipeline,
    develop: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    sum: Pair,
    /// Light of the last video frame.
    kept: Pair,
    /// Pictures added so far, and whether `kept` holds a frame.
    count: u32,
    known: bool,
}

impl Exposure {
    pub fn new(device: &wgpu::Device, size: wgpu::Extent3d, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("exposure"),
            source: wgpu::ShaderSource::Wgsl(EXPOSURE.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exposure"),
            entries: &[entry(0, uniform), entry(1, texture), entry(2, texture)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("exposure"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |name: &str, targets: &[Option<wgpu::ColorTargetState>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("exposure"),
                layout: Some(&pipeline_layout),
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
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            add: pipeline("add", &[Some(LIGHT.into())]),
            develop: pipeline("develop", &[Some(format.into()), Some(LIGHT.into())]),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("exposure"),
                size: 16 + 16 * AREAS as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            layout,
            sum: Pair::new(device, size),
            kept: Pair::new(device, size),
            count: 0,
            known: false,
        }
    }

    fn pass(
        &self,
        device: &wgpu::Device,
        commands: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        read: [&wgpu::TextureView; 2],
        write: &[&wgpu::TextureView],
    ) {
        let texture = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("exposure"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                texture(1, read[0]),
                texture(2, read[1]),
            ],
        });
        let targets: Vec<_> = write
            .iter()
            .map(|&view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let mut pass = commands.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("exposure"),
            color_attachments: &targets,
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Add the picture in `target`. The last one of a video frame, which comes with the weight
    /// of the frame before, leaves the mean of all in `target`. The frame before does not show
    /// through in the `sharp` areas.
    pub fn expose(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        last: Option<f64>,
        sharp: &[egui::Rect],
    ) {
        if self.count == 0 && last == Some(0.0) {
            self.known = false;
            return;
        }
        let set = |count: u32, weight: f64| {
            let sharp = &sharp[..sharp.len().min(AREAS)];
            let mut words = vec![count as f32, weight as f32, sharp.len() as f32, 0.0];
            for area in sharp {
                let ends = [area.left(), area.top(), area.right(), area.bottom()];
                words.extend(ends.map(f32::round));
            }
            queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&words));
        };
        let run = |work: &dyn Fn(&mut wgpu::CommandEncoder)| {
            let mut commands = device.create_command_encoder(&Default::default());
            work(&mut commands);
            queue.submit([commands.finish()]);
        };
        set(self.count, 0.0);
        run(&|commands| {
            let read = [target, self.sum.old()];
            self.pass(device, commands, &self.add, read, &[self.sum.new_one()]);
        });
        self.sum.now = 1 - self.sum.now;
        self.count += 1;
        let Some(weight) = last else {
            return;
        };
        set(self.count, if self.known { weight } else { 0.0 });
        run(&|commands| {
            let read = [self.kept.old(), self.sum.old()];
            let write = [target, self.kept.new_one()];
            self.pass(device, commands, &self.develop, read, &write);
        });
        self.kept.now = 1 - self.kept.now;
        (self.count, self.known) = (0, true);
    }
}
