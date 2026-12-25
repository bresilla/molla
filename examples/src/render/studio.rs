use crate::render::draw::{Camera, Triangle};
use eframe::{egui, egui_wgpu, wgpu};
use wgpu::util::DeviceExt;

#[allow(dead_code)]
#[path = "studio_vapor.rs"]
mod vapor;
#[allow(unused_imports)]
pub use vapor::paint as paint_vapor;

#[allow(dead_code)]
#[path = "studio_spray.rs"]
mod spray;
#[allow(unused_imports)]
pub use spray::paint as paint_spray;

#[allow(dead_code)]
#[path = "studio_plume.rs"]
mod plume;
#[allow(unused_imports)]
pub use plume::{PlumeBillboard, paint as paint_plume, paint_slot as paint_plume_slot};

#[path = "studio_foliage.rs"]
mod foliage;

#[path = "studio_leaves.rs"]
pub(crate) mod leaves;
pub(crate) use leaves::LeafInstance;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
    uv: [f32; 2],
}

fn copy_to_mapped(destination: &mut wgpu::BufferViewMut, source: &[u8]) {
    assert_eq!(destination.len(), source.len());
    let (blocks, tail) = source.as_chunks::<256>();
    let (mapped, mut remainder) = destination.slice(..).into_chunks::<256>();
    for (block, bytes) in mapped.into_iter().zip(blocks) {
        block.write(*bytes);
    }
    remainder.copy_from_slice(tail);
}

/// Vertex buffer written through a staging belt whose chunks are as large as the buffer, so
/// every upload fits a recalled chunk.
struct MeshUpload {
    vertices: wgpu::Buffer,
    capacity: u64,
    belt: wgpu::util::StagingBelt,
}

impl MeshUpload {
    fn new(device: &wgpu::Device, capacity: u64) -> Self {
        Self {
            vertices: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("studio mesh"),
                size: capacity,
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            capacity,
            belt: wgpu::util::StagingBelt::new(device.clone(), capacity),
        }
    }

    /// Write `bytes` to the start of the vertex buffer, growing it and the belt to the next
    /// power of two when they do not fit.
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) {
        if bytes.len() as u64 > self.capacity {
            *self = Self::new(device, (bytes.len() as u64).next_power_of_two());
        }
        let Some(size) = wgpu::BufferSize::new(bytes.len() as u64) else {
            return;
        };
        let mut commands = device.create_command_encoder(&Default::default());
        let mut upload = self
            .belt
            .write_buffer(&mut commands, &self.vertices, 0, size);
        copy_to_mapped(&mut upload, bytes);
        drop(upload);
        self.belt.finish();
        queue.submit([commands.finish()]);
        self.belt.recall();
    }
}

/// Depth bias of the floor pass: the floor loses depth ties to anything drawn on or just above
/// it, by a margin that grows with depth as the depth buffer's resolution does.
const FLOOR_BIAS: wgpu::DepthBiasState = wgpu::DepthBiasState {
    constant: 64,
    slope_scale: 4.0,
    clamp: 0.0,
};

struct Renderer {
    pipeline: wgpu::RenderPipeline,
    floor_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    shadow: wgpu::TextureView,
    mesh: MeshUpload,
    uniform: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    shadow_bindings: wgpu::BindGroup,
    leaf_pipeline: wgpu::RenderPipeline,
    leaf_shadow_pipeline: wgpu::RenderPipeline,
    leaf_bindings: wgpu::BindGroup,
    leaf_shadow_bindings: wgpu::BindGroup,
    leaf_mesh: wgpu::Buffer,
    leaf_mesh_vertices: u32,
    leaf_instances: wgpu::Buffer,
    leaf_capacity: u64,
    // Secondary viewport slot (slot = 1) for simultaneous split-screen 3D rendering!
    secondary_shadow: wgpu::TextureView,
    secondary_vertices: wgpu::Buffer,
    secondary_uniform: wgpu::Buffer,
    secondary_bindings: wgpu::BindGroup,
    secondary_shadow_bindings: wgpu::BindGroup,
    secondary_capacity: u64,
}

struct Nature {
    textures: foliage::Textures,
    leaf_sampler: wgpu::Sampler,
    bark_sampler: wgpu::Sampler,
}

impl Nature {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let sampler = |label, address_mode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: address_mode,
                address_mode_v: address_mode,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: 8,
                ..Default::default()
            })
        };
        Self {
            textures: foliage::load(device, queue),
            leaf_sampler: sampler("leaf filtering", wgpu::AddressMode::ClampToEdge),
            bark_sampler: sampler("bark filtering", wgpu::AddressMode::Repeat),
        }
    }
}

fn material_texture(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let images = vec![image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])); 2];
    let width = images.iter().map(|i| i.width()).max().unwrap();
    let height = images.iter().map(|i| i.height()).max().unwrap();
    let levels = width.max(height).ilog2() + 1;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("material albedo"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: images.len() as u32,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (layer, image) in images.into_iter().enumerate() {
        let mut image =
            image::imageops::resize(&image, width, height, image::imageops::FilterType::Triangle);
        for level in 0..levels {
            let (w, h) = image.dimensions();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                image.as_raw(),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            image = image::imageops::resize(
                &image,
                (w / 2).max(1),
                (h / 2).max(1),
                image::imageops::FilterType::Triangle,
            );
        }
    }
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// Group 0 of the shaded surface pipelines: camera, shadow map, materials and foliage.
fn surface_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty,
        count: None,
    };
    let array = |binding| {
        entry(
            binding,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
        )
    };
    let filter = |binding| {
        entry(
            binding,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        )
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("studio lighting and surfaces"),
        entries: &[
            entry(
                0,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            entry(
                1,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            entry(
                2,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            ),
            array(3),
            filter(4),
            array(5),
            array(6),
            array(7),
            array(8),
            filter(9),
            filter(10),
        ],
    })
}

fn bindings(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    shadow: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    texture: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    nature: &Nature,
) -> wgpu::BindGroup {
    let view = |binding, view| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    };
    let filter = |binding, sampler| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Sampler(sampler),
    };
    let t = &nature.textures;
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("studio lighting and surfaces"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(shadow),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(texture),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            view(5, &t.leaf_color),
            view(6, &t.leaf_normal),
            view(7, &t.bark_color),
            view(8, &t.bark_normal),
            filter(9, &nature.leaf_sampler),
            filter(10, &nature.bark_sampler),
        ],
    })
}

pub fn initialize(state: &egui_wgpu::RenderState) {
    vapor::initialize(state);
    spray::initialize(state);
    plume::initialize(state);
    let device = &state.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Cable Lab studio"),
        source: wgpu::ShaderSource::Wgsl(include_str!("studio.wgsl").into()),
    });
    let attributes =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x2];
    let vertices = [wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &attributes,
    }];
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("studio camera"),
        contents: &[0; 80],
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let shadow = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("studio shadows"),
            size: wgpu::Extent3d {
                width: 2048,
                height: 2048,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("studio shadow filtering"),
        compare: Some(wgpu::CompareFunction::LessEqual),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let surfaces = surface_layout(device);
    let shaded_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("studio shaded surfaces"),
        bind_group_layouts: &[Some(&surfaces)],
        immediate_size: 0,
    });
    let shaded = |label, bias| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&shaded_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &vertices,
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias,
            }),
            multisample: wgpu::MultisampleState {
                count: 4,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: state.target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let pipeline = shaded("studio shaded surfaces", wgpu::DepthBiasState::default());
    let floor_pipeline = shaded("studio floor", FLOOR_BIAS);
    let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("studio shadow depth"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("shadow_vertex"),
            compilation_options: Default::default(),
            buffers: &vertices,
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    });
    let shadow_bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("studio shadow camera"),
        layout: &shadow_pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }],
    });
    let material_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("material filtering"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    let material = material_texture(device, &state.queue);
    let nature = Nature::new(device, &state.queue);
    let bindings = bindings(
        device,
        &surfaces,
        &uniform,
        &shadow,
        &sampler,
        &material,
        &material_sampler,
        &nature,
    );
    let [leaf_pipeline, leaf_shadow_pipeline] =
        leaves::pipelines(device, &shader, state.target_format);
    let leaf_shadow_bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("leaf shadow camera"),
        layout: &leaf_shadow_pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }],
    });
    let leaf_bindings = self::bindings(
        device,
        &leaf_pipeline.get_bind_group_layout(0),
        &uniform,
        &shadow,
        &sampler,
        &material,
        &material_sampler,
        &nature,
    );
    let leaf_shape = leaves::mesh();
    let leaf_mesh = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("canonical leaf"),
        contents: bytemuck::cast_slice(&leaf_shape),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let leaf_capacity = 1 << 20;
    let leaf_instances = leaf_instance_buffer(device, leaf_capacity);
    let mesh = MeshUpload::new(device, 4 * 1024 * 1024);
    let secondary_capacity = 2 * 1024 * 1024;
    let secondary_vertices = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("studio mesh slot 1"),
        size: secondary_capacity,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let secondary_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("studio camera slot 1"),
        contents: &[0; 80],
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let secondary_shadow = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("studio shadows slot 1"),
            size: wgpu::Extent3d {
                width: 1024,
                height: 1024,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let secondary_shadow_bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("studio shadow camera slot 1"),
        layout: &shadow_pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: secondary_uniform.as_entire_binding(),
        }],
    });
    let secondary_bindings = self::bindings(
        device,
        &surfaces,
        &secondary_uniform,
        &secondary_shadow,
        &sampler,
        &material,
        &material_sampler,
        &nature,
    );
    state.renderer.write().callback_resources.insert(Renderer {
        pipeline,
        floor_pipeline,
        shadow_pipeline,
        shadow,
        mesh,
        uniform,
        bindings,
        shadow_bindings,
        leaf_pipeline,
        leaf_shadow_pipeline,
        leaf_bindings,
        leaf_shadow_bindings,
        leaf_mesh,
        leaf_mesh_vertices: leaf_shape.len() as u32,
        leaf_instances,
        leaf_capacity,
        secondary_shadow,
        secondary_vertices,
        secondary_uniform,
        secondary_bindings,
        secondary_shadow_bindings,
        secondary_capacity,
    });
}

fn leaf_instance_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("leaf instances"),
        size,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Triangles lying within this height of y = 0 are ground marks: drawn and shadowed, but kept
/// out of the shadow map so they do not shadow themselves (m).
const GROUND_LAYER: f64 = 0.01;

/// Move ground marks behind the shadow casters, keeping both in order; returns the caster count.
fn casters_first(triangles: &mut Vec<Triangle>) -> usize {
    let (casters, marks): (Vec<_>, Vec<_>) = std::mem::take(triangles)
        .into_iter()
        .partition(|t| t.p.iter().any(|p| p.y.abs() > GROUND_LAYER));
    let count = casters.len();
    *triangles = casters;
    triangles.extend(marks);
    count
}

struct Frame {
    slot: usize,
    vertices: Vec<Vertex>,
    /// Vertices drawn into the shadow map, from the start.
    shadow_vertices: u32,
    /// First vertex of the floor, drawn with the floor depth bias.
    floor_start: u32,
    camera: [[f32; 4]; 5],
    leaves: Vec<LeafInstance>,
}

pub fn paint(painter: &egui::Painter, camera: &Camera, rect: egui::Rect, triangles: Vec<Triangle>) {
    paint_leaves(painter, camera, rect, triangles, Vec::new());
}

/// Paint triangles in vacuum/space mode (no ground plane, crisp orbital sun +
/// Earthshine lighting, and optional emissive thruster plume material >= 14).
#[allow(dead_code)]
pub fn paint_space(
    painter: &egui::Painter,
    camera: &Camera,
    rect: egui::Rect,
    triangles: Vec<Triangle>,
) {
    paint_internal(painter, camera, rect, triangles, Vec::new(), true, 0, 3.0);
}

/// Paint triangles in vacuum/space mode into a specific viewport slot (`0` or `1`)
/// so two simultaneous split-screen 3D viewports render cleanly in the same frame!
#[allow(dead_code)]
pub fn paint_space_slot(
    painter: &egui::Painter,
    camera: &Camera,
    rect: egui::Rect,
    triangles: Vec<Triangle>,
    slot: usize,
) {
    paint_internal(
        painter,
        camera,
        rect,
        triangles,
        Vec::new(),
        true,
        slot.min(1),
        3.0,
    );
}

/// Paint triangles and instanced leaves in one shaded and shadowed pass.
pub fn paint_leaves(
    painter: &egui::Painter,
    camera: &Camera,
    rect: egui::Rect,
    triangles: Vec<Triangle>,
    leaves: Vec<LeafInstance>,
) {
    paint_internal(painter, camera, rect, triangles, leaves, false, 0, 3.0);
}

/// Paint triangles on the gallery floor: metre checker tiles with grid lines.
#[allow(dead_code)]
pub fn paint_gallery(
    painter: &egui::Painter,
    camera: &Camera,
    rect: egui::Rect,
    triangles: Vec<Triangle>,
) {
    paint_internal(painter, camera, rect, triangles, Vec::new(), false, 0, 16.0);
}

#[allow(clippy::too_many_arguments)]
fn paint_internal(
    painter: &egui::Painter,
    camera: &Camera,
    rect: egui::Rect,
    mut triangles: Vec<Triangle>,
    leaves: Vec<LeafInstance>,
    space: bool,
    slot: usize,
    ground_material: f32,
) {
    use molla_math::Vec3;
    let casters = casters_first(&mut triangles);
    let shadow_vertices = (casters * 3) as u32;
    let shadow_extent = triangles
        .iter()
        .filter(|t| {
            t.material < 3.0 || (t.material >= 10.0 && (t.material < 13.8 || t.material > 14.5))
        })
        .flat_map(|t| t.p)
        .map(|p| (p - if space { Vec3::ZERO } else { Vec3::Y }).length() as f32 + 0.5)
        .fold(3.5_f32, f32::max);
    let floor_start = (triangles.len() * 3) as u32;
    if !space {
        let ground = [
            Vec3::new(-100.0, -0.001, -100.0),
            Vec3::new(-100.0, -0.001, 100.0),
            Vec3::new(100.0, -0.001, 100.0),
            Vec3::new(100.0, -0.001, -100.0),
        ];
        for ids in [[0, 1, 2], [0, 2, 3]] {
            triangles.push(Triangle {
                p: ids.map(|i| ground[i]),
                color: egui::Color32::from_rgb(65, 75, 90),
                material: ground_material,
                surface: None,
            });
        }
    }
    let mut vertices = Vec::with_capacity(triangles.len() * 3);
    for triangle in triangles {
        let normal = (triangle.p[1] - triangle.p[0])
            .cross(triangle.p[2] - triangle.p[0])
            .normalize_or_zero()
            .to_array()
            .map(|v| v as f32);
        let color = [
            triangle.color.r() as f32 / 255.0,
            triangle.color.g() as f32 / 255.0,
            triangle.color.b() as f32 / 255.0,
            triangle.material,
        ];
        vertices.extend((0..3).map(|i| {
            Vertex {
                position: triangle.p[i].to_array().map(|v| v as f32),
                normal: triangle
                    .surface
                    .map_or(normal, |s| s.normals[i].to_array().map(|v| v as f32)),
                color,
                uv: triangle.surface.map_or([0.0; 2], |s| s.uv[i]),
            }
        }));
    }
    let (eye, ray) = camera.ray(rect.center(), rect);
    let forward = -ray;
    let right = Vec3::Y.cross(forward).normalize();
    let up = forward.cross(right);
    let vector = |v: Vec3| [v.x as f32, v.y as f32, v.z as f32, 0.0];
    painter.add(egui_wgpu::Callback::new_paint_callback(
        rect,
        Frame {
            slot,
            vertices,
            shadow_vertices,
            floor_start,
            leaves,
            camera: [
                vector(eye),
                vector(right),
                vector(up),
                vector(forward),
                [
                    2.5 * rect.height() / rect.width(),
                    if space { 1.0 } else { 0.0 },
                    0.0,
                    shadow_extent,
                ],
            ],
        },
    ));
}

impl egui_wgpu::CallbackTrait for Frame {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let renderer = resources.get_mut::<Renderer>().unwrap();
        if self.slot == 1 {
            let bytes = bytemuck::cast_slice(&self.vertices);
            if bytes.len() as u64 > renderer.secondary_capacity {
                renderer.secondary_capacity = (bytes.len() as u64).next_power_of_two();
                renderer.secondary_vertices = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("studio mesh slot 1"),
                    size: renderer.secondary_capacity,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            if !bytes.is_empty() {
                queue.write_buffer(&renderer.secondary_vertices, 0, bytes);
            }
            queue.write_buffer(
                &renderer.secondary_uniform,
                0,
                bytemuck::cast_slice(&self.camera),
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("studio shadows slot 1"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &renderer.secondary_shadow,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&renderer.shadow_pipeline);
            pass.set_bind_group(0, &renderer.secondary_shadow_bindings, &[]);
            pass.set_vertex_buffer(0, renderer.secondary_vertices.slice(..));
            pass.draw(0..self.shadow_vertices, 0..1);
            return Vec::new();
        }
        let bytes = bytemuck::cast_slice(&self.vertices);
        renderer.mesh.upload(device, queue, bytes);
        let leaf_bytes: &[u8] = bytemuck::cast_slice(&self.leaves);
        if leaf_bytes.len() as u64 > renderer.leaf_capacity {
            renderer.leaf_capacity = (leaf_bytes.len() as u64).next_power_of_two();
            renderer.leaf_instances = leaf_instance_buffer(device, renderer.leaf_capacity);
        }
        if !leaf_bytes.is_empty() {
            queue.write_buffer(&renderer.leaf_instances, 0, leaf_bytes);
        }
        queue.write_buffer(&renderer.uniform, 0, bytemuck::cast_slice(&self.camera));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("studio shadows"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &renderer.shadow,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&renderer.shadow_pipeline);
        pass.set_bind_group(0, &renderer.shadow_bindings, &[]);
        pass.set_vertex_buffer(0, renderer.mesh.vertices.slice(..));
        pass.draw(0..self.shadow_vertices, 0..1);
        if !self.leaves.is_empty() {
            pass.set_pipeline(&renderer.leaf_shadow_pipeline);
            pass.set_bind_group(0, &renderer.leaf_shadow_bindings, &[]);
            pass.set_vertex_buffer(0, renderer.leaf_mesh.slice(..));
            pass.set_vertex_buffer(1, renderer.leaf_instances.slice(..));
            pass.draw(0..renderer.leaf_mesh_vertices, 0..self.leaves.len() as u32);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let renderer = resources.get::<Renderer>().unwrap();
        let (bindings, vertices) = if self.slot == 1 {
            (&renderer.secondary_bindings, &renderer.secondary_vertices)
        } else {
            (&renderer.bindings, &renderer.mesh.vertices)
        };
        pass.set_bind_group(0, bindings, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_pipeline(&renderer.pipeline);
        pass.draw(0..self.floor_start, 0..1);
        pass.set_pipeline(&renderer.floor_pipeline);
        pass.draw(self.floor_start..self.vertices.len() as u32, 0..1);
        if self.slot == 0 && !self.leaves.is_empty() {
            pass.set_pipeline(&renderer.leaf_pipeline);
            pass.set_bind_group(0, &renderer.leaf_bindings, &[]);
            pass.set_vertex_buffer(0, renderer.leaf_mesh.slice(..));
            pass.set_vertex_buffer(1, renderer.leaf_instances.slice(..));
            pass.draw(0..renderer.leaf_mesh_vertices, 0..self.leaves.len() as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vulkan() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            flags: wgpu::InstanceFlags::default(),
            backend_options: Default::default(),
            memory_budget_thresholds: Default::default(),
            display: None,
        });
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        pollster::block_on(adapter.request_device(&Default::default())).unwrap()
    }

    fn wait(device: &wgpu::Device) {
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .unwrap();
    }

    /// Chunk count of `belt` from its debug listing of active, closed and free chunks.
    fn chunks(belt: &wgpu::util::StagingBelt) -> usize {
        let text = format!("{belt:?}");
        ["active_chunks: ", "closed_chunks: ", "free_chunks: "]
            .iter()
            .map(|key| {
                let rest = &text[text.find(key).unwrap() + key.len()..];
                let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap();
                rest[..end].parse::<usize>().unwrap()
            })
            .sum()
    }

    #[test]
    fn ground_marks_follow_the_shadow_casters_in_order() {
        use molla_math::Vec3;
        let at = |y: f64, tag: u8| Triangle {
            p: [Vec3::new(0.0, y, 0.0), Vec3::X, Vec3::Z].map(|p| p.with_y(y)),
            color: egui::Color32::from_gray(tag),
            material: 0.0,
            surface: None,
        };
        let mut triangles = vec![
            at(0.0, 1),
            at(0.5, 2),
            at(GROUND_LAYER, 3),
            at(-0.2, 4),
            at(0.005, 5),
        ];
        assert_eq!(casters_first(&mut triangles), 2);
        let tags: Vec<u8> = triangles.iter().map(|t| t.color.r()).collect();
        assert_eq!(tags, [2, 4, 1, 3, 5]);
    }

    /// Pixels of a frame where the floor shows and where a red decal shows, for 2 m decal tiles
    /// at y = 0 covering the floor, seen from a low camera `distance` away.
    fn floor_through_decals(distance: f64) -> (usize, usize) {
        use crate::render::video_capture::Capture;
        use molla_math::Vec3;
        let dir = std::env::temp_dir().join(format!("molla-decal-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let still = dir.join("decal.png");
        let mut capture = Capture::new(&dir.join("decal.mp4")).unwrap();
        let tiles = || {
            let mut out = Vec::new();
            for i in -50..50 {
                for k in -50..50 {
                    let at = |x: i32, z: i32| Vec3::new(2.0 * x as f64, 0.0, 2.0 * z as f64);
                    let q = [at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)];
                    for ids in [[0, 1, 2], [0, 2, 3]] {
                        out.push(Triangle {
                            p: ids.map(|j| q[j]),
                            color: egui::Color32::from_rgb(220, 40, 30),
                            material: 0.0,
                            surface: None,
                        });
                    }
                }
            }
            out
        };
        let camera = Camera {
            yaw: 0.3,
            pitch: 0.06,
            distance,
            target: Vec3::ZERO,
        };
        for _ in 0..2 {
            capture
                .frame(
                    |ui| paint(ui.painter(), &camera, ui.max_rect(), tiles()),
                    Some(&still),
                )
                .unwrap();
        }
        capture.finish().unwrap();
        let image = image::open(&still).unwrap().to_rgba8();
        std::fs::remove_dir_all(&dir).unwrap();
        image.pixels().fold((0, 0), |(floor, decal), p| {
            let [r, g, b, _] = p.0.map(i32::from);
            (
                floor + usize::from(b > r && b > 16),
                decal + usize::from(r > g + b),
            )
        })
    }

    #[test]
    #[ignore = "requires Vulkan and ffmpeg; far ground decal frame"]
    fn ground_decals_win_the_depth_test_over_the_floor_from_far_away() {
        for distance in [8.0, 40.0, 80.0] {
            let (floor, decal) = floor_through_decals(distance);
            println!("camera {distance} m: floor {floor} px, decal {decal} px");
            assert!(decal > 100_000, "decal {decal} px at {distance} m");
            assert!(
                floor * 10_000 < decal,
                "floor {floor} px through {decal} px at {distance} m"
            );
        }
    }

    #[test]
    #[ignore = "requires Vulkan; renderer upload chunks"]
    fn mesh_uploads_that_grow_every_frame_reuse_a_bounded_set_of_chunks() {
        let (device, queue) = vulkan();
        let mut mesh = MeshUpload::new(&device, 1 << 20);
        let mut last = Vec::new();
        for frame in 0..48u32 {
            last = (0..(1 << 20) + 4096 * (frame as usize + 1))
                .map(|i| (i * 31 + frame as usize) as u8)
                .collect();
            mesh.upload(&device, &queue, &last);
            wait(&device);
        }
        assert!(chunks(&mesh.belt) <= 2, "{:?}", mesh.belt);
        let target = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("studio mesh test readback"),
            size: last.len() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&mesh.vertices, 0, &target, 0, last.len() as u64);
        queue.submit([encoder.finish()]);
        target
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        wait(&device);
        assert!(*target.slice(..).get_mapped_range() == *last);
    }

    #[test]
    #[ignore = "requires Vulkan; renderer upload readback"]
    fn bounded_renderer_upload_preserves_partial_blocks_and_large_meshes() {
        let (device, queue) = vulkan();
        for len in [4, 128, 256, 260, 65540, 2_000_012, 32_000_012] {
            let expected: Vec<u8> = (0..len).map(|i| (i * 163 + i / 251) as u8).collect();
            let source = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("studio upload test source"),
                size: len as u64,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            });
            let target = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("studio upload test readback"),
                size: len as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let start = std::time::Instant::now();
            source
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(&expected);
            let bulk_ms = start.elapsed().as_secs_f64() * 1000.0;
            let start = std::time::Instant::now();
            copy_to_mapped(&mut source.slice(..).get_mapped_range_mut(), &expected);
            println!(
                "studio {len} bytes: bulk {bulk_ms:.3} ms, bounded {:.3} ms",
                start.elapsed().as_secs_f64() * 1000.0
            );
            source.unmap();
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&source, 0, &target, 0, len as u64);
            queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            target
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(30)),
                })
                .unwrap();
            rx.recv().unwrap().unwrap();
            assert_eq!(&*target.slice(..).get_mapped_range(), expected.as_slice());
            target.unmap();
        }
    }
}
