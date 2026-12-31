use crate::render::draw::{Camera, Triangle};
use eframe::{egui, egui_wgpu, wgpu};
use molla_math::Vec3;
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

#[path = "studio_grains.rs"]
pub(crate) mod grains;
pub(crate) use grains::{Grain, WET};

#[path = "studio_occlusion.rs"]
mod occlusion;

#[cfg(test)]
#[path = "studio_shaders.rs"]
mod shaders;

const SHADER: &str = include_str!("studio.wgsl");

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

/// What everything but the instanced leaves needs to bind for shading.
struct Materials {
    layout: wgpu::BindGroupLayout,
    leaf_layout: wgpu::BindGroupLayout,
    shadow_sampler: wgpu::Sampler,
    albedo: wgpu::TextureView,
    sampler: wgpu::Sampler,
    nature: Nature,
}

/// One viewport: its camera, mesh and shadow map. Two let a split screen draw in one frame.
struct Slot {
    uniform: wgpu::Buffer,
    mesh: MeshUpload,
    grains: MeshUpload,
    shadow: wgpu::TextureView,
    bindings: wgpu::BindGroup,
    leaf_bindings: wgpu::BindGroup,
    shadow_bindings: wgpu::BindGroup,
    leaf_shadow_bindings: wgpu::BindGroup,
}

struct Renderer {
    pipeline: wgpu::RenderPipeline,
    floor_pipeline: wgpu::RenderPipeline,
    backdrop_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    leaf_pipeline: wgpu::RenderPipeline,
    leaf_shadow_pipeline: wgpu::RenderPipeline,
    grain_pipeline: wgpu::RenderPipeline,
    grain_shadow_pipeline: wgpu::RenderPipeline,
    leaf_mesh: wgpu::Buffer,
    leaf_mesh_vertices: u32,
    leaf_instances: wgpu::Buffer,
    leaf_capacity: u64,
    materials: Materials,
    /// Ambient occlusion of slot 0.
    occlusion: occlusion::Occlusion,
    slots: [Slot; 2],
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
            entry(
                11,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
        ],
    })
}

fn bindings(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    shadow: &wgpu::TextureView,
    visibility: &wgpu::TextureView,
    materials: &Materials,
) -> wgpu::BindGroup {
    let view = |binding, view| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    };
    let filter = |binding, sampler| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Sampler(sampler),
    };
    let nature = &materials.nature;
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
                resource: wgpu::BindingResource::Sampler(&materials.shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&materials.albedo),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&materials.sampler),
            },
            view(5, &t.leaf_color),
            view(6, &t.leaf_normal),
            view(7, &t.bark_color),
            view(8, &t.bark_normal),
            filter(9, &nature.leaf_sampler),
            filter(10, &nature.bark_sampler),
            view(11, visibility),
        ],
    })
}

/// Texels along each side of the shadow map of a slot.
const SHADOW_SIZE: [u32; 2] = [4096, 2048];

impl Slot {
    fn new(
        device: &wgpu::Device,
        index: usize,
        uniform: wgpu::Buffer,
        materials: &Materials,
        visibility: &wgpu::TextureView,
        [shadow_pipeline, leaf_shadow_pipeline]: [&wgpu::RenderPipeline; 2],
    ) -> Self {
        let shadow = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("studio shadows"),
                size: wgpu::Extent3d {
                    width: SHADOW_SIZE[index],
                    height: SHADOW_SIZE[index],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let camera = |pipeline: &wgpu::RenderPipeline| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("studio shadow camera"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                }],
            })
        };
        let [bindings, leaf_bindings] = [&materials.layout, &materials.leaf_layout]
            .map(|layout| bindings(device, layout, &uniform, &shadow, visibility, materials));
        Self {
            shadow_bindings: camera(shadow_pipeline),
            leaf_shadow_bindings: camera(leaf_shadow_pipeline),
            mesh: MeshUpload::new(device, 4 * 1024 * 1024),
            grains: MeshUpload::new(device, 64 * 1024),
            uniform,
            shadow,
            bindings,
            leaf_bindings,
        }
    }
}

pub fn initialize(state: &egui_wgpu::RenderState) {
    vapor::initialize(state);
    spray::initialize(state);
    plume::initialize(state);
    let device = &state.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Cable Lab studio"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let attributes =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x2];
    let vertices = [wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &attributes,
    }];
    let surfaces = surface_layout(device);
    let shaded_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("studio shaded surfaces"),
        bind_group_layouts: &[Some(&surfaces)],
        immediate_size: 0,
    });
    let shaded =
        |label, entries: [&str; 2], buffers: &[wgpu::VertexBufferLayout], bias, write: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&shaded_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(entries[0]),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: write.then_some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth24Plus,
                    depth_write_enabled: Some(write),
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
                    entry_point: Some(entries[1]),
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
    let surface = ["vertex", "fragment"];
    let level = wgpu::DepthBiasState::default();
    let pipeline = shaded("studio shaded surfaces", surface, &vertices, level, true);
    let grain_buffers = [grains::LAYOUT];
    let entries = ["grain_vertex", "fragment"];
    let grain_pipeline = shaded("studio grains", entries, &grain_buffers, level, true);
    let floor_pipeline = shaded("studio floor", surface, &vertices, FLOOR_BIAS, true);
    let entries = ["backdrop_vertex", "backdrop_fragment"];
    let backdrop_pipeline = shaded("studio backdrop", entries, &[], level, false);
    let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("studio camera"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("studio shadow depth"),
        bind_group_layouts: &[Some(&camera_layout)],
        immediate_size: 0,
    });
    let shadows = |entry, buffers: &[wgpu::VertexBufferLayout<'_>]| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                buffers,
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
        })
    };
    let shadow_pipeline = shadows("shadow_vertex", &vertices);
    let grain_shadow_pipeline = shadows("grain_shadow_vertex", &grain_buffers);
    let [leaf_pipeline, leaf_shadow_pipeline] =
        leaves::pipelines(device, &shader, state.target_format);
    let materials = Materials {
        leaf_layout: leaf_pipeline.get_bind_group_layout(0),
        layout: surfaces,
        shadow_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("studio shadow filtering"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        }),
        albedo: material_texture(device, &state.queue),
        sampler: device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material filtering"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        }),
        nature: Nature::new(device, &state.queue),
    };
    let [first, second] = [0, 1].map(|_| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("studio camera"),
            size: std::mem::size_of::<View>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let occlusion = occlusion::Occlusion::new(device, &shader, &vertices, &first, &camera_layout);
    let mut index = 0;
    let slots = [first, second].map(|uniform| {
        let shadows = [&shadow_pipeline, &leaf_shadow_pipeline];
        let visibility = occlusion.visibility();
        let slot = Slot::new(device, index, uniform, &materials, visibility, shadows);
        index += 1;
        slot
    });
    let leaf_shape = leaves::mesh();
    let leaf_mesh = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("canonical leaf"),
        contents: bytemuck::cast_slice(&leaf_shape),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let leaf_capacity = 1 << 20;
    state.renderer.write().callback_resources.insert(Renderer {
        pipeline,
        floor_pipeline,
        backdrop_pipeline,
        shadow_pipeline,
        leaf_pipeline,
        leaf_shadow_pipeline,
        grain_pipeline,
        grain_shadow_pipeline,
        leaf_mesh,
        leaf_mesh_vertices: leaf_shape.len() as u32,
        leaf_instances: leaf_instance_buffer(device, leaf_capacity),
        leaf_capacity,
        materials,
        occlusion,
        slots,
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

/// Triangles lying within this height of the floor are ground marks: drawn and shadowed, but
/// kept out of the shadow map so they do not shadow themselves (m).
const GROUND_LAYER: f64 = 0.01;

/// Surfaces that emit light: they cast no shadow and do not darken what is around them.
pub fn emissive(material: f32) -> bool {
    (13.8..14.5).contains(&material)
}

/// Order triangles as shadow casters, marks on the floor at `height`, then emissive surfaces, each
/// kind in its own order; returns the number of casters and of casters and marks together.
fn casters_first(triangles: &mut Vec<Triangle>, height: f64) -> [usize; 2] {
    let (solid, glowing): (Vec<_>, Vec<_>) = std::mem::take(triangles)
        .into_iter()
        .partition(|t| !emissive(t.material));
    let (casters, marks): (Vec<_>, Vec<_>) = solid.into_iter().partition(|t| {
        t.material != TILES && t.p.iter().any(|p| (p.y - height).abs() > GROUND_LAYER)
    });
    let counts = [casters.len(), casters.len() + marks.len()];
    *triangles = casters;
    triangles.extend(marks);
    triangles.extend(glowing);
    counts
}

/// Direction towards the key light of [`paint`].
const SUN: Vec3 = Vec3::new(-0.4304, 0.7652, 0.4783);

/// Direction towards a studio key light set up for `camera`: high, to the left of the lens.
pub fn key_light(camera: &Camera) -> Vec3 {
    let azimuth = camera.yaw - 0.80;
    let elevation: f64 = 0.88;
    Vec3::new(
        azimuth.sin() * elevation.cos(),
        elevation.sin(),
        azimuth.cos() * elevation.cos(),
    )
}

/// Placement of the orthographic shadow map.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ShadowFit {
    centre: Vec3,
    /// Half width of the map (m).
    extent: f64,
    /// Half depth of the map along the light (m).
    depth: f64,
}

impl ShadowFit {
    /// Cover the `casters` and `grains`, or the part of them near the camera target when they reach farther
    /// than twice the camera distance. The width moves in steps of 2^(1/4) and the centre in
    /// whole texels, so the shadow edges hold still while the scene moves.
    fn new(
        casters: &[Triangle],
        grains: &[Grain],
        camera: &Camera,
        sun: Vec3,
        texels: u32,
        margin: f64,
    ) -> Self {
        let balls = grains.iter().map(|g| {
            (
                Vec3::from_array(g.position.map(f64::from)),
                f64::from(g.radius),
            )
        });
        let corners = casters.iter().flat_map(|t| t.p).map(|p| (p, 0.0));
        let points = || {
            corners
                .clone()
                .chain(balls.clone())
                .filter(|(p, _)| p.is_finite())
        };
        let (low, high) = points().fold(
            (Vec3::splat(f64::INFINITY), Vec3::splat(f64::NEG_INFINITY)),
            |(low, high), (p, r)| (low.min(p - Vec3::splat(r)), high.max(p + Vec3::splat(r))),
        );
        if !low.is_finite() {
            return Self {
                centre: camera.target,
                extent: camera.distance,
                depth: camera.distance,
            };
        }
        let middle = (low + high) * 0.5;
        let radius = |c: Vec3| points().map(|(p, r)| p.distance(c) + r).fold(0.0, f64::max);
        let all = radius(middle) + margin;
        let near = 2.0 * camera.distance;
        let pull = ((all - near) / (0.5 * near)).clamp(0.0, 1.0);
        let centre = middle.lerp(camera.target, pull);
        let extent = all.min(near).max(1e-3);
        let extent = ((extent.log2() * 4.0).ceil() * 0.25).exp2();
        let right = Vec3::Y.cross(sun).normalize();
        let up = sun.cross(right);
        let texel = 2.0 * extent / f64::from(texels);
        let snap = |axis: Vec3| axis * ((centre.dot(axis) / texel).round() * texel);
        let centre = snap(right) + snap(up) + sun * centre.dot(sun);
        let depth = points()
            .map(|(p, r)| (p - centre).dot(sun).abs() + r)
            .fold(0.0, f64::max);
        Self {
            centre,
            extent,
            depth: depth.max(extent) * 1.02,
        }
    }
}

/// Uniform block of `studio.wgsl`, `Camera` there; the shaders beside it read its first rows.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct View {
    eye: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    forward: [f32; 4],
    projection: [f32; 4],
    light: [f32; 4],
    /// Ambient occlusion on (1) or off (0).
    occluded: f32,
    /// Half depth of the shadow map (m).
    shadow_depth: f32,
    /// Camera distance (m).
    distance: f32,
    unused: f32,
    sun: [f32; 4],
    viewport: [f32; 4],
    tiles: [f32; 4],
    fog: [f32; 4],
}

/// Tiled ground of a studio view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floor {
    /// Width of a group of four by four tiles (m).
    pub tile: f64,
    /// Where the world origin lies in drawn coordinates: the tiles are fixed to it.
    pub origin: Vec3,
    /// Lay the level floor at the height of `origin`.
    pub level: bool,
    /// Fog around a place of the scene.
    pub fog: Option<Fog>,
}

/// Fog that hides things by their distance from `centre`, as whoever stands there sees them;
/// glowing marks stay clear of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fog {
    pub centre: Vec3,
    /// Distance over which light keeps 5 % of its strength (m).
    pub visibility: f64,
}

impl Floor {
    /// Level floor at y = 0, its tile groups sized to the distance of `camera`.
    pub fn for_view(camera: &Camera) -> Self {
        Self {
            tile: match camera.distance {
                d if d < 1.2 => tile::TABLE_TOP,
                d if d < 9.0 => tile::ROBOT,
                _ => tile::VEHICLE,
            },
            origin: Vec3::ZERO,
            level: true,
            fog: None,
        }
    }
}

/// Widths of a tile group (m) by the scale of a scene.
pub mod tile {
    pub const TABLE_TOP: f64 = 0.1;
    pub const ROBOT: f64 = 1.0;
    pub const VEHICLE: f64 = 4.0;
}

struct Frame {
    slot: usize,
    vertices: Vec<Vertex>,
    /// Vertices drawn into the shadow map, from the start.
    shadow_vertices: u32,
    /// Vertices that block ambient light, from the start.
    solid_vertices: u32,
    /// First vertex of the floor, drawn with the floor depth bias.
    floor_start: u32,
    rect: egui::Rect,
    view: View,
    leaves: Vec<LeafInstance>,
    grains: Vec<Grain>,
}

/// Paint triangles in the studio, on its tiled floor.
pub fn paint(painter: &egui::Painter, camera: &Camera, rect: egui::Rect, triangles: Vec<Triangle>) {
    let floor = Some(Floor::for_view(camera));
    paint_lit(painter, camera, rect, triangles, SUN, floor, 0);
}

/// [`paint`] with the key light in the direction `sun`, on the ground `floor` or on none, in
/// the viewport `slot` (0 or 1).
pub fn paint_lit(
    painter: &egui::Painter,
    camera: &Camera,
    rect: egui::Rect,
    triangles: Vec<Triangle>,
    sun: Vec3,
    floor: Option<Floor>,
    slot: usize,
) {
    paint_stage(
        painter,
        camera,
        1.0,
        rect,
        triangles,
        Vec::new(),
        Vec::new(),
        sun,
        floor,
        slot.min(1),
    );
}

/// [`paint_lit`] with instanced leaves in one shaded and shadowed pass.
pub fn paint_leaves(
    painter: &egui::Painter,
    camera: &Camera,
    rect: egui::Rect,
    triangles: Vec<Triangle>,
    leaves: Vec<LeafInstance>,
    sun: Vec3,
    floor: Option<Floor>,
) {
    paint_stage(
        painter,
        camera,
        1.0,
        rect,
        triangles,
        leaves,
        Vec::new(),
        sun,
        floor,
        0,
    );
}

/// [`paint_lit`] with leaves and round grains in instanced passes, seen through a lens that shows
/// everything `zoom` times larger.
#[allow(clippy::too_many_arguments)]
pub fn paint_grains(
    painter: &egui::Painter,
    camera: &Camera,
    zoom: f64,
    rect: egui::Rect,
    triangles: Vec<Triangle>,
    leaves: Vec<LeafInstance>,
    grains: Vec<Grain>,
    sun: Vec3,
    floor: Option<Floor>,
) {
    paint_stage(
        painter, camera, zoom, rect, triangles, leaves, grains, sun, floor, 0,
    );
}

/// Material of tiled ground, which receives shadows and casts none.
pub const TILES: f32 = 18.0;

/// Material of tiled blocks, which cast shadows.
pub const TILED: f32 = 18.25;

#[allow(clippy::too_many_arguments)]
fn paint_stage(
    painter: &egui::Painter,
    camera: &Camera,
    zoom: f64,
    rect: egui::Rect,
    mut triangles: Vec<Triangle>,
    leaves: Vec<LeafInstance>,
    grains: Vec<Grain>,
    sun: Vec3,
    floor: Option<Floor>,
    slot: usize,
) {
    let height = floor.map_or(0.0, |floor| floor.origin.y);
    let [casters, solid] = casters_first(&mut triangles, height);
    let margin = if leaves.is_empty() { 0.0 } else { 0.5 };
    let shadow = ShadowFit::new(
        &triangles[..casters],
        &grains,
        camera,
        sun,
        SHADOW_SIZE[slot],
        margin,
    );
    let floor_start = (triangles.len() * 3) as u32;
    if let Some(floor) = floor.filter(|floor| floor.level) {
        let centre = camera.target.with_y(floor.origin.y - 0.001);
        let corner = |x: f64, z: f64| centre + Vec3::new(100.0 * x, 0.0, 100.0 * z);
        let ground = [
            corner(-1.0, -1.0),
            corner(-1.0, 1.0),
            corner(1.0, 1.0),
            corner(1.0, -1.0),
        ];
        for ids in [[0, 1, 2], [0, 2, 3]] {
            triangles.push(Triangle {
                p: ids.map(|i| ground[i]),
                color: egui::Color32::WHITE,
                material: TILES,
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
    let vector = |v: Vec3, w: f64| [v.x as f32, v.y as f32, v.z as f32, w as f32];
    let upright = 2.5 * zoom as f32;
    let aspect = upright * rect.height() / rect.width();
    let occluded = f32::from(u8::from(slot == 0));
    let distance = camera.distance as f32;
    let tiles = floor.map_or([1.0, 0.0, 0.0, 0.0], |floor| {
        [floor.tile, floor.origin.x, floor.origin.y, floor.origin.z].map(|v| v as f32)
    });
    let fog = floor.and_then(|floor| floor.fog).map_or([0.0; 4], |fog| {
        vector(fog.centre, 20.0_f64.ln() / fog.visibility)
    });
    painter.add(egui_wgpu::Callback::new_paint_callback(
        rect,
        Frame {
            slot,
            vertices,
            shadow_vertices: (casters * 3) as u32,
            solid_vertices: (solid * 3) as u32,
            floor_start,
            rect,
            leaves,
            grains,
            view: View {
                eye: vector(eye, 0.0),
                right: vector(right, 0.0),
                up: vector(up, 0.0),
                forward: vector(forward, 0.0),
                projection: [aspect, 0.0, upright, 0.0],
                light: vector(shadow.centre, shadow.extent),
                occluded,
                shadow_depth: shadow.depth as f32,
                distance,
                unused: 0.0,
                sun: vector(sun, 0.0),
                viewport: [0.0; 4],
                tiles,
                fog,
            },
        },
    ));
}

impl Frame {
    fn batch<'a>(&self, slot: &'a Slot) -> grains::Batch<'a> {
        grains::Batch {
            buffer: &slot.grains.vertices,
            vertices: grains::vertex_count(&self.grains),
            count: self.grains.len() as u32,
        }
    }
}

impl egui_wgpu::CallbackTrait for Frame {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let renderer = resources.get_mut::<Renderer>().unwrap();
        let slot = &mut renderer.slots[self.slot];
        let bytes = bytemuck::cast_slice(&self.vertices);
        slot.mesh.upload(device, queue, bytes);
        slot.grains
            .upload(device, queue, bytemuck::cast_slice(&self.grains));
        let leaf_bytes: &[u8] = bytemuck::cast_slice(&self.leaves);
        if leaf_bytes.len() as u64 > renderer.leaf_capacity {
            renderer.leaf_capacity = (leaf_bytes.len() as u64).next_power_of_two();
            renderer.leaf_instances = leaf_instance_buffer(device, renderer.leaf_capacity);
        }
        if !leaf_bytes.is_empty() {
            queue.write_buffer(&renderer.leaf_instances, 0, leaf_bytes);
        }
        let scale = screen.pixels_per_point;
        let mut view = self.view;
        let area = self.rect;
        view.viewport = [area.left(), area.top(), area.width(), area.height()].map(|v| v * scale);
        queue.write_buffer(&slot.uniform, 0, bytemuck::bytes_of(&view));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("studio shadows"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &slot.shadow,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&renderer.shadow_pipeline);
            pass.set_bind_group(0, &slot.shadow_bindings, &[]);
            pass.set_vertex_buffer(0, slot.mesh.vertices.slice(..));
            pass.draw(0..self.shadow_vertices, 0..1);
            pass.set_pipeline(&renderer.grain_shadow_pipeline);
            self.batch(slot).draw(&mut pass);
            if !self.leaves.is_empty() {
                pass.set_pipeline(&renderer.leaf_shadow_pipeline);
                pass.set_bind_group(0, &slot.leaf_shadow_bindings, &[]);
                pass.set_vertex_buffer(0, renderer.leaf_mesh.slice(..));
                pass.set_vertex_buffer(1, renderer.leaf_instances.slice(..));
                pass.draw(0..renderer.leaf_mesh_vertices, 0..self.leaves.len() as u32);
            }
        }
        if view.occluded > 0.5 {
            let fine = if scale >= 2.0 { 0.5 * scale } else { scale };
            let size = [area.width(), area.height()].map(|v| (v * fine).ceil() as u32);
            if renderer.occlusion.resize(device, &slot.uniform, size) {
                let visibility = renderer.occlusion.visibility();
                let bind = |layout| {
                    let materials = &renderer.materials;
                    bindings(
                        device,
                        layout,
                        &slot.uniform,
                        &slot.shadow,
                        visibility,
                        materials,
                    )
                };
                slot.bindings = bind(&renderer.materials.layout);
                slot.leaf_bindings = bind(&renderer.materials.leaf_layout);
            }
            let floor = self.floor_start..self.vertices.len() as u32;
            let solid = [0..self.solid_vertices, floor];
            renderer
                .occlusion
                .record(encoder, &slot.mesh.vertices, &solid, self.batch(slot));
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
        let slot = &renderer.slots[self.slot];
        pass.set_bind_group(0, &slot.bindings, &[]);
        pass.set_vertex_buffer(0, slot.mesh.vertices.slice(..));
        pass.set_pipeline(&renderer.pipeline);
        pass.draw(0..self.floor_start, 0..1);
        pass.set_pipeline(&renderer.floor_pipeline);
        pass.draw(self.floor_start..self.vertices.len() as u32, 0..1);
        pass.set_pipeline(&renderer.grain_pipeline);
        self.batch(slot).draw(pass);
        pass.set_pipeline(&renderer.backdrop_pipeline);
        pass.draw(0..3, 0..1);
        if !self.leaves.is_empty() {
            pass.set_pipeline(&renderer.leaf_pipeline);
            pass.set_bind_group(0, &slot.leaf_bindings, &[]);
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
            Triangle {
                material: 14.0,
                ..at(0.7, 6)
            },
        ];
        assert_eq!(casters_first(&mut triangles, 0.0), [2, 5]);
        let tags: Vec<u8> = triangles.iter().map(|t| t.color.r()).collect();
        assert_eq!(tags, [2, 4, 1, 3, 5, 6]);
    }

    /// Pixels of a frame where the floor shows and where a red decal shows, for 2 m decal tiles
    /// at y = 0 covering the floor, seen from a low camera `distance` away.
    fn floor_through_decals(distance: f64) -> (usize, usize) {
        use crate::render::video_capture::Capture;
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
        let near = image.pixels().skip((1920 * 540) as usize);
        near.fold((0, 0), |(floor, decal), p| {
            let [r, g, b, _] = p.0.map(i32::from);
            (
                floor + usize::from(r.abs_diff(b) < 30 && r > 60),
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

    /// A pile of round grains over the floor, as instances or as the triangles they stand for.
    fn pile(camera: &Camera, instanced: bool) -> image::RgbaImage {
        use crate::render::video_capture::Capture;
        let dir = std::env::temp_dir().join(format!("molla-grains-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let still = dir.join("pile.png");
        let grains: Vec<Grain> = (0..6000u32)
            .map(|i| {
                let turn = f64::from(i) * 2.399_963;
                let out = 0.4 * (f64::from(i) / 6000.0).sqrt();
                let at = [out * turn.cos(), 0.35 - 0.8 * out, out * turn.sin()];
                Grain {
                    position: at.map(|v| v as f32),
                    radius: 0.012,
                    color: [200, 150 + (i % 60) as u8, 90, (i * 37 % 256) as u8],
                    sides: 5 + i % 4,
                }
            })
            .collect();
        let (eye, _) = camera.ray(egui::Pos2::ZERO, egui::Rect::EVERYTHING);
        let triangles = || grains.iter().flat_map(|g| dome(g, eye)).collect::<Vec<_>>();
        let mut capture = Capture::new(&dir.join("pile.mp4")).unwrap();
        for _ in 0..2 {
            let show = |ui: &mut egui::Ui| {
                let (triangles, grains) = match instanced {
                    true => (Vec::new(), grains.clone()),
                    false => (triangles(), Vec::new()),
                };
                let (rect, floor) = (ui.max_rect(), Some(Floor::for_view(camera)));
                paint_grains(
                    ui.painter(),
                    camera,
                    1.0,
                    rect,
                    triangles,
                    Vec::new(),
                    grains,
                    SUN,
                    floor,
                );
            };
            capture.frame(show, Some(&still)).unwrap();
        }
        capture.finish().unwrap();
        let image = image::open(&still).unwrap().to_rgba8();
        std::fs::remove_dir_all(&dir).unwrap();
        image
    }

    /// Triangles of `grain`, its top turned to `eye`.
    fn dome(grain: &Grain, eye: Vec3) -> Vec<Triangle> {
        let p = Vec3::from_array(grain.position.map(f64::from));
        let radius = f64::from(grain.radius);
        let up = (eye - p).normalize();
        let u = up.cross(Vec3::Y).normalize_or(Vec3::X);
        let v = up.cross(u);
        let [r, g, b, turn] = grain.color;
        let ring = |i: u32| {
            let part = f64::from(turn) / 255.0 + f64::from(i) / f64::from(grain.sides);
            let (sin, cos) = (std::f64::consts::TAU * part).sin_cos();
            u * cos + v * sin
        };
        (0..grain.sides)
            .map(|i| {
                let (a, b_) = (ring(i), ring((i + 1) % grain.sides));
                Triangle {
                    p: [p + up * radius, p + a * radius, p + b_ * radius],
                    color: egui::Color32::from_rgb(r, g, b),
                    material: 19.0,
                    surface: Some(crate::render::draw::Surface {
                        normals: [up, a * 0.94 + up * 0.34, b_ * 0.94 + up * 0.34],
                        uv: [[0.0; 2]; 3],
                    }),
                }
            })
            .collect()
    }

    #[test]
    #[ignore = "requires Vulkan and ffmpeg; grains as instances and as triangles"]
    fn instanced_grains_look_like_the_triangles_they_stand_for() {
        let camera = Camera {
            yaw: 0.5,
            pitch: 0.4,
            distance: 1.6,
            target: Vec3::new(0.0, 0.15, 0.0),
        };
        let [a, b] = [true, false].map(|instanced| pile(&camera, instanced));
        let bare = image::Rgba([0, 0, 0, 0]);
        assert!(a.pixels().any(|p| *p != bare));
        let off = |(p, q): (&image::Rgba<u8>, &image::Rgba<u8>)| {
            (0..3).map(|c| p.0[c].abs_diff(q.0[c])).max().unwrap()
        };
        let off: Vec<u8> = a.pixels().zip(b.pixels()).map(off).collect();
        let mean = off.iter().map(|&d| f64::from(d)).sum::<f64>() / off.len() as f64;
        let far = off.iter().filter(|d| **d > 24).count();
        println!("pixel difference: mean {mean:.4}, {far} pixels above 24");
        assert!(
            mean < 0.1 && far * 1000 < off.len(),
            "mean {mean}, {far} pixels off"
        );
    }

    #[test]
    fn the_shadow_map_reaches_around_every_grain() {
        let camera = Camera {
            yaw: 0.0,
            pitch: 0.3,
            distance: 4.0,
            target: Vec3::ZERO,
        };
        let grain = |x: f32, y: f32| Grain {
            position: [x, y, 0.0],
            radius: 0.2,
            color: [255; 4],
            sides: 5,
        };
        let grains = [grain(-1.5, 0.2), grain(1.5, 0.2), grain(0.0, 1.8)];
        let fit = ShadowFit::new(&[], &grains, &camera, SUN, 2048, 0.0);
        let right = Vec3::Y.cross(SUN).normalize();
        let up = SUN.cross(right);
        for g in grains {
            let off = Vec3::from_array(g.position.map(f64::from)) - fit.centre;
            let reach = |axis: Vec3| off.dot(axis).abs() + f64::from(g.radius);
            assert!(
                reach(right).max(reach(up)) <= fit.extent && reach(SUN) <= fit.depth,
                "{fit:?}"
            );
        }
        assert!(fit.extent < camera.distance);
    }
}
