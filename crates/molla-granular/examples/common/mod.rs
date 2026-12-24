//! Offscreen renderer and H.264 writer shared by the granular examples.

#![allow(dead_code)]

use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use molla_granular::{Collider, ColliderShape, GranularWorld};

pub const WIDTH: u32 = 1920;
pub const HEIGHT: u32 = 1080;
const SUPERSAMPLE: u32 = 2;
const SHADOW_SIZE: u32 = 4096;
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MAX_SHAPES: usize = 64;

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_y_deg: f32,
}

impl Camera {
    /// Camera on a circle of `radius` around `target`, `height` above it, at `angle_deg`.
    pub fn orbit(target: Vec3, radius: f32, height: f32, angle_deg: f32, fov_y_deg: f32) -> Self {
        let a = angle_deg.to_radians();
        Self {
            eye: target + Vec3::new(radius * a.cos(), height, radius * a.sin()),
            target,
            fov_y_deg,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ShapeKind {
    Sphere,
    Box,
    Cylinder,
}

/// A lit mesh: unit sphere, cube of half extent 1 or cylinder of radius 1 and half height 1 along Y.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub kind: ShapeKind,
    pub transform: Mat4,
    pub color: [f32; 3],
    pub gloss: f32,
}

impl Shape {
    pub fn new(kind: ShapeKind, transform: Mat4, color: [f32; 3]) -> Self {
        Self {
            kind,
            transform,
            color,
            gloss: 0.3,
        }
    }

    /// Meshes for a collider at its current pose; half-spaces are left to the ground
    /// plane and grids to the caller.
    pub fn from_collider(c: &Collider, color: [f32; 3]) -> Vec<Shape> {
        let pose =
            Mat4::from_rotation_translation(Quat::from_array(c.rotation), Vec3::from(c.position));
        let scaled = |kind, s: Vec3| Shape::new(kind, pose * Mat4::from_scale(s), color);
        match c.shape {
            ColliderShape::HalfSpace | ColliderShape::Grid { .. } => Vec::new(),
            ColliderShape::Sphere { radius } => {
                vec![scaled(ShapeKind::Sphere, Vec3::splat(radius))]
            }
            ColliderShape::Box { half_extents } => {
                vec![scaled(ShapeKind::Box, Vec3::from(half_extents))]
            }
            ColliderShape::Cylinder {
                radius,
                half_height,
            } => vec![scaled(
                ShapeKind::Cylinder,
                Vec3::new(radius, half_height, radius),
            )],
            ColliderShape::Capsule {
                radius,
                half_height,
            } => {
                let cap = |y: f32| {
                    Shape::new(
                        ShapeKind::Sphere,
                        pose * Mat4::from_translation(Vec3::new(0.0, y, 0.0))
                            * Mat4::from_scale(Vec3::splat(radius)),
                        color,
                    )
                };
                vec![
                    scaled(ShapeKind::Cylinder, Vec3::new(radius, half_height, radius)),
                    cap(half_height),
                    cap(-half_height),
                ]
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewUniform {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    forward: [f32; 4],
    sun: [f32; 4],
    ground: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceUniform {
    model: [[f32; 4]; 4],
    normal: [[f32; 4]; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
}

struct MeshRange {
    first: u32,
    count: u32,
}

/// Scene look and lighting.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    /// Grain sphere radius, m.
    pub grain_radius: f32,
    /// Direction towards the sun.
    pub sun: Vec3,
    /// Centre and radius of the region that casts and receives shadows.
    pub bounds_center: Vec3,
    pub bounds_radius: f32,
    pub ground_height: f32,
    pub grid_spacing: f32,
    pub ground_extent: f32,
    pub sky: [f64; 3],
}

impl Look {
    pub fn new(grain_radius: f32, bounds_center: Vec3, bounds_radius: f32) -> Self {
        Self {
            grain_radius,
            sun: Vec3::new(0.55, 0.62, 0.38).normalize(),
            bounds_center,
            bounds_radius,
            ground_height: 0.0,
            grid_spacing: 0.1,
            ground_extent: 6.0,
            sky: [0.62, 0.66, 0.70],
        }
    }
}

pub struct Renderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    color: wgpu::Texture,
    depth_view: wgpu::TextureView,
    color_view: wgpu::TextureView,
    shadow_view: wgpu::TextureView,
    view_main: wgpu::Buffer,
    view_shadow: wgpu::Buffer,
    palette: wgpu::Buffer,
    instances: wgpu::Buffer,
    vertices: wgpu::Buffer,
    meshes: [MeshRange; 3],
    readback: wgpu::Buffer,
    bg_main: wgpu::BindGroup,
    bg_shadow: wgpu::BindGroup,
    layout_data: wgpu::BindGroupLayout,
    ground: wgpu::RenderPipeline,
    grains: wgpu::RenderPipeline,
    mesh: wgpu::RenderPipeline,
    grain_shadow: wgpu::RenderPipeline,
    mesh_shadow: wgpu::RenderPipeline,
    dummy_grains: wgpu::Buffer,
    pub look: Look,
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn target(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
    extra: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | extra,
        view_formats: &[],
    })
}

fn sphere_mesh(out: &mut Vec<Vertex>) {
    let (rings, segments) = (32, 64);
    let point = |r: usize, s: usize| {
        let theta = std::f32::consts::PI * r as f32 / rings as f32;
        let phi = std::f32::consts::TAU * s as f32 / segments as f32;
        let p = [
            theta.sin() * phi.cos(),
            theta.cos(),
            theta.sin() * phi.sin(),
        ];
        Vertex {
            position: p,
            normal: p,
        }
    };
    for r in 0..rings {
        for s in 0..segments {
            let (a, b, c, d) = (
                point(r, s),
                point(r + 1, s),
                point(r + 1, s + 1),
                point(r, s + 1),
            );
            out.extend_from_slice(&[a, c, b, a, d, c]);
        }
    }
}

fn box_mesh(out: &mut Vec<Vertex>) {
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let mut n = [0.0; 3];
            n[axis] = sign;
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let corner = |a: f32, b: f32| {
                let mut p = [0.0; 3];
                p[axis] = sign;
                p[u] = a;
                p[v] = b;
                Vertex {
                    position: p,
                    normal: n,
                }
            };
            let quad = [
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
            ];
            if sign > 0.0 {
                out.extend_from_slice(&[quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
            } else {
                out.extend_from_slice(&[quad[0], quad[2], quad[1], quad[0], quad[3], quad[2]]);
            }
        }
    }
}

fn cylinder_mesh(out: &mut Vec<Vertex>) {
    let segments = 96;
    let ring = |s: usize| {
        let a = std::f32::consts::TAU * s as f32 / segments as f32;
        (a.cos(), a.sin())
    };
    for s in 0..segments {
        let (c0, s0) = ring(s);
        let (c1, s1) = ring(s + 1);
        let side = |c: f32, sn: f32, y: f32| Vertex {
            position: [c, y, sn],
            normal: [c, 0.0, sn],
        };
        out.extend_from_slice(&[
            side(c0, s0, -1.0),
            side(c1, s1, 1.0),
            side(c1, s1, -1.0),
            side(c0, s0, -1.0),
            side(c0, s0, 1.0),
            side(c1, s1, 1.0),
        ]);
        for y in [-1.0f32, 1.0] {
            let cap = |c: f32, sn: f32| Vertex {
                position: [c, y, sn],
                normal: [0.0, y, 0.0],
            };
            let center = cap(0.0, 0.0);
            if y > 0.0 {
                out.extend_from_slice(&[center, cap(c1, s1), cap(c0, s0)]);
            } else {
                out.extend_from_slice(&[center, cap(c0, s0), cap(c1, s1)]);
            }
        }
    }
}

impl Renderer {
    pub fn new(world: &GranularWorld, look: Look) -> Self {
        let device = world.device().clone();
        let queue = world.queue().clone();
        let (w, h) = (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE);
        let color = target(
            &device,
            "scene color",
            w,
            h,
            COLOR_FORMAT,
            wgpu::TextureUsages::COPY_SRC,
        );
        let depth = target(
            &device,
            "scene depth",
            w,
            h,
            DEPTH_FORMAT,
            wgpu::TextureUsages::empty(),
        );
        let shadow = target(
            &device,
            "scene shadow",
            SHADOW_SIZE,
            SHADOW_SIZE,
            DEPTH_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let dummy_shadow = target(
            &device,
            "scene dummy shadow",
            1,
            1,
            DEPTH_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene shadow sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let size_view = std::mem::size_of::<ViewUniform>() as u64;
        let view_main = buffer(&device, "scene view", size_view, uniform);
        let view_shadow = buffer(&device, "scene light view", size_view, uniform);
        let palette = buffer(&device, "scene palette", 16 * 16, storage);
        let instances = buffer(
            &device,
            "scene shapes",
            (MAX_SHAPES * std::mem::size_of::<InstanceUniform>()) as u64,
            storage,
        );
        let dummy_grains = buffer(&device, "scene no grains", 16, storage);
        let readback = buffer(
            &device,
            "scene readback",
            u64::from(w) * u64::from(h) * 4,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );

        let mut vertices = Vec::new();
        let mut meshes = Vec::new();
        for build in [sphere_mesh as fn(&mut Vec<Vertex>), box_mesh, cylinder_mesh] {
            let first = vertices.len() as u32;
            build(&mut vertices);
            meshes.push(MeshRange {
                first,
                count: vertices.len() as u32 - first,
            });
        }
        let vertex_buf = buffer(
            &device,
            "scene meshes",
            (vertices.len() * std::mem::size_of::<Vertex>()) as u64,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&vertex_buf, 0, bytemuck::cast_slice(&vertices));
        let defaults: Vec<[f32; 4]> = (0..16).map(|_| [0.80, 0.66, 0.46, 1.0]).collect();
        queue.write_buffer(&palette, 0, bytemuck::cast_slice(&defaults));

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("granular scene"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let vis = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let layout_view = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene view"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vis,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vis,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vis,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let layout_data = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene data"),
            entries: &(0..4)
                .map(|b| wgpu::BindGroupLayoutEntry {
                    binding: b,
                    visibility: vis,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>(),
        });
        let view_group = |buf: &wgpu::Buffer, tex: &wgpu::Texture| {
            let tv = tex.create_view(&wgpu::TextureViewDescriptor::default());
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene view"),
                layout: &layout_view,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&tv),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            })
        };
        let bg_main = view_group(&view_main, &shadow);
        let bg_shadow = view_group(&view_shadow, &dummy_shadow);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&layout_view), Some(&layout_data)],
            immediate_size: 0,
        });
        let mesh_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
        };
        let pipeline =
            |label: &str, vs: &str, fs: Option<&str>, with_mesh: bool, with_color: bool| {
                let targets = [Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })];
                let buffers = if with_mesh {
                    vec![Some(mesh_layout.clone())]
                } else {
                    Vec::new()
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some(vs),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    primitive: wgpu::PrimitiveState {
                        cull_mode: if with_mesh {
                            Some(wgpu::Face::Back)
                        } else {
                            None
                        },
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Less),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: fs.map(|entry| wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets: if with_color { &targets } else { &[] },
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let ground = pipeline("scene ground", "ground_vs", Some("ground_fs"), false, true);
        let grains = pipeline("scene grains", "grain_vs", Some("grain_fs"), false, true);
        let mesh = pipeline("scene mesh", "mesh_vs", Some("mesh_fs"), true, true);
        let grain_shadow = pipeline(
            "scene grain shadow",
            "grain_vs",
            Some("grain_shadow_fs"),
            false,
            false,
        );
        let mesh_shadow = pipeline("scene mesh shadow", "mesh_vs", None, true, false);

        Self {
            color_view: color.create_view(&wgpu::TextureViewDescriptor::default()),
            depth_view: depth.create_view(&wgpu::TextureViewDescriptor::default()),
            shadow_view: shadow.create_view(&wgpu::TextureViewDescriptor::default()),
            color,
            device,
            queue,
            view_main,
            view_shadow,
            palette,
            instances,
            vertices: vertex_buf,
            meshes: [
                MeshRange {
                    first: meshes[0].first,
                    count: meshes[0].count,
                },
                MeshRange {
                    first: meshes[1].first,
                    count: meshes[1].count,
                },
                MeshRange {
                    first: meshes[2].first,
                    count: meshes[2].count,
                },
            ],
            readback,
            bg_main,
            bg_shadow,
            layout_data,
            ground,
            grains,
            mesh,
            grain_shadow,
            mesh_shadow,
            dummy_grains,
            look,
        }
    }

    /// Base colour (sRGB) for grains whose tag is `tag` (taken modulo 16).
    pub fn set_palette(&self, colors: &[[f32; 3]]) {
        let rows: Vec<[f32; 4]> = (0..16)
            .map(|i| {
                let c = colors[i % colors.len()];
                [c[0], c[1], c[2], 1.0]
            })
            .collect();
        self.queue
            .write_buffer(&self.palette, 0, bytemuck::cast_slice(&rows));
    }

    fn uniforms(&self, camera: &Camera) -> (ViewUniform, ViewUniform) {
        let look = &self.look;
        let aspect = WIDTH as f32 / HEIGHT as f32;
        let view = Mat4::look_at_rh(camera.eye, camera.target, Vec3::Y);
        let proj = Mat4::perspective_rh(camera.fov_y_deg.to_radians(), aspect, 0.02, 40.0);
        let sun = look.sun.normalize();
        let r = look.bounds_radius;
        let light_eye = look.bounds_center + sun * (2.0 * r);
        let up = if sun.y.abs() > 0.99 { Vec3::X } else { Vec3::Y };
        let light_view = Mat4::look_at_rh(light_eye, look.bounds_center, up);
        let light_proj = Mat4::orthographic_rh(-r, r, -r, r, 0.0, 4.0 * r);
        let light = light_proj * light_view;
        let forward = (camera.target - camera.eye).normalize();
        let common = |view_proj: Mat4, eye: [f32; 4], dir: Vec3| ViewUniform {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: light.to_cols_array_2d(),
            eye,
            forward: [dir.x, dir.y, dir.z, look.grain_radius],
            sun: [sun.x, sun.y, sun.z, SHADOW_SIZE as f32],
            ground: [
                look.ground_height,
                look.grid_spacing,
                look.ground_extent,
                0.0,
            ],
        };
        (
            common(
                proj * view,
                [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
                forward,
            ),
            common(light, [light_eye.x, light_eye.y, light_eye.z, 0.0], -sun),
        )
    }

    /// Render the world and `shapes` from `camera`; returns packed RGB24 at WIDTH x HEIGHT.
    pub fn render(&self, world: &GranularWorld, shapes: &[Shape], camera: &Camera) -> Vec<u8> {
        let (main, light) = self.uniforms(camera);
        self.queue
            .write_buffer(&self.view_main, 0, bytemuck::bytes_of(&main));
        self.queue
            .write_buffer(&self.view_shadow, 0, bytemuck::bytes_of(&light));
        let rows: Vec<InstanceUniform> = shapes
            .iter()
            .take(MAX_SHAPES)
            .map(|s| InstanceUniform {
                model: s.transform.to_cols_array_2d(),
                normal: s.transform.inverse().transpose().to_cols_array_2d(),
                color: [s.color[0], s.color[1], s.color[2], s.gloss],
            })
            .collect();
        if !rows.is_empty() {
            self.queue
                .write_buffer(&self.instances, 0, bytemuck::cast_slice(&rows));
        }
        let count = world.particle_count();
        let (pos, ids) = if count > 0 {
            (world.position_buffer(), world.id_buffer())
        } else {
            (&self.dummy_grains, &self.dummy_grains)
        };
        let data = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene data"),
            layout: &self.layout_data,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pos.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ids.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.palette.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.instances.as_entire_binding(),
                },
            ],
        });
        let draw_shapes = |pass: &mut wgpu::RenderPass<'_>| {
            pass.set_vertex_buffer(0, self.vertices.slice(..));
            for (i, s) in shapes.iter().take(MAX_SHAPES).enumerate() {
                let m = &self.meshes[s.kind as usize];
                pass.draw(m.first..m.first + m.count, i as u32..i as u32 + 1);
            }
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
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
            pass.set_bind_group(0, &self.bg_shadow, &[]);
            pass.set_bind_group(1, &data, &[]);
            if count > 0 {
                pass.set_pipeline(&self.grain_shadow);
                pass.draw(0..6, 0..count);
            }
            pass.set_pipeline(&self.mesh_shadow);
            draw_shapes(&mut pass);
        }
        {
            let sky = self.look.sky;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: sky[0].powf(2.2),
                            g: sky[1].powf(2.2),
                            b: sky[2].powf(2.2),
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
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
            pass.set_bind_group(0, &self.bg_main, &[]);
            pass.set_bind_group(1, &data, &[]);
            pass.set_pipeline(&self.ground);
            pass.draw(0..6, 0..1);
            pass.set_pipeline(&self.mesh);
            draw_shapes(&mut pass);
            if count > 0 {
                pass.set_pipeline(&self.grains);
                pass.draw(0..6, 0..count);
            }
        }
        let (w, h) = (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let slice = self.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("scene readback poll");
        rx.recv()
            .expect("scene readback")
            .expect("scene readback map");
        let frame = {
            let pixels = slice.get_mapped_range().expect("mapped scene readback");
            downsample(&pixels, w as usize, h as usize)
        };
        self.readback.unmap();
        frame
    }
}

/// Box-filter the supersampled sRGB frame in linear light to packed RGB24.
fn downsample(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let to_linear: Vec<f32> = (0..256)
        .map(|i| {
            let c = i as f32 / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect();
    let to_srgb = |l: f32| {
        let c = if l <= 0.003_130_8 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        };
        (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    };
    let s = SUPERSAMPLE as usize;
    let (ow, oh) = (w / s, h / s);
    let norm = 1.0 / (s * s) as f32;
    let mut out = vec![0u8; ow * oh * 3];
    for y in 0..oh {
        for x in 0..ow {
            let mut acc = [0.0f32; 3];
            for dy in 0..s {
                let row = (y * s + dy) * w;
                for dx in 0..s {
                    let p = (row + x * s + dx) * 4;
                    for c in 0..3 {
                        acc[c] += to_linear[src[p + c] as usize];
                    }
                }
            }
            let o = (y * ow + x) * 3;
            for c in 0..3 {
                out[o + c] = to_srgb(acc[c] * norm);
            }
        }
    }
    out
}

/// H.264 encoder fed through an ffmpeg pipe.
pub struct VideoWriter {
    child: Child,
    path: String,
    frames: u32,
}

impl VideoWriter {
    pub fn new(path: &str, fps: u32) -> std::io::Result<Self> {
        if let Some(dir) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(dir)?;
        }
        let child = Command::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
            ])
            .arg(format!("{WIDTH}x{HEIGHT}"))
            .args([
                "-r",
                &fps.to_string(),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
            ])
            .args(["-tune", "film", "-crf", "14"])
            .args([
                "-x264-params",
                "keyint=600:scenecut=0:ipratio=1.1:pbratio=1.1:aq-mode=3",
            ])
            .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart", path])
            .stdin(Stdio::piped())
            .spawn()?;
        Ok(Self {
            child,
            path: path.to_string(),
            frames: 0,
        })
    }

    pub fn push(&mut self, rgb: &[u8]) -> std::io::Result<()> {
        self.frames += 1;
        self.child
            .stdin
            .as_mut()
            .expect("ffmpeg stdin")
            .write_all(rgb)
    }

    pub fn finish(mut self) -> std::io::Result<()> {
        drop(self.child.stdin.take());
        let status = self.child.wait()?;
        if !status.success() {
            return Err(std::io::Error::other(format!(
                "ffmpeg exited with {status}"
            )));
        }
        eprintln!("wrote {} frames to {}", self.frames, self.path);
        Ok(())
    }
}

/// Smoothstep in `[0, 1]`.
pub fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
