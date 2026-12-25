//! Camera textures on the GPU against the CPU sampler. A checker ground, a rotated box on a
//! body, a tilted sphere, a cylinder, a vertical mesh quad with affine UVs and a heightfield
//! with its grid UVs are rendered under unit ambient light, so HDR equals the textured albedo.
//! Every pixel's HDR matches the shape color times `Texture::sample` at the UV that
//! `primitive_uv` (or the closed-form affine field of the quad and the terrain) gives at the
//! traced hit, for nearest and bilinear filtering with repeat and clamp wrapping.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sensors::{
    CameraChannels, CameraLights, SensorScene, ShapeTexture, Texture, TextureFilter, TexturePixels,
    TextureSampler, TextureWrap, TiledCamera, TiledCameraConfig, primitive_uv,
};
use molla_sim::{BodyParams, Heightfield, Model, ModelBuilder, ShapeGeometry, State, TriMesh};
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

const EYE: Vec3 = Vec3::new(0.0, 5.0, 6.5);
const TINT: [f32; 3] = [0.9, 0.8, 1.0];
const QUAD: [Real; 2] = [0.8, 0.6];
const FIELD_ORIGIN: Vec3 = Vec3::new(-0.8, 0.0, -0.8);
const FIELD_CELL: Real = 0.4;
const FIELD_N: u32 = 5;

/// What each textured shape is, for the CPU reference.
#[derive(Clone, Copy)]
enum Surface {
    Primitive,
    Quad,
    Field,
}

fn quad() -> TriMesh {
    let [x, y] = QUAD;
    let mut mesh = TriMesh::new();
    mesh.vertices = vec![
        Vec3::new(-x, -y, 0.0),
        Vec3::new(x, -y, 0.0),
        Vec3::new(x, y, 0.0),
        Vec3::new(-x, y, 0.0),
    ];
    mesh.indices = vec![[0, 1, 2], [0, 2, 3]];
    mesh
}

/// Affine UV field of the quad in its local frame.
fn quad_uv(p: Vec3) -> [f32; 2] {
    let [x, y] = QUAD;
    [
        (0.5 + p.x / (2.0 * x)) as f32,
        (0.5 - p.y / (2.0 * y)) as f32,
    ]
}

/// Default heightfield UVs, affine over the grid in the local frame.
fn field_uv(p: Vec3) -> [f32; 2] {
    let span = FIELD_CELL * Real::from(FIELD_N - 1);
    [
        ((p.x - FIELD_ORIGIN.x) / span) as f32,
        ((p.z - FIELD_ORIGIN.z) / span) as f32,
    ]
}

/// Shapes in order: ground, box on body 0, sphere, cylinder, quad, heightfield; and the mesh id.
fn model() -> (Model, u32) {
    let mut b = ModelBuilder::new();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let body = b.add_body(
        BodyParams::new()
            .with_pose(Transform {
                position: Vec3::new(-2.2, 0.5, 0.3),
                rotation: Quat::from_rotation_y(0.5),
            })
            .with_world(WorldId(0)),
    );
    b.add_shape_box(body, Vec3::new(0.7, 0.5, 0.6), Transform::IDENTITY)
        .unwrap();
    b.add_shape_sphere(
        BodyId::NONE,
        0.8,
        Transform {
            position: Vec3::new(0.0, 0.8, 0.4),
            rotation: Quat::from_rotation_x(0.35) * Quat::from_rotation_y(0.9),
        },
    )
    .unwrap();
    b.add_shape_cylinder(
        BodyId::NONE,
        0.6,
        0.5,
        Transform::from_translation(Vec3::new(2.2, 0.6, 0.2)),
    )
    .unwrap();
    let mesh = b.add_mesh(quad());
    b.add_shape_trimesh(
        BodyId::NONE,
        mesh,
        Transform {
            position: Vec3::new(0.0, 1.0, -2.4),
            rotation: Quat::from_rotation_y(-0.2),
        },
    )
    .unwrap();
    let n = FIELD_N as usize;
    let heights = (0..n * n)
        .map(|k| 0.05 * ((k % n) as Real) + 0.03 * ((k / n) as Real))
        .collect();
    let field = b.add_heightfield(Heightfield {
        nx: FIELD_N,
        nz: FIELD_N,
        cell_size: FIELD_CELL,
        cell_size_z: FIELD_CELL,
        origin: FIELD_ORIGIN,
        heights,
    });
    b.add_shape_heightfield(
        BodyId::NONE,
        field,
        Transform::from_translation(Vec3::new(1.4, 0.02, 2.4)),
    )
    .unwrap();
    (b.build().unwrap(), mesh)
}

fn textures() -> Vec<Texture> {
    let checker: Vec<[u8; 4]> = (0..64)
        .map(|k| {
            if (k % 8 + k / 8) % 2 == 0 {
                [230, 220, 200, 255]
            } else {
                [40, 60, 90, 255]
            }
        })
        .collect();
    let ramp: Vec<[f32; 4]> = (0..16)
        .map(|k| {
            let (x, y) = ((k % 4) as f32, (k / 4) as f32);
            [0.2 + 0.2 * x, 0.1 + 0.25 * y, 0.9 - 0.15 * x, 1.0]
        })
        .collect();
    let stripes: Vec<[u8; 4]> = (0..16 * 8)
        .map(|k| [(k % 16 * 16) as u8, 128, (k / 16 * 32) as u8, 255])
        .collect();
    vec![
        Texture::new(
            8,
            8,
            TexturePixels::Srgb8(&checker),
            TextureSampler::default(),
        )
        .unwrap(),
        Texture::new(
            4,
            4,
            TexturePixels::LinearF32(&ramp),
            TextureSampler {
                filter: TextureFilter::Bilinear,
                wrap: TextureWrap::Clamp,
            },
        )
        .unwrap(),
        Texture::new(
            16,
            8,
            TexturePixels::Linear8(&stripes),
            TextureSampler {
                filter: TextureFilter::Bilinear,
                wrap: TextureWrap::Repeat,
            },
        )
        .unwrap(),
        Texture::new(
            16,
            8,
            TexturePixels::Linear8(&stripes),
            TextureSampler::default(),
        )
        .unwrap(),
    ]
}

/// Texture binding and surface kind of shapes 0..6.
fn bindings() -> [(ShapeTexture, Surface); 6] {
    [
        (
            ShapeTexture::new(0).with_scale([0.5, 0.5]),
            Surface::Primitive,
        ),
        (ShapeTexture::new(1), Surface::Primitive),
        (ShapeTexture::new(2), Surface::Primitive),
        (
            ShapeTexture::new(3)
                .with_scale([2.0, 1.0])
                .with_offset([0.1, 0.0]),
            Surface::Primitive,
        ),
        (ShapeTexture::new(1), Surface::Quad),
        (ShapeTexture::new(0).with_scale([2.0, 2.0]), Surface::Field),
    ]
}

struct Setup {
    engine: Engine,
    model: Model,
    state: State,
    scene: SensorScene,
    textures: Vec<Texture>,
}

fn setup() -> Setup {
    let engine = Engine::new_gpu().unwrap();
    let (mut model, mesh) = model();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    let mut scene = SensorScene::from_model(&engine, &model, Default::default()).unwrap();
    let tint = Vec3::new(TINT[0].into(), TINT[1].into(), TINT[2].into());
    scene
        .set_shape_colors(&engine, &vec![tint; scene.shape_id_count()])
        .unwrap();
    let textures = textures();
    for (id, texture) in textures.iter().enumerate() {
        scene
            .set_texture(&engine, id as u32, texture.clone())
            .unwrap();
    }
    let uvs: Vec<[f32; 2]> = quad().vertices.iter().map(|&v| quad_uv(v)).collect();
    scene.set_mesh_uvs(&engine, mesh, &uvs).unwrap();
    for (shape, (binding, _)) in bindings().into_iter().enumerate() {
        scene
            .set_shape_texture(&engine, shape as u32, Some(binding))
            .unwrap();
    }
    Setup {
        engine,
        model,
        state,
        scene,
        textures,
    }
}

/// Scene record kind and data of a primitive, as the sensor scene compiles it.
fn record(geometry: &ShapeGeometry) -> (u32, [f32; 3]) {
    let f = |v: Vec3| v.as_vec3().to_array();
    match *geometry {
        ShapeGeometry::Sphere { radius } => (0, f(Vec3::splat(radius))),
        ShapeGeometry::Plane { normal } => (1, f(normal.normalize())),
        ShapeGeometry::Box { half_extents } => (2, f(half_extents)),
        ShapeGeometry::Cylinder {
            half_height,
            radius,
        } => (4, f(Vec3::new(half_height, radius, 0.0))),
        _ => (u32::MAX, [0.0; 3]),
    }
}

/// Local normal of the traced face, snapped to the exact axis the trace uses for box faces and
/// cylinder caps.
fn local_normal(kind: u32, n: Vec3) -> [f32; 3] {
    let a = n.abs();
    let snap = |axis: usize| {
        let mut out = [0.0; 3];
        out[axis] = n[axis].signum() as f32;
        out
    };
    match kind {
        2 if a.x >= a.y && a.x >= a.z => snap(0),
        2 if a.y >= a.z => snap(1),
        2 => snap(2),
        4 if a.y > 0.5 => snap(1),
        4 => [n.x as f32, 0.0, n.z as f32],
        _ => [n.x as f32, n.y as f32, n.z as f32],
    }
}

/// Distance of the sampled coordinate from the nearest texel edge, in texels.
fn edge_margin(texture: &Texture, st: [f32; 2]) -> f32 {
    let size = [texture.width() as f32, texture.height() as f32];
    (0..2)
        .map(|k| {
            let x = st[k] * size[k];
            (x - x.round()).abs()
        })
        .fold(f32::INFINITY, f32::min)
}

#[test]
#[ignore = "requires GPU"]
fn textured_pixels_match_the_cpu_sampler_at_the_traced_uv() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let setup = setup();
    let (engine, scene, state) = (&setup.engine, &setup.scene, &setup.state);
    let config = TiledCameraConfig {
        width: 192,
        height: 144,
        fov_y_radians: 70f32.to_radians(),
        channels: CameraChannels::ALL,
        ambient: Vec3::ONE,
        lights: CameraLights::new(&[]).unwrap(),
        max_distance: 40.0,
        ..Default::default()
    };
    let mut camera = TiledCamera::new(engine, config, 1).unwrap();
    camera
        .set_camera_look_at(0, EYE, Vec3::new(0.0, 0.3, 0.0), Vec3::Y)
        .unwrap();
    camera.dispatch_scene(engine, scene, state).unwrap();
    let shape = camera.download_shape_index(engine).unwrap().to_vec();
    let depth = camera.download_depth(engine).unwrap().to_vec();
    let hdr = camera.download_hdr_color(engine).unwrap().to_vec();
    let normal = camera.download_normal(engine).unwrap().to_vec();
    let pose = camera.poses_host().unwrap()[0];
    let projection = config.camera_model();
    let records: Vec<(u32, [f32; 3])> = setup.model.shape_geometry.iter().map(record).collect();
    let local = setup.model.shape_transform.host().unwrap();
    let parents = setup.model.shape_body.host().unwrap();
    let bodies = state.body_q.host().unwrap();
    let bindings = bindings();
    let mut seen = [0usize; 6];
    let mut worst = 0.0f32;
    for y in 0..config.height {
        for x in 0..config.width {
            let i = camera.pixel_index(0, x, y);
            let s = shape[i] as usize;
            if s >= 6 {
                continue;
            }
            let (origin, d) = projection.pixel_ray(x, y);
            let p = pose.transform_point(origin) + pose.rotation * d.normalize() * depth[i];
            let world = match parents[s] {
                b if b >= 0 => bodies[b as usize].compose(&local[s]),
                _ => local[s],
            };
            let q = world.inverse_transform_point(p);
            let n = world.rotation.inverse() * normal[i];
            let q32 = [q.x as f32, q.y as f32, q.z as f32];
            let (kind, d32) = records[s];
            let (binding, surface) = bindings[s];
            if kind == 0 && q.x.hypot(q.z) < 0.05 {
                continue;
            }
            let uv = match surface {
                Surface::Primitive => primitive_uv(kind, d32, q32, local_normal(kind, n)),
                Surface::Quad => quad_uv(q),
                Surface::Field => field_uv(q),
            };
            let texture = &setup.textures[binding.texture as usize];
            let st = binding.apply(uv);
            if texture.sampler.filter == TextureFilter::Nearest && edge_margin(texture, st) < 2e-3 {
                continue;
            }
            let texel = texture.sample(st);
            let want = [0, 1, 2].map(|k| TINT[k] * texel[k]);
            let got = hdr[i].as_vec3().to_array();
            let off = (0..3).map(|k| (got[k] - want[k]).abs()).fold(0.0, f32::max);
            worst = worst.max(off);
            assert!(
                off < 2e-3,
                "pixel ({x}, {y}) shape {s}: hdr {got:?} vs {want:?} at uv {uv:?}"
            );
            seen[s] += 1;
        }
    }
    eprintln!("pixels checked per shape {seen:?}, worst channel error {worst:.2e}");
    assert!(seen.iter().all(|&n| n >= 60), "{seen:?}");
}

#[test]
#[ignore = "requires GPU"]
fn texture_bindings_validate_and_reset_with_the_model() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut setup = setup();
    let engine = &setup.engine;
    let scene = &mut setup.scene;
    assert_eq!(scene.texture_count(), 4);
    assert_eq!(scene.shape_texture(1), Some(bindings()[1].0));
    let spare = setup.textures[1].clone();
    assert!(scene.set_texture(engine, 9, spare.clone()).is_err());
    scene.set_texture(engine, 4, spare.clone()).unwrap();
    scene.set_texture(engine, 0, spare).unwrap();
    assert_eq!(scene.texture_count(), 5);
    assert!(
        scene
            .set_shape_texture(engine, 0, Some(ShapeTexture::new(5)))
            .is_err()
    );
    assert!(
        scene
            .set_shape_texture(engine, 99, Some(ShapeTexture::new(0)))
            .is_err()
    );
    let nan = ShapeTexture::new(0).with_scale([f32::NAN, 1.0]);
    assert!(scene.set_shape_texture(engine, 0, Some(nan)).is_err());
    scene.set_shape_texture(engine, 0, None).unwrap();
    assert_eq!(scene.shape_texture(0), None);
    assert!(scene.set_mesh_uvs(engine, 0, &[[0.0; 2]; 3]).is_err());
    assert!(scene.set_mesh_uvs(engine, 7, &[[0.0; 2]; 4]).is_err());
    assert_eq!(scene.mesh_uvs(0).unwrap().len(), 4);
    let words = SensorScene::APPEARANCE_WORDS_PER_SHAPE * scene.shape_id_count();
    assert_eq!(
        scene.appearance_device_bytes(),
        SensorScene::APPEARANCE_WORD_BYTES * (words + 16 + 16 + 128 + 128 + 16) as u64
    );
    scene.replace_model(engine, &setup.model).unwrap();
    assert_eq!(scene.texture_count(), 0);
    assert_eq!(scene.shape_texture(1), None);
    assert_eq!(scene.mesh_uvs(0).unwrap().len(), 0);
}
