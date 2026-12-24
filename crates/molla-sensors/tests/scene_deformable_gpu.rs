//! Sensor scenes trace cloth, tet-mesh soft bodies and free particles from live
//! `State::particle_q`: ray distances, ids and normals against analytic geometry, live
//! updates without a scene rebuild, camera depth and segmentation per pixel and LiDAR
//! intensity from deformable colors.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sensors::{
    CameraChannels, Intrinsics, Lidar, LidarScan, Raycaster, ScanMetadata, SensorScene,
    TiledCamera, TiledCameraConfig,
};
use molla_sim::{Model, ModelBuilder, SoftSurfaceKind, State};
use std::f64::consts::FRAC_PI_2;
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

const CLOTH_Y: Real = 1.0;
const CUBE_LO: Vec3 = Vec3::new(2.0, 0.0, -0.3);
const CUBE_SIDE: Real = 0.6;
const BOX_CENTER: Vec3 = Vec3::new(-2.0, 0.5, 0.0);
const PARTICLE_RADIUS: Real = 0.1;
const PARTICLES: [Vec3; 3] = [
    Vec3::new(-0.5, 0.5, 1.5),
    Vec3::new(0.5, 0.3, 1.5),
    Vec3::new(1.5, 0.2, 1.5),
];

struct Ids {
    tet: u32,
    cloth: u32,
    particles: u32,
}

/// Ground plane, rigid box, a 1 x 1 cloth at `CLOTH_Y`, a tet cube and three particles.
fn model() -> Model {
    let mut b = ModelBuilder::new();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    b.add_shape_box(
        BodyId::NONE,
        Vec3::splat(0.5),
        Transform::from_translation(BOX_CENTER),
    )
    .unwrap();
    b.add_cloth_grid(
        Vec3::new(0.0, CLOTH_Y, -0.5),
        Vec3::X,
        Vec3::Z,
        9,
        9,
        0.01,
        0.01,
        1e-6,
        1.1,
        WorldId(0),
    );
    let first = (0..8)
        .map(|corner: u32| {
            let offset = Vec3::new(
                Real::from(corner & 1),
                Real::from((corner >> 1) & 1),
                Real::from((corner >> 2) & 1),
            );
            b.add_particle(CUBE_LO + offset * CUBE_SIDE, 0.1, 0.01, WorldId(0))
        })
        .min()
        .unwrap();
    let tets = [
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ]
    .map(|tet: [u32; 4]| tet.map(|v| v + first));
    b.add_tet_mesh(&tets, 1e5, 0.3, None).unwrap();
    for p in PARTICLES {
        b.add_particle(p, 0.1, PARTICLE_RADIUS, WorldId(0));
    }
    b.build().unwrap()
}

fn setup(engine: &Engine) -> (Model, State, SensorScene, Ids) {
    let model = model();
    let mut state = model.state().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    state.upload_to_device(device, queue).unwrap();
    let scene = SensorScene::from_model(engine, &model, Default::default()).unwrap();
    let shapes = scene.deformable_shapes().unwrap();
    let surface = |kind| {
        let k = model
            .soft_surfaces
            .iter()
            .position(|s| s.kind == kind)
            .unwrap();
        shapes.first_surface + k as u32
    };
    let ids = Ids {
        tet: surface(SoftSurfaceKind::TetMesh),
        cloth: surface(SoftSurfaceKind::Cloth),
        particles: shapes.particles.unwrap(),
    };
    assert_eq!(shapes.first_surface, 2);
    assert_eq!(scene.shape_id_count(), 5);
    (model, state, scene, ids)
}

fn in_cloth(p: Vec3) -> bool {
    (0.0..=1.0).contains(&p.x) && (-0.5..=0.5).contains(&p.z)
}

/// Nearest analytic hit (id, distance) of the scene of `model()`.
fn trace(o: Vec3, d: Vec3, ids: &Ids) -> Option<(u32, Real)> {
    let mut best: Option<(u32, Real)> = None;
    let mut keep = |id, t: Real| {
        if t > 0.0 && t < 100.0 && best.is_none_or(|(_, b)| t < b) {
            best = Some((id, t));
        }
    };
    if d.y != 0.0 {
        keep(0, -o.y / d.y);
        let t = (CLOTH_Y - o.y) / d.y;
        if in_cloth(o + d * t) {
            keep(ids.cloth, t);
        }
    }
    for (id, lo, hi) in [
        (
            1,
            BOX_CENTER - Vec3::splat(0.5),
            BOX_CENTER + Vec3::splat(0.5),
        ),
        (ids.tet, CUBE_LO, CUBE_LO + Vec3::splat(CUBE_SIDE)),
    ] {
        let (mut near, mut far) = (Real::NEG_INFINITY, Real::INFINITY);
        for a in 0..3 {
            let (t0, t1) = ((lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]);
            near = near.max(t0.min(t1));
            far = far.min(t0.max(t1));
        }
        if near <= far {
            keep(id, near);
        }
    }
    for c in PARTICLES {
        let oc = o - c;
        let b = oc.dot(d);
        let disc = b * b - (oc.length_squared() - PARTICLE_RADIUS * PARTICLE_RADIUS);
        if disc >= 0.0 {
            keep(ids.particles, -b - disc.sqrt());
        }
    }
    best
}

#[test]
#[ignore = "requires GPU"]
fn rays_hit_cloth_soft_body_and_particles_at_analytic_distances() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (_, state, scene, ids) = setup(&engine);
    let down = -Vec3::Y;
    let rays = [
        (Vec3::new(0.5, 3.0, 0.0), down, ids.cloth, 2.0, Vec3::Y),
        (Vec3::new(0.25, 3.0, 0.3), down, ids.cloth, 2.0, Vec3::Y),
        (Vec3::new(0.5, 0.5, 0.0), Vec3::Y, ids.cloth, 0.5, -Vec3::Y),
        (Vec3::new(2.3, 3.0, 0.0), down, ids.tet, 2.4, Vec3::Y),
        (Vec3::new(5.0, 0.3, 0.1), -Vec3::X, ids.tet, 2.4, Vec3::X),
        (Vec3::new(-5.0, 0.3, 0.1), Vec3::X, 1, 2.5, -Vec3::X),
        (
            Vec3::new(0.5, 0.3, 4.0),
            -Vec3::Z,
            ids.particles,
            2.4,
            Vec3::Z,
        ),
        (Vec3::new(0.5, 3.0, 1.5), down, ids.particles, 2.6, Vec3::Y),
        (Vec3::new(-2.0, 3.0, 0.0), down, 1, 2.0, Vec3::Y),
        (Vec3::new(-0.5, 3.0, -1.5), down, 0, 3.0, Vec3::Y),
    ];
    let origins: Vec<Vec3> = rays.iter().map(|r| r.0).collect();
    let directions: Vec<Vec3> = rays.iter().map(|r| r.1).collect();
    let mut caster = Raycaster::new(&engine, 16).unwrap();
    let hits = caster
        .cast_scene(&engine, &scene, &state, &origins, &directions, 50.0)
        .unwrap();
    for (hit, &(o, d, id, t, n)) in hits.iter().zip(&rays) {
        assert_eq!(hit.shape_id, Some(id), "ray {o} {d}");
        assert!((hit.t - t).abs() < 1e-4, "ray {o} {d}: t {} vs {t}", hit.t);
        assert!(
            (hit.normal - n).length() < 1e-4,
            "ray {o} {d}: n {}",
            hit.normal
        );
        assert!((hit.point - (o + d * t)).length() < 1e-4);
        assert_eq!(trace(o, d, &ids).map(|h| h.0), Some(id));
    }
    for id in [ids.tet, ids.cloth, ids.particles] {
        assert_eq!(scene.resolve_body(scene.stamp(), id).unwrap(), BodyId::NONE);
    }
    assert!(scene.resolve_body(scene.stamp(), 5).is_err());
}

#[test]
#[ignore = "requires GPU"]
fn deformables_follow_live_state_without_rebuilding_the_scene() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (model, mut state, scene, ids) = setup(&engine);
    let origins = [
        Vec3::new(0.5, 3.0, 0.0),
        Vec3::new(0.5, 3.0, 3.0),
        Vec3::new(0.5, 0.3, 4.0),
    ];
    let directions = [-Vec3::Y, -Vec3::Y, -Vec3::Z];
    let mut caster = Raycaster::new(&engine, 4).unwrap();
    let before = caster
        .cast_scene(&engine, &scene, &state, &origins, &directions, 50.0)
        .unwrap();
    assert!((before[0].t - 2.0).abs() < 1e-4);
    assert_eq!(before[1].shape_id, Some(0));
    let cloth = model
        .soft_surfaces
        .iter()
        .find(|s| s.kind == SoftSurfaceKind::Cloth)
        .unwrap();
    let cloth = cloth.vertex_offset as usize..(cloth.vertex_offset + cloth.vertex_count) as usize;
    let particle = model.particle_count - 2;
    {
        let q = state.particle_q.host_mut().unwrap();
        for p in &mut q[cloth] {
            *p += Vec3::new(0.0, 0.5, 3.0);
        }
        q[particle].z += 0.4;
        q[particle].y += 0.05;
    }
    state.particle_q.upload(engine.queue().unwrap()).unwrap();
    let after = caster
        .cast_scene(&engine, &scene, &state, &origins, &directions, 50.0)
        .unwrap();
    assert_eq!(after[0].shape_id, Some(0));
    assert!((after[0].t - 3.0).abs() < 1e-4, "{}", after[0].t);
    assert_eq!(after[1].shape_id, Some(ids.cloth));
    assert!((after[1].t - 1.5).abs() < 1e-4, "{}", after[1].t);
    let sphere = Vec3::new(0.5, 0.35, 1.9);
    let offset = 0.3 - sphere.y;
    let t = (4.0 - sphere.z) - (PARTICLE_RADIUS * PARTICLE_RADIUS - offset * offset).sqrt();
    assert_eq!(after[2].shape_id, Some(ids.particles));
    assert!((after[2].t - t).abs() < 1e-4, "{} vs {t}", after[2].t);
    assert_eq!(caster.query_stats().scene_builds, 1);
}

#[test]
#[ignore = "requires GPU"]
fn camera_depth_and_segmentation_cover_every_deformable() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (_, state, mut scene, ids) = setup(&engine);
    let mut colors = vec![Vec3::splat(0.5); scene.shape_id_count()];
    colors[ids.cloth as usize] = Vec3::new(1.0, 0.0, 0.0);
    colors[ids.particles as usize] = Vec3::new(0.0, 0.0, 1.0);
    scene.set_shape_colors(&engine, &colors).unwrap();
    let (width, height) = (120, 80);
    let config = TiledCameraConfig {
        width,
        height,
        channels: CameraChannels::DEPTH | CameraChannels::SHAPE_INDEX | CameraChannels::ALBEDO,
        intrinsics: Some(Intrinsics {
            fx: 60.0,
            fy: 60.0,
            cx: 60.0,
            cy: 40.0,
        }),
        ..Default::default()
    };
    let mut camera = TiledCamera::new(&engine, config, 1).unwrap();
    camera
        .set_camera_look_at(
            0,
            Vec3::new(0.2, 4.0, 4.0),
            Vec3::new(0.2, 0.4, 0.4),
            Vec3::Y,
        )
        .unwrap();
    camera.dispatch_scene(&engine, &scene, &state).unwrap();
    let depth = camera.download_depth(&engine).unwrap().to_vec();
    let shape = camera.download_shape_index(&engine).unwrap().to_vec();
    let albedo = camera.download_albedo(&engine).unwrap().to_vec();
    let pose = camera.poses_host().unwrap()[0];
    let projection = config.camera_model();
    let (mut edges, mut seen) = (0, [0usize; 5]);
    for y in 0..height {
        for x in 0..width {
            let i = camera.pixel_index(0, x, y);
            let d = pose.rotation * projection.pixel_direction(x, y);
            match trace(pose.position, d, &ids) {
                Some((id, t)) if shape[i] == id => {
                    assert!(
                        (depth[i] - t).abs() < 1e-3 * t,
                        "({x}, {y}) {} vs {t}",
                        depth[i]
                    );
                    seen[id as usize] += 1;
                }
                _ => edges += 1,
            }
        }
    }
    eprintln!("ids seen {seen:?}, {edges} edge pixels");
    assert!(
        edges * 100 <= (width * height) as usize,
        "{edges} pixels disagree"
    );
    assert!(seen.iter().all(|&n| n > 10), "{seen:?}");
    let pixel = |id: u32| {
        (0..shape.len())
            .find(|&i| shape[i] == id)
            .map(|i| albedo[i])
            .unwrap()
    };
    assert_eq!(pixel(ids.cloth), 0xff00_00ff);
    assert_eq!(pixel(ids.particles), 0xffff_0000);
}

#[test]
#[ignore = "requires GPU"]
fn lidar_returns_from_deformables_carry_their_color() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (_, state, mut scene, ids) = setup(&engine);
    let color = Vec3::new(0.2, 0.9, 0.4);
    let mut colors = vec![Vec3::splat(0.5); scene.shape_id_count()];
    colors[ids.cloth as usize] = color;
    scene.set_shape_colors(&engine, &colors).unwrap();
    let mut meta = ScanMetadata::new(Vec3::new(0.5, 3.0, 0.0), 1, 1);
    meta.forward = -Vec3::Y;
    meta.up = Vec3::X;
    meta.theta_range = (FRAC_PI_2, FRAC_PI_2);
    meta.phi_range = (0.0, 0.0);
    meta.max_distance = 50.0;
    let scan = LidarScan::grid(0, meta);
    let mut lidar = Lidar::new(&engine, 8).unwrap();
    let out = lidar.cast_scene(&engine, &scene, &state, &scan).unwrap();
    let hit = out.first_hit(0).unwrap();
    assert_eq!(hit.shape_id, Some(ids.cloth));
    assert!((hit.t - 2.0).abs() < 1e-4);
    let luminance = 0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z;
    let expected = luminance * (-scan.attenuation * 2.0).exp();
    assert!(
        (out.intensity[0] - expected).abs() < 1e-5,
        "{} vs {expected}",
        out.intensity[0]
    );
}
