//! LiDAR against analytic geometry: rangefinder rays, a room scan with range noise, rolling
//! shutter, intensity and echo selection, and host layouts with CPU rays against the GPU scan.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Real, Transform, Vec3};
use molla_sensors::{
    CpuRaycaster, Firing, Lidar, LidarBatchLimits, LidarDropout, LidarReflectivity, LidarScan,
    OusterModel, RangeNoise, ReturnFlags, RigidRays, ScanMetadata, ScanMotion, SensorScene,
    ShapeTexture, Texture, TexturePixels, TextureSampler, cast_host, luminance, primitive_uv,
};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc, ColliderGeometry};
use molla_sim::{BodyParams, Model, ModelBuilder, State};
use molla_solvers::rigid_world::RigidWorld;
use std::f64::consts::FRAC_PI_2;
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

fn upload(engine: &Engine, mut model: Model) -> (Model, State) {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    (model, state)
}

/// One ray from `origin` along unit `direction`.
fn ray(origin: Vec3, direction: Vec3) -> ScanMetadata {
    let up = if direction.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let up = (up - direction * direction.dot(up)).normalize();
    let mut s = ScanMetadata::new(origin, 1, 1);
    s.forward = direction;
    s.up = up;
    s.theta_range = (FRAC_PI_2, FRAC_PI_2);
    s.phi_range = (0.0, 0.0);
    s.max_distance = 50.0;
    s
}

#[test]
#[ignore = "requires GPU"]
fn rangefinder_rays_match_analytic_plane_and_sphere() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let ball = b.add_body(BodyParams::new().with_position(Vec3::new(0.0, 1.0, 0.0)));
    b.add_shape_sphere(ball, 0.5, Transform::IDENTITY).unwrap();
    let (model, state) = upload(&engine, b.build().unwrap());
    let mut lidar = Lidar::new(&engine, 1).unwrap();
    let diagonal = Vec3::new(1.0, -1.0, 0.0).normalize();
    let cases = [
        (Vec3::new(3.0, 2.0, 0.0), Vec3::NEG_Y, 2.0, 0, Vec3::Y),
        (
            Vec3::new(-2.0, 3.0, 1.0),
            diagonal,
            3.0 * 2f64.sqrt(),
            0,
            Vec3::Y,
        ),
        (Vec3::new(0.0, 1.0, -4.0), Vec3::Z, 3.5, 1, Vec3::NEG_Z),
        (
            Vec3::new(0.3, 1.0, -4.0),
            Vec3::Z,
            3.6,
            1,
            Vec3::new(0.6, 0.0, -0.8),
        ),
    ];
    for (i, (origin, direction, t, shape, normal)) in cases.into_iter().enumerate() {
        let scan = lidar
            .cast(
                &engine,
                &model,
                &state,
                &LidarScan::grid(0, ray(origin, direction)),
            )
            .unwrap();
        let hit = scan.first_hit(0).expect("rangefinder ray must hit");
        assert!((hit.t - t).abs() < 1e-4, "case {i}: t {} vs {t}", hit.t);
        assert_eq!(hit.shape_id, Some(shape), "case {i}");
        assert!(
            (hit.point - (origin + direction * t)).length() < 1e-4,
            "case {i}"
        );
        assert!(
            (hit.normal - normal).length() < 1e-4,
            "case {i}: {:?}",
            hit.normal
        );
        assert_eq!(scan.echoes[0], 1);
    }
    let mut near = ray(Vec3::new(3.0, 2.0, 0.0), Vec3::NEG_Y);
    near.min_distance = 2.5;
    let clipped = lidar
        .cast(&engine, &model, &state, &LidarScan::grid(0, near.clone()))
        .unwrap();
    assert!(
        clipped.first_hit(0).is_none(),
        "hit inside the minimum range"
    );
    near.min_distance = 1.5;
    near.max_distance = 1.9;
    let short = lidar
        .cast(&engine, &model, &state, &LidarScan::grid(0, near))
        .unwrap();
    assert!(short.first_hit(0).is_none(), "hit beyond the maximum range");
}

/// Inner faces of a 10 x 4 x 8 m room: axis, coordinate, as shape ids 0..6.
const ROOM: [(usize, Real); 6] = [(1, 0.0), (1, 4.0), (0, 5.0), (0, -5.0), (2, 4.0), (2, -4.0)];

fn room(b: &mut ModelBuilder) {
    let slab = |b: &mut ModelBuilder, center: Vec3, half: Vec3| {
        b.add_shape_box(BodyId::NONE, half, Transform::from_translation(center))
            .unwrap();
    };
    slab(b, Vec3::new(0.0, -0.5, 0.0), Vec3::new(6.0, 0.5, 5.0));
    slab(b, Vec3::new(0.0, 4.5, 0.0), Vec3::new(6.0, 0.5, 5.0));
    slab(b, Vec3::new(5.5, 2.0, 0.0), Vec3::new(0.5, 3.0, 5.0));
    slab(b, Vec3::new(-5.5, 2.0, 0.0), Vec3::new(0.5, 3.0, 5.0));
    slab(b, Vec3::new(0.0, 2.0, 4.5), Vec3::new(6.0, 3.0, 0.5));
    slab(b, Vec3::new(0.0, 2.0, -4.5), Vec3::new(6.0, 3.0, 0.5));
}

#[test]
#[ignore = "requires GPU"]
fn room_scan_lands_on_the_walls_within_range_noise() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    room(&mut b);
    let (model, state) = upload(&engine, b.build().unwrap());
    let vlp = ScanMetadata::vlp16(Vec3::new(0.5, 1.5, -0.3), Vec3::X, Vec3::Y);
    let rays = vlp.ray_count();
    let mut lidar = Lidar::new(&engine, rays).unwrap();
    let sigma = 0.01;
    for noise in [RangeNoise::default(), RangeNoise::new(sigma, 11)] {
        let scan = LidarScan::grid(3, vlp.clone()).with_noise(noise);
        let out = lidar.cast(&engine, &model, &state, &scan).unwrap();
        assert_eq!(
            out.hit_count(),
            rays as usize,
            "a closed room returns every pulse"
        );
        let mut residuals = Vec::with_capacity(rays as usize);
        for (i, hit) in out.hits.iter().enumerate() {
            let (axis, wall) = ROOM[hit.shape_id.unwrap() as usize];
            let (o, d) = (out.origins[i], out.directions[i]);
            let truth = (wall - o[axis]) / d[axis];
            residuals.push(hit.t - truth);
            assert!((hit.point - (o + d * hit.t)).length() < 1e-4, "ray {i}");
        }
        let n = residuals.len() as Real;
        let mean = residuals.iter().sum::<Real>() / n;
        let std = (residuals.iter().map(|r| (r - mean).powi(2)).sum::<Real>() / n).sqrt();
        let worst = residuals.iter().fold(0.0, |m: Real, r| m.max(r.abs()));
        if noise.std() == 0.0 {
            assert!(worst < 2e-4, "noise-free residual {worst}");
        } else {
            assert!(mean.abs() < 0.05 * sigma, "mean {mean}");
            assert!((std / sigma - 1.0).abs() < 0.05, "std {std}");
            assert!(worst < 6.0 * sigma, "worst {worst}");
        }
    }
}

#[test]
#[ignore = "requires GPU"]
fn presets_generate_their_host_layout_on_device_and_close_in_a_room() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    room(&mut b);
    let (model, state) = upload(&engine, b.build().unwrap());
    let (eye, forward, up) = (Vec3::new(0.5, 1.5, -0.3), Vec3::X, Vec3::Y);
    let presets = [
        ScanMetadata::ouster(OusterModel::Os0, 64, 512, 20.0, eye, forward, up).unwrap(),
        ScanMetadata::ouster(OusterModel::Os1, 128, 1024, 10.0, eye, forward, up).unwrap(),
        ScanMetadata::ouster(OusterModel::Os2, 32, 2048, 10.0, eye, forward, up).unwrap(),
        ScanMetadata::hdl64e(eye, forward, up, 10.0).unwrap(),
        ScanMetadata::vls128(eye, forward, up, 10.0).unwrap(),
        ScanMetadata::livox_mid40(eye, forward, up, 0.25, 0.08).unwrap(),
    ];
    let rays = presets.iter().map(ScanMetadata::ray_count).max().unwrap();
    let limits = LidarBatchLimits {
        max_beams: 8192,
        ..Default::default()
    };
    let mut lidar = Lidar::new_with_limits(&engine, rays, limits).unwrap();
    for (k, preset) in presets.into_iter().enumerate() {
        let scan = LidarScan::grid(k as u64, preset);
        let host = scan.layout().unwrap();
        let out = lidar.cast(&engine, &model, &state, &scan).unwrap();
        assert_eq!(out.directions.len(), host.directions.len(), "preset {k}");
        assert_eq!(out.hit_count(), host.directions.len(), "preset {k} leaks");
        for (i, hit) in out.hits.iter().enumerate() {
            assert!(
                (out.origins[i] - host.origins[i]).length() < 1e-5,
                "preset {k} ray {i}"
            );
            assert!(
                out.directions[i].angle_between(host.directions[i]) < 2e-5,
                "preset {k} ray {i}"
            );
            let (axis, wall) = ROOM[hit.shape_id.unwrap() as usize];
            let (o, d) = (out.origins[i], out.directions[i]);
            assert!(
                (hit.t - (wall - o[axis]) / d[axis]).abs() < 5e-4,
                "preset {k} ray {i}"
            );
        }
    }
}

fn wall_at_x(b: &mut ModelBuilder, x: Real) {
    b.add_shape_box(
        BodyId::NONE,
        Vec3::new(0.5, 30.0, 30.0),
        Transform::from_translation(Vec3::new(x + 0.5, 0.0, 0.0)),
    )
    .unwrap();
}

#[test]
#[ignore = "requires GPU"]
fn rolling_shutter_shifts_each_pulse_by_motion_over_its_firing_time() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    wall_at_x(&mut b, 10.0);
    let (model, state) = upload(&engine, b.build().unwrap());
    let (rows, columns, period) = (3, 24, 0.1);
    let mut grid = ScanMetadata::solid_state(
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        rows,
        columns,
        0.6,
        0.2,
        period,
    );
    grid.firing = Firing::Columns;
    let mut lidar = Lidar::new(&engine, rows * columns).unwrap();
    let still = lidar
        .cast(&engine, &model, &state, &LidarScan::grid(0, grid.clone()))
        .unwrap();
    let velocity = Vec3::new(0.0, 0.5, 3.0);
    let sliding = LidarScan::grid(0, grid.clone()).with_motion(ScanMotion {
        linear: velocity,
        angular: Vec3::ZERO,
    });
    let moved = lidar.cast(&engine, &model, &state, &sliding).unwrap();
    for pulse in 0..rows * columns {
        let t = period * Real::from(pulse % columns) / Real::from(columns);
        assert!(
            (moved.times[pulse as usize] - t).abs() < 1e-7,
            "pulse {pulse}"
        );
        let shift = moved.first_hit(pulse).unwrap().point - still.first_hit(pulse).unwrap().point;
        assert!(
            (shift - velocity * t).length() < 1e-4,
            "pulse {pulse}: {shift:?}"
        );
    }
    let last = still.pulse(rows - 1, columns - 1);
    let tail = moved.first_hit(last).unwrap().point - still.first_hit(last).unwrap().point;
    let expected = velocity * period * Real::from(columns - 1) / Real::from(columns);
    assert!(
        (tail - expected).length() < 1e-4,
        "last column moved {tail:?}"
    );
    let spin = ScanMotion {
        linear: Vec3::ZERO,
        angular: Vec3::new(0.0, 0.8, 0.0),
    };
    let turned = lidar
        .cast(
            &engine,
            &model,
            &state,
            &LidarScan::grid(0, grid.clone()).with_motion(spin),
        )
        .unwrap();
    for pulse in 0..rows * columns {
        let t = turned.times[pulse as usize];
        let direction = spin.rotation(t) * still.pulse_direction(pulse);
        assert!((turned.pulse_direction(pulse) - direction).length() < 1e-5);
        let hit = turned.first_hit(pulse).unwrap();
        assert!((hit.t - 10.0 / direction.x).abs() < 1e-4, "pulse {pulse}");
    }
    grid.firing = Firing::Sequential;
    let sequential = lidar
        .cast(&engine, &model, &state, &LidarScan::grid(0, grid))
        .unwrap();
    for pulse in 0..rows * columns {
        let t = period * Real::from(pulse) / Real::from(rows * columns);
        assert!((sequential.times[pulse as usize] - t).abs() < 1e-7);
    }
}

#[test]
#[ignore = "requires GPU"]
fn intensity_follows_albedo_incidence_and_range_and_picks_the_strongest_echo() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    wall_at_x(&mut b, 6.0);
    let color = Vec3::new(0.8, 0.6, 0.4);
    b.set_shape_visual_material(molla_core::ShapeId::from_index(0), color, 0.0, 0.5)
        .unwrap();
    let dark = b
        .add_shape_box(
            BodyId::NONE,
            Vec3::new(0.25, 2.0, 2.0),
            Transform::from_translation(Vec3::new(3.25, 0.0, -2.0)),
        )
        .unwrap();
    b.set_shape_visual_material(dark, Vec3::splat(0.05), 0.0, 0.5)
        .unwrap();
    let (model, state) = upload(&engine, b.build().unwrap());
    let mut lidar = Lidar::new(&engine, 32).unwrap();
    let attenuation = 0.05;
    let luminance = 0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z;
    for direction in [Vec3::X, Vec3::new(1.0, 0.3, 0.5).normalize()] {
        let mut scan = LidarScan::grid(0, ray(Vec3::new(0.0, 0.0, 1.0), direction));
        scan.attenuation = attenuation;
        let out = lidar.cast(&engine, &model, &state, &scan).unwrap();
        let t = 6.0 / direction.x;
        let expected = luminance * direction.x * (-attenuation * t).exp();
        assert!((out.hits[0].t - t).abs() < 1e-4);
        assert!(
            (out.intensity[0] - expected).abs() < 1e-5,
            "{} vs {expected}",
            out.intensity[0]
        );
    }
    let mut edge = ray(Vec3::new(0.0, 0.0, -0.02), Vec3::X);
    edge.subray_count = 32;
    edge.beam_divergence = 0.05;
    let mut scan = LidarScan::grid(0, edge);
    scan.attenuation = attenuation;
    let out = lidar.cast(&engine, &model, &state, &scan).unwrap();
    assert_eq!(out.echoes[0], 32);
    assert_eq!(
        out.first_hit(0).unwrap().shape_id,
        Some(dark.index() as u32)
    );
    assert_eq!(out.last_hit(0).unwrap().shape_id, Some(0));
    let strongest = out.strongest[0].unwrap() as usize;
    assert_eq!(out.hits[strongest].shape_id, Some(0));
    let peak = out.intensity.iter().cloned().fold(0.0, Real::max);
    assert_eq!(out.intensity[strongest], peak);
}

#[test]
#[ignore = "requires GPU"]
fn host_layout_and_cpu_rays_match_the_gpu_scan_of_a_rigid_scene() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut world = RigidWorld::new().unwrap();
    let collider = |world: &mut RigidWorld, kind, at: Vec3, geometry| {
        let body = world
            .scene
            .insert_body(BodyDesc {
                kind,
                params: BodyParams::new().with_pose(Transform::from_translation(at)),
                ..Default::default()
            })
            .unwrap();
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(body);
        world.scene.insert_collider(desc).unwrap();
    };
    collider(
        &mut world,
        BodyKind::Fixed,
        Vec3::new(0.0, -0.5, 0.0),
        ColliderGeometry::Cuboid {
            half_extents: Vec3::new(20.0, 0.5, 20.0),
        },
    );
    for (i, at) in [
        Vec3::new(3.0, 0.6, 0.4),
        Vec3::new(-2.0, 1.1, 2.5),
        Vec3::new(0.7, 0.9, -3.0),
    ]
    .into_iter()
    .enumerate()
    {
        let geometry = if i == 1 {
            ColliderGeometry::Cuboid {
                half_extents: Vec3::new(0.4, 0.8, 0.6),
            }
        } else {
            ColliderGeometry::Ball { radius: 0.6 }
        };
        collider(&mut world, BodyKind::Dynamic, at, geometry);
    }
    let model = world.scene.model();
    let scene = SensorScene::from_model(&engine, model, Default::default()).unwrap();
    let mut state = model.state().unwrap();
    state
        .body_q
        .host_mut()
        .unwrap()
        .copy_from_slice(world.scene.state().body_q.host().unwrap());
    state
        .upload_to_device(engine.device().unwrap(), engine.queue().unwrap())
        .unwrap();
    let mut grid = ScanMetadata::spinning(
        Vec3::new(0.1, 1.2, 0.0),
        Vec3::X,
        Vec3::Y,
        8,
        90,
        (-0.4, 0.1),
        10.0,
    );
    grid.subray_count = 3;
    grid.beam_divergence = 0.01;
    grid.beam_radius = 0.04;
    grid.max_distance = 30.0;
    let scan = LidarScan::grid(5, grid).with_motion(ScanMotion {
        linear: Vec3::new(1.5, 0.0, -0.5),
        angular: Vec3::new(0.0, 1.0, 0.0),
    });
    let mut lidar = Lidar::new(&engine, scan.ray_count().unwrap()).unwrap();
    let gpu = lidar.cast_scene(&engine, &scene, &state, &scan).unwrap();
    let mut caster = CpuRaycaster::default();
    let host = cast_host(
        &scan,
        &mut RigidRays {
            scene: &world.scene,
            caster: &mut caster,
        },
    )
    .unwrap();
    assert_eq!(host.hits.len(), gpu.hits.len());
    let mut hits = 0;
    for (i, (h, g)) in host.hits.iter().zip(&gpu.hits).enumerate() {
        assert!(
            (host.layout.origins[i] - gpu.origins[i]).length() < 1e-5,
            "ray {i}"
        );
        assert!((host.layout.directions[i] - gpu.directions[i]).length() < 1e-5);
        assert_eq!(
            h.t.is_finite(),
            g.shape_id.is_some(),
            "ray {i}: {} vs {}",
            h.t,
            g.t
        );
        if g.shape_id.is_some() {
            hits += 1;
            assert!((h.t - g.t).abs() < 1e-3, "ray {i}: {} vs {}", h.t, g.t);
            assert_eq!(h.body, g.body_id, "ray {i}");
        }
    }
    for pulse in 0..gpu.pulse_count() {
        assert!((host.layout.times[pulse as usize] - gpu.times[pulse as usize]).abs() < 1e-7);
    }
    assert!(
        hits > gpu.hits.len() / 2,
        "{hits} of {} rays hit",
        gpu.hits.len()
    );
    assert!(
        gpu.hits
            .iter()
            .any(|h| h.body_id != BodyId::NONE && h.shape_id != Some(0))
    );
}

#[test]
#[ignore = "requires GPU"]
fn intensity_reads_shape_reflectivity_through_textures() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    wall_at_x(&mut b, 10.0);
    let color = Vec3::new(0.8, 0.6, 0.4);
    b.set_shape_visual_material(molla_core::ShapeId::from_index(0), color, 0.0, 0.5)
        .unwrap();
    let (model, state) = upload(&engine, b.build().unwrap());
    let mut scene = SensorScene::from_model(&engine, &model, Default::default()).unwrap();
    let checker = [[1.0; 4], [0.0; 4], [0.0; 4], [1.0; 4]];
    let ramp: Vec<[f32; 4]> = (0..4)
        .map(|k| {
            let g = 0.2 + 0.25 * k as f32;
            [g, 0.5 * g, 1.0 - g, 1.0]
        })
        .collect();
    let textures = [
        Texture::new(2, 2, TexturePixels::LinearF32(&checker), Default::default()).unwrap(),
        Texture::new(
            4,
            1,
            TexturePixels::LinearF32(&ramp),
            TextureSampler::default(),
        )
        .unwrap(),
    ];
    for (id, texture) in textures.iter().enumerate() {
        scene
            .set_texture(&engine, id as u32, texture.clone())
            .unwrap();
    }
    let camera = ShapeTexture::new(0).with_scale([8.0, 8.0]);
    let painted = ShapeTexture::new(1)
        .with_scale([6.0, 6.0])
        .with_offset([0.1, 0.0]);
    scene.set_shape_texture(&engine, 0, Some(camera)).unwrap();

    let uv = |p: Vec3| {
        let local = [(p.x - 10.5) as f32, p.y as f32, p.z as f32];
        primitive_uv(2, [0.5, 30.0, 30.0], local, [-1.0, 0.0, 0.0])
    };
    let clear = |binding: ShapeTexture, size: [f32; 2], p: Vec3| {
        let st = binding.apply(uv(p));
        (0..2).all(|k| {
            let c = st[k] * size[k];
            (c - c.round()).abs() > 1e-3
        })
    };
    let albedo = |p: Vec3| {
        let texel = textures[0].sample(camera.apply(uv(p)));
        let c = color.as_vec3().to_array();
        luminance([0, 1, 2].map(|k| c[k] * texel[k]))
    };
    let cases = [
        None,
        Some(LidarReflectivity::new(0.35)),
        Some(LidarReflectivity::new(0.9).with_texture(painted)),
        None,
    ];
    let grid = ScanMetadata::solid_state(Vec3::ZERO, Vec3::X, Vec3::Y, 9, 9, 0.5, 0.5, 0.0);
    let mut scan = LidarScan::grid(4, grid);
    scan.attenuation = 0.02;
    let mut lidar = Lidar::new(&engine, 81).unwrap();
    for case in cases {
        scene.set_shape_reflectivity(&engine, 0, case).unwrap();
        assert_eq!(scene.shape_reflectivity(0), case);
        let out = lidar.cast_scene(&engine, &scene, &state, &scan).unwrap();
        let (mut checked, mut dark) = (0, 0);
        for (i, hit) in out.hits.iter().enumerate() {
            assert_eq!(hit.shape_id, Some(0));
            let p = hit.point;
            let (expected, edge_free) = match case {
                None => (albedo(p), clear(camera, [2.0, 2.0], p)),
                Some(r) => (
                    r.at(Some(&textures[1]), uv(p)),
                    r.texture.is_none() || clear(painted, [4.0, 1.0], p),
                ),
            };
            if !edge_free {
                continue;
            }
            let d = out.directions[i];
            let expected = Real::from(expected) * d.x * (-0.02 * hit.t).exp();
            assert!(
                (out.intensity[i] - expected).abs() < 2e-5,
                "{case:?} ray {i}: {} vs {expected}",
                out.intensity[i]
            );
            checked += 1;
            dark += usize::from(expected == 0.0);
        }
        assert!(
            checked > 50,
            "{case:?}: {checked} rays clear of texel edges"
        );
        if case.is_none() {
            assert!(dark > 10 && dark + 10 < checked, "{dark} dark of {checked}");
        }
    }

    let set = |scene: &mut SensorScene, shape, r| scene.set_shape_reflectivity(&engine, shape, r);
    assert!(set(&mut scene, 0, Some(LidarReflectivity::new(-0.1))).is_err());
    assert!(set(&mut scene, 0, Some(LidarReflectivity::new(f32::NAN))).is_err());
    let missing = LidarReflectivity::new(0.5).with_texture(ShapeTexture::new(2));
    assert!(set(&mut scene, 0, Some(missing)).is_err());
    assert!(set(&mut scene, 1, Some(LidarReflectivity::new(0.5))).is_err());
}

/// Horizontal fan of `columns` pulses over `hfov` from the origin along +X.
fn fan(columns: u32, hfov: Real, range: (Real, Real)) -> ScanMetadata {
    let mut s = ScanMetadata::solid_state(Vec3::ZERO, Vec3::X, Vec3::Y, 1, columns, hfov, 0.0, 0.0);
    (s.min_distance, s.max_distance) = range;
    s
}

#[test]
#[ignore = "requires GPU"]
fn dropout_follows_the_detection_limit_and_flags_every_lost_return() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    wall_at_x(&mut b, 10.0);
    b.set_shape_visual_material(molla_core::ShapeId::from_index(0), Vec3::ONE, 0.0, 0.5)
        .unwrap();
    let (model, state) = upload(&engine, b.build().unwrap());
    let mut lidar = Lidar::new(&engine, 4096).unwrap();
    let attenuation = 0.01;
    let wall = |d: Vec3| (d.z.abs() / d.x * 10.0 < 30.0).then(|| 10.0 / d.x);

    let limit = LidarDropout::detection(0.1, 6.4);
    let threshold = limit.threshold(attenuation);
    let mut scan =
        LidarScan::grid(1, fan(161, 160f64.to_radians(), (0.0, 100.0))).with_dropout(limit);
    scan.attenuation = attenuation;
    let out = lidar.cast(&engine, &model, &state, &scan).unwrap();
    let mut seen = [0; 3];
    for pulse in 0..161 {
        let (d, flags) = (out.directions[pulse], out.flags[pulse]);
        let expected = match wall(d) {
            None => ReturnFlags::MISS,
            Some(t) => {
                let margin = d.x * (-attenuation * t).exp() / (t * t) / threshold - 1.0;
                if margin.abs() < 1e-3 {
                    continue;
                }
                if margin < 0.0 {
                    ReturnFlags::WEAK
                } else {
                    ReturnFlags::NONE
                }
            }
        };
        assert_eq!(flags, expected, "pulse {pulse} {d:?}");
        assert_eq!(out.echoes[pulse], u32::from(expected == ReturnFlags::NONE));
        assert_eq!(out.first[pulse].is_some(), expected == ReturnFlags::NONE);
        seen[match expected {
            ReturnFlags::MISS => 0,
            ReturnFlags::WEAK => 1,
            _ => 2,
        }] += 1;
    }
    assert!(seen.iter().all(|&n| n > 10), "{seen:?}");

    let mut near = LidarScan::grid(2, fan(121, 120f64.to_radians(), (12.0, 100.0)));
    near.attenuation = attenuation;
    let out = lidar.cast(&engine, &model, &state, &near).unwrap();
    for pulse in 0..121 {
        let t = wall(out.directions[pulse]).unwrap();
        if (t - 12.0).abs() < 1e-4 {
            continue;
        }
        let expected = if t < 12.0 {
            ReturnFlags::NEAR
        } else {
            ReturnFlags::NONE
        };
        assert_eq!(out.flags[pulse], expected, "pulse {pulse} at {t}");
    }

    let random = LidarDropout::NONE.with_probability(0.0, 1.0, 77);
    let mut grid = ScanMetadata::solid_state(Vec3::ZERO, Vec3::X, Vec3::Y, 64, 64, 1.0, 1.0, 0.0);
    grid.max_distance = 20.0;
    let mut scan = LidarScan::grid(3, grid).with_dropout(random);
    scan.attenuation = attenuation;
    let out = lidar.cast(&engine, &model, &state, &scan).unwrap();
    let (mut dropped, mut expected_rate) = (0, 0.0);
    for pulse in 0..4096 {
        let d = out.directions[pulse];
        let t = 10.0 / d.x;
        let chance = random.probability_at(t, 20.0);
        let draw = random.sample(pulse as u32);
        expected_rate += chance / 4096.0;
        if (draw - chance).abs() < 1e-5 {
            continue;
        }
        let lost = draw < chance;
        dropped += usize::from(lost);
        let expected = if lost {
            ReturnFlags::DROPPED
        } else {
            ReturnFlags::NONE
        };
        assert_eq!(out.flags[pulse], expected, "pulse {pulse}");
        assert_eq!(out.hits[pulse].t.is_finite(), !lost);
    }
    let rate = dropped as Real / 4096.0;
    assert!(
        (rate - expected_rate).abs() < 0.03,
        "{rate} vs {expected_rate}"
    );

    let edge = Vec3::new(10.0, 0.0, 30.0).normalize();
    let mut beam = ray(Vec3::ZERO, edge);
    beam.subray_count = 16;
    beam.beam_divergence = 0.02;
    let out = lidar
        .cast(&engine, &model, &state, &LidarScan::grid(4, beam))
        .unwrap();
    assert!(out.echoes[0] > 0 && out.echoes[0] < 16, "{}", out.echoes[0]);
    assert_eq!(out.flags[0], ReturnFlags::MISS);
    assert!(out.flags[0].contains(ReturnFlags::MISS) && !out.flags[0].contains(ReturnFlags::WEAK));

    let bad = LidarDropout::NONE.with_probability(0.0, 1.5, 1);
    assert!(
        LidarScan::grid(5, fan(4, 0.1, (0.0, 10.0)))
            .with_dropout(bad)
            .validate()
            .is_err()
    );
}
