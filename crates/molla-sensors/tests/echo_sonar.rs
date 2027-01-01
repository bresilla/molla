//! Sonar on the echo core against wall geometry, the sonar equation, the
//! Mackenzie sound speed and an imaging fan of a box on a seabed, cast on the
//! CPU through a rigid scene.

use molla_core::BodyId;
use molla_math::{Quat, Real, SpatialVector, Transform, Vec3};
use molla_sensors::echo::{
    Beam, EchoMaterial, EchoSurfaces, MaterialClass, Medium, SurfaceQuery,
    medium::mackenzie_sound_speed,
};
use molla_sensors::sonar::{
    ImagingSonar, ImagingSonarSpec, SideScan, SingleBeam, SingleBeamSpec, SonarImage,
};
use molla_sensors::{CpuRaycaster, RigidRays};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, RigidScene};
use std::f64::consts::PI;

fn ball(scene: &mut RigidScene, centre: Vec3, radius: Real) {
    let mut body = BodyDesc::default();
    body.params.pose = Transform::from_translation(centre);
    body.velocity = SpatialVector::new(Vec3::ZERO, Vec3::ZERO);
    let handle = scene.insert_body(body).unwrap();
    let mut collider = ColliderDesc::new(ColliderGeometry::Ball { radius });
    collider.parent = Some(handle);
    scene.insert_collider(collider).unwrap();
}

/// Static box; returns its shape index in the scene.
fn slab(scene: &mut RigidScene, pose: Transform, half: Vec3) -> u32 {
    let mut collider = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    collider.pose = pose;
    let handle = scene.insert_collider(collider).unwrap();
    scene.collider_index(handle).unwrap().0
}

/// Wall face at `range` along +X, turned by `tilt` about +Z.
fn wall(scene: &mut RigidScene, range: Real, tilt: Real) {
    let normal = Quat::from_rotation_z(tilt) * Vec3::X;
    slab(
        scene,
        Transform::new(normal * (range + 0.01), Quat::from_rotation_z(tilt)),
        Vec3::new(0.01, 3.0, 3.0),
    );
}

fn query<'a>(scene: &'a RigidScene, caster: &'a mut CpuRaycaster) -> RigidRays<'a> {
    RigidRays { scene, caster }
}

/// Smooth hard surface in air: near-total specular reflection, faint diffuse floor.
const SMOOTH: EchoMaterial = EchoMaterial {
    reflectance: 0.99,
    roughness: 0.0,
    diffuse: 1e-5,
};

fn db(x: Real) -> Real {
    10.0 * x.log10()
}

fn exact_air() -> SingleBeamSpec {
    SingleBeamSpec {
        assumed_speed: None,
        ..SingleBeamSpec::ultrasonic()
    }
}

#[test]
fn ultrasonic_reads_a_wall_at_its_range_and_image_source_level() {
    let surfaces = EchoSurfaces::uniform(SMOOTH);
    let spec = exact_air();
    for range in [0.4, 1.5, 3.0, 3.9] {
        let mut scene = RigidScene::new().unwrap();
        wall(&mut scene, range, 0.0);
        let mut caster = CpuRaycaster::default();
        let mut sonar = SingleBeam::new(spec, 1).unwrap();
        let ping = sonar
            .ping(
                &mut query(&scene, &mut caster),
                Transform::IDENTITY,
                BodyId::NONE,
                &surfaces,
            )
            .unwrap();
        let first = ping.first.expect("wall echo");
        assert!((first.range - range).abs() < 0.003, "{first:?}");
        assert!((first.time - 2.0 * range / spec.medium.speed()).abs() < 2e-5);
        let alpha = spec.medium.absorption(spec.frequency);
        let image = spec.source_level_db - 20.0 * (2.0 * range).log10() - 2.0 * alpha * range
            + db(SMOOTH.reflectance);
        assert!(
            (first.level_db - image).abs() < 0.5,
            "R {range}: {first:?} vs {image}"
        );
    }
    let mut scene = RigidScene::new().unwrap();
    wall(&mut scene, 1.5, 0.0);
    let mut caster = CpuRaycaster::default();
    let assumed = SingleBeamSpec {
        assumed_speed: Some(330.0),
        ..SingleBeamSpec::ultrasonic()
    };
    let mut nominal = SingleBeam::new(assumed, 1).unwrap();
    let ping = nominal
        .ping(
            &mut query(&scene, &mut caster),
            Transform::IDENTITY,
            BodyId::NONE,
            &surfaces,
        )
        .unwrap();
    let expected = 1.5 * 330.0 / Medium::AIR.speed();
    assert!((ping.first.unwrap().range - expected).abs() < 0.003);
}

/// A smooth wall turned by `tilt` returns its image-source level times the
/// two-way beam pattern `B(tilt)^2`, and nothing once that falls under the threshold.
#[test]
fn steep_smooth_walls_follow_the_beam_and_drop_out_past_it() {
    let surfaces = EchoSurfaces::uniform(SMOOTH);
    let spec = exact_air();
    let half_power = 0.5 * spec.beam.width[0];
    let null = 0.5 * spec.fov[0];
    let alpha = spec.medium.absorption(spec.frequency);
    let image = spec.source_level_db - 20.0 * 3f64.log10() - 3.0 * alpha + db(SMOOTH.reflectance);
    let first = |tilt: Real, threshold_db: Real| {
        let mut scene = RigidScene::new().unwrap();
        wall(&mut scene, 1.5, tilt);
        let mut caster = CpuRaycaster::default();
        let spec = SingleBeamSpec {
            threshold_db,
            ..spec
        };
        let mut sonar = SingleBeam::new(spec, 2).unwrap();
        sonar
            .ping(
                &mut query(&scene, &mut caster),
                Transform::IDENTITY,
                BodyId::NONE,
                &surfaces,
            )
            .unwrap()
            .first
    };
    for tilt in [
        0.0,
        0.5 * half_power,
        half_power,
        1.5 * half_power,
        0.8 * null,
    ] {
        let echo = first(tilt, 60.0).unwrap_or_else(|| panic!("no echo at tilt {tilt}"));
        let expected = image + 20.0 * spec.beam.power(tilt, 0.0).log10();
        assert!((echo.range - 1.5).abs() < 0.003, "tilt {tilt}: {echo:?}");
        assert!(
            (echo.level_db - expected).abs() < 1.0,
            "tilt {tilt}: {echo:?} vs {expected}"
        );
    }
    let past = 0.8 * null;
    assert!(image + 20.0 * spec.beam.power(past, 0.0).log10() < spec.threshold_db - 5.0);
    assert!(first(1.5 * half_power, spec.threshold_db).is_some());
    for tilt in [past, 0.95 * null, 1.1 * null, 1.4 * null] {
        let echo = first(tilt, spec.threshold_db);
        assert!(echo.is_none(), "tilt {tilt}: {echo:?}");
    }
}

/// The single beam carries the piston's main lobe only: rays past the first
/// null have no gain, rays inside it carry the pattern.
#[test]
fn single_beam_rays_past_the_first_null_carry_no_gain() {
    let spec = exact_air();
    let sonar = SingleBeam::new(spec, 1).unwrap();
    let null = (0.5 * spec.fov[0]).sin();
    let (mut inside, mut outside) = (0, 0);
    for ray in &sonar.grid().rays {
        let lateral = ray.direction.y.hypot(ray.direction.z);
        if lateral > 1.01 * null {
            assert_eq!(ray.gain, 0.0, "{ray:?}");
            outside += 1;
        } else if lateral < 0.99 * null {
            let pattern = spec.beam.power(ray.azimuth, ray.elevation);
            assert_eq!(ray.gain, pattern, "{ray:?}");
            inside += 1;
        }
    }
    assert!(inside > 100 && outside > 100, "{inside} {outside}");
}

#[test]
fn ultrasonic_reports_the_first_echo_only() {
    let surfaces = EchoSurfaces::uniform(SMOOTH);
    let mut scene = RigidScene::new().unwrap();
    wall(&mut scene, 2.0, 0.0);
    ball(&mut scene, Vec3::new(0.85, 0.1, 0.0), 0.05);
    let mut caster = CpuRaycaster::default();
    let mut sonar = SingleBeam::new(exact_air(), 3).unwrap();
    let ping = sonar
        .ping(
            &mut query(&scene, &mut caster),
            Transform::IDENTITY,
            BodyId::NONE,
            &surfaces,
        )
        .unwrap();
    let front = (Vec3::new(0.85, 0.1, 0.0)).length() - 0.05;
    let first = ping.first.unwrap();
    assert!((first.range - front).abs() < 0.005, "{:?}", ping.returns);
    assert_eq!(ping.returns.len(), 2, "{:?}", ping.returns);
    assert!(ping.returns.iter().any(|r| (r.range - 2.0).abs() < 0.01));
}

/// Sphere cross-section `pi a^2` seen from `D` in front of it, `(D / (D + a))^2` for the spherical wave.
fn sphere_target_strength(radius: Real, front: Real) -> Real {
    db(PI * radius * radius * (front / (front + radius)).powi(2) / (4.0 * PI))
}

#[test]
fn echo_level_follows_the_sonar_equation_in_sea_water() {
    let radius = 0.5;
    let surfaces = EchoSurfaces::uniform(EchoMaterial::MIRROR);
    for front in [10.0, 30.0, 60.0] {
        let mut scene = RigidScene::new().unwrap();
        ball(&mut scene, Vec3::new(front + radius, 0.0, 0.0), radius);
        let fov = 2.4 * (radius / front).asin();
        let spec = SingleBeamSpec {
            beam: Beam::uniform(1.0, 1.0),
            fov: [fov, fov],
            rays: [150, 150],
            ..SingleBeamSpec::echosounder()
        };
        let mut caster = CpuRaycaster::default();
        let mut sonar = SingleBeam::new(spec, 4).unwrap();
        let ping = sonar
            .ping(
                &mut query(&scene, &mut caster),
                Transform::IDENTITY,
                BodyId::NONE,
                &surfaces,
            )
            .unwrap();
        let first = ping.first.unwrap();
        let tl = spec.medium.transmission_loss(front, spec.frequency);
        let expected = spec.source_level_db - 2.0 * tl + sphere_target_strength(radius, front);
        assert!(
            (first.level_db - expected).abs() < 0.5,
            "D {front}: {} dB vs {expected} dB",
            first.level_db
        );
        assert!((first.range - front).abs() < 0.01, "{first:?}");
    }
}

#[test]
fn travel_time_follows_the_mackenzie_sound_speed() {
    let (t, s, depth) = (4.0, 35.0, 50.0);
    let medium = Medium::Water {
        temperature_c: t,
        salinity_ppt: s,
        depth_m: depth,
        ph: 8.0,
    };
    let speed = mackenzie_sound_speed(t, s, depth);
    let surfaces = EchoSurfaces::uniform(EchoMaterial::MIRROR);
    let mut scene = RigidScene::new().unwrap();
    wall(&mut scene, 25.0, 0.0);
    for assumed in [None, Some(1500.0)] {
        let spec = SingleBeamSpec {
            medium,
            assumed_speed: assumed,
            ..SingleBeamSpec::echosounder()
        };
        let mut caster = CpuRaycaster::default();
        let mut sonar = SingleBeam::new(spec, 5).unwrap();
        let first = sonar
            .ping(
                &mut query(&scene, &mut caster),
                Transform::IDENTITY,
                BodyId::NONE,
                &surfaces,
            )
            .unwrap()
            .first
            .unwrap();
        assert!(
            (first.time / (50.0 / speed) - 1.0).abs() < 2e-4,
            "{first:?}"
        );
        let expected = 25.0 * assumed.unwrap_or(speed) / speed;
        assert!(
            (first.range - expected).abs() < 0.01,
            "{assumed:?}: {first:?}"
        );
    }
}

/// Seabed z = 0 of sand with a 1 m rock cube at bearing 0.3 rad, 8 m out, its face turned to the sonar.
fn seabed_with_box(frequency: Real) -> (RigidScene, EchoSurfaces) {
    let mut scene = RigidScene::new().unwrap();
    let floor = slab(
        &mut scene,
        Transform::from_translation(Vec3::new(0.0, 0.0, -0.05)),
        Vec3::new(80.0, 80.0, 0.05),
    );
    let bearing: Real = 0.3;
    let cube = slab(
        &mut scene,
        Transform::new(
            Vec3::new(8.0 * bearing.cos(), 8.0 * bearing.sin(), 0.5),
            Quat::from_rotation_z(bearing),
        ),
        Vec3::splat(0.5),
    );
    let wave = Medium::SEA.wave();
    let mut surfaces = EchoSurfaces::uniform(EchoMaterial::ABSORBER);
    surfaces.set(floor, MaterialClass::Sand.material(wave, frequency));
    surfaces.set(cube, MaterialClass::Rock.material(wave, frequency));
    (scene, surfaces)
}

fn mean_db(image: &SonarImage, beams: std::ops::Range<usize>, ranges: [Real; 2]) -> Real {
    let mut sum = 0.0;
    let mut n = 0.0;
    for beam in beams {
        for bin in 0..image.bins {
            let r = image.range(bin);
            if r >= ranges[0] && r < ranges[1] {
                sum += image.intensity(beam, bin);
                n += 1.0;
            }
        }
    }
    image.source_level_db + db(sum / n)
}

fn beams_near(image: &SonarImage, bearing: Real, half: Real) -> std::ops::Range<usize> {
    let inside: Vec<usize> = (0..image.beams)
        .filter(|&b| (image.bearings[b] - bearing).abs() <= half)
        .collect();
    inside[0]..inside[inside.len() - 1] + 1
}

#[test]
fn imaging_fan_shows_a_box_on_the_seabed_with_its_shadow() {
    let spec = ImagingSonarSpec {
        beams: 64,
        fov: [90f64.to_radians(), 20f64.to_radians()],
        rays_per_beam: [2, 120],
        bins: 256,
        max_range: 15.0,
        noise_db: Some(40.0),
        ..ImagingSonarSpec::forward_looking()
    };
    let (scene, surfaces) = seabed_with_box(spec.frequency);
    let pose = Transform::new(Vec3::new(0.0, 0.0, 2.0), Quat::from_rotation_y(0.25));
    let mut caster = CpuRaycaster::default();
    let mut sonar = ImagingSonar::new(spec, 6).unwrap();
    let (image, _) = sonar
        .ping(
            &mut query(&scene, &mut caster),
            pose,
            BodyId::NONE,
            &surfaces,
        )
        .unwrap();
    let (beam, bin) = image.brightest();
    let face = (Vec3::new(7.5 * 0.3f64.cos(), 7.5 * 0.3f64.sin(), 0.5) - pose.position).length();
    let beam_width = spec.fov[0] / spec.beams as Real;
    assert!(
        (image.bearings[beam] - 0.3).abs() < 0.5 / 7.5 + beam_width,
        "beam {beam}"
    );
    assert!(
        (image.range(bin) - face).abs() < 0.3,
        "{} vs {face}",
        image.range(bin)
    );

    let shadow = mean_db(&image, beams_near(&image, 0.3, 0.03), [10.0, 13.5]);
    let open = mean_db(&image, beams_near(&image, -0.3, 0.03), [10.0, 13.5]);
    assert!(
        shadow < open - 10.0,
        "shadow {shadow} dB, open seabed {open} dB"
    );
    let water = mean_db(&image, 0..image.beams, [0.5, 4.0]);
    assert!(
        water < open - 20.0,
        "water column {water} dB, seabed {open} dB"
    );

    let patch = beams_near(&image, -0.3, 0.15);
    let cells: Vec<Real> = patch
        .flat_map(|b| (0..image.bins).map(move |i| (b, i)))
        .filter(|&(_, i)| (10.0..12.0).contains(&image.range(i)))
        .map(|(b, i)| image.intensity(b, i))
        .collect();
    let mean = cells.iter().sum::<Real>() / cells.len() as Real;
    let var = cells.iter().map(|x| (x - mean).powi(2)).sum::<Real>() / cells.len() as Real;
    let contrast = var.sqrt() / mean;
    assert!((contrast - 1.0).abs() < 0.35, "speckle contrast {contrast}");
}

#[test]
fn side_scan_lines_show_a_box_and_its_shadow_on_one_side() {
    let spec = ImagingSonarSpec::side_scan();
    let mut scene = RigidScene::new().unwrap();
    let floor = slab(
        &mut scene,
        Transform::from_translation(Vec3::new(0.0, 0.0, -0.05)),
        Vec3::new(80.0, 80.0, 0.05),
    );
    let cube = slab(
        &mut scene,
        Transform::from_translation(Vec3::new(0.0, -12.0, 1.0)),
        Vec3::splat(1.0),
    );
    let wave = Medium::SEA.wave();
    let mut surfaces = EchoSurfaces::uniform(EchoMaterial::ABSORBER);
    surfaces.set(floor, MaterialClass::Sand.material(wave, spec.frequency));
    surfaces.set(cube, MaterialClass::Rock.material(wave, spec.frequency));
    let mut caster = CpuRaycaster::default();
    let mut sidescan = SideScan::new(spec, 0.35, 7).unwrap();
    let pose = Transform::from_translation(Vec3::new(0.0, 0.0, 5.0));
    let lines = sidescan
        .ping(
            &mut query(&scene, &mut caster),
            pose,
            BodyId::NONE,
            &surfaces,
        )
        .unwrap();
    assert_eq!(sidescan.waterfall.len(), 1);
    let step = spec.bin_width();
    let range = |i: usize| spec.min_range + i as Real * step;
    let peak = (0..lines.starboard.len())
        .max_by(|&a, &b| lines.starboard[a].total_cmp(&lines.starboard[b]))
        .unwrap();
    assert!(
        (11.0..12.6).contains(&range(peak)),
        "starboard peak at {}",
        range(peak)
    );
    let mean = |line: &[Real], lo: Real, hi: Real| {
        let picked: Vec<Real> = (0..line.len())
            .filter(|&i| (lo..hi).contains(&range(i)))
            .map(|i| 10f64.powf(0.1 * line[i]))
            .collect();
        db(picked.iter().sum::<Real>() / picked.len() as Real)
    };
    let (shadow, open) = (
        mean(&lines.starboard, 14.0, 18.0),
        mean(&lines.port, 14.0, 18.0),
    );
    assert!(shadow < open - 10.0, "shadow {shadow} dB vs port {open} dB");
}

/// Physical optics gives a smooth plane one matched-filter triangle: past the
/// pulse the envelope stays 40 dB under the wall's peak.
#[test]
fn a_smooth_wall_leaves_no_tail_past_its_pulse() {
    let surfaces = EchoSurfaces::uniform(SMOOTH);
    let spec = exact_air();
    let res = spec.resolution();
    for range in [0.5, 1.0, 2.0, 3.0] {
        let mut scene = RigidScene::new().unwrap();
        wall(&mut scene, range, 0.0);
        let mut caster = CpuRaycaster::default();
        let ping = SingleBeam::new(spec, 3)
            .unwrap()
            .ping(
                &mut query(&scene, &mut caster),
                Transform::IDENTITY,
                BodyId::NONE,
                &surfaces,
            )
            .unwrap();
        let level = |i: usize| ping.level_db(i, spec.source_level_db);
        let peak = (0..ping.envelope.len())
            .map(level)
            .fold(Real::MIN, Real::max);
        let tail = (0..ping.envelope.len())
            .filter(|&i| ping.start + i as Real * ping.step > range + 1.2 * res)
            .map(level)
            .fold(Real::MIN, Real::max);
        assert!(
            tail < peak - 40.0,
            "R {range}: tail {tail} dB, peak {peak} dB"
        );
    }
}

/// Worlds laid 50 m apart, each a sonar behind a cover on its own mount, a
/// floor and a wall at its own range, the middle sonar reaching short of its
/// wall: a batched ping gives each sonar its ping alone, and the ping it gets
/// in a scene of its world only.
#[test]
fn sonars_pinged_together_match_each_world_pinged_alone() {
    let surfaces = EchoSurfaces::uniform(SMOOTH);
    let mirrors = EchoSurfaces::uniform(EchoMaterial {
        diffuse: 0.0,
        ..SMOOTH
    });
    let walls = [0.8, 1.4, 2.0];
    let reach = [4.0, 1.0, 4.0];
    let spec = |w: usize| SingleBeamSpec {
        multipath: Some(0.5),
        max_range: reach[w],
        ..exact_air()
    };
    let origin = |w: usize| Vec3::new(0.0, 50.0 * w as Real, 0.0);
    let build = |worlds: &[usize]| {
        let mut scene = RigidScene::new().unwrap();
        let mut mounts = Vec::new();
        for &w in worlds {
            let at = origin(w);
            slab(
                &mut scene,
                Transform::from_translation(at + Vec3::new(walls[w] + 0.01, 0.0, 0.0)),
                Vec3::new(0.01, 3.0, 3.0),
            );
            slab(
                &mut scene,
                Transform::from_translation(at + Vec3::new(1.5, 0.0, -0.31)),
                Vec3::new(3.0, 3.0, 0.01),
            );
            let mut body = BodyDesc::default();
            body.params.pose = Transform::from_translation(at);
            let handle = scene.insert_body(body).unwrap();
            let mut cover = ColliderDesc::new(ColliderGeometry::Cuboid {
                half_extents: Vec3::new(0.005, 0.2, 0.2),
            });
            cover.parent = Some(handle);
            cover.pose = Transform::from_translation(Vec3::new(0.06, 0.0, 0.0));
            scene.insert_collider(cover).unwrap();
            mounts.push((
                Transform::from_translation(at),
                scene.body_index(handle).unwrap(),
            ));
        }
        (scene, mounts)
    };
    let sonar = |w: usize| SingleBeam::new(spec(w), 7 + w as u64).unwrap();

    let (scene, mounts) = build(&[0, 1, 2]);
    let mut caster = CpuRaycaster::default();
    let mut sonars: Vec<SingleBeam> = (0..3).map(sonar).collect();
    let batch = SingleBeam::ping_many(
        &mut sonars,
        &mut query(&scene, &mut caster),
        &mounts,
        &surfaces,
    )
    .unwrap();
    for (w, ping) in batch.iter().enumerate() {
        let (pose, mount) = mounts[w];
        if walls[w] < reach[w] {
            let first = ping.first.unwrap_or_else(|| panic!("world {w}: no echo"));
            assert!(
                (first.range - walls[w]).abs() < 0.003,
                "world {w}: {first:?}"
            );
            assert!(
                ping.echoes.iter().any(|e| e.bounced),
                "world {w}: no bounce"
            );
        } else {
            assert!(ping.first.is_none(), "world {w}: {:?}", ping.first);
        }
        assert!(ping.echoes.iter().all(|e| e.body != mount), "world {w}");

        let alone = sonar(w)
            .ping(&mut query(&scene, &mut caster), pose, mount, &surfaces)
            .unwrap();
        assert_eq!(ping.echoes, alone.echoes, "world {w} alone");
        assert_eq!(ping.envelope, alone.envelope, "world {w} alone");
        assert_eq!(ping.returns, alone.returns, "world {w} alone");

        let shared = sonar(w)
            .ping(&mut query(&scene, &mut caster), pose, mount, &mirrors)
            .unwrap();
        let (single, single_mounts) = build(&[w]);
        let (pose, mount) = single_mounts[0];
        let own = sonar(w)
            .ping(&mut query(&single, &mut caster), pose, mount, &mirrors)
            .unwrap();
        let peak = own.envelope.iter().map(|a| a.norm()).fold(0.0, Real::max);
        let error = shared
            .envelope
            .iter()
            .zip(&own.envelope)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, Real::max);
        assert_eq!(shared.envelope.len(), own.envelope.len());
        assert!(error <= 1e-9 * peak, "world {w}: {error} of {peak}");
    }
    let mut short = vec![sonar(0)];
    let mut rays = query(&scene, &mut caster);
    assert!(SingleBeam::ping_many(&mut short, &mut rays, &mounts, &surfaces).is_err());
    assert!(
        rays.cast_surfaces(&[Vec3::ZERO], &[Vec3::X], 1.0, &[])
            .is_err()
    );
}

/// Consecutive pings of a still scene give the same echoes, bit for bit.
#[test]
fn still_pings_repeat_their_echoes() {
    let (scene, surfaces) = seabed_with_box(ImagingSonarSpec::forward_looking().frequency);
    let pose = Transform::new(Vec3::new(0.0, 0.0, 2.0), Quat::from_rotation_y(0.25));
    let mut caster = CpuRaycaster::default();
    let spec = ImagingSonarSpec {
        beams: 16,
        rays_per_beam: [2, 60],
        bins: 128,
        max_range: 15.0,
        ..ImagingSonarSpec::forward_looking()
    };
    let mut fan = ImagingSonar::new(spec, 6).unwrap();
    let mut single = SingleBeam::new(exact_air(), 6).unwrap();
    let mut fans = Vec::new();
    let mut pings = Vec::new();
    for _ in 0..2 {
        let mut rays = query(&scene, &mut caster);
        fans.push(
            fan.ping(&mut rays, pose, BodyId::NONE, &surfaces)
                .unwrap()
                .1,
        );
        let ping = single.ping(&mut rays, pose, BodyId::NONE, &surfaces);
        pings.push(ping.unwrap().echoes);
    }
    assert!(fans[0].iter().any(|e| e.diffuse.norm_sqr() > 0.0));
    assert!(pings[0].iter().any(|e| e.diffuse.norm_sqr() > 0.0));
    assert_eq!(fans[0], fans[1]);
    assert_eq!(pings[0], pings[1]);
}
