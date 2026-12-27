//! Echo core and FMCW radar against the radar equation, Doppler and resolution,
//! cast on the CPU through a rigid scene.

use molla_core::BodyId;
use molla_math::{Quat, Real, SpatialVector, Transform, Vec3};
use molla_sensors::echo::{
    Beam, Complex64, EchoMaterial, EchoSetup, EchoSurfaces, Medium, ray_grid, scatter::trace,
};
use molla_sensors::radar::{Radar, RadarSpec, Window, ca_threshold};
use molla_sensors::{CpuRaycaster, RayFilter, RigidRays};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, RigidScene};
use std::f64::consts::PI;

fn ball(scene: &mut RigidScene, centre: Vec3, radius: Real, velocity: Vec3) {
    let mut body = BodyDesc::default();
    body.params.pose = Transform::from_translation(centre);
    body.velocity = SpatialVector::new(velocity, Vec3::ZERO);
    let handle = scene.insert_body(body).unwrap();
    let mut collider = ColliderDesc::new(ColliderGeometry::Ball { radius });
    collider.parent = Some(handle);
    scene.insert_collider(collider).unwrap();
}

fn slab(scene: &mut RigidScene, pose: Transform, half: Vec3) {
    let mut collider = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    collider.pose = pose;
    scene.insert_collider(collider).unwrap();
}

fn setup(surfaces: &EchoSurfaces, wavelength: Real) -> EchoSetup<'_> {
    EchoSetup {
        pose: Transform::IDENTITY,
        velocity: Vec3::ZERO,
        wavelength,
        absorption: 0.0,
        max_range: 500.0,
        surfaces,
        multipath: None,
        seed: 1,
        filter: RayFilter::ALL,
        cell_spread: None,
    }
}

/// Coherent cross-section `4 pi R^4 |sum a|^2` of every echo at range about `range`.
fn coherent_rcs(scene: &RigidScene, fov: Real, rays: u32, range: Real, wavelength: Real) -> Real {
    let surfaces = EchoSurfaces::uniform(EchoMaterial::MIRROR);
    let grid = ray_grid([fov, fov], [rays, rays], &Beam::uniform(1.0, 1.0));
    let mut caster = CpuRaycaster::default();
    let mut query = RigidRays {
        scene,
        caster: &mut caster,
    };
    let echoes = trace(&mut query, &grid, &setup(&surfaces, wavelength)).unwrap();
    let sum: Complex64 = echoes.iter().map(|e| e.amplitude).sum();
    4.0 * PI * range.powi(4) * sum.norm_sqr()
}

fn db(x: Real) -> Real {
    10.0 * x.log10()
}

/// Sphere cross-section `pi r^2` seen from `D` in front of it, with the
/// spherical-wave spreading of a convex mirror, `(D / (D + r))^2`.
fn sphere_rcs(radius: Real, front: Real) -> Real {
    PI * radius * radius * (front / (front + radius)).powi(2)
}

#[test]
fn smooth_sphere_returns_its_optical_cross_section() {
    let wavelength = Medium::RADIO.wavelength(24e9);
    let radius = 0.3;
    let mut errors = Vec::new();
    for (range, rays, tolerance) in [
        (10.0, 140, 0.25),
        (20.0, 140, 0.25),
        (40.0, 110, 0.25),
        (10.0, 12, 1.5),
    ] {
        let mut scene = RigidScene::new().unwrap();
        ball(&mut scene, Vec3::new(range, 0.0, 0.0), radius, Vec3::ZERO);
        let fov = 2.2 * (radius / range).asin();
        let rcs = coherent_rcs(&scene, fov, rays, range - radius, wavelength);
        let error = db(rcs) - db(sphere_rcs(radius, range - radius));
        errors.push((range, rays, error, tolerance));
    }
    assert!(errors.iter().all(|e| e.2.abs() < e.3), "{errors:?}");
}

#[test]
fn flat_plate_returns_its_physical_optics_cross_section() {
    let wavelength = Medium::RADIO.wavelength(24e9);
    let side: Real = 0.2;
    let expected = 4.0 * PI * (side * side).powi(2) / (wavelength * wavelength);
    for range in [20.0, 40.0, 80.0] {
        let mut scene = RigidScene::new().unwrap();
        slab(
            &mut scene,
            Transform::from_translation(Vec3::new(range + 0.005, 0.0, 0.0)),
            Vec3::new(0.005, 0.5 * side, 0.5 * side),
        );
        let fov = 2.0 * (0.5 * side / range).atan();
        let rcs = coherent_rcs(&scene, fov, 40, range, wavelength);
        assert!(
            (db(rcs) - db(expected)).abs() < 0.3,
            "R {range}: {} dBsm vs {} dBsm",
            db(rcs),
            db(expected)
        );
        let mut tilted = RigidScene::new().unwrap();
        slab(
            &mut tilted,
            Transform::new(
                Vec3::new(range + 0.005, 0.0, 0.0),
                Quat::from_rotation_z(0.35),
            ),
            Vec3::new(0.005, 0.5 * side, 0.5 * side),
        );
        let off = coherent_rcs(&tilted, 1.3 * fov, 52, range, wavelength);
        assert!(
            db(off) < db(expected) - 20.0,
            "tilted plate {} dBsm",
            db(off)
        );
    }
}

#[test]
fn lambert_plate_scatters_mu_area_cos_squared() {
    let wavelength = Medium::RADIO.wavelength(77e9);
    let (side, range, mu) = (1.0, 15.0, 0.05);
    for tilt in [0.0, 0.5, 1.0] {
        let mut scene = RigidScene::new().unwrap();
        slab(
            &mut scene,
            Transform::new(Vec3::new(range, 0.0, 0.0), Quat::from_rotation_z(tilt)),
            Vec3::new(0.001, 0.5 * side, 0.5 * side),
        );
        let surfaces = EchoSurfaces::uniform(EchoMaterial::lambert(mu));
        let grid = ray_grid([0.08, 0.08], [160, 160], &Beam::uniform(1.0, 1.0));
        let mut caster = CpuRaycaster::default();
        let mut query = RigidRays {
            scene: &scene,
            caster: &mut caster,
        };
        let echoes = trace(&mut query, &grid, &setup(&surfaces, wavelength)).unwrap();
        let incoherent: Real = echoes
            .iter()
            .map(|e| 4.0 * PI * e.range.powi(4) * e.power())
            .sum();
        let expected = mu * side * side * tilt.cos().powi(2);
        assert!(
            (incoherent / expected - 1.0).abs() < 0.03,
            "tilt {tilt}: {incoherent} vs {expected}"
        );
    }
}

fn quiet(spec: RadarSpec) -> RadarSpec {
    RadarSpec {
        thermal_noise: false,
        ..spec
    }
}

fn scan(
    scene: &RigidScene,
    radar: &mut Radar,
    surfaces: &EchoSurfaces,
) -> molla_sensors::radar::RadarFrame {
    let mut caster = CpuRaycaster::default();
    let mut query = RigidRays {
        scene,
        caster: &mut caster,
    };
    radar
        .scan(&mut query, Transform::IDENTITY, BodyId::NONE, surfaces)
        .unwrap()
}

/// Narrow-beam radar spec whose rays resolve a 0.25 m sphere at 8 to 25 m.
fn narrow(fov: Real, rays: u32) -> RadarSpec {
    RadarSpec {
        fov: [fov, fov],
        rays: [rays, rays],
        beam: Beam::uniform(1.0, 1.0),
        ..RadarSpec::default()
    }
}

#[test]
fn detected_power_follows_the_radar_equation() {
    let surfaces = EchoSurfaces::uniform(EchoMaterial::MIRROR);
    let radius = 0.25;
    for range in [8.0, 14.0, 25.0] {
        let mut scene = RigidScene::new().unwrap();
        ball(
            &mut scene,
            Vec3::new(range + radius, 0.0, 0.0),
            radius,
            Vec3::ZERO,
        );
        let fov = 2.4 * (radius / range).asin();
        let mut radar = Radar::new(quiet(narrow(fov, 300)), 3).unwrap();
        let frame = scan(&scene, &mut radar, &surfaces);
        assert_eq!(frame.detections.len(), 1, "{:?}", frame.detections);
        let d = frame.detections[0];
        let spec = radar.spec();
        let lambda = spec.wavelength();
        let sigma = sphere_rcs(radius, range);
        let expected_mw = 10f64.powf(0.1 * spec.transmit_power_dbm)
            * 10f64.powf(0.2 * spec.antenna_gain_dbi)
            * lambda
            * lambda
            * sigma
            / ((4.0 * PI).powi(3) * range.powi(4));
        assert!(
            (d.power_dbm - db(expected_mw)).abs() < 0.4,
            "R {range}: {} dBm vs {} dBm",
            d.power_dbm,
            db(expected_mw)
        );
        assert!((db(d.rcs) - db(sigma)).abs() < 0.4, "{d:?}");
        assert!(
            (d.range - range).abs() < 0.3 * spec.range_resolution(),
            "{d:?}"
        );
        assert!(
            d.azimuth.abs() < 0.02 && d.radial_velocity.abs() < 0.05,
            "{d:?}"
        );
    }
}

#[test]
fn doppler_shift_is_two_v_f_over_c() {
    let surfaces = EchoSurfaces::uniform(EchoMaterial::MIRROR);
    let radius = 0.25;
    let range = 12.0;
    for speed in [-5.0, -1.3, 2.7, 6.1] {
        let mut scene = RigidScene::new().unwrap();
        ball(
            &mut scene,
            Vec3::new(range + radius, 0.0, 0.0),
            radius,
            Vec3::new(speed, 0.0, 0.0),
        );
        let fov = 2.4 * (radius / range).asin();
        let mut radar = Radar::new(quiet(narrow(fov, 40)), 5).unwrap();
        let frame = scan(&scene, &mut radar, &surfaces);
        assert_eq!(frame.detections.len(), 1, "{:?}", frame.detections);
        let spec = radar.spec();
        let doppler =
            -2.0 * frame.detections[0].radial_velocity * spec.carrier / spec.medium.speed();
        let expected = -2.0 * speed * spec.carrier / spec.medium.speed();
        let bin = 1.0 / (spec.chirps as Real * spec.chirp_time);
        assert!(
            (doppler - expected).abs() < 0.1 * bin,
            "v {speed}: {doppler} Hz vs {expected} Hz (bin {bin} Hz)"
        );
        for echo in &frame.echoes {
            let along = echo.point.normalize().x;
            assert!((echo.radial_velocity - speed * along).abs() < 1e-6);
        }
    }
}

#[test]
fn targets_inside_one_resolution_cell_merge() {
    let surfaces = EchoSurfaces::uniform(EchoMaterial::MIRROR);
    let spec = RadarSpec {
        window: Window::Hann,
        ..narrow(0.0, 0)
    };
    let dr = spec.range_resolution();
    let radius = 0.05;
    let count = |separation: Real| {
        let mut scene = RigidScene::new().unwrap();
        let base = 10.0;
        ball(&mut scene, Vec3::new(base, 0.3, 0.0), radius, Vec3::ZERO);
        ball(
            &mut scene,
            Vec3::new(base + separation, -0.3, 0.0),
            radius,
            Vec3::ZERO,
        );
        let mut radar = Radar::new(
            quiet(RadarSpec {
                fov: [0.1, 0.012],
                rays: [400, 48],
                array: [1, 1],
                angle_bins: [1, 1],
                ..spec.clone()
            }),
            9,
        )
        .unwrap();
        scan(&scene, &mut radar, &surfaces).detections.len()
    };
    assert_eq!(count(0.4 * dr), 1);
    assert_eq!(count(3.0 * dr), 2);

    let angle = |separation: Real| {
        let mut scene = RigidScene::new().unwrap();
        let r = 10.0;
        for a in [-0.5 * separation, 0.5 * separation] {
            ball(
                &mut scene,
                Vec3::new(r * a.cos(), r * a.sin(), 0.0),
                radius,
                Vec3::ZERO,
            );
        }
        let mut radar = Radar::new(
            quiet(RadarSpec {
                fov: [separation + 0.04, 0.012],
                rays: [((separation + 0.04) / 0.00025) as u32, 48],
                ..spec.clone()
            }),
            11,
        )
        .unwrap();
        scan(&scene, &mut radar, &surfaces).detections
    };
    let resolution = spec.angle_resolution()[0];
    let merged = angle(0.3 * resolution);
    assert_eq!(merged.len(), 1, "{merged:?}");
    let split = angle(2.0 * resolution);
    assert_eq!(split.len(), 2, "{split:?}");
    let mut azimuths: Vec<Real> = split.iter().map(|d| d.azimuth).collect();
    azimuths.sort_by(|a, b| a.total_cmp(b));
    for (found, truth) in azimuths.iter().zip([-resolution, resolution]) {
        assert!((found - truth).abs() < 0.02 * resolution, "{split:?}");
    }
}

/// Sum of all echoes of a rough square plate `side` wide, held by a body at
/// `plate`, seen by a uniform `fov` fan of `rays` squared at `sensor`.
fn rough_sum(
    plate: Transform,
    side: Real,
    sensor: Transform,
    fov: Real,
    rays: u32,
    wavelength: Real,
    seeds: std::ops::Range<u64>,
) -> Vec<Complex64> {
    let mut scene = RigidScene::new().unwrap();
    let mut body = BodyDesc::default();
    body.params.pose = plate;
    let handle = scene.insert_body(body).unwrap();
    let mut collider = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.001, 0.5 * side, 0.5 * side),
    });
    collider.parent = Some(handle);
    scene.insert_collider(collider).unwrap();
    let surfaces = EchoSurfaces::uniform(EchoMaterial::lambert(0.05));
    let grid = ray_grid([fov, fov], [rays, rays], &Beam::uniform(1.0, 1.0));
    let mut caster = CpuRaycaster::default();
    let mut query = RigidRays {
        scene: &scene,
        caster: &mut caster,
    };
    seeds
        .map(|seed| {
            let setup = EchoSetup {
                pose: sensor,
                seed,
                ..setup(&surfaces, wavelength)
            };
            let echoes = trace(&mut query, &grid, &setup).unwrap();
            echoes.iter().map(|e| e.amplitude).sum()
        })
        .collect()
}

/// Complex correlation of two sets of echoes.
fn correlation(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    let power = |x: &[Complex64]| x.iter().map(|v| v.norm_sqr()).sum::<Real>();
    let cross: Complex64 = a.iter().zip(b).map(|(a, b)| a.conj() * b).sum();
    cross / (power(a) * power(b)).sqrt()
}

const PLATE_RANGE: Real = 9.0;

fn plate_at(range: Real) -> Transform {
    Transform::from_translation(Vec3::new(range, 0.0, 0.0))
}

#[test]
fn rough_echo_power_is_exponential_about_the_lambert_mean() {
    let wavelength = Medium::RADIO.wavelength(77e9);
    let (fov, rays) = (0.03, 14);
    let beam = PLATE_RANGE * fov;
    let mut power = Vec::new();
    for k in 0..900 {
        let shift = Vec3::new(0.0, Real::from(k % 30) - 14.5, Real::from(k / 30) - 14.5);
        let sensor = Transform::from_translation(shift * 1.2 * beam);
        let sum = rough_sum(
            plate_at(PLATE_RANGE),
            40.0 * beam,
            sensor,
            fov,
            rays,
            wavelength,
            3..4,
        );
        power.push(4.0 * PI * PLATE_RANGE.powi(4) * sum[0].norm_sqr());
    }
    let n = power.len() as Real;
    let mean = power.iter().sum::<Real>() / n;
    let expected = 0.05 * beam * beam;
    assert!(
        (mean / expected - 1.0).abs() < 0.12,
        "mean {mean} vs {expected}"
    );
    for level in [0.5, 1.0, 2.0, 3.0] {
        let share = power.iter().filter(|p| **p > level * mean).count() as Real / n;
        assert!(
            (share - (-level).exp()).abs() < 0.05,
            "above {level}: {share}"
        );
    }
}

#[test]
fn speckle_turns_with_range_and_fades_with_angle() {
    let wavelength = Medium::RADIO.wavelength(77e9);
    let (side, fov, rays) = (0.3, 0.05, 60);
    let sums = |plate: Transform, sensor: Transform| {
        rough_sum(plate, side, sensor, fov, rays, wavelength, 0..400)
    };
    let still = sums(plate_at(PLATE_RANGE), Transform::IDENTITY);
    for (share, turn) in [(0.125, -0.5 * PI), (0.25, -PI)] {
        let moved = sums(
            plate_at(PLATE_RANGE + share * wavelength),
            Transform::IDENTITY,
        );
        let expected = Complex64::from_polar(1.0, turn);
        let got = correlation(&still, &moved);
        assert!(
            (got - expected).norm() < 0.02,
            "{share} wavelengths in range: {got}"
        );
    }
    let null = wavelength / (2.0 * side);
    for (share, expected) in [(0.25, 0.900), (0.5, 0.637), (1.0, 0.0), (1.5, 0.212)] {
        let turn = Quat::from_rotation_z(share * null);
        let turned = sums(
            Transform::new(Vec3::X * PLATE_RANGE, turn),
            Transform::IDENTITY,
        );
        let centre = Vec3::X * PLATE_RANGE;
        let walked = sums(
            plate_at(PLATE_RANGE),
            Transform::new(centre - turn * centre, turn),
        );
        for (label, echoes) in [("turned target", turned), ("moved sensor", walked)] {
            let got = correlation(&still, &echoes).norm();
            assert!(
                (got - expected).abs() < 0.1,
                "{label} by {share} of the null: {got} vs {expected}"
            );
        }
    }
}

#[test]
fn speckle_does_not_depend_on_the_ray_grid() {
    let wavelength = Medium::RADIO.wavelength(77e9);
    let plate = Transform::new(Vec3::X * PLATE_RANGE, Quat::from_rotation_z(0.7));
    let [coarse, fine] = [52, 68].map(|rays| {
        rough_sum(
            plate,
            2.0,
            Transform::IDENTITY,
            0.05,
            rays,
            wavelength,
            0..400,
        )
    });
    let got = correlation(&coarse, &fine);
    assert!((got - 1.0).norm() < 0.05, "52 against 68 rays: {got}");
}

#[test]
fn a_still_scene_repeats_bit_for_bit() {
    let mut scene = RigidScene::new().unwrap();
    slab(
        &mut scene,
        Transform::new(Vec3::new(8.0, 0.0, 0.0), Quat::from_rotation_z(0.4)),
        Vec3::new(0.05, 2.0, 2.0),
    );
    let surfaces = EchoSurfaces::uniform(EchoMaterial::lambert(0.05));
    let mut radar = Radar::new(quiet(narrow(0.4, 120)), 3).unwrap();
    let first = scan(&scene, &mut radar, &surfaces);
    let second = scan(&scene, &mut radar, &surfaces);
    assert!(first.echoes.iter().any(|e| e.diffuse.norm_sqr() > 0.0));
    assert_eq!(first.echoes, second.echoes);
    assert_eq!(first.map.power, second.map.power);
    assert_eq!(first.detections, second.detections);
}

/// The echo of a rough plate is exponentially distributed and in step over the channels, the noise
/// of each channel is its own: both together give the share of radars that find the plate.
#[test]
fn a_fading_plate_is_found_as_often_as_calculated() {
    let spec = narrow(0.03, 40);
    let range = 60.0 * spec.range_resolution();
    let half = 0.2;
    let mut scene = RigidScene::new().unwrap();
    let pose = Transform::from_translation(Vec3::new(range + 0.05, 0.0, 0.0));
    slab(&mut scene, pose, Vec3::new(0.05, half, half));
    let channels = spec.channels() as Real;
    let mut radar = Radar::new(spec.clone(), 0).unwrap();
    let nothing = EchoSurfaces::uniform(EchoMaterial::ABSORBER);
    let noise = scan(&scene, &mut radar, &nothing).noise_power * channels;
    let per_mu = spec.link_constant() * (2.0 * half).powi(2) / (4.0 * PI * range.powi(4));
    let [guard, train] = [spec.cfar.guard, spec.cfar.train];
    let side = |k: usize| 2 * (guard[k] + train[k]) + 1;
    let cells = side(0) * side(1) - (2 * guard[0] + 1) * (2 * guard[1] + 1);
    let limit = ca_threshold(cells, spec.cfar.false_alarm);
    let looks = 800;
    for ratio in [15.0, 50.0, 200.0] {
        let surfaces = EchoSurfaces::uniform(EchoMaterial::lambert(ratio * noise / per_mu));
        let found = (0..looks)
            .filter(|&seed| {
                let mut radar = Radar::new(spec.clone(), 1000 + seed).unwrap();
                let frame = scan(&scene, &mut radar, &surfaces);
                frame
                    .detections
                    .iter()
                    .any(|d| (d.range - range).abs() < 0.5 && d.radial_velocity.abs() < 0.5)
            })
            .count() as Real
            / looks as Real;
        let mean = ratio + 1.0 / channels;
        let others = (1.0 - 1.0 / (channels * mean)).powf(1.0 - channels);
        let expected = (-limit / mean).exp() * others;
        let band = 4.0 * (expected * (1.0 - expected) / looks as Real).sqrt();
        assert!(
            (found - expected).abs() < band + 0.01,
            "{ratio}: found {found}, calculated {expected} +/- {band}"
        );
    }
}
