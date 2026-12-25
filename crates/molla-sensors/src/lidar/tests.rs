use super::*;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[test]
fn grid_validation_rejects_bad_metadata() {
    let ok = ScanMetadata::new(Vec3::ZERO, 32, 64);
    assert!(ok.validate().is_ok());
    let bad: [fn(&mut ScanMetadata); 14] = [
        |s| s.n_theta = 0,
        |s| s.n_phi = 0,
        |s| s.n_theta = u32::MAX,
        |s| s.theta_range = (1.0, 0.5),
        |s| s.theta_range = (0.0, f64::NAN),
        |s| s.phi_range = (-f64::MAX, f64::MAX),
        |s| s.max_distance = f64::INFINITY,
        |s| s.min_distance = s.max_distance,
        |s| s.beam_divergence = 2.0,
        |s| s.forward = Vec3::ZERO,
        |s| s.up = s.forward * 2.0,
        |s| s.origin = Vec3::splat(f64::NAN),
        |s| s.scan_time = -1.0,
        |s| {
            s.beams = Some(Arc::from([Beam {
                zenith: 1.0,
                azimuth: 0.0,
            }]))
        },
    ];
    for (i, change) in bad.iter().enumerate() {
        let mut s = ok.clone();
        change(&mut s);
        assert!(s.validate().is_err(), "case {i} accepted");
    }
}

#[test]
fn aerial_validation_rejects_bad_metadata() {
    let ok = AerialScanMetadata::new(Vec3::new(-5.0, 50.0, -5.0), Vec3::new(5.0, 50.0, 5.0), 1.0);
    assert!(ok.validate().is_ok());
    assert_eq!(ok.pulse_count(), 100);
    let bad: [fn(&mut AerialScanMetadata); 6] = [
        |s| std::mem::swap(&mut s.footprint_min, &mut s.footprint_max),
        |s| s.footprint_max.x = s.footprint_min.x,
        |s| s.scan_density = 0.0,
        |s| s.scan_density = f64::MAX,
        |s| s.cone_angle = 2.0,
        |s| s.max_distance = -1.0,
    ];
    for (i, change) in bad.iter().enumerate() {
        let mut s = ok;
        change(&mut s);
        assert!(s.validate().is_err(), "case {i} accepted");
    }
}

#[test]
fn grid_endpoints_line_up_with_frame_axes() {
    let s = ScanMetadata::new(Vec3::ZERO, 2, 4);
    assert!((s.rc_to_direction(0, 0) - Vec3::Y).length() < 1e-12);
    assert!((s.rc_to_direction(1, 0) + Vec3::Y).length() < 1e-12);
    let mut equator = ScanMetadata::new(Vec3::ZERO, 1, 5);
    equator.theta_range = (FRAC_PI_2, FRAC_PI_2);
    equator.phi_range = (0.0, TAU);
    assert!((equator.rc_to_direction(0, 0) - Vec3::Z).length() < 1e-12);
    let right = Vec3::Y.cross(Vec3::Z);
    assert!((equator.rc_to_direction(0, 1) - right).length() < 1e-12);
}

#[test]
fn cone_subrays_stay_inside_the_divergence_cone() {
    let axis = Vec3::new(0.3, -0.9, 0.2).normalize();
    for i in 0..16 {
        let d = cone_sample(axis, 0.15, 16, i);
        assert!((d.length() - 1.0).abs() < 1e-12);
        assert!(d.dot(axis) >= 0.15f64.cos() - 1e-9, "sub-ray {i}");
    }
    assert!((cone_sample(axis, 0.15, 16, 15).dot(axis) - 0.15f64.cos()).abs() < 1e-9);
    assert!((cone_sample(axis, 0.5, 8, 0) - axis).length() < 1e-12);
    assert!((cone_sample(axis, 0.0, 8, 5) - axis).length() < 1e-12);
}

#[test]
fn halton_stays_inside_the_unit_interval() {
    for i in 1..=64u32 {
        for base in [2, 3, 5, 7] {
            assert!((0.0..1.0).contains(&halton(i, base)));
        }
    }
    assert_eq!(halton(1, 2), 0.5);
    assert_eq!(halton(3, 2), 0.75);
}

#[test]
fn firing_times_follow_the_firing_order() {
    let mut s = ScanMetadata::new(Vec3::ZERO, 4, 10);
    s.scan_time = 0.1;
    s.firing = Firing::Columns;
    assert_eq!(s.firing_time(0), 0.0);
    assert!((s.firing_time(3 * 10 + 7) - 0.07).abs() < 1e-15);
    s.firing = Firing::Sequential;
    assert!((s.firing_time(3 * 10 + 7) - 0.1 * 37.0 / 40.0).abs() < 1e-15);
    s.firing = Firing::Simultaneous;
    assert_eq!(s.firing_time(39), 0.0);
    s.firing = Firing::Columns;
    s.scan_time = 0.0;
    assert_eq!(s.firing_time(39), 0.0);
}

#[test]
fn spinning_preset_covers_the_turn_without_a_seam_column() {
    let deg = PI / 180.0;
    let s = ScanMetadata::vlp16(Vec3::ZERO, Vec3::X, Vec3::Z);
    s.validate().unwrap();
    assert_eq!((s.n_theta, s.n_phi), (16, 1800));
    assert!((s.scan_time - 0.1).abs() < 1e-15);
    let elevation = |row| FRAC_PI_2 - s.angles(row, 0).0;
    assert!((elevation(0) - 15.0 * deg).abs() < 1e-12);
    assert!((elevation(15) + 15.0 * deg).abs() < 1e-12);
    assert!((elevation(1) - elevation(2) - 2.0 * deg).abs() < 1e-12);
    let step = s.angles(0, 1).1 - s.angles(0, 0).1;
    assert!((step - 0.2 * deg).abs() < 1e-12);
    assert!((s.angles(0, 1799).1 + step - TAU).abs() < 1e-12);
}

#[test]
fn beam_tables_replace_rows_and_offset_azimuth() {
    let mut s = ScanMetadata::new(Vec3::ZERO, 2, 3);
    s.forward = Vec3::X;
    s.up = Vec3::Z;
    s.phi_range = (0.0, 1.0);
    s.beams = Some(Arc::from([
        Beam {
            zenith: 1.2,
            azimuth: 0.05,
        },
        Beam {
            zenith: 1.9,
            azimuth: -0.05,
        },
    ]));
    assert_eq!(s.angles(0, 2), (1.2, 1.05));
    assert_eq!(s.angles(1, 1), (1.9, 0.45));
}

#[test]
fn layout_moves_and_turns_each_pulse_by_its_firing_time() {
    let mut s = ScanMetadata::spinning(
        Vec3::new(1.0, 2.0, 0.5),
        Vec3::X,
        Vec3::Z,
        4,
        36,
        (-0.2, 0.2),
        10.0,
    );
    s.beam_radius = 0.02;
    let still = LidarScan::grid(1, s.clone());
    let motion = ScanMotion {
        linear: Vec3::new(3.0, -1.0, 0.2),
        angular: Vec3::new(0.0, 0.0, 2.0),
    };
    let moving = still.clone().with_motion(motion);
    let (a, b) = (still.layout().unwrap(), moving.layout().unwrap());
    assert_eq!(a.origins.len(), 4 * 36);
    for pulse in 0..4 * 36u32 {
        let t = b.times[pulse as usize];
        assert!((t - 0.1 * Real::from(pulse % 36) / 36.0).abs() < 1e-15);
        let turn = motion.rotation(t);
        let i = pulse as usize;
        let beam = a.origins[i] - s.origin;
        assert!((b.origins[i] - (s.origin + motion.linear * t + turn * beam)).length() < 1e-12);
        assert!((b.directions[i] - turn * a.directions[i]).length() < 1e-12);
        let pose = motion.pose(Transform::from_translation(s.origin), t);
        assert!((pose.transform_point(beam) - b.origins[i]).length() < 1e-12);
    }
    assert!(motion.is_finite());
    assert!(
        !ScanMotion {
            angular: Vec3::new(0.0, Real::INFINITY, 0.0),
            ..motion
        }
        .is_finite()
    );
}

#[test]
fn beam_origins_sit_on_the_rotating_radius() {
    let mut s = ScanMetadata::spinning(Vec3::ZERO, Vec3::X, Vec3::Z, 2, 8, (-0.1, 0.1), 10.0);
    s.beam_radius = 0.015806;
    s.beam_height = 0.036;
    let layout = LidarScan::grid(0, s.clone()).layout().unwrap();
    for (i, origin) in layout.origins.iter().enumerate() {
        let encoder = s.angles(0, i as u32 % 8).1;
        let expected = Vec3::new(encoder.cos(), encoder.sin(), 0.0) * 0.015806 + Vec3::Z * 0.036;
        assert!((*origin - expected).length() < 1e-12, "ray {i}");
    }
}

#[test]
fn aerial_layout_spreads_origins_over_the_footprint() {
    let mut s = AerialScanMetadata::new(Vec3::new(0.0, 2.0, 0.0), Vec3::new(1.0, 2.0, 1.0), 3.0);
    s.subray_count = 4;
    s.beam_divergence = 0.1;
    s.cone_angle = 0.2;
    let layout = LidarScan::aerial(0, s).layout().unwrap();
    assert_eq!((layout.origins.len(), layout.times.len()), (12, 3));
    for p in 0..3 {
        let (origin, direction) = s.pulse(p as u32);
        assert_eq!(&layout.origins[p * 4..p * 4 + 4], &[origin; 4]);
        assert!((layout.directions[p * 4] - direction).length() < 1e-12);
        assert!(direction.dot(-Vec3::Y) >= 0.2f64.cos() - 1e-12);
        assert!((0.0..=1.0).contains(&origin.x) && origin.y == 2.0);
    }
}

#[test]
fn layout_rejects_counts_beyond_u32_before_allocating() {
    assert!(
        LidarScan::grid(0, ScanMetadata::new(Vec3::ZERO, u32::MAX, 2))
            .layout()
            .is_err()
    );
    let aerial = AerialScanMetadata::new(Vec3::ZERO, Vec3::ONE, f64::from(u32::MAX) * 2.0);
    assert!(LidarScan::aerial(0, aerial).layout().is_err());
    assert!(reserve::<Vec3>(usize::MAX).is_err());
}

#[test]
fn range_noise_is_seeded_standard_normal() {
    let noise = RangeNoise::new(0.02, 7);
    assert!((noise.std() - 0.02).abs() < 1e-12);
    let n = 20_000;
    let samples: Vec<Real> = (0..n).map(|i| noise.sample(i)).collect();
    let mean = samples.iter().sum::<Real>() / Real::from(n);
    let var = samples.iter().map(|s| (s - mean).powi(2)).sum::<Real>() / Real::from(n);
    assert!(mean.abs() < 0.03, "mean {mean}");
    assert!((var.sqrt() - 1.0).abs() < 0.03, "std {}", var.sqrt());
    assert_eq!(noise.sample(5), RangeNoise::new(0.02, 7).sample(5));
    assert_ne!(noise.sample(5), RangeNoise::new(0.02, 8).sample(5));
}

struct Plane {
    point: Vec3,
    normal: Vec3,
}

impl RayQuery for Plane {
    fn cast(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max: Real,
    ) -> Result<Vec<NearestHit>> {
        Ok(origins
            .iter()
            .zip(directions)
            .map(|(o, d)| {
                let t = (self.point - *o).dot(self.normal) / d.dot(self.normal);
                if t > 0.0 && t < max {
                    NearestHit {
                        t,
                        body: molla_core::BodyId::NONE,
                    }
                } else {
                    NearestHit::MISS
                }
            })
            .collect())
    }
}

#[test]
fn host_cast_clips_to_range_and_adds_seeded_noise() {
    let mut s = ScanMetadata::solid_state(Vec3::ZERO, Vec3::X, Vec3::Z, 5, 7, 0.6, 0.3, 0.05);
    s.min_distance = 0.5;
    s.max_distance = 20.0;
    let mut wall = Plane {
        point: Vec3::new(4.0, 0.0, 0.0),
        normal: Vec3::X,
    };
    let clean = cast_host(&LidarScan::grid(0, s.clone()), &mut wall).unwrap();
    for (i, hit) in clean.hits.iter().enumerate() {
        let p = clean.point(i).unwrap();
        assert!((p.x - 4.0).abs() < 1e-12, "ray {i}");
        assert!(hit.t >= 4.0);
    }
    assert_eq!(clean.first(3), Some(3));
    let noisy = cast_host(
        &LidarScan::grid(0, s.clone()).with_noise(RangeNoise::new(0.01, 3)),
        &mut wall,
    )
    .unwrap();
    let residual = (0..35).map(|i| noisy.hits[i].t - clean.hits[i].t);
    assert!(residual.clone().any(|r| r.abs() > 1e-4));
    assert!(residual.clone().all(|r| r.abs() < 0.06));
    let mut near = Plane {
        point: Vec3::new(0.3, 0.0, 0.0),
        normal: Vec3::X,
    };
    assert!(
        cast_host(&LidarScan::grid(0, s), &mut near)
            .unwrap()
            .hits
            .iter()
            .all(|h| !h.t.is_finite())
    );
}

#[test]
fn dropout_detects_the_reference_target_out_to_its_range() {
    let d = LidarDropout::detection(0.1, 90.0);
    let a = 0.004;
    let at = |t: Real| 0.1 * (-a * t).exp() / (t * t);
    assert!((d.threshold(a) / at(90.0) - 1.0).abs() < 1e-12);
    assert!(at(89.0) > d.threshold(a) && at(91.0) < d.threshold(a));
    assert_eq!(LidarDropout::NONE.threshold(a), 0.0);
    let p = LidarDropout::NONE.with_probability(0.1, 0.5, 3);
    assert!((p.probability_at(50.0, 100.0) - 0.3).abs() < 1e-12);
    assert_eq!(p.probability_at(500.0, 100.0), 0.5);
    let draws: Vec<_> = (0..20_000).map(|i| p.sample(i)).collect();
    assert!(draws.iter().all(|u| (0.0..1.0).contains(u)));
    let mean = draws.iter().sum::<Real>() / 20_000.0;
    assert!((mean - 0.5).abs() < 0.01, "{mean}");
    assert_ne!(p.sample(5), LidarDropout { seed: 4, ..p }.sample(5));
    for bad in [
        LidarDropout::detection(-0.1, 10.0),
        LidarDropout::detection(0.1, 0.0),
        LidarDropout::detection(Real::NAN, 1.0),
        p.with_probability(0.0, 1.1, 0),
    ] {
        assert!(bad.validate().is_err());
    }
    let scan = LidarScan::grid(0, ScanMetadata::new(Vec3::ZERO, 1, 1));
    assert!(
        scan.with_dropout(LidarDropout::detection(-1.0, 1.0))
            .validate()
            .is_err()
    );
    let flags = ReturnFlags::MISS | ReturnFlags::WEAK;
    assert!(flags.contains(ReturnFlags::WEAK) && !flags.contains(ReturnFlags::NEAR));
    assert!(flags.contains(ReturnFlags::NONE));
}
