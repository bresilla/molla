use super::*;
use crate::lidar::LidarScan;

const FORWARD: Vec3 = Vec3::X;
const UP: Vec3 = Vec3::Z;
const ORIGIN: Vec3 = Vec3::new(1.0, -2.0, 0.5);

/// Elevation above the horizon and azimuth clockwise from `FORWARD` seen from `UP` (deg).
fn bearing(d: Vec3) -> (Real, Real) {
    let right = FORWARD.cross(UP);
    let d = d.normalize();
    (
        d.dot(UP).asin() / DEG,
        d.dot(right).atan2(d.dot(FORWARD)) / DEG,
    )
}

fn close(a: Real, b: Real, tol: Real) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn ouster_presets_spread_uniform_channels_over_the_datasheet_field_of_view() {
    for (model, fov, range, fwhm) in [
        (OusterModel::Os0, 90.0, (0.0, 100.0), 0.35),
        (OusterModel::Os1, 45.0, (0.5, 170.0), 0.18),
        (OusterModel::Os2, 22.5, (0.0, 400.0), 0.09),
    ] {
        for channels in [32, 64, 128] {
            for (columns, rate) in [(512, 20.0), (1024, 10.0), (2048, 10.0)] {
                let s = ScanMetadata::ouster(model, channels, columns, rate, ORIGIN, FORWARD, UP)
                    .unwrap();
                s.validate().unwrap();
                assert_eq!((s.n_theta, s.n_phi), (channels, columns));
                assert_eq!((s.min_distance, s.max_distance), range);
                assert!(close(s.beam_divergence, 0.5 * fwhm * DEG, 1e-15));
                assert!(close(s.scan_time, 1.0 / rate, 1e-15));
                let step = fov / Real::from(channels - 1);
                for c in 0..channels {
                    let (e, az) = bearing(s.rc_to_direction(c, 0));
                    assert!(
                        close(e, 0.5 * fov - step * Real::from(c), 1e-9),
                        "{model:?} {c}"
                    );
                    assert!(close(az, 0.0, 1e-9));
                }
                let (_, turn) = bearing(s.rc_to_direction(channels / 2, 1));
                assert!(close(turn, 360.0 / Real::from(columns), 1e-9));
                assert!(close(
                    s.firing_time(3),
                    3.0 / (rate * Real::from(columns)),
                    1e-15
                ));
            }
        }
    }
    let os1 = |channels, columns, rate| {
        ScanMetadata::ouster(
            OusterModel::Os1,
            channels,
            columns,
            rate,
            ORIGIN,
            FORWARD,
            UP,
        )
    };
    assert!(os1(96, 1024, 10.0).is_err());
    assert!(os1(128, 2048, 20.0).is_err());
    assert!(os1(128, 4096, 5.0).is_err());
}

#[test]
fn hdl64e_preset_has_the_two_block_layout_and_the_manual_columns() {
    for (rate, columns) in [(5.0, 4167), (10.0, 2083), (15.0, 1389), (20.0, 1042)] {
        let s = ScanMetadata::hdl64e(ORIGIN, FORWARD, UP, rate).unwrap();
        s.validate().unwrap();
        assert_eq!((s.n_theta, s.n_phi), (64, columns));
        assert_eq!(s.max_distance, 120.0);
    }
    let s = ScanMetadata::hdl64e(ORIGIN, FORWARD, UP, 10.0).unwrap();
    let rows: Vec<_> = (0..64).map(|r| bearing(s.rc_to_direction(r, 0))).collect();
    assert!(rows.iter().all(|&(_, az)| close(az, 0.0, 1e-9)));
    assert!(close(rows[0].0, 2.0, 1e-9) && close(rows[63].0, -24.8, 1e-9));
    assert!(close(rows[0].0 - rows[63].0, 26.8, 1e-9));
    for r in 1..64 {
        let gap = rows[r - 1].0 - rows[r].0;
        let expected = match r {
            1..=31 => 1.0 / 3.0,
            32 => 2.0 - 31.0 / 3.0 + 9.3,
            _ => 0.5,
        };
        assert!(close(gap, expected, 1e-9), "row {r}: {gap}");
    }
    assert!(ScanMetadata::hdl64e(ORIGIN, FORWARD, UP, 4.0).is_err());
    assert!(ScanMetadata::hdl64e(ORIGIN, FORWARD, UP, 25.0).is_err());
}

#[test]
fn vls128_preset_matches_the_laser_table_and_rotational_corrections() {
    let s = ScanMetadata::vls128(ORIGIN, FORWARD, UP, 10.0).unwrap();
    s.validate().unwrap();
    assert_eq!((s.n_theta, s.n_phi), (128, 1876));
    assert_eq!(s.max_distance, 245.0);
    let rows: Vec<_> = (0..128).map(|r| bearing(s.rc_to_direction(r, 0))).collect();
    for (i, &(e, lead)) in rows.iter().enumerate() {
        assert!(close(e, VLS128_ELEVATION[i], 1e-9), "laser {i}");
        assert!(close(lead, -VLS128_ROTATION[i % 8], 1e-9), "laser {i}");
    }
    assert!(close(rows[0].0, -11.742, 1e-9) && close(rows[0].1, 6.354, 1e-9));
    assert!(close(rows[36].0, -25.0, 1e-9) && close(rows[59].0, 15.0, 1e-9));
    assert!(close(rows[7].1, -6.354, 1e-9) && close(rows[124].1, -0.911, 1e-9));
    let mut sorted: Vec<_> = rows.iter().map(|r| r.0).collect();
    sorted.sort_by(Real::total_cmp);
    let gaps: Vec<_> = sorted.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(gaps.iter().all(|&g| g > 0.1));
    assert_eq!(gaps.iter().filter(|&&g| close(g, 0.11, 1e-9)).count(), 103);
    assert!(close(sorted[0], -25.0, 1e-12) && close(sorted[127], 15.0, 1e-12));
    for rate in [5.0, 20.0] {
        let s = ScanMetadata::vls128(ORIGIN, FORWARD, UP, rate).unwrap();
        assert_eq!(s.n_phi, (1.0 / (rate * 53.3e-6)).round() as u32);
    }
    assert!(ScanMetadata::vls128(ORIGIN, FORWARD, UP, 30.0).is_err());
}

#[test]
fn clockwise_presets_lay_out_beam_origins_on_the_turning_radius() {
    let mut s = ScanMetadata::vls128(ORIGIN, FORWARD, UP, 10.0).unwrap();
    s.beam_radius = 0.05;
    let column = s.n_phi / 4;
    let layout = LidarScan::grid(1, s.clone()).layout().unwrap();
    let pulse = (5 * s.n_phi + column) as usize;
    let (_, encoder) = bearing(layout.origins[pulse] - ORIGIN);
    let expected = 360.0 * Real::from(column) / Real::from(s.n_phi);
    assert!(close(encoder, expected, 1e-9), "{encoder} {expected}");
    let (e, lead) = bearing(layout.directions[pulse]);
    assert!(close(e, VLS128_ELEVATION[5], 1e-9));
    assert!(close(lead - expected, -VLS128_ROTATION[5], 1e-9));
}

#[test]
fn mid40_rosette_fills_its_cone_and_never_repeats_a_frame() {
    let frame = |start| ScanMetadata::livox_mid40(ORIGIN, FORWARD, UP, start, 0.1).unwrap();
    let s = frame(0.0);
    s.validate().unwrap();
    assert_eq!((s.n_theta, s.n_phi), (10_000, 1));
    assert_eq!(s.max_distance, 260.0);
    assert!(close(s.scan_time, 0.1, 1e-15));
    assert!(close(s.firing_time(7), 7e-5, 1e-15));
    let half = 19.2;
    let off_axis = |s: &ScanMetadata, i| s.rc_to_direction(i, 0).angle_between(FORWARD) / DEG;
    let angles: Vec<_> = (0..s.n_theta).map(|i| off_axis(&s, i)).collect();
    assert!(angles.iter().all(|&a| a <= half + 1e-9));
    assert!(angles.iter().cloned().fold(0.0, Real::max) > half - 0.05);
    assert!(angles.iter().cloned().fold(90.0, Real::min) < 1.0);
    let first = s.rc_to_direction(0, 0);
    assert!(close(off_axis(&s, 0), half, 1e-9));
    assert!(first.dot(UP).abs() < 1e-12 && first.dot(UP.cross(FORWARD)) > 0.0);

    let rpm = TAU / 60.0;
    for i in [1, 333, 9_999] {
        let t = Real::from(i) * 1e-5;
        let (a, b) = (-4664.0 * rpm * t, 7294.0 * rpm * t);
        let arm = 0.25 * 38.4 * DEG;
        let (x, y) = (arm * (a.cos() + b.cos()), arm * (a.sin() + b.sin()));
        let rho = x.hypot(y);
        let side = UP.cross(FORWARD) * y.atan2(x).cos() + UP * y.atan2(x).sin();
        let expected = FORWARD * rho.cos() + side * rho.sin();
        assert!(
            s.rc_to_direction(i, 0).angle_between(expected) < 1e-9,
            "pulse {i}"
        );
    }

    let cells = |frames: &[ScanMetadata]| {
        let mut hit = std::collections::HashSet::new();
        for f in frames {
            for i in 0..f.n_theta {
                let d = f.rc_to_direction(i, 0);
                let (y, z) = (d.y / d.x, d.z / d.x);
                hit.insert(((y / 0.002).floor() as i32, (z / 0.002).floor() as i32));
            }
        }
        hit.len()
    };
    let later = frame(0.1);
    assert!((0..later.n_theta).all(
        |i| later.beams.as_ref().unwrap()[i as usize] != s.beams.as_ref().unwrap()[i as usize]
    ));
    let one = cells(std::slice::from_ref(&s));
    let five: Vec<_> = (0..5).map(|k| frame(0.1 * Real::from(k))).collect();
    assert!(
        cells(&five) as Real > 3.0 * one as Real,
        "{} {one}",
        cells(&five)
    );
    assert!(ScanMetadata::livox_mid40(ORIGIN, FORWARD, UP, 0.0, 0.0).is_err());
}
