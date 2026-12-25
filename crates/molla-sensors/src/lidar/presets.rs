//! Beam tables and timing of commercial LiDARs, from their public datasheets and manuals.
//!
//! Spinning presets turn clockwise seen from `up`, as the real units do: their metadata
//! measures zenith from `-up`, so the scan azimuth grows towards `forward × up`. Beam rows
//! keep the manufacturer's channel order.

use super::{Beam, Firing, ScanMetadata};
use molla_core::{Error, Result};
use molla_math::{Real, Vec3};
use std::f64::consts::{FRAC_PI_2, TAU};
use std::sync::Arc;

const DEG: Real = std::f64::consts::PI / 180.0;

/// Member of the Ouster OS family, hardware revision 7.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OusterModel {
    Os0,
    Os1,
    Os2,
}

impl OusterModel {
    /// Vertical field of view (deg), minimum and maximum range (m), beam divergence FWHM (deg).
    fn spec(self) -> (Real, Real, Real, Real) {
        match self {
            Self::Os0 => (90.0, 0.0, 100.0, 0.35),
            Self::Os1 => (45.0, 0.5, 170.0, 0.18),
            Self::Os2 => (22.5, 0.0, 400.0, 0.09),
        }
    }
}

/// Velodyne VLS-128 elevation of laser `i` (deg).
#[allow(clippy::approx_constant)]
const VLS128_ELEVATION: [Real; 128] = [
    -11.742, -1.99, 3.4, -5.29, -0.78, 4.61, -4.08, 1.31, -6.5, -1.11, 4.28, -4.41, 0.1, 6.48,
    -3.2, 2.19, -3.86, 1.53, -9.244, -1.77, 2.74, -5.95, -0.56, 4.83, -2.98, 2.41, -6.28, -0.89,
    3.62, -5.07, 0.32, 7.58, -0.34, 5.18, -3.64, 1.75, -25.0, -2.43, 2.96, -5.73, 0.54, 9.7, -2.76,
    2.63, -7.65, -1.55, 3.84, -4.85, 3.18, -5.51, -0.12, 5.73, -4.3, 1.09, -16.042, -2.21, 4.06,
    -4.63, 0.76, 15.0, -3.42, 1.97, -6.85, -1.33, -5.62, -0.23, 5.43, -3.53, 0.98, -19.582, -2.32,
    3.07, -4.74, 0.65, 11.75, -2.65, 1.86, -7.15, -1.44, 3.95, -2.1, 3.29, -5.4, -0.01, 4.5, -4.19,
    1.2, -13.565, -1.22, 4.17, -4.52, 0.87, 6.08, -3.31, 2.08, -6.65, 1.42, -10.346, -1.88, 3.51,
    -6.06, -0.67, 4.72, -3.97, 2.3, -6.39, -1.0, 4.39, -5.18, 0.21, 6.98, -3.09, 4.98, -3.75, 1.64,
    -8.352, -2.54, 2.85, -5.84, -0.45, 8.43, -2.87, 2.52, -6.17, -1.66, 3.73, -4.96, 0.43,
];

/// Velodyne VLS-128 rotational correction of laser `i` is entry `i % 8` (deg).
const VLS128_ROTATION: [Real; 8] = [-6.354, -4.548, -2.732, -0.911, 0.911, 2.732, 4.548, 6.354];

/// Average VLS-128 firing sequence (s).
const VLS128_FIRING: Real = 53.3e-6;

/// Livox Mid-40 prism rates (rpm).
const MID40_RPM: (Real, Real) = (-4664.0, 7294.0);

impl ScanMetadata {
    /// Spinning sensor turning clockwise seen from `up`, `columns` per turn at `rate_hz`:
    /// beam `c` at `beams[c].0` above the horizon, leading the encoder azimuth by `beams[c].1`
    /// in the turning direction (rad).
    #[allow(clippy::too_many_arguments)]
    pub fn clockwise(
        origin: Vec3,
        forward: Vec3,
        up: Vec3,
        beams: impl IntoIterator<Item = (Real, Real)>,
        columns: u32,
        rate_hz: Real,
        range: (Real, Real),
    ) -> Self {
        let table: Arc<[Beam]> = beams
            .into_iter()
            .map(|(elevation, lead)| Beam {
                zenith: FRAC_PI_2 + elevation,
                azimuth: lead,
            })
            .collect();
        let step = TAU / Real::from(columns.max(1));
        Self {
            forward,
            up: -up,
            phi_range: (0.0, TAU - step),
            beams: Some(table.clone()),
            min_distance: range.0,
            max_distance: range.1,
            firing: Firing::Columns,
            scan_time: 1.0 / rate_hz,
            ..Self::new(origin, table.len() as u32, columns)
        }
    }

    /// Ouster OS0, OS1 or OS2 (Rev7) with `channels` uniformly spaced beams (32, 64 or 128)
    /// and a lidar mode of `columns` per turn at `rate_hz`: 512 or 1024 at 10 or 20 Hz, 2048 at
    /// 10 Hz. Channel 0 is the highest beam. Vertical field of view: OS0 ±45°, OS1 ±22.5°,
    /// OS2 ±11.25°. Range: OS0 100 m, OS1 0.5 m to 170 m, OS2 400 m. `beam_divergence` is
    /// half the full-width divergence: OS0 0.35°, OS1 0.18°, OS2 0.09°. Beam azimuth offsets
    /// and the beam origin offset are zero; a unit reports its own in its beam intrinsics.
    ///
    /// Sources: Ouster OS1 Rev7 datasheet (rev. 06/26/2023); OS0 and OS1 Rev7 datasheets
    /// (rev. 11/28/22) for the lidar modes and the OS0 divergence; OS2 Rev7 datasheet for its
    /// divergence; ouster.com OS0 and OS2 product pages for their field of view and range.
    #[allow(clippy::too_many_arguments)]
    pub fn ouster(
        model: OusterModel,
        channels: u32,
        columns: u32,
        rate_hz: Real,
        origin: Vec3,
        forward: Vec3,
        up: Vec3,
    ) -> Result<Self> {
        if !matches!(channels, 32 | 64 | 128) {
            return Err(Error::Solver(format!(
                "ouster: channels must be 32, 64 or 128 (got {channels})"
            )));
        }
        let mode = (columns, rate_hz);
        if ![
            (512, 10.0),
            (512, 20.0),
            (1024, 10.0),
            (1024, 20.0),
            (2048, 10.0),
        ]
        .contains(&mode)
        {
            return Err(Error::Solver(format!(
                "ouster: no lidar mode {columns}x{rate_hz}"
            )));
        }
        let (fov, min, max, fwhm) = model.spec();
        let step = fov / Real::from(channels - 1);
        let beams = (0..channels).map(|c| ((0.5 * fov - step * Real::from(c)) * DEG, 0.0));
        Ok(Self {
            beam_divergence: 0.5 * fwhm * DEG,
            ..Self::clockwise(origin, forward, up, beams, columns, rate_hz, (min, max))
        })
    }

    /// Velodyne HDL-64E S2 at `rate_hz` (5 to 20 Hz) with its nominal layout: an upper block
    /// of 32 lasers from +2° down in 1/3° steps (rows 0 to 31) and a lower block of 32 lasers
    /// from -9.3° down to -24.8° in 1/2° steps (rows 32 to 63). Columns per turn follow the
    /// manual's angular resolution, 2083 at 10 Hz; returns up to 120 m. Beam azimuth offsets
    /// are zero; a unit's calibration file holds its own.
    ///
    /// Source: Velodyne HDL-64E S2 and S2.1 User's Manual and Programming Guide, firmware
    /// 4.07 (63HDL64E S2 Rev D), introduction table and Appendix I.
    pub fn hdl64e(origin: Vec3, forward: Vec3, up: Vec3, rate_hz: Real) -> Result<Self> {
        if !(5.0..=20.0).contains(&rate_hz) {
            return Err(Error::Solver(format!(
                "hdl64e: rate must be 5 to 20 Hz (got {rate_hz})"
            )));
        }
        let upper = (0..32).map(|k| 2.0 - Real::from(k) / 3.0);
        let lower = (0..32).map(|k| -9.3 - 0.5 * Real::from(k));
        let beams = upper.chain(lower).map(|e| (e * DEG, 0.0));
        let columns = (20_833.3 / rate_hz).round() as u32;
        Ok(Self::clockwise(
            origin,
            forward,
            up,
            beams,
            columns,
            rate_hz,
            (0.0, 120.0),
        ))
    }

    /// Velodyne VLS-128 (Alpha Prime) at `rate_hz` (5 to 20 Hz): the 128-laser table, -25° to
    /// +15° with 0.11° spacing in its dense band, and the eight rotational corrections
    /// ±0.911°, ±2.732°, ±4.548° and ±6.354° repeating over the firing groups. A return of
    /// laser `i` lies at the encoder azimuth minus its rotational correction, against the
    /// turn. One column per 53.3 µs firing sequence, 1876 at 10 Hz; returns up to 245 m.
    ///
    /// Sources: Velodyne Alpha Prime datasheet 63-9679 (range, field of view, rotation rate);
    /// VLS-128 user manual 63-9483, figure 9-8 (laser table) and figure 9-5 (firing timing),
    /// as transcribed in the ros-drivers `velodyne_pointcloud/params/VLS128.yaml`.
    pub fn vls128(origin: Vec3, forward: Vec3, up: Vec3, rate_hz: Real) -> Result<Self> {
        if !(5.0..=20.0).contains(&rate_hz) {
            return Err(Error::Solver(format!(
                "vls128: rate must be 5 to 20 Hz (got {rate_hz})"
            )));
        }
        let beams = VLS128_ELEVATION
            .iter()
            .enumerate()
            .map(|(i, &e)| (e * DEG, -VLS128_ROTATION[i % 8] * DEG));
        let columns = (1.0 / (rate_hz * VLS128_FIRING)).round() as u32;
        Ok(Self::clockwise(
            origin,
            forward,
            up,
            beams,
            columns,
            rate_hz,
            (0.0, 245.0),
        ))
    }

    /// Risley-prism rosette, one pulse every `1 / point_rate` s from `start` for `duration` s
    /// of the prisms' turn. Two prisms turning at `rates` (rad/s) each deflect the beam by a
    /// quarter of the full cone angle `fov` around `forward`, and the deflections add; with
    /// incommensurate rates successive frames trace new paths. Pulses fire one after another
    /// as rows of a single-column grid whose beam table holds every direction.
    #[allow(clippy::too_many_arguments)]
    pub fn rosette(
        origin: Vec3,
        forward: Vec3,
        up: Vec3,
        fov: Real,
        rates: (Real, Real),
        point_rate: Real,
        start: Real,
        duration: Real,
    ) -> Result<Self> {
        let finite = [fov, rates.0, rates.1, point_rate, start, duration];
        if finite.iter().any(|v| !v.is_finite())
            || !(fov > 0.0 && fov < std::f64::consts::PI)
            || point_rate <= 0.0
            || duration <= 0.0
        {
            return Err(Error::Solver(
                "rosette: fov in (0, pi), point rate and duration must be positive".into(),
            ));
        }
        let pulses = (duration * point_rate).round();
        if !(1.0..=Real::from(u32::MAX)).contains(&pulses) {
            return Err(Error::Solver(format!(
                "rosette: {pulses} pulses out of range"
            )));
        }
        let pulses = pulses as u32;
        let arm = 0.25 * fov;
        let table: Arc<[Beam]> = (0..pulses)
            .map(|i| {
                let t = start + Real::from(i) / point_rate;
                let (a, b) = (rates.0 * t, rates.1 * t);
                let (x, y) = (arm * (a.cos() + b.cos()), arm * (a.sin() + b.sin()));
                let (rho, psi) = (x.hypot(y), y.atan2(x));
                Beam {
                    zenith: (rho.sin() * psi.sin()).clamp(-1.0, 1.0).acos(),
                    azimuth: (rho.sin() * psi.cos()).atan2(rho.cos()),
                }
            })
            .collect();
        Ok(Self {
            forward,
            up,
            phi_range: (0.0, 0.0),
            beams: Some(table),
            firing: Firing::Sequential,
            scan_time: Real::from(pulses) / point_rate,
            ..Self::new(origin, pulses, 1)
        })
    }

    /// Livox Mid-40 frame from `start` for `duration` s: 100 000 points/s over a 38.4°
    /// circular field of view, prisms at -4664 and 7294 rpm, returns up to 260 m. The beam
    /// table holds every pulse, so a 0.1 s frame needs room for 10 000 beams on device.
    ///
    /// Sources: Livox Mid-40 specifications and prism rates as given by Brazeal, Wilkinson and
    /// Hochmair, "A Rigorous Observation Model for the Risley Prism-Based Livox Mid-40 Lidar
    /// Sensor", Sensors 21(14):4722, 2021 (Table 1, Section 2.3), after Liu, Zhang and Hong,
    /// "Low-cost Retina-like Robotic Lidars Based on Incommensurable Scanning", 2021.
    pub fn livox_mid40(
        origin: Vec3,
        forward: Vec3,
        up: Vec3,
        start: Real,
        duration: Real,
    ) -> Result<Self> {
        let rpm = TAU / 60.0;
        Ok(Self {
            max_distance: 260.0,
            ..Self::rosette(
                origin,
                forward,
                up,
                38.4 * DEG,
                (MID40_RPM.0 * rpm, MID40_RPM.1 * rpm),
                100_000.0,
                start,
                duration,
            )?
        })
    }
}

#[cfg(test)]
#[path = "presets_tests.rs"]
mod tests;
