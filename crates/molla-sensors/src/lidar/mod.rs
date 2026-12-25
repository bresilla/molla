//! LiDAR scans: beam patterns (spinning multi-beam, solid-state raster, terrestrial grid,
//! aerial footprint), firing times, sensor motion during a scan and range noise.
//!
//! [`LidarScan::layout`] lays a scan out on the host; it is the CPU oracle of the GPU batch
//! in [`device`] and drives [`cast_host`], which casts a scan through any [`RayQuery`].
//!
//! Grid conventions: the zenith `θ` is measured from `up`, the azimuth `φ` around `up` from
//! `forward` towards `right = up × forward`. Pulses are row-major over `θ`
//! (`pulse = row * n_phi + col`), and each pulse carries `subray_count` sub-rays back to back
//! inside its beam-divergence cone.

#[cfg(feature = "gpu")]
pub mod device;
mod presets;

pub use presets::OusterModel;

use crate::ray_query::{NearestHit, RayFilter, RayQuery};
use molla_core::{BodyId, Error, Result};
use molla_math::{Quat, Real, Transform, Vec3};
use std::sync::Arc;

/// Order in which the pulses of a grid scan fire over the scan time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Firing {
    /// Spinning sensor: every row of a column fires together, columns sweep in order.
    #[default]
    Columns,
    /// Raster: pulses fire one after the other in pulse order.
    Sequential,
    /// Flash: every pulse at the scan start.
    Simultaneous,
}

/// One row of a beam table: zenith from `up` and an azimuth offset added to the column azimuth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beam {
    pub zenith: Real,
    pub azimuth: Real,
}

/// Sensor velocity during a scan, world axes, about the scan origin.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScanMotion {
    pub linear: Vec3,
    pub angular: Vec3,
}

impl ScanMotion {
    pub const STILL: Self = Self {
        linear: Vec3::ZERO,
        angular: Vec3::ZERO,
    };

    /// Rotation of the sensor `t` seconds into the scan.
    pub fn rotation(&self, t: Real) -> Quat {
        Quat::from_scaled_axis(self.angular * t)
    }

    /// Sensor pose `t` seconds after `pose`: moved by `linear` and turned by `angular` about
    /// its own origin.
    pub fn pose(&self, pose: Transform, t: Real) -> Transform {
        Transform::new(
            pose.position + self.linear * t,
            self.rotation(t) * pose.rotation,
        )
    }

    pub fn is_finite(&self) -> bool {
        self.linear.is_finite() && self.angular.is_finite()
    }
}

/// Gaussian range noise: standard deviation (m) and a stream seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RangeNoise {
    pub std_mm: u32,
    pub seed: u32,
}

impl RangeNoise {
    pub fn new(std: Real, seed: u32) -> Self {
        Self {
            std_mm: (std * 1000.0).round().max(0.0) as u32,
            seed,
        }
    }

    pub fn std(&self) -> Real {
        Real::from(self.std_mm) / 1000.0
    }

    /// Standard normal sample of `ray` in this stream; the GPU draws the same sequence.
    pub fn sample(&self, ray: u32) -> Real {
        let a = pcg(self.seed ^ pcg(ray));
        let b = pcg(a);
        let u1 = (Real::from(a >> 8) + 0.5) / 16_777_216.0;
        let u2 = Real::from(b >> 8) / 16_777_216.0;
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// PCG-RXS-M-XS 32-bit hash.
pub(crate) fn pcg(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Grid scan: terrestrial scanners, spinning multi-beam and solid-state raster LiDARs.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanMetadata {
    /// Scanner origin at the scan start (m).
    pub origin: Vec3,
    /// Azimuth zero; re-orthonormalised against `up`.
    pub forward: Vec3,
    /// Zenith axis.
    pub up: Vec3,
    /// Rows (`θ` samples).
    pub n_theta: u32,
    /// Columns (`φ` samples).
    pub n_phi: u32,
    /// Zenith range, inclusive; one row fires at `θ_min`.
    pub theta_range: (Real, Real),
    /// Azimuth range, inclusive.
    pub phi_range: (Real, Real),
    /// Per-row beam angles replacing the uniform zenith rows; length `n_theta`.
    pub beams: Option<Arc<[Beam]>>,
    /// Beam origins sit this far from the axis along the column azimuth (m).
    pub beam_radius: Real,
    /// Beam origins sit this far along `up` (m).
    pub beam_height: Real,
    /// Exit aperture diameter (m), stored for downstream footprint models.
    pub exit_diameter: Real,
    /// Half-angle of the beam-divergence cone (rad).
    pub beam_divergence: Real,
    /// Sub-rays per pulse; `K > 1` adds `K - 1` Fibonacci-spiral samples inside the cone.
    pub subray_count: u32,
    /// Returns nearer than this are dropped (m).
    pub min_distance: Real,
    /// Returns at or past this are misses (m).
    pub max_distance: Real,
    /// Firing order over `scan_time`.
    pub firing: Firing,
    /// Time from the scan start to the end of the last firing slot (s).
    pub scan_time: Real,
}

impl ScanMetadata {
    /// Full-sphere grid with forward `+Z`, up `+Y`, 100 m range, all pulses at once.
    pub fn new(origin: Vec3, n_theta: u32, n_phi: u32) -> Self {
        Self {
            origin,
            forward: Vec3::Z,
            up: Vec3::Y,
            n_theta,
            n_phi,
            theta_range: (0.0, std::f64::consts::PI),
            phi_range: (0.0, std::f64::consts::TAU),
            beams: None,
            beam_radius: 0.0,
            beam_height: 0.0,
            exit_diameter: 0.0,
            beam_divergence: 0.0,
            subray_count: 1,
            min_distance: 0.0,
            max_distance: 100.0,
            firing: Firing::Simultaneous,
            scan_time: 0.0,
        }
    }

    /// Spinning multi-beam LiDAR: `channels` rows evenly spread over `elevation` (lowest,
    /// highest, rad above the horizon, row 0 the highest), `columns` per turn, one turn in
    /// `1 / rate_hz` seconds.
    pub fn spinning(
        origin: Vec3,
        forward: Vec3,
        up: Vec3,
        channels: u32,
        columns: u32,
        elevation: (Real, Real),
        rate_hz: Real,
    ) -> Self {
        let half_pi = std::f64::consts::FRAC_PI_2;
        let step = std::f64::consts::TAU / Real::from(columns.max(1));
        Self {
            forward,
            up,
            theta_range: (half_pi - elevation.1, half_pi - elevation.0),
            phi_range: (0.0, std::f64::consts::TAU - step),
            firing: Firing::Columns,
            scan_time: 1.0 / rate_hz,
            ..Self::new(origin, channels, columns)
        }
    }

    /// Velodyne VLP-16: 16 channels from -15 to +15 degrees in 2 degree steps, 1800 columns at
    /// 10 Hz, 100 m range.
    pub fn vlp16(origin: Vec3, forward: Vec3, up: Vec3) -> Self {
        let deg = std::f64::consts::PI / 180.0;
        Self::spinning(
            origin,
            forward,
            up,
            16,
            1800,
            (-15.0 * deg, 15.0 * deg),
            10.0,
        )
    }

    /// Solid-state raster over a `hfov` by `vfov` window centred on `forward`, fired row by row
    /// over `scan_time`.
    #[allow(clippy::too_many_arguments)]
    pub fn solid_state(
        origin: Vec3,
        forward: Vec3,
        up: Vec3,
        rows: u32,
        columns: u32,
        hfov: Real,
        vfov: Real,
        scan_time: Real,
    ) -> Self {
        let half_pi = std::f64::consts::FRAC_PI_2;
        Self {
            forward,
            up,
            theta_range: (half_pi - 0.5 * vfov, half_pi + 0.5 * vfov),
            phi_range: (-0.5 * hfov, 0.5 * hfov),
            firing: Firing::Sequential,
            scan_time,
            ..Self::new(origin, rows, columns)
        }
    }

    pub fn effective_subray_count(&self) -> u32 {
        self.subray_count.max(1)
    }

    /// Pulse count (`n_theta * n_phi`), saturating for invalid metadata.
    pub fn cell_count(&self) -> u32 {
        self.n_theta.saturating_mul(self.n_phi)
    }

    /// Ray count, saturating for invalid metadata.
    pub fn ray_count(&self) -> u32 {
        self.cell_count()
            .saturating_mul(self.effective_subray_count())
    }

    pub fn checked_ray_count(&self) -> Result<u32> {
        self.n_theta
            .checked_mul(self.n_phi)
            .and_then(|cells| cells.checked_mul(self.effective_subray_count()))
            .ok_or_else(|| Error::Solver("ScanMetadata: ray count exceeds u32".into()))
    }

    /// Check every invariant the layout relies on; the first violation is returned.
    pub fn validate(&self) -> Result<()> {
        self.checked_ray_count()?;
        let fail = |m: String| Err(Error::Solver(format!("ScanMetadata: {m}")));
        if !self.origin.is_finite() {
            return fail("origin must be finite".into());
        }
        if self.n_theta == 0 || self.n_phi == 0 {
            return fail(format!(
                "n_theta and n_phi must be non-zero (got {}, {})",
                self.n_theta, self.n_phi
            ));
        }
        for (name, range) in [
            ("theta_range", self.theta_range),
            ("phi_range", self.phi_range),
        ] {
            if !range.0.is_finite() || !range.1.is_finite() || !(range.1 - range.0).is_finite() {
                return fail(format!("{name} must be finite (got {range:?})"));
            }
            if range.0 > range.1 {
                return fail(format!("{name} min > max ({} > {})", range.0, range.1));
            }
        }
        if let Some(beams) = &self.beams {
            if beams.len() != self.n_theta as usize {
                return fail(format!(
                    "beam table has {} rows, n_theta is {}",
                    beams.len(),
                    self.n_theta
                ));
            }
            if beams
                .iter()
                .any(|b| !b.zenith.is_finite() || !b.azimuth.is_finite())
            {
                return fail("beam table must be finite".into());
            }
        }
        check_range(self.min_distance, self.max_distance).or_else(&fail)?;
        check_beam(self.beam_divergence, self.exit_diameter).or_else(&fail)?;
        if !(self.beam_radius.is_finite() && self.beam_height.is_finite()) {
            return fail("beam origin offset must be finite".into());
        }
        if !self.scan_time.is_finite() || self.scan_time < 0.0 {
            return fail(format!(
                "scan_time must be non-negative (got {})",
                self.scan_time
            ));
        }
        let length = |v: Vec3| v.length_squared();
        if !length(self.forward).is_finite() || length(self.forward) < 1e-24 {
            return fail(format!(
                "forward is zero or non-finite ({:?})",
                self.forward
            ));
        }
        if !length(self.up).is_finite() || length(self.up) < 1e-24 {
            return fail(format!("up is zero or non-finite ({:?})", self.up));
        }
        if self
            .forward
            .normalize()
            .cross(self.up.normalize())
            .length_squared()
            <= 1e-24
        {
            return fail("forward and up must not be parallel".into());
        }
        Ok(())
    }

    /// Orthonormal `(forward, up, right)` with `right = up × forward`.
    pub fn local_frame(&self) -> (Vec3, Vec3, Vec3) {
        let f = self.forward.normalize_or(Vec3::Z);
        let u = (self.up - f * f.dot(self.up)).normalize_or(Vec3::Y);
        (f, u, u.cross(f).normalize_or(Vec3::X))
    }

    /// Zenith and azimuth of `(row, col)` at the scan start, beam table included.
    pub fn angles(&self, row: u32, col: u32) -> (Real, Real) {
        let phi = sample_axis(self.phi_range, self.n_phi, col);
        match &self.beams {
            Some(beams) => (
                beams[row as usize].zenith,
                phi + beams[row as usize].azimuth,
            ),
            None => (sample_axis(self.theta_range, self.n_theta, row), phi),
        }
    }

    /// Central direction of `(row, col)` at the scan start.
    pub fn rc_to_direction(&self, row: u32, col: u32) -> Vec3 {
        let (f, u, r) = self.local_frame();
        let (theta, phi) = self.angles(row, col);
        spherical(f, u, r, theta, phi)
    }

    /// Firing time of `pulse` from the scan start (s).
    pub fn firing_time(&self, pulse: u32) -> Real {
        match self.firing {
            _ if self.scan_time <= 0.0 => 0.0,
            Firing::Columns => {
                self.scan_time * Real::from(pulse % self.n_phi) / Real::from(self.n_phi)
            }
            Firing::Sequential => {
                self.scan_time * Real::from(pulse) / Real::from(self.cell_count())
            }
            Firing::Simultaneous => 0.0,
        }
    }
}

fn check_range(min: Real, max: Real) -> std::result::Result<(), String> {
    if !max.is_finite() || max <= 0.0 {
        return Err(format!(
            "max_distance must be positive and finite (got {max})"
        ));
    }
    if !min.is_finite() || min < 0.0 || min >= max {
        return Err(format!(
            "min_distance must be in [0, max_distance) (got {min})"
        ));
    }
    Ok(())
}

fn check_beam(divergence: Real, exit: Real) -> std::result::Result<(), String> {
    if !divergence.is_finite() || !(0.0..std::f64::consts::FRAC_PI_2).contains(&divergence) {
        return Err(format!(
            "beam_divergence must be in [0, pi/2) (got {divergence})"
        ));
    }
    if !exit.is_finite() || exit < 0.0 {
        return Err(format!("exit_diameter must be non-negative (got {exit})"));
    }
    Ok(())
}

fn spherical(f: Vec3, u: Vec3, r: Vec3, theta: Real, phi: Real) -> Vec3 {
    f * (theta.sin() * phi.cos()) + u * theta.cos() + r * (theta.sin() * phi.sin())
}

fn sample_axis(range: (Real, Real), n: u32, i: u32) -> Real {
    if n <= 1 {
        return range.0;
    }
    range.0 + (range.1 - range.0) * (Real::from(i) / Real::from(n - 1))
}

/// Aerial pass: pulse origins Halton-distributed on the footprint's upper face (`y = max.y`),
/// nadir directions tilted inside `cone_angle`, fired one after the other over `scan_time`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AerialScanMetadata {
    pub footprint_min: Vec3,
    pub footprint_max: Vec3,
    /// Pulses per m² of the upper face.
    pub scan_density: Real,
    /// Half-angle of the scan cone around nadir (rad).
    pub cone_angle: Real,
    pub exit_diameter: Real,
    pub beam_divergence: Real,
    pub subray_count: u32,
    pub min_distance: Real,
    pub max_distance: Real,
    pub scan_time: Real,
}

impl AerialScanMetadata {
    /// Nadir-only pass, one sub-ray per pulse, 200 m range, all pulses at once.
    pub fn new(footprint_min: Vec3, footprint_max: Vec3, scan_density: Real) -> Self {
        Self {
            footprint_min,
            footprint_max,
            scan_density,
            cone_angle: 0.0,
            exit_diameter: 0.0,
            beam_divergence: 0.0,
            subray_count: 1,
            min_distance: 0.0,
            max_distance: 200.0,
            scan_time: 0.0,
        }
    }

    /// Upper-face area (m²).
    pub fn footprint_area(&self) -> Real {
        (self.footprint_max.x - self.footprint_min.x).abs()
            * (self.footprint_max.z - self.footprint_min.z).abs()
    }

    /// Pulses at the configured density, rounded, at least one.
    pub fn pulse_count(&self) -> u32 {
        (self.footprint_area() * self.scan_density).round().max(1.0) as u32
    }

    pub fn effective_subray_count(&self) -> u32 {
        self.subray_count.max(1)
    }

    pub fn ray_count(&self) -> u32 {
        self.pulse_count()
            .saturating_mul(self.effective_subray_count())
    }

    pub fn checked_pulse_count(&self) -> Result<u32> {
        let pulses = self.footprint_area() * self.scan_density;
        if !pulses.is_finite() || pulses <= 0.0 || pulses.round() > Real::from(u32::MAX) {
            return Err(Error::Solver(
                "AerialScanMetadata: pulse count outside u32 budget".into(),
            ));
        }
        Ok(pulses.round().max(1.0) as u32)
    }

    pub fn checked_ray_count(&self) -> Result<u32> {
        self.checked_pulse_count()?
            .checked_mul(self.effective_subray_count())
            .ok_or_else(|| Error::Solver("AerialScanMetadata: ray count exceeds u32".into()))
    }

    pub fn validate(&self) -> Result<()> {
        self.checked_ray_count()?;
        let fail = |m: String| Err(Error::Solver(format!("AerialScanMetadata: {m}")));
        if !self.footprint_min.is_finite() || !self.footprint_max.is_finite() {
            return fail("footprint must be finite".into());
        }
        if self.footprint_max.cmplt(self.footprint_min).any() {
            return fail(format!(
                "footprint_max < footprint_min ({:?} < {:?})",
                self.footprint_max, self.footprint_min
            ));
        }
        if self.footprint_area() <= 0.0 {
            return fail("footprint area is zero".into());
        }
        if !self.scan_density.is_finite() || self.scan_density <= 0.0 {
            return fail(format!(
                "scan_density must be positive (got {})",
                self.scan_density
            ));
        }
        check_range(self.min_distance, self.max_distance).or_else(&fail)?;
        check_beam(self.beam_divergence, self.exit_diameter).or_else(&fail)?;
        if !self.cone_angle.is_finite()
            || !(0.0..std::f64::consts::FRAC_PI_2).contains(&self.cone_angle)
        {
            return fail(format!(
                "cone_angle must be in [0, pi/2) (got {})",
                self.cone_angle
            ));
        }
        if !self.scan_time.is_finite() || self.scan_time < 0.0 {
            return fail(format!(
                "scan_time must be non-negative (got {})",
                self.scan_time
            ));
        }
        Ok(())
    }

    /// Origin and central direction of `pulse` at the scan start.
    pub fn pulse(&self, pulse: u32) -> (Vec3, Vec3) {
        let lo = self.footprint_min.min(self.footprint_max);
        let hi = self.footprint_min.max(self.footprint_max);
        let origin = Vec3::new(
            lo.x + (hi.x - lo.x) * halton(pulse + 1, 2),
            hi.y,
            lo.z + (hi.z - lo.z) * halton(pulse + 1, 3),
        );
        let r = self.cone_angle * halton(pulse + 1, 5).sqrt();
        let azimuth = halton(pulse + 1, 7) * std::f64::consts::TAU;
        let direction = Vec3::new(r.sin() * azimuth.cos(), -r.cos(), r.sin() * azimuth.sin());
        (origin, direction)
    }

    pub fn firing_time(&self, pulse: u32) -> Real {
        if self.scan_time <= 0.0 {
            return 0.0;
        }
        self.scan_time * Real::from(pulse) / Real::from(self.pulse_count())
    }
}

/// `i`-th (`i >= 1`) radical-inverse Halton value in `base`, in (0, 1).
fn halton(mut i: u32, base: u32) -> Real {
    let mut f = 1.0;
    let mut r = 0.0;
    while i > 0 {
        f /= Real::from(base);
        r += f * Real::from(i % base);
        i /= base;
    }
    r
}

/// Detection limit and random loss of returns, applied by GPU batches before echo selection
/// and range noise.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LidarDropout {
    /// A return is lost when its intensity over range squared falls below that of a target of
    /// this reflectivity facing the sensor at `reference_range`; zero detects every return.
    pub reference_reflectivity: Real,
    pub reference_range: Real,
    /// Chance of losing a detected return at zero range and at the scan's maximum range,
    /// linear in between.
    pub probability: (Real, Real),
    pub seed: u32,
}

impl LidarDropout {
    pub const NONE: Self = Self {
        reference_reflectivity: 0.0,
        reference_range: 1.0,
        probability: (0.0, 0.0),
        seed: 0,
    };

    /// Datasheet range: a target of `reflectivity` facing the sensor returns out to `range` m.
    pub fn detection(reflectivity: Real, range: Real) -> Self {
        Self {
            reference_reflectivity: reflectivity,
            reference_range: range,
            ..Self::NONE
        }
    }

    #[must_use]
    pub fn with_probability(mut self, near: Real, far: Real, seed: u32) -> Self {
        self.probability = (near, far);
        self.seed = seed;
        self
    }

    /// Smallest detected intensity over range squared under `attenuation` (1/m).
    pub fn threshold(&self, attenuation: Real) -> Real {
        let r = self.reference_range;
        self.reference_reflectivity * (-attenuation * r).exp() / (r * r)
    }

    /// Chance of losing a detected return at range `t` of a scan reaching `max_distance`.
    pub fn probability_at(&self, t: Real, max_distance: Real) -> Real {
        let (near, far) = self.probability;
        near + (far - near) * (t / max_distance).clamp(0.0, 1.0)
    }

    /// Uniform draw in `[0, 1)` of `ray` in this stream; the GPU draws the same sequence.
    pub fn sample(&self, ray: u32) -> Real {
        Real::from(pcg(pcg(self.seed) ^ pcg(ray ^ 0x68e3_1da4)) >> 8) / 16_777_216.0
    }

    pub fn validate(&self) -> Result<()> {
        let (near, far) = self.probability;
        let unit = |p: Real| (0.0..=1.0).contains(&p);
        let reflectivity = self.reference_reflectivity;
        let range = self.reference_range;
        let valid = reflectivity.is_finite() && reflectivity >= 0.0 && range.is_finite();
        if !valid || range <= 0.0 || !(unit(near) && unit(far)) {
            return Err(Error::Solver(
                "lidar dropout: reflectivity non-negative, range positive, probabilities in [0, 1]"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Why sub-rays of a pulse gave no return; a pulse without returns carries at least one bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct ReturnFlags(pub u32);

impl ReturnFlags {
    pub const NONE: Self = Self(0);
    /// No surface within the maximum range.
    pub const MISS: Self = Self(1);
    /// The surface sat at or inside the minimum range.
    pub const NEAR: Self = Self(2);
    /// The return fell below the detection limit.
    pub const WEAK: Self = Self(4);
    /// The return was lost at random.
    pub const DROPPED: Self = Self(8);
    /// The scene pose was invalid; the pulse holds no data.
    pub const INVALID: Self = Self(16);

    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for ReturnFlags {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum LidarPattern {
    Grid(ScanMetadata),
    Aerial(AerialScanMetadata),
}

/// One scan of one sensor: its pattern, how the sensor moves meanwhile, intensity
/// attenuation, range noise and dropout.
#[derive(Debug, Clone, PartialEq)]
pub struct LidarScan {
    pub sensor_id: u64,
    pub pattern: LidarPattern,
    pub motion: ScanMotion,
    /// Atmospheric attenuation of return intensity (1/m).
    pub attenuation: Real,
    pub noise: RangeNoise,
    pub dropout: LidarDropout,
    /// World the scan sees with shared shapes, -1 for every world; see [`crate::body_world`].
    pub world: i32,
    /// Body whose shapes the scan skips, such as the one carrying the sensor.
    pub exclude: BodyId,
}

impl LidarScan {
    /// Still sensor, CARLA's default attenuation of 0.004 / m, no range noise.
    pub fn new(sensor_id: u64, pattern: LidarPattern) -> Self {
        Self {
            sensor_id,
            pattern,
            motion: ScanMotion::STILL,
            attenuation: 0.004,
            noise: RangeNoise::default(),
            dropout: LidarDropout::NONE,
            world: -1,
            exclude: BodyId::NONE,
        }
    }

    pub fn grid(sensor_id: u64, metadata: ScanMetadata) -> Self {
        Self::new(sensor_id, LidarPattern::Grid(metadata))
    }

    pub fn aerial(sensor_id: u64, metadata: AerialScanMetadata) -> Self {
        Self::new(sensor_id, LidarPattern::Aerial(metadata))
    }

    #[must_use]
    pub fn with_motion(mut self, motion: ScanMotion) -> Self {
        self.motion = motion;
        self
    }

    #[must_use]
    pub fn with_noise(mut self, noise: RangeNoise) -> Self {
        self.noise = noise;
        self
    }

    #[must_use]
    pub fn with_dropout(mut self, dropout: LidarDropout) -> Self {
        self.dropout = dropout;
        self
    }

    #[must_use]
    pub fn with_world(mut self, world: i32) -> Self {
        self.world = world;
        self
    }

    #[must_use]
    pub fn with_exclude(mut self, body: BodyId) -> Self {
        self.exclude = body;
        self
    }

    /// World and excluded body of every ray of the scan.
    pub fn filter(&self) -> RayFilter {
        RayFilter {
            exclude: self.exclude,
            world: self.world,
        }
    }

    pub fn validate(&self) -> Result<()> {
        match &self.pattern {
            LidarPattern::Grid(s) => s.validate()?,
            LidarPattern::Aerial(s) => s.validate()?,
        }
        if !self.motion.linear.is_finite() || !self.motion.angular.is_finite() {
            return Err(Error::Solver("lidar scan: motion must be finite".into()));
        }
        crate::ray_query::check_ray_filters(&[self.filter()], 1)?;
        self.dropout.validate()?;
        if !self.attenuation.is_finite() || self.attenuation < 0.0 {
            return Err(Error::Solver(
                "lidar scan: attenuation must be non-negative".into(),
            ));
        }
        Ok(())
    }

    pub fn pulse_count(&self) -> Result<u32> {
        match &self.pattern {
            LidarPattern::Grid(s) => s
                .n_theta
                .checked_mul(s.n_phi)
                .ok_or_else(|| Error::Solver("lidar scan: pulse count exceeds u32".into())),
            LidarPattern::Aerial(s) => s.checked_pulse_count(),
        }
    }

    pub fn subray_count(&self) -> u32 {
        match &self.pattern {
            LidarPattern::Grid(s) => s.effective_subray_count(),
            LidarPattern::Aerial(s) => s.effective_subray_count(),
        }
    }

    pub fn ray_count(&self) -> Result<u32> {
        match &self.pattern {
            LidarPattern::Grid(s) => s.checked_ray_count(),
            LidarPattern::Aerial(s) => s.checked_ray_count(),
        }
    }

    /// Returns are kept in `(min_distance, max_distance)`.
    pub fn range(&self) -> (Real, Real) {
        match &self.pattern {
            LidarPattern::Grid(s) => (s.min_distance, s.max_distance),
            LidarPattern::Aerial(s) => (s.min_distance, s.max_distance),
        }
    }

    pub fn firing_time(&self, pulse: u32) -> Real {
        match &self.pattern {
            LidarPattern::Grid(s) => s.firing_time(pulse),
            LidarPattern::Aerial(s) => s.firing_time(pulse),
        }
    }

    /// Host layout of every ray: the GPU batch generates the same pulses in f32.
    pub fn layout(&self) -> Result<PulseLayout> {
        self.validate()?;
        let pulses = self.pulse_count()?;
        let k = self.subray_count();
        let rays = self.ray_count()? as usize;
        let mut layout = PulseLayout {
            origins: reserve(rays)?,
            directions: reserve(rays)?,
            times: reserve(pulses as usize)?,
            subrays: k,
        };
        let motion = self.motion;
        for pulse in 0..pulses {
            let t = self.firing_time(pulse);
            let turn = motion.rotation(t);
            let (origin, central, divergence) = match &self.pattern {
                LidarPattern::Grid(s) => {
                    let (f, u, r) = s.local_frame();
                    let (f, u, r) = (turn * f, turn * u, turn * r);
                    let (row, col) = (pulse / s.n_phi, pulse % s.n_phi);
                    let (theta, phi) = s.angles(row, col);
                    let encoder = sample_axis(s.phi_range, s.n_phi, col);
                    let offset =
                        (f * encoder.cos() + r * encoder.sin()) * s.beam_radius + u * s.beam_height;
                    (
                        s.origin + offset,
                        spherical(f, u, r, theta, phi).normalize(),
                        s.beam_divergence,
                    )
                }
                LidarPattern::Aerial(s) => {
                    let (origin, direction) = s.pulse(pulse);
                    (origin, turn * direction, s.beam_divergence)
                }
            };
            let origin = origin + motion.linear * t;
            layout.times.push(t);
            for subray in 0..k {
                layout.origins.push(origin);
                layout
                    .directions
                    .push(cone_sample(central, divergence, k, subray));
            }
        }
        Ok(layout)
    }
}

fn reserve<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|error| Error::Storage(format!("lidar layout allocation failed: {error}")))?;
    Ok(values)
}

/// Fibonacci-spiral sub-ray `i` of `k` inside the cone of `half_angle` around `axis`:
/// radius `half_angle * sqrt(i / (k - 1))`, golden-angle azimuth, `i = 0` on the axis.
pub fn cone_sample(axis: Vec3, half_angle: Real, k: u32, i: u32) -> Vec3 {
    let axis = axis.normalize_or(Vec3::Z);
    if i == 0 || k <= 1 || half_angle <= 0.0 {
        return axis;
    }
    let helper = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let e1 = axis.cross(helper).normalize();
    let e2 = axis.cross(e1).normalize();
    let alpha = half_angle * (Real::from(i) / Real::from(k - 1)).sqrt();
    let beta = Real::from(i) * std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (axis * alpha.cos() + (e1 * beta.cos() + e2 * beta.sin()) * alpha.sin()).normalize()
}

/// Ray origins and directions (pulse-major, sub-rays consecutive) and pulse firing times.
#[derive(Debug, Clone, Default)]
pub struct PulseLayout {
    pub origins: Vec<Vec3>,
    pub directions: Vec<Vec3>,
    pub times: Vec<Real>,
    pub subrays: u32,
}

/// A scan cast on the host: the layout and one nearest hit per ray, range noise applied and
/// returns outside the scan's range turned into misses.
#[derive(Debug, Clone)]
pub struct HostScan {
    pub layout: PulseLayout,
    pub hits: Vec<NearestHit>,
}

impl HostScan {
    /// Ray index of the nearest return of `pulse`.
    pub fn first(&self, pulse: u32) -> Option<usize> {
        let k = self.layout.subrays as usize;
        let rays = pulse as usize * k..(pulse as usize + 1) * k;
        rays.filter(|&i| self.hits[i].t.is_finite())
            .min_by(|&a, &b| self.hits[a].t.total_cmp(&self.hits[b].t))
    }

    /// World point of ray `i`, `None` for a miss.
    pub fn point(&self, i: usize) -> Option<Vec3> {
        let t = self.hits[i].t;
        t.is_finite()
            .then(|| self.layout.origins[i] + self.layout.directions[i] * t)
    }
}

/// Cast `scan` through a CPU ray query (for example [`crate::RigidRays`]). Dropout needs
/// return intensity and applies in GPU batches only.
pub fn cast_host(scan: &LidarScan, rays: &mut dyn RayQuery) -> Result<HostScan> {
    let layout = scan.layout()?;
    let (min, max) = scan.range();
    let mut hits = rays.cast_filtered(&layout.origins, &layout.directions, max, scan.filter())?;
    let std = scan.noise.std();
    for (i, hit) in hits.iter_mut().enumerate() {
        if !(hit.t > min && hit.t < max) {
            *hit = NearestHit::MISS;
        } else if std > 0.0 {
            hit.t += std * scan.noise.sample(i as u32);
        }
    }
    Ok(HostScan { layout, hits })
}

#[cfg(test)]
mod tests;
