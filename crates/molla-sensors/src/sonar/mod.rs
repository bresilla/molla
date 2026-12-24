//! Sonar on the echo core: single-beam rangefinders and echo sounders, imaging
//! (forward-looking multibeam) sonar and side-scan sonar.
//!
//! Echo levels follow the active sonar equation `EL = SL - 2 TL + TS`, with
//! `SL + 10 log |sum a|^2` from the echo amplitudes. Each echo enters the
//! matched-filter envelope as a triangle of half-width `c tau / 2` at its
//! apparent range `c_assumed t / 2`, so a sensor assuming the wrong sound
//! speed reads ranges scaled by `c_assumed / c`.

mod imaging;

pub use imaging::{ImagingSonar, ImagingSonarSpec, SideScan, SideScanLines, SonarImage};

use crate::echo::scatter::{check_mounts, pcg_hash};
use crate::echo::{
    Beam, BeamGrid, Complex64, Echo, EchoSetup, EchoSurfaces, Medium, PISTON_FIRST_NULL,
    SurfaceQuery, db_to_linear, ray_grid, trace, trace_many,
};
use crate::noise::SensorRng;
use crate::ray_query::RayFilter;
use molla_core::{BodyId, Error, Result};
use molla_math::{Real, Transform, Vec3};

/// Matched-filter response of a burst `offset` (m) from its echo, half-width `resolution`.
pub fn pulse(offset: Real, resolution: Real) -> Real {
    (1.0 - offset.abs() / resolution).max(0.0)
}

/// Matched-filter range axis: envelope bins `start + i step` (m) of a burst
/// of half-width `resolution` (m).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangeAxis {
    pub start: Real,
    pub step: Real,
    pub resolution: Real,
}

/// Add one echo of apparent range `range` to `envelope` on `axis`: the
/// matched-filter triangle `p` weighting `amplitude`, `-p'` weighting its
/// first moment in range `moment`, and for a physical-optics echo at apparent
/// wavenumber `wavenumber` > 0 the first-order wideband term `p' / (2 j k)`.
pub fn add_echo(
    envelope: &mut [Complex64],
    axis: RangeAxis,
    range: Real,
    amplitude: Complex64,
    moment: Complex64,
    wavenumber: Real,
) {
    let RangeAxis {
        start,
        step,
        resolution,
    } = axis;
    if envelope.is_empty() {
        return;
    }
    let lo = ((range - resolution - start) / step).ceil().max(0.0) as usize;
    let hi = ((range + resolution - start) / step).floor();
    if hi < 0.0 {
        return;
    }
    let hi = (hi as usize).min(envelope.len() - 1);
    let wideband = if wavenumber > 0.0 {
        Complex64::new(0.0, 0.5 / wavenumber)
    } else {
        Complex64::new(0.0, 0.0)
    };
    let slope_weight = (amplitude * wideband + moment) / resolution;
    for (i, value) in envelope.iter_mut().enumerate().take(hi + 1).skip(lo) {
        let offset = start + i as Real * step - range;
        let p = pulse(offset, resolution);
        if p > 0.0 {
            let side = if offset > 0.0 {
                1.0
            } else if offset < 0.0 {
                -1.0
            } else {
                0.0
            };
            *value += amplitude * p + slope_weight * side;
        }
    }
}

/// Add `echo` at apparent range `echo.range * scale`: its coherent part as one
/// physical-optics response at apparent wavenumber `wavenumber`, its diffuse
/// part shared over the footprint's range spread, one sub-echo per resolution
/// cell with independent phases.
pub fn add_footprint(
    envelope: &mut [Complex64],
    axis: RangeAxis,
    echo: &Echo,
    scale: Real,
    wavenumber: Real,
) {
    let range = echo.range * scale;
    let coherent = echo.amplitude - echo.diffuse;
    add_echo(
        envelope,
        axis,
        range,
        coherent,
        echo.moment * scale,
        wavenumber,
    );
    let zero = Complex64::new(0.0, 0.0);
    let spread = echo.spread * scale;
    let parts = (spread / axis.resolution).ceil().clamp(1.0, 64.0) as u32;
    if parts == 1 {
        add_echo(envelope, axis, range, echo.diffuse, zero, 0.0);
        return;
    }
    let share = (1.0 / parts as Real).sqrt();
    let width = spread / parts as Real;
    let key = pcg_hash(echo.ray ^ ((echo.bounced as u32) << 31));
    for j in 0..parts {
        let at = range - 0.5 * spread + (j as Real + 0.5) * width;
        let h = pcg_hash(key ^ j.wrapping_mul(0x9E37_79B9));
        let phase = std::f64::consts::TAU * (h as Real / 4_294_967_296.0);
        let part = echo.diffuse * Complex64::from_polar(share, phase);
        add_echo(envelope, axis, at, part, zero, 0.0);
    }
}

/// Offset (bins) and amplitude of a triangular peak through three envelope magnitudes.
pub fn triangle_peak(left: Real, centre: Real, right: Real) -> (Real, Real) {
    if right >= left {
        let slope = centre - left;
        if slope <= 0.0 {
            return (0.0, centre);
        }
        let d = ((right - left) / (2.0 * slope)).min(0.5);
        (d, centre + d * slope)
    } else {
        let slope = centre - right;
        if slope <= 0.0 {
            return (0.0, centre);
        }
        let d = ((left - right) / (2.0 * slope)).min(0.5);
        (-d, centre + d * slope)
    }
}

/// Add white complex noise of `level_db` (same reference as the source level) to `envelope`.
fn add_noise(
    envelope: &mut [Complex64],
    level_db: Real,
    source_level_db: Real,
    rng: &mut SensorRng,
) {
    let sigma = (0.5 * db_to_linear(level_db - source_level_db)).sqrt();
    for x in envelope {
        *x += Complex64::new(rng.normal() * sigma, rng.normal() * sigma);
    }
}

/// A single-beam sonar: an ultrasonic rangefinder in air or an echo sounder in water.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingleBeamSpec {
    pub frequency: Real,
    pub beam: Beam,
    /// Full fields of view the ray tubes cover (rad). Piston gains past the
    /// first null are zero, so the main lobe is the whole beam.
    pub fov: [Real; 2],
    pub rays: [u32; 2],
    pub medium: Medium,
    /// Source level at 1 m, dB re 20 uPa in air or re 1 uPa in water.
    pub source_level_db: Real,
    /// Echo level that triggers a return, same reference.
    pub threshold_db: Real,
    /// Burst length in carrier cycles.
    pub cycles: Real,
    /// Blanking range before which nothing is reported (m).
    pub min_range: Real,
    pub max_range: Real,
    /// Sound speed the sensor converts time to range with; `None` uses the medium's.
    pub assumed_speed: Option<Real>,
    /// Ambient noise level per envelope sample; `None` is noiseless.
    pub noise_db: Option<Real>,
    pub multipath: Option<Real>,
}

impl SingleBeamSpec {
    /// 40 kHz rangefinder in air with a 16 mm transducer (HC-SR04 class), 8-cycle
    /// burst, and a threshold that hears a flat wall out to its 4 m range.
    pub fn ultrasonic() -> Self {
        let medium = Medium::AIR;
        let beam = Beam::piston_of(0.008, medium.wavelength(40e3));
        Self {
            frequency: 40e3,
            beam,
            fov: [2.0 * first_null(0.008, medium.wavelength(40e3)); 2],
            rays: [48, 48],
            medium,
            source_level_db: 120.0,
            threshold_db: 85.0,
            cycles: 8.0,
            min_range: 0.02,
            max_range: 4.0,
            assumed_speed: Some(343.0),
            noise_db: None,
            multipath: None,
        }
    }

    /// 200 kHz echo sounder in sea water with a 10 degree beam.
    pub fn echosounder() -> Self {
        let medium = Medium::SEA;
        let wavelength = medium.wavelength(200e3);
        let radius =
            1.6163 * wavelength / (std::f64::consts::TAU * (0.5 * 10f64.to_radians()).sin());
        Self {
            frequency: 200e3,
            beam: Beam::piston_of(radius, wavelength),
            fov: [2.0 * first_null(radius, wavelength); 2],
            rays: [48, 48],
            medium,
            source_level_db: 210.0,
            threshold_db: 100.0,
            cycles: 20.0,
            min_range: 0.3,
            max_range: 100.0,
            assumed_speed: None,
            noise_db: None,
            multipath: None,
        }
    }

    pub fn wavelength(&self) -> Real {
        self.medium.wavelength(self.frequency)
    }

    /// Sound speed used to turn time into range.
    pub fn range_speed(&self) -> Real {
        self.assumed_speed.unwrap_or(self.medium.speed())
    }

    /// Carrier wavenumber on the apparent range axis, `2 pi f / c_assumed`.
    pub fn apparent_wavenumber(&self) -> Real {
        std::f64::consts::TAU * self.frequency / self.range_speed()
    }

    /// Apparent range per true range, `c_assumed / c`.
    pub fn range_scale(&self) -> Real {
        self.range_speed() / self.medium.speed()
    }

    /// Matched-filter half-width in apparent range, `c tau / 2` (m).
    pub fn resolution(&self) -> Real {
        0.5 * self.range_speed() * self.cycles / self.frequency
    }

    fn validate(&self) -> Result<()> {
        let positive = [
            self.frequency,
            self.cycles,
            self.max_range,
            self.range_speed(),
        ]
        .iter()
        .all(|v| v.is_finite() && *v > 0.0);
        if !positive || self.rays.contains(&0) || !(self.min_range < self.max_range) {
            return Err(Error::Build(
                "sonar: invalid frequency, burst or range".into(),
            ));
        }
        Ok(())
    }
}

/// Angle of the first null of a baffled piston of `radius`, `asin(j11 / k a)`.
pub fn first_null(radius: Real, wavelength: Real) -> Real {
    (PISTON_FIRST_NULL * wavelength / (std::f64::consts::TAU * radius))
        .min(1.0)
        .asin()
}

/// One return of a ping: a threshold crossing and its envelope peak.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SonarReturn {
    /// Apparent range of the envelope peak (m).
    pub range: Real,
    /// Two-way travel time (s).
    pub time: Real,
    pub level_db: Real,
}

/// Everything one single-beam ping produced.
#[derive(Debug, Clone)]
pub struct Ping {
    /// First return past the blanking range.
    pub first: Option<SonarReturn>,
    pub returns: Vec<SonarReturn>,
    /// Matched-filter envelope on apparent range bins `start + i step`.
    pub envelope: Vec<Complex64>,
    pub start: Real,
    pub step: Real,
    pub echoes: Vec<Echo>,
}

impl Ping {
    /// Echo level (dB) of envelope bin `i` for source level `source_level_db`.
    pub fn level_db(&self, i: usize, source_level_db: Real) -> Real {
        source_level_db + 10.0 * self.envelope[i].norm_sqr().max(1e-300).log10()
    }
}

/// A single-beam sonar with its ray grid.
pub struct SingleBeam {
    spec: SingleBeamSpec,
    grid: BeamGrid,
    rng: SensorRng,
    frame: u64,
    seed: u64,
}

/// Bins per matched-filter half-width of a single-beam envelope.
const ENVELOPE_OVERSAMPLE: Real = 8.0;

impl SingleBeam {
    pub fn new(spec: SingleBeamSpec, seed: u64) -> Result<Self> {
        spec.validate()?;
        let mut grid = ray_grid(spec.fov, spec.rays, &spec.beam);
        grid.set_gains(|azimuth, elevation| spec.beam.main_lobe_power(azimuth, elevation));
        Ok(Self {
            grid,
            spec,
            rng: SensorRng::new(seed),
            frame: 0,
            seed,
        })
    }

    pub fn spec(&self) -> &SingleBeamSpec {
        &self.spec
    }

    pub fn grid(&self) -> &BeamGrid {
        &self.grid
    }

    /// Echo setup of a sonar at `pose` moving at `velocity`, casting with `filter`.
    pub fn setup<'a>(
        &self,
        pose: Transform,
        velocity: Vec3,
        filter: RayFilter,
        surfaces: &'a EchoSurfaces,
    ) -> EchoSetup<'a> {
        EchoSetup {
            pose,
            velocity,
            wavelength: self.spec.wavelength(),
            absorption: self.spec.medium.absorption(self.spec.frequency),
            max_range: self.spec.max_range * self.spec.medium.speed() / self.spec.range_speed()
                + self.spec.resolution(),
            surfaces,
            multipath: self.spec.multipath,
            seed: self.seed ^ self.frame.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            filter,
            cell_spread: Some(self.spec.resolution() / (16.0 * self.spec.range_scale())),
        }
    }

    /// One ping of a sonar at world `pose` riding on `mount`.
    pub fn ping(
        &mut self,
        query: &mut dyn SurfaceQuery,
        pose: Transform,
        mount: BodyId,
        surfaces: &EchoSurfaces,
    ) -> Result<Ping> {
        let motion = query.motion()?;
        let velocity = motion.point_velocity(mount, pose.position);
        let setup = self.setup(pose, velocity, motion.mounted(mount), surfaces);
        let echoes = trace(query, &self.grid, &setup)?;
        Ok(self.process(echoes))
    }

    /// Pings of `sonars` at `mounts` (world pose, body it rides on) from one
    /// batched cast; ping `i` is what [`Self::ping`] gives sonar `i`.
    pub fn ping_many(
        sonars: &mut [SingleBeam],
        query: &mut dyn SurfaceQuery,
        mounts: &[(Transform, BodyId)],
        surfaces: &EchoSurfaces,
    ) -> Result<Vec<Ping>> {
        check_mounts(sonars.len(), mounts.len())?;
        let motion = query.motion()?;
        let sensors: Vec<_> = sonars
            .iter()
            .zip(mounts)
            .map(|(sonar, &(pose, mount))| {
                let velocity = motion.point_velocity(mount, pose.position);
                (
                    &sonar.grid,
                    sonar.setup(pose, velocity, motion.mounted(mount), surfaces),
                )
            })
            .collect();
        let echoes = trace_many(query, &sensors)?;
        Ok(sonars
            .iter_mut()
            .zip(echoes)
            .map(|(sonar, echoes)| sonar.process(echoes))
            .collect())
    }

    /// Envelope and returns of `echoes` traced with [`Self::setup`].
    pub fn process(&mut self, echoes: Vec<Echo>) -> Ping {
        self.frame += 1;
        let spec = &self.spec;
        let scale = spec.range_scale();
        let resolution = spec.resolution();
        let wavenumber = spec.apparent_wavenumber();
        let step = resolution / ENVELOPE_OVERSAMPLE;
        let bins = (spec.max_range / step).ceil() as usize + 2;
        let mut envelope = vec![Complex64::new(0.0, 0.0); bins];
        let axis = RangeAxis {
            start: 0.0,
            step,
            resolution,
        };
        for echo in &echoes {
            add_footprint(&mut envelope, axis, echo, scale, wavenumber);
        }
        if let Some(noise) = spec.noise_db {
            add_noise(&mut envelope, noise, spec.source_level_db, &mut self.rng);
        }
        let threshold = db_to_linear(0.5 * (spec.threshold_db - spec.source_level_db));
        let returns = find_returns(&envelope, step, threshold, spec);
        Ping {
            first: returns.first().copied(),
            returns,
            envelope,
            start: 0.0,
            step,
            echoes,
        }
    }
}

/// Envelope peaks past every upward threshold crossing between the blanking and maximum ranges.
fn find_returns(
    envelope: &[Complex64],
    step: Real,
    threshold: Real,
    spec: &SingleBeamSpec,
) -> Vec<SonarReturn> {
    let magnitude: Vec<Real> = envelope.iter().map(|x| x.norm()).collect();
    let first = (spec.min_range / step).ceil() as usize;
    let last = ((spec.max_range / step).floor() as usize).min(magnitude.len().saturating_sub(2));
    let mut out = Vec::new();
    let mut i = first.max(1);
    while i <= last {
        if magnitude[i] < threshold {
            i += 1;
            continue;
        }
        while i < last && magnitude[i + 1] > magnitude[i] {
            i += 1;
        }
        let (offset, peak) = triangle_peak(magnitude[i - 1], magnitude[i], magnitude[i + 1]);
        let range = (i as Real + offset) * step;
        out.push(SonarReturn {
            range,
            time: 2.0 * range / spec.range_speed(),
            level_db: spec.source_level_db + 20.0 * peak.max(1e-300).log10(),
        });
        while i <= last && magnitude[i] >= threshold * 0.5 {
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangle_peak_recovers_a_sampled_triangle() {
        for offset in [-0.5, -0.3, 0.0, 0.2, 0.45] {
            let sample = |i: Real| 2.0 * pulse(i - offset, 4.0);
            let (d, peak) = triangle_peak(sample(-1.0), sample(0.0), sample(1.0));
            assert!(
                (d - offset).abs() < 1e-12 && (peak - 2.0).abs() < 1e-12,
                "{offset}: {d} {peak}"
            );
        }
    }

    /// A dense half-infinite strip of point echoes from `range` on, each
    /// `2 j k dr exp(-2 j k r)`, is the physical-optics echo of a plane: its
    /// envelope is one matched-filter triangle at the strip's front.
    #[test]
    fn a_plane_strip_of_echoes_makes_one_triangle() {
        let (k, resolution, range) = (730.0, 0.034, 1.0);
        let axis = RangeAxis {
            start: 0.9,
            step: resolution / 8.0,
            resolution,
        };
        let mut envelope = vec![Complex64::new(0.0, 0.0); 64];
        let (dr, fade) = (1e-5, 4.0 * resolution);
        let zero = Complex64::new(0.0, 0.0);
        for i in 0..(6.0 * resolution / dr) as usize {
            let depth = (i as Real + 0.5) * dr;
            let taper = if depth > fade {
                (0.25 * std::f64::consts::TAU * (depth - fade) / (2.0 * resolution))
                    .cos()
                    .powi(2)
            } else {
                1.0
            };
            let r = range + depth;
            let echo = Complex64::from_polar(
                2.0 * k * dr * taper,
                0.25 * std::f64::consts::TAU - 2.0 * k * r,
            );
            add_echo(&mut envelope, axis, r, echo, zero, k);
        }
        for (i, value) in envelope.iter().enumerate() {
            let x = axis.start + i as Real * axis.step - range;
            if (-resolution..2.5 * resolution).contains(&x) {
                let expected = pulse(x, resolution);
                assert!(
                    (value.norm() - expected).abs() < 0.01,
                    "{x}: {} vs {expected}",
                    value.norm()
                );
            }
        }
    }

    /// Away from its apex and feet the triangle is linear, so an echo with
    /// first moment `A d` is the same echo moved by `d`.
    #[test]
    fn an_echo_moment_moves_its_pulse() {
        let (resolution, range, shift) = (0.05, 1.0, 0.005);
        let axis = RangeAxis {
            start: 0.9,
            step: resolution / 40.0,
            resolution,
        };
        let amplitude = Complex64::from_polar(2.0, 0.7);
        let echo = Echo {
            ray: 0,
            range,
            radial_velocity: 0.0,
            amplitude,
            diffuse: Complex64::new(0.0, 0.0),
            moment: amplitude * shift,
            spread: 0.0,
            point: Vec3::ZERO,
            shape: None,
            body: BodyId::NONE,
            bounced: false,
        };
        let zero = Complex64::new(0.0, 0.0);
        let mut moved = vec![zero; 200];
        let mut moment = vec![zero; 200];
        add_echo(&mut moved, axis, range + shift, amplitude, zero, 0.0);
        add_footprint(&mut moment, axis, &echo, 1.0, 0.0);
        let mut checked = 0;
        for (i, (a, b)) in moved.iter().zip(&moment).enumerate() {
            let x = (axis.start + i as Real * axis.step - range).abs();
            if (2.0 * shift..resolution - 2.0 * shift).contains(&x) {
                assert!((a - b).norm() < 1e-9, "{x}: {a} vs {b}");
                checked += 1;
            }
        }
        assert!(checked > 40, "{checked}");
    }
}
