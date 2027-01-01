//! FMCW MIMO radar on the echo core.
//!
//! Echoes are spread onto a lattice of point scatterers, the scatterers
//! become a range-Doppler cube per virtual channel (rendered with the
//! window's exact tone response, or synthesized as raw IF samples and
//! transformed), a cell-averaging CFAR finds peaks in the channel-averaged
//! power map, and CLEAN with RELAX refinement over the virtual array turns
//! each peak into detections with range, azimuth, elevation, radial
//! velocity, RCS and SNR. IF phases refer to the centre of every aperture.

mod process;

use crate::echo::scatter::check_mounts;
use crate::echo::{
    Beam, BeamGrid, Echo, EchoSetup, EchoSurfaces, Medium, SurfaceQuery, db_to_linear, ray_grid,
    trace, trace_many,
};
use crate::noise::SensorRng;
use crate::ray_query::RayFilter;
use molla_core::{BodyId, Error, Result};
use molla_math::{Real, Transform, Vec3};
pub use process::{
    AdcCube, RangeDopplerCube, RangeDopplerMap, Scatterer, ca_threshold, gather_scatterers,
    lattice, tone_response,
};

/// Boltzmann constant (J/K).
pub const BOLTZMANN: Real = 1.380_649e-23;
/// Reference noise temperature (K).
pub const NOISE_TEMPERATURE: Real = 290.0;

/// Taper applied before the range and Doppler transforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Window {
    Rectangular,
    #[default]
    Hann,
}

/// Cell-averaging CFAR over the range-Doppler power map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cfar {
    /// Guard cells on each side, `[range, doppler]`.
    pub guard: [usize; 2],
    /// Training cells on each side beyond the guard, `[range, doppler]`.
    pub train: [usize; 2],
    /// False-alarm probability per cell.
    pub false_alarm: Real,
    /// Further angle peaks, found by cancelling the stronger ones, are reported
    /// within this many dB of the strongest one in a cell.
    pub angle_span_db: Real,
    /// Most targets resolved in angle per range-Doppler cell.
    pub angle_targets: usize,
}

impl Default for Cfar {
    fn default() -> Self {
        Self {
            guard: [2, 2],
            train: [8, 4],
            false_alarm: 1e-6,
            angle_span_db: 15.0,
            angle_targets: 4,
        }
    }
}

/// Waveform, array, link budget and processing of one FMCW radar.
#[derive(Debug, Clone, PartialEq)]
pub struct RadarSpec {
    /// Carrier frequency (Hz).
    pub carrier: Real,
    /// Chirp bandwidth (Hz); range resolution is `c / (2 B)`.
    pub bandwidth: Real,
    /// Chirp repetition interval, also the sampling window of one chirp (s).
    pub chirp_time: Real,
    /// Complex samples per chirp; a power of two.
    pub samples: usize,
    /// Chirps per frame; a power of two.
    pub chirps: usize,
    /// Virtual array elements at half-wavelength spacing, `[along +Y, along +Z]`.
    pub array: [usize; 2],
    /// Zero-padded angle transform sizes, `[azimuth, elevation]`.
    pub angle_bins: [usize; 2],
    pub transmit_power_dbm: Real,
    /// Boresight gain of one antenna (dBi), counted on transmit and on receive.
    pub antenna_gain_dbi: Real,
    pub noise_figure_db: Real,
    pub losses_db: Real,
    /// Antenna element pattern.
    pub beam: Beam,
    /// Full ray fields of view `[azimuth, elevation]` (rad).
    pub fov: [Real; 2],
    /// Ray tubes `[azimuth, elevation]` across the fields of view.
    pub rays: [u32; 2],
    /// Range below which peaks are ignored (m).
    pub min_range: Real,
    pub cfar: Cfar,
    pub window: Window,
    pub medium: Medium,
    /// Coherent reflectance above which surfaces add a mirror-bounce path.
    pub multipath: Option<Real>,
    /// Add receiver thermal noise.
    pub thermal_noise: bool,
    /// Keep the raw IF samples in the frame and process from them.
    pub raw: bool,
}

impl Default for RadarSpec {
    /// A 77 GHz corner radar: 0.3 m bins to 38 m, 0.25 m/s bins to +/-8 m/s, 2x4 MIMO.
    fn default() -> Self {
        Self {
            carrier: 77e9,
            bandwidth: 500e6,
            chirp_time: 120e-6,
            samples: 128,
            chirps: 64,
            array: [8, 1],
            angle_bins: [64, 1],
            transmit_power_dbm: 12.0,
            antenna_gain_dbi: 10.0,
            noise_figure_db: 12.0,
            losses_db: 0.0,
            beam: Beam::gaussian(1.4, 0.35),
            fov: [1.6, 0.4],
            rays: [320, 80],
            min_range: 0.5,
            cfar: Cfar::default(),
            window: Window::Hann,
            medium: Medium::RADIO,
            multipath: None,
            thermal_noise: true,
            raw: false,
        }
    }
}

impl RadarSpec {
    pub fn wavelength(&self) -> Real {
        self.medium.speed() / self.carrier
    }

    pub fn range_resolution(&self) -> Real {
        self.medium.speed() / (2.0 * self.bandwidth)
    }

    /// Farthest range the complex IF sampling covers (m).
    pub fn max_range(&self) -> Real {
        self.samples as Real * self.range_resolution()
    }

    pub fn velocity_resolution(&self) -> Real {
        self.wavelength() / (2.0 * self.chirps as Real * self.chirp_time)
    }

    /// Largest unambiguous radial speed (m/s).
    pub fn max_velocity(&self) -> Real {
        self.wavelength() / (4.0 * self.chirp_time)
    }

    /// Boresight angle resolution `2 / N` (rad) along each array axis.
    pub fn angle_resolution(&self) -> [Real; 2] {
        [2.0 / self.array[0] as Real, 2.0 / self.array[1] as Real]
    }

    pub fn channels(&self) -> usize {
        self.array[0] * self.array[1]
    }

    /// `P_t G^2 lambda^2 / ((4 pi)^2 L)` (W m^2): received power is this times `|echo|^2`.
    pub fn link_constant(&self) -> Real {
        let lambda = self.wavelength();
        let power = 1e-3 * db_to_linear(self.transmit_power_dbm);
        let gain = db_to_linear(self.antenna_gain_dbi);
        power * gain * gain * lambda * lambda
            / ((4.0 * std::f64::consts::PI).powi(2) * db_to_linear(self.losses_db))
    }

    /// Thermal noise power of one complex IF sample, `k T F f_s` (W).
    pub fn sample_noise(&self) -> Real {
        let rate = self.samples as Real / self.chirp_time;
        BOLTZMANN * NOISE_TEMPERATURE * db_to_linear(self.noise_figure_db) * rate
    }

    fn validate(&self) -> Result<()> {
        let pow2 = |n: usize| n >= 2 && n.is_power_of_two();
        let positive = [self.carrier, self.bandwidth, self.chirp_time]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0);
        if !positive
            || !pow2(self.samples)
            || !pow2(self.chirps)
            || self.array.contains(&0)
            || self.angle_bins.iter().zip(self.array).any(|(&b, a)| b < a)
            || self.rays.contains(&0)
            || !(self.cfar.false_alarm > 0.0 && self.cfar.false_alarm < 1.0)
        {
            return Err(Error::Build(
                "radar: invalid waveform, array or CFAR".into(),
            ));
        }
        Ok(())
    }
}

/// One radar detection in the sensor frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadarDetection {
    pub range: Real,
    /// Angle left of +X (rad).
    pub azimuth: Real,
    /// Angle above the XY plane (rad); zero for a radar without elevation channels.
    pub elevation: Real,
    /// Positive moves away (m/s).
    pub radial_velocity: Real,
    /// Radar cross-section from the peak power and the range equation (m^2).
    pub rcs: Real,
    pub snr_db: Real,
    pub power_dbm: Real,
    /// Sensor-frame position.
    pub position: Vec3,
}

/// Everything one radar frame produced.
#[derive(Debug, Clone)]
pub struct RadarFrame {
    pub detections: Vec<RadarDetection>,
    pub echoes: Vec<Echo>,
    pub map: RangeDopplerMap,
    /// Raw IF samples when the spec asks for them.
    pub adc: Option<AdcCube>,
    /// Noise power of one beamformed range-Doppler cell (W).
    pub noise_power: Real,
}

/// An FMCW radar with its ray grid.
pub struct Radar {
    spec: RadarSpec,
    grid: BeamGrid,
    rng: SensorRng,
    seed: u64,
}

impl Radar {
    pub fn new(spec: RadarSpec, seed: u64) -> Result<Self> {
        spec.validate()?;
        let grid = ray_grid(spec.fov, spec.rays, &spec.beam);
        Ok(Self {
            spec,
            grid,
            rng: SensorRng::new(seed),
            seed,
        })
    }

    pub fn spec(&self) -> &RadarSpec {
        &self.spec
    }

    /// Fill the air with `medium`, such as rain that starts, and keep the noise stream and the
    /// surfaces that the radar has seen so far.
    pub fn set_medium(&mut self, medium: Medium) {
        self.spec.medium = medium;
    }

    pub fn grid(&self) -> &BeamGrid {
        &self.grid
    }

    /// Echo setup of a radar at `pose` moving at `velocity`, casting with `filter`.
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
            absorption: self.spec.medium.absorption(self.spec.carrier),
            max_range: self.spec.max_range(),
            surfaces,
            multipath: self.spec.multipath,
            seed: self.seed,
            filter,
            cell_spread: None,
        }
    }

    /// One frame of a radar at world `pose` riding on `mount` (`BodyId::NONE` for a fixed radar).
    pub fn scan(
        &mut self,
        query: &mut dyn SurfaceQuery,
        pose: Transform,
        mount: BodyId,
        surfaces: &EchoSurfaces,
    ) -> Result<RadarFrame> {
        let motion = query.motion()?;
        let velocity = motion.point_velocity(mount, pose.position);
        let setup = self.setup(pose, velocity, motion.mounted(mount), surfaces);
        let echoes = trace(query, &self.grid, &setup)?;
        Ok(self.process(echoes))
    }

    /// Frames of `radars` at `mounts` (world pose, body it rides on) from one
    /// batched cast; frame `i` is what [`Self::scan`] gives radar `i`.
    pub fn scan_many(
        radars: &mut [Radar],
        query: &mut dyn SurfaceQuery,
        mounts: &[(Transform, BodyId)],
        surfaces: &EchoSurfaces,
    ) -> Result<Vec<RadarFrame>> {
        check_mounts(radars.len(), mounts.len())?;
        let motion = query.motion()?;
        let sensors: Vec<_> = radars
            .iter()
            .zip(mounts)
            .map(|(radar, &(pose, mount))| {
                let velocity = motion.point_velocity(mount, pose.position);
                (
                    &radar.grid,
                    radar.setup(pose, velocity, motion.mounted(mount), surfaces),
                )
            })
            .collect();
        let echoes = trace_many(query, &sensors)?;
        Ok(radars
            .iter_mut()
            .zip(echoes)
            .map(|(radar, echoes)| radar.process(echoes))
            .collect())
    }

    /// Detections, map and optional raw samples of `echoes` traced with [`Self::setup`].
    pub fn process(&mut self, echoes: Vec<Echo>) -> RadarFrame {
        let spec = &self.spec;
        let scale = spec.link_constant().sqrt();
        let scatterers = gather_scatterers(&echoes, &self.grid, spec, scale);
        let (cube, adc) = if spec.raw {
            let mut adc = AdcCube::synthesize(&scatterers, spec);
            if spec.thermal_noise {
                adc.add_noise(spec.sample_noise(), &mut self.rng);
            }
            (adc.transform(spec), Some(adc))
        } else {
            let mut cube = process::render_cube(&scatterers, spec);
            if spec.thermal_noise {
                cube.add_noise(process::cell_noise(spec), &mut self.rng);
            }
            (cube, None)
        };
        let map = cube.power_map();
        let noise_power = process::cell_noise(spec) / spec.channels() as Real;
        let detections = process::detect(&cube, &map, spec, noise_power);
        RadarFrame {
            detections,
            echoes,
            map,
            adc,
            noise_power,
        }
    }
}
