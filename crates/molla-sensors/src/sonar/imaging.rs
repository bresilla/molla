//! Imaging sonar: a fan of receive beams, each a bundle of ray-tube columns,
//! whose echoes fill a beams x range-bins image of coherent matched-filter
//! sums (speckle comes from the diffuse random phases), and side-scan sonar
//! built from two sideways single-beam fans.

use super::{RangeAxis, add_footprint, add_noise};
use crate::echo::scatter::check_mounts;
use crate::echo::{
    Beam, BeamGrid, Complex64, Echo, EchoSetup, EchoSurfaces, Medium, SurfaceQuery, ray_grid,
    trace, trace_many,
};
use crate::noise::SensorRng;
use crate::ray_query::RayFilter;
use molla_core::{BodyId, Error, Result};
use molla_math::{Quat, Real, Transform, Vec3};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImagingSonarSpec {
    pub frequency: Real,
    pub beams: u32,
    /// Horizontal swath and vertical aperture (rad).
    pub fov: [Real; 2],
    /// Ray columns per beam and ray rows over the vertical aperture.
    pub rays_per_beam: [u32; 2],
    /// Vertical transmit-receive pattern; only its elevation width is used.
    pub vertical: Beam,
    pub bins: u32,
    pub min_range: Real,
    pub max_range: Real,
    /// Burst length in carrier cycles.
    pub cycles: Real,
    pub medium: Medium,
    /// Source level at 1 m (dB re 1 uPa in water).
    pub source_level_db: Real,
    /// Ambient noise level per image cell; `None` is noiseless.
    pub noise_db: Option<Real>,
    /// Sound speed the sensor converts time to range with; `None` uses the medium's.
    pub assumed_speed: Option<Real>,
    pub multipath: Option<Real>,
}

impl ImagingSonarSpec {
    /// 900 kHz forward-looking multibeam: 256 beams over 130 degrees, 20 degree vertical aperture, 40 m.
    pub fn forward_looking() -> Self {
        Self {
            frequency: 900e3,
            beams: 256,
            fov: [130f64.to_radians(), 20f64.to_radians()],
            rays_per_beam: [2, 48],
            vertical: Beam::gaussian(1.0, 20f64.to_radians()),
            bins: 512,
            min_range: 0.1,
            max_range: 40.0,
            cycles: 20.0,
            medium: Medium::SEA,
            source_level_db: 205.0,
            noise_db: Some(60.0),
            assumed_speed: None,
            multipath: None,
        }
    }

    /// 450 kHz side-scan channel: one beam 1 degree along track, 50 degrees across, 60 m.
    pub fn side_scan() -> Self {
        Self {
            frequency: 450e3,
            beams: 1,
            fov: [1f64.to_radians(), 50f64.to_radians()],
            rays_per_beam: [6, 400],
            vertical: Beam::gaussian(1.0, 50f64.to_radians()),
            bins: 1024,
            min_range: 0.5,
            max_range: 60.0,
            cycles: 20.0,
            medium: Medium::SEA,
            source_level_db: 210.0,
            noise_db: Some(55.0),
            assumed_speed: None,
            multipath: None,
        }
    }

    pub fn wavelength(&self) -> Real {
        self.medium.wavelength(self.frequency)
    }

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

    /// Range bin width (m).
    pub fn bin_width(&self) -> Real {
        (self.max_range - self.min_range) / self.bins as Real
    }

    /// Matched-filter half-width, never below one bin (m).
    pub fn resolution(&self) -> Real {
        (0.5 * self.range_speed() * self.cycles / self.frequency).max(self.bin_width())
    }

    fn validate(&self) -> Result<()> {
        let positive = [self.frequency, self.cycles, self.range_speed()]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0);
        if !positive
            || self.beams == 0
            || self.bins == 0
            || self.rays_per_beam.contains(&0)
            || !(self.min_range >= 0.0 && self.min_range < self.max_range)
        {
            return Err(Error::Build(
                "imaging sonar: invalid beams, bins or range".into(),
            ));
        }
        Ok(())
    }
}

/// Beams x range-bins image of coherent echo amplitude.
#[derive(Debug, Clone, PartialEq)]
pub struct SonarImage {
    pub beams: usize,
    pub bins: usize,
    /// Beam bearings, left of the boresight positive (rad).
    pub bearings: Vec<Real>,
    /// Apparent range of bin `i` is `start + i step`.
    pub start: Real,
    pub step: Real,
    pub source_level_db: Real,
    /// Amplitude indexed `[beam][bin]`.
    pub amplitude: Vec<Complex64>,
}

impl SonarImage {
    pub fn intensity(&self, beam: usize, bin: usize) -> Real {
        self.amplitude[beam * self.bins + bin].norm_sqr()
    }

    /// Echo level of a cell (dB, the source level's reference).
    pub fn level_db(&self, beam: usize, bin: usize) -> Real {
        self.source_level_db + 10.0 * self.intensity(beam, bin).max(1e-300).log10()
    }

    pub fn range(&self, bin: usize) -> Real {
        self.start + bin as Real * self.step
    }

    /// `(beam, bin)` of the brightest cell.
    pub fn brightest(&self) -> (usize, usize) {
        let i = (0..self.amplitude.len())
            .max_by(|&a, &b| {
                self.amplitude[a]
                    .norm_sqr()
                    .total_cmp(&self.amplitude[b].norm_sqr())
            })
            .unwrap_or(0);
        (i / self.bins, i % self.bins)
    }

    /// Levels of one beam's bins (dB).
    pub fn line_db(&self, beam: usize) -> Vec<Real> {
        (0..self.bins).map(|b| self.level_db(beam, b)).collect()
    }
}

/// A fan-imaging sonar with its ray grid.
pub struct ImagingSonar {
    spec: ImagingSonarSpec,
    grid: BeamGrid,
    rng: SensorRng,
    frame: u64,
    seed: u64,
}

impl ImagingSonar {
    pub fn new(spec: ImagingSonarSpec, seed: u64) -> Result<Self> {
        spec.validate()?;
        let columns = spec.beams * spec.rays_per_beam[0];
        let mut grid = ray_grid(
            spec.fov,
            [columns, spec.rays_per_beam[1]],
            &Beam::uniform(2.0 * spec.fov[0], 2.0 * spec.fov[1]),
        );
        grid.set_gains(|_, elevation| spec.vertical.power(0.0, elevation));
        Ok(Self {
            spec,
            grid,
            rng: SensorRng::new(seed),
            frame: 0,
            seed,
        })
    }

    pub fn spec(&self) -> &ImagingSonarSpec {
        &self.spec
    }

    pub fn grid(&self) -> &BeamGrid {
        &self.grid
    }

    /// Bearing of beam `beam` (rad).
    pub fn bearing(&self, beam: usize) -> Real {
        let width = self.spec.fov[0] / self.spec.beams as Real;
        0.5 * self.spec.fov[0] - (beam as Real + 0.5) * width
    }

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
            cell_spread: Some(0.25 * self.spec.resolution() / self.spec.range_scale()),
        }
    }

    /// One ping of a sonar at world `pose` riding on `mount`.
    pub fn ping(
        &mut self,
        query: &mut dyn SurfaceQuery,
        pose: Transform,
        mount: BodyId,
        surfaces: &EchoSurfaces,
    ) -> Result<(SonarImage, Vec<Echo>)> {
        let motion = query.motion()?;
        let velocity = motion.point_velocity(mount, pose.position);
        let setup = self.setup(pose, velocity, motion.mounted(mount), surfaces);
        let echoes = trace(query, &self.grid, &setup)?;
        Ok((self.image(&echoes), echoes))
    }

    /// Pings of `sonars` at `mounts` (world pose, body it rides on) from one
    /// batched cast; ping `i` is what [`Self::ping`] gives sonar `i`.
    pub fn ping_many(
        sonars: &mut [ImagingSonar],
        query: &mut dyn SurfaceQuery,
        mounts: &[(Transform, BodyId)],
        surfaces: &EchoSurfaces,
    ) -> Result<Vec<(SonarImage, Vec<Echo>)>> {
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
            .map(|(sonar, echoes)| (sonar.image(&echoes), echoes))
            .collect())
    }

    /// Image of `echoes` traced with [`Self::setup`].
    pub fn image(&mut self, echoes: &[Echo]) -> SonarImage {
        self.frame += 1;
        let spec = &self.spec;
        let (beams, bins) = (spec.beams as usize, spec.bins as usize);
        let scale = spec.range_scale();
        let (start, step, resolution) = (spec.min_range, spec.bin_width(), spec.resolution());
        let wavenumber = spec.apparent_wavenumber();
        let axis = RangeAxis {
            start,
            step,
            resolution,
        };
        let mut amplitude = vec![Complex64::new(0.0, 0.0); beams * bins];
        for echo in echoes {
            let ray = &self.grid.rays[echo.ray as usize];
            let beam = beams - 1 - (ray.column / spec.rays_per_beam[0]) as usize;
            let line = &mut amplitude[beam * bins..(beam + 1) * bins];
            add_footprint(line, axis, echo, scale, wavenumber);
        }
        if let Some(noise) = spec.noise_db {
            add_noise(&mut amplitude, noise, spec.source_level_db, &mut self.rng);
        }
        SonarImage {
            beams,
            bins,
            bearings: (0..beams).map(|b| self.bearing(b)).collect(),
            start,
            step,
            source_level_db: spec.source_level_db,
            amplitude,
        }
    }
}

/// Port and starboard lines of one side-scan ping, levels per range bin (dB).
#[derive(Debug, Clone, PartialEq)]
pub struct SideScanLines {
    pub port: Vec<Real>,
    pub starboard: Vec<Real>,
}

/// Side-scan sonar: two single-beam fans looking left and right of the
/// vehicle's +X, depressed by `depression`, stacking one line per ping.
pub struct SideScan {
    pub port: ImagingSonar,
    pub starboard: ImagingSonar,
    pub depression: Real,
    /// Lines oldest first.
    pub waterfall: Vec<SideScanLines>,
}

impl SideScan {
    pub fn new(spec: ImagingSonarSpec, depression: Real, seed: u64) -> Result<Self> {
        if spec.beams != 1 {
            return Err(Error::Build("side-scan: each side has one beam".into()));
        }
        Ok(Self {
            port: ImagingSonar::new(spec, seed)?,
            starboard: ImagingSonar::new(spec, seed ^ 0x5bd1_e995)?,
            depression,
            waterfall: Vec::new(),
        })
    }

    /// Transducer poses of port and starboard for a vehicle at `pose`.
    pub fn poses(&self, pose: Transform) -> [Transform; 2] {
        let side = |yaw: Real| {
            Transform::new(
                pose.position,
                pose.rotation * Quat::from_rotation_z(yaw) * Quat::from_rotation_y(self.depression),
            )
        };
        [
            side(0.5 * std::f64::consts::PI),
            side(-0.5 * std::f64::consts::PI),
        ]
    }

    /// One ping of both sides; the lines are appended to the waterfall and returned.
    pub fn ping(
        &mut self,
        query: &mut dyn SurfaceQuery,
        pose: Transform,
        mount: BodyId,
        surfaces: &EchoSurfaces,
    ) -> Result<SideScanLines> {
        let [left, right] = self.poses(pose);
        let (port, _) = self.port.ping(query, left, mount, surfaces)?;
        let (starboard, _) = self.starboard.ping(query, right, mount, surfaces)?;
        let lines = SideScanLines {
            port: port.line_db(0),
            starboard: starboard.line_db(0),
        };
        self.waterfall.push(lines.clone());
        Ok(lines)
    }
}
