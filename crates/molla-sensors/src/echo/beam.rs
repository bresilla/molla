//! Beam patterns and the ray tubes that sample a beam.
//!
//! Sensor frame: +X is the boresight, +Y is left, +Z is up. Azimuth turns
//! from +X towards +Y, elevation lifts out of the XY plane.

use molla_math::{Real, Vec3};
use std::f64::consts::LN_2;

/// Angular shape of a transducer or antenna power pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BeamShape {
    /// Flat inside the half-power widths, zero outside.
    Uniform,
    /// Gaussian main lobe through the half-power widths.
    #[default]
    Gaussian,
    /// Baffled circular piston, `(2 J1(u) / u)^2`, with side lobes.
    Piston,
}

/// One-way power pattern: `shape` through the full half-power widths
/// `[azimuth, elevation]` (rad), unity on the boresight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beam {
    pub shape: BeamShape,
    pub width: [Real; 2],
}

/// Argument of `(2 J1(u) / u)^2` where it falls to one half.
const PISTON_HALF_POWER: Real = 1.616_339_948_31;

/// First zero of `J1`, where `(2 J1(u) / u)^2` has its first null.
pub const PISTON_FIRST_NULL: Real = 3.831_705_970_21;

impl Beam {
    pub fn gaussian(azimuth: Real, elevation: Real) -> Self {
        Self {
            shape: BeamShape::Gaussian,
            width: [azimuth, elevation],
        }
    }

    pub fn piston(width: Real) -> Self {
        Self {
            shape: BeamShape::Piston,
            width: [width, width],
        }
    }

    pub fn uniform(azimuth: Real, elevation: Real) -> Self {
        Self {
            shape: BeamShape::Uniform,
            width: [azimuth, elevation],
        }
    }

    /// Piston beam of a transducer of `radius` at `wavelength`.
    pub fn piston_of(radius: Real, wavelength: Real) -> Self {
        let k_a = std::f64::consts::TAU * radius / wavelength;
        let half = (PISTON_HALF_POWER / k_a).min(1.0).asin();
        Self::piston(2.0 * half)
    }

    /// One-way power gain towards `azimuth`, `elevation` (rad) relative to the boresight.
    pub fn power(&self, azimuth: Real, elevation: Real) -> Real {
        let half = [0.5 * self.width[0], 0.5 * self.width[1]];
        match self.shape {
            BeamShape::Uniform => {
                if azimuth.abs() <= half[0] && elevation.abs() <= half[1] {
                    1.0
                } else {
                    0.0
                }
            }
            BeamShape::Gaussian => {
                let q = (azimuth / half[0]).powi(2) + (elevation / half[1]).powi(2);
                (-LN_2 * q).exp()
            }
            BeamShape::Piston => {
                let Some(u) = self.piston_argument(azimuth, elevation) else {
                    return 0.0;
                };
                let lobe = if u < 1e-8 {
                    1.0
                } else {
                    2.0 * bessel_j1(u) / u
                };
                lobe * lobe
            }
        }
    }

    /// [`Self::power`] inside the first null of a piston, zero past it.
    pub fn main_lobe_power(&self, azimuth: Real, elevation: Real) -> Real {
        match (self.shape, self.piston_argument(azimuth, elevation)) {
            (BeamShape::Piston, Some(u)) if u >= PISTON_FIRST_NULL => 0.0,
            _ => self.power(azimuth, elevation),
        }
    }

    /// Argument `u` of a piston pattern towards `azimuth`, `elevation`; `None` behind it.
    fn piston_argument(&self, azimuth: Real, elevation: Real) -> Option<Real> {
        let direction = direction(azimuth, elevation);
        if direction.x <= 0.0 {
            return None;
        }
        let half = [0.5 * self.width[0], 0.5 * self.width[1]];
        let lateral = [direction.y / half[0].sin(), direction.z / half[1].sin()];
        Some(PISTON_HALF_POWER * lateral[0].hypot(lateral[1]))
    }
}

/// Bessel function of the first kind, order one (Abramowitz and Stegun 9.4.4 and 9.4.6).
pub fn bessel_j1(x: Real) -> Real {
    let ax = x.abs();
    if ax <= 3.0 {
        let y = (x / 3.0).powi(2);
        x * (0.5
            + y * (-0.562_499_85
                + y * (0.210_935_73
                    + y * (-0.039_542_89
                        + y * (0.004_433_19 + y * (-0.000_317_61 + y * 0.000_011_09))))))
    } else {
        let y = 3.0 / ax;
        let f = 0.797_884_56
            + y * (0.000_001_56
                + y * (0.016_596_67
                    + y * (0.000_171_05
                        + y * (-0.002_495_11 + y * (0.001_136_53 - y * 0.000_200_33)))));
        let theta = ax - 2.356_194_49
            + y * (0.124_996_12
                + y * (0.000_056_5
                    + y * (-0.006_378_79
                        + y * (0.000_743_48 + y * (0.000_798_24 - y * 0.000_291_66)))));
        let v = f * theta.cos() / ax.sqrt();
        if x < 0.0 { -v } else { v }
    }
}

/// Unit sensor-frame direction of `azimuth`, `elevation`.
pub fn direction(azimuth: Real, elevation: Real) -> Vec3 {
    Vec3::new(
        elevation.cos() * azimuth.cos(),
        elevation.cos() * azimuth.sin(),
        elevation.sin(),
    )
}

/// Azimuth and elevation of a sensor-frame direction.
pub fn angles(direction: Vec3) -> (Real, Real) {
    (
        direction.y.atan2(direction.x),
        direction.z.atan2(direction.x.hypot(direction.y)),
    )
}

/// One ray tube of a beam, in the sensor frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamRay {
    pub direction: Vec3,
    /// Unit tube axes across the ray: towards growing azimuth and growing elevation.
    pub across: Vec3,
    pub up: Vec3,
    /// Angular tube widths along `across` and `up` (rad); their product is the solid angle.
    pub extent: [Real; 2],
    pub azimuth: Real,
    pub elevation: Real,
    /// One-way beam power gain at the ray, which is also its two-way amplitude gain.
    pub gain: Real,
    /// Change of `gain` across the tube along `across` and `up`, edge to edge.
    pub gain_slope: [Real; 2],
    /// Azimuth cell of the ray (the receive beam of a fan sonar).
    pub column: u32,
    /// Elevation cell of the ray.
    pub row: u32,
}

/// Ray tubes in row-major order: ray `row * columns + column`.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamGrid {
    pub rays: Vec<BeamRay>,
    pub columns: u32,
    pub rows: u32,
}

impl BeamGrid {
    pub fn len(&self) -> usize {
        self.rays.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rays.is_empty()
    }

    /// Set every ray's gain and its slope across the tube from `pattern(azimuth, elevation)`.
    pub fn set_gains(&mut self, pattern: impl Fn(Real, Real) -> Real) {
        for ray in &mut self.rays {
            let (az, el) = (ray.azimuth, ray.elevation);
            let half = [
                0.5 * ray.extent[0] / el.cos().max(1e-9),
                0.5 * ray.extent[1],
            ];
            ray.gain = pattern(az, el);
            ray.gain_slope = [
                pattern(az + half[0], el) - pattern(az - half[0], el),
                pattern(az, el + half[1]) - pattern(az, el - half[1]),
            ];
        }
    }

    /// Neighbours of ray `i` before and after it along `across` (axis 0) and `up` (axis 1).
    pub fn neighbours(&self, i: usize, axis: usize) -> [Option<usize>; 2] {
        let (column, row) = (i as u32 % self.columns, i as u32 / self.columns);
        match axis {
            0 => [
                (column > 0).then(|| i - 1),
                (column + 1 < self.columns).then(|| i + 1),
            ],
            _ => [
                (row > 0).then(|| i - self.columns as usize),
                (row + 1 < self.rows).then(|| i + self.columns as usize),
            ],
        }
    }
}

/// Tubes on an even azimuth-elevation grid of `count` cells over the full
/// fields of view `fov`, centred on the boresight, weighted by `beam`.
pub fn ray_grid(fov: [Real; 2], count: [u32; 2], beam: &Beam) -> BeamGrid {
    ray_grid_about(fov, count, [0.0, 0.0], beam)
}

/// [`ray_grid`] with its centre turned to `centre` = `[azimuth, elevation]`;
/// the beam pattern stays on the boresight.
pub fn ray_grid_about(fov: [Real; 2], count: [u32; 2], centre: [Real; 2], beam: &Beam) -> BeamGrid {
    let [na, ne] = [count[0].max(1), count[1].max(1)];
    let step = [fov[0] / na as Real, fov[1] / ne as Real];
    let mut rays = Vec::with_capacity((na * ne) as usize);
    for row in 0..ne {
        let elevation = centre[1] - 0.5 * fov[1] + (row as Real + 0.5) * step[1];
        for column in 0..na {
            let azimuth = centre[0] - 0.5 * fov[0] + (column as Real + 0.5) * step[0];
            rays.push(BeamRay {
                direction: direction(azimuth, elevation),
                across: Vec3::new(-azimuth.sin(), azimuth.cos(), 0.0),
                up: Vec3::new(
                    -elevation.sin() * azimuth.cos(),
                    -elevation.sin() * azimuth.sin(),
                    elevation.cos(),
                ),
                extent: [step[0] * elevation.cos(), step[1]],
                azimuth,
                elevation,
                gain: 0.0,
                gain_slope: [0.0; 2],
                column,
                row,
            });
        }
    }
    let mut grid = BeamGrid {
        rays,
        columns: na,
        rows: ne,
    };
    grid.set_gains(|azimuth, elevation| beam.power(azimuth, elevation));
    grid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_fall_to_half_power_at_half_the_width() {
        for beam in [Beam::gaussian(0.4, 0.2), Beam::piston(0.4)] {
            assert!((beam.power(0.0, 0.0) - 1.0).abs() < 1e-12);
            assert!((beam.power(0.2, 0.0) - 0.5).abs() < 1e-6, "{beam:?}");
        }
        assert!((Beam::gaussian(0.4, 0.2).power(0.0, 0.1) - 0.5).abs() < 1e-12);
        assert_eq!(Beam::uniform(0.4, 0.2).power(0.21, 0.0), 0.0);
    }

    #[test]
    fn bessel_j1_matches_reference_values() {
        for (x, j) in [
            (1.0, 0.440_050_585_7),
            (2.5, 0.497_094_102),
            (5.0, -0.327_579_137_6),
        ] {
            assert!((bessel_j1(x) - j).abs() < 2e-7, "{x}");
        }
        assert!(bessel_j1(3.831_705_97).abs() < 1e-6);
    }

    #[test]
    fn piston_width_follows_the_transducer_size() {
        let lambda = 343.0 / 40e3;
        let radius = 0.008;
        let beam = Beam::piston_of(radius, lambda);
        let small_angle = 1.029 * lambda / (2.0 * radius);
        assert!(
            (beam.width[0] / small_angle - 1.0).abs() < 0.03,
            "{:?}",
            beam.width
        );
        assert!((beam.power(0.5 * beam.width[0], 0.0) - 0.5).abs() < 1e-3);
        let null = (3.8317 * lambda / (std::f64::consts::TAU * radius)).asin();
        assert!(beam.power(null, 0.0) < 1e-6 && beam.power(0.0, null) < 1e-6);
    }

    #[test]
    fn grid_tubes_cover_the_field_of_view() {
        let grid = ray_grid([0.8, 0.4], [16, 8], &Beam::uniform(1.0, 1.0));
        let solid: Real = grid.rays.iter().map(|r| r.extent[0] * r.extent[1]).sum();
        let exact = 0.8 * 2.0 * (0.2f64).sin();
        assert!((solid - exact).abs() < 1e-3 * exact, "{solid} {exact}");
        assert_eq!(grid.neighbours(17, 0), [Some(16), Some(18)]);
        assert_eq!(grid.neighbours(16, 0), [None, Some(17)]);
        assert_eq!(grid.neighbours(17, 1), [Some(1), Some(33)]);
        assert_eq!(grid.neighbours(120, 1), [Some(104), None]);
        for ray in &grid.rays {
            assert!(ray.direction.dot(ray.across).abs() < 1e-12);
            assert!(ray.direction.dot(ray.up).abs() < 1e-12);
            let (az, el) = angles(ray.direction);
            assert!((az - ray.azimuth).abs() < 1e-12 && (el - ray.elevation).abs() < 1e-12);
        }
    }

    #[test]
    fn gain_slopes_carry_the_pattern_to_the_tube_edges() {
        let beam = Beam::gaussian(0.3, 0.3);
        let grid = ray_grid([0.6, 0.6], [24, 24], &beam);
        let mut worst = 0.0;
        for ray in &grid.rays {
            let half = [
                0.5 * ray.extent[0] / ray.elevation.cos(),
                0.5 * ray.extent[1],
            ];
            for (s, t) in [(0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)] {
                let linear = ray.gain + ray.gain_slope[0] * s + ray.gain_slope[1] * t;
                let exact = beam.power(
                    ray.azimuth + 2.0 * s * half[0],
                    ray.elevation + 2.0 * t * half[1],
                );
                worst = Real::max(worst, (linear - exact).abs());
            }
        }
        assert!(worst < 0.01, "{worst}");
    }
}
