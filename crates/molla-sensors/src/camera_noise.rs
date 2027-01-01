//! Per-pixel camera sensor noise, drawn from a counter hash so the host reproduces every
//! GPU draw.

use crate::lidar::pcg;
use molla_core::{Error, Result};

/// Sensor noise on the final images of a camera batch. Colour and HDR channels get shot and
/// read noise with `sigma^2 = max(v, 0) / photons + read^2` on each linear value `v` (LDR
/// values in 0..1, clamped there; HDR clamped at zero). Depth hits get
/// `sigma = depth[0] + depth[1] * d^2`. Each pixel draws one standard normal per lane from
/// `(seed, frame, pixel, lane)`: lanes 0 to 2 for red, green and blue of both colour images,
/// lane 3 for depth; `pixel` is the batch pixel index and `frame` the camera's noise frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CameraNoise {
    /// Photons collected at a unit linear signal; zero disables shot noise.
    pub photons: f32,
    /// Read noise standard deviation in linear units.
    pub read: f32,
    /// Depth noise standard deviation: constant (m) and quadratic (1/m) terms.
    pub depth: [f32; 2],
    pub seed: u32,
}

impl CameraNoise {
    pub const NONE: Self = Self {
        photons: 0.0,
        read: 0.0,
        depth: [0.0, 0.0],
        seed: 0,
    };

    pub fn is_none(&self) -> bool {
        self.photons == 0.0 && self.read == 0.0 && self.depth == [0.0, 0.0]
    }

    pub fn validate(&self) -> Result<()> {
        let values = [self.photons, self.read, self.depth[0], self.depth[1]];
        if values.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(Error::Solver(
                "camera noise: photons, read and depth terms must be finite and non-negative"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Standard normal draw of `lane` at batch pixel `pixel` in noise frame `frame`.
    pub fn gaussian(&self, frame: u32, pixel: u32, lane: u32) -> f32 {
        let stream = pcg(self.seed ^ pcg(frame));
        let a = pcg(stream ^ pcg(pixel.wrapping_mul(4).wrapping_add(lane)));
        let b = pcg(a);
        let u1 = ((a >> 8) as f32 + 0.5) / 16_777_216.0;
        let u2 = (b >> 8) as f32 / 16_777_216.0;
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::PI * (2.0 * u2 - 1.0)).cos()
    }

    /// Colour noise standard deviation at linear value `v`.
    pub fn sigma(&self, v: f32) -> f32 {
        let shot = if self.photons > 0.0 {
            v.max(0.0) / self.photons
        } else {
            0.0
        };
        (shot + self.read * self.read).sqrt()
    }

    /// Noisy HDR colour of a pixel.
    pub fn hdr(&self, rgb: [f32; 3], frame: u32, pixel: u32) -> [f32; 3] {
        std::array::from_fn(|k| {
            let v = rgb[k];
            (v + self.sigma(v) * self.gaussian(frame, pixel, k as u32)).max(0.0)
        })
    }

    /// Noisy packed RGBA8 colour of a pixel; alpha is kept.
    pub fn color(&self, packed: u32, frame: u32, pixel: u32) -> u32 {
        let mut out = packed & 0xff00_0000;
        for k in 0..3 {
            let c = ((packed >> (8 * k)) & 255) as f32 / 255.0;
            let v = (c + self.sigma(c) * self.gaussian(frame, pixel, k)).clamp(0.0, 1.0);
            out |= ((v * 255.0 + 0.5) as u32) << (8 * k);
        }
        out
    }

    /// Noisy depth of a pixel; misses (non-positive depths) are kept.
    pub fn depth(&self, d: f32, frame: u32, pixel: u32) -> f32 {
        if d <= 0.0 {
            return d;
        }
        let s = self.depth[0] + self.depth[1] * d * d;
        (d + s * self.gaussian(frame, pixel, 3)).max(1e-6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_are_standard_normal_and_independent_across_pixels_lanes_and_frames() {
        let noise = CameraNoise {
            read: 0.01,
            seed: 7,
            ..CameraNoise::NONE
        };
        let n = 200_000u32;
        let draws: Vec<f64> = (0..n)
            .map(|i| f64::from(noise.gaussian(i % 5, i / 20, i % 4)))
            .collect();
        let mean = draws.iter().sum::<f64>() / f64::from(n);
        let var = draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / f64::from(n);
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.02, "variance {var}");
        let pair = (0..n / 2)
            .map(|i| f64::from(noise.gaussian(0, i, 0)) * f64::from(noise.gaussian(1, i, 0)))
            .sum::<f64>()
            / f64::from(n / 2);
        assert!(pair.abs() < 0.02, "frame correlation {pair}");
        let other = CameraNoise { seed: 8, ..noise };
        assert_ne!(noise.gaussian(0, 3, 1), other.gaussian(0, 3, 1));
    }

    #[test]
    fn shot_noise_grows_with_signal_and_misses_keep_their_depth() {
        let noise = CameraNoise {
            photons: 400.0,
            read: 0.002,
            depth: [0.001, 0.002],
            seed: 1,
        };
        assert!((noise.sigma(0.0) - 0.002).abs() < 1e-9);
        assert!((noise.sigma(1.0) - (1.0 / 400.0 + 4e-6f32).sqrt()).abs() < 1e-7);
        assert_eq!(noise.depth(-1.0, 3, 9), -1.0);
        let d = noise.depth(2.0, 3, 9);
        let expected = 2.0 + 0.009 * noise.gaussian(3, 9, 3);
        assert!((d - expected).abs() < 1e-6);
        assert_eq!(noise.color(0xff00_0000, 0, 0) >> 24, 0xff);
        assert!(CameraNoise::NONE.is_none() && !noise.is_none());
        assert!(
            CameraNoise {
                read: -1.0,
                ..noise
            }
            .validate()
            .is_err()
        );
    }
}
