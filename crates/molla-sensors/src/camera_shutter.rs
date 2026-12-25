//! Rolling shutter and exposure time of a moving camera.

use molla_core::{Error, Result};

/// Exposure timing of a camera batch. Row `y` of exposure sample `s` out of `S` sees the
/// camera at `y * line_time + sample_time(s, S)` seconds after the pose set for the frame,
/// moved by the camera's [`crate::ScanMotion`]; see `TiledCamera::set_camera_motion`.
/// Colour and HDR colour average the samples, the other channels come from sample 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraShutter {
    /// Seconds between the exposures of successive rows; zero is a global shutter.
    pub line_time: f32,
    /// Exposure time of each row (s); zero exposes every row at one instant.
    pub exposure: f32,
    /// Exposure samples averaged into the colour channels when `exposure > 0`.
    pub samples: u32,
}

impl CameraShutter {
    pub const GLOBAL: Self = Self {
        line_time: 0.0,
        exposure: 0.0,
        samples: 1,
    };

    /// Largest exposure sample count.
    pub const MAX_SAMPLES: u32 = 1024;

    /// Rows expose at times other than the frame pose.
    pub fn is_moving(&self) -> bool {
        self.line_time > 0.0 || self.exposure > 0.0
    }

    /// Exposure samples blur the colour channels.
    pub fn blurs(&self) -> bool {
        self.exposure > 0.0 && self.samples > 1
    }

    pub fn validate(&self) -> Result<()> {
        let times = [self.line_time, self.exposure];
        if times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || !(1..=Self::MAX_SAMPLES).contains(&self.samples)
        {
            return Err(Error::Solver(format!(
                "camera shutter: line time and exposure must be finite and non-negative, \
                 samples in 1..={}",
                Self::MAX_SAMPLES
            )));
        }
        Ok(())
    }

    /// Time of `sample` out of `samples` after the start of a row's exposure (s): the middle
    /// of stratum `(sample + samples / 2) % samples`, so sample 0 is the central one.
    pub fn sample_time(&self, sample: u32, samples: u32) -> f32 {
        let samples = samples.max(1);
        let stratum = (sample + samples / 2) % samples;
        self.exposure * (stratum as f32 + 0.5) / samples as f32
    }

    /// Time row `row` of `sample` out of `samples` exposes, after the frame pose (s).
    pub fn time(&self, row: u32, sample: u32, samples: u32) -> f32 {
        self.sample_time(sample, samples) + row as f32 * self.line_time
    }
}

impl Default for CameraShutter {
    fn default() -> Self {
        Self::GLOBAL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shutter_samples_stratify_the_exposure_from_the_centre() {
        let shutter = CameraShutter {
            line_time: 1e-3,
            exposure: 0.04,
            samples: 5,
        };
        assert!(shutter.validate().is_ok() && shutter.is_moving() && shutter.blurs());
        let times: Vec<f32> = (0..5).map(|s| shutter.sample_time(s, 5)).collect();
        assert_eq!(times[0], 0.04 * 2.5 / 5.0);
        let mut sorted = times.clone();
        sorted.sort_by(f32::total_cmp);
        for (k, t) in sorted.iter().enumerate() {
            assert!((t - 0.04 * (k as f32 + 0.5) / 5.0).abs() < 1e-9);
        }
        assert_eq!(shutter.time(10, 0, 5), times[0] + 10.0 * 1e-3);
        assert_eq!(CameraShutter::GLOBAL.time(7, 0, 1), 0.0);
        assert!(!CameraShutter::GLOBAL.is_moving() && !CameraShutter::GLOBAL.blurs());
        for bad in [
            CameraShutter {
                samples: 0,
                ..shutter
            },
            CameraShutter {
                samples: CameraShutter::MAX_SAMPLES + 1,
                ..shutter
            },
            CameraShutter {
                line_time: -1e-3,
                ..shutter
            },
            CameraShutter {
                exposure: f32::NAN,
                ..shutter
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }
}
