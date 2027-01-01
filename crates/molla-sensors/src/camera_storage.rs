//! Fixed camera array budgets, including shared ray storage and reserved aperture scratch.

use crate::{RayStorageUsage, RaycasterLimits};
use molla_core::{Error, Result};
use molla_math::{Real, Transform, Vec3};
use molla_storage::BufferElement;

/// Combined host/device array payload; excludes scene, bindings, driver staging and output pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledCameraLimits {
    pub ray_limits: RaycasterLimits,
    pub max_storage_bytes: u64,
}

impl Default for TiledCameraLimits {
    fn default() -> Self {
        Self {
            ray_limits: RaycasterLimits::default(),
            max_storage_bytes: 1 << 30,
        }
    }
}

/// Fixed host/device arrays, with lazy aperture sums and their uniform reserved in the estimate.
/// Shadow rays and owned motion outputs are counted apart: they are allocated, and checked
/// against the budget together with `total_bytes`, only once a light casts shadows or a raw
/// dispatch renders motion or body ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CameraStorageUsage {
    pub pixels: u32,
    pub cameras: u32,
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub aperture_device_bytes: u64,
    pub total_bytes: u64,
    /// Second ray set and hidden-light mask of the shadow pass.
    pub shadow_host_bytes: u64,
    pub shadow_device_bytes: u64,
    /// Motion vectors and body ids written by the raw dispatch path.
    pub motion_host_bytes: u64,
    pub motion_device_bytes: u64,
}

impl CameraStorageUsage {
    /// Estimate the six fixed channels, independent of the active channel mask or aperture settings.
    pub fn for_dimensions(width: u32, height: u32, cameras: usize) -> Result<Self> {
        let cameras = u32::try_from(cameras)
            .map_err(|_| Error::Solver("camera: camera count exceeds u32".into()))?;
        let pixels = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(cameras))
            .filter(|&n| n != 0)
            .ok_or_else(|| Error::Solver("camera: pixel count is zero or exceeds u32".into()))?;
        let rays = RayStorageUsage::for_capacity(pixels)?;
        let vec3_gpu = size_of::<<Vec3 as BufferElement>::Gpu>();
        let host_stride = size_of::<Real>() + 2 * size_of::<Vec3>() + 3 * size_of::<u32>();
        let device_stride =
            size_of::<<Real as BufferElement>::Gpu>() + 2 * vec3_gpu + 3 * size_of::<u32>();
        let pose_gpu = size_of::<<Transform as BufferElement>::Gpu>();
        let aperture_device_bytes = u64::from(pixels) * 16 + 16;
        let host_bytes = rays.host_bytes
            + u64::from(pixels) * host_stride as u64
            + u64::from(cameras) * (size_of::<Transform>() + pose_gpu + size_of::<i32>()) as u64
            + u64::from(cameras) * 2 * (size_of::<Vec3>() + vec3_gpu) as u64
            + (size_of::<Vec3>() + size_of::<u32>()) as u64;
        let device_bytes = rays.device_bytes
            + u64::from(pixels) * device_stride as u64
            + u64::from(cameras) * (pose_gpu + 2 * vec3_gpu) as u64
            + (vec3_gpu + size_of::<u32>()) as u64
            + aperture_device_bytes;
        let mask = u64::from(pixels) * size_of::<u32>() as u64;
        let motion = crate::camera_motion::MotionOutputs::bytes(u64::from(pixels));
        Ok(Self {
            pixels,
            cameras,
            host_bytes,
            device_bytes,
            aperture_device_bytes,
            total_bytes: host_bytes + device_bytes,
            shadow_host_bytes: rays.host_bytes + mask,
            shadow_device_bytes: rays.device_bytes + mask,
            motion_host_bytes: motion.0,
            motion_device_bytes: motion.1,
        })
    }

    /// Everything a camera holds once its shadow pass exists.
    pub fn with_shadows_bytes(&self) -> u64 {
        self.lazy_total_bytes(true, false)
    }

    /// Everything a camera holds with or without its shadow pass and owned motion outputs.
    pub fn lazy_total_bytes(&self, shadows: bool, motion: bool) -> u64 {
        let shadow = self.shadow_host_bytes + self.shadow_device_bytes;
        let owned = self.motion_host_bytes + self.motion_device_bytes;
        self.total_bytes + u64::from(shadows) * shadow + u64::from(motion) * owned
    }
}

impl TiledCameraLimits {
    pub(crate) fn check(
        self,
        width: u32,
        height: u32,
        cameras: usize,
        device: &wgpu::Limits,
    ) -> Result<CameraStorageUsage> {
        crate::tiled_camera::checked_pixel_count(width, height, cameras, device)?;
        let usage = CameraStorageUsage::for_dimensions(width, height, cameras)?;
        crate::raycast::checked_storage(usage.pixels, self.ray_limits, device)?;
        if usage.total_bytes > self.max_storage_bytes {
            return Err(Error::Solver(format!(
                "camera: array storage requires {} bytes, budget is {}",
                usage.total_bytes, self.max_storage_bytes
            )));
        }
        Ok(usage)
    }

    /// Reject a shadow pass or owned motion outputs that would take the camera over its
    /// storage budget.
    pub(crate) fn check_lazy(
        self,
        usage: &CameraStorageUsage,
        shadows: bool,
        motion: bool,
    ) -> Result<()> {
        let bytes = usage.lazy_total_bytes(shadows, motion);
        if bytes > self.max_storage_bytes {
            return Err(Error::Solver(format!(
                "camera: shadow rays and motion outputs need {bytes} bytes in all, budget is {}",
                self.max_storage_bytes
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_storage_counts_pixels_poses_velocities_rays_and_reserved_optics() {
        for (w, h, c) in [(1, 1, 1), (640, 480, 4), (4096, 4096, 1)] {
            let usage = CameraStorageUsage::for_dimensions(w, h, c).unwrap();
            let p = u64::from(w) * u64::from(h) * c as u64;
            let ray = RayStorageUsage::for_capacity(p as u32).unwrap();
            assert_eq!(
                usage.host_bytes,
                ray.host_bytes
                    + p * (size_of::<Real>() + 2 * size_of::<Vec3>() + 12) as u64
                    + c as u64 * (size_of::<Transform>() + 32 + 4) as u64
                    + c as u64 * 2 * (size_of::<Vec3>() + 16) as u64
                    + (size_of::<Vec3>() + 4) as u64
            );
            assert_eq!(
                usage.device_bytes,
                ray.device_bytes + 64 * p + 64 * c as u64 + 36
            );
            assert_eq!(usage.total_bytes, usage.host_bytes + usage.device_bytes);
            assert_eq!(usage.aperture_device_bytes, 16 * p + 16);
            assert_eq!(usage.shadow_host_bytes, ray.host_bytes + 4 * p);
            assert_eq!(usage.shadow_device_bytes, ray.device_bytes + 4 * p);
            assert_eq!(
                usage.with_shadows_bytes(),
                usage.total_bytes + ray.total_bytes + 8 * p
            );
        }
        for (w, h, c) in [
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
            (u32::MAX, 2, 1),
            (1, 1, usize::MAX),
        ] {
            assert!(CameraStorageUsage::for_dimensions(w, h, c).is_err());
        }
    }

    #[test]
    fn camera_array_limit_and_device_limits_precede_allocation() {
        let device = wgpu::Limits::default();
        let usage = CameraStorageUsage::for_dimensions(64, 32, 2).unwrap();
        let exact = TiledCameraLimits {
            max_storage_bytes: usage.total_bytes,
            ..Default::default()
        };
        assert_eq!(exact.check(64, 32, 2, &device).unwrap(), usage);
        assert!(
            TiledCameraLimits {
                max_storage_bytes: usage.total_bytes - 1,
                ..exact
            }
            .check(64, 32, 2, &device)
            .is_err()
        );
        assert!(
            TiledCameraLimits {
                ray_limits: RaycasterLimits {
                    max_ray_storage_bytes: 0
                },
                ..exact
            }
            .check(64, 32, 2, &device)
            .is_err()
        );
        assert!(
            exact
                .check(
                    64,
                    32,
                    2,
                    &wgpu::Limits {
                        max_buffer_size: 32,
                        ..device.clone()
                    }
                )
                .is_err()
        );
        assert!(
            exact
                .check(
                    64,
                    32,
                    2,
                    &wgpu::Limits {
                        max_compute_workgroups_per_dimension: 1,
                        ..device
                    }
                )
                .is_err()
        );
        assert!(
            TiledCameraLimits::default()
                .check(1280, 720, 4, &wgpu::Limits::default())
                .is_err()
        );
        assert!(CameraStorageUsage::for_dimensions(u32::MAX, 1, 1).is_ok());
    }
}
