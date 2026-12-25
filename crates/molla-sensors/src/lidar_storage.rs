//! Retained batched-LiDAR arrays and their budgets.

use crate::{LidarScanRange, RayStorageUsage, RaycasterLimits};
use molla_core::{Error, Result};
use molla_kernels::LidarScanDescriptor;

/// Combined retained host/device arrays, with an independent shared-ray sub-budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LidarBatchLimits {
    pub ray_limits: RaycasterLimits,
    pub max_storage_bytes: u64,
    /// Beam-table rows over all scans of one batch.
    pub max_beams: u32,
}

impl Default for LidarBatchLimits {
    fn default() -> Self {
        Self {
            ray_limits: RaycasterLimits::default(),
            max_storage_bytes: 1 << 30,
            max_beams: 4096,
        }
    }
}

/// Host bytes per ray of capacity: intensity and time (f64), first/last/strongest/count/flags
/// (4 B).
const HOST_PER_RAY: u64 = 2 * 8 + 5 * 4;
/// Device bytes per ray of capacity: seven 4-byte channels.
const DEVICE_PER_RAY: u64 = 7 * 4;
/// Fallback color buffer bound when a model has no device colors.
const EMPTY_COLORS: u64 = 16;

/// Ray arrays, per-pulse return arrays, reserved scan descriptors/ranges and beam tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LidarBatchStorage {
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub total_bytes: u64,
    pub descriptor_device_bytes: u64,
    pub beam_device_bytes: u64,
}

impl LidarBatchStorage {
    /// Estimate fixed capacity, independent of active scans or sub-rays per pulse.
    pub fn for_capacity(max_scans: usize, max_rays: u32, max_beams: u32) -> Result<Self> {
        if max_scans == 0
            || max_scans > 1024
            || max_rays == 0
            || max_rays > i32::MAX as u32
            || max_beams == 0
            || max_beams > 1 << 20
        {
            return Err(Error::Solver(
                "lidar batch: invalid scan/ray/beam capacity".into(),
            ));
        }
        let rays = RayStorageUsage::for_capacity(max_rays)?;
        let descriptor_device_bytes = max_scans as u64 * size_of::<LidarScanDescriptor>() as u64;
        let beam_device_bytes = u64::from(max_beams) * 8;
        let host_bytes = rays.host_bytes
            + u64::from(max_rays) * HOST_PER_RAY
            + beam_device_bytes
            + max_scans as u64
                * (size_of::<LidarScanDescriptor>() + size_of::<LidarScanRange>()) as u64;
        let device_bytes = rays.device_bytes
            + u64::from(max_rays) * DEVICE_PER_RAY
            + descriptor_device_bytes
            + beam_device_bytes
            + EMPTY_COLORS;
        Ok(Self {
            host_bytes,
            device_bytes,
            total_bytes: host_bytes + device_bytes,
            descriptor_device_bytes,
            beam_device_bytes,
        })
    }
}

impl LidarBatchLimits {
    pub(crate) fn check(
        self,
        max_scans: usize,
        max_rays: u32,
        device: &wgpu::Limits,
    ) -> Result<LidarBatchStorage> {
        let storage = LidarBatchStorage::for_capacity(max_scans, max_rays, self.max_beams)?;
        crate::raycast::checked_storage(max_rays, self.ray_limits, device)?;
        if [storage.descriptor_device_bytes, storage.beam_device_bytes]
            .into_iter()
            .any(|bytes| {
                bytes > device.max_buffer_size || bytes > device.max_storage_buffer_binding_size
            })
        {
            return Err(Error::Solver(
                "lidar batch: descriptors exceed GPU capacity".into(),
            ));
        }
        if storage.total_bytes > self.max_storage_bytes {
            return Err(Error::Solver(format!(
                "lidar batch: arrays require {} bytes, budget is {}",
                storage.total_bytes, self.max_storage_bytes
            )));
        }
        Ok(storage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lidar_storage_counts_return_arrays_and_reserved_scan_capacity() {
        for (scans, rays, beams) in [(1, 1, 1), (3, 65, 16), (1024, 100_000, 4096)] {
            let storage = LidarBatchStorage::for_capacity(scans, rays, beams).unwrap();
            let shared = RayStorageUsage::for_capacity(rays).unwrap();
            assert_eq!(size_of::<LidarScanDescriptor>(), 208);
            assert_eq!(
                storage.host_bytes,
                shared.host_bytes
                    + u64::from(rays) * 36
                    + u64::from(beams) * 8
                    + scans as u64 * (208 + size_of::<LidarScanRange>() as u64)
            );
            assert_eq!(
                storage.device_bytes,
                shared.device_bytes
                    + u64::from(rays) * 28
                    + scans as u64 * 208
                    + u64::from(beams) * 8
                    + 16
            );
            assert_eq!(
                storage.total_bytes,
                storage.host_bytes + storage.device_bytes
            );
        }
        for (scans, rays, beams) in [
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
            (1025, 1, 1),
            (usize::MAX, 1, 1),
            (1, u32::MAX, 1),
        ] {
            assert!(LidarBatchStorage::for_capacity(scans, rays, beams).is_err());
        }
        assert!(LidarBatchStorage::for_capacity(1024, i32::MAX as u32, 4096).is_ok());
    }

    #[test]
    fn lidar_combined_budget_rejects_when_ray_subbudget_alone_fits() {
        let device = wgpu::Limits::default();
        let storage = LidarBatchStorage::for_capacity(1024, 1, 4096).unwrap();
        let exact = LidarBatchLimits {
            max_storage_bytes: storage.total_bytes,
            ..Default::default()
        };
        assert_eq!(exact.check(1024, 1, &device).unwrap(), storage);
        assert!(
            LidarBatchLimits {
                max_storage_bytes: storage.total_bytes - 1,
                ..exact
            }
            .check(1024, 1, &device)
            .is_err()
        );
        assert!(
            LidarBatchLimits {
                ray_limits: RaycasterLimits {
                    max_ray_storage_bytes: 0
                },
                ..exact
            }
            .check(1024, 1, &device)
            .is_err()
        );
        for device in [
            wgpu::Limits {
                max_buffer_size: storage.descriptor_device_bytes - 1,
                ..device.clone()
            },
            wgpu::Limits {
                max_storage_buffer_binding_size: storage.descriptor_device_bytes - 1,
                ..device.clone()
            },
            wgpu::Limits {
                max_compute_workgroups_per_dimension: 0,
                ..device.clone()
            },
        ] {
            assert!(exact.check(1024, 1, &device).is_err());
        }
        let ray_bytes = RayStorageUsage::for_capacity(1).unwrap().total_bytes;
        assert!(
            LidarBatchLimits {
                max_storage_bytes: ray_bytes,
                ..exact
            }
            .check(1, 1, &device)
            .is_err()
        );
        assert!(
            LidarBatchLimits::default()
                .check(1024, i32::MAX as u32, &device)
                .is_err()
        );
    }
}
