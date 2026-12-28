//! GPU LiDAR: a fixed-capacity batch of scans generated, cast and reduced on the device, and
//! the one-scan [`Lidar`] that reads a batch back.

use super::{LidarPattern, LidarScan, ReturnFlags};
use crate::{LidarBatchLimits, LidarBatchStorage};
use crate::{
    RayDeviceHits, RayHit, Raycaster, RaycasterLimits,
    device_results::{
        EncodedSensorFrame, SensorChannelSpec, SensorCommandBatch, SensorFramePool,
        SensorFramePoolConfig,
    },
    dispatch::BindingsCache,
    readback::{DeviceBuffer, ReadbackConfig, ReadbackRing, ReadbackStamp, ReadbackStats},
};
use crate::{SceneStamp, SensorScene};
use molla_compute::Engine;
use molla_core::{BodyId, Error, Result};
use molla_kernels::{LidarScanBindings, LidarScanDescriptor, LidarScanKernel};
use molla_math::{Real, Vec3};
use molla_sim::{Model, State};
use molla_storage::BufferUsage;
use std::{sync::Arc, time::Duration};

/// Output channels of a batch, in channel order.
pub const LIDAR_CHANNELS: usize = 13;

/// Output channel bound to each kernel output slot (origin, direction, distance, shape, point,
/// normal, intensity, first, last, count, time, strongest, flags).
const KERNEL_CHANNELS: [usize; LIDAR_CHANNELS] = [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9, 11, 12];

/// Color count flag: the bound buffer holds scene appearance entries.
const APPEARANCE: u32 = 1 << 31;

/// Contiguous flattened scan ranges, in caller order; sub-rays are pulse-major.
#[derive(Debug, Clone)]
pub struct LidarScanRange {
    pub scan: LidarScan,
    pub ray_offset: u32,
    pub ray_count: u32,
    pub pulse_offset: u32,
    pub pulse_count: u32,
    pub subray_count: u32,
}

/// First/last/strongest hold global ray indices, or -1 for an all-miss pulse.
/// Invalid owned-scene poses keep -2 ray distance/shape and -2 selections, with zero hit count.
/// Tied nearest selects the first sub-ray; tied farthest the last; tied strongest the first.
/// Submit consumers or enqueue snapshots before dispatching another batch.
pub struct LidarDeviceBatch<'a> {
    pub hits: RayDeviceHits<'a>,
    pub pulse_count: usize,
    pub intensity: &'a DeviceBuffer<Real>,
    pub first_ray: &'a DeviceBuffer<i32>,
    pub last_ray: &'a DeviceBuffer<i32>,
    pub hit_count: &'a DeviceBuffer<u32>,
    pub time: &'a DeviceBuffer<Real>,
    pub strongest_ray: &'a DeviceBuffer<i32>,
    /// [`ReturnFlags`] bits of every pulse.
    pub flags: &'a DeviceBuffer<u32>,
    pub scans: &'a [LidarScanRange],
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LidarBatchStats {
    pub batches: u64,
    pub encoded_batches: u64,
    pub submissions: u64,
    pub descriptor_upload_bytes: u64,
    pub binding_preparations: u64,
}

/// Channels: origin, direction, distance, shape, point, normal (rays); first, last, hit count,
/// firing time (pulses); intensity (rays); strongest, [`ReturnFlags`] bits (pulses).
pub struct EncodedLidarBatch {
    pub frame: EncodedSensorFrame,
    pub ray_count: usize,
    pub pulse_count: usize,
    pub scans: Vec<LidarScanRange>,
    pub scene_stamp: SceneStamp,
}

/// Fixed-capacity multi-scan pipeline; at most 1024 scans and 1024 sub-rays per pulse.
/// Echoes are selected among divergent sub-rays (nearest, farthest, strongest).
pub struct LidarBatch {
    device: Arc<wgpu::Device>,
    raycaster: Raycaster,
    kernel: LidarScanKernel,
    bindings: BindingsCache<LidarScanBindings>,
    descriptors: wgpu::Buffer,
    beams: wgpu::Buffer,
    empty_colors: wgpu::Buffer,
    host_descriptors: Vec<LidarScanDescriptor>,
    host_beams: Vec<[f32; 2]>,
    ranges: Vec<LidarScanRange>,
    intensity: DeviceBuffer<Real>,
    first: DeviceBuffer<i32>,
    last: DeviceBuffer<i32>,
    count: DeviceBuffer<u32>,
    time: DeviceBuffer<Real>,
    strongest: DeviceBuffer<i32>,
    flags: DeviceBuffer<u32>,
    max_scans: usize,
    max_rays: u32,
    max_beams: u32,
    storage_usage: LidarBatchStorage,
    stats: LidarBatchStats,
}

impl LidarBatch {
    pub fn new(engine: &Engine, max_scans: usize, max_rays: u32) -> Result<Self> {
        Self::new_with_limits(engine, max_scans, max_rays, LidarBatchLimits::default())
    }

    /// Override the shared-ray sub-budget while retaining the default combined array cap.
    pub fn new_with_ray_limits(
        engine: &Engine,
        max_scans: usize,
        max_rays: u32,
        limits: RaycasterLimits,
    ) -> Result<Self> {
        Self::new_with_limits(
            engine,
            max_scans,
            max_rays,
            LidarBatchLimits {
                ray_limits: limits,
                ..Default::default()
            },
        )
    }

    /// Construct with combined fixed-array and shared-ray budgets, checked before allocation.
    pub fn new_with_limits(
        engine: &Engine,
        max_scans: usize,
        max_rays: u32,
        limits: LidarBatchLimits,
    ) -> Result<Self> {
        engine.check_device()?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("lidar batch requires GPU".into()))?
            .clone();
        let storage_usage = limits.check(max_scans, max_rays, &device.limits())?;
        let raycaster = Raycaster::new_with_limits(engine, max_rays, limits.ray_limits)?;
        let n = max_rays as usize;
        let filled = |value: i32| {
            DeviceBuffer::from_host(
                engine,
                crate::host_arrays::filled(n, value)?,
                BufferUsage::StorageReadWrite,
            )
        };
        let real = || {
            DeviceBuffer::from_host(
                engine,
                crate::host_arrays::filled(n, 0.0 as Real)?,
                BufferUsage::StorageReadWrite,
            )
        };
        let buffer = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            raycaster,
            kernel: LidarScanKernel::new(&device),
            bindings: BindingsCache::with_capacity(128),
            descriptors: buffer(
                "molla::lidar descriptors",
                storage_usage.descriptor_device_bytes,
            ),
            beams: buffer("molla::lidar beams", storage_usage.beam_device_bytes),
            empty_colors: buffer("molla::lidar colors", 16),
            host_descriptors: crate::host_arrays::reserved(max_scans)?,
            host_beams: crate::host_arrays::reserved(limits.max_beams as usize)?,
            ranges: crate::host_arrays::reserved(max_scans)?,
            intensity: real()?,
            first: filled(-1)?,
            last: filled(-1)?,
            count: DeviceBuffer::from_host(
                engine,
                crate::host_arrays::filled(n, 0u32)?,
                BufferUsage::StorageReadWrite,
            )?,
            time: real()?,
            strongest: filled(-1)?,
            flags: DeviceBuffer::from_host(
                engine,
                crate::host_arrays::filled(n, 0u32)?,
                BufferUsage::StorageReadWrite,
            )?,
            device,
            max_scans,
            max_rays,
            max_beams: limits.max_beams,
            storage_usage,
            stats: LidarBatchStats::default(),
        })
    }

    /// Retained array payload, excluding scenes, bindings, output leases and readback.
    pub fn storage_usage(&self) -> LidarBatchStorage {
        self.storage_usage
    }

    pub fn max_rays(&self) -> u32 {
        self.max_rays
    }

    fn output_specs(&self) -> [SensorChannelSpec; LIDAR_CHANNELS] {
        let n = self.max_rays as usize;
        [
            SensorChannelSpec::of::<Vec3>(n),
            SensorChannelSpec::of::<Vec3>(n),
            SensorChannelSpec::of::<Real>(n),
            SensorChannelSpec::of::<i32>(n),
            SensorChannelSpec::of::<Vec3>(n),
            SensorChannelSpec::of::<Vec3>(n),
            SensorChannelSpec::of::<i32>(n),
            SensorChannelSpec::of::<i32>(n),
            SensorChannelSpec::of::<u32>(n),
            SensorChannelSpec::of::<Real>(n),
            SensorChannelSpec::of::<Real>(n),
            SensorChannelSpec::of::<i32>(n),
            SensorChannelSpec::of::<u32>(n),
        ]
    }

    pub fn output_pool(
        &self,
        engine: &Engine,
        config: SensorFramePoolConfig,
    ) -> Result<SensorFramePool> {
        engine.check_device()?;
        self.first.check_device()?;
        if !Arc::ptr_eq(engine.device().expect("checked engine"), &self.device) {
            return Err(Error::Gpu("lidar batch: foreign engine".into()));
        }
        SensorFramePool::new(engine, config, &self.output_specs())
    }

    /// Generate, query and select directly into leased outputs in one command batch.
    /// The sensor, scene and state remain borrowed until submission or cancellation.
    ///
    /// ```compile_fail
    /// use molla_compute::Engine;
    /// use molla_sim::State;
    /// use molla_sensors::{LidarBatch, SensorCommandBatch, SensorFramePool, SensorScene};
    /// fn reuse(engine: &Engine, sensor: &mut LidarBatch, scene: &SensorScene, state: &State, pool: &mut SensorFramePool) {
    ///     let mut batch = SensorCommandBatch::new(engine).unwrap();
    ///     sensor.encode_scene(&mut batch, engine, scene, state, &[], pool, Default::default()).unwrap();
    ///     sensor.clear_mesh_cache();
    ///     batch.submit().unwrap();
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use molla_compute::Engine;
    /// use molla_sim::State;
    /// use molla_sensors::{LidarBatch, SensorCommandBatch, SensorFramePool, SensorScene};
    /// fn mutate(engine: &Engine, sensor: &mut LidarBatch, scene: &SensorScene, state: &mut State, pool: &mut SensorFramePool) {
    ///     let mut batch = SensorCommandBatch::new(engine).unwrap();
    ///     sensor.encode_scene(&mut batch, engine, scene, state, &[], pool, Default::default()).unwrap();
    ///     state.body_q.host_mut().unwrap()[0] = molla_math::Transform::IDENTITY;
    ///     batch.submit().unwrap();
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use molla_compute::Engine;
    /// use molla_sim::{Model, State};
    /// use molla_sensors::{LidarBatch, SensorCommandBatch, SensorFramePool, SensorScene};
    /// fn replace(engine: &Engine, sensor: &mut LidarBatch, scene: &mut SensorScene, model: &Model, state: &State, pool: &mut SensorFramePool) {
    ///     let mut batch = SensorCommandBatch::new(engine).unwrap();
    ///     sensor.encode_scene(&mut batch, engine, scene, state, &[], pool, Default::default()).unwrap();
    ///     scene.replace_model(engine, model).unwrap();
    ///     batch.submit().unwrap();
    /// }
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn encode_scene<'a>(
        &'a mut self,
        batch: &mut SensorCommandBatch<'a>,
        engine: &Engine,
        scene: &'a SensorScene,
        state: &'a State,
        scans: &[LidarScan],
        pool: &mut SensorFramePool,
        stamp: ReadbackStamp,
    ) -> Result<Option<EncodedLidarBatch>> {
        batch.check_engine(engine)?;
        scene.check_engine(engine)?;
        let device = engine.device().expect("checked engine");
        if !Arc::ptr_eq(device, &self.device) {
            return Err(Error::Gpu("lidar batch: foreign engine".into()));
        }
        if stamp
            .simulation_time
            .is_some_and(|time| !time.is_finite() || time < 0.0)
        {
            return Err(Error::Solver("lidar batch: invalid timestamp".into()));
        }
        let (rays, pulses, max_distance) = self.plan(scans)?;
        if rays != 0 {
            self.raycaster.preflight_rebuild(scene)?;
        }
        if rays != 0 && scene.model.body_count != 0 {
            if state.body_q.len() != scene.model.body_count {
                return Err(Error::Solver(
                    "lidar batch: state/model body counts differ".into(),
                ));
            }
            state.body_q.device_buffer_for(device)?;
        }
        let (colors, color_count) = scene_colors(&self.empty_colors, scene);
        let specs = self.output_specs();
        let ranges = std::array::from_fn::<_, LIDAR_CHANNELS, _>(|i| {
            0..if matches!(i, 0..=5 | 10) {
                rays as usize
            } else {
                pulses as usize
            }
        });
        let frame = batch.encode_output(
            pool,
            &specs,
            &ranges,
            stamp,
            |device, queue, encoder, outputs| {
                if rays == 0 {
                    return Ok(0);
                }
                upload(
                    queue,
                    &self.descriptors,
                    &self.beams,
                    &self.host_descriptors,
                    &self.host_beams,
                );
                let buffers = std::array::from_fn(|i| match i {
                    0 => &self.descriptors,
                    1 => &self.beams,
                    2 => colors,
                    _ => &outputs[KERNEL_CHANNELS[i - 3]],
                });
                let (bindings, prepared) = self.bindings.get_or_prepare(
                    |b| b.matches(buffers),
                    || self.kernel.prepare(device, buffers),
                );
                self.stats.binding_preparations += u64::from(prepared);
                self.kernel.encode_generate(
                    queue,
                    encoder,
                    bindings,
                    scans.len() as u32,
                    rays,
                    pulses,
                    color_count,
                );
                let queries = self.raycaster.encode_owned_scene(
                    engine,
                    encoder,
                    scene,
                    state,
                    outputs,
                    rays,
                    max_distance,
                )?;
                self.kernel.encode_reduce(encoder, bindings, pulses);
                Ok(queries + 2)
            },
        )?;
        let Some(frame) = frame else {
            return Ok(None);
        };
        let bytes = if rays == 0 { 0 } else { self.upload_bytes() };
        self.stats.encoded_batches += 1;
        self.stats.descriptor_upload_bytes += bytes;
        batch.record_input_upload(bytes);
        Ok(Some(EncodedLidarBatch {
            frame,
            ray_count: rays as usize,
            pulse_count: pulses as usize,
            scans: self.ranges.clone(),
            scene_stamp: scene.stamp(),
        }))
    }

    /// Generate, query, clip to each scan's range, and select returns on the GPU.
    /// Only compact scan descriptors and beam tables are uploaded.
    pub fn dispatch(
        &mut self,
        engine: &Engine,
        model: &Model,
        state: &State,
        scans: &[LidarScan],
    ) -> Result<LidarDeviceBatch<'_>> {
        engine.check_device()?;
        self.dispatch_for_model(engine, model, state, scans, None)
    }

    pub fn dispatch_scene(
        &mut self,
        engine: &Engine,
        scene: &SensorScene,
        state: &State,
        scans: &[LidarScan],
    ) -> Result<LidarDeviceBatch<'_>> {
        scene.check_engine(engine)?;
        self.dispatch_for_model(engine, &scene.model, state, scans, Some(scene))
    }

    fn dispatch_for_model(
        &mut self,
        engine: &Engine,
        model: &Model,
        state: &State,
        scans: &[LidarScan],
        scene: Option<&SensorScene>,
    ) -> Result<LidarDeviceBatch<'_>> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("lidar batch requires GPU".into()))?
            .clone();
        if !Arc::ptr_eq(&device, &self.device) {
            return Err(Error::Gpu("lidar batch: foreign engine".into()));
        }
        let (rays, pulses, max_distance) = self.plan(scans)?;
        if rays > 0 {
            if let Some(scene) = scene {
                self.raycaster.preflight_rebuild(scene)?;
            }
            let queue = engine
                .queue()
                .ok_or_else(|| Error::Gpu("lidar batch requires queue".into()))?;
            upload(
                queue,
                &self.descriptors,
                &self.beams,
                &self.host_descriptors,
                &self.host_beams,
            );
            let (colors, color_count) = match scene {
                Some(scene) => scene_colors(&self.empty_colors, scene),
                None => colors(&self.empty_colors, model)?,
            };
            let hits = self.raycaster.device_hits(0);
            let buffers = [
                &self.descriptors,
                &self.beams,
                colors,
                hits.origins.device_buffer()?,
                hits.directions.device_buffer()?,
                hits.distance.device_buffer()?,
                hits.shape.device_buffer()?,
                hits.point.device_buffer()?,
                hits.normal.device_buffer()?,
                self.intensity.device_buffer()?,
                self.first.device_buffer()?,
                self.last.device_buffer()?,
                self.count.device_buffer()?,
                self.time.device_buffer()?,
                self.strongest.device_buffer()?,
                self.flags.device_buffer()?,
            ];
            let (bindings, prepared) = self.bindings.get_or_prepare(
                |b| b.matches(buffers),
                || self.kernel.prepare(&device, buffers),
            );
            self.stats.binding_preparations += u64::from(prepared);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("molla::lidar complete batch"),
            });
            self.kernel.encode_generate(
                queue,
                &mut encoder,
                bindings,
                scans.len() as u32,
                rays,
                pulses,
                color_count,
            );
            self.raycaster.encode_generated(
                engine,
                &mut encoder,
                model,
                state,
                rays as usize,
                max_distance as Real,
                scene,
            )?;
            self.kernel.encode_reduce(&mut encoder, bindings, pulses);
            queue.submit([encoder.finish()]);
            self.stats.submissions += 1;
            self.intensity.mark_device_dirty();
            self.time.mark_device_dirty();
            self.first.mark_device_dirty();
            self.last.mark_device_dirty();
            self.strongest.mark_device_dirty();
            self.flags.mark_device_dirty();
            self.count.mark_device_dirty();
            self.stats.batches += 1;
            self.stats.descriptor_upload_bytes += self.upload_bytes();
        }
        self.raycaster
            .set_scene_stamp(scene.map(SensorScene::stamp));
        Ok(LidarDeviceBatch {
            hits: self.raycaster.device_hits(rays as usize),
            pulse_count: pulses as usize,
            intensity: &self.intensity,
            first_ray: &self.first,
            last_ray: &self.last,
            hit_count: &self.count,
            time: &self.time,
            strongest_ray: &self.strongest,
            flags: &self.flags,
            scans: &self.ranges,
        })
    }

    fn upload_bytes(&self) -> u64 {
        (size_of_val(self.host_descriptors.as_slice()) + size_of_val(self.host_beams.as_slice()))
            as u64
    }

    fn plan(&mut self, scans: &[LidarScan]) -> Result<(u32, u32, f32)> {
        if scans.len() > self.max_scans {
            return Err(Error::Solver("lidar batch: too many scans".into()));
        }
        self.host_descriptors.clear();
        self.host_beams.clear();
        self.ranges.clear();
        let mut rays = 0u32;
        let mut pulses = 0u32;
        let mut max_distance = 0.0f32;
        for scan in scans {
            let (descriptor, range) =
                prepare(scan, rays, pulses, &mut self.host_beams, self.max_beams)?;
            rays = rays
                .checked_add(range.ray_count)
                .filter(|&n| n <= self.max_rays)
                .ok_or_else(|| Error::Solver("lidar batch: rays exceed capacity".into()))?;
            pulses = pulses
                .checked_add(range.pulse_count)
                .ok_or_else(|| Error::Solver("lidar batch: pulse count overflow".into()))?;
            max_distance = max_distance.max(descriptor.origin[3]);
            self.host_descriptors.push(descriptor);
            self.ranges.push(range);
        }
        Ok((rays, pulses, max_distance))
    }

    pub fn stats(&self) -> LidarBatchStats {
        self.stats
    }

    pub fn readback_stats(&self) -> ReadbackStats {
        self.raycaster.readback_stats()
    }

    pub fn query_stats(&self) -> crate::raycast::RayQueryStats {
        self.raycaster.query_stats()
    }

    pub fn scene_rebuild_policy(&self) -> crate::SceneRebuildPolicy {
        self.raycaster.scene_rebuild_policy()
    }

    pub fn set_scene_rebuild_policy(&mut self, policy: crate::SceneRebuildPolicy) -> Result<()> {
        self.raycaster.set_scene_rebuild_policy(policy)
    }

    /// Sensor mask bits shared by every scan of the batch; see [`Raycaster::set_view_mask`].
    pub fn view_mask(&self) -> u32 {
        self.raycaster.view_mask()
    }

    pub fn set_view_mask(&mut self, mask: u32) -> Result<()> {
        self.raycaster.set_view_mask(mask)
    }

    /// Invalidate static mesh snapshots after geometry/model changes.
    pub fn clear_mesh_cache(&mut self) {
        self.raycaster.clear_mesh_cache();
    }
}

/// Shape colors for return intensity, or the fallback buffer when the model has no shapes.
fn colors<'m>(fallback: &'m wgpu::Buffer, model: &'m Model) -> Result<(&'m wgpu::Buffer, u32)> {
    if model.shape_color.len() != model.shape_count {
        return Err(Error::Solver(
            "lidar: shape color count differs from the shape count".into(),
        ));
    }
    Ok((
        model.shape_color.device_buffer_or(fallback)?,
        model.shape_count as u32,
    ))
}

/// Appearance entries per scene shape id, including deformable ids, flagged for the shader.
fn scene_colors<'s>(fallback: &'s wgpu::Buffer, scene: &'s SensorScene) -> (&'s wgpu::Buffer, u32) {
    match scene.colors() {
        (count, buffer) if count != 0 => (buffer, count | APPEARANCE),
        _ => (fallback, 0),
    }
}

fn upload(
    queue: &wgpu::Queue,
    descriptors: &wgpu::Buffer,
    beams: &wgpu::Buffer,
    host_descriptors: &[LidarScanDescriptor],
    host_beams: &[[f32; 2]],
) {
    queue.write_buffer(descriptors, 0, bytemuck::cast_slice(host_descriptors));
    if !host_beams.is_empty() {
        queue.write_buffer(beams, 0, bytemuck::cast_slice(host_beams));
    }
}

fn vector(v: Vec3, w: Real) -> Result<[f32; 4]> {
    let value = [v.x as f32, v.y as f32, v.z as f32, w as f32];
    if value.iter().any(|v| !v.is_finite()) {
        return Err(Error::Solver(
            "lidar batch: metadata exceeds finite f32".into(),
        ));
    }
    Ok(value)
}

fn prepare(
    scan: &LidarScan,
    ray_offset: u32,
    pulse_offset: u32,
    beams: &mut Vec<[f32; 2]>,
    max_beams: u32,
) -> Result<(LidarScanDescriptor, LidarScanRange)> {
    scan.validate()?;
    let mut descriptor = LidarScanDescriptor::default();
    let (min_distance, max_distance) = scan.range();
    let (scan_time, divergence) = match &scan.pattern {
        LidarPattern::Grid(s) => {
            let (f, u, r) = s.local_frame();
            if f.dot(u).abs() > 1e-6 || f.cross(u).length_squared() < 0.99 {
                return Err(Error::Solver(
                    "lidar batch: forward/up do not define an orthonormal frame".into(),
                ));
            }
            let firing = match s.firing {
                super::Firing::Columns => 0,
                super::Firing::Sequential => 1,
                super::Firing::Simultaneous => 2,
            };
            descriptor.grid = [s.n_phi, s.n_theta, 0, firing];
            descriptor.origin = vector(s.origin, max_distance)?;
            descriptor.forward = vector(f, 0.0)?;
            descriptor.up = vector(u, 0.0)?;
            descriptor.right = vector(r, scan.attenuation)?;
            descriptor.angles = [
                s.theta_range.0 as f32,
                s.theta_range.1 as f32,
                s.phi_range.0 as f32,
                s.phi_range.1 as f32,
            ];
            if descriptor.angles.iter().any(|v| !v.is_finite())
                || !(descriptor.angles[1] - descriptor.angles[0]).is_finite()
                || !(descriptor.angles[3] - descriptor.angles[2]).is_finite()
            {
                return Err(Error::Solver(
                    "lidar batch: angular range exceeds finite f32".into(),
                ));
            }
            let offset = beams.len() as u32;
            let rows = s.beams.as_ref().map_or(0, |t| t.len() as u32);
            if let Some(table) = &s.beams {
                if offset as usize + table.len() > max_beams as usize {
                    return Err(Error::Solver(
                        "lidar batch: beam tables exceed capacity".into(),
                    ));
                }
                beams.extend(table.iter().map(|b| [b.zenith as f32, b.azimuth as f32]));
            }
            descriptor.beams = [
                offset,
                rows,
                (s.beam_radius as f32).to_bits(),
                (s.beam_height as f32).to_bits(),
            ];
            (s.scan_time, s.beam_divergence)
        }
        LidarPattern::Aerial(s) => {
            vector(s.footprint_max, 0.0)?;
            descriptor.grid = [1, 1, 1, 1];
            descriptor.origin = vector(
                Vec3::new(s.footprint_min.x, s.footprint_max.y, s.footprint_min.z),
                max_distance,
            )?;
            descriptor.extent = vector(
                Vec3::new(
                    s.footprint_max.x - s.footprint_min.x,
                    s.footprint_max.z - s.footprint_min.z,
                    0.0,
                ),
                0.0,
            )?;
            descriptor.up[3] = s.cone_angle as f32;
            descriptor.right[3] = scan.attenuation as f32;
            (s.scan_time, s.beam_divergence)
        }
    };
    descriptor.forward[3] = divergence as f32;
    descriptor.extent[2] = f32::from_bits(scan.noise.seed);
    descriptor.extent[3] = min_distance as f32;
    descriptor.world = [
        crate::ray_query::world_tag(scan.world) as u32,
        crate::ray_query::exclude_tag(scan.exclude) as u32,
        0,
        0,
    ];
    descriptor.linear = vector(scan.motion.linear, scan_time)?;
    descriptor.angular = vector(scan.motion.angular, scan.noise.std())?;
    let dropout = scan.dropout;
    descriptor.dropout = [
        dropout.threshold(scan.attenuation) as f32,
        dropout.probability.0 as f32,
        dropout.probability.1 as f32,
        f32::from_bits(dropout.seed),
    ];
    if !descriptor.dropout[0].is_finite() {
        return Err(Error::Solver(
            "lidar batch: detection limit exceeds finite f32".into(),
        ));
    }
    let (rays, pulses, subrays) = (scan.ray_count()?, scan.pulse_count()?, scan.subray_count());
    if descriptor.origin[3] <= 0.0 || subrays > 1024 {
        return Err(Error::Solver(
            "lidar batch: range underflows f32 or sub-rays exceed 1024".into(),
        ));
    }
    descriptor.counts = [ray_offset, pulse_offset, pulses, subrays];
    Ok((
        descriptor,
        LidarScanRange {
            scan: scan.clone(),
            ray_offset,
            ray_count: rays,
            pulse_offset,
            pulse_count: pulses,
            subray_count: subrays,
        },
    ))
}

/// One collected scan: per-ray origins, directions, hits and intensity; per-pulse firing
/// time, echo count and echo selections (ray indices within the scan).
#[derive(Debug, Clone)]
pub struct Scan {
    pub scan: LidarScan,
    pub origins: Vec<Vec3>,
    pub directions: Vec<Vec3>,
    pub hits: Vec<RayHit>,
    pub intensity: Vec<Real>,
    pub times: Vec<Real>,
    pub first: Vec<Option<u32>>,
    pub last: Vec<Option<u32>>,
    pub strongest: Vec<Option<u32>>,
    pub echoes: Vec<u32>,
    pub flags: Vec<ReturnFlags>,
}

impl Scan {
    pub fn len(&self) -> usize {
        self.hits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hits.is_empty()
    }

    pub fn pulse_count(&self) -> u32 {
        self.times.len() as u32
    }

    pub fn subray_count(&self) -> u32 {
        self.scan.subray_count()
    }

    /// Pulse index of grid cell `(row, col)`.
    pub fn pulse(&self, row: u32, col: u32) -> u32 {
        match &self.scan.pattern {
            LidarPattern::Grid(s) => row * s.n_phi + col,
            LidarPattern::Aerial(_) => col,
        }
    }

    /// Sub-ray hits of `pulse`.
    pub fn sub_hits(&self, pulse: u32) -> &[RayHit] {
        let k = self.subray_count() as usize;
        &self.hits[pulse as usize * k..(pulse as usize + 1) * k]
    }

    /// Central sub-ray hit of grid cell `(row, col)`.
    pub fn hit_at(&self, row: u32, col: u32) -> &RayHit {
        &self.sub_hits(self.pulse(row, col))[0]
    }

    pub fn first_hit(&self, pulse: u32) -> Option<&RayHit> {
        self.first[pulse as usize].map(|i| &self.hits[i as usize])
    }

    pub fn last_hit(&self, pulse: u32) -> Option<&RayHit> {
        self.last[pulse as usize].map(|i| &self.hits[i as usize])
    }

    pub fn strongest_hit(&self, pulse: u32) -> Option<&RayHit> {
        self.strongest[pulse as usize].map(|i| &self.hits[i as usize])
    }

    /// Origin of `pulse` at its firing time.
    pub fn pulse_origin(&self, pulse: u32) -> Vec3 {
        self.origins[(pulse * self.subray_count()) as usize]
    }

    /// Central direction of `pulse` at its firing time.
    pub fn pulse_direction(&self, pulse: u32) -> Vec3 {
        self.directions[(pulse * self.subray_count()) as usize]
    }

    /// Pulses with at least one return.
    pub fn hit_count(&self) -> usize {
        self.echoes.iter().filter(|&&n| n > 0).count()
    }

    /// Sub-rays with a return.
    pub fn subray_hit_count(&self) -> usize {
        self.hits.iter().filter(|h| h.shape_id.is_some()).count()
    }
}

/// One-scan GPU LiDAR: a [`LidarBatch`] of capacity one, read back after every cast.
pub struct Lidar {
    batch: LidarBatch,
    ring: Option<ReadbackRing>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Lidar>();
    assert_send_sync::<LidarScan>();
    assert_send_sync::<Scan>();
};

impl Lidar {
    /// A sensor for scans of at most `max_rays` rays (pulses times sub-rays).
    pub fn new(engine: &Engine, max_rays: u32) -> Result<Self> {
        Self::new_with_limits(engine, max_rays, LidarBatchLimits::default())
    }

    pub fn new_with_limits(
        engine: &Engine,
        max_rays: u32,
        limits: LidarBatchLimits,
    ) -> Result<Self> {
        Ok(Self {
            batch: LidarBatch::new_with_limits(engine, 1, max_rays.max(1), limits)?,
            ring: None,
        })
    }

    pub fn max_rays(&self) -> u32 {
        self.batch.max_rays
    }

    pub fn batch(&self) -> &LidarBatch {
        &self.batch
    }

    pub fn batch_mut(&mut self) -> &mut LidarBatch {
        &mut self.batch
    }

    /// Cast `scan` against `model` and `state` and wait for the results (up to 30 s).
    pub fn cast(
        &mut self,
        engine: &Engine,
        model: &Model,
        state: &State,
        scan: &LidarScan,
    ) -> Result<Scan> {
        engine.check_device()?;
        self.batch
            .dispatch(engine, model, state, std::slice::from_ref(scan))?;
        self.collect(engine, model, scan)
    }

    /// Cast `scan` against an owned sensor scene.
    pub fn cast_scene(
        &mut self,
        engine: &Engine,
        scene: &SensorScene,
        state: &State,
        scan: &LidarScan,
    ) -> Result<Scan> {
        self.batch
            .dispatch_scene(engine, scene, state, std::slice::from_ref(scan))?;
        self.collect(engine, &scene.model, scan)
    }

    fn collect(&mut self, engine: &Engine, model: &Model, scan: &LidarScan) -> Result<Scan> {
        let rays = scan.ray_count()? as usize;
        let pulses = scan.pulse_count()? as usize;
        if self.ring.is_none() {
            let bytes = u64::from(self.batch.max_rays) * 128;
            self.ring = Some(ReadbackRing::new(
                engine,
                ReadbackConfig {
                    slots: 1,
                    bytes_per_slot: bytes,
                    max_total_bytes: bytes,
                },
            )?);
        }
        let batch = &self.batch;
        let hits = batch.raycaster.device_hits(rays);
        let sources = [
            hits.origins.readback_source(0..rays)?,
            hits.directions.readback_source(0..rays)?,
            hits.distance.readback_source(0..rays)?,
            hits.shape.readback_source(0..rays)?,
            hits.point.readback_source(0..rays)?,
            hits.normal.readback_source(0..rays)?,
            batch.intensity.readback_source(0..rays)?,
            batch.first.readback_source(0..pulses)?,
            batch.last.readback_source(0..pulses)?,
            batch.count.readback_source(0..pulses)?,
            batch.time.readback_source(0..pulses)?,
            batch.strongest.readback_source(0..pulses)?,
            batch.flags.readback_source(0..pulses)?,
        ];
        let ring = self.ring.as_mut().expect("initialized readback");
        let ticket = ring
            .try_enqueue(&sources, ReadbackStamp::default())?
            .ok_or_else(|| Error::Storage("lidar: synchronous readback slot busy".into()))?;
        let frame = match ring.wait(&ticket, Duration::from_secs(30)) {
            Ok(frame) => frame,
            Err(error) => {
                ring.reset();
                return Err(error);
            }
        };
        let shape = frame.channel::<i32>(3)?;
        if shape.contains(&crate::INVALID_SCENE_INDEX) {
            return Err(Error::Solver(
                "lidar: invalid scene pose or unsafe geometry magnitude".into(),
            ));
        }
        let shape_body = model.shape_body.host()?;
        let hits = frame
            .channel_iter::<Real>(2)?
            .zip(shape)
            .zip(frame.channel_iter::<Vec3>(4)?)
            .zip(frame.channel_iter::<Vec3>(5)?)
            .map(|(((t, shape), point), normal)| {
                if shape < 0 {
                    return RayHit {
                        shape_id: None,
                        body_id: BodyId::NONE,
                        t: Real::INFINITY,
                        point: Vec3::ZERO,
                        normal: Vec3::Y,
                    };
                }
                let body = shape_body.get(shape as usize).copied().unwrap_or(-1);
                RayHit {
                    shape_id: Some(shape as u32),
                    body_id: if body >= 0 {
                        BodyId::from_index(body as usize)
                    } else {
                        BodyId::NONE
                    },
                    t,
                    point,
                    normal,
                }
            })
            .collect();
        let selection = |channel: usize| -> Result<Vec<Option<u32>>> {
            Ok(frame
                .channel_iter::<i32>(channel)?
                .map(|i| u32::try_from(i).ok())
                .collect())
        };
        Ok(Scan {
            scan: scan.clone(),
            origins: frame.channel(0)?,
            directions: frame.channel(1)?,
            hits,
            intensity: frame.channel(6)?,
            first: selection(7)?,
            last: selection(8)?,
            echoes: frame.channel(9)?,
            times: frame.channel(10)?,
            strongest: selection(11)?,
            flags: frame.channel_iter::<u32>(12)?.map(ReturnFlags).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lidar::{Beam, ScanMetadata};

    #[test]
    #[ignore = "requires GPU"]
    fn lidar_storage_estimate_matches_allocated_arrays_and_reserved_metadata() {
        let engine = Engine::new_gpu().unwrap();
        let sensor = LidarBatch::new(&engine, 3, 65).unwrap();
        let shared = crate::RayStorageUsage::for_capacity(65).unwrap();
        let payload = [
            crate::sensor_storage::tests::buffer_bytes(&sensor.intensity.buffer),
            crate::sensor_storage::tests::buffer_bytes(&sensor.first.buffer),
            crate::sensor_storage::tests::buffer_bytes(&sensor.last.buffer),
            crate::sensor_storage::tests::buffer_bytes(&sensor.count.buffer),
            crate::sensor_storage::tests::buffer_bytes(&sensor.time.buffer),
            crate::sensor_storage::tests::buffer_bytes(&sensor.strongest.buffer),
            crate::sensor_storage::tests::buffer_bytes(&sensor.flags.buffer),
        ];
        let host = payload.iter().map(|b| b.0).sum::<u64>()
            + (sensor.host_descriptors.capacity() * size_of::<LidarScanDescriptor>()) as u64
            + (sensor.host_beams.capacity() * size_of::<[f32; 2]>()) as u64
            + (sensor.ranges.capacity() * size_of::<LidarScanRange>()) as u64;
        let device = payload.iter().map(|b| b.1).sum::<u64>()
            + sensor.descriptors.size()
            + sensor.beams.size()
            + sensor.empty_colors.size();
        let usage = sensor.storage_usage();
        assert_eq!(usage.host_bytes, shared.host_bytes + host);
        assert_eq!(usage.device_bytes, shared.device_bytes + device);
        assert_eq!(usage.descriptor_device_bytes, sensor.descriptors.size());
        assert_eq!(usage.total_bytes, usage.host_bytes + usage.device_bytes);
    }

    #[test]
    fn descriptors_reject_invalid_gpu_metadata_without_allocation() {
        let mut s = ScanMetadata::new(Vec3::ZERO, 1, 1);
        let check =
            |s: &ScanMetadata| prepare(&LidarScan::grid(0, s.clone()), 0, 0, &mut Vec::new(), 16);
        s.origin.x = f64::MAX;
        assert!(check(&s).is_err());
        s.origin = Vec3::ZERO;
        s.max_distance = 1e-100;
        assert!(check(&s).is_err());
        s.max_distance = 10.0;
        s.subray_count = 1025;
        assert!(check(&s).is_err());
        s.subray_count = 1;
        s.forward = s.up;
        assert!(check(&s).is_err());
        s.forward = Vec3::Z;
        s.theta_range = (-f64::MAX, f64::MAX);
        assert!(check(&s).is_err());
        s.theta_range = (0.0, 1.0);
        assert!(check(&s).is_ok());
    }

    #[test]
    fn beam_tables_pack_after_each_other_within_capacity() {
        let beam = |zenith| Beam {
            zenith,
            azimuth: 0.5,
        };
        let mut s = ScanMetadata::new(Vec3::ZERO, 2, 3);
        s.beams = Some(Arc::from([beam(1.0), beam(1.5)]));
        let mut beams = Vec::new();
        let (a, _) = prepare(&LidarScan::grid(0, s.clone()), 0, 0, &mut beams, 4).unwrap();
        let (b, _) = prepare(&LidarScan::grid(1, s.clone()), 6, 6, &mut beams, 4).unwrap();
        assert_eq!(
            (a.beams[0], a.beams[1], b.beams[0], b.beams[1]),
            (0, 2, 2, 2)
        );
        assert_eq!(beams, vec![[1.0, 0.5], [1.5, 0.5], [1.0, 0.5], [1.5, 0.5]]);
        assert!(prepare(&LidarScan::grid(2, s), 12, 12, &mut beams, 4).is_err());
    }
}
