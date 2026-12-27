//! Multi-channel raytraced **camera sensor** running entirely on the
//! GPU. Mirrors Newton's `SensorTiledCamera`: per-camera pinhole
//! pose + intrinsics in, per-pixel `(depth, color, normal, albedo,
//! shape_index, hdr_color)` channels out, all sized
//! `(camera_count × width × height)`.
//!
//! Per-sample passes in one frame submission:
//! 1. [`CameraRaysKernel`] turns each `(camera, x, y)` triple into a
//!    world-space ray.
//! 2. [`Raycaster`] queries primitives and mesh instances on device.
//! 3. For each light that casts shadows, [`CameraShadowKernel`] aims a ray from every lit
//!    hit at the light, a second [`Raycaster`] traces them through the same scene, and the
//!    hits set the light's bit in a per-pixel mask.
//! 4. [`CameraShadeKernel`] shades hits into selected [`CameraChannels`].
//!
//! Aperture color samples accumulate and resolve on device; geometric channels
//! use the center sample. Owned [`SensorScene`] queries share compiled mesh
//! BVHs and include triangle/heightfield conversion.

use crate::camera_light::{CameraLight, CameraLights, LightKind, SHADOW_BIAS};
use crate::camera_model::{CameraModel, Intrinsics, Lens};
use crate::camera_motion::{MotionOutputs, MotionPass, MotionVector};
use crate::camera_noise::CameraNoise;
use crate::camera_shutter::CameraShutter;
use crate::lidar::ScanMotion;
use crate::{
    CameraStorageUsage, TiledCameraLimits,
    device_results::{
        EncodedSensorFrame, SensorChannelSpec, SensorCommandBatch, SensorFramePool,
        SensorFramePoolConfig,
    },
    dispatch::BindingsCache,
    raycast::{RayQueryStats, Raycaster, RaycasterLimits},
    readback::{ReadbackSource, ReadbackStamp},
    scene::{SceneStamp, SensorScene},
};
use molla_compute::Engine;
use molla_core::{Error, Result};
use molla_kernels::{
    CameraAccumulateBindings, CameraAccumulateKernel, CameraMotionParams, CameraNoiseBindings,
    CameraNoiseKernel, CameraNoiseParams, CameraRaysBindings, CameraRaysKernel, CameraRaysParams,
    CameraShadeBindings, CameraShadeKernel, CameraShadeLight, CameraShadeParams,
    CameraShadowBindings, CameraShadowKernel, CameraShadowParams, MAX_SHADE_LIGHTS,
};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sim::{Model, State};
use molla_storage::{Buffer, BufferElement, BufferUsage};

/// Camera work counters, excluding constructor buffers, command encoders and driver staging.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CameraDispatchStats {
    pub submissions: u64,
    pub encoded_frames: u64,
    pub ray_passes: u64,
    pub trace_passes: u64,
    /// Shadow ray traces: one per shadow-casting light and aperture sample.
    pub shadow_passes: u64,
    pub accumulation_passes: u64,
    pub resolve_passes: u64,
    pub rays_preparations: u64,
    /// Preparations of query-result shading bindings, excluding scene-query bindings.
    pub trace_preparations: u64,
    pub accumulator_preparations: u64,
    pub accumulator_buffer_allocations: u64,
    pub motion_passes: u64,
    pub motion_preparations: u64,
    pub noise_passes: u64,
}

/// Channels: depth, color, normal, albedo, shape ID, HDR color, motion, body ID; disabled
/// channels have empty ranges.
pub struct EncodedCamera {
    pub frame: EncodedSensorFrame,
    pub width: u32,
    pub height: u32,
    pub camera_count: u32,
    pub channels: CameraChannels,
    pub scene_stamp: SceneStamp,
}

const MAX_APERTURE_SAMPLES: u32 = 1024;

#[path = "camera_boxes.rs"]
mod boxes;
pub use boxes::{Box3D, PixelBox, ShapeBoxes};

/// Bitmask of which output channels [`TiledCamera::dispatch`] should
/// write each frame. Channels not in the mask are left untouched in
/// their backing buffers — useful when only depth or only the colour
/// thumbnail matters and you want to skip the per-pixel writes.
///
/// Values mirror the in-shader `CH_*` constants in
/// `shaders/camera_trace.wgsl`. Combine with the bitwise OR of the
/// associated `*_BIT` constants.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CameraChannels(pub u32);

impl CameraChannels {
    pub const COLOR: Self = Self(1 << 0);
    pub const DEPTH: Self = Self(1 << 1);
    pub const NORMAL: Self = Self(1 << 2);
    pub const ALBEDO: Self = Self(1 << 3);
    pub const SHAPE_INDEX: Self = Self(1 << 4);
    /// Linear, unclamped radiance; COLOR is this clamped to `[0, 1]` and packed to RGBA8.
    pub const HDR_COLOR: Self = Self(1 << 5);
    /// Image motion since the camera's previous frame; see [`MotionVector`].
    pub const MOTION: Self = Self(1 << 6);
    /// Body index of the hit shape, [`crate::WORLD_BODY_ID`] for surfaces without a body.
    pub const BODY_INDEX: Self = Self(1 << 7);

    /// All eight channels enabled. Convenient default for the viewer
    /// demo that wants to show every thumbnail.
    pub const ALL: Self = Self(
        Self::COLOR.0
            | Self::DEPTH.0
            | Self::NORMAL.0
            | Self::ALBEDO.0
            | Self::SHAPE_INDEX.0
            | Self::HDR_COLOR.0
            | Self::MOTION.0
            | Self::BODY_INDEX.0,
    );

    /// Empty mask — useful as the initial value before bitwise-OR'ing
    /// the channels you want.
    pub const NONE: Self = Self(0);

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl core::ops::BitOr for CameraChannels {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl core::ops::BitOrAssign for CameraChannels {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// What the depth channel measures of a hit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraDepth {
    /// Distance from the ray origin along the unit pixel ray.
    #[default]
    Distance,
    /// Distance from the camera's image plane along its optical axis (z depth).
    Planar,
}

/// Static configuration for a [`TiledCamera`] batch. All cameras in a
/// batch share the same intrinsics + lighting; only the per-camera
/// pose differs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TiledCameraConfig {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Vertical field of view, in radians.
    pub fov_y_radians: f32,
    /// Channels the dispatcher should fill each frame.
    pub channels: CameraChannels,
    /// Ray distance or planar depth in the depth channel.
    pub depth: CameraDepth,
    /// Ambient irradiance every shaded pixel receives (RGB × albedo).
    pub ambient: Vec3,
    /// Directional, point and spot lights; see [`crate::camera_light::shade`].
    pub lights: CameraLights,
    /// Maximum ray distance (m). Hits past this are reported as miss, and shadow rays
    /// look no further for occluders.
    pub max_distance: f32,
    /// Near plane, informational and not enforced.
    pub near: f32,
    /// H10 — physical optics. Defaults preserve the pinhole renderer
    /// (`lens_diameter == 0`); downstream sim-to-real pipelines can
    /// set these to match a real lens.
    pub optics: PhysicalOptics,
    /// Pixel intrinsics; `None` derives square pixels centred on the image from the
    /// field of view (or from `optics` focal length and sensor width).
    pub intrinsics: Option<Intrinsics>,
    /// Lens distortion of the projection, or [`Lens::Orthographic`] with explicit
    /// intrinsics and no aperture.
    pub lens: Lens,
    /// Sensor mask bits a shape must share to appear in the image or cast a shadow in it;
    /// see [`crate::SensorScene::set_shape_sensor_masks`].
    pub view_mask: u32,
    /// Sensor noise on the colour, HDR colour and depth images; see [`CameraNoise`].
    pub noise: CameraNoise,
    /// Rolling shutter and exposure of moving cameras; see [`TiledCamera::set_camera_motion`].
    pub shutter: CameraShutter,
}

impl TiledCameraConfig {
    /// Projection used for ray generation and by host `project`/`unproject`.
    pub fn camera_model(&self) -> CameraModel {
        let aspect = self.width as f32 / self.height as f32;
        CameraModel {
            width: self.width,
            height: self.height,
            intrinsics: self.intrinsics.unwrap_or_else(|| {
                Intrinsics::from_fov_y(
                    self.width,
                    self.height,
                    Real::from(effective_fov_y(self, aspect)),
                )
            }),
            lens: self.lens,
        }
    }

    /// Kernel ray-generation parameters of the pinhole (centre aperture) sample.
    pub fn rays_params(&self, camera_count: u32) -> CameraRaysParams {
        let model = self.camera_model();
        let k = model.intrinsics;
        let (lens, coefficients) = model.lens.packed();
        CameraRaysParams {
            width: self.width,
            height: self.height,
            camera_count,
            intrinsics: [k.fx as f32, k.fy as f32, k.cx as f32, k.cy as f32],
            lens,
            coefficients,
            near: self.near,
            lens_radius: 0.0,
            focal_distance: self.optics.focal_distance_m,
            aperture_offset: [0.0, 0.0],
            line_time: self.shutter.line_time,
            time: 0.0,
            moving: false,
        }
    }

    /// Samples a dispatch averages into the colour channels: aperture samples with depth of
    /// field, exposure samples with motion blur, the larger count with both, and one sample
    /// without the colour channel.
    pub fn samples(&self) -> u32 {
        if !self.channels.contains(CameraChannels::COLOR) {
            return 1;
        }
        let aperture = if self.optics.lens_diameter_m > 0.0 {
            self.optics.aperture_samples
        } else {
            1
        };
        let exposure = if self.shutter.blurs() {
            self.shutter.samples
        } else {
            1
        };
        aperture.max(exposure).max(1)
    }
}

/// Physical intrinsics and deterministic thin-lens aperture sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalOptics {
    /// Physical focal length (mm). For a 50 mm "normal" lens on a 35
    /// mm full-frame sensor (width 36 mm), HFOV ≈ 39.6°.
    pub focal_length_mm: f32,
    /// Aperture entrance diameter (m). `0.0` (default) → pinhole.
    /// Positive values offset rays on the aperture disc.
    pub lens_diameter_m: f32,
    /// Plane the lens is focused on (m). Objects exactly at this
    /// distance render sharp; nearer/farther objects blur with a nonzero aperture.
    pub focal_distance_m: f32,
    /// Physical sensor width (mm). Combined with `focal_length_mm`
    /// gives HFOV as `2 · atan(sensor_width / (2 · focal_length))`.
    pub sensor_width_mm: f32,
    /// Number of aperture samples averaged per pixel when the DOF
    /// renderer is active. `0`/`1` = center sample; maximum is 1024.
    pub aperture_samples: u32,
}

impl PhysicalOptics {
    /// Compute horizontal field of view (rad) from `focal_length_mm`
    /// and `sensor_width_mm`. Returns `None` when either is `≤ 0`.
    pub fn hfov_radians(&self) -> Option<f32> {
        if self.focal_length_mm > 0.0 && self.sensor_width_mm > 0.0 {
            Some(2.0 * (self.sensor_width_mm / (2.0 * self.focal_length_mm)).atan())
        } else {
            None
        }
    }
}

impl Default for PhysicalOptics {
    fn default() -> Self {
        // Pinhole defaults — the existing TiledCamera ray-gen kernel
        // ignores these because `lens_diameter_m == 0`.
        Self {
            focal_length_mm: 0.0,
            lens_diameter_m: 0.0,
            focal_distance_m: 0.0,
            sensor_width_mm: 0.0,
            aperture_samples: 1,
        }
    }
}

impl Default for TiledCameraConfig {
    fn default() -> Self {
        Self {
            width: 128,
            height: 96,
            fov_y_radians: 60f32.to_radians(),
            channels: CameraChannels::ALL,
            depth: CameraDepth::Distance,
            ambient: Vec3::new(0.15, 0.15, 0.20),
            lights: CameraLights::one(CameraLight::directional(
                Vec3::new(-0.4, -0.8, -0.45).normalize(),
                Vec3::new(0.9, 0.9, 0.85),
            )),
            max_distance: 100.0,
            near: 0.05,
            optics: PhysicalOptics::default(),
            intrinsics: None,
            lens: Lens::Pinhole,
            view_mask: u32::MAX,
            noise: CameraNoise::NONE,
            shutter: CameraShutter::GLOBAL,
        }
    }
}

/// A batch of pinhole or thin-lens cameras with shared intrinsics. Each camera has
/// its own world-space pose (set via [`Self::set_camera_pose`]); a single
/// [`Self::dispatch`] submits all samples for all cameras in one command stream.
///
/// Output buffers are sized `width * height * num_cameras`, indexed
/// row-major within an image, image-major across the batch
/// (`idx = cam * (W*H) + y * W + x`).
pub struct TiledCamera {
    device: std::sync::Arc<wgpu::Device>,
    health: std::sync::Arc<molla_compute::DeviceHealth>,
    config: TiledCameraConfig,
    num_cameras: u32,
    storage_usage: CameraStorageUsage,
    limits: TiledCameraLimits,
    rays_kernel: CameraRaysKernel,
    shade_kernel: CameraShadeKernel,
    raycaster: Raycaster,
    shadow: Option<ShadowPass>,
    motion: Option<MotionPass>,
    noise_kernel: Option<CameraNoiseKernel>,
    noise_bindings: BindingsCache<CameraNoiseBindings>,
    noise_frame: u32,
    rays_bindings: Option<CameraRaysBindings>,
    shade_bindings: BindingsCache<CameraShadeBindings>,
    direct_shade: BindingsCache<CameraShadeBindings>,
    direct_accumulation: BindingsCache<CameraAccumulateBindings>,
    channel_stamps: [Option<SceneStamp>; 8],
    accumulator: Option<CameraAccumulateKernel>,
    dispatch_stats: CameraDispatchStats,

    /// Per-camera world pose. Cheap to push to the device each
    /// dispatch; the pose array is small (`num_cameras` entries).
    poses: Buffer<Transform>,
    pose_upload: Vec<<Transform as BufferElement>::Gpu>,
    /// Linear then angular velocity of each camera, world axes; see [`Self::set_camera_motion`].
    motions: Buffer<Vec3>,
    motion_upload: Vec<<Vec3 as BufferElement>::Gpu>,
    motions_dirty: bool,
    /// Per-camera ray world, -1 for every world.
    worlds: Vec<i32>,
    empty_color: Buffer<Vec3>,
    empty_mask: Buffer<u32>,

    /// Output channel buffers. Always allocated regardless of the
    /// `channels` mask so callers can flip the mask between frames
    /// without reallocating.
    pub depth: Buffer<Real>,
    pub color: Buffer<u32>,
    pub normal: Buffer<Vec3>,
    pub albedo: Buffer<u32>,
    pub shape_index: Buffer<u32>,
    pub hdr_color: Buffer<Vec3>,
}

/// Shadow rays of every pixel toward one light at a time, allocated with the first light
/// that casts shadows: a second ray set, its kernel and the per-pixel hidden-light mask.
struct ShadowPass {
    raycaster: Raycaster,
    kernel: CameraShadowKernel,
    mask: Buffer<u32>,
    bindings: BindingsCache<CameraShadowBindings>,
}

impl ShadowPass {
    fn new(
        engine: &Engine,
        pixels: usize,
        limits: RaycasterLimits,
        primary: &Raycaster,
    ) -> Result<Self> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("camera: no GPU device".into()))?;
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("camera: no GPU queue".into()))?;
        let mut raycaster = Raycaster::new_with_limits(engine, pixels as u32, limits)?;
        raycaster.set_scene_rebuild_policy(primary.scene_rebuild_policy())?;
        raycaster.set_view_mask(primary.view_mask())?;
        let mut mask = Buffer::from_vec(
            crate::host_arrays::filled(pixels, 0_u32)?,
            BufferUsage::StorageReadWrite,
        );
        mask.ensure_device(device)?;
        mask.upload(queue)?;
        Ok(Self {
            raycaster,
            kernel: CameraShadowKernel::new(device),
            mask,
            bindings: BindingsCache::new(),
        })
    }

    /// Trace each shadow-casting light from the primary hits and record which it hides.
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        engine: &Engine,
        encoder: &mut wgpu::CommandEncoder,
        primary: &Raycaster,
        model: &Model,
        state: &State,
        pixels: usize,
        max_distance: f32,
        scene: Option<&SensorScene>,
        lights: &CameraLights,
    ) -> Result<(u64, u64)> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("camera: no GPU device".into()))?;
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("camera: no GPU queue".into()))?;
        let hits = primary.device_hits(pixels);
        let own = self.raycaster.device_hits(pixels);
        let buffers = [
            hits.distance.device_buffer()?,
            hits.shape.device_buffer()?,
            hits.point.device_buffer()?,
            hits.normal.device_buffer()?,
            hits.origins.device_buffer()?,
            own.origins.device_buffer()?,
            own.directions.device_buffer()?,
            own.distance.device_buffer()?,
            own.shape.device_buffer()?,
            self.mask.device_buffer_current()?,
        ];
        let (bindings, _) = self.bindings.try_get_or_prepare(
            |b| b.matches(buffers),
            || self.kernel.prepare(device, buffers),
        )?;
        let (mut dispatches, mut passes) = (0, 0);
        for (k, light) in lights.iter().enumerate().filter(|(_, l)| l.cast_shadows) {
            let params = CameraShadowParams {
                count: pixels as u32,
                bit: k as u32,
                first: passes == 0,
                max_distance,
                bias: SHADOW_BIAS as f32,
                light: pack_light(light),
            };
            self.kernel
                .encode_rays(queue, encoder, bindings, k as u32, params)?;
            dispatches += 2 + self.raycaster.encode_follow_up(
                engine,
                encoder,
                model,
                state,
                pixels,
                Real::from(max_distance),
                scene,
            )?;
            self.kernel
                .encode_mask(encoder, bindings, k as u32, pixels as u32);
            passes += 1;
        }
        Ok((dispatches, passes))
    }
}

/// Kernel layout of one light.
fn pack_light(light: &CameraLight) -> CameraShadeLight {
    let f = |v: Vec3, w: f32| [v.x as f32, v.y as f32, v.z as f32, w];
    let (kind, position, direction, cone) = match light.kind {
        LightKind::Directional { direction } => (0.0, Vec3::ZERO, direction.normalize(), [0.0; 4]),
        LightKind::Point { position } => (1.0, position, Vec3::NEG_Y, [0.0; 4]),
        LightKind::Spot {
            position,
            direction,
            inner,
            outer,
        } => {
            let (cos_inner, cos_outer) = (inner.cos(), outer.cos());
            let scale = 1.0 / (cos_inner - cos_outer).max(1e-3);
            let cone = [cos_outer as f32, scale as f32, 0.0, 0.0];
            (2.0, position, direction.normalize(), cone)
        }
    };
    CameraShadeLight {
        position: f(position, kind),
        direction: f(direction, 0.0),
        color: f(light.color, 0.0),
        cone,
    }
}

/// Shade kernel parameters of aperture `sample` out of `samples`.
fn shade_params(
    config: &TiledCameraConfig,
    camera_count: u32,
    shape_count: u32,
    sample: u32,
    samples: u32,
    shadows: bool,
) -> CameraShadeParams {
    let mut lights = [CameraShadeLight::default(); MAX_SHADE_LIGHTS];
    for (slot, light) in lights.iter_mut().zip(config.lights.iter()) {
        *slot = pack_light(light);
    }
    let resampled = CameraChannels::COLOR.bits() | CameraChannels::HDR_COLOR.bits();
    CameraShadeParams {
        width: config.width,
        height: config.height,
        camera_count,
        shape_count,
        max_distance: config.max_distance,
        channels: if sample == 0 {
            config.channels.bits()
        } else {
            config.channels.bits() & resampled
        },
        ambient: config.ambient,
        lights,
        light_count: config.lights.len() as u32,
        shadows,
        hdr_weight: 1.0 / samples as f32,
        accumulate_hdr: sample != 0,
        planar_depth: config.depth == CameraDepth::Planar,
        line_time: config.shutter.line_time,
        time: config.shutter.sample_time(sample, samples),
        moving: config.shutter.is_moving(),
    }
}

/// Ray parameters of aperture and exposure `sample` out of `samples`.
fn sample_rays(
    config: &TiledCameraConfig,
    cameras: u32,
    sample: u32,
    samples: u32,
) -> CameraRaysParams {
    CameraRaysParams {
        lens_radius: config.optics.lens_diameter_m * 0.5,
        aperture_offset: if sample == 0 {
            [0.0, 0.0]
        } else {
            concentric_disc_sample(sample, samples)
        },
        time: config.shutter.sample_time(sample, samples),
        moving: config.shutter.is_moving(),
        ..config.rays_params(cameras)
    }
}

/// Upload camera velocities set since the last upload.
fn upload_motions(
    motions: &mut Buffer<Vec3>,
    scratch: &mut Vec<<Vec3 as BufferElement>::Gpu>,
    dirty: &mut bool,
    queue: &wgpu::Queue,
) -> Result<()> {
    if *dirty {
        motions.upload_with_scratch(queue, scratch)?;
        *dirty = false;
    }
    Ok(())
}

impl TiledCamera {
    /// Build a new tiled-camera batch with `num_cameras` cameras,
    /// allocating base pixel/pose buffers up-front; aperture scratch is lazy.
    /// Initial poses default to identity (camera at world origin
    /// looking at -Z) — call [`Self::set_camera_pose`] before the first
    /// [`Self::dispatch`] to point each camera at the scene.
    pub fn new(engine: &Engine, config: TiledCameraConfig, num_cameras: usize) -> Result<Self> {
        Self::new_with_limits(engine, config, num_cameras, TiledCameraLimits::default())
    }

    /// Override the ray sub-budget while retaining the default combined camera-array budget.
    pub fn new_with_ray_limits(
        engine: &Engine,
        config: TiledCameraConfig,
        num_cameras: usize,
        limits: RaycasterLimits,
    ) -> Result<Self> {
        Self::new_with_limits(
            engine,
            config,
            num_cameras,
            TiledCameraLimits {
                ray_limits: limits,
                ..Default::default()
            },
        )
    }

    /// Validate ray and combined fixed-array budgets before constructing any camera buffers.
    pub fn new_with_limits(
        engine: &Engine,
        config: TiledCameraConfig,
        num_cameras: usize,
        limits: TiledCameraLimits,
    ) -> Result<Self> {
        engine.check_device()?;
        validate_config(&config)?;
        if num_cameras == 0 {
            return Err(Error::Solver(
                "TiledCamera::new: num_cameras must be >= 1".into(),
            ));
        }
        if config.width == 0 || config.height == 0 {
            return Err(Error::Solver(
                "TiledCamera::new: width/height must be >= 1".into(),
            ));
        }

        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("TiledCamera: engine has no GPU device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("TiledCamera: engine has no GPU queue".into()))?
            .clone();

        let storage_usage =
            limits.check(config.width, config.height, num_cameras, &device.limits())?;
        if config.lights.casts_shadows() {
            limits.check_lazy(&storage_usage, true, false)?;
        }
        let n_pixels = storage_usage.pixels as usize;
        let mut raycaster = Raycaster::new_with_limits(engine, n_pixels as u32, limits.ray_limits)?;
        raycaster.set_view_mask(config.view_mask)?;
        let mut poses = Buffer::from_vec(
            crate::host_arrays::filled(num_cameras, Transform::IDENTITY)?,
            BufferUsage::Storage,
        );
        let mut motions = Buffer::from_vec(
            crate::host_arrays::filled(2 * num_cameras, Vec3::ZERO)?,
            BufferUsage::Storage,
        );
        let mut empty_color = Buffer::from_vec(
            crate::host_arrays::filled(1, Vec3::ZERO)?,
            BufferUsage::Storage,
        );

        let mut depth = Buffer::from_vec(
            crate::host_arrays::filled(n_pixels, -1.0_f64)?,
            BufferUsage::StorageReadWrite,
        );
        let mut color = Buffer::from_vec(
            crate::host_arrays::filled(n_pixels, 0_u32)?,
            BufferUsage::StorageReadWrite,
        );
        let mut normal = Buffer::from_vec(
            crate::host_arrays::filled(n_pixels, Vec3::ZERO)?,
            BufferUsage::StorageReadWrite,
        );
        let mut albedo = Buffer::from_vec(
            crate::host_arrays::filled(n_pixels, 0_u32)?,
            BufferUsage::StorageReadWrite,
        );
        let mut shape_index = Buffer::from_vec(
            crate::host_arrays::filled(n_pixels, 0xffff_ffff_u32)?,
            BufferUsage::StorageReadWrite,
        );
        let mut hdr_color = Buffer::from_vec(
            crate::host_arrays::filled(n_pixels, Vec3::ZERO)?,
            BufferUsage::StorageReadWrite,
        );
        let mut empty_mask =
            Buffer::from_vec(crate::host_arrays::filled(1, 0_u32)?, BufferUsage::Storage);

        poses.ensure_device(&device)?;
        motions.ensure_device(&device)?;
        empty_color.ensure_device(&device)?;
        depth.ensure_device(&device)?;
        color.ensure_device(&device)?;
        normal.ensure_device(&device)?;
        albedo.ensure_device(&device)?;
        shape_index.ensure_device(&device)?;
        hdr_color.ensure_device(&device)?;
        empty_mask.ensure_device(&device)?;

        let mut pose_upload = crate::host_arrays::reserved(num_cameras)?;
        poses.upload_with_scratch(&queue, &mut pose_upload)?;
        let mut motion_upload = crate::host_arrays::reserved(2 * num_cameras)?;
        motions.upload_with_scratch(&queue, &mut motion_upload)?;
        empty_color.upload(&queue)?;
        depth.upload(&queue)?;
        color.upload(&queue)?;
        normal.upload(&queue)?;
        albedo.upload(&queue)?;
        shape_index.upload(&queue)?;
        hdr_color.upload(&queue)?;
        empty_mask.upload(&queue)?;

        Ok(Self {
            device: device.clone(),
            health: engine.device_health().expect("checked GPU engine").clone(),
            rays_bindings: None,
            shade_bindings: BindingsCache::new(),
            direct_shade: BindingsCache::with_capacity(128),
            direct_accumulation: BindingsCache::with_capacity(128),
            channel_stamps: [None; 8],
            accumulator: None,
            dispatch_stats: CameraDispatchStats::default(),
            config,
            num_cameras: num_cameras as u32,
            storage_usage,
            limits,
            rays_kernel: CameraRaysKernel::new(&device),
            shade_kernel: CameraShadeKernel::new(&device),
            poses,
            pose_upload,
            motions,
            motion_upload,
            motions_dirty: false,
            worlds: crate::host_arrays::filled(num_cameras, -1)?,
            empty_color,
            empty_mask,
            raycaster,
            shadow: None,
            motion: None,
            noise_kernel: None,
            noise_bindings: BindingsCache::new(),
            noise_frame: 0,
            depth,
            color,
            normal,
            albedo,
            shape_index,
            hdr_color,
        })
    }

    /// Number of cameras in the batch.
    pub fn num_cameras(&self) -> u32 {
        self.num_cameras
    }

    pub fn storage_usage(&self) -> CameraStorageUsage {
        self.storage_usage
    }

    pub(crate) fn output_specs(&self) -> [SensorChannelSpec; 8] {
        let pixels = (self.config.width as usize)
            .checked_mul(self.config.height as usize)
            .and_then(|pixels| pixels.checked_mul(self.num_cameras as usize))
            .expect("camera dimensions are bounded by the construction budget");
        [
            SensorChannelSpec::of::<Real>(pixels),
            SensorChannelSpec::of::<u32>(pixels),
            SensorChannelSpec::of::<Vec3>(pixels),
            SensorChannelSpec::of::<u32>(pixels),
            SensorChannelSpec::of::<u32>(pixels),
            SensorChannelSpec::of::<Vec3>(pixels),
            SensorChannelSpec::of::<MotionVector>(pixels),
            SensorChannelSpec::of::<u32>(pixels),
        ]
    }

    /// Whether the active channels need lighting.
    fn shades(&self) -> bool {
        self.config.channels.bits() & (CameraChannels::COLOR.0 | CameraChannels::HDR_COLOR.0) != 0
    }

    /// Allocate the shadow pass when a light first casts shadows; returns whether to trace.
    fn prepare_shadows(&mut self, engine: &Engine, pixels: usize) -> Result<bool> {
        let shadows = self.config.lights.casts_shadows();
        if shadows && self.shadow.is_none() {
            self.limits
                .check_lazy(&self.storage_usage, true, self.owns_motion())?;
            self.shadow = Some(ShadowPass::new(
                engine,
                pixels,
                self.limits.ray_limits,
                &self.raycaster,
            )?);
        }
        Ok(shadows)
    }

    /// Whether the active channels need the motion kernel.
    fn tracks_motion(&self) -> bool {
        let bits = CameraChannels::MOTION.0 | CameraChannels::BODY_INDEX.0;
        self.config.channels.bits() & bits != 0
    }

    fn owns_motion(&self) -> bool {
        self.motion
            .as_ref()
            .is_some_and(|pass| pass.outputs.is_some())
    }

    /// Allocate the motion pass, and with `owned` the raw dispatch outputs, once motion or body
    /// ids are requested; returns whether to run it. A frame without either restarts motion.
    fn prepare_motion(&mut self, queue: &wgpu::Queue, owned: bool, pixels: usize) -> Result<bool> {
        if !self.tracks_motion() {
            if let Some(pass) = &mut self.motion {
                pass.reset();
            }
            return Ok(false);
        }
        if owned && !self.owns_motion() {
            self.limits
                .check_lazy(&self.storage_usage, self.shadow.is_some(), true)?;
        }
        let cameras = self.num_cameras;
        let device = &self.device;
        let pass = self
            .motion
            .get_or_insert_with(|| MotionPass::new(device, cameras));
        if owned && pass.outputs.is_none() {
            pass.outputs = Some(MotionOutputs::new(device, queue, pixels)?);
        }
        Ok(true)
    }

    /// Noise parameters of the next frame, or `None` when it draws no noise.
    fn noise_params(&self) -> Option<CameraNoiseParams> {
        let noisy = CameraChannels::COLOR.0 | CameraChannels::DEPTH.0 | CameraChannels::HDR_COLOR.0;
        let channels = self.config.channels.bits() & noisy;
        let noise = self.config.noise;
        (!noise.is_none() && channels != 0).then_some(CameraNoiseParams {
            width: self.config.width,
            height: self.config.height,
            camera_count: self.num_cameras,
            channels,
            seed: noise.seed,
            frame: self.noise_frame,
            photons: noise.photons,
            read: noise.read,
            depth: noise.depth,
        })
    }

    /// Add the configured noise to the `[color, hdr, depth]` outputs of a frame and advance
    /// the noise frame; returns the passes encoded.
    fn encode_noise(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        buffers: [&wgpu::Buffer; 3],
    ) -> Result<u64> {
        let Some(params) = self.noise_params() else {
            return Ok(0);
        };
        let kernel = self
            .noise_kernel
            .get_or_insert_with(|| CameraNoiseKernel::new(device));
        let (bindings, _) = self.noise_bindings.try_get_or_prepare(
            |bindings| bindings.matches(buffers),
            || kernel.prepare(device, buffers),
        )?;
        kernel.encode_prepared(queue, encoder, bindings, params)?;
        self.noise_frame = self.noise_frame.wrapping_add(1);
        self.dispatch_stats.noise_passes += 1;
        Ok(1)
    }

    /// Noise frame index the next noisy frame draws with; see [`CameraNoise`].
    pub fn noise_frame(&self) -> u32 {
        self.noise_frame
    }

    pub fn set_noise_frame(&mut self, frame: u32) {
        self.noise_frame = frame;
    }

    fn motion_params(&self, model: &Model, state: &State) -> Result<CameraMotionParams> {
        let count = |n: usize| {
            u32::try_from(n).map_err(|_| Error::Solver("camera motion: too many bodies".into()))
        };
        Ok(CameraMotionParams {
            rays: self.config.rays_params(self.num_cameras),
            shape_count: count(model.shape_count)?,
            body_count: count(state.body_q.len())?,
            channels: self.config.channels.bits(),
        })
    }

    pub fn output_pool(
        &self,
        engine: &Engine,
        config: SensorFramePoolConfig,
    ) -> Result<SensorFramePool> {
        self.check_engine(engine)?;
        SensorFramePool::new(engine, config, &self.output_specs())
    }

    pub(crate) fn preflight_scene(
        &self,
        engine: &Engine,
        scene: &SensorScene,
        state: &State,
        stamp: ReadbackStamp,
    ) -> Result<(usize, u32)> {
        self.check_engine(engine)?;
        scene.check_engine(engine)?;
        if stamp
            .simulation_time
            .is_some_and(|time| !time.is_finite() || time < 0.0)
        {
            return Err(Error::Solver("camera: invalid timestamp".into()));
        }
        let pixels = checked_pixel_count(
            self.config.width,
            self.config.height,
            self.num_cameras as usize,
            &self.device.limits(),
        )?;
        if self.config.channels != CameraChannels::NONE {
            self.raycaster.preflight_rebuild(scene)?;
            if state.body_q.len() != scene.model.body_count {
                return Err(Error::Solver(
                    "camera: state/model body counts differ".into(),
                ));
            }
            if scene.model.body_count != 0 {
                state.body_q.device_buffer_for(&self.device)?;
            }
        }
        Ok((pixels, scene.colors().0))
    }

    /// Encode selected channels into a leased frame; scene/state/producer borrows last through submission.
    ///
    /// ```compile_fail
    /// use molla_compute::Engine;
    /// use molla_sim::State;
    /// use molla_sensors::{TiledCamera, SensorCommandBatch, SensorFramePool, SensorScene};
    /// fn reuse(engine: &Engine, camera: &mut TiledCamera, scene: &SensorScene, state: &State, pool: &mut SensorFramePool) {
    ///     let mut batch = SensorCommandBatch::new(engine).unwrap();
    ///     camera.encode_scene(&mut batch, engine, scene, state, pool, Default::default()).unwrap();
    ///     camera.set_config(Default::default()).unwrap();
    ///     batch.submit().unwrap();
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use molla_compute::Engine;
    /// use molla_sim::State;
    /// use molla_sensors::{TiledCamera, SensorCommandBatch, SensorFramePool, SensorScene};
    /// fn mutate(engine: &Engine, camera: &mut TiledCamera, scene: &SensorScene, state: &mut State, pool: &mut SensorFramePool) {
    ///     let mut batch = SensorCommandBatch::new(engine).unwrap();
    ///     camera.encode_scene(&mut batch, engine, scene, state, pool, Default::default()).unwrap();
    ///     state.body_q.host_mut().unwrap()[0] = molla_math::Transform::IDENTITY;
    ///     batch.submit().unwrap();
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use molla_compute::Engine;
    /// use molla_sim::{Model, State};
    /// use molla_sensors::{TiledCamera, SensorCommandBatch, SensorFramePool, SensorScene};
    /// fn replace(engine: &Engine, camera: &mut TiledCamera, scene: &mut SensorScene, model: &Model, state: &State, pool: &mut SensorFramePool) {
    ///     let mut batch = SensorCommandBatch::new(engine).unwrap();
    ///     camera.encode_scene(&mut batch, engine, scene, state, pool, Default::default()).unwrap();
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
        pool: &mut SensorFramePool,
        stamp: ReadbackStamp,
    ) -> Result<Option<EncodedCamera>> {
        batch.check_engine(engine)?;
        let (pixels, shape_count) = self.preflight_scene(engine, scene, state, stamp)?;
        let shadows = self.shades() && self.prepare_shadows(engine, pixels)?;
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("camera: no GPU queue".into()))?;
        let motion = self.prepare_motion(queue, false, pixels)?;
        let motion_params = self.motion_params(&scene.model, state)?;
        let specs = self.output_specs();
        let ranges = [
            CameraChannels::DEPTH,
            CameraChannels::COLOR,
            CameraChannels::NORMAL,
            CameraChannels::ALBEDO,
            CameraChannels::SHAPE_INDEX,
            CameraChannels::HDR_COLOR,
            CameraChannels::MOTION,
            CameraChannels::BODY_INDEX,
        ]
        .map(|channel| {
            0..if self.config.channels.contains(channel) {
                pixels
            } else {
                0
            }
        });
        let frame = batch.encode_output(
            pool,
            &specs,
            &ranges,
            stamp,
            |device, queue, encoder, outputs| {
                if self.config.channels == CameraChannels::NONE {
                    return Ok(0);
                }
                upload_poses(&mut self.poses, &mut self.pose_upload, &self.worlds, queue)?;
                upload_motions(
                    &mut self.motions,
                    &mut self.motion_upload,
                    &mut self.motions_dirty,
                    queue,
                )?;
                let hits = self.raycaster.device_hits(pixels);
                let buffers = [
                    hits.distance.device_buffer()?,
                    hits.shape.device_buffer()?,
                    hits.normal.device_buffer()?,
                    hits.point.device_buffer()?,
                    if shape_count == 0 {
                        self.empty_color.device_buffer_current()?
                    } else {
                        scene.colors().1
                    },
                    match &self.shadow {
                        Some(shadow) => shadow.mask.device_buffer_current()?,
                        None => self.empty_mask.device_buffer_current()?,
                    },
                    &outputs[0],
                    &outputs[1],
                    &outputs[2],
                    &outputs[3],
                    &outputs[4],
                    &outputs[5],
                    self.poses.device_buffer_current()?,
                    self.motions.device_buffer_current()?,
                ];
                let (shade_bindings, prepared) = self.direct_shade.try_get_or_prepare(
                    |bindings| bindings.matches(buffers),
                    || self.shade_kernel.prepare(device, buffers),
                )?;
                self.dispatch_stats.trace_preparations += u64::from(prepared);
                if self.rays_bindings.is_none() {
                    self.rays_bindings = Some(self.rays_kernel.prepare(
                        device,
                        [
                            self.poses.device_buffer_current()?,
                            hits.origins.device_buffer()?,
                            hits.directions.device_buffer()?,
                            self.motions.device_buffer_current()?,
                        ],
                        MAX_APERTURE_SAMPLES,
                    )?);
                    self.dispatch_stats.rays_preparations += 1;
                }
                let rays_bindings = self.rays_bindings.as_ref().expect("prepared camera rays");
                let samples = self.config.samples();
                let use_accumulation = samples > 1;
                let accumulation = if use_accumulation {
                    if self.accumulator.is_none() {
                        self.accumulator = Some(CameraAccumulateKernel::new(
                            device,
                            &outputs[1],
                            [self.config.width, self.config.height, self.num_cameras],
                        )?);
                        self.dispatch_stats.accumulator_buffer_allocations += 2;
                    }
                    let kernel = self.accumulator.as_ref().expect("camera accumulation");
                    let (bindings, prepared) = self.direct_accumulation.try_get_or_prepare(
                        |bindings| bindings.matches(&outputs[1]),
                        || kernel.prepare(device, &outputs[1]),
                    )?;
                    self.dispatch_stats.accumulator_preparations += u64::from(prepared);
                    kernel.encode_reset(queue, encoder, samples)?;
                    Some((kernel, bindings))
                } else {
                    None
                };
                let mut dispatches = 0;
                for sample in 0..samples {
                    self.rays_kernel.encode_prepared(
                        queue,
                        encoder,
                        rays_bindings,
                        sample,
                        sample_rays(&self.config, self.num_cameras, sample, samples),
                    )?;
                    dispatches += self.raycaster.encode_camera_sample(
                        engine,
                        encoder,
                        &scene.model,
                        state,
                        pixels,
                        self.config.max_distance as Real,
                        Some(scene),
                        sample,
                    )?;
                    if shadows {
                        let shadow = self.shadow.as_mut().expect("prepared shadow pass");
                        let (encoded, passes) = shadow.encode(
                            engine,
                            encoder,
                            &self.raycaster,
                            &scene.model,
                            state,
                            pixels,
                            self.config.max_distance,
                            Some(scene),
                            &self.config.lights,
                        )?;
                        dispatches += encoded;
                        self.dispatch_stats.shadow_passes += passes;
                    }
                    self.shade_kernel.encode_prepared(
                        queue,
                        encoder,
                        shade_bindings,
                        u32::from(sample != 0),
                        shade_params(
                            &self.config,
                            self.num_cameras,
                            shape_count,
                            sample,
                            samples,
                            shadows,
                        ),
                    )?;
                    dispatches += 2;
                    if sample == 0 && motion {
                        let hits = self.raycaster.device_hits(pixels);
                        let pass = self.motion.as_mut().expect("prepared motion pass");
                        self.dispatch_stats.motion_preparations += pass.encode(
                            device,
                            queue,
                            encoder,
                            &scene.model,
                            state,
                            [hits.shape.device_buffer()?, hits.point.device_buffer()?],
                            self.poses.device_buffer_current()?,
                            Some([&outputs[6], &outputs[7]]),
                            motion_params,
                        )?;
                        self.dispatch_stats.motion_passes += 1;
                        dispatches += 1;
                    }
                    if let Some((kernel, bindings)) = accumulation {
                        kernel.encode_accumulate_prepared(encoder, bindings);
                        dispatches += 1;
                    }
                }
                if let Some((kernel, bindings)) = accumulation {
                    kernel.encode_resolve_prepared(encoder, bindings);
                    dispatches += 1;
                    self.dispatch_stats.accumulation_passes += samples as u64;
                    self.dispatch_stats.resolve_passes += 1;
                }
                dispatches += self.encode_noise(
                    device,
                    queue,
                    encoder,
                    [&outputs[1], &outputs[5], &outputs[0]],
                )?;
                self.dispatch_stats.ray_passes += samples as u64;
                self.dispatch_stats.trace_passes += samples as u64;
                Ok(dispatches)
            },
        )?;
        let Some(frame) = frame else {
            return Ok(None);
        };
        self.dispatch_stats.encoded_frames += 1;
        if self.config.channels != CameraChannels::NONE {
            batch.record_input_upload(
                self.num_cameras as u64
                    * std::mem::size_of::<<Transform as BufferElement>::Gpu>() as u64,
            );
        }
        Ok(Some(EncodedCamera {
            frame,
            width: self.config.width,
            height: self.config.height,
            camera_count: self.num_cameras,
            channels: self.config.channels,
            scene_stamp: scene.stamp(),
        }))
    }

    /// Camera config (intrinsics + lighting + channels).
    pub fn config(&self) -> &TiledCameraConfig {
        &self.config
    }

    /// Update the camera config in-place. Width / height / camera
    /// count cannot change without rebuilding the camera (output
    /// buffers are sized at construction time); this only modifies
    /// the per-dispatch parameters (FOV, channels, lighting,
    /// max_distance).
    pub fn set_config(&mut self, config: TiledCameraConfig) -> Result<()> {
        validate_config(&config)?;
        if config.width != self.config.width || config.height != self.config.height {
            return Err(Error::Solver(
                "TiledCamera::set_config: width/height cannot change post-construction".into(),
            ));
        }
        if config.lights.casts_shadows() && self.shadow.is_none() {
            self.limits
                .check_lazy(&self.storage_usage, true, self.owns_motion())?;
        }
        self.raycaster.set_view_mask(config.view_mask)?;
        if let Some(shadow) = &mut self.shadow {
            shadow.raycaster.set_view_mask(config.view_mask)?;
        }
        self.config = config;
        Ok(())
    }

    /// Set the world-space pose of camera `idx`. Call once per
    /// dispatch (or whenever the camera moves). `pose.position` is
    /// the pinhole; `pose.rotation` rotates camera-local axes
    /// (+X right, +Y up, -Z forward) into world space.
    pub fn set_camera_pose(&mut self, idx: usize, pose: Transform) -> Result<()> {
        validate_camera_pose(pose)?;
        if idx >= self.num_cameras as usize {
            return Err(Error::Solver(format!(
                "TiledCamera::set_camera_pose: idx {idx} out of range (n={})",
                self.num_cameras
            )));
        }
        let host = self.poses.host_mut()?;
        host[idx] = pose;
        Ok(())
    }

    /// Set the velocity of camera `idx` over a frame, in world axes about the camera origin.
    /// With a moving [`CameraShutter`] each row and exposure sample sees the camera at
    /// [`ScanMotion::pose`] of its pose and the row's time; motion vectors keep the pose
    /// as set.
    pub fn set_camera_motion(&mut self, idx: usize, motion: ScanMotion) -> Result<()> {
        if !motion.is_finite() {
            return Err(Error::Solver("camera: motion must be finite".into()));
        }
        if idx >= self.num_cameras as usize {
            return Err(Error::Solver(format!(
                "TiledCamera::set_camera_motion: idx {idx} out of range (n={})",
                self.num_cameras
            )));
        }
        let host = self.motions.host_mut()?;
        host[2 * idx] = motion.linear;
        host[2 * idx + 1] = motion.angular;
        self.motions_dirty = true;
        Ok(())
    }

    /// Velocity of camera `idx`; see [`Self::set_camera_motion`].
    pub fn camera_motion(&self, idx: usize) -> Option<ScanMotion> {
        let host = self.motions.host().ok()?;
        Some(ScanMotion {
            linear: *host.get(2 * idx)?,
            angular: *host.get(2 * idx + 1)?,
        })
    }

    /// Put camera `idx` in `world`: it sees that world and shared shapes; -1 sees every
    /// world. Take it from the mount body with [`crate::body_world`].
    pub fn set_camera_world(&mut self, idx: usize, world: i32) -> Result<()> {
        crate::ray_query::check_ray_worlds(&[world], 1)?;
        let slot = self.worlds.get_mut(idx).ok_or_else(|| {
            Error::Solver(format!(
                "TiledCamera::set_camera_world: idx {idx} out of range (n={})",
                self.num_cameras
            ))
        })?;
        *slot = world;
        Ok(())
    }

    /// World of camera `idx`; -1 sees every world.
    pub fn camera_world(&self, idx: usize) -> Option<i32> {
        self.worlds.get(idx).copied()
    }

    /// Convenience helper — point camera `idx` from world position
    /// `eye` toward world point `target`, with `up_world` as the
    /// approximate up direction (defaults to world +Y if you pass
    /// `Vec3::Y`).
    pub fn set_camera_look_at(
        &mut self,
        idx: usize,
        eye: Vec3,
        target: Vec3,
        up_world: Vec3,
    ) -> Result<()> {
        let pose = look_at_pose(eye, target, up_world);
        self.set_camera_pose(idx, pose)
    }

    /// Generate rays, query primitive/mesh visibility and shade selected channels.
    ///
    /// The model + state must already have their device mirrors
    /// uploaded (call `Model::upload_to_device` and
    /// `State::upload_to_device` once before the first call).
    ///
    /// **H10 — Physical optics.** When the `PhysicalOptics` fields on
    /// the config are non-default, this dispatch honours them:
    ///
    /// * `focal_length_mm` + `sensor_width_mm` (both > 0): the
    ///   effective vertical FOV is computed from
    ///   `2·atan(sensor_height / (2·focal_length))` rather than the
    ///   `fov_y_radians` field. `sensor_height` is derived from
    ///   `sensor_width_mm` and the image aspect ratio.
    /// * `lens_diameter_m > 0` **and** `aperture_samples > 1`:
    ///   K aperture-disc samples accumulate packed-byte color on device,
    ///   then resolve once. Other channels use only the center sample.
    ///   Without COLOR, or with `aperture_samples <= 1`, only the center runs.
    /// * Pinhole (the default) is bit-identical to the pre-H10 output.
    pub fn dispatch(&mut self, engine: &Engine, model: &Model, state: &State) -> Result<()> {
        self.dispatch_for_model(engine, model, state, None)
    }

    /// Query owned geometry/materials with shared mesh BVHs and live body poses.
    pub fn dispatch_scene(
        &mut self,
        engine: &Engine,
        scene: &SensorScene,
        state: &State,
    ) -> Result<()> {
        scene.check_engine(engine)?;
        self.dispatch_for_model(engine, &scene.model, state, Some(scene))
    }

    /// Revision of the last sensor write to one channel; disabled channels retain
    /// their earlier stamp. Raw-model writes have no owned scene stamp.
    pub fn channel_scene_stamp(&self, channel: CameraChannels) -> Result<Option<SceneStamp>> {
        let bits = channel.bits();
        if bits.count_ones() != 1 || bits & !CameraChannels::ALL.bits() != 0 {
            return Err(Error::Solver(
                "camera stamp: select exactly one channel".into(),
            ));
        }
        Ok(self.channel_stamps[bits.trailing_zeros() as usize])
    }

    pub fn query_stats(&self) -> RayQueryStats {
        self.raycaster.query_stats()
    }

    pub fn scene_rebuild_policy(&self) -> crate::SceneRebuildPolicy {
        self.raycaster.scene_rebuild_policy()
    }

    pub fn set_scene_rebuild_policy(&mut self, policy: crate::SceneRebuildPolicy) -> Result<()> {
        self.raycaster.set_scene_rebuild_policy(policy)?;
        if let Some(shadow) = &mut self.shadow {
            shadow.raycaster.set_scene_rebuild_policy(policy)?;
        }
        Ok(())
    }

    pub fn mesh_build_count(&self) -> u64 {
        self.raycaster.mesh_build_count()
    }

    fn dispatch_for_model(
        &mut self,
        engine: &Engine,
        model: &Model,
        state: &State,
        scene: Option<&SensorScene>,
    ) -> Result<()> {
        engine.check_device()?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("camera: no GPU device".into()))?;
        if !std::sync::Arc::ptr_eq(device, &self.device) {
            return Err(Error::Gpu("camera belongs to a different engine".into()));
        }
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("camera: no GPU queue".into()))?;
        let pixels = checked_pixel_count(
            self.config.width,
            self.config.height,
            self.num_cameras as usize,
            &device.limits(),
        )?;
        if state.body_q.len() != model.body_count
            || [
                model.shape_geom_kind.len(),
                model.shape_geometry.len(),
                model.shape_geom_data.len(),
                model.shape_body.len(),
                model.shape_transform.len(),
                model.shape_color.len(),
            ]
            .into_iter()
            .any(|count| count != model.shape_count)
            || self.depth.len() != pixels
            || self.color.len() != pixels
            || self.normal.len() != pixels
            || self.albedo.len() != pixels
            || self.shape_index.len() != pixels
            || self.hdr_color.len() != pixels
        {
            return Err(Error::Solver(
                "camera: inconsistent state or output sizes".into(),
            ));
        }
        let (shape_count, colors) = match scene {
            Some(scene) => {
                let (count, colors) = scene.colors();
                (count, Some(colors))
            }
            None => (
                u32::try_from(model.shape_count)
                    .map_err(|_| Error::Solver("camera: too many shapes".into()))?,
                if model.shape_count == 0 {
                    None
                } else {
                    Some(model.shape_color.device_buffer_current()?)
                },
            ),
        };
        if model.body_count != 0 {
            state.body_q.device_buffer_current()?;
        }
        if model.shape_count != 0 {
            model.shape_geom_kind.device_buffer_current()?;
            model.shape_geom_data.device_buffer_current()?;
            model.shape_body.device_buffer_current()?;
            model.shape_transform.device_buffer_current()?;
        }
        let shadows = self.shades() && self.prepare_shadows(engine, pixels)?;
        let motion = self.prepare_motion(queue, true, pixels)?;
        let motion_params = self.motion_params(model, state)?;
        upload_poses(&mut self.poses, &mut self.pose_upload, &self.worlds, queue)?;
        upload_motions(
            &mut self.motions,
            &mut self.motion_upload,
            &mut self.motions_dirty,
            queue,
        )?;
        let poses = self.poses.device_buffer_current()?.clone();
        let hits = self.raycaster.device_hits(pixels);
        let buffers = [
            hits.distance.device_buffer()?,
            hits.shape.device_buffer()?,
            hits.normal.device_buffer()?,
            hits.point.device_buffer()?,
            match colors {
                Some(colors) if shape_count != 0 => colors,
                _ => self.empty_color.device_buffer_current()?,
            },
            match &self.shadow {
                Some(shadow) => shadow.mask.device_buffer_current()?,
                None => self.empty_mask.device_buffer_current()?,
            },
            self.depth.device_buffer_current()?,
            self.color.device_buffer_current()?,
            self.normal.device_buffer_current()?,
            self.albedo.device_buffer_current()?,
            self.shape_index.device_buffer_current()?,
            self.hdr_color.device_buffer_current()?,
            &poses,
            self.motions.device_buffer_current()?,
        ];
        if self.config.channels == CameraChannels::NONE {
            return Ok(());
        }
        if let Some(scene) = scene {
            self.raycaster.preflight_rebuild(scene)?;
        }
        let (shade_bindings, prepared) = self.shade_bindings.try_get_or_prepare(
            |binding| binding.matches(buffers),
            || self.shade_kernel.prepare(device, buffers),
        )?;
        self.dispatch_stats.trace_preparations += u64::from(prepared);
        if self.rays_bindings.is_none() {
            self.rays_bindings = Some(self.rays_kernel.prepare(
                device,
                [
                    self.poses.device_buffer_current()?,
                    hits.origins.device_buffer()?,
                    hits.directions.device_buffer()?,
                    self.motions.device_buffer_current()?,
                ],
                MAX_APERTURE_SAMPLES,
            )?);
            self.dispatch_stats.rays_preparations += 1;
        }
        let rays_bindings = self.rays_bindings.as_ref().expect("prepared ray bindings");
        let samples = self.config.samples();
        let use_accumulation = samples > 1;
        if use_accumulation
            && self
                .accumulator
                .as_ref()
                .is_none_or(|a| !a.matches(buffers[7]))
        {
            if let Some(accumulator) = &mut self.accumulator {
                accumulator.rebind_color(device, buffers[7])?;
            } else {
                self.accumulator = Some(CameraAccumulateKernel::new(
                    device,
                    buffers[7],
                    [self.config.width, self.config.height, self.num_cameras],
                )?);
                self.dispatch_stats.accumulator_buffer_allocations += 2;
            }
            self.dispatch_stats.accumulator_preparations += 1;
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::camera frame"),
        });
        if use_accumulation {
            self.accumulator
                .as_ref()
                .expect("aperture accumulator")
                .encode_reset(queue, &mut encoder, samples)?;
        }
        for sample in 0..samples {
            self.rays_kernel.encode_prepared(
                queue,
                &mut encoder,
                rays_bindings,
                sample,
                sample_rays(&self.config, self.num_cameras, sample, samples),
            )?;
            self.raycaster.encode_camera_sample(
                engine,
                &mut encoder,
                model,
                state,
                pixels,
                self.config.max_distance as Real,
                scene,
                sample,
            )?;
            if shadows {
                let shadow = self.shadow.as_mut().expect("prepared shadow pass");
                let (_, passes) = shadow.encode(
                    engine,
                    &mut encoder,
                    &self.raycaster,
                    model,
                    state,
                    pixels,
                    self.config.max_distance,
                    scene,
                    &self.config.lights,
                )?;
                self.dispatch_stats.shadow_passes += passes;
            }
            self.shade_kernel.encode_prepared(
                queue,
                &mut encoder,
                shade_bindings,
                u32::from(sample != 0),
                shade_params(
                    &self.config,
                    self.num_cameras,
                    shape_count,
                    sample,
                    samples,
                    shadows,
                ),
            )?;
            if sample == 0 && motion {
                let hits = self.raycaster.device_hits(pixels);
                let pass = self.motion.as_mut().expect("prepared motion pass");
                self.dispatch_stats.motion_preparations += pass.encode(
                    device,
                    queue,
                    &mut encoder,
                    model,
                    state,
                    [hits.shape.device_buffer()?, hits.point.device_buffer()?],
                    &poses,
                    None,
                    motion_params,
                )?;
                self.dispatch_stats.motion_passes += 1;
            }
            if use_accumulation {
                self.accumulator
                    .as_ref()
                    .expect("aperture accumulator")
                    .encode_accumulate(&mut encoder);
            }
        }
        if use_accumulation {
            self.accumulator
                .as_ref()
                .expect("aperture accumulator")
                .encode_resolve(&mut encoder);
        }
        let outputs = [
            self.color.device_buffer_current()?.clone(),
            self.hdr_color.device_buffer_current()?.clone(),
            self.depth.device_buffer_current()?.clone(),
        ];
        self.encode_noise(device, queue, &mut encoder, outputs.each_ref())?;
        queue.submit([encoder.finish()]);
        self.dispatch_stats.submissions += 1;
        self.dispatch_stats.ray_passes += samples as u64;
        self.dispatch_stats.trace_passes += samples as u64;
        if use_accumulation {
            self.dispatch_stats.accumulation_passes += samples as u64;
            self.dispatch_stats.resolve_passes += 1;
        }
        for (index, stamp) in self.channel_stamps.iter_mut().enumerate() {
            if self.config.channels.bits() & (1 << index) != 0 {
                *stamp = scene.map(SensorScene::stamp);
            }
        }
        if self.config.channels.contains(CameraChannels::DEPTH) {
            self.depth.mark_device_dirty();
        }
        if self.config.channels.contains(CameraChannels::COLOR) {
            self.color.mark_device_dirty();
        }
        if self.config.channels.contains(CameraChannels::NORMAL) {
            self.normal.mark_device_dirty();
        }
        if self.config.channels.contains(CameraChannels::ALBEDO) {
            self.albedo.mark_device_dirty();
        }
        if self.config.channels.contains(CameraChannels::SHAPE_INDEX) {
            self.shape_index.mark_device_dirty();
        }
        if self.config.channels.contains(CameraChannels::HDR_COLOR) {
            self.hdr_color.mark_device_dirty();
        }
        if let Some(outputs) = self.motion.as_mut().and_then(|pass| pass.outputs.as_mut()) {
            if self.config.channels.contains(CameraChannels::MOTION) {
                outputs.motion.mark_device_dirty();
            }
            if self.config.channels.contains(CameraChannels::BODY_INDEX) {
                outputs.body.mark_device_dirty();
            }
        }
        Ok(())
    }

    pub fn dispatch_stats(&self) -> CameraDispatchStats {
        self.dispatch_stats
    }

    /// Select one channel and active pixel range for grouped readback or a copied
    /// snapshot. Enqueue consumers before redispatch; this view does not lease output.
    pub fn readback_source(
        &self,
        channel: CameraChannels,
        range: std::ops::Range<usize>,
    ) -> Result<ReadbackSource<'_>> {
        self.health.check()?;
        match channel {
            CameraChannels::DEPTH => ReadbackSource::from_owned(&self.device, &self.depth, range),
            CameraChannels::COLOR => ReadbackSource::from_owned(&self.device, &self.color, range),
            CameraChannels::NORMAL => ReadbackSource::from_owned(&self.device, &self.normal, range),
            CameraChannels::ALBEDO => ReadbackSource::from_owned(&self.device, &self.albedo, range),
            CameraChannels::SHAPE_INDEX => {
                ReadbackSource::from_owned(&self.device, &self.shape_index, range)
            }
            CameraChannels::HDR_COLOR => {
                ReadbackSource::from_owned(&self.device, &self.hdr_color, range)
            }
            CameraChannels::MOTION => {
                ReadbackSource::from_owned(&self.device, &self.motion_outputs()?.motion, range)
            }
            CameraChannels::BODY_INDEX => {
                ReadbackSource::from_owned(&self.device, &self.motion_outputs()?.body, range)
            }
            _ => Err(Error::Solver(
                "camera readback: select exactly one channel".into(),
            )),
        }
    }

    /// Download the depth channel into the host mirror and return a
    /// borrow of the per-pixel slice. Same semantics for the other
    /// `download_*` helpers below — they're convenience wrappers
    /// around `Buffer::download` + `Buffer::host`.
    pub fn download_depth(&mut self, engine: &Engine) -> Result<&[Real]> {
        self.check_engine(engine)?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("no device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("no queue".into()))?
            .clone();
        self.depth.download(&device, &queue)?;
        self.depth.host()
    }

    pub fn download_color(&mut self, engine: &Engine) -> Result<&[u32]> {
        self.check_engine(engine)?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("no device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("no queue".into()))?
            .clone();
        self.color.download(&device, &queue)?;
        self.color.host()
    }

    pub fn download_normal(&mut self, engine: &Engine) -> Result<&[Vec3]> {
        self.check_engine(engine)?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("no device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("no queue".into()))?
            .clone();
        self.normal.download(&device, &queue)?;
        self.normal.host()
    }

    pub fn download_albedo(&mut self, engine: &Engine) -> Result<&[u32]> {
        self.check_engine(engine)?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("no device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("no queue".into()))?
            .clone();
        self.albedo.download(&device, &queue)?;
        self.albedo.host()
    }

    pub fn download_shape_index(&mut self, engine: &Engine) -> Result<&[u32]> {
        self.check_engine(engine)?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("no device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("no queue".into()))?
            .clone();
        self.shape_index.download(&device, &queue)?;
        self.shape_index.host()
    }

    /// Linear, unclamped radiance per pixel; see [`CameraChannels::HDR_COLOR`].
    pub fn download_hdr_color(&mut self, engine: &Engine) -> Result<&[Vec3]> {
        self.check_engine(engine)?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("no device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("no queue".into()))?
            .clone();
        self.hdr_color.download(&device, &queue)?;
        self.hdr_color.host()
    }

    /// Image motion per pixel since the previous dispatch; see [`MotionVector`].
    pub fn download_motion(&mut self, engine: &Engine) -> Result<&[MotionVector]> {
        let (device, queue) = self.download_handles(engine)?;
        let outputs = self.motion_outputs_mut()?;
        outputs.motion.download(&device, &queue)?;
        outputs.motion.host()
    }

    /// Body index of the hit shape per pixel; see [`CameraChannels::BODY_INDEX`].
    pub fn download_body_index(&mut self, engine: &Engine) -> Result<&[u32]> {
        let (device, queue) = self.download_handles(engine)?;
        let outputs = self.motion_outputs_mut()?;
        outputs.body.download(&device, &queue)?;
        outputs.body.host()
    }

    /// Restart motion: the next frame reports zero motion, as needed after a teleport or a
    /// scene change that keeps the body count.
    pub fn reset_motion(&mut self) {
        if let Some(pass) = &mut self.motion {
            pass.reset();
        }
    }

    fn motion_outputs(&self) -> Result<&MotionOutputs> {
        self.motion
            .as_ref()
            .and_then(|pass| pass.outputs.as_ref())
            .ok_or_else(|| Error::Solver("camera: motion was never dispatched".into()))
    }

    fn motion_outputs_mut(&mut self) -> Result<&mut MotionOutputs> {
        self.motion
            .as_mut()
            .and_then(|pass| pass.outputs.as_mut())
            .ok_or_else(|| Error::Solver("camera: motion was never dispatched".into()))
    }

    fn download_handles(
        &self,
        engine: &Engine,
    ) -> Result<(std::sync::Arc<wgpu::Device>, std::sync::Arc<wgpu::Queue>)> {
        self.check_engine(engine)?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("no device".into()))?;
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("no queue".into()))?;
        Ok((device.clone(), queue.clone()))
    }

    /// Linear pixel index for `(cam, x, y)`. Useful for indexing the
    /// downloaded channel slices.
    pub fn pixel_index(&self, cam: u32, x: u32, y: u32) -> usize {
        let w = self.config.width;
        let h = self.config.height;
        ((cam * w * h) + y * w + x) as usize
    }

    /// Borrow the host-side per-camera pose array. Useful for read-back
    /// in tooling / viewer code; no GPU sync involved (we always
    /// authoritative-write poses on the host via `set_camera_pose`).
    pub fn poses_host(&self) -> Result<&[Transform]> {
        self.poses.host()
    }

    fn check_engine(&self, engine: &Engine) -> Result<()> {
        engine.check_device()?;
        if engine
            .device()
            .is_none_or(|device| !std::sync::Arc::ptr_eq(device, &self.device))
        {
            return Err(Error::Gpu("camera belongs to a different engine".into()));
        }
        Ok(())
    }
}

/// Build a Transform whose +X is "right", +Y is "up", -Z is "forward
/// = (target - eye).normalize()". Equivalent to the classical
/// `lookAt` matrix, but expressed as `(position, rotation)` for
/// molla's [`Transform`].
fn look_at_pose(eye: Vec3, target: Vec3, up_hint: Vec3) -> Transform {
    let f = (target - eye).normalize_or_zero();
    if f.length_squared() < 1e-12 {
        return Transform::new(eye, Quat::IDENTITY);
    }
    // Camera looks at -Z, so "forward" in local space = -Z. We want
    // -Z_local → +f_world, so we build a basis where the new -Z
    // points along f, +X along right, +Y along up. Quaternion =
    // rotation that maps the canonical basis to this one.
    let up_hint = if up_hint.length_squared() < 1e-12 {
        Vec3::Y
    } else {
        up_hint.normalize()
    };
    // Compute right = f × up (world-space). Re-orthogonalize up.
    let right = f.cross(up_hint).normalize_or_zero();
    let right = if right.length_squared() < 1e-12 {
        // f is parallel to up_hint — pick an alternate up.
        let alt = if up_hint.dot(Vec3::Z).abs() > 0.9 {
            Vec3::X
        } else {
            Vec3::Z
        };
        f.cross(alt).normalize()
    } else {
        right
    };
    let up = right.cross(f).normalize();
    // Camera-local axes in world frame:
    //   x_local → right
    //   y_local → up
    //   z_local → -f (since camera forward is -Z)
    let z_axis = -f;
    let m = molla_math::Mat3::from_cols(right, up, z_axis);
    let rot = Quat::from_mat3(&m);
    Transform::new(eye, rot)
}

/// Effective vertical FOV (radians). When the physical optics fields
/// are populated (`focal_length_mm > 0` and `sensor_width_mm > 0`),
/// the FOV is computed photographically:
///
/// ```text
///   sensor_height = sensor_width / aspect
///   fov_y         = 2 · atan( sensor_height / (2 · focal_length) )
/// ```
///
/// Otherwise the legacy `fov_y_radians` config field is honoured.
fn effective_fov_y(cfg: &TiledCameraConfig, aspect: f32) -> f32 {
    let f_mm = cfg.optics.focal_length_mm;
    let s_w_mm = cfg.optics.sensor_width_mm;
    if f_mm > 0.0 && s_w_mm > 0.0 && aspect > 0.0 {
        let sensor_height = s_w_mm / aspect;
        2.0 * (sensor_height / (2.0 * f_mm)).atan()
    } else {
        cfg.fov_y_radians
    }
}

pub(crate) fn checked_pixel_count(
    width: u32,
    height: u32,
    cameras: usize,
    limits: &wgpu::Limits,
) -> Result<usize> {
    let cameras = u32::try_from(cameras)
        .map_err(|_| Error::Solver("camera: camera count exceeds u32".into()))?;
    let pixels = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(cameras))
        .ok_or_else(|| Error::Solver("camera: pixel count exceeds u32".into()))?;
    let binding_bytes = (pixels as u64 * 16).max(cameras as u64 * 32);
    if pixels == 0
        || binding_bytes > limits.max_storage_buffer_binding_size
        || binding_bytes > limits.max_buffer_size
        || width.div_ceil(8) > limits.max_compute_workgroups_per_dimension
        || height.div_ceil(8) > limits.max_compute_workgroups_per_dimension
        || cameras > limits.max_compute_workgroups_per_dimension
        || pixels.div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return Err(Error::Solver(
            "camera: dimensions exceed GPU limits or are zero".into(),
        ));
    }
    Ok(pixels as usize)
}

pub(crate) fn validate_config(config: &TiledCameraConfig) -> Result<()> {
    let optics = config.optics;
    let scalars = [
        config.fov_y_radians,
        config.max_distance,
        config.near,
        optics.focal_length_mm,
        optics.sensor_width_mm,
        optics.lens_diameter_m,
        optics.focal_distance_m,
    ];
    if scalars.iter().any(|value| !value.is_finite())
        || config.fov_y_radians <= 0.0
        || config.fov_y_radians >= std::f32::consts::PI
        || config.max_distance <= 0.0
        || config.near < 0.0
        || optics.focal_length_mm < 0.0
        || optics.sensor_width_mm < 0.0
        || optics.lens_diameter_m < 0.0
        || optics.focal_distance_m < 0.0
        || optics.aperture_samples > MAX_APERTURE_SAMPLES
        || config.channels.bits() & !CameraChannels::ALL.bits() != 0
        || !config.ambient.is_finite()
        || !config.ambient.as_vec3().is_finite()
        || config.ambient.min_element() < 0.0
    {
        return Err(Error::Solver(
            "camera: invalid configuration or aperture sample budget".into(),
        ));
    }
    let aspect = config.width as f32 / config.height as f32;
    let effective = effective_fov_y(config, aspect);
    if config.intrinsics.is_none()
        && (!effective.is_finite() || effective <= 0.0 || effective >= std::f32::consts::PI)
    {
        return Err(Error::Solver(
            "camera: invalid effective field of view".into(),
        ));
    }
    if config.lens == Lens::Orthographic
        && (config.intrinsics.is_none() || optics.lens_diameter_m > 0.0)
    {
        return Err(Error::Solver(
            "camera: orthographic projection needs intrinsics and no aperture".into(),
        ));
    }
    if config.view_mask == 0 {
        return Err(Error::Solver(
            "camera: view mask must have a bit set".into(),
        ));
    }
    config.camera_model().validate()?;
    config.lights.validate()?;
    config.noise.validate()?;
    config.shutter.validate()?;
    Ok(())
}

/// Upload camera poses with each camera world tag in position w.
fn upload_poses(
    poses: &mut Buffer<Transform>,
    scratch: &mut Vec<<Transform as BufferElement>::Gpu>,
    worlds: &[i32],
    queue: &wgpu::Queue,
) -> Result<()> {
    poses.upload_with_scratch(queue, scratch)?;
    if worlds.iter().any(|&w| w >= 0) {
        for (pose, &world) in scratch.iter_mut().zip(worlds) {
            pose.position[3] = crate::ray_query::world_tag(world);
        }
        let buffer = poses
            .device_buffer()
            .ok_or_else(|| Error::Gpu("camera: pose buffer has no device mirror".into()))?;
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(scratch));
    }
    Ok(())
}

pub(crate) fn validate_camera_pose(pose: Transform) -> Result<()> {
    if !pose.position.is_finite()
        || !pose.position.as_vec3().is_finite()
        || !pose.rotation.is_finite()
        || (pose.rotation.length_squared() - 1.0).abs() > 1e-6
    {
        return Err(Error::Solver(
            "camera: pose must be finite and rigid".into(),
        ));
    }
    Ok(())
}

/// `i`-th aperture sample (`1..k`) of the standard concentric-disc
/// mapping: well-stratified, uniform-on-the-disc, deterministic.
/// `(0, 0)` is reserved for the centre pass (handled by the caller).
fn concentric_disc_sample(i: u32, k: u32) -> [f32; 2] {
    let n = k.max(2);
    // Slot inside the disc — golden-angle Fibonacci spiral so the K
    // samples (centre + K-1) stay separated regardless of K.
    let frac = (i as f32) / ((n - 1) as f32);
    let r = frac.sqrt(); // uniform-on-the-disc radial CDF.
    let theta = (i as f32) * std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    [r * theta.cos(), r * theta.sin()]
}

#[cfg(test)]
mod capacity_tests {
    use super::*;

    #[test]
    #[ignore = "requires GPU"]
    fn camera_storage_estimate_matches_allocated_arrays_and_aperture() {
        let engine = Engine::new_gpu().unwrap();
        let config = TiledCameraConfig {
            width: 7,
            height: 5,
            ..Default::default()
        };
        let usage = CameraStorageUsage::for_dimensions(7, 5, 3).unwrap();
        let limits = TiledCameraLimits {
            max_storage_bytes: usage.total_bytes,
            ..Default::default()
        };
        let camera = TiledCamera::new_with_limits(&engine, config, 3, limits).unwrap();
        assert_eq!(camera.storage_usage(), usage);
        let rays = crate::RayStorageUsage::for_capacity(usage.pixels).unwrap();
        let buffers = [
            camera.poses.device_buffer().unwrap(),
            camera.motions.device_buffer().unwrap(),
            camera.empty_color.device_buffer().unwrap(),
            camera.empty_mask.device_buffer().unwrap(),
            camera.depth.device_buffer().unwrap(),
            camera.color.device_buffer().unwrap(),
            camera.normal.device_buffer().unwrap(),
            camera.albedo.device_buffer().unwrap(),
            camera.shape_index.device_buffer().unwrap(),
            camera.hdr_color.device_buffer().unwrap(),
        ];
        let allocated = buffers.iter().map(|b| b.size()).sum::<u64>();
        assert_eq!(
            allocated + rays.device_bytes + usage.aperture_device_bytes,
            usage.device_bytes
        );
        let host = size_of_val(camera.poses.host().unwrap())
            + size_of_val(camera.motions.host().unwrap())
            + size_of_val(camera.empty_color.host().unwrap())
            + size_of_val(camera.empty_mask.host().unwrap())
            + size_of_val(camera.depth.host().unwrap())
            + size_of_val(camera.color.host().unwrap())
            + size_of_val(camera.normal.host().unwrap())
            + size_of_val(camera.albedo.host().unwrap())
            + size_of_val(camera.shape_index.host().unwrap())
            + size_of_val(camera.hdr_color.host().unwrap())
            + camera.pose_upload.capacity() * size_of::<<Transform as BufferElement>::Gpu>()
            + camera.motion_upload.capacity() * size_of::<<Vec3 as BufferElement>::Gpu>()
            + size_of_val(camera.worlds.as_slice());
        assert_eq!(host as u64 + rays.host_bytes, usage.host_bytes);
        let aperture = CameraAccumulateKernel::new(
            engine.device().unwrap(),
            camera.color.device_buffer().unwrap(),
            [7, 5, 3],
        )
        .unwrap();
        assert_eq!(aperture.storage_bytes(), usage.aperture_device_bytes);

        let mut shadowed = config;
        shadowed.lights.as_mut_slice()[0].cast_shadows = true;
        assert!(TiledCamera::new_with_limits(&engine, shadowed, 3, limits).is_err());
        let mut plain = TiledCamera::new_with_limits(&engine, config, 3, limits).unwrap();
        assert!(plain.set_config(shadowed).is_err());
        let limits = TiledCameraLimits {
            max_storage_bytes: usage.with_shadows_bytes(),
            ..Default::default()
        };
        let mut camera = TiledCamera::new_with_limits(&engine, shadowed, 3, limits).unwrap();
        assert!(
            camera
                .prepare_shadows(&engine, usage.pixels as usize)
                .unwrap()
        );
        let shadow = camera.shadow.as_ref().unwrap();
        let mask = shadow.mask.device_buffer().unwrap().size();
        assert_eq!(mask + rays.device_bytes, usage.shadow_device_bytes);
        let mask = size_of_val(shadow.mask.host().unwrap()) as u64;
        assert_eq!(mask + rays.host_bytes, usage.shadow_host_bytes);
    }

    #[test]
    fn invalid_camera_parameters_are_rejected_before_allocation() {
        let config = TiledCameraConfig::default();
        assert!(validate_config(&config).is_ok());
        for value in [f32::NAN, f32::INFINITY, -1.0, 0.0, std::f32::consts::PI] {
            assert!(
                validate_config(&TiledCameraConfig {
                    fov_y_radians: value,
                    ..config
                })
                .is_err()
            );
        }
        for value in [f32::NAN, f32::INFINITY, -1.0, 0.0] {
            assert!(
                validate_config(&TiledCameraConfig {
                    max_distance: value,
                    ..config
                })
                .is_err()
            );
        }
        for samples in [0, 1, 1024, 1025, u32::MAX] {
            let cfg = TiledCameraConfig {
                optics: PhysicalOptics {
                    aperture_samples: samples,
                    ..config.optics
                },
                ..config
            };
            assert_eq!(validate_config(&cfg).is_ok(), samples <= 1024);
        }
        assert!(
            validate_config(&TiledCameraConfig {
                channels: CameraChannels(CameraChannels::ALL.0 + 1),
                ..config
            })
            .is_err()
        );
        assert!(
            validate_config(&TiledCameraConfig {
                ambient: Vec3::splat(f64::MAX),
                ..config
            })
            .is_err()
        );
    }

    #[test]
    fn camera_dimensions_are_checked_before_allocation() {
        let limits = wgpu::Limits::default();
        assert_eq!(
            checked_pixel_count(640, 480, 4, &limits).unwrap(),
            1_228_800
        );
        for (width, height, cameras) in [
            (u32::MAX, 2, 1),
            (1, 1, usize::MAX),
            (65_536, 65_536, 1),
            (8192, 8192, 4),
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
        ] {
            assert!(checked_pixel_count(width, height, cameras, &limits).is_err());
        }
        let dispatch_limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 1,
            ..limits
        };
        assert!(checked_pixel_count(9, 1, 1, &dispatch_limits).is_err());
        assert!(checked_pixel_count(1, 9, 1, &dispatch_limits).is_err());
        assert!(checked_pixel_count(1, 1, 2, &dispatch_limits).is_err());
    }
}
