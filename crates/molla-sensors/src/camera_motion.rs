//! Per-pixel motion vectors and body ids of camera hits, with the poses of the previous
//! frame kept on the device.

use crate::dispatch::BindingsCache;
use molla_core::{Error, Result};
use molla_kernels::{CameraMotionBindings, CameraMotionKernel, CameraMotionParams};
use molla_math::{Real, Transform};
use molla_sim::{Model, State};
use molla_storage::{Buffer, BufferElement, BufferUsage};

/// Body id of a hit on a surface without a body: world-fixed shapes, deformables and
/// particle clouds. Misses and invalid frames use the shape-index sentinels.
pub const WORLD_BODY_ID: u32 = u32::MAX - 2;

/// Image motion of the surface point seen in one pixel since the camera's previous frame, in
/// pixels: its previous image position minus its current one, columns to the right and rows
/// downward, so a surface moving left or up in the image reads positive. NaN when undefined.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MotionVector {
    pub x: Real,
    pub y: Real,
}

impl MotionVector {
    pub fn is_defined(&self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

impl BufferElement for MotionVector {
    type Gpu = [f32; 2];
    fn to_gpu(&self) -> Self::Gpu {
        [self.x as f32, self.y as f32]
    }
    fn from_gpu(gpu: &Self::Gpu) -> Self {
        Self {
            x: Real::from(gpu[0]),
            y: Real::from(gpu[1]),
        }
    }
}

/// Owned motion and body-id outputs of the raw dispatch path.
pub(crate) struct MotionOutputs {
    pub(crate) motion: Buffer<MotionVector>,
    pub(crate) body: Buffer<u32>,
}

impl MotionOutputs {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, pixels: usize) -> Result<Self> {
        let undefined = MotionVector {
            x: Real::NAN,
            y: Real::NAN,
        };
        let mut motion = Buffer::from_vec(
            crate::host_arrays::filled(pixels, undefined)?,
            BufferUsage::StorageReadWrite,
        );
        let mut body = Buffer::from_vec(
            crate::host_arrays::filled(pixels, u32::MAX)?,
            BufferUsage::StorageReadWrite,
        );
        motion.ensure_device(device)?;
        body.ensure_device(device)?;
        motion.upload(queue)?;
        body.upload(queue)?;
        Ok(Self { motion, body })
    }

    /// Host and device bytes of both outputs.
    pub(crate) fn bytes(pixels: u64) -> (u64, u64) {
        let host = size_of::<MotionVector>() + size_of::<u32>();
        let device = size_of::<<MotionVector as BufferElement>::Gpu>() + size_of::<u32>();
        (pixels * host as u64, pixels * device as u64)
    }
}

/// The motion kernel with copies of the camera and body poses of the previous frame.
pub(crate) struct MotionPass {
    kernel: CameraMotionKernel,
    bindings: BindingsCache<CameraMotionBindings>,
    previous_poses: wgpu::Buffer,
    previous_bodies: wgpu::Buffer,
    placeholder: wgpu::Buffer,
    body_bytes: u64,
    primed: bool,
    pub(crate) outputs: Option<MotionOutputs>,
}

const POSE_BYTES: u64 = size_of::<<Transform as BufferElement>::Gpu>() as u64;

fn pose_buffer(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(POSE_BYTES),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }
    )
}

impl MotionPass {
    pub(crate) fn new(device: &wgpu::Device, cameras: u32) -> Self {
        Self {
            kernel: CameraMotionKernel::new(device),
            bindings: BindingsCache::new(),
            previous_poses: pose_buffer(
                device,
                "molla::camera previous poses",
                u64::from(cameras) * POSE_BYTES,
            ),
            previous_bodies: pose_buffer(device, "molla::camera previous bodies", POSE_BYTES),
            placeholder: pose_buffer(device, "molla::camera motion placeholder", POSE_BYTES),
            body_bytes: 0,
            primed: false,
            outputs: None,
        }
    }

    /// Start the next motion frame from the poses it is rendered with.
    pub(crate) fn reset(&mut self) {
        self.primed = false;
    }

    /// Motion and body ids of the hits in `hit_shape` and `hit_point` into `outputs`, or the
    /// owned outputs, then keep the current camera and body poses for the next frame. The first
    /// frame after a reset has zero motion.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        model: &Model,
        state: &State,
        hits: [&wgpu::Buffer; 2],
        poses: &wgpu::Buffer,
        outputs: Option<[&wgpu::Buffer; 2]>,
        params: CameraMotionParams,
    ) -> Result<u64> {
        let outputs = match outputs {
            Some(outputs) => outputs,
            None => {
                let owned = self
                    .outputs
                    .as_ref()
                    .ok_or_else(|| Error::Solver("camera motion: outputs not allocated".into()))?;
                [
                    owned.motion.device_buffer_current()?,
                    owned.body.device_buffer_current()?,
                ]
            }
        };
        let body_bytes = state.body_q.len() as u64 * POSE_BYTES;
        if body_bytes != self.body_bytes {
            self.previous_bodies = pose_buffer(device, "molla::camera previous bodies", body_bytes);
            self.body_bytes = body_bytes;
            self.primed = false;
        }
        let bodies = if body_bytes == 0 {
            &self.placeholder
        } else {
            state.body_q.device_buffer_current()?
        };
        let shape_body = if params.shape_count == 0 {
            &self.placeholder
        } else {
            model.shape_body.device_buffer_current()?
        };
        if poses.size() != self.previous_poses.size() {
            return Err(Error::Solver("camera motion: pose count changed".into()));
        }
        let keep = |encoder: &mut wgpu::CommandEncoder| {
            encoder.copy_buffer_to_buffer(poses, 0, &self.previous_poses, 0, poses.size());
            if body_bytes != 0 {
                encoder.copy_buffer_to_buffer(bodies, 0, &self.previous_bodies, 0, body_bytes);
            }
        };
        if !self.primed {
            keep(encoder);
        }
        let buffers = [
            hits[0],
            hits[1],
            shape_body,
            bodies,
            &self.previous_bodies,
            poses,
            &self.previous_poses,
            outputs[0],
            outputs[1],
        ];
        let (bindings, prepared) = self.bindings.try_get_or_prepare(
            |bindings| bindings.matches(buffers),
            || self.kernel.prepare(device, buffers),
        )?;
        self.kernel
            .encode_prepared(queue, encoder, bindings, params)?;
        keep(encoder);
        self.primed = true;
        Ok(u64::from(prepared))
    }
}
