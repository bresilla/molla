//! Tight and loose 2D boxes, occlusion ratios and 3D bounds of labelled shapes.

use super::{
    MAX_APERTURE_SAMPLES, TiledCamera, checked_pixel_count, sample_rays, upload_motions,
    upload_poses,
};
use crate::ShapeLabel;
use crate::scene::SensorScene;
use molla_compute::Engine;
use molla_core::{Error, Result};
use molla_math::{Real, Transform, Vec3};
use molla_sim::State;
use molla_storage::{Buffer, BufferUsage};

/// Inclusive pixel rectangle and the number of pixels it counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelBox {
    pub x_min: u32,
    pub y_min: u32,
    pub x_max: u32,
    pub y_max: u32,
    pub pixels: u32,
}

/// Shape-frame bounds of a finite shape and the shape frame's world pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Box3D {
    pub min: Vec3,
    pub max: Vec3,
    pub pose: Transform,
}

impl Box3D {
    /// World corners, `x` varying fastest, then `y`, then `z`.
    pub fn corners(&self) -> [Vec3; 8] {
        std::array::from_fn(|i| {
            let pick = |bit: usize, lo: Real, hi: Real| if i & bit == 0 { lo } else { hi };
            self.pose.transform_point(Vec3::new(
                pick(1, self.min.x, self.max.x),
                pick(2, self.min.y, self.max.y),
                pick(4, self.min.z, self.max.z),
            ))
        })
    }
}

/// Boxes of one labelled shape in one camera of the batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapeBoxes {
    pub camera: u32,
    pub shape_id: u32,
    pub class_id: u32,
    /// Pixels whose nearest surface is the shape (Isaac `bounding_box_2d_tight`).
    pub tight: Option<PixelBox>,
    /// Pixels whose ray meets the shape at all, hidden or not (Isaac `bounding_box_2d_loose`).
    /// Only model shapes have one; deformable and particle-cloud ids have tight boxes alone.
    pub loose: Option<PixelBox>,
    /// `None` for planes and for deformable and particle-cloud ids.
    pub box3d: Option<Box3D>,
}

impl ShapeBoxes {
    /// Hidden fraction of the shape's footprint in the image: 0 fully visible, 1 fully hidden.
    /// `None` when no pixel ray meets the shape.
    pub fn occlusion_ratio(&self) -> Option<Real> {
        let loose = self.loose?;
        let visible = self.tight.map_or(0, |b| b.pixels);
        Some((1.0 - Real::from(visible) / Real::from(loose.pixels)).clamp(0.0, 1.0))
    }
}

const WORDS: usize = 10;

impl TiledCamera {
    /// Boxes of every label in every camera at the current camera and body poses, from one
    /// trace of the pinhole sample: tight and loose 2D boxes, the occlusion ratio between
    /// them, and the shape-frame 3D bounds with the device body poses. Pixels outside the
    /// image never count, so a shape cut by the image border is not occluded by it. Labels
    /// name distinct scene shape ids. Blocks until the results are read back.
    pub fn annotate_boxes(
        &mut self,
        engine: &Engine,
        scene: &SensorScene,
        state: &State,
        labels: &[ShapeLabel],
    ) -> Result<Vec<ShapeBoxes>> {
        self.check_engine(engine)?;
        scene.check_engine(engine)?;
        self.health.check()?;
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("camera boxes: no GPU queue".into()))?
            .clone();
        let device = self.device.clone();
        let pixels = checked_pixel_count(
            self.config.width,
            self.config.height,
            self.num_cameras as usize,
            &device.limits(),
        )?;
        if state.body_q.len() != scene.model.body_count {
            return Err(Error::Solver(
                "camera boxes: state/model body counts differ".into(),
            ));
        }
        let ids = scene.shape_id_count();
        let mut label_of = vec![u32::MAX; ids.max(1)];
        for (k, label) in labels.iter().enumerate() {
            let slot = label_of.get_mut(label.shape_id as usize);
            match slot {
                Some(slot) if *slot == u32::MAX && (label.shape_id as usize) < ids => {
                    *slot = k as u32;
                }
                _ => {
                    return Err(Error::Solver(
                        "camera boxes: labels must name distinct scene shape ids".into(),
                    ));
                }
            }
        }
        if labels.is_empty() {
            return Ok(Vec::new());
        }
        let limit = device.limits().max_storage_buffer_binding_size;
        let records = (self.num_cameras as usize)
            .checked_mul(labels.len())
            .filter(|&n| (n as u64).saturating_mul(WORDS as u64 * 4) <= limit)
            .ok_or_else(|| Error::Solver("camera boxes: too many labels".into()))?;
        let empty = [u32::MAX, u32::MAX, 0, 0, 0];
        let mut boxes = Buffer::from_vec(empty.repeat(2 * records), BufferUsage::StorageReadWrite);
        let mut map = Buffer::from_vec(label_of, BufferUsage::Storage);
        let mut bodies = Buffer::from_vec(
            vec![Transform::IDENTITY; state.body_q.len().max(1)],
            BufferUsage::StorageReadWrite,
        );
        for buffer in [&mut boxes, &mut map] {
            buffer.ensure_device(&device)?;
            buffer.upload(&queue)?;
        }
        bodies.ensure_device(&device)?;
        bodies.upload(&queue)?;

        self.raycaster.preflight_rebuild(scene)?;
        if scene.model.body_count != 0 {
            state.body_q.device_buffer_for(&device)?;
        }
        upload_poses(&mut self.poses, &mut self.pose_upload, &self.worlds, &queue)?;
        upload_motions(
            &mut self.motions,
            &mut self.motion_upload,
            &mut self.motions_dirty,
            &queue,
        )?;
        if self.rays_bindings.is_none() {
            let hits = self.raycaster.device_hits(pixels);
            self.rays_bindings = Some(self.rays_kernel.prepare(
                &device,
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
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::camera boxes"),
        });
        self.rays_kernel.encode_prepared(
            &queue,
            &mut encoder,
            self.rays_bindings.as_ref().expect("prepared camera rays"),
            0,
            sample_rays(&self.config, self.num_cameras, 0, self.config.samples()),
        )?;
        let max_distance = self.config.max_distance as Real;
        self.raycaster.encode_camera_sample(
            engine,
            &mut encoder,
            &scene.model,
            state,
            pixels,
            max_distance,
            Some(scene),
            0,
        )?;
        self.raycaster.encode_footprints(
            engine,
            &mut encoder,
            scene,
            state,
            pixels,
            max_distance,
            [map.device_buffer_current()?, boxes.device_buffer_current()?],
            [
                self.config.width,
                self.config.height,
                labels.len() as u32,
                ids.max(1) as u32,
            ],
        )?;
        if scene.model.body_count != 0 {
            let source = state.body_q.device_buffer_current()?;
            encoder.copy_buffer_to_buffer(
                source,
                0,
                bodies.device_buffer_current()?,
                0,
                source.size(),
            );
        }
        queue.submit([encoder.finish()]);
        self.dispatch_stats.submissions += 1;
        self.dispatch_stats.ray_passes += 1;
        self.dispatch_stats.trace_passes += 1;
        boxes.mark_device_dirty();
        bodies.mark_device_dirty();
        boxes.download(&device, &queue)?;
        bodies.download(&device, &queue)?;
        self.health.check()?;

        let words = boxes.host()?;
        let poses = bodies.host()?;
        let model = &scene.model;
        let shape_body = model.shape_body.host()?;
        let shape_pose = model.shape_transform.host()?;
        let box3d = |shape: usize| {
            let (min, max) = crate::scene_acceleration::shape_bounds(model, shape)?;
            let local = shape_pose[shape];
            let pose = match usize::try_from(shape_body[shape]) {
                Ok(body) => poses[body].compose(&local),
                Err(_) => local,
            };
            Some(Box3D { min, max, pose })
        };
        let pixel_box = |w: &[u32]| {
            (w[4] != 0).then(|| PixelBox {
                x_min: w[0],
                y_min: w[1],
                x_max: w[2],
                y_max: w[3],
                pixels: w[4],
            })
        };
        let mut out = Vec::with_capacity(records);
        for camera in 0..self.num_cameras {
            for (k, label) in labels.iter().enumerate() {
                let start = (camera as usize * labels.len() + k) * WORDS;
                let record = &words[start..start + WORDS];
                out.push(ShapeBoxes {
                    camera,
                    shape_id: label.shape_id,
                    class_id: label.class_id,
                    tight: pixel_box(&record[..5]),
                    loose: pixel_box(&record[5..]),
                    box3d: box3d(label.shape_id as usize),
                });
            }
        }
        Ok(out)
    }
}
