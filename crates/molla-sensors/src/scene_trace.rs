//! Reusable shared-command scene refits and closest-hit traversal.

use crate::{
    SceneAcceleration, SceneRebuildPolicy, SceneStamp, SceneTree, SensorScene,
    dispatch::BindingsCache, scene_deformable::DeformableTrace,
};
use molla_compute::Engine;
use molla_core::Result;
use molla_kernels::{
    SceneFootprintBindings, SceneFootprintKernel, SceneRebuildKernel, SceneTraceBindings,
    SceneTraceKernel,
};
use molla_sim::State;

pub(crate) struct SceneTrace {
    pub stamp: SceneStamp,
    acceleration: SceneAcceleration,
    kernel: SceneTraceKernel,
    bindings: BindingsCache<SceneTraceBindings>,
    rebuild: Option<SceneRebuildKernel>,
    interval: u32,
    deformable: Option<DeformableTrace>,
    footprint: Option<(SceneFootprintKernel, BindingsCache<SceneFootprintBindings>)>,
}

/// Sensor masks per shape id. No mask is read in a scene without shapes, so any buffer serves there.
fn masks(scene: &SensorScene) -> Result<&wgpu::Buffer> {
    scene.masks().device_buffer_or(&scene.geometry.shapes)
}

impl SceneTrace {
    pub fn new(
        engine: &Engine,
        scene: &SensorScene,
        state: &State,
        policy: SceneRebuildPolicy,
    ) -> Result<Self> {
        let seeds = state
            .body_q
            .host()
            .ok()
            .filter(|poses| poses.len() == scene.model.body_count);
        let acceleration = SceneAcceleration::new(engine, scene, seeds, Default::default())?;
        acceleration.preflight(engine, scene, state)?;
        let storage = policy.check(
            acceleration.storage().leaves,
            &engine.device().expect("checked engine").limits(),
        )?;
        let rebuild = if storage.device_bytes != 0 {
            Some(match policy.tree {
                SceneTree::Halves => {
                    acceleration.query_rebuild_kernel(policy.quality_ratio_percent)?
                }
                SceneTree::Gaps => acceleration.split_rebuild_kernel()?,
            })
        } else {
            None
        };
        debug_assert_eq!(
            rebuild.as_ref().map_or(0, SceneRebuildKernel::device_bytes),
            storage.device_bytes
        );
        let device = engine.device().expect("checked engine");
        let kernel = SceneTraceKernel::new(device)?;
        let deformable = DeformableTrace::new(device, scene, state)?;
        Ok(Self {
            stamp: scene.stamp(),
            acceleration,
            kernel,
            bindings: BindingsCache::with_capacity(128),
            rebuild,
            interval: policy.interval,
            deformable,
            footprint: None,
        })
    }

    pub fn check_policy(&self, policy: SceneRebuildPolicy, limits: &wgpu::Limits) -> Result<()> {
        policy.check(self.acceleration.storage().leaves, limits)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        engine: &Engine,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SensorScene,
        state: &State,
        outputs: &[wgpu::Buffer],
        count: u32,
        max_distance: f32,
        refresh_bounds: bool,
        until_rebuild: &mut u32,
        view_mask: u32,
        counting: bool,
    ) -> Result<(u64, u64, u64, bool, bool)> {
        self.acceleration.preflight(engine, scene, state)?;
        let before = self.acceleration.stats();
        if refresh_bounds {
            self.acceleration
                .encode_with(encoder, state, self.rebuild.as_ref())?;
        }
        let mut rebuilt = false;
        let mut quality_checked = false;
        let mut rebuild_dispatches = 0;
        if let Some(rebuild) = &self.rebuild {
            if *until_rebuild == 0 {
                rebuild_dispatches += rebuild.encode(encoder);
                self.acceleration
                    .encode_with(encoder, state, self.rebuild.as_ref())?;
                rebuild_dispatches += rebuild.finish_quality(encoder);
                *until_rebuild = self.interval - 1;
                quality_checked = rebuild.quality_state().is_some();
                rebuilt = !quality_checked;
            } else {
                *until_rebuild -= 1;
            }
        }
        let after = self.acceleration.stats();
        let [topology, lower, upper, poses] = self.acceleration.trace_buffers(state)?;
        let geometry = &scene.geometry;
        let buffers = [
            &geometry.shapes,
            &geometry.meshes,
            topology,
            lower,
            upper,
            poses,
            &outputs[0],
            &outputs[1],
            &outputs[2],
            &outputs[3],
            &outputs[4],
            &outputs[5],
            masks(scene)?,
        ];
        let parameters = [
            count,
            max_distance.to_bits(),
            self.acceleration
                .storage()
                .nodes
                .checked_sub(1)
                .unwrap_or(u32::MAX),
            geometry.plane_offset,
            geometry.plane_count,
            view_mask,
            u32::from(counting),
            0,
        ];
        let (bindings, prepared) = self.bindings.get_or_prepare(
            |b| b.matches(buffers, parameters),
            || {
                self.kernel.prepare(
                    engine.device().expect("checked engine"),
                    buffers,
                    parameters,
                )
            },
        );
        self.kernel.encode(encoder, bindings);
        let (overlay, overlay_prepared) = match &mut self.deformable {
            Some(trace) => trace.encode(
                engine.device().expect("checked engine"),
                encoder,
                scene,
                state,
                outputs,
                count,
                max_distance,
                refresh_bounds,
                view_mask,
            )?,
            None => (0, 0),
        };
        Ok((
            1 + overlay + after.kernel_dispatches - before.kernel_dispatches + rebuild_dispatches,
            u64::from(prepared) + overlay_prepared,
            after.binding_preparations - before.binding_preparations,
            rebuilt,
            quality_checked,
        ))
    }
}

impl SceneTrace {
    /// Grow the pixel boxes of labelled shapes from rays and nearest hits a camera traced
    /// earlier in `encoder` through this scene; `rays` are origins, directions and hit shapes,
    /// `boxes` the label map and box words, `frame` width, height, label count and map length.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_footprint(
        &mut self,
        engine: &Engine,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SensorScene,
        state: &State,
        rays: [&wgpu::Buffer; 3],
        boxes: [&wgpu::Buffer; 2],
        count: u32,
        max_distance: f32,
        view_mask: u32,
        frame: [u32; 4],
    ) -> Result<u64> {
        let device = engine.device().expect("checked engine");
        if self.footprint.is_none() {
            self.footprint = Some((SceneFootprintKernel::new(device)?, BindingsCache::new()));
        }
        let (kernel, cache) = self.footprint.as_mut().expect("footprint kernel");
        let [topology, lower, upper, poses] = self.acceleration.trace_buffers(state)?;
        let geometry = &scene.geometry;
        let buffers = [
            &geometry.shapes,
            &geometry.meshes,
            topology,
            lower,
            upper,
            poses,
            rays[0],
            rays[1],
            rays[2],
            masks(scene)?,
            boxes[0],
            boxes[1],
        ];
        let root = self
            .acceleration
            .storage()
            .nodes
            .checked_sub(1)
            .unwrap_or(u32::MAX);
        let parameters = [
            count,
            max_distance.to_bits(),
            root,
            geometry.plane_offset,
            geometry.plane_count,
            view_mask,
            0,
            0,
            frame[0],
            frame[1],
            frame[2],
            frame[3],
        ];
        let (bindings, prepared) = cache.get_or_prepare(
            |b| b.matches(buffers, parameters),
            || kernel.prepare(device, buffers, parameters),
        );
        kernel.encode(encoder, bindings);
        Ok(u64::from(prepared))
    }
}
