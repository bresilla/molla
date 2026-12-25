//! Particle-driven scene layer: soft-surface triangles (cloth and tet-mesh boundaries) and
//! particles outside any soft surface as spheres, traced against live `State::particle_q`
//! after the rigid scene, and particle clouds of caller-owned position buffers.

use crate::SensorScene;
use crate::dispatch::BindingsCache;
use molla_core::{Error, Result};
use molla_kernels::{
    DeformableCounts, SceneDeformableBindings, SceneDeformableKernel, deformable_bounds_len,
};
use molla_sim::{INVALID_VERT, Model, State};
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Shape ids the layer appends after the model shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeformableShapes {
    /// Soft surface `k` of `Model::soft_surfaces` reports shape id `first_surface + k`.
    pub first_surface: u32,
    pub surface_count: u32,
    /// Shape id shared by every particle outside a soft surface, when there is one.
    pub particles: Option<u32>,
}

impl DeformableShapes {
    pub fn id_count(&self) -> u32 {
        self.surface_count + u32::from(self.particles.is_some())
    }

    pub fn contains(&self, shape: u32) -> bool {
        shape >= self.first_surface && shape - self.first_surface < self.id_count()
    }
}

pub(crate) struct DeformableGeometry {
    pub shapes: DeformableShapes,
    tris: wgpu::Buffer,
    spheres: wgpu::Buffer,
    worlds: wgpu::Buffer,
    tri_count: u32,
    sphere_count: u32,
    particle_count: usize,
}

fn world_storage(device: &wgpu::Device, worlds: &[i32]) -> wgpu::Buffer {
    let contents: &[i32] = if worlds.is_empty() { &[-1] } else { worlds };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("molla::scene deformable worlds"),
        contents: bytemuck::cast_slice(contents),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn storage(device: &wgpu::Device, label: &str, words: &[[u32; 4]]) -> wgpu::Buffer {
    let contents: &[[u32; 4]] = if words.is_empty() { &[[0; 4]] } else { words };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(contents),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

impl DeformableGeometry {
    /// `None` when the model has no soft-surface triangle and no free particle.
    pub fn new(device: &wgpu::Device, source: &Model, first_id: u32) -> Result<Option<Self>> {
        let n = source.particle_count;
        let invalid = || Error::Build("sensor scene: soft surface out of particle range".into());
        let mut covered = vec![false; n];
        let mut tris = Vec::new();
        for (k, surface) in source.soft_surfaces.iter().enumerate() {
            let id = first_id + k as u32;
            let first = surface.vertex_offset as usize;
            covered
                .get_mut(first..first + surface.vertex_count as usize)
                .ok_or_else(invalid)?
                .fill(true);
            let first = surface.tri_offset as usize;
            let slice = source
                .soft_surface_tris
                .get(first..first + surface.tri_count as usize)
                .ok_or_else(invalid)?;
            for tri in slice.iter().filter(|tri| !tri.contains(&INVALID_VERT)) {
                if tri.iter().any(|&v| v as usize >= n) {
                    return Err(invalid());
                }
                tris.push([tri[0], tri[1], tri[2], id]);
            }
        }
        let surface_count = u32::try_from(source.soft_surfaces.len())
            .map_err(|_| Error::Build("sensor scene: too many soft surfaces".into()))?;
        let particle_id = first_id + surface_count;
        let radii = if n == 0 {
            &[][..]
        } else {
            source.particle_radius.host()?
        };
        let world_of = if n == 0 {
            &[][..]
        } else {
            source.particle_world.host()?
        };
        let spheres: Vec<[u32; 4]> = (0..n)
            .filter(|&p| !covered[p] && radii.get(p).is_some_and(|&r| r > 0.0 && r.is_finite()))
            .map(|p| [p as u32, particle_id, (radii[p] as f32).to_bits(), 0])
            .collect();
        if tris.is_empty() && spheres.is_empty() {
            return Ok(None);
        }
        let particle_world = |p: u32| world_of.get(p as usize).copied().unwrap_or(-1).max(-1);
        let worlds: Vec<i32> = tris
            .iter()
            .map(|tri| particle_world(tri[0]))
            .chain(spheres.iter().map(|sphere| particle_world(sphere[0])))
            .collect();
        let too_many = |_| Error::Build("sensor scene: too many deformable primitives".into());
        Ok(Some(Self {
            shapes: DeformableShapes {
                first_surface: first_id,
                surface_count,
                particles: (!spheres.is_empty()).then_some(particle_id),
            },
            tri_count: u32::try_from(tris.len()).map_err(too_many)?,
            sphere_count: u32::try_from(spheres.len()).map_err(too_many)?,
            tris: storage(device, "molla::scene deformable tris", &tris),
            spheres: storage(device, "molla::scene deformable spheres", &spheres),
            worlds: world_storage(device, &worlds),
            particle_count: n,
        }))
    }

    pub fn device_bytes(&self) -> u64 {
        self.tris.size() + self.spheres.size() + self.worlds.size()
    }

    pub fn preflight(&self, device: &Arc<wgpu::Device>, state: &State) -> Result<()> {
        if state.particle_q.len() != self.particle_count {
            return Err(Error::Solver(
                "sensor scene: state/model particle counts differ".into(),
            ));
        }
        state.particle_q.device_buffer_for(device)?;
        Ok(())
    }
}

/// Spheres of one radius at the first `count` `vec4<f32>` positions (xyz, w ignored) of a
/// storage buffer on the scene's device, such as the particles of a granular world.
/// The spheres belong to `world`, -1 sharing them with every world.
#[derive(Debug, Clone)]
pub struct ParticleCloud {
    pub positions: wgpu::Buffer,
    pub count: u32,
    pub radius: f32,
    pub world: i32,
}

impl ParticleCloud {
    pub(crate) fn validate(&self) -> Result<()> {
        if !(self.radius > 0.0 && self.radius.is_finite()) {
            return Err(Error::Build(
                "particle cloud: radius must be positive and finite".into(),
            ));
        }
        if !(-1..=crate::MAX_RAY_WORLD).contains(&self.world) {
            return Err(Error::Build(format!(
                "particle cloud: world must lie in -1..={}",
                crate::MAX_RAY_WORLD
            )));
        }
        if !self.positions.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err(Error::Build(
                "particle cloud: positions need STORAGE usage".into(),
            ));
        }
        if u64::from(self.count) * 16 > self.positions.size() {
            return Err(Error::Build(format!(
                "particle cloud: {} positions exceed a {} byte buffer",
                self.count,
                self.positions.size()
            )));
        }
        Ok(())
    }
}

fn bounds_buffer(device: &wgpu::Device, label: &str, tris: u32, spheres: u32) -> wgpu::Buffer {
    let len = deformable_bounds_len(tris, spheres);
    molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(len.max(1)) * 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }
    )
}

/// Bounds scratch of one particle-cloud slot, sized for `capacity` particles.
struct CloudScratch {
    bounds: Option<wgpu::Buffer>,
    capacity: u32,
    bindings: BindingsCache<SceneDeformableBindings>,
}

/// Per-trace bounds scratch and prepared bindings of the deformable layer and the
/// particle-cloud slots of a scene.
pub(crate) struct DeformableTrace {
    kernel: SceneDeformableKernel,
    layer: Option<wgpu::Buffer>,
    bindings: BindingsCache<SceneDeformableBindings>,
    clouds: Vec<CloudScratch>,
    empty: wgpu::Buffer,
}

#[allow(clippy::too_many_arguments)]
fn overlay(
    kernel: &SceneDeformableKernel,
    cache: &mut BindingsCache<SceneDeformableBindings>,
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    sources: [&wgpu::Buffer; 5],
    bounds: &wgpu::Buffer,
    outputs: &[wgpu::Buffer],
    counts: &DeformableCounts,
    refresh_bounds: bool,
) -> (u64, u64) {
    let buffers = [
        sources[0],
        sources[1],
        sources[2],
        sources[3],
        &outputs[0],
        &outputs[1],
        bounds,
        &outputs[2],
        &outputs[3],
        &outputs[4],
        &outputs[5],
        sources[4],
    ];
    let (bindings, prepared) = cache.get_or_prepare(
        |b| b.matches(buffers, counts),
        || kernel.prepare(device, buffers, counts),
    );
    (
        kernel.encode(encoder, bindings, refresh_bounds),
        u64::from(prepared),
    )
}

impl DeformableTrace {
    /// `None` when the scene has neither a deformable layer nor particle-cloud slots.
    pub fn new(
        device: &Arc<wgpu::Device>,
        scene: &SensorScene,
        state: &State,
    ) -> Result<Option<Self>> {
        if scene.deformable.is_none() && scene.particle_cloud_slots() == 0 {
            return Ok(None);
        }
        let layer = match &scene.deformable {
            Some(geometry) => {
                geometry.preflight(device, state)?;
                Some(bounds_buffer(
                    device,
                    "molla::scene deformable bounds",
                    geometry.tri_count,
                    geometry.sphere_count,
                ))
            }
            None => None,
        };
        let clouds = (0..scene.particle_cloud_slots())
            .map(|_| CloudScratch {
                bounds: None,
                capacity: 0,
                bindings: BindingsCache::with_capacity(8),
            })
            .collect();
        Ok(Some(Self {
            kernel: SceneDeformableKernel::new(device)?,
            layer,
            bindings: BindingsCache::with_capacity(32),
            clouds,
            empty: storage(device, "molla::scene particle cloud placeholder", &[]),
        }))
    }

    /// Overlay `outputs` (origin, direction, distance, shape, point, normal) with the
    /// deformable layer and every set particle cloud whose shape shares a bit of `view_mask`;
    /// returns dispatches and binding preparations. Cloud bounds are refreshed on every call.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &Arc<wgpu::Device>,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SensorScene,
        state: &State,
        outputs: &[wgpu::Buffer],
        count: u32,
        max_distance: f32,
        refresh_bounds: bool,
        view_mask: u32,
    ) -> Result<(u64, u64)> {
        let masks = scene.masks().device_buffer_current()?;
        let mut totals = (0, 0);
        let mut add = |(d, p): (u64, u64)| {
            totals.0 += d;
            totals.1 += p;
        };
        if let (Some(geometry), Some(bounds)) = (&scene.deformable, &self.layer) {
            geometry.preflight(device, state)?;
            let particles = state.particle_q.device_buffer_for(device)?;
            let counts = DeformableCounts {
                rays: count,
                max_distance,
                tris: geometry.tri_count,
                spheres: geometry.sphere_count,
                cloud: None,
                view_mask,
            };
            add(overlay(
                &self.kernel,
                &mut self.bindings,
                device,
                encoder,
                [
                    particles,
                    &geometry.tris,
                    &geometry.spheres,
                    &geometry.worlds,
                    masks,
                ],
                bounds,
                outputs,
                &counts,
                refresh_bounds,
            ));
        }
        for (slot, scratch) in self.clouds.iter_mut().enumerate() {
            let Some(cloud) = scene.particle_cloud(slot as u32) else {
                continue;
            };
            if cloud.count == 0 {
                continue;
            }
            if scratch.bounds.is_none() || scratch.capacity < cloud.count {
                let capacity = u32::try_from(cloud.positions.size() / 16).unwrap_or(u32::MAX);
                scratch.bounds = Some(bounds_buffer(
                    device,
                    "molla::scene particle cloud bounds",
                    0,
                    capacity,
                ));
                scratch.capacity = capacity;
            }
            let shape = scene
                .particle_cloud_shape(slot as u32)
                .expect("cloud slot in range");
            let counts = DeformableCounts {
                rays: count,
                max_distance,
                tris: 0,
                spheres: cloud.count,
                cloud: Some((shape, cloud.radius, cloud.world)),
                view_mask,
            };
            add(overlay(
                &self.kernel,
                &mut scratch.bindings,
                device,
                encoder,
                [
                    &cloud.positions,
                    &self.empty,
                    &self.empty,
                    &self.empty,
                    masks,
                ],
                scratch.bounds.as_ref().expect("allocated cloud bounds"),
                outputs,
                &counts,
                true,
            ));
        }
        Ok(totals)
    }
}
