//! Particle-driven scene layer: soft-surface triangles (cloth and tet-mesh boundaries) and
//! particles outside any soft surface as spheres, traced against live `State::particle_q`
//! after the rigid scene.

use crate::dispatch::BindingsCache;
use molla_core::{Error, Result};
use molla_kernels::{SceneDeformableBindings, SceneDeformableKernel, deformable_bounds_len};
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
    tri_count: u32,
    sphere_count: u32,
    particle_count: usize,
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
        let spheres: Vec<[u32; 4]> = (0..n)
            .filter(|&p| !covered[p] && radii.get(p).is_some_and(|&r| r > 0.0 && r.is_finite()))
            .map(|p| [p as u32, particle_id, (radii[p] as f32).to_bits(), 0])
            .collect();
        if tris.is_empty() && spheres.is_empty() {
            return Ok(None);
        }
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
            particle_count: n,
        }))
    }

    pub fn device_bytes(&self) -> u64 {
        self.tris.size() + self.spheres.size()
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

/// Per-trace bounds scratch and prepared bindings of the deformable overlay.
pub(crate) struct DeformableTrace {
    kernel: SceneDeformableKernel,
    bounds: wgpu::Buffer,
    bindings: BindingsCache<SceneDeformableBindings>,
}

impl DeformableTrace {
    pub fn new(device: &wgpu::Device, geometry: &DeformableGeometry) -> Result<Self> {
        let len = deformable_bounds_len(geometry.tri_count, geometry.sphere_count);
        let bounds = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("molla::scene deformable bounds"),
                size: u64::from(len.max(1)) * 32,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }
        );
        Ok(Self {
            kernel: SceneDeformableKernel::new(device)?,
            bounds,
            bindings: BindingsCache::with_capacity(32),
        })
    }

    /// Overlay `outputs` (origin, direction, distance, shape, point, normal); returns
    /// dispatches and binding preparations.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &Arc<wgpu::Device>,
        encoder: &mut wgpu::CommandEncoder,
        geometry: &DeformableGeometry,
        state: &State,
        outputs: &[wgpu::Buffer],
        count: u32,
        max_distance: f32,
        refresh_bounds: bool,
    ) -> Result<(u64, u64)> {
        geometry.preflight(device, state)?;
        let particles = state.particle_q.device_buffer_for(device)?;
        let buffers = [
            particles,
            &geometry.tris,
            &geometry.spheres,
            &outputs[0],
            &outputs[1],
            &self.bounds,
            &outputs[2],
            &outputs[3],
            &outputs[4],
            &outputs[5],
        ];
        let probe = [
            count,
            max_distance.to_bits(),
            geometry.tri_count,
            geometry.sphere_count,
        ];
        let (bindings, prepared) = self.bindings.get_or_prepare(
            |b| b.matches(buffers, probe),
            || {
                self.kernel.prepare(
                    device,
                    buffers,
                    count,
                    max_distance,
                    geometry.tri_count,
                    geometry.sphere_count,
                )
            },
        );
        let dispatches = self.kernel.encode(encoder, bindings, refresh_bounds);
        Ok((dispatches, u64::from(prepared)))
    }
}
