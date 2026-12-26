//! Friction groups of a model, combined as VBD combines them: a particle on a shape takes the
//! shape's coefficient, two soft surfaces the geometric mean of theirs, two shapes their contact
//! materials' rule, and particles outside every soft surface have none between themselves.

use crate::barrier_contact::BarrierFriction;
use crate::core::Result;
use crate::math::Real;
use molla_sim::Model;

/// Group 0 holds particles outside every soft surface, groups `1..=surfaces` the soft surfaces,
/// and the rest one group per shape.
pub(super) fn table(model: &Model) -> Result<BarrierFriction> {
    let surfaces = model.soft_surfaces.len();
    let groups = 1 + surfaces + model.shape_count;
    let shape_mu = model.shape_friction.host()?;
    let surface_mu = |g: usize| (g > 0).then(|| model.soft_surfaces[g - 1].friction.max(0.0));
    let mut mu = vec![0.0; groups * groups];
    for a in 0..groups {
        for b in 0..=a {
            let value = match (a.checked_sub(1 + surfaces), b.checked_sub(1 + surfaces)) {
                (Some(s), Some(t)) => model.combined_shape_friction(s, t)?.max(0.0),
                (Some(s), None) | (None, Some(s)) => shape_mu[s].max(0.0),
                (None, None) => match (surface_mu(a), surface_mu(b)) {
                    (Some(fa), Some(fb)) => (fa * fb).sqrt(),
                    _ => 0.0,
                },
            };
            mu[a * groups + b] = value;
            mu[b * groups + a] = value;
        }
    }
    let mut vertex_groups = vec![0; model.particle_count];
    for (k, surface) in model.soft_surfaces.iter().enumerate() {
        let start = surface.vertex_offset as usize;
        let end = (start + surface.vertex_count as usize).min(model.particle_count);
        vertex_groups[start.min(end)..end].fill(1 + k as u32);
    }
    Ok(BarrierFriction {
        groups,
        mu,
        vertex_groups,
        obstacle_groups: Vec::new(),
    })
}

/// Group of shape `s` in [`table`].
pub(super) fn shape_group(model: &Model, s: usize) -> u32 {
    (1 + model.soft_surfaces.len() + s) as u32
}

/// Kinetic coefficients as `f32` for the GPU backend.
#[cfg(feature = "gpu")]
pub(super) fn to_gpu(friction: &BarrierFriction) -> molla_kernels::BarrierGpuFriction {
    molla_kernels::BarrierGpuFriction {
        groups: friction.groups,
        mu: friction.mu.iter().map(|&m: &Real| m as f32).collect(),
        vertex_groups: friction.vertex_groups.clone(),
        obstacle_groups: friction.obstacle_groups.clone(),
    }
}
