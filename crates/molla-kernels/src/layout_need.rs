//! Device limits a compute pipeline layout needs, counted from its bind group entries.

use molla_core::{Error, Result};

/// Bind group limits of one compute pipeline layout, or of several by [`Self::max`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayoutNeed {
    pub groups: u32,
    /// Largest entry count of one group.
    pub bindings: u32,
    /// Storage buffers over all groups.
    pub storage: u32,
    /// Uniform buffers over all groups.
    pub uniform: u32,
}

impl LayoutNeed {
    pub(crate) fn of<'a>(
        groups: impl IntoIterator<Item = &'a [wgpu::BindGroupLayoutEntry]>,
    ) -> Self {
        let mut need = Self::default();
        for entries in groups {
            need.groups += 1;
            need.bindings = need.bindings.max(entries.len() as u32);
            for entry in entries {
                let count = entry.count.map_or(1, |n| n.get());
                match entry.ty {
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { .. },
                        ..
                    } => need.storage += count,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        ..
                    } => need.uniform += count,
                    _ => {}
                }
            }
        }
        need
    }

    /// Smallest limits that hold both layouts.
    pub fn max(self, other: Self) -> Self {
        Self {
            groups: self.groups.max(other.groups),
            bindings: self.bindings.max(other.bindings),
            storage: self.storage.max(other.storage),
            uniform: self.uniform.max(other.uniform),
        }
    }

    /// Errors with the needed and the offered limits when `limits` cannot hold the layout.
    pub fn check(self, limits: &wgpu::Limits, what: &str) -> Result<()> {
        let offered = Self {
            groups: limits.max_bind_groups,
            bindings: limits.max_bindings_per_bind_group,
            storage: limits.max_storage_buffers_per_shader_stage,
            uniform: limits.max_uniform_buffers_per_shader_stage,
        };
        if self.max(offered) == offered {
            return Ok(());
        }
        Err(Error::Gpu(format!(
            "{what} requires {self}; the device offers {offered}"
        )))
    }

    /// Raises requested device limits to the layout's need without lowering any.
    pub fn raise(self, limits: &mut wgpu::Limits) {
        limits.max_bind_groups = limits.max_bind_groups.max(self.groups);
        limits.max_bindings_per_bind_group = limits.max_bindings_per_bind_group.max(self.bindings);
        limits.max_storage_buffers_per_shader_stage = limits
            .max_storage_buffers_per_shader_stage
            .max(self.storage);
        limits.max_uniform_buffers_per_shader_stage = limits
            .max_uniform_buffers_per_shader_stage
            .max(self.uniform);
    }
}

impl std::fmt::Display for LayoutNeed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} bind groups, {} bindings per group, {} storage buffers and {} uniform buffers per stage",
            self.groups, self.bindings, self.storage, self.uniform
        )
    }
}
