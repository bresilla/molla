//! Block-sparse grid storage on the GPU: node blocks of 4x4x4, the hash table
//! from block key to slot, the activation counters and the indirect arguments
//! of the grid update.

/// Grid nodes per block.
pub(crate) const BLOCK_NODES: u64 = 64;

/// Words of the per-block mask of nearby colliders, one bit per collider.
pub(crate) const MASK_WORDS: u64 = 16;

/// Sparse grid occupancy and memory after the last step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GridUsage {
    /// Most blocks active in any substep of the last step.
    pub peak_blocks: u32,
    /// Block slots allocated.
    pub capacity_blocks: u32,
    /// Bytes held by the node blocks, the hash table and the counters.
    pub grid_bytes: u64,
    /// Bytes held by the particle buffers, their sort keys and the step checkpoint.
    pub particle_bytes: u64,
    /// Steps run again from their checkpoint after outgrowing the grid.
    pub redone_steps: u32,
}

impl GridUsage {
    pub fn total_bytes(&self) -> u64 {
        self.grid_bytes + self.particle_bytes
    }
}

pub(crate) struct BlockGrid {
    pub capacity: u32,
    pub table_len: u32,
    pub atoms: wgpu::Buffer,
    pub velocity: wgpu::Buffer,
    pub table: wgpu::Buffer,
    pub keys: wgpu::Buffer,
    pub links: wgpu::Buffer,
    pub masks: wgpu::Buffer,
    pub counters: wgpu::Buffer,
    pub args: wgpu::Buffer,
    pub indirect: wgpu::Buffer,
    pub readback: wgpu::Buffer,
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage,
            mapped_at_creation: false,
        }
    )
}

impl BlockGrid {
    /// Storage for `capacity` blocks and a hash table of at least twice as many entries.
    pub fn new(device: &wgpu::Device, capacity: u32) -> Self {
        let capacity = capacity.max(1);
        let table_len = (2 * capacity).next_power_of_two().max(64);
        let nodes = u64::from(capacity) * BLOCK_NODES;
        let rw = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        Self {
            capacity,
            table_len,
            atoms: buffer(device, "granular grid atoms", nodes * 16, rw),
            velocity: buffer(device, "granular grid velocity", nodes * 16, rw),
            table: buffer(device, "granular block table", u64::from(table_len) * 8, rw),
            keys: buffer(device, "granular block keys", u64::from(capacity) * 4, rw),
            links: buffer(device, "granular block links", u64::from(capacity) * 32, rw),
            masks: buffer(
                device,
                "granular collider masks",
                u64::from(capacity) * MASK_WORDS * 4,
                rw,
            ),
            counters: buffer(device, "granular block counters", 16, rw),
            args: buffer(device, "granular grid args", 16, rw),
            indirect: buffer(
                device,
                "granular grid indirect",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            readback: buffer(
                device,
                "granular block readback",
                16,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
        }
    }

    pub fn bytes(&self) -> u64 {
        let nodes = u64::from(self.capacity) * BLOCK_NODES;
        nodes * 32
            + u64::from(self.table_len) * 8
            + u64::from(self.capacity) * (36 + MASK_WORDS * 4)
            + 4 * 16
    }

    /// Bind group 2: atoms, node velocities, `wrench`, table, block keys,
    /// counters, args, block links and collider masks.
    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        wrench: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let buffers = [
            &self.atoms,
            &self.velocity,
            wrench,
            &self.table,
            &self.keys,
            &self.counters,
            &self.args,
            &self.links,
            &self.masks,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("granular grid"),
            layout,
            entries: &entries,
        })
    }
}

/// Block capacity keeping `peak` active blocks at no more than half full.
pub(crate) fn grown_capacity(peak: u32) -> u32 {
    (2 * peak.max(1)).next_power_of_two()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_keeps_half_the_slots_free() {
        assert_eq!(grown_capacity(0), 2);
        assert_eq!(grown_capacity(1000), 2048);
        assert_eq!(grown_capacity(1024), 2048);
        assert_eq!(grown_capacity(1025), 4096);
    }
}
