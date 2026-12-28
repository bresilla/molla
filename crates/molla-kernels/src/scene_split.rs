//! Device tree cut where the sorted Morton keys first differ, refitted through lists by level.

use wgpu::util::DeviceExt;

/// Bits of a Morton key; each can cut the tree once along a path from the root.
const KEY_BITS: u32 = 30;

pub(crate) struct SceneSplitKernel {
    build: wgpu::ComputePipeline,
    escapes: wgpu::ComputePipeline,
    arrive_leaves: wgpu::ComputePipeline,
    arrive_level: wgpu::ComputePipeline,
    close_level: wgpu::ComputePipeline,
    join_bounds: wgpu::ComputePipeline,
    building: wgpu::BindGroup,
    escaping: wgpu::BindGroup,
    arriving: wgpu::BindGroup,
    closing: wgpu::BindGroup,
    joining: wgpu::BindGroup,
    levels: Vec<wgpu::BindGroup>,
    arrivals: wgpu::Buffer,
    tail: wgpu::Buffer,
    groups: wgpu::Buffer,
    leaves: u32,
    pub(crate) device_bytes: u64,
}

impl SceneSplitKernel {
    /// Most levels of inner nodes that `leaves` boxes can need: one per key bit, and one per bit
    /// of the place in the list that tells equal keys apart.
    pub(crate) fn levels(leaves: u32) -> u32 {
        KEY_BITS + (32 - (leaves - 1).leading_zeros())
    }

    /// Device bytes of the lists and parameters for at least two leaves.
    pub(crate) fn bytes(leaves: u32) -> u64 {
        let inner = u64::from(leaves) - 1;
        let levels = u64::from(Self::levels(leaves));
        4 * (2 * inner + 1) + 16 * inner + 4 + (8 + 12 + 16) * levels
    }

    /// Buffers are the sorted keys, topology, lower and upper bounds. `first` holds the level
    /// ranges, leaves first, of the tree that the topology has now; it stays usable until the
    /// first rebuild runs.
    pub(crate) fn new(
        device: &wgpu::Device,
        [keys, topology, lower, upper]: [&wgpu::Buffer; 4],
        leaves: u32,
        first: &[(u32, u32)],
    ) -> Self {
        let (inner, count) = (leaves - 1, Self::levels(leaves));
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let words = |label, contents: &[u32], more| {
            molla_core::gpu_buffer_init!(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(contents),
                    usage: usage | more,
                }
            )
        };
        let none = wgpu::BufferUsages::empty();
        let blank = |label, n: u32| words(label, &vec![0; n as usize], none);
        let parents = blank("molla::scene split parents", 2 * inner + 1);
        let last = blank("molla::scene split last leaves", inner);
        let right_of = blank("molla::scene split right subtrees", inner);
        let arrivals = blank("molla::scene split arrivals", inner);
        let tail = blank("molla::scene split list end", 1);
        let nodes: Vec<u32> = (leaves..leaves + inner).collect();
        let order = words("molla::scene split node order", &nodes, none);
        let mut ranges = vec![0; 2 * count as usize];
        let mut groups = vec![0; 3 * count as usize];
        for (level, &(start, size)) in first.iter().skip(1).enumerate() {
            ranges[2 * level..][..2].copy_from_slice(&[start - leaves, size]);
            groups[3 * level..][..3].copy_from_slice(&[size.div_ceil(64), 1, 1]);
        }
        let ranges = words("molla::scene split levels", &ranges, none);
        let groups = words(
            "molla::scene split level sizes",
            &groups,
            wgpu::BufferUsages::INDIRECT,
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::scene split"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/scene_split.wgsl").into()),
        });
        let parameters = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::scene split parameters"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let stage = |entries: &[(u32, &wgpu::Buffer)], names: &[&str]| {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("molla::scene split"),
                entries: &entries
                    .iter()
                    .map(|&(binding, _)| wgpu::BindGroupLayoutEntry {
                        binding,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage {
                                read_only: binding == 0,
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    })
                    .collect::<Vec<_>>(),
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("molla::scene split"),
                layout: &layout,
                entries: &entries
                    .iter()
                    .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                        binding,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("molla::scene split"),
                bind_group_layouts: &[Some(&layout), Some(&parameters)],
                immediate_size: 0,
            });
            let pipelines: Vec<_> = names
                .iter()
                .map(|name| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("molla::scene split"),
                        layout: Some(&layout),
                        module: &shader,
                        entry_point: Some(name),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                })
                .collect();
            (group, pipelines.into_iter())
        };
        let (building, mut build) = stage(
            &[
                (0, keys),
                (1, topology),
                (2, &parents),
                (3, &last),
                (4, &right_of),
            ],
            &["build"],
        );
        let (escaping, mut escapes) =
            stage(&[(1, topology), (3, &last), (4, &right_of)], &["escapes"]);
        let (arriving, mut arrive) = stage(
            &[
                (2, &parents),
                (5, &arrivals),
                (6, &order),
                (7, &tail),
                (8, &ranges),
            ],
            &["arrive_leaves", "arrive_level"],
        );
        let (closing, mut close) =
            stage(&[(7, &tail), (8, &ranges), (9, &groups)], &["close_level"]);
        let (joining, mut join) = stage(
            &[
                (1, topology),
                (6, &order),
                (8, &ranges),
                (10, lower),
                (11, upper),
            ],
            &["join_bounds"],
        );
        let levels = (0..count)
            .map(|level| {
                let buffer = molla_core::gpu_buffer_init!(
                    device,
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("molla::scene split immutable parameters"),
                        contents: bytemuck::cast_slice(&[leaves, 2 * inner, level, 0]),
                        usage: wgpu::BufferUsages::UNIFORM,
                    }
                );
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("molla::scene split level"),
                    layout: &parameters,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                })
            })
            .collect();
        let one = |stage: &mut std::vec::IntoIter<_>| stage.next().expect("one per name");
        Self {
            build: one(&mut build),
            escapes: one(&mut escapes),
            arrive_leaves: one(&mut arrive),
            arrive_level: one(&mut arrive),
            close_level: one(&mut close),
            join_bounds: one(&mut join),
            building,
            escaping,
            arriving,
            closing,
            joining,
            levels,
            arrivals,
            tail,
            groups,
            leaves,
            device_bytes: Self::bytes(leaves),
        }
    }

    /// Build the tree over the sorted keys, its links and its lists. Returns the dispatches.
    pub(crate) fn encode_build(&self, encoder: &mut wgpu::CommandEncoder) -> u64 {
        encoder.clear_buffer(&self.arrivals, 0, None);
        encoder.clear_buffer(&self.tail, 0, None);
        encoder.clear_buffer(&self.groups, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::scene split"),
            timestamp_writes: None,
        });
        for (pipeline, group, items) in [
            (&self.build, &self.building, self.leaves - 1),
            (&self.escapes, &self.escaping, 2 * self.leaves - 1),
            (&self.arrive_leaves, &self.arriving, self.leaves),
            (&self.close_level, &self.closing, 1),
        ] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.set_bind_group(1, &self.levels[0], &[]);
            pass.dispatch_workgroups(items.div_ceil(64), 1, 1);
        }
        for level in 1..self.levels.len() {
            pass.set_pipeline(&self.arrive_level);
            pass.set_bind_group(0, &self.arriving, &[]);
            pass.set_bind_group(1, &self.levels[level - 1], &[]);
            pass.dispatch_workgroups_indirect(&self.groups, 12 * (level as u64 - 1));
            pass.set_pipeline(&self.close_level);
            pass.set_bind_group(0, &self.closing, &[]);
            pass.set_bind_group(1, &self.levels[level], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        2 + 2 * self.levels.len() as u64
    }

    /// Join the bounds of the inner nodes, one level after the other. Returns the dispatches.
    pub(crate) fn encode_bounds(&self, encoder: &mut wgpu::CommandEncoder) -> u64 {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::scene split bounds"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.join_bounds);
        pass.set_bind_group(0, &self.joining, &[]);
        for (level, group) in self.levels.iter().enumerate() {
            pass.set_bind_group(1, group, &[]);
            pass.dispatch_workgroups_indirect(&self.groups, 12 * level as u64);
        }
        self.levels.len() as u64
    }
}
