//! The grains on the card and how they are put into a new order.

use super::{WG, bind_group, dispatch_groups, layout_entry, storage};
use std::sync::Arc;

/// Bytes of the position, velocity, affine matrix, deformation gradient, stress and id.
pub(super) const STRIDES: [u64; 6] = [16, 16, 48, 48, 32, 4];
/// The widest of them.
const WIDEST: u64 = 48;

/// Grains by property, with one spare buffer as wide as the widest property.
///
/// A new order goes through the spare one property at a time. The narrow ones are copied back;
/// the two widest stay where they were written, so the three widest buffers take turns.
pub(super) struct Grains {
    pub x: wgpu::Buffer,
    pub v: wgpu::Buffer,
    pub s: wgpu::Buffer,
    pub id: wgpu::Buffer,
    wide: [wgpu::Buffer; 3],
    turn: usize,
}

impl Grains {
    pub fn new(device: &wgpu::Device, capacity: u64) -> Self {
        let make = |label, stride: u64| storage(device, label, capacity * stride);
        Self {
            x: make("granular x", STRIDES[0]),
            v: make("granular v", STRIDES[1]),
            s: make("granular stress", STRIDES[4]),
            id: make("granular id", STRIDES[5]),
            wide: ["granular wide 0", "granular wide 1", "granular wide 2"]
                .map(|label| make(label, WIDEST)),
            turn: 0,
        }
    }

    /// Bytes a grain takes with the spare.
    pub const BYTES: u64 = 16 + 16 + 32 + 4 + 3 * WIDEST;

    /// Which of the three wide buffers holds the affine matrix; the next one holds the
    /// deformation gradient and the one after it is the spare.
    pub fn turn(&self) -> usize {
        self.turn
    }

    pub fn c(&self) -> &wgpu::Buffer {
        &self.wide[self.turn]
    }

    pub fn f(&self) -> &wgpu::Buffer {
        &self.wide[(self.turn + 1) % 3]
    }

    /// The properties in the order of [`STRIDES`].
    pub fn buffers(&self) -> [&wgpu::Buffer; 6] {
        self.buffers_at(self.turn)
    }

    pub fn buffers_at(&self, turn: usize) -> [&wgpu::Buffer; 6] {
        let wide = |i: usize| &self.wide[(turn + i) % 3];
        [&self.x, &self.v, wide(0), wide(1), &self.s, &self.id]
    }
}

/// A copy of the grains to go back to.
pub(super) struct GrainCopy {
    buffers: [wgpu::Buffer; 6],
    /// Grains it has room for.
    pub room: u64,
}

impl GrainCopy {
    pub fn new(device: &wgpu::Device, room: u64) -> Self {
        Self {
            buffers: STRIDES.map(|stride| storage(device, "granular copy", room * stride)),
            room,
        }
    }

    pub fn buffers(&self) -> [&wgpu::Buffer; 6] {
        self.buffers.each_ref()
    }
}

/// Copies the first `count` grains.
pub(super) fn encode_copy(
    encoder: &mut wgpu::CommandEncoder,
    from: [&wgpu::Buffer; 6],
    to: [&wgpu::Buffer; 6],
    count: u32,
) {
    let n = u64::from(count);
    if n == 0 {
        return;
    }
    for ((a, b), stride) in from.into_iter().zip(to).zip(STRIDES) {
        encoder.copy_buffer_to_buffer(a, 0, b, 0, n * stride);
    }
}

/// Puts the grains into the order of a list of indices.
pub(super) struct Reorder {
    rows: [wgpu::ComputePipeline; 3],
    words: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// By turn and property: from its place to where the new order is written.
    groups: [[wgpu::BindGroup; 6]; 3],
}

impl Reorder {
    pub fn new(
        device: &Arc<wgpu::Device>,
        module: &wgpu::ShaderModule,
        params: &wgpu::BindGroupLayout,
        grains: &Grains,
        ids: &wgpu::Buffer,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("granular reorder"),
            entries: &[
                layout_entry(0, true),
                layout_entry(1, false),
                layout_entry(2, true),
            ],
        });
        let pipelines = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("granular reorder"),
            bind_group_layouts: &[Some(params), Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str, constants: &[(&str, f64)]| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipelines),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        Self {
            rows: [1.0, 2.0, 3.0].map(|n| pipeline("reorder_rows", &[("ROWS", n)])),
            words: pipeline("reorder_words", &[]),
            groups: groups(device, &layout, grains, ids),
            layout,
        }
    }

    /// Works on other grains and another list of indices from now on.
    pub fn bind(&mut self, device: &wgpu::Device, grains: &Grains, ids: &wgpu::Buffer) {
        self.groups = groups(device, &self.layout, grains, ids);
    }

    /// Orders the first `count` grains. The parameters at `offset` hold the same count.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        grains: &mut Grains,
        params: (&wgpu::BindGroup, u32),
        count: u32,
        end: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let spare = &grains.wide[(grains.turn + 2) % 3];
        // Narrow ones first: they need the spare, which the affine matrix then keeps.
        for property in [0, 1, 4, 5, 2, 3] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("granular reorder"),
                timestamp_writes: end.filter(|_| property == 3).map(|(query_set, end)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(end),
                    }
                }),
            });
            pass.set_bind_group(0, params.0, &[params.1]);
            pass.set_bind_group(1, &self.groups[grains.turn][property], &[]);
            let stride = STRIDES[property];
            pass.set_pipeline(match stride {
                4 => &self.words,
                _ => &self.rows[(stride / 16 - 1) as usize],
            });
            dispatch_groups(&mut pass, count.div_ceil(WG));
            drop(pass);
            let home = match property {
                0 => &grains.x,
                1 => &grains.v,
                4 => &grains.s,
                5 => &grains.id,
                _ => continue,
            };
            if count > 0 {
                encoder.copy_buffer_to_buffer(spare, 0, home, 0, u64::from(count) * stride);
            }
        }
        grains.turn = (grains.turn + 2) % 3;
    }
}

fn groups(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    grains: &Grains,
    ids: &wgpu::Buffer,
) -> [[wgpu::BindGroup; 6]; 3] {
    [0, 1, 2].map(|turn| {
        let from = grains.buffers_at(turn);
        let spare = &grains.wide[(turn + 2) % 3];
        // The deformation gradient follows into the place the affine matrix has left.
        let to = [spare, spare, spare, from[2], spare, spare];
        std::array::from_fn(|i| bind_group(device, layout, &[from[i], to[i], ids]))
    })
}
