//! Instanced grains: domes turned to the eye, posed per grain in the vertex shader.
use eframe::wgpu;

/// One round grain, read by `grain_geometry` of `studio.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Grain {
    pub position: [f32; 3],
    pub radius: f32,
    /// Red, green, blue and the turn about the line of sight, 255 for a whole one.
    pub color: [u8; 4],
    /// Corners of its outline, with [`WET`] added for a grain that shines.
    pub sides: u32,
}

/// Bit of `Grain::sides` above the corners: a film of water on the grain mirrors the light.
pub const WET: u32 = 1 << 16;

/// Vertices that draw any grain of `grains`.
pub fn vertex_count(grains: &[Grain]) -> u32 {
    3 * grains.iter().map(|g| g.sides % WET).max().unwrap_or(0)
}

/// Grains of one frame on the GPU.
#[derive(Clone, Copy)]
pub struct Batch<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub vertices: u32,
    pub count: u32,
}

impl Batch<'_> {
    /// Draw them with the grain pipeline and the bindings set on `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.count > 0 {
            pass.set_vertex_buffer(0, self.buffer.slice(..));
            pass.draw(0..self.vertices, 0..self.count);
        }
    }
}

pub const LAYOUT: wgpu::VertexBufferLayout<'static> = {
    const INSTANCE: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x4, 1 => Unorm8x4, 2 => Uint32];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Grain>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE,
    }
};
