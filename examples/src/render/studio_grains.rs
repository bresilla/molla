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

/// Grains in one buffer at most, which keeps each buffer below the 256 MiB every card allows. Tests draw
/// in small pieces, so that their pictures are put together from several.
pub const PIECE: usize = if cfg!(test) { 1000 } else { 1 << 22 };

/// Grains of one frame on the GPU, in buffers of up to [`PIECE`] grains.
#[derive(Clone)]
pub struct Batch<'a> {
    pub pieces: Vec<(&'a wgpu::Buffer, u32)>,
    pub vertices: u32,
}

impl Batch<'_> {
    /// Draw them with the grain pipeline and the bindings set on `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        for (buffer, count) in &self.pieces {
            pass.set_vertex_buffer(0, buffer.slice(..));
            pass.draw(0..self.vertices, 0..*count);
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
