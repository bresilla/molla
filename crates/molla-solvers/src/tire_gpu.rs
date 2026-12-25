//! Batched steady-state tyre evaluation on the GPU for the built-in models:
//! the brush tyre and Magic Formula 6.1, in `f32`.

use bytemuck::{Pod, Zeroable};
use molla_core::{Error, Result};
use molla_vehicle::{BrushTire, MfCoefficients, TireCompliance, TireForces, TireParams, TireSlip};

const WORKGROUP_SIZE: u32 = 64;
const BRUSH: u32 = 0;
const MAGIC_FORMULA: u32 = 1;

macro_rules! mf_layout {
    ($($field:ident),* $(,)?) => {
        /// Magic Formula coefficients in the order of the shader's `Mf` struct.
        pub const MF_FIELDS: &[&str] = &[$(stringify!($field)),*];

        fn pack_mf(c: &MfCoefficients) -> Vec<f32> {
            vec![$(c.$field as f32),*]
        }
    };
}

mf_layout!(
    longvl,
    vxlow,
    unloaded_radius,
    width,
    inflpres,
    nompres,
    fnomin,
    vertical_stiffness,
    longitudinal_stiffness,
    lateral_stiffness,
    pcfx1,
    pcfx2,
    pcfx3,
    pcfy1,
    pcfy2,
    pcfy3,
    presmin,
    presmax,
    fzmin,
    fzmax,
    kpumin,
    kpumax,
    alpmin,
    alpmax,
    cammin,
    cammax,
    lfzo,
    lcx,
    lmux,
    lex,
    lkx,
    lhx,
    lvx,
    lcy,
    lmuy,
    ley,
    lky,
    lhy,
    lvy,
    ltr,
    lres,
    lxal,
    lyka,
    lvyka,
    ls,
    lkyc,
    lkzc,
    lmy,
    pcx1,
    pdx1,
    pdx2,
    pdx3,
    pex1,
    pex2,
    pex3,
    pex4,
    pkx1,
    pkx2,
    pkx3,
    phx1,
    phx2,
    pvx1,
    pvx2,
    ppx1,
    ppx2,
    ppx3,
    ppx4,
    rbx1,
    rbx2,
    rbx3,
    rcx1,
    rex1,
    rex2,
    rhx1,
    qsy1,
    qsy2,
    qsy3,
    qsy4,
    qsy5,
    qsy6,
    qsy7,
    qsy8,
    pcy1,
    pdy1,
    pdy2,
    pdy3,
    pey1,
    pey2,
    pey3,
    pey4,
    pey5,
    pky1,
    pky2,
    pky3,
    pky4,
    pky5,
    pky6,
    pky7,
    phy1,
    phy2,
    pvy1,
    pvy2,
    pvy3,
    pvy4,
    ppy1,
    ppy2,
    ppy3,
    ppy4,
    ppy5,
    rby1,
    rby2,
    rby3,
    rby4,
    rcy1,
    rey1,
    rey2,
    rhy1,
    rhy2,
    rvy1,
    rvy2,
    rvy3,
    rvy4,
    rvy5,
    rvy6,
    qbz1,
    qbz2,
    qbz3,
    qbz4,
    qbz5,
    qbz9,
    qbz10,
    qcz1,
    qdz1,
    qdz2,
    qdz3,
    qdz4,
    qdz6,
    qdz7,
    qdz8,
    qdz9,
    qdz10,
    qdz11,
    qez1,
    qez2,
    qez3,
    qez4,
    qez5,
    qhz1,
    qhz2,
    qhz3,
    qhz4,
    ppz1,
    ppz2,
    ssz1,
    ssz2,
    ssz3,
    ssz4,
);

fn pack_brush(b: &BrushTire) -> [f32; 9] {
    [
        b.radius,
        b.fz0,
        b.half_length,
        b.cpx,
        b.cpy,
        b.mu,
        b.mu_load,
        b.rolling_resistance,
        b.low_speed,
    ]
    .map(|v| v as f32)
}

/// Operating point of one wheel and the table index of its tyre model.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSlip {
    pub kappa: f32,
    pub alpha: f32,
    pub gamma: f32,
    pub fz: f32,
    pub vx: f32,
    pub friction: f32,
    /// Inflation pressure (Pa); zero or less uses the model's own.
    pub pressure: f32,
    pub model: u32,
}

impl GpuSlip {
    pub fn new(model: u32, s: &TireSlip) -> Self {
        Self {
            kappa: s.kappa as f32,
            alpha: s.alpha as f32,
            gamma: s.gamma as f32,
            fz: s.fz as f32,
            vx: s.vx as f32,
            friction: s.friction as f32,
            pressure: s.pressure.map_or(0.0, |p| p as f32),
            model,
        }
    }
}

/// Forces and compliance of one wheel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuTireEval {
    /// `fx, fy, mz, my`.
    pub forces: [f32; 4],
    pub slip_stiffness: [f32; 2],
    pub relaxation_length: [f32; 2],
    pub grip: f32,
    _pad: [f32; 3],
}

impl GpuTireEval {
    pub fn forces(&self) -> TireForces {
        let [fx, fy, mz, my] = self.forces.map(f64::from);
        TireForces { fx, fy, mz, my }
    }

    pub fn compliance(&self) -> TireCompliance {
        TireCompliance {
            slip_stiffness: self.slip_stiffness.map(f64::from),
            relaxation_length: self.relaxation_length.map(f64::from),
            grip: f64::from(self.grip),
        }
    }
}

/// Tyre models resident on the device; wheels refer to them by index.
pub struct TireTable {
    pub(crate) models: wgpu::Buffer,
    pub(crate) brushes: wgpu::Buffer,
    pub(crate) mfs: wgpu::Buffer,
    len: usize,
}

impl TireTable {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, params: &[TireParams]) -> Result<Self> {
        if params.is_empty() {
            return Err(Error::Build("TireTable: no tyre models".into()));
        }
        let (mut models, mut brushes, mut mfs) = (Vec::new(), Vec::new(), Vec::new());
        for p in params {
            match p {
                TireParams::Brush(b) => {
                    models.push([BRUSH, (brushes.len() / 9) as u32]);
                    brushes.extend(pack_brush(b));
                }
                TireParams::MagicFormula(c) => {
                    models.push([MAGIC_FORMULA, (mfs.len() / MF_FIELDS.len()) as u32]);
                    mfs.extend(pack_mf(c));
                }
            }
        }
        brushes.resize(brushes.len().max(9), 0.0);
        mfs.resize(mfs.len().max(MF_FIELDS.len()), 0.0);
        Ok(Self {
            models: upload(device, queue, "models", bytemuck::cast_slice(&models)),
            brushes: upload(device, queue, "brushes", bytemuck::cast_slice(&brushes)),
            mfs: upload(device, queue, "magic formula", bytemuck::cast_slice(&mfs)),
            len: params.len(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    count: u32,
    _pad: [u32; 3],
}

pub struct TireForceKernel {
    pipeline: wgpu::ComputePipeline,
    layout_io: wgpu::BindGroupLayout,
    layout_uniforms: wgpu::BindGroupLayout,
}

impl TireForceKernel {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::tire_forces"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../shaders/tire_models.wgsl"),
                    include_str!("../shaders/tire_forces.wgsl")
                )
                .into(),
            ),
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout_io = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::tire_forces io"),
            entries: &[
                storage(0, true),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
            ],
        });
        let layout_uniforms = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::tire_forces uniforms"),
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
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::tire_forces layout"),
            bind_group_layouts: &[Some(&layout_io), Some(&layout_uniforms)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("molla::tire_forces"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("tire_forces"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            pipeline,
            layout_io,
            layout_uniforms,
        }
    }

    /// Records the evaluation of `count` wheels from `slips` (`GpuSlip`) into `evals` (`GpuTireEval`).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        table: &TireTable,
        slips: &wgpu::Buffer,
        evals: &wgpu::Buffer,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let uniforms = Uniforms {
            count,
            _pad: [0; 3],
        };
        let uniform = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("molla::tire_forces uniforms"),
                size: size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        molla_core::gpu_write_buffer!(queue, &uniform, 0, bytemuck::bytes_of(&uniforms));
        let io = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::tire_forces io"),
            layout: &self.layout_io,
            entries: &[
                entry(0, slips),
                entry(1, &table.models),
                entry(2, &table.brushes),
                entry(3, &table.mfs),
                entry(4, evals),
            ],
        });
        let u = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::tire_forces uniforms"),
            layout: &self.layout_uniforms,
            entries: &[entry(0, &uniform)],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::tire_forces"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &io, &[]);
        pass.set_bind_group(1, &u, &[]);
        pass.dispatch_workgroups(count.div_ceil(WORKGROUP_SIZE), 1, 1);
    }

    /// Uploads `slips`, evaluates them and reads the results back.
    pub fn evaluate_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        table: &TireTable,
        slips: &[GpuSlip],
    ) -> Result<Vec<GpuTireEval>> {
        if slips.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(bad) = slips.iter().find(|s| s.model as usize >= table.len) {
            return Err(Error::Build(format!(
                "tire model {} outside a table of {}",
                bad.model, table.len
            )));
        }
        let input = upload(device, queue, "slips", bytemuck::cast_slice(slips));
        let bytes = (slips.len() * size_of::<GpuTireEval>()) as u64;
        let output = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("molla::tire_forces evals"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }
        );
        let stage = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("molla::tire_forces stage"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::tire_forces"),
        });
        self.record(
            device,
            queue,
            &mut encoder,
            table,
            &input,
            &output,
            slips.len() as u32,
        );
        encoder.copy_buffer_to_buffer(&output, 0, &stage, 0, bytes);
        queue.submit(std::iter::once(encoder.finish()));
        let slice = stage.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            sender.send(r).ok();
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("tire_forces poll: {e:?}")))?;
        receiver
            .recv()
            .map_err(|e| Error::Gpu(format!("tire_forces readback: {e:?}")))?
            .map_err(|e| Error::Gpu(format!("tire_forces map: {e:?}")))?;
        let data = molla_core::gpu_readback!(slice);
        let evals = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        stage.unmap();
        Ok(evals)
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let buffer = molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(&format!("molla::tire_forces {label}")),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }
    );
    molla_core::gpu_write_buffer!(queue, &buffer, 0, bytes);
    buffer
}

#[cfg(test)]
mod tests {
    use super::MF_FIELDS;

    #[test]
    fn shader_magic_formula_struct_matches_the_packed_layout() {
        let source = include_str!("../shaders/tire_models.wgsl");
        let body = source
            .split("struct Mf {")
            .nth(1)
            .and_then(|s| s.split("};").next())
            .expect("Mf struct");
        let fields: Vec<&str> = body
            .lines()
            .filter_map(|l| l.trim().strip_suffix(": f32,"))
            .collect();
        assert_eq!(fields, MF_FIELDS);
    }
}
