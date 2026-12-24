//! Batched Newton solve of the convex constraint problem on the GPU: one
//! workgroup per island, dense island mass matrix and Jacobian, f32.
//!
//! Residuals and iteration counts are reported per island; an island that
//! does not converge keeps its best iterate and is never an error.

use molla_core::{Error, Result};

use crate::convex_constraints::{ConstraintKind, ConvexConstraintSolver};

const KIND_EQUALITY: f32 = 0.0;
const KIND_FRICTION_LOSS: f32 = 1.0;
const KIND_UNILATERAL: f32 = 2.0;
const HEADER_WORDS: usize = 12;

/// One island of the convex problem in dense form.
#[derive(Clone, Debug, Default)]
pub struct DenseIsland {
    /// Row-major `nv x nv` mass matrix, implicit damping included.
    pub mass: Vec<f32>,
    /// Row-major `nefc x nv` constraint Jacobian.
    pub jacobian: Vec<f32>,
    /// Per row: reference acceleration, `D = 1 / R`, friction loss, kind.
    pub rows: Vec<[f32; 4]>,
    /// Unconstrained acceleration.
    pub smooth: Vec<f32>,
    /// Starting acceleration.
    pub warm: Vec<f32>,
    /// Cost scale `1 / (mean diag(M) max(nv, 1))`.
    pub scale: f32,
}

impl DenseIsland {
    #[must_use]
    pub fn nv(&self) -> usize {
        self.smooth.len()
    }

    #[must_use]
    pub fn nefc(&self) -> usize {
        self.rows.len()
    }

    /// The problem of the last step of `solver` as one island.
    pub fn from_solver(solver: &ConvexConstraintSolver) -> Result<Self> {
        let mass = solver.mass();
        let rows = solver.rows();
        let nv = mass.nv();
        let mut dense = vec![0.0f32; nv * nv];
        let mut trace = 0.0;
        for k in 0..nv {
            for (&c, &v) in mass.row_cols(k).iter().zip(mass.row(k)) {
                let c = c as usize;
                dense[k * nv + c] = v as f32;
                dense[c * nv + k] = v as f32;
                if c == k {
                    trace += v;
                }
            }
        }
        let mut jacobian = vec![0.0f32; rows.nefc() * nv];
        let mut packed = Vec::with_capacity(rows.nefc());
        let (aref, r) = (rows.reference_acceleration(), rows.regularizer());
        for b in 0..rows.block_count() {
            let kind = match rows.block_kind(b) {
                ConstraintKind::Equality => KIND_EQUALITY,
                ConstraintKind::FrictionLoss => KIND_FRICTION_LOSS,
                ConstraintKind::Limit
                | ConstraintKind::ContactFrictionless
                | ConstraintKind::ContactPyramidal => KIND_UNILATERAL,
                ConstraintKind::ContactElliptic => {
                    return Err(Error::Solver(
                        "GPU island solve supports pyramidal and frictionless contacts only".into(),
                    ));
                }
            };
            for row in rows.block_rows(b) {
                let (idx, val) = rows.jacobian_row(row);
                for (&c, &v) in idx.iter().zip(val) {
                    jacobian[row * nv + c as usize] = v as f32;
                }
                packed.push([
                    aref[row] as f32,
                    (1.0 / r[row]) as f32,
                    rows.floss[row] as f32,
                    kind,
                ]);
            }
        }
        let smooth: Vec<f32> = solver
            .smooth_acceleration()
            .iter()
            .map(|&v| v as f32)
            .collect();
        let mean = if nv > 0 { trace / nv as f64 } else { 1.0 };
        Ok(Self {
            mass: dense,
            jacobian,
            rows: packed,
            warm: smooth.clone(),
            smooth,
            scale: (1.0 / (mean * nv.max(1) as f64)) as f32,
        })
    }

    fn validate(&self) -> Result<()> {
        let (nv, ne) = (self.nv(), self.nefc());
        let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
        let rows_ok = self
            .rows
            .iter()
            .all(|r| finite(r) && r[1] > 0.0 && r[2] >= 0.0 && (0.0..=2.0).contains(&r[3]));
        if self.mass.len() != nv * nv
            || self.jacobian.len() != ne * nv
            || self.warm.len() != nv
            || !finite(&self.mass)
            || !finite(&self.jacobian)
            || !finite(&self.smooth)
            || !finite(&self.warm)
            || !rows_ok
            || !(self.scale.is_finite() && self.scale > 0.0)
        {
            return Err(Error::Solver(
                "dense island has inconsistent or non-finite data".into(),
            ));
        }
        Ok(())
    }
}

/// Iteration limits and tolerances of [`ConvexIslandSolver`].
#[derive(Clone, Copy, Debug)]
pub struct ConvexIslandConfig {
    pub iterations: u32,
    /// Scaled cost improvement or gradient norm at which Newton stops.
    pub tolerance: f32,
    pub ls_iterations: u32,
    /// Line search stops when the slope falls below this fraction of its start.
    pub ls_tolerance: f32,
}

impl Default for ConvexIslandConfig {
    fn default() -> Self {
        Self {
            iterations: 100,
            tolerance: 1.0e-7,
            ls_iterations: 50,
            ls_tolerance: 0.01,
        }
    }
}

/// How the Newton loop of an island ended.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IslandStatus {
    IterationLimit,
    Converged,
    /// The Hessian lost positive definiteness in f32; the last iterate is kept.
    Indefinite,
}

/// Accelerations, row forces and diagnostics of one island.
#[derive(Clone, Debug)]
pub struct IslandSolution {
    pub qacc: Vec<f32>,
    pub force: Vec<f32>,
    pub iterations: u32,
    pub status: IslandStatus,
    pub cost: f32,
    /// Scaled gradient norm at the returned iterate.
    pub gradient: f32,
}

/// Compute pipeline of the island Newton solve.
pub struct ConvexIslandSolver {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl ConvexIslandSolver {
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("convex island layout"),
            entries: &(0..7)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    count: None,
                    ty: wgpu::BindingType::Buffer {
                        ty: if binding == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage {
                                read_only: binding < 4,
                            }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                })
                .collect::<Vec<_>>(),
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("convex island Newton"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/convex_island.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("convex island pipeline"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("convex island Newton"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("solve"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline, layout }
    }

    /// Solve every island and read the results back.
    pub fn solve(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        islands: &[DenseIsland],
        config: &ConvexIslandConfig,
    ) -> Result<Vec<IslandSolution>> {
        for island in islands {
            island.validate()?;
        }
        if islands.is_empty() {
            return Ok(Vec::new());
        }
        let limits = device.limits();
        if islands.len() > limits.max_compute_workgroups_per_dimension as usize {
            return Err(Error::Gpu("too many islands for one dispatch".into()));
        }
        let total_nv: usize = islands.iter().map(DenseIsland::nv).sum();
        let mut header = Vec::with_capacity(islands.len() * HEADER_WORDS);
        let mut data = Vec::new();
        let mut rows = Vec::new();
        let mut result = Vec::new();
        let (mut row_at, mut force_at, mut scratch_at) = (0usize, total_nv, 0usize);
        for island in islands {
            let (nv, ne) = (island.nv(), island.nefc());
            let mass_at = data.len();
            data.extend_from_slice(&island.mass);
            let jac_at = data.len();
            data.extend_from_slice(&island.jacobian);
            let smooth_at = data.len();
            data.extend_from_slice(&island.smooth);
            let qacc_at = result.len();
            result.extend_from_slice(&island.warm);
            rows.extend_from_slice(&island.rows);
            let words = [
                nv, ne, mass_at, jac_at, smooth_at, row_at, qacc_at, force_at, scratch_at, 0,
            ];
            for w in words {
                header.push(
                    u32::try_from(w)
                        .map_err(|_| Error::Gpu("island data exceeds u32 offsets".into()))?,
                );
            }
            header.push(island.scale.to_bits());
            header.push(0);
            row_at += ne;
            force_at += ne;
            scratch_at += nv * nv + 4 * nv + 3 * ne;
        }
        result.resize(force_at, 0.0);
        let params: [u32; 8] = [
            islands.len() as u32,
            config.iterations,
            config.ls_iterations,
            0,
            config.tolerance.to_bits(),
            config.ls_tolerance.to_bits(),
            0,
            0,
        ];
        let words = |n: usize| (n.max(1) * 4) as u64;
        for size in [
            words(data.len()),
            words(rows.len() * 4),
            words(result.len()),
            words(scratch_at),
        ] {
            if size > limits.max_storage_buffer_binding_size {
                return Err(Error::Gpu(
                    "island data exceeds the storage binding limit".into(),
                ));
            }
        }
        let uniform = buffer(
            device,
            "convex island parameters",
            32,
            wgpu::BufferUsages::UNIFORM,
        );
        let header_buf = buffer(
            device,
            "convex island headers",
            words(header.len()),
            storage_usage(),
        );
        let data_buf = buffer(
            device,
            "convex island data",
            words(data.len()),
            storage_usage(),
        );
        let rows_buf = buffer(
            device,
            "convex island rows",
            words(rows.len() * 4),
            storage_usage(),
        );
        let result_buf = buffer(
            device,
            "convex island result",
            words(result.len()),
            storage_usage(),
        );
        let scratch_buf = buffer(
            device,
            "convex island scratch",
            words(scratch_at),
            storage_usage(),
        );
        let stats_buf = buffer(
            device,
            "convex island stats",
            words(islands.len() * 4),
            storage_usage(),
        );
        molla_core::gpu_write_buffer!(queue, &uniform, 0, bytemuck::cast_slice(&params));
        molla_core::gpu_write_buffer!(queue, &header_buf, 0, bytemuck::cast_slice(&header));
        if !data.is_empty() {
            molla_core::gpu_write_buffer!(queue, &data_buf, 0, bytemuck::cast_slice(&data));
        }
        if !rows.is_empty() {
            molla_core::gpu_write_buffer!(queue, &rows_buf, 0, bytemuck::cast_slice(&rows));
        }
        molla_core::gpu_write_buffer!(queue, &result_buf, 0, bytemuck::cast_slice(&result));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("convex island bindings"),
            layout: &self.layout,
            entries: &[
                &uniform,
                &header_buf,
                &data_buf,
                &rows_buf,
                &result_buf,
                &scratch_buf,
                &stats_buf,
            ]
            .iter()
            .enumerate()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
        });
        let result_read = buffer(
            device,
            "convex island result readback",
            words(result.len()),
            readback_usage(),
        );
        let stats_read = buffer(
            device,
            "convex island stats readback",
            words(islands.len() * 4),
            readback_usage(),
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("convex island solve"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("convex island Newton"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(islands.len() as u32, 1, 1);
            molla_core::gpu_metrics::record_dispatch();
        }
        encoder.copy_buffer_to_buffer(&result_buf, 0, &result_read, 0, words(result.len()));
        encoder.copy_buffer_to_buffer(&stats_buf, 0, &stats_read, 0, words(islands.len() * 4));
        queue.submit([encoder.finish()]);
        let values = floats(&read(device, &result_read)?);
        let stats = floats(&read(device, &stats_read)?);
        let mut out = Vec::with_capacity(islands.len());
        let (mut qacc_at, mut force_at) = (0usize, total_nv);
        for (i, island) in islands.iter().enumerate() {
            let (nv, ne) = (island.nv(), island.nefc());
            let s = &stats[4 * i..4 * i + 4];
            out.push(IslandSolution {
                qacc: values[qacc_at..qacc_at + nv].to_vec(),
                force: values[force_at..force_at + ne].to_vec(),
                iterations: s[0] as u32,
                status: match s[1] as u32 {
                    1 => IslandStatus::Converged,
                    2 => IslandStatus::Indefinite,
                    _ => IslandStatus::IterationLimit,
                },
                cost: s[2],
                gradient: s[3],
            });
            qacc_at += nv;
            force_at += ne;
        }
        Ok(out)
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn storage_usage() -> wgpu::BufferUsages {
    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST
}

fn readback_usage() -> wgpu::BufferUsages {
    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let usage = if usage.contains(wgpu::BufferUsages::UNIFORM) {
        usage | wgpu::BufferUsages::COPY_DST
    } else {
        usage
    };
    molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        }
    )
}

fn read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<Vec<u8>> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| drop(tx.send(r)));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| Error::Gpu(format!("convex island readback: {e}")))?;
    rx.recv()
        .map_err(|e| Error::Gpu(format!("convex island readback: {e}")))?
        .map_err(|e| Error::Gpu(format!("convex island readback: {e}")))?;
    let bytes = molla_core::gpu_readback!(buffer.slice(..)).to_vec();
    buffer.unmap();
    Ok(bytes)
}
