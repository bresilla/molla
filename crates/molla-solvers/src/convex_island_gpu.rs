//! Batched solve of the convex constraint problem on the GPU, one workgroup
//! per island, in f32: Newton with a dense island Hessian, or conjugate
//! gradient preconditioned by the mass matrix for islands above a dof limit.
//!
//! The mass matrix is stored as dense blocks per dof tree and the Jacobian as
//! sparse rows. Residuals and iteration counts are reported per island; an
//! island that does not converge keeps its best iterate and is never an error.

use molla_core::{Error, Result};

use crate::convex_constraints::{ConstraintKind, ConvexConstraintSolver};

const KIND_EQUALITY: f32 = 0.0;
const KIND_FRICTION_LOSS: f32 = 1.0;
const KIND_UNILATERAL: f32 = 2.0;
const KIND_CONE: f32 = 3.0;
const NO_CONE: u32 = u32::MAX;
/// Largest island solved by Newton; larger islands always use CG.
pub const MAX_NEWTON_DOFS: u32 = 512;

/// An elliptic friction cone over `dim` consecutive island rows.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConeBlock {
    /// First island row (the normal row).
    pub row: u32,
    /// Contact dimension: 3, 4 or 6.
    pub dim: u32,
    /// Regularized normal coefficient.
    pub mu_reg: f32,
    /// Sliding, sliding, torsional, rolling, rolling coefficients.
    pub mu: [f32; 5],
}

/// One island of the convex problem.
#[derive(Clone, Debug, Default)]
pub struct ConvexIsland {
    /// Source dof of each island dof.
    pub dofs: Vec<u32>,
    /// Source row of each island row.
    pub source_rows: Vec<u32>,
    /// Dof trees as (first island dof, size); trees are contiguous.
    pub trees: Vec<[u32; 2]>,
    /// Row-major mass block of each tree, implicit damping included.
    pub mass: Vec<f32>,
    /// CSR row starts of the Jacobian, `nefc + 1` entries.
    pub row_ptr: Vec<u32>,
    /// Island dof of each Jacobian entry.
    pub cols: Vec<u32>,
    /// Value of each Jacobian entry.
    pub vals: Vec<f32>,
    /// Per row: reference acceleration, `D = 1 / R`, friction loss, kind.
    pub rows: Vec<[f32; 4]>,
    pub cones: Vec<ConeBlock>,
    /// Unconstrained acceleration.
    pub smooth: Vec<f32>,
    /// Starting acceleration.
    pub warm: Vec<f32>,
    /// Cost scale `1 / (mean diag(M) nv)`.
    pub scale: f32,
}

fn find(p: &mut [usize], mut i: usize) -> usize {
    while p[i] != i {
        p[i] = p[p[i]];
        i = p[i];
    }
    i
}

impl ConvexIsland {
    #[must_use]
    pub fn nv(&self) -> usize {
        self.smooth.len()
    }

    #[must_use]
    pub fn nefc(&self) -> usize {
        self.rows.len()
    }

    fn mass_words(&self) -> usize {
        self.trees.iter().map(|t| (t[1] * t[1]) as usize).sum()
    }

    /// The problem of the last step of `solver`, split into islands of dof
    /// trees coupled by constraint blocks.
    pub fn from_solver(solver: &ConvexConstraintSolver) -> Result<Vec<Self>> {
        let mass = solver.mass();
        let rows = solver.rows();
        let ntree = mass.tree_count();
        let mut parent: Vec<usize> = (0..ntree).collect();
        let block_tree = |b: usize| -> Option<usize> {
            rows.block_rows(b)
                .flat_map(|r| rows.jacobian_row(r).0.iter())
                .map(|&c| mass.tree_of(c as usize))
                .next()
        };
        for b in 0..rows.block_count() {
            let Some(first) = block_tree(b) else { continue };
            for r in rows.block_rows(b) {
                for &c in rows.jacobian_row(r).0 {
                    let x = find(&mut parent, first);
                    let y = find(&mut parent, mass.tree_of(c as usize));
                    parent[x] = y;
                }
            }
        }
        let mut island_of_root = vec![usize::MAX; ntree];
        let mut members: Vec<Vec<usize>> = Vec::new();
        for t in 0..ntree {
            let root = find(&mut parent, t);
            if island_of_root[root] == usize::MAX {
                island_of_root[root] = members.len();
                members.push(Vec::new());
            }
            members[island_of_root[root]].push(t);
        }
        let mut blocks: Vec<Vec<usize>> = vec![Vec::new(); members.len()];
        for b in 0..rows.block_count() {
            if let Some(t) = block_tree(b) {
                blocks[island_of_root[find(&mut parent, t)]].push(b);
            }
        }
        let smooth = solver.smooth_acceleration();
        let (aref, reg) = (rows.reference_acceleration(), rows.regularizer());
        let mut local = vec![u32::MAX; mass.nv()];
        let mut out = Vec::with_capacity(members.len());
        for (trees, blocks) in members.iter().zip(&blocks) {
            let mut island = Self::default();
            let mut trace = 0.0;
            for &t in trees {
                let dofs = mass.tree_dofs(t);
                let start = island.dofs.len() as u32;
                island.trees.push([start, dofs.len() as u32]);
                for (k, &d) in dofs.iter().enumerate() {
                    local[d as usize] = start + k as u32;
                }
                island.dofs.extend_from_slice(dofs);
                let s = dofs.len();
                let at = island.mass.len();
                island.mass.resize(at + s * s, 0.0);
                for &d in dofs {
                    let i = (local[d as usize] - start) as usize;
                    for (&c, &v) in mass.row_cols(d as usize).iter().zip(mass.row(d as usize)) {
                        let j = (local[c as usize] - start) as usize;
                        island.mass[at + i * s + j] = v as f32;
                        island.mass[at + j * s + i] = v as f32;
                    }
                    trace += mass.diagonal(d as usize);
                }
            }
            island.row_ptr.push(0);
            for &b in blocks {
                let kind = match rows.block_kind(b) {
                    ConstraintKind::Equality => KIND_EQUALITY,
                    ConstraintKind::FrictionLoss => KIND_FRICTION_LOSS,
                    ConstraintKind::Limit
                    | ConstraintKind::ContactFrictionless
                    | ConstraintKind::ContactPyramidal => KIND_UNILATERAL,
                    ConstraintKind::ContactElliptic => KIND_CONE,
                };
                if kind == KIND_CONE {
                    let blk = &rows.blocks[b];
                    island.cones.push(ConeBlock {
                        row: island.rows.len() as u32,
                        dim: blk.dim as u32,
                        mu_reg: blk.mu_reg as f32,
                        mu: blk.mu.map(|m| m as f32),
                    });
                }
                for row in rows.block_rows(b) {
                    let (idx, val) = rows.jacobian_row(row);
                    for (&c, &v) in idx.iter().zip(val) {
                        island.cols.push(local[c as usize]);
                        island.vals.push(v as f32);
                    }
                    island.row_ptr.push(island.cols.len() as u32);
                    island.rows.push([
                        aref[row] as f32,
                        (1.0 / reg[row]) as f32,
                        rows.floss[row] as f32,
                        kind,
                    ]);
                    island.source_rows.push(row as u32);
                }
            }
            island.smooth = island
                .dofs
                .iter()
                .map(|&d| smooth[d as usize] as f32)
                .collect();
            island.warm = island.smooth.clone();
            let nv = island.dofs.len().max(1) as f64;
            island.scale = (1.0 / ((trace / nv).max(1.0e-15) * nv)) as f32;
            out.push(island);
        }
        Ok(out)
    }

    fn validate(&self) -> Result<()> {
        let (nv, ne) = (self.nv(), self.nefc());
        let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
        let rows_ok = self
            .rows
            .iter()
            .all(|r| finite(r) && r[1] > 0.0 && r[2] >= 0.0 && (0.0..=KIND_CONE).contains(&r[3]));
        let mut covered = 0u32;
        let trees_ok = self.trees.iter().all(|t| {
            let ok = t[0] == covered && t[1] > 0;
            covered += t[1];
            ok
        }) && covered as usize == nv;
        let jac_ok = self.row_ptr.len() == ne + 1
            && self.row_ptr[0] == 0
            && self.row_ptr.windows(2).all(|w| w[0] <= w[1])
            && *self.row_ptr.last().unwrap() as usize == self.cols.len()
            && self.cols.len() == self.vals.len()
            && self.cols.iter().all(|&c| (c as usize) < nv);
        let mut cone_rows = vec![false; ne];
        let cones_ok = self.cones.iter().all(|c| {
            let (r, d) = (c.row as usize, c.dim as usize);
            let ok = matches!(d, 3 | 4 | 6)
                && r + d <= ne
                && c.mu_reg.is_finite()
                && c.mu_reg > 0.0
                && c.mu.iter().all(|m| m.is_finite() && *m >= 0.0)
                && c.mu[..d.saturating_sub(1).min(5)].iter().all(|m| *m > 0.0)
                && (r..r + d).all(|i| self.rows[i][3] == KIND_CONE && !cone_rows[i]);
            for flag in cone_rows.iter_mut().skip(r).take(d) {
                *flag = true;
            }
            ok
        }) && self
            .rows
            .iter()
            .zip(&cone_rows)
            .all(|(r, &c)| (r[3] == KIND_CONE) == c);
        if self.mass.len() != self.mass_words()
            || self.smooth.len() != nv
            || self.warm.len() != nv
            || !finite(&self.mass)
            || !finite(&self.vals)
            || !finite(&self.smooth)
            || !finite(&self.warm)
            || !rows_ok
            || !trees_ok
            || !jac_ok
            || !cones_ok
            || !(self.scale.is_finite() && self.scale > 0.0)
        {
            return Err(Error::Solver(
                "convex island has inconsistent or non-finite data".into(),
            ));
        }
        Ok(())
    }
}

/// Iteration limits and tolerances of [`ConvexIslandSolver`].
#[derive(Clone, Copy, Debug)]
pub struct ConvexIslandConfig {
    pub iterations: u32,
    /// Scaled cost improvement or gradient norm at which the solve stops.
    pub tolerance: f32,
    pub ls_iterations: u32,
    /// Line search stops when the slope falls below this fraction of its start.
    pub ls_tolerance: f32,
    /// Islands with more dofs than this (at most [`MAX_NEWTON_DOFS`]) use
    /// conjugate gradient instead of Newton.
    pub newton_dof_limit: u32,
}

impl Default for ConvexIslandConfig {
    fn default() -> Self {
        Self {
            iterations: 100,
            tolerance: 1.0e-7,
            ls_iterations: 50,
            ls_tolerance: 0.01,
            newton_dof_limit: 512,
        }
    }
}

/// How the iteration loop of an island ended.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IslandStatus {
    IterationLimit,
    Converged,
}

/// Algorithm used for an island.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IslandMethod {
    Newton,
    Cg,
}

/// Accelerations, row forces and diagnostics of one island.
#[derive(Clone, Debug)]
pub struct IslandSolution {
    pub qacc: Vec<f32>,
    pub force: Vec<f32>,
    pub method: IslandMethod,
    pub iterations: u32,
    pub status: IslandStatus,
    pub cost: f32,
    /// Scaled gradient norm at the returned iterate.
    pub gradient: f32,
    /// Scaled cost decrease of the last iteration.
    pub improvement: f32,
    pub line_search_evaluations: u32,
    /// Newton iterations that fell back to the mass-matrix direction.
    pub fallback_steps: u32,
}

/// Compute pipeline of the island solve.
pub struct ConvexIslandSolver {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

#[derive(Default)]
struct Packed {
    header: Vec<u32>,
    fdata: Vec<f32>,
    udata: Vec<u32>,
    rows: Vec<[f32; 4]>,
    result: Vec<f32>,
    scratch: usize,
    methods: Vec<IslandMethod>,
}

fn offset(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::Gpu("island data exceeds u32 offsets".into()))
}

fn pack(islands: &[ConvexIsland], config: &ConvexIslandConfig) -> Result<Packed> {
    let mut p = Packed::default();
    let total_nv: usize = islands.iter().map(ConvexIsland::nv).sum();
    let mut force_at = total_nv;
    for island in islands {
        let (nv, ne) = (island.nv(), island.nefc());
        let method = if nv as u64 > u64::from(config.newton_dof_limit.min(MAX_NEWTON_DOFS)) {
            IslandMethod::Cg
        } else {
            IslandMethod::Newton
        };
        p.methods.push(method);
        let mass_at = p.fdata.len();
        p.fdata.extend_from_slice(&island.mass);
        let jval_at = p.fdata.len();
        p.fdata.extend_from_slice(&island.vals);
        let smooth_at = p.fdata.len();
        p.fdata.extend_from_slice(&island.smooth);
        let cone_at = p.fdata.len();
        for c in &island.cones {
            p.fdata
                .extend_from_slice(&[c.row as f32, c.dim as f32, c.mu_reg]);
            p.fdata.extend_from_slice(&c.mu);
        }
        let row_ptr_at = p.udata.len();
        p.udata.extend_from_slice(&island.row_ptr);
        let cols_at = p.udata.len();
        p.udata.extend_from_slice(&island.cols);
        let mut count = vec![0u32; nv + 1];
        for &c in &island.cols {
            count[c as usize + 1] += 1;
        }
        for i in 0..nv {
            count[i + 1] += count[i];
        }
        let csc_ptr_at = p.udata.len();
        p.udata.extend_from_slice(&count);
        let mut csc = vec![0u32; 2 * island.cols.len()];
        let mut fill = count;
        for r in 0..ne {
            for e in island.row_ptr[r]..island.row_ptr[r + 1] {
                let col = island.cols[e as usize] as usize;
                let slot = fill[col] as usize;
                csc[2 * slot] = r as u32;
                csc[2 * slot + 1] = e;
                fill[col] += 1;
            }
        }
        let csc_at = p.udata.len();
        p.udata.extend_from_slice(&csc);
        let dof_tree_at = p.udata.len();
        for (t, tree) in island.trees.iter().enumerate() {
            p.udata
                .extend(std::iter::repeat_n(t as u32, tree[1] as usize));
        }
        let trees_at = p.udata.len();
        let mut moff = 0u32;
        for tree in &island.trees {
            p.udata.extend_from_slice(&[tree[0], tree[1], moff]);
            moff += tree[1] * tree[1];
        }
        p.udata.push(moff);
        let row_cone_at = p.udata.len();
        let mut row_cone = vec![NO_CONE; ne];
        for (b, c) in island.cones.iter().enumerate() {
            for r in c.row..c.row + c.dim {
                row_cone[r as usize] = b as u32;
            }
        }
        p.udata.extend_from_slice(&row_cone);
        let row_at = p.rows.len();
        p.rows.extend_from_slice(&island.rows);
        let qacc_at = p.result.len();
        p.result.extend_from_slice(&island.warm);
        let newton_words = if method == IslandMethod::Newton {
            nv * nv
        } else {
            0
        };
        let words = [
            nv,
            ne,
            island.trees.len(),
            island.cones.len(),
            mass_at,
            jval_at,
            smooth_at,
            cone_at,
            row_ptr_at,
            cols_at,
            csc_ptr_at,
            csc_at,
            dof_tree_at,
            trees_at,
            row_cone_at,
            row_at,
            qacc_at,
            force_at,
            p.scratch,
            usize::from(method == IslandMethod::Cg),
        ];
        for w in words {
            p.header.push(offset(w)?);
        }
        p.header
            .extend_from_slice(&[island.scale.to_bits(), 0, 0, 0]);
        force_at += ne;
        p.scratch += newton_words + island.mass_words() + 6 * nv + 3 * ne + 36 * island.cones.len();
    }
    p.result.resize(force_at, 0.0);
    offset(p.scratch)?;
    offset(p.fdata.len())?;
    offset(p.udata.len())?;
    Ok(p)
}

impl ConvexIslandSolver {
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("convex island layout"),
            entries: &(0..8)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    count: None,
                    ty: wgpu::BindingType::Buffer {
                        ty: if binding == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage {
                                read_only: binding < 5,
                            }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                })
                .collect::<Vec<_>>(),
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("convex island solve"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/convex_island.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("convex island pipeline"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("convex island solve"),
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
        islands: &[ConvexIsland],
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
        let p = pack(islands, config)?;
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
        let sizes = [
            words(p.header.len()),
            words(p.fdata.len()),
            words(p.udata.len()),
            words(p.rows.len() * 4),
            words(p.result.len()),
            words(p.scratch),
            words(islands.len() * 8),
        ];
        if sizes
            .iter()
            .any(|&s| s > limits.max_storage_buffer_binding_size)
        {
            return Err(Error::Gpu(
                "island data exceeds the storage binding limit".into(),
            ));
        }
        let uniform = buffer(
            device,
            "convex island parameters",
            32,
            wgpu::BufferUsages::UNIFORM,
        );
        let labels = [
            "convex island headers",
            "convex island floats",
            "convex island indices",
            "convex island rows",
            "convex island result",
            "convex island scratch",
            "convex island stats",
        ];
        let storage: Vec<wgpu::Buffer> = labels
            .iter()
            .zip(sizes)
            .map(|(label, size)| buffer(device, label, size, storage_usage()))
            .collect();
        molla_core::gpu_write_buffer!(queue, &uniform, 0, bytemuck::cast_slice(&params));
        let uploads: [&[u8]; 5] = [
            bytemuck::cast_slice(&p.header),
            bytemuck::cast_slice(&p.fdata),
            bytemuck::cast_slice(&p.udata),
            bytemuck::cast_slice(&p.rows),
            bytemuck::cast_slice(&p.result),
        ];
        for (buf, bytes) in storage.iter().zip(uploads) {
            if !bytes.is_empty() {
                molla_core::gpu_write_buffer!(queue, buf, 0, bytes);
            }
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("convex island bindings"),
            layout: &self.layout,
            entries: &std::iter::once(&uniform)
                .chain(storage.iter())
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
            sizes[4],
            readback_usage(),
        );
        let stats_read = buffer(
            device,
            "convex island stats readback",
            sizes[6],
            readback_usage(),
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("convex island solve"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("convex island solve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(islands.len() as u32, 1, 1);
            molla_core::gpu_metrics::record_dispatch();
        }
        encoder.copy_buffer_to_buffer(&storage[4], 0, &result_read, 0, sizes[4]);
        encoder.copy_buffer_to_buffer(&storage[6], 0, &stats_read, 0, sizes[6]);
        queue.submit([encoder.finish()]);
        let values = floats(&read(device, &result_read)?);
        let stats = floats(&read(device, &stats_read)?);
        let total_nv: usize = islands.iter().map(ConvexIsland::nv).sum();
        let mut out = Vec::with_capacity(islands.len());
        let (mut qacc_at, mut force_at) = (0usize, total_nv);
        for (i, island) in islands.iter().enumerate() {
            let (nv, ne) = (island.nv(), island.nefc());
            let s = &stats[8 * i..8 * i + 8];
            out.push(IslandSolution {
                qacc: values[qacc_at..qacc_at + nv].to_vec(),
                force: values[force_at..force_at + ne].to_vec(),
                method: p.methods[i],
                iterations: s[0] as u32,
                status: if s[1] as u32 == 1 {
                    IslandStatus::Converged
                } else {
                    IslandStatus::IterationLimit
                },
                cost: s[2],
                gradient: s[3],
                line_search_evaluations: s[4] as u32,
                fallback_steps: s[5] as u32,
                improvement: s[7],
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
