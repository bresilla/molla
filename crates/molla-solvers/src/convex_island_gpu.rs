//! Batched solve of the convex constraint problem on the GPU, one workgroup
//! per island, in f32: Newton with a dense island Hessian, or conjugate
//! gradient preconditioned by the mass matrix for islands above a dof limit.
//!
//! The mass matrix is stored as dense blocks per dof tree and the Jacobian as
//! sparse rows. Residuals and iteration counts are reported per island; an
//! island that does not converge keeps its best iterate and is never an error.

use molla_core::{Error, Result};

use molla_math::{Real, Vec3};
use molla_sim::{Contacts, Model, State};

use crate::convex_constraints::{ConstraintKind, ConvexConstraintSolver, FrictionCone};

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
                    ConstraintKind::Interval | ConstraintKind::Disk => {
                        return Err(Error::Solver(
                            "the GPU island solve has no interval or disk rows".into(),
                        ));
                    }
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
        let read = Some(true);
        let (pipeline, layout) = pipeline(
            device,
            "convex island solve",
            include_str!("../shaders/convex_island.wgsl"),
            "solve",
            &[
                None,
                read,
                read,
                read,
                read,
                Some(false),
                Some(false),
                Some(false),
            ],
        );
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
        let words = |n: usize| (n.max(4) * 4) as u64;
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

/// A loose rigid body read by the device row builder of [`ResidentConvexWorlds`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuConvexBody {
    /// World centre of mass, then mass.
    pub com_mass: [f32; 4],
    /// Orientation quaternion (x, y, z, w).
    pub rotation: [f32; 4],
    /// Body-frame inertia about the centre of mass: xx, yy, zz, then xy, xz, yz.
    pub inertia_diag: [f32; 4],
    pub inertia_off: [f32; 4],
    /// Centre-of-mass linear velocity and world angular velocity.
    pub linear: [f32; 4],
    pub angular: [f32; 4],
    /// Applied force at the centre of mass and applied torque.
    pub force: [f32; 4],
    pub torque: [f32; 4],
}

fn v4(v: Vec3, w: Real) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, w as f32]
}

impl GpuConvexBody {
    /// Body `body` of `state`, at rest from applied loads.
    pub fn from_state(model: &Model, state: &State, body: usize) -> Result<Self> {
        let pose = state.body_q.host()?[body];
        let qd = state.body_qd.host()?[body];
        let com = pose.transform_point(model.body_com.host()?[body]);
        let i = model.body_inertia.host()?[body];
        let q = pose.rotation;
        Ok(Self {
            com_mass: v4(com, model.body_mass.host()?[body]),
            rotation: [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
            inertia_diag: v4(Vec3::new(i.x_axis.x, i.y_axis.y, i.z_axis.z), 0.0),
            inertia_off: v4(Vec3::new(i.y_axis.x, i.z_axis.x, i.z_axis.y), 0.0),
            linear: v4(qd.linear, 0.0),
            angular: v4(qd.angular, 0.0),
            force: [0.0; 4],
            torque: [0.0; 4],
        })
    }
}

/// A contact between two bodies of one world, read by [`ResidentConvexWorlds`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuConvexContact {
    /// Body a, body b (world slots, `u32::MAX` for static), condim, unused.
    pub bodies: [u32; 4],
    /// Contact point, then penetration depth.
    pub point_depth: [f32; 4],
    /// Unit normal from a towards b, then sliding friction.
    pub normal_mu: [f32; 4],
    /// Torsional and rolling friction, solref time constant and damping ratio.
    pub friction_solref: [f32; 4],
    /// solimp dmin, dmax, width and midpoint.
    pub solimp: [f32; 4],
    /// solimp power, then unused.
    pub power: [f32; 4],
}

impl GpuConvexContact {
    /// Contacts with the material rules of [`ConvexConstraintSolver`]; `slot`
    /// maps a model body index to its world slot (`None` for static bodies).
    pub fn from_contacts(
        model: &Model,
        contacts: &Contacts,
        slot: impl Fn(u32) -> Option<u32>,
    ) -> Result<Vec<Self>> {
        let n = contacts.count as usize;
        let (ai, bi) = (contacts.a_index.host()?, contacts.b_index.host()?);
        let (sa, sb) = (contacts.a_shape.host()?, contacts.b_shape.host()?);
        let (point, normal, depth) = (
            contacts.point.host()?,
            contacts.normal.host()?,
            contacts.depth.host()?,
        );
        let (mu, mu_t, mu_r) = (
            contacts.friction.host()?,
            contacts.torsional_friction.host()?,
            contacts.rolling_friction.host()?,
        );
        let material = |s: u32| {
            model
                .shape_contact_material
                .get(s as usize)
                .copied()
                .unwrap_or_default()
        };
        let moving = |s: u32| {
            model
                .shape_surface_velocity
                .get(s as usize)
                .is_some_and(|v| *v != Vec3::ZERO)
        };
        let mut out = Vec::with_capacity(n);
        for c in 0..n {
            let (a, b) = (slot(ai[c]), slot(bi[c]));
            let nrm = normal[c].normalize_or_zero();
            if (a.is_none() && b.is_none()) || nrm == Vec3::ZERO {
                continue;
            }
            if moving(sa[c]) || moving(sb[c]) {
                return Err(Error::Solver(
                    "device convex rows do not support surface velocity".into(),
                ));
            }
            let (ma, mb) = (material(sa[c]), material(sb[c]));
            let friction = mu[c].max(0.0);
            let dim = ma.cone_dim.max(mb.cone_dim).condim();
            let (solref, solimp) = (ma.solref.mix(mb.solref), ma.solimp.mix(mb.solimp));
            out.push(Self {
                bodies: [a.unwrap_or(u32::MAX), b.unwrap_or(u32::MAX), dim as u32, 0],
                point_depth: v4(point[c], depth[c]),
                normal_mu: v4(nrm, friction),
                friction_solref: [
                    mu_t[c]
                        .max(ma.torsional_friction)
                        .max(mb.torsional_friction)
                        .max(0.0) as f32,
                    mu_r[c]
                        .max(ma.rolling_friction)
                        .max(mb.rolling_friction)
                        .max(0.0) as f32,
                    solref.timeconst as f32,
                    solref.dampratio as f32,
                ],
                solimp: [
                    solimp.dmin as f32,
                    solimp.dmax as f32,
                    solimp.width as f32,
                    solimp.midpoint as f32,
                ],
                power: [solimp.power as f32, 0.0, 0.0, 0.0],
            });
        }
        Ok(out)
    }
}

/// Largest number of bodies per world of [`ResidentConvexWorlds`].
pub const MAX_WORLD_BODIES: u32 = 256;
/// Largest contact capacity per world of [`ResidentConvexWorlds`].
pub const MAX_WORLD_CONTACTS: u32 = 1024;

/// Shape of a [`ResidentConvexWorlds`] batch.
#[derive(Clone, Copy, Debug)]
pub struct ConvexWorldsConfig {
    pub worlds: u32,
    pub bodies_per_world: u32,
    pub contacts_per_world: u32,
    pub cone: FrictionCone,
    pub gravity: [f32; 3],
    pub impratio: f32,
    pub solve: ConvexIslandConfig,
}

/// Device-resident convex constraint solve of batched worlds of loose rigid
/// bodies: rows are built on the device from the body and contact buffers,
/// then every world is solved as one island, without a host round trip.
pub struct ResidentConvexWorlds {
    config: ConvexWorldsConfig,
    method: IslandMethod,
    build: wgpu::ComputePipeline,
    build_group: wgpu::BindGroup,
    solve: wgpu::ComputePipeline,
    solve_group: wgpu::BindGroup,
    build_params: wgpu::Buffer,
    solve_params: wgpu::Buffer,
    bodies: wgpu::Buffer,
    contacts: wgpu::Buffer,
    counts: wgpu::Buffer,
    islands: wgpu::Buffer,
    result: wgpu::Buffer,
    stats: wgpu::Buffer,
}

impl ResidentConvexWorlds {
    pub fn new(device: &wgpu::Device, config: ConvexWorldsConfig) -> Result<Self> {
        let (w, nb, nc) = (
            config.worlds as usize,
            config.bodies_per_world as usize,
            config.contacts_per_world as usize,
        );
        if w == 0
            || nb == 0
            || nc == 0
            || nb > MAX_WORLD_BODIES as usize
            || nc > MAX_WORLD_CONTACTS as usize
            || !config.gravity.iter().all(|g| g.is_finite())
            || !(config.impratio.is_finite() && config.impratio > 0.0)
        {
            return Err(Error::Gpu("invalid convex world batch shape".into()));
        }
        let limits = device.limits();
        if config.worlds > limits.max_compute_workgroups_per_dimension {
            return Err(Error::Gpu("too many worlds for one dispatch".into()));
        }
        let nv = 6 * nb;
        let method = if nv as u64 > u64::from(config.solve.newton_dof_limit.min(MAX_NEWTON_DOFS)) {
            IslandMethod::Cg
        } else {
            IslandMethod::Newton
        };
        let (rcap, ecap) = (10 * nc, 120 * nc);
        let fstride = 36 * nb + ecap + nv + 8 * nc;
        let ustride = (rcap + 1) + ecap + (nv + 1) + 2 * ecap + nv + (3 * nb + 1) + rcap;
        let newton_words = if method == IslandMethod::Newton {
            nv * nv
        } else {
            0
        };
        let scratch = newton_words + 36 * nb + 6 * nv + 3 * rcap + 36 * nc;
        let words = |n: usize| (n.max(4) * 4) as u64;
        let sizes = [
            words(w * nb * 32),
            words(w * nc * 24),
            words(w),
            words(w * 24),
            words(w * fstride),
            words(w * ustride),
            words(w * rcap * 4),
            words(w * (nv + rcap)),
            words(w * scratch),
            words(w * 8),
        ];
        if sizes
            .iter()
            .any(|&s| s > limits.max_storage_buffer_binding_size)
        {
            return Err(Error::Gpu(
                "convex world batch exceeds the storage binding limit".into(),
            ));
        }
        offset(w * scratch)?;
        offset(w * ustride)?;
        let labels = [
            "convex world bodies",
            "convex world contacts",
            "convex world contact counts",
            "convex world headers",
            "convex world floats",
            "convex world indices",
            "convex world rows",
            "convex world result",
            "convex world scratch",
            "convex world stats",
        ];
        let b: Vec<wgpu::Buffer> = labels
            .iter()
            .zip(sizes)
            .map(|(label, size)| buffer(device, label, size, storage_usage()))
            .collect();
        let build_params = buffer(
            device,
            "convex world build parameters",
            64,
            wgpu::BufferUsages::UNIFORM,
        );
        let solve_params = buffer(
            device,
            "convex world solve parameters",
            32,
            wgpu::BufferUsages::UNIFORM,
        );
        let (build, build_layout) = pipeline(
            device,
            "convex world rows",
            include_str!("../shaders/convex_rows.wgsl"),
            "build",
            &[
                None,
                Some(true),
                Some(true),
                Some(true),
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                Some(false),
            ],
        );
        let solver = ConvexIslandSolver::new(device);
        let group = |layout: &wgpu::BindGroupLayout, label: &str, entries: &[&wgpu::Buffer]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries
                    .iter()
                    .enumerate()
                    .map(|(binding, b)| wgpu::BindGroupEntry {
                        binding: binding as u32,
                        resource: b.as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            })
        };
        let build_group = group(
            &build_layout,
            "convex world rows bindings",
            &[
                &build_params,
                &b[0],
                &b[1],
                &b[2],
                &b[3],
                &b[4],
                &b[5],
                &b[6],
                &b[7],
            ],
        );
        let solve_group = group(
            &solver.layout,
            "convex world solve bindings",
            &[
                &solve_params,
                &b[3],
                &b[4],
                &b[5],
                &b[6],
                &b[7],
                &b[8],
                &b[9],
            ],
        );
        let mut b = b.into_iter();
        let (bodies, contacts, counts, islands) = (
            b.next().unwrap(),
            b.next().unwrap(),
            b.next().unwrap(),
            b.next().unwrap(),
        );
        let result = b.nth(3).unwrap();
        let stats = b.nth(1).unwrap();
        Ok(Self {
            config,
            method,
            build,
            build_group,
            solve: solver.pipeline,
            solve_group,
            build_params,
            solve_params,
            bodies,
            contacts,
            counts,
            islands,
            result,
            stats,
        })
    }

    /// Body buffer: `bodies_per_world` [`GpuConvexBody`] records per world.
    #[must_use]
    pub fn bodies(&self) -> &wgpu::Buffer {
        &self.bodies
    }

    /// Contact buffer: `contacts_per_world` [`GpuConvexContact`] slots per world.
    #[must_use]
    pub fn contacts(&self) -> &wgpu::Buffer {
        &self.contacts
    }

    /// Live contact count of each world (`u32`).
    #[must_use]
    pub fn contact_counts(&self) -> &wgpu::Buffer {
        &self.counts
    }

    /// Write the step size and the per-world bodies and contacts from the host.
    pub fn write(
        &self,
        queue: &wgpu::Queue,
        dt: f32,
        bodies: &[GpuConvexBody],
        contacts: &[Vec<GpuConvexContact>],
    ) -> Result<()> {
        let c = &self.config;
        if !(dt.is_finite() && dt > 0.0)
            || bodies.len() != (c.worlds * c.bodies_per_world) as usize
            || contacts.len() != c.worlds as usize
            || contacts
                .iter()
                .any(|w| w.len() > c.contacts_per_world as usize)
        {
            return Err(Error::Gpu(
                "convex world inputs do not match the batch".into(),
            ));
        }
        for world in contacts {
            for k in world {
                let ok = |s: u32| s == u32::MAX || s < c.bodies_per_world;
                if !ok(k.bodies[0]) || !ok(k.bodies[1]) || !matches!(k.bodies[2], 1 | 3 | 4 | 6) {
                    return Err(Error::Gpu(
                        "convex world contact has an invalid body or condim".into(),
                    ));
                }
            }
        }
        self.write_parameters(queue, dt);
        molla_core::gpu_write_buffer!(queue, &self.bodies, 0, bytemuck::cast_slice(bodies));
        let mut slots =
            vec![GpuConvexContact::default(); (c.worlds * c.contacts_per_world) as usize];
        for (w, world) in contacts.iter().enumerate() {
            let at = w * c.contacts_per_world as usize;
            slots[at..at + world.len()].copy_from_slice(world);
        }
        molla_core::gpu_write_buffer!(queue, &self.contacts, 0, bytemuck::cast_slice(&slots));
        let counts: Vec<u32> = contacts.iter().map(|w| w.len() as u32).collect();
        molla_core::gpu_write_buffer!(queue, &self.counts, 0, bytemuck::cast_slice(&counts));
        Ok(())
    }

    /// Write the build and solve parameters for step size `dt`.
    pub fn write_parameters(&self, queue: &wgpu::Queue, dt: f32) {
        let c = &self.config;
        let s = &c.solve;
        let mut build = [0u32; 16];
        build[..5].copy_from_slice(&[
            c.worlds,
            c.bodies_per_world,
            c.contacts_per_world,
            u32::from(c.cone == FrictionCone::Elliptic),
            u32::from(self.method == IslandMethod::Newton),
        ]);
        for (k, g) in c.gravity.iter().enumerate() {
            build[8 + k] = g.to_bits();
        }
        build[12] = dt.to_bits();
        build[13] = c.impratio.to_bits();
        let solve = [
            c.worlds,
            s.iterations,
            s.ls_iterations,
            0,
            s.tolerance.to_bits(),
            s.ls_tolerance.to_bits(),
            0,
            0,
        ];
        molla_core::gpu_write_buffer!(queue, &self.build_params, 0, bytemuck::cast_slice(&build));
        molla_core::gpu_write_buffer!(queue, &self.solve_params, 0, bytemuck::cast_slice(&solve));
    }

    /// Record the row build and the solve of every world.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("convex worlds"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.build);
        pass.set_bind_group(0, &self.build_group, &[]);
        pass.dispatch_workgroups(self.config.worlds, 1, 1);
        molla_core::gpu_metrics::record_dispatch();
        pass.set_pipeline(&self.solve);
        pass.set_bind_group(0, &self.solve_group, &[]);
        pass.dispatch_workgroups(self.config.worlds, 1, 1);
        molla_core::gpu_metrics::record_dispatch();
    }

    /// Accelerations (6 per body), row forces and diagnostics of every world.
    pub fn read(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<IslandSolution>> {
        let c = &self.config;
        let (w, nv, rcap) = (
            c.worlds as usize,
            6 * c.bodies_per_world as usize,
            10 * c.contacts_per_world as usize,
        );
        let copies = [&self.islands, &self.result, &self.stats];
        let reads: Vec<wgpu::Buffer> = copies
            .iter()
            .map(|b| buffer(device, "convex world readback", b.size(), readback_usage()))
            .collect();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("convex world readback"),
        });
        for (from, to) in copies.iter().zip(&reads) {
            encoder.copy_buffer_to_buffer(from, 0, to, 0, from.size());
        }
        queue.submit([encoder.finish()]);
        let headers: Vec<u32> = bytemuck::pod_collect_to_vec(&read(device, &reads[0])?);
        let values = floats(&read(device, &reads[1])?);
        let stats = floats(&read(device, &reads[2])?);
        Ok((0..w)
            .map(|i| {
                let ne = headers[24 * i + 1] as usize;
                let s = &stats[8 * i..8 * i + 8];
                let force_at = w * nv + i * rcap;
                IslandSolution {
                    qacc: values[i * nv..(i + 1) * nv].to_vec(),
                    force: values[force_at..force_at + ne].to_vec(),
                    method: self.method,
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
                }
            })
            .collect())
    }
}

/// Compute pipeline and layout; bindings are uniform (`None`) or storage
/// with the given read-only flag.
fn pipeline(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entry: &str,
    bindings: &[Option<bool>],
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &bindings
            .iter()
            .enumerate()
            .map(|(binding, kind)| wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: match kind {
                        None => wgpu::BufferBindingType::Uniform,
                        Some(read_only) => wgpu::BufferBindingType::Storage {
                            read_only: *read_only,
                        },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            })
            .collect::<Vec<_>>(),
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, layout)
}
