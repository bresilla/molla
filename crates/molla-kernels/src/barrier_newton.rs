//! C0 phase 2 — GPU barrier-Newton contact (host driver around
//! `shaders/barrier_newton.wgsl`).
//!
//! f32 port of `molla-solvers::barrier_contact` (the f64 oracle and
//! parity reference). The host drives the outer Newton loop and the
//! CCD-truncated Armijo backtracking with 64-byte scalar readbacks;
//! gradient, Hessian-vector products, the full PCG (with the f32
//! convergence freeze), the conservative TOI min-reduction, trial
//! energies, and the min-gap invariant scan all run on device.

use molla_core::{Error, Result};
use wgpu::util::DeviceExt;

mod friction;
mod geometry;
mod materials;
mod validation;

pub use friction::BarrierGpuFriction;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    vertex_count: u32,
    spring_count: u32,
    obstacle_count: u32,
    tri_count: u32,
    h: f32,
    dhat: f32,
    kappa_scale: f32,
    line_alpha: f32,
    gravity_x: f32,
    gravity_y: f32,
    gravity_z: f32,
    mu_k: f32,
    edge_count: u32,
    pair_capacity: u32,
    tet_count: u32,
    kappa_elastic: u32,
    mu_s_scale: f32,
    epsv: f32,
    strain_limit: f32,
    strain_scale: f32,
    grid_cell: f32,
    grid_slots: u32,
    grid_cap: u32,
    pair_source: u32,
}

const WG: u32 = 64;
/// Hash-grid bucket capacity (overflow raises the shared flag).
/// Flat cloth stacks are the worst case — every primitive lives in
/// one grid slab, so buckets run hot; 128 covers the test corpus with
/// margin and the overflow flag still guards the cliff.
const GRID_CAP: u32 = 128;

/// Analytic obstacle (mirror of the CPU oracle's enum).
#[derive(Copy, Clone, Debug)]
pub enum BarrierGpuObstacle {
    HalfSpace { n: [f32; 3], offset: f32 },
    Sphere { center: [f32; 3], radius: f32 },
}

/// One stretch spring (mirror of the CPU oracle).
#[derive(Copy, Clone, Debug)]
pub struct BarrierGpuSpring {
    pub a: u32,
    pub b: u32,
    pub rest: f32,
    pub k: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct BarrierGpuParams {
    pub dhat: f32,
    pub kappa_scale: f32,
    pub newton_tol: f32,
    pub max_newton_iters: usize,
    pub cg_iters: usize,
    /// Change of the energy, relative to the energy, below which an accepted step ends the
    /// Newton solve; 0 turns this off.
    pub settle_energy: f32,
    pub gravity: [f32; 3],
    /// μ_s = scale·μ_k, scale ≥ 1, μ_k from the [`BarrierGpuFriction`] table.
    pub friction_mu_s_scale: f32,
    /// Stick-well width as a velocity (e = ε_v·h).
    pub friction_epsv: f32,
    /// Hard strain limit (len/rest); 0 disables.
    pub strain_limit: f32,
    pub strain_barrier_scale: f32,
    /// Elasticity-inclusive κ (TOG 43.6): κ = scale·(m + h²·Σk)/h².
    pub elasticity_inclusive_kappa: bool,
    /// Use an LBVH broad phase (step-granularity, candidate lists
    /// valid for the whole step via travel-cap inflation) instead of
    /// the per-iterate hash grid. Robust to adversarial primitive-size
    /// distributions that overflow hash buckets; costs one position
    /// readback per step for the AABB build.
    pub use_lbvh: bool,
    /// Pairs the self-contact buffers hold for each vertex and each mesh edge; a step that finds
    /// more is refused. One pair takes 164 bytes, 180 with `use_lbvh`: at 32 a cloth grid
    /// (three edges a vertex) takes 21 MB per 1,000 vertices, 23 MB with `use_lbvh`, in
    /// proportion to this number.
    pub pairs_per_primitive: usize,
    /// Seed each Newton solve's CG from the previous direction
    /// (r = −g − H·p_prev). Near-converged steps then exit after one
    /// block.
    pub warm_start: bool,
    /// CG runs in blocks of this many iterations with a 64-byte
    /// residual readback between blocks — converged solves stop
    /// dispatching instead of running frozen no-ops.
    pub cg_block: usize,
    /// Reject intersecting input; completed steps always require valid geometry.
    pub reject_intersecting_start: bool,
}

impl Default for BarrierGpuParams {
    fn default() -> Self {
        Self {
            dhat: 1.0e-3,
            kappa_scale: 1.0e3,
            newton_tol: 1.0e-2,
            max_newton_iters: 12,
            cg_iters: 60,
            settle_energy: 1.0e-5,
            gravity: [0.0, -9.81, 0.0],
            friction_mu_s_scale: 1.0,
            friction_epsv: 1.0e-3,
            strain_limit: 0.0,
            strain_barrier_scale: 10.0,
            elasticity_inclusive_kappa: true,
            use_lbvh: false,
            pairs_per_primitive: 32,
            warm_start: true,
            cg_block: 15,
            reject_intersecting_start: true,
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct BarrierGpuStats {
    pub newton_iters: usize,
    /// Conjugate-gradient iterations dispatched over every Newton iteration.
    pub cg_iters: usize,
    /// Smallest gap at any ACCEPTED iterate this step.
    pub min_gap: f32,
    pub energy: f32,
    /// The solve reached `max_newton_iters` above `newton_tol`.
    pub hit_iter_cap: bool,
    /// The solve ended above `newton_tol` because no trial of the line search lowered the
    /// energy, or an accepted step changed it by less than `settle_energy` of itself.
    pub stalled: bool,
    /// ‖∇E‖∞ over the Newton scale `mass_max·d̂` at the final iterate.
    pub residual: f32,
}

pub struct BarrierNewtonGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
    bg_uniforms: wgpu::BindGroup,
    bg_topology: wgpu::BindGroup,
    bg_state: wgpu::BindGroup,
    bg_work: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    x_pos: wgpu::Buffer,
    vel: wgpu::Buffer,
    x_iter: wgpu::Buffer,
    cg_hd: wgpu::Buffer,
    scalars: wgpu::Buffer,
    scalar_stage: wgpu::Buffer,
    has_zero_rest_springs: bool,
    /// Whether any contact pair has friction.
    friction_on: bool,
    geometry: geometry::GeometryValidator,
    materials: Option<materials::Materials>,
    /// Whether committed positions passed contact validation.
    committed_contacts_valid: bool,
    vertex_count: u32,
    spring_count: u32,
    obstacle_count: u32,
    tri_count: u32,
    tet_count: u32,
    edge_count: u32,
    grid_cell: f32,
    grid_slots: u32,
    pair_capacity: u32,
    pair_count_buf: wgpu::Buffer,
    mass_max: f32,
    /// True once any CG solve has produced a direction (warm-start
    /// seed validity).
    warmed: bool,
    /// LBVH broad phases (mixed vert+tri, edges) + candidate buffers,
    /// present when `use_lbvh`.
    lbvh: Option<(
        molla_geometry::LbvhBroadPhase,
        molla_geometry::LbvhBroadPhase,
    )>,
    cand_meta: wgpu::Buffer,
    cand_vt: (wgpu::Buffer, wgpu::Buffer),
    cand_ee: (wgpu::Buffer, wgpu::Buffer),
    /// Host topology copies for the per-step AABB build.
    tris_host: Vec<[u32; 3]>,
    edges_host: Vec<[u32; 2]>,
    pub params: BarrierGpuParams,
}

const ENTRIES: &[&str] = &[
    "energy_pairs",
    "friction_lag",
    "pair_friction_lag",
    "grid_clear",
    "grid_insert_tris",
    "grid_insert_edges",
    "find_pairs_vt_grid",
    "find_pairs_ee_grid",
    "filter_pairs_vt_cand",
    "filter_pairs_ee_cand",
    "predict",
    "gradient",
    "hessian_mul",
    "vertex_block",
    "vertex_block_invert",
    "cg_init",
    "copy_p_to_d",
    "cg_init_warm",
    "cg_dot_init",
    "cg_dot_dhd",
    "cg_update_pr",
    "cg_dot_rz",
    "cg_update_d",
    "dot_grad_p",
    "ccd_alpha",
    "make_trial",
    "energy_vertex",
    "energy_spring",
    "reduce_energy_gap",
    "accept_trial",
    "stage_velocities",
    "commit",
];

impl BarrierNewtonGpu {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        positions: &[[f32; 3]],
        masses: &[f32],
        springs: &[BarrierGpuSpring],
        obstacles: &[BarrierGpuObstacle],
        params: BarrierGpuParams,
    ) -> Result<Self> {
        Self::new_with_mesh(
            device,
            queue,
            positions,
            masses,
            springs,
            obstacles,
            &[],
            &[],
            params,
        )
    }

    /// Phase 3b — self-collision: `triangles` become VT/EE barrier
    /// pairs discovered ON DEVICE each Newton iterate; `pinned_idx`
    /// vertices are true DoF removals (see the CPU oracle).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_mesh(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        positions: &[[f32; 3]],
        masses: &[f32],
        springs: &[BarrierGpuSpring],
        obstacles: &[BarrierGpuObstacle],
        triangles: &[[u32; 3]],
        pinned_idx: &[u32],
        params: BarrierGpuParams,
    ) -> Result<Self> {
        Self::new_full(
            device,
            queue,
            positions,
            masses,
            springs,
            obstacles,
            triangles,
            &[],
            pinned_idx,
            params,
        )
    }

    /// Full constructor — adds volumetric tets `(ids, k_v)`; rest
    /// volumes are measured from `positions`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_full(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        positions: &[[f32; 3]],
        masses: &[f32],
        springs: &[BarrierGpuSpring],
        obstacles: &[BarrierGpuObstacle],
        triangles: &[[u32; 3]],
        tets: &[([u32; 4], f32)],
        pinned_idx: &[u32],
        params: BarrierGpuParams,
    ) -> Result<Self> {
        Self::new_with_elastic_elements(
            device,
            queue,
            positions,
            masses,
            springs,
            obstacles,
            triangles,
            tets,
            pinned_idx,
            &[],
            params,
        )
    }

    /// Construct contact geometry and resident membrane/solid material elements.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_elastic_elements(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        positions: &[[f32; 3]],
        masses: &[f32],
        springs: &[BarrierGpuSpring],
        obstacles: &[BarrierGpuObstacle],
        triangles: &[[u32; 3]],
        tets: &[([u32; 4], f32)],
        pinned_idx: &[u32],
        elements: &[molla_sim::ElasticElement],
        params: BarrierGpuParams,
    ) -> Result<Self> {
        Self::new_with_friction(
            device,
            queue,
            positions,
            masses,
            springs,
            obstacles,
            triangles,
            tets,
            pinned_idx,
            elements,
            &BarrierGpuFriction::default(),
            params,
        )
    }

    /// The most general constructor: elastic elements and the Coulomb coefficients of the
    /// contacts.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_friction(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        positions: &[[f32; 3]],
        masses: &[f32],
        springs: &[BarrierGpuSpring],
        obstacles: &[BarrierGpuObstacle],
        triangles: &[[u32; 3]],
        tets: &[([u32; 4], f32)],
        pinned_idx: &[u32],
        elements: &[molla_sim::ElasticElement],
        friction: &BarrierGpuFriction,
        params: BarrierGpuParams,
    ) -> Result<Self> {
        params.validate()?;
        friction.validate(positions.len(), obstacles.len())?;
        validation::mesh(
            positions, masses, springs, obstacles, triangles, tets, pinned_idx,
        )?;
        let has_zero_rest_springs = springs.iter().any(|s| s.rest == 0.0);
        validation::strain_limit(&params, has_zero_rest_springs)?;
        let prepared_materials =
            materials::Prepared::new(device, positions, elements, springs, tets)?;
        let n = positions.len();
        // Spring CSR.
        let mut counts = vec![0u32; n + 1];
        for s in springs {
            counts[s.a as usize + 1] += 1;
            counts[s.b as usize + 1] += 1;
        }
        for i in 1..counts.len() {
            counts[i] += counts[i - 1];
        }
        let offsets = counts.clone();
        let mut cursor = counts;
        let mut entries = vec![0u32; offsets[n] as usize];
        for (sid, s) in springs.iter().enumerate() {
            for node in [s.a as usize, s.b as usize] {
                entries[cursor[node] as usize] = sid as u32;
                cursor[node] += 1;
            }
        }
        // Obstacle rows.
        let mut ob_rows: Vec<[f32; 4]> = Vec::with_capacity(obstacles.len() * 2);
        for ob in obstacles {
            match *ob {
                BarrierGpuObstacle::HalfSpace { n, offset } => {
                    ob_rows.push([0.0, n[0], n[1], n[2]]);
                    ob_rows.push([offset, 0.0, 0.0, 0.0]);
                }
                BarrierGpuObstacle::Sphere { center, radius } => {
                    ob_rows.push([1.0, center[0], center[1], center[2]]);
                    ob_rows.push([radius, 0.0, 0.0, 0.0]);
                }
            }
        }
        if ob_rows.is_empty() {
            ob_rows.push([0.0; 4]);
            ob_rows.push([0.0; 4]);
        }
        // Unique edges from the triangle set (same as the CPU oracle).
        let mut edge_set = std::collections::BTreeSet::new();
        for t in triangles {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                edge_set.insert((a.min(b), a.max(b)));
            }
        }
        let edge_rows: Vec<[u32; 4]> = edge_set.iter().map(|&(a, b)| [a, b, 0, 0]).collect();
        let tri_rows: Vec<[u32; 4]> = triangles.iter().map(|t| [t[0], t[1], t[2], 0]).collect();
        let mut pinned_mask = vec![0u32; n];
        for &i in pinned_idx {
            pinned_mask[i as usize] = 1;
        }
        let pair_capacity =
            validation::pair_capacity(device, params.pairs_per_primitive, n + edge_rows.len())?;
        // Tet rows + rest volumes measured from the initial positions.
        let tet_id_rows: Vec<[u32; 4]> = tets.iter().map(|(ids, _)| *ids).collect();
        let tet_kv_v0: Vec<[f32; 2]> = tets
            .iter()
            .map(|(ids, kv)| {
                let p = |k: usize| positions[ids[k] as usize];
                let sub3 = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                let e1 = sub3(p(1), p(0));
                let e2 = sub3(p(2), p(0));
                let e3 = sub3(p(3), p(0));
                let cx = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let v0 = (cx[0] * e3[0] + cx[1] * e3[1] + cx[2] * e3[2]) / 6.0;
                [*kv, v0]
            })
            .collect();

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::barrier_newton"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/barrier_newton.wgsl").into()),
        });
        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout_uniforms = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::barrier_newton uniforms"),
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
        let layout_topology = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::barrier_newton topology"),
            entries: &(0..15).map(|i| storage_entry(i, true)).collect::<Vec<_>>(),
        });
        let layout_state = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::barrier_newton state"),
            entries: &(0..5).map(|i| storage_entry(i, false)).collect::<Vec<_>>(),
        });
        let layout_work = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::barrier_newton work"),
            entries: &(0..23)
                .map(|i| storage_entry(i, (13..=17).contains(&i)))
                .collect::<Vec<_>>(),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::barrier_newton pl"),
            bind_group_layouts: &[
                Some(&layout_uniforms),
                Some(&layout_topology),
                Some(&layout_state),
                Some(&layout_work),
            ],
            immediate_size: 0,
        });
        let mut pipes = std::collections::HashMap::new();
        for &entry in ENTRIES {
            pipes.insert(
                entry,
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(&format!("molla::barrier_newton::{entry}")),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                }),
            );
        }

        let usage_rw = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let init_u32 = |label: &str, data: &[u32]| {
            molla_core::gpu_buffer_init!(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(data),
                    usage: wgpu::BufferUsages::STORAGE,
                }
            )
        };
        let init_f32 = |label: &str, data: &[f32]| {
            molla_core::gpu_buffer_init!(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(data),
                    usage: wgpu::BufferUsages::STORAGE,
                }
            )
        };
        let a_ids: Vec<u32> = springs.iter().map(|s| s.a).collect();
        let b_ids: Vec<u32> = springs.iter().map(|s| s.b).collect();
        let rests: Vec<f32> = springs.iter().map(|s| s.rest).collect();
        let ks: Vec<f32> = springs.iter().map(|s| s.k).collect();
        let one = [0.0f32];
        let spring_a = init_u32(
            "bn.spring_a",
            if a_ids.is_empty() { &[0][..] } else { &a_ids },
        );
        let spring_b = init_u32(
            "bn.spring_b",
            if b_ids.is_empty() { &[0][..] } else { &b_ids },
        );
        let rest_buf = init_f32("bn.rest", if rests.is_empty() { &one[..] } else { &rests });
        let k_buf = init_f32("bn.k", if ks.is_empty() { &one[..] } else { &ks });
        let mut ksum = vec![0.0f32; n.max(1)];
        for s in springs {
            ksum[s.a as usize] += s.k;
            ksum[s.b as usize] += s.k;
        }
        let ksum_buf = init_f32("bn.vertex_ksum", &ksum);
        let mass_buf = init_f32("bn.mass", masses);
        let csr_off = init_u32("bn.csr_off", &offsets);
        let csr_ent = init_u32(
            "bn.csr_ent",
            if entries.is_empty() {
                &[0][..]
            } else {
                &entries
            },
        );
        let ob_buf = molla_core::gpu_buffer_init!(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("bn.obstacles"),
                contents: bytemuck::cast_slice(&ob_rows),
                usage: wgpu::BufferUsages::STORAGE,
            }
        );
        let dummy_u4 = [[0u32; 4]];
        let tri_buf = molla_core::gpu_buffer_init!(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("bn.tris"),
                contents: bytemuck::cast_slice(if tri_rows.is_empty() {
                    &dummy_u4[..]
                } else {
                    &tri_rows
                }),
                usage: wgpu::BufferUsages::STORAGE,
            }
        );
        let edge_buf = molla_core::gpu_buffer_init!(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("bn.edges"),
                contents: bytemuck::cast_slice(if edge_rows.is_empty() {
                    &dummy_u4[..]
                } else {
                    &edge_rows
                }),
                usage: wgpu::BufferUsages::STORAGE,
            }
        );
        let pinned_buf = init_u32("bn.pinned", &pinned_mask);
        let friction_buf = init_u32(
            "bn.friction",
            &friction.packed(positions.len(), obstacles.len()),
        );
        let tet_ids_buf = molla_core::gpu_buffer_init!(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("bn.tet_ids"),
                contents: bytemuck::cast_slice(if tet_id_rows.is_empty() {
                    &dummy_u4[..]
                } else {
                    &tet_id_rows
                }),
                usage: wgpu::BufferUsages::STORAGE,
            }
        );
        let dummy_f2 = [[0.0f32; 2]];
        let tet_kv_buf = molla_core::gpu_buffer_init!(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("bn.tet_kv_v0"),
                contents: bytemuck::cast_slice(if tet_kv_v0.is_empty() {
                    &dummy_f2[..]
                } else {
                    &tet_kv_v0
                }),
                usage: wgpu::BufferUsages::STORAGE,
            }
        );

        let slab = (n.max(1) * 16) as u64;
        let mk = |label: &str, bytes: u64| {
            molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes.max(16),
                    usage: usage_rw,
                    mapped_at_creation: false,
                }
            )
        };
        let x_pos = mk("bn.x", slab);
        let vel = mk("bn.v", slab);
        let x_tilde = mk("bn.x_tilde", slab);
        let x_iter = mk("bn.x_iter", slab);
        let x_try = mk("bn.x_try", slab);
        let grad = mk("bn.grad", slab);
        let p_dir = mk("bn.p", slab);
        let cg_r = mk("bn.r", slab);
        let cg_d = mk("bn.d", slab);
        let cg_hd = mk("bn.hd", slab);
        let part = mk(
            "bn.part",
            ((n + springs.len() + pair_capacity as usize).max(1) * 4) as u64,
        );
        let scalars = mk("bn.scalars", 64);
        let pc_block = mk("bn.pc_block", (n.max(1) * 48) as u64);
        let scalar_stage = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("bn.scalar_stage"),
                size: 64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }
        );
        let pair_meta = mk("bn.pair_meta", u64::from(pair_capacity) * 16);
        let pair_wts = mk("bn.pair_wts", u64::from(pair_capacity) * 16);
        let pair_count_buf = mk("bn.pair_count", 16);
        let fric_lag = mk(
            "bn.fric_lag",
            (n.max(1) * obstacles.len().max(1) * 16) as u64,
        );
        // Grid sizing from the REST mesh: cell ≥ max primitive extent
        // + 3·d̂ (the strain limit bounds growth; without one, a
        // heavily stretched mesh can outgrow its cells — documented).
        let mut max_ext = 0.0f32;
        let ext3 = |a: [f32; 3], b: [f32; 3]| {
            (a[0] - b[0])
                .abs()
                .max((a[1] - b[1]).abs())
                .max((a[2] - b[2]).abs())
        };
        for t in triangles {
            let (pa, pb, pc) = (
                positions[t[0] as usize],
                positions[t[1] as usize],
                positions[t[2] as usize],
            );
            max_ext = max_ext
                .max(ext3(pa, pb))
                .max(ext3(pb, pc))
                .max(ext3(pa, pc));
        }
        let grid_cell = (1.5 * max_ext + 3.0 * params.dhat).max(6.0 * params.dhat);
        let grid_slots = (16 * (triangles.len() + edge_rows.len()))
            .next_power_of_two()
            .max(64) as u32;
        let cand_cap = pair_capacity as u64;
        let cand_meta = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("bn.cand_meta"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        let mk_cand = |label: &str| {
            molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: cand_cap * 4,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }
            )
        };
        let cand_vt = (mk_cand("bn.cand_vt_a"), mk_cand("bn.cand_vt_b"));
        let cand_ee = (mk_cand("bn.cand_ee_a"), mk_cand("bn.cand_ee_b"));
        let mk_lag = |label: &str, stride: u64| {
            molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: cand_cap * 16 * stride,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }
            )
        };
        let lag_meta = mk_lag("bn.lag_meta", 1);
        let lag_wts = mk_lag("bn.lag_wts", 1);
        let lag_nl = mk_lag("bn.lag_nl", 1);
        let lag_anchors = mk_lag("bn.lag_anchors", 4);
        let lbvh = if params.use_lbvh && !triangles.is_empty() {
            let dev = std::sync::Arc::new(device.clone());
            let qu = std::sync::Arc::new(queue.clone());
            let vt = molla_geometry::LbvhBroadPhase::new(
                dev.clone(),
                qu.clone(),
                (n + triangles.len()).max(2),
                pair_capacity as usize,
            )?;
            let ee = molla_geometry::LbvhBroadPhase::new(
                dev,
                qu,
                edge_rows.len().max(2),
                pair_capacity as usize,
            )?;
            Some((vt, ee))
        } else {
            None
        };
        let grid_count_buf = mk("bn.grid_count", u64::from(2 * grid_slots) * 4);
        let grid_items = mk(
            "bn.grid_items",
            u64::from(2 * grid_slots) * u64::from(GRID_CAP) * 4,
        );
        let p0: Vec<[f32; 4]> = positions.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect();
        molla_core::gpu_write_buffer!(queue, &x_pos, 0, bytemuck::cast_slice(&p0));
        molla_core::gpu_write_buffer!(queue, &vel, 0, &vec![0u8; slab as usize]);

        let uniform_buf = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("bn.uniforms"),
                size: core::mem::size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        fn entry(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buf.as_entire_binding(),
            }
        }
        let bg_uniforms = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bn.bg_uniforms"),
            layout: &layout_uniforms,
            entries: &[entry(0, &uniform_buf)],
        });
        let bg_topology = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bn.bg_topology"),
            layout: &layout_topology,
            entries: &[
                entry(0, &spring_a),
                entry(1, &spring_b),
                entry(2, &rest_buf),
                entry(3, &k_buf),
                entry(4, &ksum_buf),
                entry(5, &mass_buf),
                entry(6, &csr_off),
                entry(7, &csr_ent),
                entry(8, &ob_buf),
                entry(9, &tri_buf),
                entry(10, &edge_buf),
                entry(11, &pinned_buf),
                entry(12, &tet_ids_buf),
                entry(13, &tet_kv_buf),
                entry(14, &friction_buf),
            ],
        });
        let bg_state = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bn.bg_state"),
            layout: &layout_state,
            entries: &[
                entry(0, &x_pos),
                entry(1, &vel),
                entry(2, &x_tilde),
                entry(3, &x_iter),
                entry(4, &x_try),
            ],
        });
        let bg_work = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bn.bg_work"),
            layout: &layout_work,
            entries: &[
                entry(0, &grad),
                entry(1, &p_dir),
                entry(2, &cg_r),
                entry(3, &cg_d),
                entry(4, &cg_hd),
                entry(5, &part),
                entry(6, &scalars),
                entry(7, &pair_meta),
                entry(8, &pair_wts),
                entry(9, &pair_count_buf),
                entry(10, &fric_lag),
                entry(11, &grid_count_buf),
                entry(12, &grid_items),
                entry(13, &cand_meta),
                entry(14, &cand_vt.0),
                entry(15, &cand_vt.1),
                entry(16, &cand_ee.0),
                entry(17, &cand_ee.1),
                entry(18, &lag_meta),
                entry(19, &lag_wts),
                entry(20, &lag_nl),
                entry(21, &lag_anchors),
                entry(22, &pc_block),
            ],
        });

        let geometry = geometry::GeometryValidator::new(
            device,
            queue,
            positions,
            triangles,
            [
                edge_rows.len() as u32,
                springs.len() as u32,
                tets.len() as u32,
                obstacles.len() as u32,
            ],
            [
                &x_iter,
                &x_pos,
                &vel,
                &x_tilde,
                &grad,
                &tri_buf,
                &edge_buf,
                &pinned_buf,
                &ob_buf,
                &spring_a,
                &spring_b,
                &rest_buf,
                &tet_ids_buf,
                &tet_kv_buf,
            ],
        )?;
        let materials = prepared_materials.map(|prepared| {
            materials::Materials::new(
                device,
                prepared,
                &uniform_buf,
                &pinned_buf,
                [&x_iter, &x_try, &cg_d, &p_dir, &x_pos],
                [&grad, &cg_hd, &part, &scalars, &pc_block],
            )
        });
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipes,
            bg_uniforms,
            bg_topology,
            bg_state,
            bg_work,
            uniform_buf,
            x_pos,
            vel,
            x_iter,
            cg_hd,
            scalars,
            scalar_stage,
            has_zero_rest_springs,
            friction_on: friction.any(),
            geometry,
            materials,
            committed_contacts_valid: false,
            vertex_count: n as u32,
            spring_count: springs.len() as u32,
            obstacle_count: obstacles.len() as u32,
            tri_count: triangles.len() as u32,
            tet_count: tets.len() as u32,
            edge_count: edge_rows.len() as u32,
            grid_cell,
            grid_slots,
            pair_capacity,
            pair_count_buf,
            mass_max: masses
                .iter()
                .zip(&pinned_mask)
                .filter(|&(_, &pinned)| pinned == 0)
                .map(|(&m, _)| m)
                .fold(0.0, f32::max),
            warmed: false,
            lbvh,
            cand_meta,
            cand_vt,
            cand_ee,
            tris_host: triangles.to_vec(),
            edges_host: edge_set.iter().map(|&(a, b)| [a, b]).collect(),
            params,
        })
    }

    fn write_uniforms(&self, h: f32, line_alpha: f32) {
        let u = Uniforms {
            vertex_count: self.vertex_count,
            spring_count: self.spring_count,
            obstacle_count: self.obstacle_count,
            tri_count: self.tri_count,
            h,
            dhat: self.params.dhat,
            kappa_scale: self.params.kappa_scale,
            line_alpha,
            gravity_x: self.params.gravity[0],
            gravity_y: self.params.gravity[1],
            gravity_z: self.params.gravity[2],
            mu_k: if self.friction_on { 1.0 } else { 0.0 },
            edge_count: self.edge_count,
            pair_capacity: self.pair_capacity,
            tet_count: self.tet_count,
            kappa_elastic: u32::from(self.params.elasticity_inclusive_kappa),
            mu_s_scale: self.params.friction_mu_s_scale,
            epsv: self.params.friction_epsv,
            strain_limit: self.params.strain_limit,
            strain_scale: self.params.strain_barrier_scale,
            grid_cell: self.grid_cell,
            grid_slots: self.grid_slots,
            grid_cap: GRID_CAP,
            pair_source: u32::from(self.params.use_lbvh && self.lbvh.is_some()),
        };
        molla_core::gpu_write_buffer!(self.queue, &self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    fn run(&self, names: &[(&str, u32)]) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bn.encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bn.pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bg_uniforms, &[]);
            pass.set_bind_group(1, &self.bg_topology, &[]);
            pass.set_bind_group(2, &self.bg_state, &[]);
            pass.set_bind_group(3, &self.bg_work, &[]);
            for &(name, groups) in names {
                pass.set_pipeline(&self.pipes[name]);
                molla_core::gpu_metrics::record_dispatch();
                pass.dispatch_workgroups(groups, 1, 1);
                if let Some(materials) = &self.materials
                    && materials.encode_after(&mut pass, name)
                {
                    pass.set_bind_group(0, &self.bg_uniforms, &[]);
                    pass.set_bind_group(1, &self.bg_topology, &[]);
                    pass.set_bind_group(2, &self.bg_state, &[]);
                    pass.set_bind_group(3, &self.bg_work, &[]);
                }
            }
        }
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    fn read_scalars(&self) -> Result<[f32; 16]> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&self.scalars, 0, &self.scalar_stage, 0, 64);
        self.queue.submit(std::iter::once(encoder.finish()));
        let slice = self.scalar_stage.slice(..);
        let (tx, rx) = std::sync::mpsc::channel::<Result<()>>();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r.map_err(|e| Error::Gpu(format!("bn map: {e:?}"))))
                .ok();
        });
        let result = (|| {
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| Error::Gpu(format!("bn poll: {e:?}")))?;
            rx.recv()
                .map_err(|e| Error::Gpu(format!("bn recv: {e:?}")))??;
            let data = molla_core::gpu_readback!(slice);
            let mut out = [0.0f32; 16];
            out.copy_from_slice(bytemuck::cast_slice(&data));
            Ok(out)
        })();
        self.scalar_stage.unmap();
        result
    }

    /// Evaluate energy + min-gap + grad_inf of `x_iter + alpha·p` into
    /// the scalars buffer.
    fn eval_trial(&self, h: f32, alpha: f32) {
        self.write_uniforms(h, alpha);
        let gv = self.vertex_count.div_ceil(WG).max(1);
        let gs = self.spring_count.div_ceil(WG).max(1);
        let mut plan: Vec<(&str, u32)> = vec![
            ("make_trial", gv),
            ("energy_vertex", gv),
            ("energy_spring", gs),
        ];
        if self.tri_count > 0 {
            plan.push(("energy_pairs", self.pair_capacity.div_ceil(WG).max(1)));
        }
        plan.push(("reduce_energy_gap", 1));
        self.run(&plan);
    }

    /// The error of a full pair buffer, with the settings that lower the number of pairs.
    fn pair_overflow(&self, buffer: &str) -> Error {
        let capacity = self.pair_capacity;
        Error::Solver(if self.params.use_lbvh && self.lbvh.is_some() {
            format!(
                "barrier_newton: {buffer} buffer overflow: the tree search found more than \
                 {capacity} pairs; raise pairs_per_primitive, lower the Newton iteration limit, \
                 which widens its boxes, lower dhat or use longer mesh edges"
            )
        } else {
            format!(
                "barrier_newton: {buffer} buffer overflow: more than {capacity} pairs (raise \
                 pairs_per_primitive) or {GRID_CAP} primitives in one grid cell (set use_lbvh); \
                 lower dhat or use longer mesh edges of similar length"
            )
        })
    }

    /// One implicit step with input and final-geometry validation.
    pub fn step(&mut self, h: f32) -> Result<BarrierGpuStats> {
        let result = self.step_inner(h);
        if result.is_err() {
            self.warmed = false;
        } else {
            self.commit_step(h);
        }
        result
    }

    /// Solve and read the candidate state before committing either GPU array.
    pub fn step_with_readback(
        &mut self,
        h: f32,
    ) -> Result<(BarrierGpuStats, Vec<[f32; 3]>, Vec<[f32; 3]>)> {
        self.step_readback(h, Self::read_vec3)
    }

    fn step_readback(
        &mut self,
        h: f32,
        mut read: impl FnMut(&Self, &wgpu::Buffer) -> Result<Vec<[f32; 3]>>,
    ) -> Result<(BarrierGpuStats, Vec<[f32; 3]>, Vec<[f32; 3]>)> {
        let result = (|| {
            let stats = self.step_inner(h)?;
            self.write_uniforms(h, 0.0);
            self.run(&[("stage_velocities", self.vertex_count.div_ceil(WG).max(1))]);
            let positions = read(self, &self.x_iter)?;
            let velocities = read(self, &self.cg_hd)?;
            Ok((stats, positions, velocities))
        })();
        if result.is_err() {
            self.warmed = false;
        } else {
            self.commit_step(h);
        }
        result
    }

    fn step_inner(&mut self, h: f32) -> Result<BarrierGpuStats> {
        self.params.validate()?;
        validation::timestep(h)?;
        validation::strain_limit(&self.params, self.has_zero_rest_springs)?;
        let gv = self.vertex_count.div_ceil(WG).max(1);
        self.write_uniforms(h, 0.0);
        self.run(&[("predict", gv)]);
        self.validate_geometry(h, false)?;
        if self.friction_on && self.obstacle_count > 0 {
            let gf = (self.vertex_count * self.obstacle_count)
                .div_ceil(WG)
                .max(1);
            self.run(&[("friction_lag", gf)]);
        }
        // Pair-friction lag: discover pairs ONCE at the committed
        // positions (x_iter = x_pos after predict) and freeze the set,
        // frames, λ and anchors for the whole step — the IPC
        // semi-implicit lag, now on device.
        if self.friction_on && self.tri_count > 0 {
            molla_core::gpu_write_buffer!(self.queue, &self.pair_count_buf, 0, &[0u8; 16]);
            let g_cap = self.pair_capacity.div_ceil(WG).max(1);
            if self.params.use_lbvh && self.lbvh.is_some() {
                // (candidate buffers are filled by the LBVH block
                // below at the same committed positions — run the lag
                // AFTER it; handled by ordering: the LBVH block comes
                // next, then the lag dispatch.)
            } else {
                let g_clear = (2 * self.grid_slots).div_ceil(WG).max(1);
                let g_tri = self.tri_count.div_ceil(WG).max(1);
                let g_edge = self.edge_count.div_ceil(WG).max(1);
                self.run(&[
                    ("grid_clear", g_clear),
                    ("grid_insert_tris", g_tri),
                    ("grid_insert_edges", g_edge),
                    ("find_pairs_vt_grid", gv),
                    ("find_pairs_ee_grid", g_edge),
                    ("pair_friction_lag", g_cap),
                ]);
            }
        }
        // LBVH broad phase, ONCE per step: AABBs from committed
        // positions, inflated so the candidate set stays a superset
        // for every Newton iterate (3·d̂ margin + the travel cap's
        // ≤ d̂-per-accepted-step bound × the iteration budget).
        if self.params.use_lbvh && self.lbvh.is_some() && self.tri_count > 0 {
            let inflate = f64::from(self.params.dhat) * (3.0 + self.params.max_newton_iters as f64);
            let p = self.read_positions()?;
            let vpos: Vec<molla_math::Vec3> = p
                .iter()
                .map(|q| molla_math::Vec3::new(f64::from(q[0]), f64::from(q[1]), f64::from(q[2])))
                .collect();
            let d = molla_math::Vec3::splat(inflate);
            let mut mixed: Vec<(molla_math::Vec3, molla_math::Vec3)> =
                Vec::with_capacity(vpos.len() + self.tris_host.len());
            for v in &vpos {
                mixed.push((*v - d, *v + d));
            }
            for t in &self.tris_host {
                let (a, b, c) = (
                    vpos[t[0] as usize],
                    vpos[t[1] as usize],
                    vpos[t[2] as usize],
                );
                mixed.push((a.min(b).min(c) - d, a.max(b).max(c) + d));
            }
            let edges_aabb: Vec<(molla_math::Vec3, molla_math::Vec3)> = self
                .edges_host
                .iter()
                .map(|e| {
                    let (a, b) = (vpos[e[0] as usize], vpos[e[1] as usize]);
                    (a.min(b) - d, a.max(b) + d)
                })
                .collect();
            let Some((vt_bvh, ee_bvh)) = self.lbvh.as_mut() else {
                unreachable!()
            };
            vt_bvh.dispatch_no_readback(&mixed)?;
            ee_bvh.dispatch_no_readback(&edges_aabb)?;
            // Copy the device pair lists into the barrier's candidate
            // slots (counts into cand_meta[0], [1]).
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bn.cand_copy"),
                });
            let cap_bytes = u64::from(self.pair_capacity) * 4;
            let (vt_count, vt_a, vt_b) = vt_bvh.pair_buffers();
            enc.copy_buffer_to_buffer(vt_count, 0, &self.cand_meta, 0, 4);
            enc.copy_buffer_to_buffer(vt_a, 0, &self.cand_vt.0, 0, cap_bytes);
            enc.copy_buffer_to_buffer(vt_b, 0, &self.cand_vt.1, 0, cap_bytes);
            let (ee_count, ee_a, ee_b) = ee_bvh.pair_buffers();
            enc.copy_buffer_to_buffer(ee_count, 0, &self.cand_meta, 4, 4);
            enc.copy_buffer_to_buffer(ee_a, 0, &self.cand_ee.0, 0, cap_bytes);
            enc.copy_buffer_to_buffer(ee_b, 0, &self.cand_ee.1, 0, cap_bytes);
            self.queue.submit(std::iter::once(enc.finish()));
            if self.friction_on {
                let g_cap = self.pair_capacity.div_ceil(WG).max(1);
                self.run(&[
                    ("filter_pairs_vt_cand", g_cap),
                    ("filter_pairs_ee_cand", g_cap),
                    ("pair_friction_lag", g_cap),
                ]);
            }
        }

        let mut stats = BarrierGpuStats {
            min_gap: f32::INFINITY,
            ..Default::default()
        };
        // A zero Newton budget would commit the predictor with the
        // invariant unreported — always evaluate at least one iterate.
        let newton_budget = self.params.max_newton_iters.max(1);
        // Same characteristic scale as the CPU oracle: the inertia
        // term of moving the heaviest vertex by one dhat. newton_tol
        // is much looser than the f64 oracle's — f32 gradient noise
        // makes 1e-6-relative unreachable (measured: the solve stalls
        // at ~1e-2 relative and burns the full iteration budget).
        let scale = (self.mass_max * self.params.dhat).max(1.0e-20);
        let tol = self.params.newton_tol * scale;

        let mut settled = false;
        for it in 0..=newton_budget {
            // Rebuild the self-pair active set ON DEVICE, then
            // gradient + baseline energy/gap/grad_inf (α = 0 trial).
            self.write_uniforms(h, 0.0);
            if self.tri_count > 0 {
                // Zero only the per-iterate slots (count + overflow) —
                // slots [2]/[3] hold the step-level friction lag.
                molla_core::gpu_write_buffer!(self.queue, &self.pair_count_buf, 0, &[0u8; 8]);
                if self.params.use_lbvh && self.lbvh.is_some() {
                    let g_cand = self.pair_capacity.div_ceil(WG).max(1);
                    self.run(&[
                        ("filter_pairs_vt_cand", g_cand),
                        ("filter_pairs_ee_cand", g_cand),
                    ]);
                } else {
                    let g_clear = (2 * self.grid_slots).div_ceil(WG).max(1);
                    let g_tri = self.tri_count.div_ceil(WG).max(1);
                    let g_edge = self.edge_count.div_ceil(WG).max(1);
                    self.run(&[
                        ("grid_clear", g_clear),
                        ("grid_insert_tris", g_tri),
                        ("grid_insert_edges", g_edge),
                        ("find_pairs_vt_grid", gv),
                        ("find_pairs_ee_grid", g_edge),
                    ]);
                }
            }
            self.run(&[("gradient", gv)]);
            self.eval_trial(h, 0.0);
            let s = self.read_scalars()?;
            materials::Materials::check(s[13])?;
            let (e0, gap0, g_inf) = (s[7], s[8], s[9]);
            if !e0.is_finite() || !gap0.is_finite() || !g_inf.is_finite() {
                return Err(Error::Solver(
                    "barrier_newton: nonfinite Newton evaluation".into(),
                ));
            }
            if s[10] != 0.0 {
                return Err(self.pair_overflow("self-pair"));
            }
            if s[11] != 0.0 {
                return Err(self.pair_overflow("friction-lag"));
            }
            stats.min_gap = stats.min_gap.min(gap0);
            stats.residual = g_inf / scale;
            if g_inf <= tol {
                stats.newton_iters = it;
                stats.energy = e0;
                return self.finish_step(h, stats);
            }
            if settled {
                stats.stalled = true;
                break;
            }
            if it == newton_budget {
                stats.hit_iter_cap = true;
                break;
            }
            stats.newton_iters = it + 1;
            self.run(&[("vertex_block", gv), ("vertex_block_invert", gv)]);

            // Device PCG (fixed iterations; the freeze makes overshoot
            // a no-op — the APIC lesson).
            // Warm start (r = −g − H·p_prev) unless this is the very
            // first solve; then BLOCKED CG — one submission per block,
            // a 4-byte residual readback between blocks, early exit on
            // convergence (the freeze already makes overshoot safe;
            // blocking stops paying for it).
            if self.params.warm_start && (it > 0 || self.warmed) {
                self.run(&[
                    ("copy_p_to_d", gv),
                    ("hessian_mul", gv),
                    ("cg_init_warm", gv),
                    ("cg_dot_init", 1),
                ]);
            } else {
                self.run(&[("cg_init", gv), ("cg_dot_init", 1)]);
            }
            let block = self.params.cg_block.max(1);
            let mut done = 0;
            while done < self.params.cg_iters {
                let iters = block.min(self.params.cg_iters - done);
                let mut cg_plan: Vec<(&str, u32)> = Vec::with_capacity(iters * 5);
                for _ in 0..iters {
                    cg_plan.extend_from_slice(&[
                        ("hessian_mul", gv),
                        ("cg_dot_dhd", 1),
                        ("cg_update_pr", gv),
                        ("cg_dot_rz", 1),
                        ("cg_update_d", gv),
                    ]);
                }
                self.run(&cg_plan);
                done += iters;
                stats.cg_iters += iters;
                let sc = self.read_scalars()?;
                materials::Materials::check(sc[13])?;
                if !sc[4].is_finite() || !sc[5].is_finite() {
                    return Err(Error::Solver(
                        "barrier_newton: nonfinite CG residual".into(),
                    ));
                }
                // rz vs the solve's initial ‖r‖² — same scale the
                // freeze uses.
                if sc[14] <= 1.0e-10 * sc[5].max(1.0e-30) {
                    break;
                }
            }
            self.warmed = true;

            // CCD cap + slope, then Armijo backtracking.
            self.run(&[("ccd_alpha", 1), ("dot_grad_p", 1)]);
            let s2 = self.read_scalars()?;
            materials::Materials::check(s2[13])?;
            let alpha_max = s2[6];
            let slope = s2[1];
            if !alpha_max.is_finite() || !slope.is_finite() {
                return Err(Error::Solver(
                    "barrier_newton: nonfinite line search".into(),
                ));
            }
            let mut alpha = alpha_max;
            let mut accepted = false;
            let mut e_new = e0;
            for _ in 0..30 {
                self.eval_trial(h, alpha);
                let st = self.read_scalars()?;
                if st[7] <= e0 + 1.0e-4 * alpha * slope {
                    stats.min_gap = stats.min_gap.min(st[8]);
                    self.run(&[("accept_trial", gv)]);
                    accepted = true;
                    e_new = st[7];
                    stats.energy = e_new;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                stats.stalled = true;
                break;
            }
            // A step that barely changes the energy ends the solve once the residual at the
            // new iterate is taken.
            settled = (e0 - e_new).abs() <= self.params.settle_energy * e0.abs().max(1.0e-12);
        }
        self.finish_step(h, stats)
    }

    fn finish_step(&self, h: f32, stats: BarrierGpuStats) -> Result<BarrierGpuStats> {
        self.validate_geometry(h, true)?;
        Ok(stats)
    }

    fn commit_step(&mut self, h: f32) {
        self.write_uniforms(h, 0.0);
        let gv = self.vertex_count.div_ceil(WG).max(1);
        self.run(&[("commit", gv)]);
        self.committed_contacts_valid = true;
    }

    fn validate_geometry(&self, h: f32, final_state: bool) -> Result<()> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bn.geometry.encoder"),
            });
        self.geometry.encode(
            &self.queue,
            &mut encoder,
            h,
            self.params.strain_limit,
            final_state,
            final_state
                || (self.params.reject_intersecting_start && !self.committed_contacts_valid),
            &self.scalars,
        )?;
        if let Some(materials) = &self.materials {
            materials.validate(&mut encoder, &self.scalars);
        }
        self.queue.submit([encoder.finish()]);
        let status = self.read_scalars()?;
        geometry::GeometryValidator::check(status[12].to_bits(), final_state)?;
        materials::Materials::check(status[13])
    }

    fn read_vec3(&self, buf: &wgpu::Buffer) -> Result<Vec<[f32; 3]>> {
        let n = self.vertex_count as usize;
        let bytes = (n.max(1) * 16) as u64;
        let stage = molla_core::gpu_create_buffer!(
            self.device,
            &wgpu::BufferDescriptor {
                label: Some("bn.stage_v"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(buf, 0, &stage, 0, bytes);
        self.queue.submit(std::iter::once(encoder.finish()));
        let slice = stage.slice(..);
        let (tx, rx) = std::sync::mpsc::channel::<Result<()>>();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r.map_err(|e| Error::Gpu(format!("bn map v: {e:?}"))))
                .ok();
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("bn poll v: {e:?}")))?;
        rx.recv()
            .map_err(|e| Error::Gpu(format!("bn recv v: {e:?}")))??;
        let data = molla_core::gpu_readback!(slice);
        let v: Vec<[f32; 4]> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        stage.unmap();
        Ok(v.into_iter().take(n).map(|r| [r[0], r[1], r[2]]).collect())
    }

    /// Vertex count (topology identity for rebuild detection).
    pub fn vertex_count(&self) -> usize {
        self.vertex_count as usize
    }

    pub fn read_positions(&self) -> Result<Vec<[f32; 3]>> {
        self.read_vec3(&self.x_pos)
    }

    pub fn read_velocities(&self) -> Result<Vec<[f32; 3]>> {
        self.read_vec3(&self.vel)
    }

    pub fn set_velocities(&self, v: &[[f32; 3]]) -> Result<()> {
        if v.len() != self.vertex_count as usize {
            return Err(Error::Solver("barrier_newton: velocity length".into()));
        }
        if !v.iter().flatten().all(|value| value.is_finite()) {
            return Err(Error::Solver("barrier_newton: nonfinite velocity".into()));
        }
        let rows: Vec<[f32; 4]> = v.iter().map(|v| [v[0], v[1], v[2], 0.0]).collect();
        molla_core::gpu_write_buffer!(self.queue, &self.vel, 0, bytemuck::cast_slice(&rows));
        Ok(())
    }
}

#[cfg(all(test, feature = "resource-counters"))]
mod publication_tests;

#[cfg(test)]
mod shader_tests {
    #[test]
    fn shader_parses_and_validates() {
        let source = include_str!("../shaders/barrier_newton.wgsl");
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        if let Err(error) = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        {
            panic!("{}", error.emit_to_string(source));
        }
    }
}
