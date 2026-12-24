//! Fused GPU-resident batched Hybrid Jacobian Coordinate Descent + Projected
//! Levenberg-Marquardt (HJCD-LM) inverse kinematics kernel.
//!
//! Executes all FK, orientation-aware GCD warm-start sweeps, 6-DOF SE(3)
//! Jacobians, sphere obstacle avoidance, box-constrained Cholesky LM steps,
//! and multi-seed best-candidate reduction inside one GPU command submission.

#[cfg(feature = "gpu")]
use molla_compute::Engine;
use molla_core::{Error, Result};
use molla_math::{Real, Transform};
use molla_sim::{JointType, Model};

pub const MAX_IK_DOFS: usize = 16;
pub const MAX_IK_SPHERES: usize = 8;
#[cfg(feature = "gpu")]
const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuIkJoint {
    /// xyz = X_p translation, w = limit_lo
    pub x_p_pos: [f32; 4],
    /// xyzw = X_p rotation quaternion
    pub x_p_rot: [f32; 4],
    /// xyz = X_c^-1 translation, w = limit_hi
    pub x_c_inv_pos: [f32; 4],
    /// xyzw = X_c^-1 rotation quaternion
    pub x_c_inv_rot: [f32; 4],
    /// xyz = signed unit joint axis (reversed baked in), w = type (0=prismatic, 1=revolute)
    pub axis_type: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuIkQuery {
    /// xyz = root world position, w = pos_weight
    pub base_pos: [f32; 4],
    /// xyzw = root world rotation quaternion
    pub base_rot: [f32; 4],
    /// xyz = target EE world position, w = rot_weight (0 = position-only)
    pub target_pos: [f32; 4],
    /// xyzw = target EE world rotation quaternion
    pub target_rot: [f32; 4],
    /// xyz = EE point_local on final chain link, w = posture_weight
    pub ee_local: [f32; 4],
    /// x = damping_init, y = damping_grow, z = damping_shrink, w = pos_tol
    pub params0: [f32; 4],
    /// x = rot_tol, y = step_tol, z = enforce_limits (0/1), w = sphere_weight
    pub params1: [f32; 4],
    /// x = chain_offset, y = n_dofs, z = sphere_offset, w = sphere_count
    pub meta: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuIkSphere {
    /// xyz = sphere world center, w = radius + margin
    pub center_rad: [f32; 4],
    /// xyz = point_local on monitored link, w = link_index (0..n_dofs-1)
    pub point_link: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuIkResult {
    pub q: [f32; MAX_IK_DOFS],
    /// x = pos_err (m), y = rot_err (rad), z = total_cost, w = converged*10000 + iters
    pub metrics: [f32; 4],
}

impl GpuIkResult {
    pub fn pos_err(&self) -> f32 {
        self.metrics[0]
    }
    pub fn rot_err(&self) -> f32 {
        self.metrics[1]
    }
    pub fn total_cost(&self) -> f32 {
        self.metrics[2]
    }
    pub fn converged(&self) -> bool {
        self.metrics[3] >= 5000.0
    }
    pub fn iters(&self) -> usize {
        let raw = if self.converged() {
            self.metrics[3] - 10000.0
        } else {
            self.metrics[3]
        };
        raw.max(0.0).round() as usize
    }
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct IkUniforms {
    query_count: u32,
    seeds_per_query: u32,
    hjcd_sweeps: u32,
    max_iter: u32,
    use_halton: u32,
    halton_offset: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Compact pre-compiled serial manipulator chain extracted from a `Model`.
#[derive(Clone, Debug)]
pub struct CompiledIkChain {
    pub articulation: usize,
    pub ee_body: usize,
    pub root_body: i32,
    pub joints: Vec<GpuIkJoint>,
    /// Articulation-local DOF index for each joint in `joints`.
    pub dof_indices: Vec<usize>,
    /// Global body index owned by each movable joint in `joints`.
    pub link_bodies: Vec<usize>,
    /// Total DOFs in the articulation.
    pub articulation_dofs: usize,
}

impl CompiledIkChain {
    /// Extract the movable revolute/prismatic kinematic chain from root to `ee_body`,
    /// folding any fixed joints into adjacent static joint frames.
    pub fn from_model(model: &Model, articulation: usize, ee_body: usize) -> Result<Self> {
        let (j_begin, j_end) = if model.articulation_count == 0 {
            (0, model.joint_count)
        } else {
            let starts = model.articulation_start.host()?;
            if articulation + 1 >= starts.len() {
                return Err(Error::Build(format!(
                    "batch_ik: articulation {articulation} out of range"
                )));
            }
            (
                starts[articulation] as usize,
                starts[articulation + 1] as usize,
            )
        };

        let joint_type = model.joint_type.host()?;
        let joint_parent = model.joint_parent.host()?;
        let joint_child = model.joint_child.host()?;
        let joint_x_p = model.joint_x_p.host()?;
        let joint_x_c = model.joint_x_c.host()?;
        let joint_axis = model.joint_axis.host()?;
        let joint_reversed = model.joint_reversed.host()?;
        let dof_offsets = model.joint_dof_offset.host()?;
        let limit_lo = model.joint_limit_lower.host()?;
        let limit_hi = model.joint_limit_upper.host()?;

        let qd_base = dof_offsets[j_begin] as usize;
        let articulation_dofs = dof_offsets[j_end] as usize - qd_base;

        // Walk parent pointers from ee_body to articulation root.
        let mut rev_joints = Vec::new();
        let mut walker = ee_body as i32;
        while walker >= 0 {
            let mut found = None;
            for j in j_begin..j_end {
                if joint_child[j] == walker {
                    found = Some(j);
                    break;
                }
            }
            let Some(j) = found else {
                break;
            };
            rev_joints.push(j);
            walker = joint_parent[j];
            if rev_joints.len() > (j_end - j_begin) {
                return Err(Error::Build(
                    "batch_ik: cycle detected in joint chain".into(),
                ));
            }
        }
        if rev_joints.is_empty() {
            return Err(Error::Build(format!(
                "batch_ik: body {ee_body} has no ancestor joints in articulation {articulation}"
            )));
        }
        let root_body = walker;
        rev_joints.reverse();

        let mut joints: Vec<GpuIkJoint> = Vec::new();
        let mut dof_indices: Vec<usize> = Vec::new();
        let mut link_bodies: Vec<usize> = Vec::new();
        let mut pending_fixed = Transform::IDENTITY;

        for j in rev_joints {
            let jt = joint_type[j];
            let xp = joint_x_p[j];
            let xc_inv = joint_x_c[j].inverse();
            if jt == JointType::Fixed as u32 {
                pending_fixed = pending_fixed.compose(&xp).compose(&xc_inv);
                continue;
            }
            if jt != JointType::Revolute as u32 && jt != JointType::Prismatic as u32 {
                return Err(Error::Build(format!(
                    "batch_ik: unsupported joint type {jt} in serial chain (only revolute/prismatic/fixed)"
                )));
            }
            if joints.len() >= MAX_IK_DOFS {
                return Err(Error::Build(format!(
                    "batch_ik: chain exceeds MAX_IK_DOFS ({MAX_IK_DOFS})"
                )));
            }

            let xp_folded = pending_fixed.compose(&xp);
            pending_fixed = Transform::IDENTITY;

            let dof_global = dof_offsets[j] as usize;
            let dof_local = dof_global - qd_base;
            let lo = limit_lo
                .get(dof_global)
                .copied()
                .unwrap_or(Real::NEG_INFINITY);
            let hi = limit_hi.get(dof_global).copied().unwrap_or(Real::INFINITY);
            let lo_f = if lo.is_finite() { lo as f32 } else { -1.0e6 };
            let hi_f = if hi.is_finite() { hi as f32 } else { 1.0e6 };

            let mut axis = joint_axis[j];
            if joint_reversed[j] != 0 {
                axis = -axis;
            }
            let type_f = if jt == JointType::Revolute as u32 {
                1.0
            } else {
                0.0
            };

            joints.push(GpuIkJoint {
                x_p_pos: [
                    xp_folded.position.x as f32,
                    xp_folded.position.y as f32,
                    xp_folded.position.z as f32,
                    lo_f,
                ],
                x_p_rot: [
                    xp_folded.rotation.x as f32,
                    xp_folded.rotation.y as f32,
                    xp_folded.rotation.z as f32,
                    xp_folded.rotation.w as f32,
                ],
                x_c_inv_pos: [
                    xc_inv.position.x as f32,
                    xc_inv.position.y as f32,
                    xc_inv.position.z as f32,
                    hi_f,
                ],
                x_c_inv_rot: [
                    xc_inv.rotation.x as f32,
                    xc_inv.rotation.y as f32,
                    xc_inv.rotation.z as f32,
                    xc_inv.rotation.w as f32,
                ],
                axis_type: [axis.x as f32, axis.y as f32, axis.z as f32, type_f],
            });
            dof_indices.push(dof_local);
            link_bodies.push(joint_child[j] as usize);
        }

        if joints.is_empty() {
            return Err(Error::Build(format!(
                "batch_ik: no movable joints found for body {ee_body}"
            )));
        }

        // Fold any trailing fixed joints into the last movable joint's x_c_inv.
        if pending_fixed != Transform::IDENTITY {
            let last = joints.last_mut().unwrap();
            let cur_xc_inv = Transform::new(
                molla_math::Vec3::new(
                    last.x_c_inv_pos[0] as Real,
                    last.x_c_inv_pos[1] as Real,
                    last.x_c_inv_pos[2] as Real,
                ),
                molla_math::Quat::from_xyzw(
                    last.x_c_inv_rot[0] as Real,
                    last.x_c_inv_rot[1] as Real,
                    last.x_c_inv_rot[2] as Real,
                    last.x_c_inv_rot[3] as Real,
                ),
            );
            let folded = cur_xc_inv.compose(&pending_fixed);
            last.x_c_inv_pos[0] = folded.position.x as f32;
            last.x_c_inv_pos[1] = folded.position.y as f32;
            last.x_c_inv_pos[2] = folded.position.z as f32;
            last.x_c_inv_rot = [
                folded.rotation.x as f32,
                folded.rotation.y as f32,
                folded.rotation.z as f32,
                folded.rotation.w as f32,
            ];
        }

        Ok(Self {
            articulation,
            ee_body,
            root_body,
            joints,
            dof_indices,
            link_bodies,
            articulation_dofs,
        })
    }

    pub fn link_index_for_body(&self, body: usize) -> Option<usize> {
        self.link_bodies.iter().position(|&b| b == body)
    }
}

/// Persistent GPU compute kernel for high-throughput batched HJCD-LM IK.
///
/// Reuses pipelines and storage buffers across frames for zero-allocation
/// RL / multi-arm real-time stepping (100 to 10,000+ parallel arms).
#[cfg(feature = "gpu")]
pub struct BatchIkKernel {
    device: wgpu::Device,
    queue: wgpu::Queue,
    solve_pipeline: wgpu::ComputePipeline,
    select_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    joints_buf: wgpu::Buffer,
    joints_cap: usize,
    queries_buf: wgpu::Buffer,
    queries_cap: usize,
    seeds_buf: wgpu::Buffer,
    seeds_cap: usize,
    spheres_buf: wgpu::Buffer,
    spheres_cap: usize,
    candidates_buf: wgpu::Buffer,
    candidates_cap: usize,
    best_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    best_cap: usize,
    uniforms_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

#[cfg(feature = "gpu")]
impl BatchIkKernel {
    pub fn new(engine: &Engine, initial_joints: &[GpuIkJoint]) -> Result<Self> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("BatchIkKernel: no GPU device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("BatchIkKernel: no GPU queue".into()))?
            .clone();
        Self::new_on_device(&device, &queue, initial_joints)
    }

    pub fn new_on_device(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        initial_joints: &[GpuIkJoint],
    ) -> Result<Self> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::batch_ik"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/batch_ik.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::batch_ik layout"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::batch_ik pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let solve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("molla::batch_ik solve"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("ik_solve_candidates"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let select_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("molla::batch_ik select"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("ik_select_best"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let joints_cap = initial_joints.len().max(16);
        let queries_cap = 128usize;
        let seeds_cap = queries_cap * MAX_IK_DOFS;
        let spheres_cap = 16usize;
        let candidates_cap = 128usize;
        let best_cap = 128usize;

        let joints_buf = make_storage(
            device,
            "molla::batch_ik joints",
            joints_cap * core::mem::size_of::<GpuIkJoint>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        if !initial_joints.is_empty() {
            molla_core::gpu_write_buffer!(
                queue,
                &joints_buf,
                0,
                bytemuck::cast_slice(initial_joints)
            );
        }

        let queries_buf = make_storage(
            device,
            "molla::batch_ik queries",
            queries_cap * core::mem::size_of::<GpuIkQuery>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let seeds_buf = make_storage(
            device,
            "molla::batch_ik seeds",
            seeds_cap * core::mem::size_of::<f32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let spheres_buf = make_storage(
            device,
            "molla::batch_ik spheres",
            spheres_cap * core::mem::size_of::<GpuIkSphere>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let candidates_buf = make_storage(
            device,
            "molla::batch_ik candidates",
            candidates_cap * core::mem::size_of::<GpuIkResult>(),
            wgpu::BufferUsages::STORAGE,
        );
        let best_buf = make_storage(
            device,
            "molla::batch_ik best",
            best_cap * core::mem::size_of::<GpuIkResult>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let staging_buf = make_storage(
            device,
            "molla::batch_ik staging",
            best_cap * core::mem::size_of::<GpuIkResult>(),
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let uniforms_buf = make_storage(
            device,
            "molla::batch_ik uniforms",
            core::mem::size_of::<IkUniforms>(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let bind_group = build_bind_group(
            device,
            &bind_group_layout,
            &joints_buf,
            &queries_buf,
            &seeds_buf,
            &spheres_buf,
            &candidates_buf,
            &best_buf,
            &uniforms_buf,
        );

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            solve_pipeline,
            select_pipeline,
            bind_group_layout,
            joints_buf,
            joints_cap,
            queries_buf,
            queries_cap,
            seeds_buf,
            seeds_cap,
            spheres_buf,
            spheres_cap,
            candidates_buf,
            candidates_cap,
            best_buf,
            staging_buf,
            best_cap,
            uniforms_buf,
            bind_group,
        })
    }

    /// Replace the uploaded chain joint definitions.
    pub fn upload_joints(&mut self, joints: &[GpuIkJoint]) {
        if joints.is_empty() {
            return;
        }
        if joints.len() > self.joints_cap {
            self.joints_cap = joints.len().next_power_of_two();
            self.joints_buf = make_storage(
                &self.device,
                "molla::batch_ik joints",
                self.joints_cap * core::mem::size_of::<GpuIkJoint>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            self.rebuild_bind_group();
        }
        molla_core::gpu_write_buffer!(
            &self.queue,
            &self.joints_buf,
            0,
            bytemuck::cast_slice(joints)
        );
    }

    fn ensure_capacities(
        &mut self,
        num_queries: usize,
        num_seeds_floats: usize,
        num_spheres: usize,
        num_candidates: usize,
    ) {
        let mut dirty = false;
        if num_queries > self.queries_cap {
            self.queries_cap = num_queries.next_power_of_two();
            self.queries_buf = make_storage(
                &self.device,
                "molla::batch_ik queries",
                self.queries_cap * core::mem::size_of::<GpuIkQuery>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            dirty = true;
        }
        if num_seeds_floats > self.seeds_cap {
            self.seeds_cap = num_seeds_floats.next_power_of_two();
            self.seeds_buf = make_storage(
                &self.device,
                "molla::batch_ik seeds",
                self.seeds_cap * core::mem::size_of::<f32>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            dirty = true;
        }
        if num_spheres > self.spheres_cap {
            self.spheres_cap = num_spheres.next_power_of_two();
            self.spheres_buf = make_storage(
                &self.device,
                "molla::batch_ik spheres",
                self.spheres_cap * core::mem::size_of::<GpuIkSphere>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            dirty = true;
        }
        if num_candidates > self.candidates_cap {
            self.candidates_cap = num_candidates.next_power_of_two();
            self.candidates_buf = make_storage(
                &self.device,
                "molla::batch_ik candidates",
                self.candidates_cap * core::mem::size_of::<GpuIkResult>(),
                wgpu::BufferUsages::STORAGE,
            );
            dirty = true;
        }
        if num_queries > self.best_cap {
            self.best_cap = num_queries.next_power_of_two();
            self.best_buf = make_storage(
                &self.device,
                "molla::batch_ik best",
                self.best_cap * core::mem::size_of::<GpuIkResult>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            self.staging_buf = make_storage(
                &self.device,
                "molla::batch_ik staging",
                self.best_cap * core::mem::size_of::<GpuIkResult>(),
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );
            dirty = true;
        }
        if dirty {
            self.rebuild_bind_group();
        }
    }

    fn rebuild_bind_group(&mut self) {
        self.bind_group = build_bind_group(
            &self.device,
            &self.bind_group_layout,
            &self.joints_buf,
            &self.queries_buf,
            &self.seeds_buf,
            &self.spheres_buf,
            &self.candidates_buf,
            &self.best_buf,
            &self.uniforms_buf,
        );
    }

    /// Reference to the GPU-resident winning output buffer (`queries.len()` entries).
    pub fn best_output_buffer(&self) -> &wgpu::Buffer {
        &self.best_buf
    }

    /// Upload batch inputs and encode both compute passes into `encoder` without
    /// readback (for zero-stall GPU-resident RL loops).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batch(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queries: &[GpuIkQuery],
        seed_q_padded: &[f32],
        spheres: &[GpuIkSphere],
        seeds_per_query: u32,
        hjcd_sweeps: u32,
        max_iter: u32,
        use_halton: bool,
        halton_offset: u32,
    ) -> Result<()> {
        if queries.is_empty() {
            return Ok(());
        }
        let seeds_per_query = seeds_per_query.max(1);
        let total_candidates = queries.len() * seeds_per_query as usize;
        let expected_seed_floats = if use_halton {
            queries.len() * MAX_IK_DOFS
        } else {
            total_candidates * MAX_IK_DOFS
        };
        if seed_q_padded.len() < expected_seed_floats {
            return Err(Error::Gpu(format!(
                "BatchIkKernel: seed_q len {} < expected {expected_seed_floats}",
                seed_q_padded.len()
            )));
        }

        self.ensure_capacities(
            queries.len(),
            seed_q_padded.len(),
            spheres.len().max(1),
            total_candidates,
        );

        molla_core::gpu_write_buffer!(
            &self.queue,
            &self.queries_buf,
            0,
            bytemuck::cast_slice(queries)
        );
        molla_core::gpu_write_buffer!(
            &self.queue,
            &self.seeds_buf,
            0,
            bytemuck::cast_slice(seed_q_padded)
        );
        if !spheres.is_empty() {
            molla_core::gpu_write_buffer!(
                &self.queue,
                &self.spheres_buf,
                0,
                bytemuck::cast_slice(spheres)
            );
        }

        let uniforms = IkUniforms {
            query_count: queries.len() as u32,
            seeds_per_query,
            hjcd_sweeps,
            max_iter,
            use_halton: u32::from(use_halton),
            halton_offset,
            _pad0: 0,
            _pad1: 0,
        };
        molla_core::gpu_write_buffer!(
            &self.queue,
            &self.uniforms_buf,
            0,
            bytemuck::bytes_of(&uniforms)
        );

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::batch_ik solve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.solve_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups((total_candidates as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            molla_core::gpu_metrics::record_dispatch();
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::batch_ik select"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.select_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups((queries.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            molla_core::gpu_metrics::record_dispatch();
        }
        Ok(())
    }

    /// Execute the full batched HJCD-LM solve in one GPU submission and read back
    /// the winning solution per query.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch(
        &mut self,
        queries: &[GpuIkQuery],
        seed_q_padded: &[f32],
        spheres: &[GpuIkSphere],
        seeds_per_query: u32,
        hjcd_sweeps: u32,
        max_iter: u32,
        use_halton: bool,
        halton_offset: u32,
    ) -> Result<Vec<GpuIkResult>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_batch(
            &mut encoder,
            queries,
            seed_q_padded,
            spheres,
            seeds_per_query,
            hjcd_sweeps,
            max_iter,
            use_halton,
            halton_offset,
        )?;
        let byte_len = (queries.len() * core::mem::size_of::<GpuIkResult>()) as u64;
        encoder.copy_buffer_to_buffer(&self.best_buf, 0, &self.staging_buf, 0, byte_len);
        self.queue.submit([encoder.finish()]);

        let slice = self.staging_buf.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| Error::Gpu("BatchIkKernel: map channel closed".into()))?
            .map_err(|e| Error::Gpu(format!("BatchIkKernel: map failed: {e:?}")))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| Error::Gpu(format!("BatchIkKernel: map range failed: {e:?}")))?;
        let results: Vec<GpuIkResult> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.staging_buf.unmap();
        Ok(results)
    }
}

#[cfg(feature = "gpu")]
fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(feature = "gpu")]
fn make_storage(
    device: &wgpu::Device,
    label: &str,
    size: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(32) as u64,
            usage,
            mapped_at_creation: false,
        }
    )
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn build_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    joints: &wgpu::Buffer,
    queries: &wgpu::Buffer,
    seeds: &wgpu::Buffer,
    spheres: &wgpu::Buffer,
    candidates: &wgpu::Buffer,
    best: &wgpu::Buffer,
    uniforms: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("molla::batch_ik bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: joints.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: queries.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: seeds.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: spheres.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: candidates.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: best.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: uniforms.as_entire_binding(),
            },
        ],
    })
}
