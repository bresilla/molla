//! Gravity compensation and Cartesian/joint-space arm controllers.

#[cfg(feature = "gpu")]
use crate::compute::Engine;
use crate::core::{BodyId, Error, Result};
use crate::ik::{BatchIkConfig, BatchIkSolver, CompiledChain, IkResult, IkTarget};
#[cfg(feature = "gpu")]
use crate::kernels::InverseDynamicsKernel;
use crate::math::Real;
use crate::rnea;
use crate::sim::{Control, JointTargetMode, Model, State};

/// Static gravity compensation torques `G(q)` for one articulation.
pub fn gravity_compensation_torques(
    model: &Model,
    state: &State,
    articulation: usize,
) -> Result<Vec<Real>> {
    rnea::gravity_torques(model, state, articulation)
}

/// Coriolis, centrifugal, and gravity bias torques `C(q, qd) * qd + G(q)`.
pub fn coriolis_gravity_torques(
    model: &Model,
    state: &State,
    articulation: usize,
) -> Result<Vec<Real>> {
    rnea::bias_torques(model, state, articulation)
}

/// Write RNEA gravity (or Coriolis + gravity) feedforward into `control.joint_force`
/// for a single articulation.
pub fn apply_gravity_compensation_articulation(
    model: &Model,
    state: &State,
    articulation: usize,
    control: &mut Control,
    include_coriolis: bool,
) -> Result<()> {
    let tau = if include_coriolis {
        coriolis_gravity_torques(model, state, articulation)?
    } else {
        gravity_compensation_torques(model, state, articulation)?
    };
    let (dof_begin, dof_end) = articulation_dof_span(model, articulation)?;
    let forces = control.joint_force.host_mut()?;
    if dof_end > forces.len() || tau.len() != dof_end - dof_begin {
        return Err(Error::Solver(
            "apply_gravity_compensation: DOF span mismatch".into(),
        ));
    }
    forces[dof_begin..dof_end].copy_from_slice(&tau);
    Ok(())
}

/// Write RNEA gravity (or Coriolis + gravity) feedforward into `control.joint_force`
/// for every articulation in `model`.
pub fn apply_gravity_compensation(
    model: &Model,
    state: &State,
    control: &mut Control,
    include_coriolis: bool,
) -> Result<()> {
    let art_count = if model.articulation_count == 0 {
        usize::from(model.joint_count > 0)
    } else {
        model.articulation_count
    };
    for art in 0..art_count {
        apply_gravity_compensation_articulation(model, state, art, control, include_coriolis)?;
    }
    Ok(())
}

/// GPU RNEA bias-torque feedforward (`C(q, qd) * qd + G(q)`) writing directly
/// into `control.joint_force` on the device with zero CPU readback.
#[cfg(feature = "gpu")]
pub struct GpuGravityComp {
    kernel: InverseDynamicsKernel,
    zero_qdd_buf: wgpu::Buffer,
    tau_scratch: wgpu::Buffer,
    contiguous_dofs: bool,
}

#[cfg(feature = "gpu")]
impl GpuGravityComp {
    pub fn new(engine: &Engine, model: &Model) -> Result<Self> {
        let kernel = InverseDynamicsKernel::new(engine, model)?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("GpuGravityComp::new: no device".into()))?;
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("GpuGravityComp::new: no queue".into()))?;
        let len = kernel.dof_total().max(1);
        let zero_qdd_buf = kernel.create_dof_buffer(device, "molla::grav_comp zero_qdd");
        let zeros = vec![0.0_f32; len];
        molla_core::gpu_write_buffer!(queue, &zero_qdd_buf, 0, bytemuck::cast_slice(&zeros));
        let tau_scratch = kernel.create_dof_buffer(device, "molla::grav_comp tau");
        let contiguous_dofs = kernel.dof_total() == model.joint_dof_total;
        Ok(Self {
            kernel,
            zero_qdd_buf,
            tau_scratch,
            contiguous_dofs,
        })
    }

    /// Dispatch RNEA (`qdd = 0`) directly into `control.joint_force`'s GPU buffer.
    pub fn dispatch_into_control(
        &self,
        engine: &Engine,
        model: &Model,
        state: &State,
        control: &Control,
    ) -> Result<()> {
        if !self.contiguous_dofs {
            return Err(Error::Gpu(
                "GpuGravityComp::dispatch_into_control requires contiguous articulation DOFs"
                    .into(),
            ));
        }
        let tau_buf = control.joint_force.device_buffer().ok_or_else(|| {
            Error::Gpu("GpuGravityComp: control.joint_force has no device buffer".into())
        })?;
        self.kernel
            .dispatch(engine, model, state, &self.zero_qdd_buf, tau_buf)
    }

    /// Dispatch RNEA (`qdd = 0`) and read all bias torques back to host.
    pub fn compute_host(&self, engine: &Engine, model: &Model, state: &State) -> Result<Vec<Real>> {
        self.kernel
            .dispatch(engine, model, state, &self.zero_qdd_buf, &self.tau_scratch)?;
        let raw = self.kernel.read_back(engine, &self.tau_scratch)?;
        Ok(raw
            .into_iter()
            .take(self.kernel.dof_total())
            .map(|v| v as Real)
            .collect())
    }
}

/// PD drive and feedforward parameters for a serial arm.
#[derive(Clone, Debug)]
pub struct ArmPdConfig {
    pub kp: Vec<Real>,
    pub kd: Vec<Real>,
    pub max_force: Vec<Real>,
    pub gravity_compensation: bool,
    pub include_coriolis: bool,
}

impl ArmPdConfig {
    pub fn uniform(n_dofs: usize, kp: Real, kd: Real, max_force: Real) -> Self {
        Self {
            kp: vec![kp; n_dofs],
            kd: vec![kd; n_dofs],
            max_force: vec![max_force; n_dofs],
            gravity_compensation: true,
            include_coriolis: false,
        }
    }
}

/// Batched Cartesian-IK + PD + RNEA gravity-compensation controller for one or
/// more identical serial manipulators in a `Model`.
pub struct ArmController {
    articulations: Vec<usize>,
    dof_offsets: Vec<usize>,
    n_dofs: usize,
    ik: BatchIkSolver,
    pd: ArmPdConfig,
    #[cfg(feature = "gpu")]
    gpu_grav: Option<GpuGravityComp>,
    seed_scratch: Vec<Vec<Real>>,
}

impl ArmController {
    /// Construct a CPU controller for `articulations` sharing the kinematic
    /// structure of `reference_ee_body` on `articulations[0]`.
    pub fn new_cpu(
        model: &Model,
        articulations: Vec<usize>,
        reference_ee_body: BodyId,
        ik_config: BatchIkConfig,
        pd: ArmPdConfig,
    ) -> Result<Self> {
        let ref_art = *articulations.first().ok_or_else(|| {
            Error::Build("ArmController: at least one articulation is required".into())
        })?;
        let ik = BatchIkSolver::new(model, ref_art, reference_ee_body.0 as usize)?
            .with_config(ik_config);
        let n_dofs = ik.chain.n_dofs();
        let dof_offsets = validate_controller_layout(model, &articulations, n_dofs, &pd)?;
        let seed_scratch = vec![vec![0.0; n_dofs]; articulations.len()];
        Ok(Self {
            articulations,
            dof_offsets,
            n_dofs,
            ik,
            pd,
            #[cfg(feature = "gpu")]
            gpu_grav: None,
            seed_scratch,
        })
    }

    /// Construct a GPU-accelerated controller using `BatchIkSolver` + `GpuGravityComp`.
    #[cfg(feature = "gpu")]
    pub fn new_gpu(
        engine: &Engine,
        model: &Model,
        articulations: Vec<usize>,
        reference_ee_body: BodyId,
        ik_config: BatchIkConfig,
        pd: ArmPdConfig,
    ) -> Result<Self> {
        let ref_art = *articulations.first().ok_or_else(|| {
            Error::Build("ArmController: at least one articulation is required".into())
        })?;
        let ik = BatchIkSolver::new_gpu(engine, model, ref_art, reference_ee_body.0 as usize)?
            .with_config(ik_config);
        let n_dofs = ik.chain.n_dofs();
        let dof_offsets = validate_controller_layout(model, &articulations, n_dofs, &pd)?;
        let gpu_grav = if pd.gravity_compensation {
            Some(GpuGravityComp::new(engine, model)?)
        } else {
            None
        };
        let seed_scratch = vec![vec![0.0; n_dofs]; articulations.len()];
        Ok(Self {
            articulations,
            dof_offsets,
            n_dofs,
            ik,
            pd,
            gpu_grav,
            seed_scratch,
        })
    }

    pub fn arm_count(&self) -> usize {
        self.articulations.len()
    }

    pub fn n_dofs(&self) -> usize {
        self.n_dofs
    }

    pub fn chain(&self) -> &CompiledChain {
        &self.ik.chain
    }

    pub fn pd_config(&self) -> &ArmPdConfig {
        &self.pd
    }

    pub fn pd_config_mut(&mut self) -> &mut ArmPdConfig {
        &mut self.pd
    }

    /// Populate PD mode, gains, and effort limits in `control` for all arms.
    pub fn configure_drives(&self, control: &mut Control) -> Result<()> {
        let mode = control.joint_target_mode.host_mut()?;
        let kp = control.joint_target_kp.host_mut()?;
        let kd = control.joint_target_kd.host_mut()?;
        let max_f = control.joint_motor_max_force.host_mut()?;
        let pos_mode = JointTargetMode::Position as u32;
        for &off in &self.dof_offsets {
            for d in 0..self.n_dofs {
                mode[off + d] = pos_mode;
                kp[off + d] = self.pd.kp[d];
                kd[off + d] = self.pd.kd[d];
                max_f[off + d] = self.pd.max_force[d];
            }
        }
        Ok(())
    }

    /// Solve batched Cartesian IK for `targets` (warm-started from `state.joint_q`)
    /// and write solved joint positions into `control.joint_target_pos`.
    pub fn set_cartesian_targets(
        &mut self,
        state: &State,
        targets: &[IkTarget],
        control: &mut Control,
    ) -> Result<Vec<IkResult>> {
        if targets.len() != self.articulations.len() {
            return Err(Error::Build(format!(
                "ArmController: targets len {} != arm count {}",
                targets.len(),
                self.articulations.len()
            )));
        }
        let q_state = state.joint_q.host()?;
        for (arm, &off) in self.dof_offsets.iter().enumerate() {
            self.seed_scratch[arm].copy_from_slice(&q_state[off..off + self.n_dofs]);
        }
        let results = self.ik.solve_batch(targets, &self.seed_scratch)?;
        let target_pos = control.joint_target_pos.host_mut()?;
        for (arm, (&off, res)) in self.dof_offsets.iter().zip(results.iter()).enumerate() {
            if res.q.len() != self.n_dofs {
                return Err(Error::Solver(format!(
                    "ArmController: arm {arm} IK returned {} DOFs, expected {}",
                    res.q.len(),
                    self.n_dofs
                )));
            }
            target_pos[off..off + self.n_dofs].copy_from_slice(&res.q);
        }
        Ok(results)
    }

    /// Write joint-space position targets (`arm_count * n_dofs` flat slice)
    /// into `control.joint_target_pos`, clamped to compiled joint limits.
    pub fn set_joint_targets(&self, q_targets: &[Real], control: &mut Control) -> Result<()> {
        let expected = self.articulations.len() * self.n_dofs;
        if q_targets.len() != expected {
            return Err(Error::Build(format!(
                "ArmController: q_targets len {} != expected {expected}",
                q_targets.len()
            )));
        }
        let chain = &self.ik.chain;
        let target_pos = control.joint_target_pos.host_mut()?;
        for (arm, &off) in self.dof_offsets.iter().enumerate() {
            for d in 0..self.n_dofs {
                let mut q = q_targets[arm * self.n_dofs + d];
                if let Some((lo, hi)) = chain.limits(d) {
                    if lo.is_finite() {
                        q = q.max(lo);
                    }
                    if hi.is_finite() {
                        q = q.min(hi);
                    }
                }
                target_pos[off + d] = q;
            }
        }
        Ok(())
    }

    /// Apply CPU RNEA gravity (or Coriolis + gravity) compensation into `control.joint_force`.
    pub fn apply_feedforward_cpu(
        &self,
        model: &Model,
        state: &State,
        control: &mut Control,
    ) -> Result<()> {
        if !self.pd.gravity_compensation {
            let forces = control.joint_force.host_mut()?;
            for &off in &self.dof_offsets {
                forces[off..off + self.n_dofs].fill(0.0);
            }
            return Ok(());
        }
        for &art in &self.articulations {
            apply_gravity_compensation_articulation(
                model,
                state,
                art,
                control,
                self.pd.include_coriolis,
            )?;
        }
        Ok(())
    }

    /// Dispatch GPU RNEA bias compensation directly into `control.joint_force`.
    #[cfg(feature = "gpu")]
    pub fn apply_feedforward_gpu(
        &self,
        engine: &Engine,
        model: &Model,
        state: &State,
        control: &Control,
    ) -> Result<()> {
        if !self.pd.gravity_compensation {
            return Ok(());
        }
        let grav = self.gpu_grav.as_ref().ok_or_else(|| {
            Error::Gpu("ArmController::apply_feedforward_gpu: not initialized in GPU mode".into())
        })?;
        grav.dispatch_into_control(engine, model, state, control)
    }
}

fn articulation_dof_span(model: &Model, articulation: usize) -> Result<(usize, usize)> {
    let (j_begin, j_end) = if model.articulation_count == 0 {
        if articulation != 0 {
            return Err(Error::Build(
                "arm_control: articulation out of range".into(),
            ));
        }
        (0, model.joint_count)
    } else {
        let starts = model.articulation_start.host()?;
        if articulation + 1 >= starts.len() {
            return Err(Error::Build(format!(
                "arm_control: articulation {articulation} out of range (count = {})",
                model.articulation_count
            )));
        }
        (
            starts[articulation] as usize,
            starts[articulation + 1] as usize,
        )
    };
    let offsets = model.joint_dof_offset.host()?;
    Ok((offsets[j_begin] as usize, offsets[j_end] as usize))
}

fn validate_controller_layout(
    model: &Model,
    articulations: &[usize],
    n_dofs: usize,
    pd: &ArmPdConfig,
) -> Result<Vec<usize>> {
    if articulations.is_empty() {
        return Err(Error::Build(
            "ArmController: at least one articulation is required".into(),
        ));
    }
    if pd.kp.len() != n_dofs || pd.kd.len() != n_dofs || pd.max_force.len() != n_dofs {
        return Err(Error::Build(format!(
            "ArmController: PD gain lengths ({}/{}/{}) must equal chain DOFs ({n_dofs})",
            pd.kp.len(),
            pd.kd.len(),
            pd.max_force.len()
        )));
    }
    let mut dof_offsets = Vec::with_capacity(articulations.len());
    for &art in articulations {
        let (begin, end) = articulation_dof_span(model, art)?;
        if end - begin != n_dofs {
            return Err(Error::Build(format!(
                "ArmController: articulation {art} has {} DOFs, expected {n_dofs}",
                end - begin
            )));
        }
        dof_offsets.push(begin);
    }
    Ok(dof_offsets)
}
