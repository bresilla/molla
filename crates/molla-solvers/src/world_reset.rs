//! Masked per-world CPU and GPU state reset for parallel RL environments.
//!
//! Resets only worlds where `world_mask[w]` is true, running forward kinematics
//! for the reset articulations while leaving unmasked worlds bit-for-bit untouched.

use crate::core::{Error, Result};
use crate::math::{Quat, Real, SpatialVector, Transform, Vec3};
use crate::sim::{BodyFlags, JointType, Model, State};

#[cfg(feature = "gpu")]
use crate::compute::Engine;
#[cfg(feature = "gpu")]
use crate::kernels::WorldResetKernel;

/// Reset only worlds where `world_mask[w]` is true on host buffers, copying
/// poses/joints from `template` (or optional per-coordinate/per-DOF overrides)
/// and recomputing FK strictly for the reset articulations.
pub fn reset_worlds_cpu(
    model: &Model,
    state: &mut State,
    template: &State,
    world_mask: &[bool],
    override_joint_q: Option<&[Real]>,
    override_joint_qd: Option<&[Real]>,
) -> Result<()> {
    let world_count = model.world_count.max(1);
    if world_mask.len() != world_count {
        return Err(Error::Build(format!(
            "reset_worlds_cpu: mask len {} != world_count {world_count}",
            world_mask.len()
        )));
    }
    if world_mask.iter().all(|&m| !m) {
        return Ok(());
    }
    if let Some(q) = override_joint_q
        && q.len() != model.joint_coord_total
    {
        return Err(Error::Build(format!(
            "reset_worlds_cpu: override_joint_q len {} != coord_total {}",
            q.len(),
            model.joint_coord_total
        )));
    }
    if let Some(qd) = override_joint_qd
        && qd.len() != model.joint_dof_total
    {
        return Err(Error::Build(format!(
            "reset_worlds_cpu: override_joint_qd len {} != dof_total {}",
            qd.len(),
            model.joint_dof_total
        )));
    }

    let body_world = model.body_world.host()?;
    let body_flags = model.body_flags.host()?;
    let tmpl_body_q = template.body_q.host()?;
    let tmpl_joint_q = override_joint_q.unwrap_or(template.joint_q.host()?);
    let tmpl_joint_qd = override_joint_qd.unwrap_or(template.joint_qd.host()?);

    // Pass 1: reset bodies in masked worlds.
    {
        let body_q = state.body_q.host_mut()?;
        let body_qd = state.body_qd.host_mut()?;
        let body_f = state.body_f.host_mut()?;
        for b in 0..model.body_count {
            let w = body_world[b];
            if w >= 0 && (w as usize) < world_count && world_mask[w as usize] {
                body_q[b] = tmpl_body_q[b];
                body_qd[b] = SpatialVector::ZERO;
                body_f[b] = SpatialVector::ZERO;
            }
        }
    }

    if model.joint_count == 0 {
        return Ok(());
    }

    // Pass 2: copy joint coordinates/velocities and evaluate FK only for masked articulations.
    let joint_type = model.joint_type.host()?;
    let joint_parent = model.joint_parent.host()?;
    let joint_child = model.joint_child.host()?;
    let joint_x_p = model.joint_x_p.host()?;
    let joint_x_c = model.joint_x_c.host()?;
    let joint_axis = model.joint_axis.host()?;
    let joint_reversed = model.joint_reversed.host()?;
    let coord_offset = model.joint_coord_offset.host()?;
    let dof_offset = model.joint_dof_offset.host()?;

    let art_ranges: Vec<(usize, usize)> = if model.articulation_count == 0 {
        vec![(0, model.joint_count)]
    } else {
        let starts = model.articulation_start.host()?;
        starts
            .windows(2)
            .map(|r| (r[0] as usize, r[1] as usize))
            .collect()
    };

    for (j_begin, j_end) in art_ranges {
        if j_begin >= j_end {
            continue;
        }
        let first_child = joint_child[j_begin] as usize;
        let w = body_world[first_child];
        if w < 0 || (w as usize) >= world_count || !world_mask[w as usize] {
            continue;
        }

        let c_begin = coord_offset[j_begin] as usize;
        let c_end = coord_offset[j_end] as usize;
        state.joint_q.host_mut()?[c_begin..c_end].copy_from_slice(&tmpl_joint_q[c_begin..c_end]);

        let d_begin = dof_offset[j_begin] as usize;
        let d_end = dof_offset[j_end] as usize;
        state.joint_qd.host_mut()?[d_begin..d_end].copy_from_slice(&tmpl_joint_qd[d_begin..d_end]);

        let q_ref = tmpl_joint_q;
        let body_q = state.body_q.host_mut()?;
        for j in j_begin..j_end {
            let child = joint_child[j] as usize;
            if body_flags[child] & BodyFlags::IMMOVABLE != 0 {
                continue;
            }
            let parent = joint_parent[j];
            let parent_world = if parent < 0 {
                Transform::IDENTITY
            } else {
                body_q[parent as usize]
            };
            let cs = coord_offset[j] as usize;
            let ce = coord_offset[j + 1] as usize;
            let mut local = joint_local_xform(joint_type[j], &q_ref[cs..ce], joint_axis[j]);
            if joint_reversed[j] != 0 {
                local = local.inverse();
            }
            let world = parent_world
                .compose(&joint_x_p[j])
                .compose(&local)
                .compose(&joint_x_c[j].inverse());
            body_q[child] = world;
        }
    }

    Ok(())
}

fn joint_local_xform(jt: u32, qj: &[Real], axis: Vec3) -> Transform {
    match jt {
        x if x == JointType::Revolute as u32 => Transform::from_rotation(Quat::from_axis_angle(
            axis,
            qj.first().copied().unwrap_or(0.0),
        )),
        x if x == JointType::Prismatic as u32 => {
            Transform::from_translation(axis * qj.first().copied().unwrap_or(0.0))
        }
        x if x == JointType::Ball as u32 => {
            let r = Quat::from_xyzw(qj[0], qj[1], qj[2], qj[3]).normalize();
            Transform::from_rotation(r)
        }
        x if x == JointType::Free as u32
            || x == JointType::Distance as u32
            || x == JointType::D6 as u32 =>
        {
            let t = Vec3::new(qj[0], qj[1], qj[2]);
            let r = Quat::from_xyzw(qj[3], qj[4], qj[5], qj[6]).normalize();
            Transform::new(t, r)
        }
        x if x == JointType::Cable as u32 => {
            let ql = qj.first().copied().unwrap_or(0.0);
            let qb = qj.get(1).copied().unwrap_or(0.0);
            Transform::new(Vec3::new(0.0, 0.0, ql), Quat::from_axis_angle(Vec3::X, qb))
        }
        _ => Transform::IDENTITY,
    }
}

/// Persistent CPU/GPU masked per-world episode resetter for RL environments.
pub struct WorldResetter {
    template: State,
    #[cfg(feature = "gpu")]
    gpu: Option<WorldResetKernel>,
}

impl WorldResetter {
    pub fn new_cpu(initial_state: State) -> Self {
        Self {
            template: initial_state,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    #[cfg(feature = "gpu")]
    pub fn new_gpu(engine: &Engine, model: &Model, initial_state: State) -> Result<Self> {
        let gpu = WorldResetKernel::new(engine, model, &initial_state)?;
        Ok(Self {
            template: initial_state,
            gpu: Some(gpu),
        })
    }

    /// Reset masked worlds to the template initial state (uses GPU when attached, else CPU).
    pub fn reset_worlds(
        &self,
        model: &Model,
        state: &mut State,
        world_mask: &[bool],
    ) -> Result<()> {
        self.reset_worlds_with_joints(model, state, world_mask, None, None)
    }

    /// Reset masked worlds using optional randomized `joint_q` / `joint_qd` overrides.
    pub fn reset_worlds_with_joints(
        &self,
        model: &Model,
        state: &mut State,
        world_mask: &[bool],
        override_joint_q: Option<&[Real]>,
        override_joint_qd: Option<&[Real]>,
    ) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            let q_f32: Option<Vec<f32>> =
                override_joint_q.map(|s| s.iter().map(|&v| v as f32).collect());
            let qd_f32: Option<Vec<f32>> =
                override_joint_qd.map(|s| s.iter().map(|&v| v as f32).collect());
            gpu.set_reset_joints(q_f32.as_deref(), qd_f32.as_deref())?;
            let mask_u32: Vec<u32> = world_mask.iter().map(|&m| u32::from(m)).collect();
            return gpu.dispatch_reset(model, state, &mask_u32);
        }
        reset_worlds_cpu(
            model,
            state,
            &self.template,
            world_mask,
            override_joint_q,
            override_joint_qd,
        )
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_kernel(&self) -> Option<&WorldResetKernel> {
        self.gpu.as_ref()
    }
}
