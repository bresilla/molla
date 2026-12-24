use molla_core::{BodyId, Error, Result};
use molla_math::{Real, SpatialVector};
use molla_sim::{Control, GeneralizedForce, Model, PointKinematics, State};

use crate::passive::passive_forces;

/// Joint range and dof range of every articulation; a model without
/// articulation markers is one articulation.
pub(crate) fn articulations(model: &Model) -> Result<Vec<([usize; 2], [usize; 2])>> {
    if model.joint_count == 0 {
        return Ok(Vec::new());
    }
    let dof = model.joint_dof_offset.host()?;
    let joints: Vec<[usize; 2]> = if model.articulation_count == 0 {
        vec![[0, model.joint_count]]
    } else {
        let start = model.articulation_start.host()?;
        (0..model.articulation_count)
            .map(|a| [start[a] as usize, start[a + 1] as usize])
            .collect()
    };
    Ok(joints
        .into_iter()
        .map(|[b, e]| ([b, e], [dof[b] as usize, dof[e] as usize]))
        .collect())
}

/// Joint-space mass matrix of the whole model with armature, `dofs × dofs`
/// row-major and block diagonal over articulations (MuJoCo `mj_fullM`).
pub fn full_mass_matrix(model: &Model, state: &State) -> Result<Vec<Real>> {
    let n = model.joint_dof_total;
    let mut out = vec![0.0; n * n];
    for (a, (_, [d0, d1])) in articulations(model)?.into_iter().enumerate() {
        let block = crate::crba::mass_matrix(model, state, a)?;
        let w = d1 - d0;
        for r in 0..w {
            let row = (d0 + r) * n;
            out[row + d0..row + d1].copy_from_slice(&block[r * w..(r + 1) * w]);
        }
    }
    Ok(out)
}

fn per_articulation(
    model: &Model,
    mut f: impl FnMut(usize, [usize; 2]) -> Result<Vec<Real>>,
) -> Result<Vec<Real>> {
    let mut out = vec![0.0; model.joint_dof_total];
    for (a, (_, [d0, d1])) in articulations(model)?.into_iter().enumerate() {
        out[d0..d1].copy_from_slice(&f(a, [d0, d1])?);
    }
    Ok(out)
}

/// Bias forces `c(q, q̇)`: Coriolis, centrifugal and gravity terms of the
/// equations of motion, by recursive Newton-Euler (MuJoCo `qfrc_bias`).
pub fn bias_forces(model: &Model, state: &State) -> Result<Vec<Real>> {
    per_articulation(model, |a, _| crate::rnea::bias_torques(model, state, a))
}

/// Joint forces of inverse dynamics without contacts or constraints, split by source.
#[derive(Clone, Debug, PartialEq)]
pub struct InverseDynamics {
    /// `M q̈ + c − passive`: every non-passive joint force the motion needs (MuJoCo `qfrc_inverse`).
    pub total: Vec<Real>,
    /// Joint springs, gravity compensation, fluid forces and joint damping (MuJoCo `qfrc_passive`).
    pub passive: Vec<Real>,
    /// Joint forces of the applied body wrenches, `Jᵀ f` (MuJoCo `Jᵀ xfrc_applied`).
    pub applied: Vec<Real>,
}

impl InverseDynamics {
    /// Joint effort left for actuators and `control.joint_force`: `total − applied`.
    #[must_use]
    pub fn actuation(&self) -> Vec<Real> {
        self.total
            .iter()
            .zip(&self.applied)
            .map(|(t, a)| t - a)
            .collect()
    }
}

/// Inverse dynamics of `state` with joint accelerations `qdd` (MuJoCo `mj_inverse`).
///
/// Includes armature, gravity, Coriolis and centrifugal forces, the passive forces of
/// [`passive_forces`], joint damping `model.joint_friction` and brake damping
/// `control.joint_damping` (both `−c q̇` at the current velocity), and the applied
/// wrenches `state.body_f` plus `control.body_external_f`. Drives, actuators, limits,
/// contacts and equality constraints are not included.
pub fn inverse(
    model: &Model,
    state: &State,
    control: &Control,
    qdd: &[Real],
) -> Result<InverseDynamics> {
    let n = model.joint_dof_total;
    if qdd.len() != n {
        return Err(Error::Solver(format!(
            "inverse: qdd has {} entries for {n} dofs",
            qdd.len()
        )));
    }
    let motion = per_articulation(model, |a, [d0, d1]| {
        crate::rnea::inverse_dynamics(model, state, a, &qdd[d0..d1])
    })?;
    let qd = state.joint_qd.host()?;
    let damping = model.joint_friction.host()?;
    let brake = control.joint_damping.host()?;
    let mut passive = passive_forces(model, state)?.joint;
    for k in 0..n {
        let c = damping.get(k).copied().unwrap_or(0.0) + brake.get(k).copied().unwrap_or(0.0);
        passive[k] -= c * qd[k];
    }
    let kin = PointKinematics::new(model, state)?;
    let mut applied = GeneralizedForce::zeros(model);
    let own = state.body_f.host()?;
    let external = control.body_external_f.host()?;
    for b in 0..model.body_count {
        let zero = SpatialVector::ZERO;
        let w = own.get(b).copied().unwrap_or(zero) + external.get(b).copied().unwrap_or(zero);
        let body = BodyId::from_index(b);
        kin.add_wrench(body, kin.body_com(body), w.linear, w.angular, &mut applied);
    }
    Ok(InverseDynamics {
        total: motion.iter().zip(&passive).map(|(m, p)| m - p).collect(),
        passive,
        applied: applied.joint,
    })
}
