use molla_core::{BodyId, Result, SiteId};
use molla_math::{Real, Vec3};
use molla_sim::{DofColumn, Model, PointKinematics, State};

/// Translational and rotational Jacobian of a point, each `3 × dofs` row-major
/// (MuJoCo `jacp` and `jacr`).
#[derive(Clone, Debug, PartialEq)]
pub struct Jacobian {
    /// Number of columns: the model's joint dofs.
    pub dofs: usize,
    /// Point velocity per unit dof velocity, rows x, y, z.
    pub linear: Vec<Real>,
    /// Angular velocity per unit dof velocity, rows x, y, z.
    pub angular: Vec<Real>,
}

impl Jacobian {
    /// All-zero Jacobian with `dofs` columns.
    #[must_use]
    pub fn zeros(dofs: usize) -> Self {
        Self {
            dofs,
            linear: vec![0.0; 3 * dofs],
            angular: vec![0.0; 3 * dofs],
        }
    }

    fn from_columns(dofs: usize, columns: &[DofColumn]) -> Self {
        let mut out = Self::zeros(dofs);
        for c in columns {
            for r in 0..3 {
                out.linear[r * dofs + c.dof] += c.linear[r];
                out.angular[r * dofs + c.dof] += c.angular[r];
            }
        }
        out
    }

    /// Translational column of `dof`.
    #[must_use]
    pub fn linear_column(&self, dof: usize) -> Vec3 {
        let n = self.dofs;
        Vec3::new(
            self.linear[dof],
            self.linear[n + dof],
            self.linear[2 * n + dof],
        )
    }

    /// Rotational column of `dof`.
    #[must_use]
    pub fn angular_column(&self, dof: usize) -> Vec3 {
        let n = self.dofs;
        Vec3::new(
            self.angular[dof],
            self.angular[n + dof],
            self.angular[2 * n + dof],
        )
    }

    /// Point velocity and angular velocity produced by joint velocities `qd`.
    #[must_use]
    pub fn mul(&self, qd: &[Real]) -> (Vec3, Vec3) {
        (0..self.dofs.min(qd.len())).fold((Vec3::ZERO, Vec3::ZERO), |(v, w), k| {
            (
                v + self.linear_column(k) * qd[k],
                w + self.angular_column(k) * qd[k],
            )
        })
    }

    /// Joint forces of a world `force` at the point plus a world `torque`.
    #[must_use]
    pub fn transpose_mul(&self, force: Vec3, torque: Vec3) -> Vec<Real> {
        (0..self.dofs)
            .map(|k| self.linear_column(k).dot(force) + self.angular_column(k).dot(torque))
            .collect()
    }
}

/// Jacobian of the world `point` moving with `body` (MuJoCo `mj_jac`).
pub fn point_jacobian(model: &Model, state: &State, body: BodyId, point: Vec3) -> Result<Jacobian> {
    let kin = PointKinematics::new(model, state)?;
    kin.check_body(body)?;
    Ok(Jacobian::from_columns(
        model.joint_dof_total,
        &kin.chain(body, point).dofs,
    ))
}

/// Time derivative of [`point_jacobian`] at the state's joint velocities (MuJoCo `mj_jacDot`).
pub fn point_jacobian_dot(
    model: &Model,
    state: &State,
    body: BodyId,
    point: Vec3,
) -> Result<Jacobian> {
    let kin = PointKinematics::new(model, state)?;
    kin.check_body(body)?;
    Ok(Jacobian::from_columns(
        model.joint_dof_total,
        &kin.chain_rate(body, point),
    ))
}

/// Jacobian of the frame origin of `body` (MuJoCo `mj_jacBody`).
pub fn body_jacobian(model: &Model, state: &State, body: BodyId) -> Result<Jacobian> {
    let kin = PointKinematics::new(model, state)?;
    kin.check_body(body)?;
    point_jacobian(model, state, body, kin.body_pose(body).position)
}

/// Jacobian of the centre of mass of `body` (MuJoCo `mj_jacBodyCom`).
pub fn body_com_jacobian(model: &Model, state: &State, body: BodyId) -> Result<Jacobian> {
    let kin = PointKinematics::new(model, state)?;
    kin.check_body(body)?;
    point_jacobian(model, state, body, kin.body_com(body))
}

/// Jacobian of `site` (MuJoCo `mj_jacSite`).
pub fn site_jacobian(model: &Model, state: &State, site: SiteId) -> Result<Jacobian> {
    let body = model.site(site)?.body;
    let at = model.site_world_pose(site, state)?.position;
    point_jacobian(model, state, body, at)
}

/// Time derivative of [`site_jacobian`] at the state's joint velocities.
pub fn site_jacobian_dot(model: &Model, state: &State, site: SiteId) -> Result<Jacobian> {
    let body = model.site(site)?.body;
    let at = model.site_world_pose(site, state)?.position;
    point_jacobian_dot(model, state, body, at)
}
