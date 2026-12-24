use molla_core::{Error, Result};
use molla_math::{Quat, Real, Vec3};
use molla_sim::kinematics::joint_type;
use molla_sim::{JointType, Model, rotvec};

fn check(model: &Model, coords: usize, rates: usize) -> Result<()> {
    if coords != model.joint_coord_total || rates != model.joint_dof_total {
        return Err(Error::Solver(format!(
            "coords: need {} coordinates and {} rates, got {coords} and {rates}",
            model.joint_coord_total, model.joint_dof_total
        )));
    }
    Ok(())
}

fn quat_at(q: &[Real], c: usize) -> Quat {
    Quat::from_xyzw(q[c], q[c + 1], q[c + 2], q[c + 3])
}

fn put_quat(q: &mut [Real], c: usize, r: Quat) {
    q[c..c + 4].copy_from_slice(&[r.x, r.y, r.z, r.w]);
}

fn vec_at(v: &[Real], d: usize) -> Vec3 {
    Vec3::new(v[d], v[d + 1], v[d + 2])
}

/// Advance coordinates `q` by joint velocities `qd` over `dt` (MuJoCo `mj_integratePos`).
///
/// Ball and free rotations turn by the exact exponential of the parent-frame angular
/// velocity; every other coordinate moves linearly.
pub fn integrate_coords(model: &Model, q: &mut [Real], qd: &[Real], dt: Real) -> Result<()> {
    check(model, q.len(), qd.len())?;
    let coord = model.joint_coord_offset.host()?;
    let dof = model.joint_dof_offset.host()?;
    for j in 0..model.joint_count {
        let (c, d) = (coord[j] as usize, dof[j] as usize);
        let turn = |q: &[Real], c: usize, d: usize| {
            Quat::from_scaled_axis(vec_at(qd, d) * dt) * quat_at(q, c)
        };
        match joint_type(model, j)? {
            JointType::Ball => {
                let r = turn(q, c, d).normalize();
                put_quat(q, c, r);
            }
            JointType::Free | JointType::Distance | JointType::D6 => {
                for k in 0..3 {
                    q[c + k] += qd[d + k] * dt;
                }
                let r = turn(q, c + 3, d + 3).normalize();
                put_quat(q, c + 3, r);
            }
            _ => {
                for k in 0..(coord[j + 1] - coord[j]) as usize {
                    q[c + k] += qd[d + k] * dt;
                }
            }
        }
    }
    Ok(())
}

/// Joint velocities that take `from` to `to` over `dt` (MuJoCo `mj_differentiatePos`).
pub fn differentiate_coords(
    model: &Model,
    from: &[Real],
    to: &[Real],
    dt: Real,
) -> Result<Vec<Real>> {
    check(model, from.len(), model.joint_dof_total)?;
    check(model, to.len(), model.joint_dof_total)?;
    if dt == 0.0 || !dt.is_finite() {
        return Err(Error::Solver(
            "differentiate_coords: dt must be finite and nonzero".into(),
        ));
    }
    let coord = model.joint_coord_offset.host()?;
    let dof = model.joint_dof_offset.host()?;
    let mut qd = vec![0.0; model.joint_dof_total];
    let spin = |c: usize| rotvec(quat_at(to, c) * quat_at(from, c).inverse()) / dt;
    for j in 0..model.joint_count {
        let (c, d) = (coord[j] as usize, dof[j] as usize);
        match joint_type(model, j)? {
            JointType::Ball => {
                qd[d..d + 3].copy_from_slice(&spin(c).to_array());
            }
            JointType::Free | JointType::Distance | JointType::D6 => {
                for k in 0..3 {
                    qd[d + k] = (to[c + k] - from[c + k]) / dt;
                }
                qd[d + 3..d + 6].copy_from_slice(&spin(c + 3).to_array());
            }
            _ => {
                for k in 0..(coord[j + 1] - coord[j]) as usize {
                    qd[d + k] = (to[c + k] - from[c + k]) / dt;
                }
            }
        }
    }
    Ok(qd)
}
