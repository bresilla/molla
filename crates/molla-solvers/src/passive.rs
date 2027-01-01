//! Passive forces of the modelling layer: per-body gravity compensation,
//! fluid forces (MuJoCo inertia-box and ellipsoid models) and joint springs.
//! Tendon springs and dampers live in [`mod@crate::tendon_forces`].

use molla_core::{BodyId, Result};
use molla_math::dense3::eig3_sym;
use molla_math::{Mat3, Quat, Real, SpatialVector, Vec3};
use molla_sim::kinematics::joint_type;
use molla_sim::{
    BodyFlags, Control, FluidMedium, GeneralizedForce, JointType, Model, PointKinematics,
    ShapeFluid, State, rotvec,
};

const MINVAL: Real = 1e-15;
const PI: Real = std::f64::consts::PI;

/// Fluid wrench (world force, world torque about the COM) of MuJoCo's
/// inertia-box model on a body of `mass` and body-frame `inertia` moving with
/// COM velocity `linear` and angular velocity `angular`.
#[must_use]
pub fn inertia_box_fluid(
    mass: Real,
    inertia: Mat3,
    rotation: Quat,
    linear: Vec3,
    angular: Vec3,
    medium: &FluidMedium,
) -> SpatialVector {
    let (moments, axes) = eig3_sym(inertia);
    let frame = Mat3::from_quat(rotation) * axes;
    let lin = frame.transpose() * (linear - medium.wind);
    let ang = frame.transpose() * angular;
    let side = |a: Real, b: Real, c: Real| ((b + c - a).max(MINVAL) / mass * 6.0).sqrt();
    let b = Vec3::new(
        side(moments.x, moments.y, moments.z),
        side(moments.y, moments.z, moments.x),
        side(moments.z, moments.x, moments.y),
    );
    let (mut force, mut torque) = (Vec3::ZERO, Vec3::ZERO);
    if medium.viscosity > 0.0 {
        let diam = (b.x + b.y + b.z) / 3.0;
        torque -= ang * (PI * diam * diam * diam * medium.viscosity);
        force -= lin * (3.0 * PI * diam * medium.viscosity);
    }
    if medium.density > 0.0 {
        let quad = |v: Real| v.abs() * v;
        force -= Vec3::new(
            b.y * b.z * quad(lin.x),
            b.x * b.z * quad(lin.y),
            b.x * b.y * quad(lin.z),
        ) * (0.5 * medium.density);
        let p4 = b.map(|v| v * v * v * v);
        torque -= Vec3::new(
            b.x * (p4.y + p4.z) * quad(ang.x),
            b.y * (p4.x + p4.z) * quad(ang.y),
            b.z * (p4.x + p4.y) * quad(ang.z),
        ) * (medium.density / 64.0);
    }
    SpatialVector::new(frame * force, frame * torque)
}

/// Fluid wrench (world force, world torque about the shape centre) of MuJoCo's
/// ellipsoid model on a shape oriented by `rotation` whose centre moves with
/// `linear` and spins with `angular`.
#[must_use]
pub fn ellipsoid_fluid(
    fluid: &ShapeFluid,
    rotation: Quat,
    linear: Vec3,
    angular: Vec3,
    medium: &FluidMedium,
) -> SpatialVector {
    let c = &fluid.coefficients;
    if c.interaction == 0.0 {
        return SpatialVector::ZERO;
    }
    let inv = rotation.conjugate();
    let lin = inv * (linear - medium.wind);
    let ang = inv * angular;
    let rho = medium.density;

    let lin_mom = fluid.virtual_mass * lin * rho;
    let ang_mom = fluid.virtual_inertia * ang * rho;
    let mut force = lin_mom.cross(ang);
    let mut torque = lin_mom.cross(lin) + ang_mom.cross(ang);

    let s = fluid.semi_axes;
    let volume = 4.0 / 3.0 * PI * s.x * s.y * s.z;
    let d_max = s.max_element();
    let d_min = s.min_element();
    let d_mid = s.x + s.y + s.z - d_max - d_min;
    let a_max = PI * d_max * d_mid;
    let magnus = ang.cross(lin) * (c.magnus_lift * rho * volume);

    let speed = lin.length();
    let v = if speed > MINVAL {
        lin / speed
    } else {
        Vec3::ZERO
    };
    let n = if d_max > MINVAL {
        s / d_max
    } else {
        Vec3::ZERO
    };
    let raw = Vec3::new(
        (n.y * n.z).powi(2),
        (n.z * n.x).powi(2),
        (n.x * n.y).powi(2),
    );
    let proj_num = raw.dot(v * v);
    let k = raw
        * if proj_num > MINVAL {
            1.0 / proj_num
        } else {
            0.0
        };
    let proj_denom = (k * k).dot(v * v);
    let a_proj = PI * d_max * d_max * (proj_num * proj_denom).sqrt();
    let normal = k * v;
    let cos_alpha = if proj_denom > MINVAL {
        1.0 / proj_denom
    } else {
        0.0
    };
    let circulation = normal.cross(lin) * (c.kutta_lift * rho * cos_alpha * a_proj);
    let kutta = circulation.cross(lin);

    let sphere_d = 2.0 / 3.0 * (s.x + s.y + s.z);
    let visc_force = 3.0 * PI * sphere_d;
    let visc_torque = PI * sphere_d * sphere_d * sphere_d;
    let max_moment = |d0: Real, d1: Real, d2: Real| 8.0 / 15.0 * PI * d0 * d1.max(d2).powi(4);
    let i_max = 8.0 / 15.0 * PI * d_mid * d_max.powi(4);
    let ii = Vec3::new(
        max_moment(s.x, s.y, s.z),
        max_moment(s.y, s.z, s.x),
        max_moment(s.z, s.x, s.y),
    );
    let mom = ang * (ii * c.angular_drag + (Vec3::splat(i_max) - ii) * c.slender_drag);
    let drag_lin = medium.viscosity * visc_force
        + rho * speed * (a_proj * c.blunt_drag + c.slender_drag * (a_max - a_proj));
    let drag_ang = medium.viscosity * visc_torque + rho * mom.length();

    torque -= ang * drag_ang;
    force += magnus + kutta - lin * drag_lin;
    SpatialVector::new(
        rotation * (force * c.interaction),
        rotation * (torque * c.interaction),
    )
}

/// Gravity compensation, fluid forces and joint springs of `model` at `state`.
pub fn passive_forces(model: &Model, state: &State) -> Result<GeneralizedForce> {
    let kin = PointKinematics::new(model, state)?;
    let mut out = GeneralizedForce::zeros(model);
    body_forces(model, &kin, &mut out)?;
    joint_springs(model, state, &mut out)?;
    Ok(out)
}

/// Add [`passive_forces`] into `control` and return them.
pub fn apply_passive_forces_cpu(
    model: &Model,
    state: &State,
    control: &mut Control,
) -> Result<GeneralizedForce> {
    let forces = passive_forces(model, state)?;
    forces.add_to_control(control)?;
    Ok(forces)
}

fn body_forces(model: &Model, kin: &PointKinematics<'_>, out: &mut GeneralizedForce) -> Result<()> {
    let params = model.passive_params();
    let medium = params.medium;
    let fluid = !medium.is_inert();
    let gravcomp = params.body_gravcomp.iter().any(|g| *g != 0.0);
    if !fluid && !gravcomp {
        return Ok(());
    }
    let mass = model.body_mass.host()?;
    let inertia = model.body_inertia.host()?;
    let flags = model.body_flags.host()?;
    let worlds = model.body_world.host()?;
    let gravity = model.gravity.host()?;
    let shape_body = model.shape_body.host()?;
    let shape_pose = model.shape_transform.host()?;
    for b in 0..model.body_count {
        if mass[b] < MINVAL || flags[b] & BodyFlags::IMMOVABLE != 0 {
            continue;
        }
        let body = BodyId(b as u32);
        let com = kin.body_com(body);
        let g = params.body_gravcomp[b];
        if g != 0.0 {
            let w = gravity
                .get(worlds[b].max(0) as usize)
                .copied()
                .unwrap_or(Vec3::ZERO);
            kin.add_wrench(body, com, -w * (mass[b] * g), Vec3::ZERO, out);
        }
        if !fluid {
            continue;
        }
        let pose = kin.body_pose(body);
        let twist = kin.body_twist(body);
        let shapes: Vec<(usize, &ShapeFluid)> = (0..model.shape_count)
            .filter(|&s| shape_body[s] == b as i32)
            .filter_map(|s| params.shape_fluid[s].as_ref().map(|f| (s, f)))
            .collect();
        if shapes.is_empty() {
            let w = inertia_box_fluid(
                mass[b],
                inertia[b],
                pose.rotation,
                twist.linear,
                twist.angular,
                &medium,
            );
            kin.add_wrench(body, com, w.linear, w.angular, out);
            continue;
        }
        for (s, f) in shapes {
            let local = shape_pose[s];
            let center = pose.transform_point(local.position);
            let velocity = twist.linear + twist.angular.cross(center - com);
            let w = ellipsoid_fluid(
                f,
                pose.rotation * local.rotation,
                velocity,
                twist.angular,
                &medium,
            );
            kin.add_wrench(body, center, w.linear, w.angular, out);
        }
    }
    Ok(())
}

fn joint_springs(model: &Model, state: &State, out: &mut GeneralizedForce) -> Result<()> {
    let params = model.passive_params();
    if params.joint_stiffness.iter().all(|k| *k == 0.0) {
        return Ok(());
    }
    let q = state.joint_q.host()?;
    let enabled = model.joint_enabled.host()?;
    let coord = model.joint_coord_offset.host()?;
    let dof = model.joint_dof_offset.host()?;
    let r = &params.joint_spring_ref;
    let quat = |v: &[Real]| Quat::from_xyzw(v[0], v[1], v[2], v[3]).normalize();
    for (j, &k) in params.joint_stiffness.iter().enumerate() {
        if k == 0.0 || enabled[j] == 0 {
            continue;
        }
        let (c, d) = (coord[j] as usize, dof[j] as usize);
        match joint_type(model, j)? {
            JointType::Revolute | JointType::Prismatic => out.joint[d] -= k * (q[c] - r[c]),
            JointType::Ball => {
                let t = rotvec(quat(&q[c..c + 4]) * quat(&r[c..c + 4]).conjugate()) * -k;
                out.joint[d..d + 3]
                    .iter_mut()
                    .zip(t.to_array())
                    .for_each(|(o, v)| *o += v);
            }
            JointType::Free => {
                let t = rotvec(quat(&q[c + 3..c + 7]) * quat(&r[c + 3..c + 7]).conjugate()) * -k;
                for i in 0..3 {
                    out.joint[d + i] -= k * (q[c + i] - r[c + i]);
                    out.joint[d + 3 + i] += t[i];
                }
            }
            _ => {}
        }
    }
    Ok(())
}
