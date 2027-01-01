//! Adjoint of the semi-implicit Euler rigid-body step (`SemiImplicitSolver`,
//! Newton's `integrate_rigid_body`).
//!
//! Differentiates the output body poses and twists with respect to the input
//! poses, twists and wrenches (`State::body_f` and `Control::body_external_f`)
//! and the model's COM offsets, inertia, inverse inertia, inverse mass,
//! gravity and angular damping. Quaternion gradients are taken with respect
//! to the raw `xyzw` components, through glam's rotation formula.

use molla_core::{Error, Result};
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyFlags, Control, Model, State};

use crate::differentiable::{ControlGrad, ModelGrad, StateGrad, StepGrads};

/// Inputs of one semi-implicit step, kept for its adjoint.
#[derive(Clone, Debug)]
pub struct SemiImplicitRecord {
    body_q: Vec<Transform>,
    body_qd: Vec<SpatialVector>,
    body_f: Vec<SpatialVector>,
    external: Option<Vec<SpatialVector>>,
    dt: Real,
}

/// Keep the inputs `SemiImplicitSolver` reads for a step of `dt`.
pub fn record(
    model: &Model,
    state_in: &State,
    control: &Control,
    dt: Real,
) -> Result<SemiImplicitRecord> {
    if state_in.body_q.len() != model.body_count {
        return Err(Error::Solver(
            "semi-implicit adjoint: state size mismatch".into(),
        ));
    }
    let external = (control.body_external_f.len() == model.body_count)
        .then(|| {
            control
                .body_external_f
                .host()
                .map(<[SpatialVector]>::to_vec)
        })
        .transpose()?;
    Ok(SemiImplicitRecord {
        body_q: state_in.body_q.host()?.to_vec(),
        body_qd: state_in.body_qd.host()?.to_vec(),
        body_f: state_in.body_f.host()?.to_vec(),
        external,
        dt,
    })
}

fn vector(q: Quat) -> Vec3 {
    Vec3::new(q.x, q.y, q.z)
}

fn quat(v: Vec3, w: Real) -> Quat {
    Quat::from_xyzw(v.x, v.y, v.z, w)
}

/// Adjoint of `q * v` for glam's rotation formula.
fn rotate_vjp(q: Quat, v: Vec3, adj: Vec3) -> (Quat, Vec3) {
    let w = q.w;
    let b = vector(q);
    let adj_v = adj * (w * w - b.dot(b)) + b * (2.0 * b.dot(adj)) + adj.cross(b) * (2.0 * w);
    let adj_w = 2.0 * w * v.dot(adj) + 2.0 * b.cross(v).dot(adj);
    let adj_b = b * (-2.0 * v.dot(adj))
        + adj * (2.0 * b.dot(v))
        + v * (2.0 * b.dot(adj))
        + v.cross(adj) * (2.0 * w);
    (quat(adj_b, adj_w), adj_v)
}

/// Adjoint of the Hamilton product `p * q`.
fn mul_vjp(p: Quat, q: Quat, adj: Quat) -> (Quat, Quat) {
    let (pv, qv, av) = (vector(p), vector(q), vector(adj));
    let adj_p = quat(
        av * q.w + qv.cross(av) - qv * adj.w,
        av.dot(qv) + adj.w * q.w,
    );
    let adj_q = quat(
        av * p.w + av.cross(pv) - pv * adj.w,
        av.dot(pv) + adj.w * p.w,
    );
    (adj_p, adj_q)
}

/// Adjoint of `q / |q|`.
fn normalize_vjp(q: Quat, adj: Quat) -> Quat {
    let len = q.length();
    let n = q * (1.0 / len);
    (adj + n * -n.dot(adj)) * (1.0 / len)
}

/// Adjoint of `m * v`: `(adj_m, adj_v)`.
fn mat_vjp(m: Mat3, v: Vec3, adj: Vec3) -> (Mat3, Vec3) {
    (
        Mat3::from_cols(adj * v.x, adj * v.y, adj * v.z),
        m.transpose() * adj,
    )
}

/// Gradients of one body's step.
#[derive(Default)]
struct BodyGrad {
    position: Vec3,
    rotation: Quat,
    linear: Vec3,
    angular: Vec3,
    force: Vec3,
    torque: Vec3,
    com: Vec3,
    inertia: Mat3,
    inv_inertia: Mat3,
    inv_mass: Real,
    gravity: Vec3,
    damping: Real,
}

/// Inputs of one body's step.
struct BodyInputs {
    q: Transform,
    qd: SpatialVector,
    f: SpatialVector,
    com: Vec3,
    inertia: Mat3,
    inv_mass: Real,
    inv_inertia: Mat3,
    damping: Real,
    dt: Real,
}

/// Replays the forward step and pulls `(adj_q, adj_qd)` of its outputs back.
fn body_vjp(b: &BodyInputs, adj_pos: Vec3, adj_rot: Quat, adj_v1: Vec3, adj_w1d: Vec3) -> BodyGrad {
    let dt = b.dt;
    let r0 = b.q.rotation;
    let w0 = b.qd.angular;
    let (f0, t0) = (b.f.linear, b.f.angular);
    let gate = if b.inv_mass > 0.0 { 1.0 } else { 0.0 };
    let rc = r0.conjugate();
    let wb = rc * w0;
    let iwb = b.inertia * wb;
    let tb_a = rc * t0;
    let tb = tb_a - wb.cross(iwb);
    let jt = b.inv_inertia * tb;
    let u = wb + jt * dt;
    let w1 = r0 * u;
    let wq = quat(w1, 0.0);
    let p = wq * r0;
    let s = r0 + p * (0.5 * dt);
    let r1 = s.normalize();

    let mut g = BodyGrad::default();
    let adj_x1 = adj_pos;
    let (adj_r1_com, adj_com_out) = rotate_vjp(r1, b.com, -adj_pos);
    g.com += adj_com_out;
    let adj_r1 = adj_rot + adj_r1_com;
    let adj_w1 = adj_w1d * (1.0 - b.damping * dt);
    g.damping = -dt * w1.dot(adj_w1d);
    let adj_s = normalize_vjp(s, adj_r1);
    let mut adj_r0 = adj_s;
    let (adj_wq, adj_r0_p) = mul_vjp(wq, r0, adj_s * (0.5 * dt));
    adj_r0 += adj_r0_p;
    let adj_w1 = adj_w1 + vector(adj_wq);
    let (adj_r0_w1, adj_u) = rotate_vjp(r0, u, adj_w1);
    adj_r0 += adj_r0_w1;
    let mut adj_wb = adj_u;
    let adj_jt = adj_u * dt;
    let (adj_j, adj_tb) = mat_vjp(b.inv_inertia, tb, adj_jt);
    g.inv_inertia = adj_j;
    let adj_tb_a = adj_tb;
    adj_wb -= iwb.cross(adj_tb);
    let adj_iwb = -adj_tb.cross(wb);
    let (adj_i, adj_wb_i) = mat_vjp(b.inertia, wb, adj_iwb);
    g.inertia = adj_i;
    adj_wb += adj_wb_i;
    let (adj_rc_t, adj_t0) = rotate_vjp(rc, t0, adj_tb_a);
    let (adj_rc_w, adj_w0) = rotate_vjp(rc, w0, adj_wb);
    let adj_rc = adj_rc_t + adj_rc_w;
    adj_r0 += quat(-vector(adj_rc), adj_rc.w);
    let adj_v1 = adj_v1 + adj_x1 * dt;
    let (adj_r0_c, adj_com_in) = rotate_vjp(r0, b.com, adj_x1);
    adj_r0 += adj_r0_c;
    g.com += adj_com_in;
    g.position = adj_x1;
    g.rotation = adj_r0;
    g.linear = adj_v1;
    g.angular = adj_w0;
    g.force = adj_v1 * (b.inv_mass * dt);
    g.torque = adj_t0;
    g.inv_mass = dt * f0.dot(adj_v1);
    g.gravity = adj_v1 * (gate * dt);
    g
}

fn transform_at(values: &[Real], i: usize) -> (Vec3, Quat) {
    if values.is_empty() {
        return (Vec3::ZERO, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0));
    }
    let v = &values[i * 7..i * 7 + 7];
    (
        Vec3::new(v[0], v[1], v[2]),
        Quat::from_xyzw(v[3], v[4], v[5], v[6]),
    )
}

fn twist_at(values: &[Real], i: usize) -> (Vec3, Vec3) {
    if values.is_empty() {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let v = &values[i * 6..i * 6 + 6];
    (Vec3::new(v[0], v[1], v[2]), Vec3::new(v[3], v[4], v[5]))
}

fn put3(out: &mut [Real], at: usize, v: Vec3) {
    out[at..at + 3].copy_from_slice(&v.to_array());
}

fn add3(out: &mut [Real], at: usize, v: Vec3) {
    for (o, x) in out[at..at + 3].iter_mut().zip(v.to_array()) {
        *o += x;
    }
}

/// Pull `adjoint` of the step's output poses and twists back onto its inputs.
pub fn vjp(model: &Model, record: &SemiImplicitRecord, adjoint: &StateGrad) -> Result<StepGrads> {
    let n = model.body_count;
    for (name, values, width) in [
        ("body_q", &adjoint.body_q, 7),
        ("body_qd", &adjoint.body_qd, 6),
    ] {
        if !values.is_empty() && values.len() != n * width {
            return Err(Error::Solver(format!(
                "semi-implicit adjoint: {name} adjoint has {} scalars, expected {}",
                values.len(),
                n * width
            )));
        }
    }
    let flags = model.body_flags.host()?;
    let com = model.body_com.host()?;
    let inertia = model.body_inertia.host()?;
    let inv_inertia = model.body_inv_inertia.host()?;
    let inv_mass = model.body_inv_mass.host()?;
    let world = model.body_world.host()?;
    let gravity = model.gravity.host()?;

    let mut state = StateGrad {
        body_q: vec![0.0; n * 7],
        body_qd: vec![0.0; n * 6],
        body_f: vec![0.0; n * 6],
        ..StateGrad::default()
    };
    let mut model_grad = ModelGrad {
        body_com: vec![0.0; n * 3],
        body_inertia: vec![0.0; n * 9],
        body_inv_inertia: vec![0.0; n * 9],
        body_inv_mass: vec![0.0; n],
        gravity: vec![0.0; gravity.len() * 3],
        ..ModelGrad::default()
    };
    let mut damping = 0.0;
    for i in 0..n {
        let (adj_pos, adj_rot) = transform_at(&adjoint.body_q, i);
        let (adj_v, adj_w) = twist_at(&adjoint.body_qd, i);
        if flags[i] & BodyFlags::IMMOVABLE != 0 {
            put3(&mut state.body_q, i * 7, adj_pos);
            state.body_q[i * 7 + 3..i * 7 + 7].copy_from_slice(&adj_rot.to_array());
            if flags[i] & BodyFlags::FIXED == 0 {
                put3(&mut state.body_qd, i * 6, adj_v);
                put3(&mut state.body_qd, i * 6 + 3, adj_w);
            }
            continue;
        }
        let mut applied = record.body_f[i];
        if let Some(external) = &record.external {
            applied = applied + external[i];
        }
        let world_index = world[i].max(0) as usize;
        let g = body_vjp(
            &BodyInputs {
                q: record.body_q[i],
                qd: record.body_qd[i],
                f: applied,
                com: com[i],
                inertia: inertia[i],
                inv_mass: inv_mass[i],
                inv_inertia: inv_inertia[i],
                damping: model.angular_damping,
                dt: record.dt,
            },
            adj_pos,
            adj_rot,
            adj_v,
            adj_w,
        );
        put3(&mut state.body_q, i * 7, g.position);
        state.body_q[i * 7 + 3..i * 7 + 7].copy_from_slice(&g.rotation.to_array());
        put3(&mut state.body_qd, i * 6, g.linear);
        put3(&mut state.body_qd, i * 6 + 3, g.angular);
        put3(&mut state.body_f, i * 6, g.force);
        put3(&mut state.body_f, i * 6 + 3, g.torque);
        put3(&mut model_grad.body_com, i * 3, g.com);
        model_grad.body_inertia[i * 9..i * 9 + 9].copy_from_slice(&g.inertia.to_cols_array());
        model_grad.body_inv_inertia[i * 9..i * 9 + 9]
            .copy_from_slice(&g.inv_inertia.to_cols_array());
        model_grad.body_inv_mass[i] = g.inv_mass;
        add3(&mut model_grad.gravity, world_index * 3, g.gravity);
        damping += g.damping;
    }
    let control = ControlGrad {
        body_external_f: if record.external.is_some() {
            state.body_f.clone()
        } else {
            Vec::new()
        },
        ..ControlGrad::default()
    };
    model_grad.angular_damping = vec![damping];
    Ok(StepGrads {
        state,
        control,
        model: model_grad,
    })
}

impl crate::differentiable::Differentiable for molla_solvers::SemiImplicitSolver {
    type Record = SemiImplicitRecord;

    fn forward(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &molla_sim::Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<SemiImplicitRecord> {
        let record = record(model, state_in, control, dt)?;
        molla_solvers::Solver::step(self, model, state_in, control, contacts, dt, state_out)?;
        Ok(record)
    }

    fn vjp(
        &mut self,
        model: &Model,
        record: &SemiImplicitRecord,
        adjoint: &StateGrad,
    ) -> Result<StepGrads> {
        vjp(model, record, adjoint)
    }
}
