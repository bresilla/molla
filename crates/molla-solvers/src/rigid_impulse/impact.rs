//! Transactional articulated impulse response for a supplied impact active set.

use crate::{
    articulated_response::ArticulatedResponse,
    impact_constraints::{self, Contact, Domain},
};
use molla_core::{BodyId, Error, Result};
use molla_math::{Mat3, Real, SpatialVector, Vec3};
use molla_sim::{BodyFlags, Model, State, eval_body_velocities};

/// Parting speed (m/s) of a contact at impact onset that counts as rounding of a still one.
const STILL: Real = 1e-12;

/// A scalar row of world COM wrenches and prescribed relative velocity.
#[derive(Clone, Debug, Default)]
pub struct ImpactRow {
    pub ends: Vec<(BodyId, SpatialVector)>,
    pub velocity_bias: Real,
    /// Generalized velocity coefficients by dof, added to the body-wrench row.
    pub direct: Vec<(usize, Real)>,
}

/// A contact frame with normal pointing from the first endpoint to the second.
#[derive(Clone, Copy, Debug)]
pub struct ImpactContact {
    pub bodies: [Option<BodyId>; 2],
    pub point: Vec3,
    pub normal: Vec3,
    pub static_friction: Real,
    pub dynamic_friction: Real,
    pub restitution: Real,
    /// World-space surface velocities; only their tangential components contribute.
    pub surface_velocity: [Vec3; 2],
}

#[derive(Clone, Debug)]
pub enum ImpactConstraint {
    Contact(ImpactContact),
    Bilateral(ImpactRow),
    Nonnegative(ImpactRow),
    /// Scalar feedback with impulse bounds and a nonnegative velocity/impulse diagonal.
    Bounded {
        row: ImpactRow,
        impulses: [Real; 2],
        response_diagonal: Real,
    },
}

/// World contact impulses and work are indexed by constraint block in supplied order.
#[derive(Debug)]
pub struct ImpactResponse {
    /// World-space contact impulse on the second endpoint; `None` for scalar rows.
    pub contact_impulses: Vec<Option<Vec3>>,
    pub solution: impact_constraints::Solution,
    /// Impulse work in the relative row frame, including prescribed surface
    /// motion, at the mean of the onset and final row velocities.
    pub relative_work: Vec<Real>,
    /// Work transferred from kinematic boundaries and prescribed row motion.
    pub boundary_work: Vec<Real>,
}

fn contact_rows(
    model: &Model,
    state: &State,
    c: ImpactContact,
) -> Result<([ImpactRow; 3], [Vec3; 3])> {
    if !c.point.is_finite()
        || !c.normal.is_finite()
        || (c.normal.length_squared() - 1.).abs() > 1e-10
        || c.surface_velocity.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Solver("invalid impact contact frame".into()));
    }
    let axis = if c.normal.x.abs() < 0.6 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let tangent = c.normal.cross(axis).normalize();
    let directions = [c.normal, tangent, c.normal.cross(tangent)];
    let mut rows: [ImpactRow; 3] = std::array::from_fn(|_| ImpactRow::default());
    for side in 0..2 {
        let sign = if side == 0 { -1. } else { 1. };
        if let Some(body) = c.bodies[side] {
            let i = body.index();
            if i >= model.body_count {
                return Err(Error::Solver("invalid impact body".into()));
            }
            let pose = state.body_q.host()?[i];
            let arm = c.point - (pose.position + pose.rotation * model.body_com.host()?[i]);
            for r in 0..3 {
                let force = directions[r] * sign;
                rows[r]
                    .ends
                    .push((body, SpatialVector::new(force, arm.cross(force))));
            }
        }
        for r in 1..3 {
            rows[r].velocity_bias += sign * directions[r].dot(c.surface_velocity[side]);
        }
    }
    Ok((rows, directions))
}

/// Apply a simultaneous midpoint-friction impact to reduced and body velocities.
///
/// The caller supplies the touching contact active set; one separating at onset
/// takes impulse, and friction with it, only where the impact closes it. Poses,
/// applied forces and controls are unchanged. No contact detection, integration,
/// episode tracking or compliant-energy update is performed. Failure leaves state
/// untouched. Scalar rows share the same articulated response as contact rows.
pub fn apply_impact(
    model: &Model,
    state: &mut State,
    constraints: &[ImpactConstraint],
) -> Result<ImpactResponse> {
    apply_impact_with_drives(model, state, constraints, &[]).map(|(response, _)| response)
}

/// A joint drive as an impact meets it: across the step it answers a change
/// `Δ` of its joint rate with the impulse `impedance·(bias − Δ)` inside `bounds`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImpactDrive {
    pub dof: usize,
    pub impedance: Real,
    pub bias: Real,
    pub bounds: [Real; 2],
}

/// [`apply_impact`] with joint drives resisting it, and each drive's impulse;
/// a drive the impact pushes past its bounds yields and holds at the bound.
/// Contacts keep the incoming speeds and midpoint friction of `state`; one the
/// drives push apart takes no impulse unless the impact closes it again.
pub(crate) fn apply_impact_with_drives(
    model: &Model,
    state: &mut State,
    constraints: &[ImpactConstraint],
    drives: &[ImpactDrive],
) -> Result<(ImpactResponse, Vec<Real>)> {
    apply_moving_impact(model, state, constraints, drives, &[])
}

/// [`apply_impact_with_drives`] with `changes` added to the relative velocities of the first
/// constraints, which must be contacts: what their points gain over the substep at held rates.
pub(crate) fn apply_moving_impact(
    model: &Model,
    state: &mut State,
    constraints: &[ImpactConstraint],
    drives: &[ImpactDrive],
    changes: &[Vec3],
) -> Result<(ImpactResponse, Vec<Real>)> {
    let mut yielded: Vec<Option<Real>> = vec![None; drives.len()];
    for _ in 0..=drives.len() {
        let mut next = state.clone_host()?;
        let result = respond(model, &mut next, constraints, changes, drives, &yielded)?;
        let (before, after) = (state.joint_qd.host()?, next.joint_qd.host()?);
        let mut settled = true;
        let mut impulses = Vec::with_capacity(drives.len());
        for (drive, load) in drives.iter().zip(&mut yielded) {
            let impulse = load
                .unwrap_or(drive.impedance * (drive.bias - (after[drive.dof] - before[drive.dof])));
            if load.is_none() && (impulse < drive.bounds[0] || impulse > drive.bounds[1]) {
                *load = Some(if impulse < drive.bounds[0] {
                    drive.bounds[0]
                } else {
                    drive.bounds[1]
                });
                settled = false;
            }
            impulses.push(impulse);
        }
        if settled {
            *state = next;
            return Ok((result, impulses));
        }
    }
    Err(Error::Solver("impact drive yield did not converge".into()))
}

fn respond(
    model: &Model,
    state: &mut State,
    constraints: &[ImpactConstraint],
    changes: &[Vec3],
    drives: &[ImpactDrive],
    yielded: &[Option<Real>],
) -> Result<ImpactResponse> {
    if state.body_q.len() != model.body_count
        || state.body_qd.len() != model.body_count
        || state.joint_qd.len() != model.joint_dof_total
        || state.joint_q.len() != model.joint_coord_total
    {
        return Err(Error::Solver(
            "invalid articulated impact state dimensions".into(),
        ));
    }
    let mut input = state.clone_host()?;
    if input.joint_q.host()?.iter().any(|v| !v.is_finite())
        || input
            .body_qd
            .host()?
            .iter()
            .any(|v| !v.linear.is_finite() || !v.angular.is_finite())
    {
        return Err(Error::Solver("nonfinite articulated impact input".into()));
    }
    eval_body_velocities(model, &mut input)?;
    if input.joint_qd.host()?.iter().any(|v| !v.is_finite())
        || input
            .body_qd
            .host()?
            .iter()
            .any(|v| !v.linear.is_finite() || !v.angular.is_finite())
        || input
            .body_q
            .host()?
            .iter()
            .any(|q| !q.position.is_finite() || !q.rotation.is_finite())
    {
        return Err(Error::Solver("nonfinite articulated impact state".into()));
    }
    let mut rows = Vec::new();
    let mut frames = Vec::new();
    let mut offsets = vec![0];
    for (index, constraint) in constraints.iter().enumerate() {
        match constraint {
            ImpactConstraint::Contact(c) => {
                let (mut contact, frame) = contact_rows(model, &input, *c)?;
                if let Some(&change) = changes.get(index) {
                    for (row, direction) in contact.iter_mut().zip(frame) {
                        row.velocity_bias += direction.dot(change);
                    }
                }
                rows.extend(contact);
                frames.push(Some(frame));
            }
            ImpactConstraint::Bilateral(row)
            | ImpactConstraint::Nonnegative(row)
            | ImpactConstraint::Bounded { row, .. } => {
                rows.push(row.clone());
                frames.push(None);
            }
        }
        offsets.push(rows.len());
    }
    let flags = model.body_flags.host()?;
    for row in &rows {
        if !row.velocity_bias.is_finite()
            || row
                .direct
                .iter()
                .any(|&(dof, sign)| dof >= model.joint_dof_total || !sign.is_finite())
            || row.ends.iter().any(|(body, w)| {
                body.index() >= model.body_count || !w.linear.is_finite() || !w.angular.is_finite()
            })
        {
            return Err(Error::Solver("invalid articulated impact row".into()));
        }
    }
    let velocities = |state: &State| -> Result<Vec<Real>> {
        let (rates, bodies) = (state.joint_qd.host()?, state.body_qd.host()?);
        let mut velocities = Vec::with_capacity(rows.len());
        for row in &rows {
            let mut velocity = row.velocity_bias;
            for &(dof, sign) in &row.direct {
                velocity += sign * rates[dof];
            }
            for &(body, wrench) in &row.ends {
                let i = body.index();
                if flags[i] & BodyFlags::FIXED == 0 {
                    let v = bodies[i];
                    velocity += wrench.linear.dot(v.linear) + wrench.angular.dot(v.angular);
                }
            }
            velocities.push(velocity);
        }
        Ok(velocities)
    };
    let mut onset = velocities(&input)?;
    for (b, constraint) in constraints.iter().enumerate() {
        let speed = &mut onset[offsets[b]];
        if matches!(constraint, ImpactConstraint::Contact(_)) && (0.0..STILL).contains(speed) {
            *speed = 0.0;
        }
    }
    // Holding drives add their impedance to their joint rate and push with
    // their bias; yielded ones push with their bound before the impact.
    let mut inertia = vec![0.; model.joint_dof_total];
    let mut loads = vec![0.; model.joint_dof_total];
    for (drive, load) in drives.iter().zip(yielded) {
        match load {
            Some(load) => loads[drive.dof] += load,
            None => {
                inertia[drive.dof] += drive.impedance;
                loads[drive.dof] += drive.impedance * drive.bias;
            }
        }
    }
    let free = if loads.iter().any(|&load| load != 0.) {
        let starts = if model.articulation_count == 0 {
            vec![0, model.joint_count as u32]
        } else {
            model.articulation_start.host()?.to_vec()
        };
        let dofs = model.joint_dof_offset.host()?;
        let mut jump = vec![0.; model.joint_dof_total];
        let mut response = ArticulatedResponse::with_joint_inertia(model, &input, &inertia);
        for (art, range) in starts.windows(2).enumerate() {
            let first = dofs[range[0] as usize] as usize;
            let last = dofs[range[1] as usize] as usize;
            if loads[first..last].iter().any(|&load| load != 0.) {
                let change = response.solve(art, &loads[first..last])?;
                jump[first..last].copy_from_slice(&change);
            }
        }
        drop(response);
        for (rate, change) in input.joint_qd.host_mut()?.iter_mut().zip(jump) {
            *rate += change;
        }
        eval_body_velocities(model, &mut input)?;
        velocities(&input)?
    } else {
        onset.clone()
    };
    let mut domains = Vec::new();
    for (b, constraint) in constraints.iter().enumerate() {
        domains.push(match constraint {
            ImpactConstraint::Contact(c) => {
                let first = offsets[b];
                Domain::Contact(Contact {
                    static_friction: c.static_friction,
                    dynamic_friction: c.dynamic_friction,
                    moving: onset[first + 1].hypot(onset[first + 2]) > 1e-4,
                    base_normal_impulse: 0.,
                    restitution: c.restitution,
                    incoming_normal_velocity: onset[first].min(0.),
                })
            }
            ImpactConstraint::Bilateral(_) => Domain::Bilateral,
            ImpactConstraint::Nonnegative(_) => Domain::Nonnegative,
            ImpactConstraint::Bounded {
                impulses: [lower, upper],
                response_diagonal,
                ..
            } => {
                if !response_diagonal.is_finite() || *response_diagonal < 0.0 {
                    return Err(Error::Solver("invalid scalar feedback diagonal".into()));
                }
                Domain::Interval {
                    lower: *lower,
                    upper: *upper,
                }
            }
        });
    }
    let starts = if model.articulation_count == 0 {
        vec![0, model.joint_count as u32]
    } else {
        model.articulation_start.host()?.to_vec()
    };
    let dofs = model.joint_dof_offset.host()?;
    let children = model.joint_child.host()?;
    let mut owners = vec![None; model.body_count];
    for art in 0..starts.len() - 1 {
        for &body in &children[starts[art] as usize..starts[art + 1] as usize] {
            if flags[body as usize] & BodyFlags::IMMOVABLE == 0 {
                owners[body as usize] = Some(art);
            }
        }
    }
    let count = rows.len();
    let mut gram = vec![
        0.;
        count.checked_mul(count).ok_or_else(|| Error::Solver(
            "articulated impact capacity overflow".into()
        ))?
    ];
    let mut response = ArticulatedResponse::with_joint_inertia(model, &input, &inertia);
    let mut projections = Vec::new();
    let mut dynamic_velocity = vec![0.; count];
    for art in 0..starts.len() - 1 {
        let first = dofs[starts[art] as usize] as usize;
        let n = dofs[starts[art + 1] as usize] as usize - first;
        let touching: Vec<_> = (0..count)
            .filter(|&r| {
                rows[r]
                    .ends
                    .iter()
                    .any(|(body, _)| owners[body.index()] == Some(art))
                    || rows[r]
                        .direct
                        .iter()
                        .any(|(dof, _)| (first..first + n).contains(dof))
            })
            .collect();
        if n == 0 || touching.is_empty() {
            continue;
        }
        let mut projected = vec![vec![0.; n]; touching.len()];
        for (p, &r) in touching.iter().enumerate() {
            let row = &rows[r];
            for &(dof, sign) in &row.direct {
                if (first..first + n).contains(&dof) {
                    projected[p][dof - first] += sign;
                }
            }
            for &(body, wrench) in &row.ends {
                if owners[body.index()] != Some(art) {
                    continue;
                }
                let j = response.jacobian(art, body.index())?;
                for k in 0..n {
                    projected[p][k] += wrench.linear.x * j[k]
                        + wrench.linear.y * j[n + k]
                        + wrench.linear.z * j[2 * n + k]
                        + wrench.angular.x * j[3 * n + k]
                        + wrench.angular.y * j[4 * n + k]
                        + wrench.angular.z * j[5 * n + k];
                }
            }
        }
        let size = touching.len();
        let mut local = vec![0.; size * size];
        response.add_gram(art, n, &projected, &mut local)?;
        for (a, &row) in touching.iter().enumerate() {
            for (b, &col) in touching.iter().enumerate() {
                gram[row * count + col] += local[a * size + b];
            }
        }
        let mut momentum = vec![0.; n];
        for (body, &owner) in owners.iter().enumerate() {
            if owner != Some(art) {
                continue;
            }
            let velocity = input.body_qd.host()?[body];
            let rotation = Mat3::from_quat(input.body_q.host()?[body].rotation);
            let linear = velocity.linear * model.body_mass.host()?[body];
            let angular = rotation
                * (model.body_inertia.host()?[body] * (rotation.transpose() * velocity.angular));
            let j = response.jacobian(art, body)?;
            for k in 0..n {
                momentum[k] += linear.x * j[k]
                    + linear.y * j[n + k]
                    + linear.z * j[2 * n + k]
                    + angular.x * j[3 * n + k]
                    + angular.y * j[4 * n + k]
                    + angular.z * j[5 * n + k];
            }
        }
        let energetic_rate = response.solve(art, &momentum)?;
        for (p, &r) in touching.iter().enumerate() {
            dynamic_velocity[r] += (0..n)
                .map(|k| projected[p][k] * energetic_rate[k])
                .sum::<Real>();
        }
        projections.push((art, first, touching, projected));
    }
    let feedback_gram;
    let effective = if constraints.iter().any(|c| matches!(c, ImpactConstraint::Bounded { response_diagonal, .. } if *response_diagonal > 0.0)) {
        feedback_gram = {
            let mut matrix = gram.clone();
            for (block,constraint) in constraints.iter().enumerate() {
                if let ImpactConstraint::Bounded { response_diagonal, .. } = constraint {
                    let row = offsets[block];
                    matrix[row*count+row] += response_diagonal;
                }
            }
            matrix
        };
        &feedback_gram
    } else { &gram };
    let solution =
        impact_constraints::solve_midpoint_assembled(effective, &free, &onset, &domains)?;
    let mut delta = vec![0.; model.joint_dof_total];
    for (art, first, touching, projected) in projections {
        let rhs: Vec<_> = (0..projected[0].len())
            .map(|k| {
                touching
                    .iter()
                    .zip(&projected)
                    .map(|(&r, row)| row[k] * solution.impulses[r])
                    .sum()
            })
            .collect();
        for (k, value) in response.solve(art, &rhs)?.into_iter().enumerate() {
            delta[first + k] += value;
        }
    }
    let mut result = ImpactResponse {
        contact_impulses: Vec::new(),
        solution,
        relative_work: Vec::new(),
        boundary_work: Vec::new(),
    };
    for b in 0..constraints.len() {
        let first = offsets[b];
        let mut relative = 0.;
        let mut boundary = 0.;
        for r in first..offsets[b + 1] {
            let impulse = result.solution.impulses[r];
            let jump: Real = (0..count)
                .map(|k| gram[r * count + k] * result.solution.impulses[k])
                .sum();
            relative += impulse * (0.5 * (onset[r] + free[r]) + 0.5 * jump);
            boundary -= impulse * (free[r] - dynamic_velocity[r]);
        }
        result.relative_work.push(relative);
        result.boundary_work.push(boundary);
        result.contact_impulses.push(frames[b].map(|frame| {
            (0..3)
                .map(|i| frame[i] * result.solution.impulses[first + i])
                .sum()
        }));
    }
    if result
        .relative_work
        .iter()
        .chain(&result.boundary_work)
        .any(|v| !v.is_finite())
        || result
            .contact_impulses
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err(Error::Solver("nonfinite articulated impact work".into()));
    }
    let mut next = input.clone_host()?;
    for (rate, jump) in next.joint_qd.host_mut()?.iter_mut().zip(delta) {
        *rate += jump;
    }
    eval_body_velocities(model, &mut next)?;
    if next.joint_qd.host()?.iter().any(|v| !v.is_finite())
        || next
            .body_qd
            .host()?
            .iter()
            .any(|v| !v.linear.is_finite() || !v.angular.is_finite())
    {
        return Err(Error::Solver(
            "nonfinite articulated impact velocity".into(),
        ));
    }
    *state = next;
    Ok(result)
}

#[cfg(test)]
mod tests;
