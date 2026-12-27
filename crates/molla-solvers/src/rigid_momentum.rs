//! World-momentum transport for unrestricted floating articulations after CPU reaction sampling.

use std::{collections::BTreeMap, ops::Range};

use molla_core::{Error, Result};
use molla_math::{Mat3, Real, SpatialVector, Vec3};
use molla_sim::{BodyFlags, JointType, Model, State, eval_body_velocities, eval_fk};

/// What the position correction of an impact did to a substep.
pub(crate) struct Displacement<'a> {
    /// The substep's input at the corrected poses.
    pub reference: &'a State,
    /// Articulations of each impact group that touches nothing immovable.
    pub groups: &'a [Vec<usize>],
}

struct Totals {
    mass: Real,
    center: Vec3,
    momentum: SpatialVector,
    inertia: Mat3,
}

fn totals(model: &Model, state: &State, children: &[i32], origin: Vec3) -> Result<Totals> {
    let poses = state.body_q.host()?;
    let velocities = state.body_qd.host()?;
    let masses = model.body_mass.host()?;
    let coms = model.body_com.host()?;
    let inertias = model.body_inertia.host()?;
    let anchor_body = children[0] as usize;
    let anchor =
        poses[anchor_body].position - origin + poses[anchor_body].rotation * coms[anchor_body];
    let mut mass = 0.0;
    let mut center = Vec3::ZERO;
    let mut momentum = SpatialVector::ZERO;
    for &child in children {
        let body = child as usize;
        let pose = poses[body];
        let com = pose.position - origin + pose.rotation * coms[body];
        let p = velocities[body].linear * masses[body];
        let h = pose.rotation
            * (inertias[body] * (pose.rotation.conjugate() * velocities[body].angular));
        mass += masses[body];
        center += (com - anchor) * masses[body];
        momentum = momentum + SpatialVector::new(p, h + com.cross(p));
    }
    if !mass.is_finite() || mass <= 0.0 {
        return Err(Error::Solver("invalid floating articulation mass".into()));
    }
    center /= mass;
    let mut inertia = Mat3::ZERO;
    for &child in children {
        let body = child as usize;
        let pose = poses[body];
        let offset = (pose.position - origin + pose.rotation * coms[body] - anchor) - center;
        let r = Mat3::from_quat(pose.rotation);
        let outer = Mat3::from_cols(offset * offset.x, offset * offset.y, offset * offset.z);
        inertia += r * inertias[body] * r.transpose()
            + (Mat3::IDENTITY * offset.length_squared() - outer) * masses[body];
    }
    Ok(Totals {
        mass,
        center: anchor + center,
        momentum,
        inertia,
    })
}

/// A free-floating articulation: its joint range, root joint and first root DOF.
struct Floating {
    art: usize,
    range: Range<usize>,
    root: usize,
    first: usize,
}

/// The selected articulations whose root is an enabled, parentless Free or D6
/// joint without limits or caps, and which hold no immovable body.
fn floating(model: &Model, selected: Option<&[bool]>) -> Result<Vec<Floating>> {
    let count = model
        .articulation_count
        .max(usize::from(model.joint_count > 0));
    if selected.is_some_and(|mask| mask.len() != count) {
        return Err(Error::Solver("invalid floating momentum selection".into()));
    }
    let starts = model.articulation_start.host()?;
    let children = model.joint_child.host()?;
    let offsets = model.joint_dof_offset.host()?;
    let limits_lo = model.joint_limit_lower.host()?;
    let limits_hi = model.joint_limit_upper.host()?;
    let caps = model.joint_velocity_limit.host()?;
    let flags = model.body_flags.host()?;
    let mut found = Vec::new();
    for art in 0..count {
        if selected.is_some_and(|mask| !mask[art]) {
            continue;
        }
        let range = if model.articulation_count == 0 {
            0..model.joint_count
        } else {
            starts[art] as usize..starts[art + 1] as usize
        };
        if range.is_empty() {
            continue;
        }
        let root = range.start;
        let kind = model.joint_type.host()?[root];
        let first = offsets[root] as usize;
        if ![JointType::Free as u32, JointType::D6 as u32].contains(&kind)
            || model.joint_parent.host()?[root] >= 0
            || model.joint_enabled.host()?[root] == 0
            || children[range.clone()]
                .iter()
                .any(|&child| flags[child as usize] & BodyFlags::IMMOVABLE != 0)
            || (first..first + 6).any(|i| {
                limits_lo[i].is_finite() || limits_hi[i].is_finite() || caps[i].is_finite()
            })
        {
            continue;
        }
        found.push(Floating {
            art,
            range,
            root,
            first,
        });
    }
    Ok(found)
}

/// Whether each articulation floats freely, as [`transport`] and [`anchor`] treat it.
pub(crate) fn floating_articulations(model: &Model) -> Result<Vec<bool>> {
    let count = model
        .articulation_count
        .max(usize::from(model.joint_count > 0));
    let mut mask = vec![false; count];
    for floating in floating(model, None)? {
        mask[floating.art] = true;
    }
    Ok(mask)
}

/// An articulation and the momentum about `origin` it is steered to.
struct Bound<'a> {
    floating: &'a Floating,
    origin: Vec3,
    after: Totals,
    target: SpatialVector,
    /// Way of its centre of mass in the position correction.
    moved: Vec3,
}

/// Carries the targets over the position correction: each articulation keeps
/// its linear momentum and its spin about its centre of mass.
fn carry(bounds: &mut [Bound<'_>]) {
    for bound in bounds {
        bound.target.angular += bound.moved.cross(bound.target.linear);
    }
}

/// Turns each group rigidly about its common centre until its angular momentum
/// is that before the position correction.
fn turn_groups(bounds: &mut [Bound<'_>], groups: &[Vec<usize>]) -> Result<()> {
    let slots: BTreeMap<usize, usize> = bounds
        .iter()
        .enumerate()
        .map(|(slot, bound)| (bound.floating.art, slot))
        .collect();
    for group in groups {
        let Some(members) = group
            .iter()
            .map(|art| slots.get(art).copied())
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let mut mass = 0.0;
        let mut center = Vec3::ZERO;
        let mut gained = Vec3::ZERO;
        for bound in members.iter().map(|&slot| &bounds[slot]) {
            mass += bound.after.mass;
            center += (bound.origin + bound.after.center) * bound.after.mass;
            gained += bound.moved.cross(bound.target.linear);
        }
        if gained == Vec3::ZERO {
            continue;
        }
        center /= mass;
        let mut inertia = Mat3::ZERO;
        for bound in members.iter().map(|&slot| &bounds[slot]) {
            let offset = bound.origin + bound.after.center - center;
            let outer = Mat3::from_cols(offset * offset.x, offset * offset.y, offset * offset.z);
            inertia += bound.after.inertia
                + (Mat3::IDENTITY * offset.length_squared() - outer) * bound.after.mass;
        }
        let turn = Vec3::from_slice(&crate::rigid_impulse::solve_mass(
            &inertia.to_cols_array(),
            &(-gained).to_array(),
            3,
        )?);
        for &slot in &members {
            let bound = &mut bounds[slot];
            let offset = bound.origin + bound.after.center - center;
            let push = turn.cross(offset) * bound.after.mass;
            bound.target.linear += push;
            bound.target.angular += bound.after.inertia * turn + bound.after.center.cross(push);
        }
    }
    Ok(())
}

/// Way of the centre of mass from `center` to that of the corrected pose.
fn moved(
    model: &Model,
    center: Vec3,
    displacement: Option<&Displacement<'_>>,
    bodies: &[i32],
    origin: Vec3,
) -> Result<Vec3> {
    displacement.map_or(Ok(Vec3::ZERO), |displacement| {
        Ok(totals(model, displacement.reference, bodies, origin)?.center - center)
    })
}

/// Steers the articulations of `output` to their targets.
fn settle(
    model: &Model,
    output: &mut State,
    posed: Option<&State>,
    mut bounds: Vec<Bound<'_>>,
    displacement: Option<&Displacement<'_>>,
) -> Result<()> {
    if let Some(displacement) = displacement {
        carry(&mut bounds);
        turn_groups(&mut bounds, displacement.groups)?;
    }
    let mut steered = Vec::with_capacity(bounds.len());
    for bound in &bounds {
        steered.push((
            bound.floating,
            steer(
                model,
                posed.unwrap_or(output),
                bound.floating.root,
                bound.origin,
                &bound.after,
                bound.target,
            )?,
        ));
    }
    add_root_rates(model, output, &steered)
}

/// Root rates, in root coordinates, that move the momentum `after` measured on
/// `state` about `origin` to `target`.
fn steer(
    model: &Model,
    state: &State,
    root: usize,
    origin: Vec3,
    after: &Totals,
    target: SpatialVector,
) -> Result<[Real; 6]> {
    let delta = target - after.momentum;
    let angular = delta.angular - after.center.cross(delta.linear);
    let solved =
        crate::rigid_impulse::solve_mass(&after.inertia.to_cols_array(), &angular.to_array(), 3)?;
    let spin = Vec3::from_slice(&solved);
    let residual = after.inertia * spin - angular;
    let scale = target.angular.length()
        + after.momentum.angular.length()
        + after.center.length() * (target.linear.length() + after.momentum.linear.length());
    if !residual.is_finite() || residual.length() > 1e-10 * scale {
        return Err(Error::Solver(format!(
            "floating momentum lies outside inertia range: residual={:e}, scale={scale:e}, angular={angular:?}, inertia={:?}",
            residual.length(),
            after.inertia,
        )));
    }
    let (frame, direction) =
        model.joint_motion_frame(state.body_q.host()?, state.joint_q.host()?, root)?;
    let translation =
        delta.linear / after.mass + spin.cross(frame.position - origin - after.center);
    let linear = frame.rotation.conjugate() * translation * direction;
    let angular = frame.rotation.conjugate() * spin * direction;
    let rates = [
        linear.x, linear.y, linear.z, angular.x, angular.y, angular.z,
    ];
    if rates.iter().any(|value| !value.is_finite()) {
        return Err(Error::Solver("floating momentum transport overflow".into()));
    }
    Ok(rates)
}

/// Adds root rates to the articulations of `output`, then refreshes the
/// velocities of their bodies and keeps every other body's velocity.
fn add_root_rates(
    model: &Model,
    output: &mut State,
    rates: &[(&Floating, [Real; 6])],
) -> Result<()> {
    if rates.is_empty() {
        return Ok(());
    }
    let children = model.joint_child.host()?;
    let mut changed = vec![false; model.body_count];
    let qd = output.joint_qd.host_mut()?;
    for (floating, delta) in rates {
        for (axis, value) in delta.iter().enumerate() {
            qd[floating.first + axis] += value;
        }
        for &child in &children[floating.range.clone()] {
            changed[child as usize] = true;
        }
    }
    let retained = output.body_qd.host()?.to_vec();
    eval_body_velocities(model, output)?;
    for (i, &active) in changed.iter().enumerate() {
        if !active {
            output.body_qd.host_mut()?[i] = retained[i];
        }
    }
    Ok(())
}

/// Moves each unrestricted floating articulation of `output` to the world
/// momentum of `input` plus the impulses of the substep. The impulses come
/// from the rate change at `input`; with an RK4 or implicit `trace`, from the
/// stage-weighted wrenches of its stages plus the rate change the corrections
/// added to its end rates, at `input`. With a `trace`, the centre of mass
/// advances along the stages while the corrections leave the articulation's
/// end rates as the trace recorded them, and by the end momentum otherwise.
/// An articulation in `refinement` takes the impulse and the centre's advance
/// recorded there in the place of a trace. The `displacement` of an impact moves
/// the centres of mass and brings no momentum.
pub(crate) fn transport(
    model: &Model,
    input: &State,
    output: &mut State,
    dt: Real,
    displacement: Option<&Displacement<'_>>,
    selected: Option<&[bool]>,
    trace: Option<&crate::featherstone::StagedTrace>,
    refinement: &crate::featherstone::Refinement,
) -> Result<()> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(Error::Solver(
            "invalid floating momentum transport input".into(),
        ));
    }
    let floating = floating(model, selected)?;
    if floating.is_empty() {
        return Ok(());
    }
    let children = model.joint_child.host()?;
    let offsets = model.joint_dof_offset.host()?;
    let masses = model.body_mass.host()?;
    let coms = model.body_com.host()?;
    let worlds = model.body_world.host()?;
    let gravity = model.gravity.host()?;
    // Each recorded stage evaluated at its own pose and rates.
    let staged = match trace {
        Some(trace) if !trace.stages.is_empty() => {
            let mut states = Vec::with_capacity(trace.stages.len());
            for stage in &trace.stages {
                let mut state = input.clone_host()?;
                state.joint_q.host_mut()?.copy_from_slice(&stage.q);
                state.joint_qd.host_mut()?.copy_from_slice(&stage.qd);
                eval_fk(model, &mut state)?;
                eval_body_velocities(model, &mut state)?;
                states.push(state);
            }
            let total: Real = trace.stages.iter().map(|stage| stage.weight).sum();
            Some((trace, states, total))
        }
        _ => None,
    };
    let mut bounds = Vec::with_capacity(floating.len());
    for floating in &floating {
        let Floating {
            art, range, root, ..
        } = floating;
        let (art, root) = (*art, *root);
        let bodies = &children[range.clone()];
        let origin = input.body_q.host()?[children[root] as usize].position;
        let before = totals(model, input, bodies, origin)?;
        let mut after = totals(model, output, bodies, origin)?;
        let dofs = floating.first..offsets[range.end] as usize;
        let input_rates = input.joint_qd.host()?;
        let change = |rates: &[Real]| -> Vec<Real> {
            dofs.clone()
                .map(|i| (rates[i] - input_rates[i]) / dt)
                .collect()
        };
        // Root joint effort of an acceleration at a state, plus gravity, about `origin`.
        let wrench = |state: &State, acceleration: &[Real]| -> Result<SpatialVector> {
            let efforts = crate::rnea::inverse_dynamics_response(model, state, art, acceleration)?;
            let (frame, direction) =
                model.joint_motion_frame(state.body_q.host()?, state.joint_q.host()?, root)?;
            let force = frame.rotation * Vec3::new(efforts[0], efforts[1], efforts[2]) * direction;
            let torque = frame.rotation * Vec3::new(efforts[3], efforts[4], efforts[5]) * direction
                + (frame.position - origin).cross(force);
            let mut wrench = SpatialVector::new(force, torque);
            for &child in bodies {
                let i = child as usize;
                let force = gravity[worlds[i].max(0) as usize] * masses[i];
                let pose = state.body_q.host()?[i];
                let com = pose.position - origin + pose.rotation * coms[i];
                wrench = wrench + SpatialVector::new(force, com.cross(force));
            }
            Ok(wrench)
        };
        let mut derivative = wrench(input, &change(output.joint_qd.host()?))?;
        let mut advance = None;
        if let Some((trace, states, total)) = &staged {
            let corrected = derivative - wrench(input, &change(&trace.rates))?;
            derivative = corrected;
            let mut linear = before.momentum.linear + corrected.linear * dt;
            for (stage, state) in trace.stages.iter().zip(states) {
                let force = wrench(state, &stage.acceleration[dofs.clone()])?;
                derivative = derivative + force.scale(stage.weight / total);
                linear += force.linear * (dt * stage.drift);
            }
            // Corrected rates move the centre by the end momentum, as they move the joints.
            let rates = output.joint_qd.host()?;
            advance = (rates[dofs.clone()] == trace.rates[dofs.clone()]).then_some(linear);
        } else if let Some(refined) = refinement.of(art) {
            let mut reached = input_rates.to_vec();
            reached[dofs.clone()].copy_from_slice(&refined.rates);
            let corrected = derivative - wrench(input, &change(&reached))?;
            derivative = corrected + refined.impulse.scale(1.0 / dt);
            advance = (output.joint_qd.host()?[dofs.clone()] == refined.rates[..])
                .then_some(before.momentum.linear + refined.advance);
        }
        let target = before.momentum + derivative.scale(dt);
        let moved = moved(model, before.center, displacement, bodies, origin)?;
        let advance = advance.unwrap_or(target.linear);
        let shift = before.center + moved + advance * (dt / after.mass) - after.center;
        let (frame, direction) =
            model.joint_motion_frame(output.body_q.host()?, output.joint_q.host()?, root)?;
        let coordinate_shift = frame.rotation.conjugate() * shift * direction;
        let coordinate = model.joint_coord_offset.host()?[root] as usize;
        for axis in 0..3 {
            output.joint_q.host_mut()?[coordinate + axis] += coordinate_shift[axis];
        }
        for &child in bodies {
            output.body_q.host_mut()?[child as usize].position += shift;
        }
        after.center += shift;
        after.momentum.angular += shift.cross(after.momentum.linear);
        bounds.push(Bound {
            floating,
            origin,
            after,
            target,
            moved,
        });
    }
    settle(model, output, None, bounds, displacement)
}

/// World momentum of each unrestricted floating articulation at the end of an
/// integrator step, and the rates the step ended at.
pub(crate) struct Anchor {
    rates: Vec<Real>,
    kept: Vec<(Floating, Vec3, SpatialVector)>,
}

/// Records the momentum of each unrestricted floating articulation of the
/// integrator's `output`, about its root body.
pub(crate) fn anchor(model: &Model, output: &State, selected: Option<&[bool]>) -> Result<Anchor> {
    let floating = floating(model, selected)?;
    if floating.is_empty() {
        return Ok(Anchor {
            rates: Vec::new(),
            kept: Vec::new(),
        });
    }
    let children = model.joint_child.host()?;
    let mut end = output.clone_host()?;
    eval_fk(model, &mut end)?;
    eval_body_velocities(model, &mut end)?;
    let mut kept = Vec::with_capacity(floating.len());
    for floating in floating {
        let origin = end.body_q.host()?[children[floating.root] as usize].position;
        let momentum = totals(model, &end, &children[floating.range.clone()], origin)?.momentum;
        kept.push((floating, origin, momentum));
    }
    Ok(Anchor {
        rates: output.joint_qd.host()?.to_vec(),
        kept,
    })
}

impl Anchor {
    /// Steers each recorded articulation of `output` to its recorded momentum
    /// plus the momentum the corrections' rate change carries at `input`. The
    /// `displacement` of an impact brings no momentum.
    pub(crate) fn restore(
        &self,
        model: &Model,
        input: &State,
        output: &mut State,
        displacement: Option<&Displacement<'_>>,
    ) -> Result<()> {
        if self.kept.is_empty() {
            return Ok(());
        }
        let children = model.joint_child.host()?;
        let mut base = input.clone_host()?;
        base.joint_qd.host_mut()?.copy_from_slice(&self.rates);
        eval_fk(model, &mut base)?;
        eval_body_velocities(model, &mut base)?;
        let mut corrected = base.clone_host()?;
        corrected
            .joint_qd
            .host_mut()?
            .copy_from_slice(output.joint_qd.host()?);
        eval_body_velocities(model, &mut corrected)?;
        let mut current = output.clone_host()?;
        eval_fk(model, &mut current)?;
        eval_body_velocities(model, &mut current)?;
        let mut bounds = Vec::with_capacity(self.kept.len());
        for (floating, origin, momentum) in &self.kept {
            let bodies = &children[floating.range.clone()];
            let impulse = totals(model, &corrected, bodies, *origin)?.momentum
                - totals(model, &base, bodies, *origin)?.momentum;
            let after = totals(model, &current, bodies, *origin)?;
            let center = totals(model, &base, bodies, *origin)?.center;
            bounds.push(Bound {
                floating,
                origin: *origin,
                after,
                target: *momentum + impulse,
                moved: moved(model, center, displacement, bodies, *origin)?,
            });
        }
        settle(model, output, Some(&current), bounds, displacement)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two balls pushed 1 mm apart along Y while the second passes at 5 m/s along X.
    fn passing(floating: &[Floating; 2]) -> Vec<Bound<'_>> {
        let balls = [(-0.05, -0.0005, 0.0), (0.05, 0.0005, 5.0)];
        floating
            .iter()
            .zip(balls)
            .map(|(floating, (height, moved, speed))| {
                let center = Vec3::Y * (height + moved);
                let linear = Vec3::X * speed;
                Bound {
                    floating,
                    origin: Vec3::ZERO,
                    after: Totals {
                        mass: 1.0,
                        center,
                        momentum: SpatialVector::ZERO,
                        inertia: Mat3::IDENTITY * 0.001,
                    },
                    target: SpatialVector::new(linear, (Vec3::Y * height).cross(linear)),
                    moved: Vec3::Y * moved,
                }
            })
            .collect()
    }

    /// Spin of a target about its centre of mass.
    fn spin(bound: &Bound<'_>) -> Vec3 {
        (bound.target.angular - bound.after.center.cross(bound.target.linear)) / 0.001
    }

    fn sum(bounds: &[Bound<'_>]) -> SpatialVector {
        bounds
            .iter()
            .fold(SpatialVector::ZERO, |sum, bound| sum + bound.target)
    }

    #[test]
    fn carried_bodies_keep_their_spin_and_turned_groups_their_momentum() {
        let floating = [0, 1].map(|art| Floating {
            art,
            range: art..art + 1,
            root: art,
            first: 6 * art,
        });
        let mut bounds = passing(&floating);
        let before = sum(&bounds);
        carry(&mut bounds);
        assert!(bounds.iter().all(|bound| spin(bound).length() < 1e-12));
        assert!((sum(&bounds).linear - before.linear).length() < 1e-15);
        let gained = sum(&bounds).angular - before.angular;
        assert!((gained - Vec3::Z * -0.0025).length() < 1e-15, "{gained:?}");

        let mut grounded = passing(&floating);
        carry(&mut grounded);
        turn_groups(&mut grounded, &[vec![0, 2]]).unwrap();
        assert!(
            grounded
                .iter()
                .zip(&bounds)
                .all(|(a, b)| a.target == b.target)
        );

        turn_groups(&mut bounds, &[vec![0, 1]]).unwrap();
        let after = sum(&bounds);
        assert!((after.linear - before.linear).length() < 1e-15);
        assert!((after.angular - before.angular).length() < 1e-15);
        let turn = 0.0025 / (2.0 * 0.0505 * 0.0505 + 0.002);
        for bound in &bounds {
            assert!((spin(bound) - Vec3::Z * turn).length() < 1e-9);
        }
        let apart = bounds[1].target.linear - bounds[0].target.linear;
        assert!((apart - Vec3::X * (5.0 - turn * 0.101)).length() < 1e-12);
    }
}
