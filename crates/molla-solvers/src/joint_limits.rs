//! Coupled unilateral velocity reactions for scalar joint stops.

use molla_core::{Error, Result};
use molla_math::{Quat, Real, Vec3};
use molla_sim::{JointType, Model, State};

use crate::rigid_rows::RowSolveStats;

/// Relative complementarity residual accepted from the scalar stop active set.
const SCALAR_TOLERANCE: Real = 1e-8;
/// Relative rate violation accepted from the mixed stop rows.
const MIXED_TOLERANCE: Real = 1e-10;
/// Re-linearised solves of the mixed stop rows per step.
const MIXED_PASSES: usize = 16;
/// Feasible scaling of the mixed stop rates counted as drastic below this.
const DRASTIC_SCALE: Real = 1e-3;
/// Step turn `|ω|·dt` past which the Cayley rotation `2·atan(|ω|·dt/2)` lies
/// within one ulp of a half turn, where `|ω|·dt/2` exceeds `1/ε`.
const UNRESOLVED_TURN: Real = 2. / Real::EPSILON;

struct Stop {
    dof: usize,
    sign: Real,
    velocity: Real,
    response: Vec<Real>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn react_scalar_stops(
    model: &Model,
    state: &State,
    articulation: usize,
    acceleration: &mut [Real],
    dt: Real,
    rigorous_distance: bool,
    joint_mass: &mut crate::joint_mass::JointMass<'_>,
) -> Result<RowSolveStats> {
    let starts = model.articulation_start.host()?;
    let (begin, end) = if model.articulation_count == 0 {
        (0, model.joint_count)
    } else {
        (
            starts[articulation] as usize,
            starts[articulation + 1] as usize,
        )
    };
    let offsets = model.joint_dof_offset.host()?;
    let first = offsets[begin] as usize;
    let count = (offsets[end] - offsets[begin]) as usize;
    let q = state.joint_q.host()?;
    let qd = state.joint_qd.host()?;
    let coords = model.joint_coord_offset.host()?;
    let kinds = model.joint_type.host()?;
    let enabled = model.joint_enabled.host()?;
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    let advance = dt;
    if advance == 0.0 || count == 0 {
        return Ok(RowSolveStats::default());
    }
    if has_mixed_stops(model, begin..end, rigorous_distance)? {
        return react_mixed_stops(model, state, articulation, acceleration, dt, joint_mass);
    }
    let mut velocity: Vec<_> = (first..first + count)
        .map(|i| qd[i] + dt * acceleration[i])
        .collect();
    let mut stops = Vec::new();
    for joint in begin..end {
        if enabled[joint] == 0
            || ![JointType::Revolute as u32, JointType::Prismatic as u32].contains(&kinds[joint])
        {
            continue;
        }
        let dof = offsets[joint] as usize;
        if lower[dof].is_finite()
            && upper[dof].is_finite()
            && (upper[dof] - lower[dof]).abs() < 1e-12
        {
            continue;
        }
        for (sign, bound) in [(1.0, lower[dof]), (-1.0, upper[dof])] {
            if bound.is_finite() {
                stops.push(Stop {
                    dof: dof - first,
                    sign,
                    velocity: sign * (bound - q[coords[joint] as usize]) / advance,
                    response: Vec::new(),
                });
            }
        }
    }
    if !stops.iter().any(|s| s.sign * velocity[s.dof] < s.velocity) {
        return Ok(RowSolveStats::default());
    }
    let _span = tracing::debug_span!("scalar_stops", stops = stops.len()).entered();
    let response_span = tracing::debug_span!("scalar_stop_responses").entered();
    let factor = joint_mass.factor(articulation, count)?;
    let units: Vec<_> = stops
        .iter()
        .map(|stop| {
            let mut unit = vec![0.0; count];
            unit[stop.dof] = stop.sign;
            unit
        })
        .collect();
    for (stop, response) in stops.iter_mut().zip(factor.solve_batch(&units)?) {
        stop.response = response;
    }
    drop(response_span);
    let gram_span = tracing::debug_span!("scalar_stop_gram").entered();
    stops.retain(|s| s.sign * s.response[s.dof] > 0.0);
    let n = stops.len();
    let mut gram = vec![0.0; n * n];
    let rhs: Vec<_> = stops
        .iter()
        .map(|s| s.velocity - s.sign * velocity[s.dof])
        .collect();
    for i in 0..n {
        for j in 0..n {
            gram[i * n + j] = 0.5
                * (stops[i].sign * stops[j].response[stops[i].dof]
                    + stops[j].sign * stops[i].response[stops[j].dof]);
        }
    }
    drop(gram_span);
    let (impulses, settled) = tracing::debug_span!("scalar_stop_impulses")
        .in_scope(|| nonnegative_impulses(&gram, &rhs))?;
    let residual = complementarity(&gram, &rhs, &impulses)?;
    for (stop, impulse) in stops.iter().zip(impulses) {
        for (v, response) in velocity.iter_mut().zip(&stop.response) {
            *v += impulse * response;
        }
    }
    if velocity.iter().any(|v| !v.is_finite()) {
        return Err(Error::Solver("non-finite joint limit reaction".into()));
    }
    for (i, v) in velocity.into_iter().enumerate() {
        acceleration[first + i] = (v - qd[first + i]) / dt;
    }
    Ok(RowSolveStats {
        solves: 1,
        passes: 1,
        exact: 1,
        residual,
        rows_converged: settled && residual <= SCALAR_TOLERANCE,
        ..RowSolveStats::default()
    })
}

pub(crate) fn has_mixed_stops(
    model: &Model,
    joints: std::ops::Range<usize>,
    rigorous_distance: bool,
) -> Result<bool> {
    let kinds = model.joint_type.host()?;
    let enabled = model.joint_enabled.host()?;
    let offsets = model.joint_dof_offset.host()?;
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    let caps = model.joint_velocity_limit.host()?;
    Ok(joints.into_iter().any(|j| {
        let first = offsets[j] as usize;
        enabled[j] != 0
            && ((kinds[j] == JointType::Ball as u32
                && molla_sim::joint_control::ball_coupled_stops(
                    &lower[first..first + 3],
                    &upper[first..first + 3],
                    &caps[first..first + 3],
                ))
                || (kinds[j] == JointType::D6 as u32
                    && molla_sim::joint_control::d6_coupled_stops(
                        &lower[first..first + 6],
                        &upper[first..first + 6],
                        &caps[first..first + 6],
                    ))
                || (rigorous_distance
                    && kinds[j] == JointType::Distance as u32
                    && molla_sim::joint_control::distance_coupled_stops(
                        &lower[first..first + 6],
                        &upper[first..first + 6],
                        &caps[first..first + 6],
                    )))
    }))
}

/// Stop reactions with total impulses from the incoming rates: a solve
/// linearised at the step's start rotation, then solves re-linearised at the
/// predicted rotations, each kept along its direction while it lowers the
/// distance to the incoming rates plus the weighted stop violation; the start
/// solve stays when the first of them moves its end pose by less than the
/// tolerance. Pushes
/// from the last rates then close what those solves leave open. A result that
/// still misses the stops, or holds more kinetic energy than the incoming
/// rates, gives way to the nearer of the largest feasible scalings of the
/// incoming rates and of the last rates, or of the first solve when the last
/// rates gained energy. Non-finite stop rows at the incoming or the last rates
/// are an error, and so is a scaling of rates that turn a limited joint past
/// `UNRESOLVED_TURN` in one step, a rotation the Cayley step cannot tell from a
/// half turn. Scalings are counted in `scaled_stops`, those below
/// `DRASTIC_SCALE` in `drastic_stop_scalings`.
#[allow(clippy::too_many_arguments)]
fn react_mixed_stops(
    model: &Model,
    state: &State,
    articulation: usize,
    acceleration: &mut [Real],
    dt: Real,
    mass: &mut crate::joint_mass::JointMass<'_>,
) -> Result<RowSolveStats> {
    let (first, count) = articulation_dofs(model, articulation)?;
    let qd = state.joint_qd.host()?[first..first + count].to_vec();
    let matrix = mass.matrix(articulation)?.to_vec();
    let base = acceleration.to_vec();
    let mut pass = |acceleration: &mut [Real], anchored: bool, reaction: Reaction| {
        react_mixed_stops_iteration(
            model,
            state,
            articulation,
            acceleration,
            &base,
            dt,
            mass,
            reaction,
            anchored,
        )
    };
    let set = |acceleration: &mut [Real], rates: &[Real]| {
        for (k, rate) in rates.iter().enumerate() {
            acceleration[first + k] = (rate - qd[k]) / dt;
        }
    };
    let quadratic = |a: &[Real], b: &[Real]| {
        (0..count)
            .map(|i| {
                a[i] * (0..count)
                    .map(|j| matrix[i * count + j] * b[j])
                    .sum::<Real>()
            })
            .sum::<Real>()
    };
    let mut stats = RowSolveStats::default();
    let incoming = pass(acceleration, false, Reaction::Measure)?;
    if incoming.residual <= MIXED_TOLERANCE {
        stats.residual = incoming.residual;
        stats.rows_converged = true;
        stats.aliased = aliased_joints(model, articulation, &incoming.rates, dt)?;
        return Ok(stats);
    }
    if !incoming.residual.is_finite() {
        return Err(Error::Solver(
            "non-finite mixed joint limits at the incoming rates".into(),
        ));
    }
    let origin = incoming.rates;
    let distance = |rates: &[Real]| {
        let offset: Vec<_> = rates.iter().zip(&origin).map(|(a, b)| a - b).collect();
        0.5 * quadratic(&offset, &offset)
    };
    pass(acceleration, true, Reaction::Total)?;
    let anchor = pass(acceleration, false, Reaction::Measure)?.rates;
    stats.passes = 1;
    while stats.passes < MIXED_PASSES {
        let start = acceleration.to_vec();
        let step = pass(acceleration, false, Reaction::Total)?;
        stats.passes += 1;
        if !step.residual.is_finite() {
            acceleration.copy_from_slice(&start);
            break;
        }
        // The first solve stays, for the pushes to close, when re-linearising
        // moves its end pose by less than the tolerance.
        if stats.passes == 2 && step.moved * dt <= MIXED_TOLERANCE {
            acceleration.copy_from_slice(&start);
            break;
        }
        if step.residual <= MIXED_TOLERANCE && step.moved <= MIXED_TOLERANCE {
            break;
        }
        // Backtracking on the l1 merit with a weight above every impulse.
        let weight = 2. * step.impulse;
        let reference = distance(&step.rates) + weight * step.violation;
        let candidate = acceleration.to_vec();
        let mut fraction = 1.;
        let accepted = loop {
            for (a, (s, c)) in acceleration.iter_mut().zip(start.iter().zip(&candidate)) {
                *a = s + fraction * (c - s);
            }
            let trial = pass(acceleration, false, Reaction::Measure)?;
            if trial.residual.is_finite()
                && distance(&trial.rates) + weight * trial.violation < reference
            {
                break true;
            }
            fraction *= 0.5;
            if fraction < 1e-6 {
                break false;
            }
        };
        if !accepted {
            acceleration.copy_from_slice(&start);
            break;
        }
    }
    let mut last = pass(acceleration, false, Reaction::Measure)?;
    for _ in 0..MIXED_PASSES {
        if !(last.residual > MIXED_TOLERANCE && last.residual.is_finite()) {
            break;
        }
        pass(acceleration, false, Reaction::Increment)?;
        stats.passes += 1;
        last = pass(acceleration, false, Reaction::Measure)?;
    }
    if !last.residual.is_finite() {
        return Err(Error::Solver(
            "non-finite mixed joint limit reaction".into(),
        ));
    }
    let ceiling = 0.5 * quadratic(&origin, &origin);
    let gained = 0.5 * quadratic(&last.rates, &last.rates) > ceiling * (1. + 1e-12);
    if !(last.residual <= MIXED_TOLERANCE) || gained {
        let solved = if gained { anchor } else { last.rates.clone() };
        for (rates, which) in [(&origin, "incoming rates"), (&solved, "solved rates")] {
            if spun_joints(model, articulation, rates, dt, UNRESOLVED_TURN)? > 0 {
                return Err(Error::Solver(format!(
                    "mixed joint limits past the step's resolution at the {which}"
                )));
            }
        }
        // The nearer of the largest feasible scalings of the solve and of the incoming rates.
        let mut nearest: Option<(Vec<Real>, Real)> = None;
        for candidate in [solved, origin.clone()] {
            let scaled =
                |scale: Real| -> Vec<Real> { candidate.iter().map(|v| scale * v).collect() };
            let mut feasible = |scale: Real| -> Result<bool> {
                set(acceleration, &scaled(scale));
                Ok(pass(acceleration, false, Reaction::Measure)?.residual <= MIXED_TOLERANCE)
            };
            if !feasible(0.)? {
                break;
            }
            let scale = largest_feasible_scale(&mut feasible)?;
            let rates = scaled(scale);
            if nearest
                .as_ref()
                .is_none_or(|(near, _)| distance(&rates) < distance(near))
            {
                nearest = Some((rates, scale));
            }
        }
        if let Some((_, scale)) = nearest {
            stats.scaled_stops = 1;
            stats.drastic_stop_scalings = usize::from(scale < DRASTIC_SCALE);
        }
        set(
            acceleration,
            nearest.as_ref().map_or(&last.rates, |(rates, _)| rates),
        );
        last = pass(acceleration, false, Reaction::Measure)?;
    }
    if !last.residual.is_finite() {
        return Err(Error::Solver(
            "non-finite mixed joint limit reaction".into(),
        ));
    }
    stats.solves = stats.passes;
    stats.residual = last.residual;
    stats.rows_converged = last.residual <= MIXED_TOLERANCE;
    stats.aliased = aliased_joints(model, articulation, &last.rates, dt)?;
    Ok(stats)
}

/// Largest scale in `[0, 1]` that `feasible` accepts, by bisection from an
/// accepted zero.
fn largest_feasible_scale(feasible: &mut impl FnMut(Real) -> Result<bool>) -> Result<Real> {
    if feasible(1.)? {
        return Ok(1.);
    }
    let (mut low, mut high) = (0., 1.);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if feasible(middle)? {
            low = middle;
        } else {
            high = middle;
        }
    }
    Ok(low)
}

/// What a stop pass does after measuring its rows.
#[derive(Clone, Copy, PartialEq)]
enum Reaction {
    Measure,
    /// Total impulses from the incoming rates.
    Total,
    /// Nonnegative impulses added to the rates the rows are linearised at.
    Increment,
}

/// Ball and D6 joints of `articulation` with a finite angular limit whose
/// angular rate in `rates` turns more than half a turn over `dt`.
fn aliased_joints(model: &Model, articulation: usize, rates: &[Real], dt: Real) -> Result<usize> {
    spun_joints(model, articulation, rates, dt, std::f64::consts::PI)
}

/// Ball and D6 joints of `articulation` with a finite angular limit whose
/// angular rate in `rates` turns more than `limit` over `dt`.
fn spun_joints(
    model: &Model,
    articulation: usize,
    rates: &[Real],
    dt: Real,
    limit: Real,
) -> Result<usize> {
    let (begin, end) = articulation_joints(model, articulation)?;
    let offsets = model.joint_dof_offset.host()?;
    let kinds = model.joint_type.host()?;
    let enabled = model.joint_enabled.host()?;
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    let first = offsets[begin] as usize;
    let mut count = 0;
    for j in begin..end {
        let angular = if kinds[j] == JointType::Ball as u32 {
            0
        } else if kinds[j] == JointType::D6 as u32 {
            3
        } else {
            continue;
        };
        let start = offsets[j] as usize + angular;
        let limited = (start..start + 3).any(|d| lower[d].is_finite() || upper[d].is_finite());
        let local = start - first;
        if enabled[j] == 0 || !limited || rates.len() < local + 3 {
            continue;
        }
        let turn = Vec3::from_slice(&rates[local..local + 3]).length() * dt;
        count += usize::from(turn > limit);
    }
    Ok(count)
}

/// First and one-past-last joint of `articulation`.
fn articulation_joints(model: &Model, articulation: usize) -> Result<(usize, usize)> {
    if model.articulation_count == 0 {
        return Ok((0, model.joint_count));
    }
    let starts = model.articulation_start.host()?;
    Ok((
        starts[articulation] as usize,
        starts[articulation + 1] as usize,
    ))
}

/// First DOF and DOF count of `articulation`.
fn articulation_dofs(model: &Model, articulation: usize) -> Result<(usize, usize)> {
    let (begin, end) = articulation_joints(model, articulation)?;
    let offsets = model.joint_dof_offset.host()?;
    let first = offsets[begin] as usize;
    Ok((first, offsets[end] as usize - first))
}

/// One stop pass: the rows' largest relative and summed rate violations at
/// the rates they are linearised at, and its solve's largest impulse and
/// relative rate change.
struct MixedPass {
    residual: Real,
    violation: Real,
    impulse: Real,
    moved: Real,
    rates: Vec<Real>,
}

/// Relative violation of the stop rows linearised at `acceleration` (infinite
/// when they are not finite), then the `reaction` of those rows, with total
/// impulses measured from `base`. `anchored` linearises every angular stop at
/// the step's start rotation.
#[allow(clippy::too_many_arguments)]
fn react_mixed_stops_iteration(
    model: &Model,
    state: &State,
    articulation: usize,
    acceleration: &mut [Real],
    base: &[Real],
    dt: Real,
    mass: &mut crate::joint_mass::JointMass<'_>,
    reaction: Reaction,
    anchored: bool,
) -> Result<MixedPass> {
    let settled = |residual: Real, rates| MixedPass {
        residual,
        violation: if residual.is_finite() { 0. } else { residual },
        impulse: 0.,
        moved: 0.,
        rates,
    };
    use crate::rigid_rows::Domain;
    let (begin, end) = articulation_joints(model, articulation)?;
    let offsets = model.joint_dof_offset.host()?;
    let (first, count) = articulation_dofs(model, articulation)?;
    let q = state.joint_q.host()?;
    let qd = state.joint_qd.host()?;
    let coords = model.joint_coord_offset.host()?;
    let kinds = model.joint_type.host()?;
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    let caps = model.joint_velocity_limit.host()?;
    let enabled = model.joint_enabled.host()?;
    let flags = model.body_flags.host()?;
    let children = model.joint_child.host()?;
    let advance = dt;
    if advance == 0. || count == 0 {
        return Ok(settled(0., Vec::new()));
    }
    let predicted: Vec<_> = (first..first + count)
        .map(|i| qd[i] + dt * acceleration[i])
        .collect();
    if predicted.iter().any(|v| !v.is_finite()) {
        return Ok(settled(Real::INFINITY, predicted));
    }
    let mut units = Vec::new();
    let mut targets = Vec::new();
    let mut domains = Vec::new();
    let mut add = |start: usize, gradient: &[Real], target: Real, bilateral: bool| {
        let mut unit = vec![0.; count];
        unit[start - first..start - first + gradient.len()].copy_from_slice(gradient);
        units.push(unit);
        targets.push(target);
        domains.push(if bilateral {
            Domain::Bilateral
        } else {
            Domain::Nonnegative
        });
    };
    for j in begin..end {
        if enabled[j] == 0 || flags[children[j] as usize] & molla_sim::BodyFlags::IMMOVABLE != 0 {
            continue;
        }
        let start = offsets[j] as usize;
        let c = coords[j] as usize;
        let locked = |d: usize| {
            lower[start + d].is_finite()
                && upper[start + d].is_finite()
                && (upper[start + d] - lower[start + d]).abs() < 1e-12
        };
        let scalar_axes = if kinds[j] == JointType::D6 as u32 {
            3
        } else if kinds[j] <= 1 {
            1
        } else {
            0
        };
        for d in 0..scalar_axes {
            if locked(d) {
                continue;
            }
            for (sign, bound) in [(1., lower[start + d]), (-1., upper[start + d])] {
                if bound.is_finite() {
                    add(
                        start + d,
                        &[sign],
                        sign * (bound - q[c + d]) / advance,
                        false,
                    );
                }
            }
        }
        if kinds[j] == JointType::D6 as u32 || kinds[j] == JointType::Ball as u32 {
            let angular = if kinds[j] == JointType::Ball as u32 {
                0
            } else {
                3
            };
            let initial = Quat::from_xyzw(
                q[c + angular],
                q[c + angular + 1],
                q[c + angular + 2],
                q[c + angular + 3],
            );
            let rate =
                Vec3::from_slice(&predicted[start - first + angular..start - first + angular + 3]);
            let half_delta = rate * (0.5 * advance);
            let nonlinear = !anchored && !(angular..angular + 3).any(locked);
            let rotation = if nonlinear {
                Quat::from_xyzw(half_delta.x, half_delta.y, half_delta.z, 1.).normalize() * initial
            } else {
                initial
            };
            for row in crate::joint_angles::stops(
                rotation,
                Vec3::from_slice(&lower[start + angular..start + angular + 3]),
                Vec3::from_slice(&upper[start + angular..start + angular + 3]),
            )? {
                let gradient = if nonlinear {
                    (row.gradient - half_delta.cross(row.gradient))
                        / (1. + half_delta.length_squared())
                } else {
                    row.gradient
                };
                let shift = if nonlinear { gradient.dot(rate) } else { 0. };
                add(
                    start + angular,
                    &gradient.to_array(),
                    shift - row.error / advance,
                    row.bilateral,
                );
            }
        }
        if kinds[j] == JointType::Distance as u32 {
            let position = Vec3::from_slice(&q[c..c + 3]);
            let length = position.length();
            if upper[start] == 0. {
                for d in 0..3 {
                    add(start + d, &[1.], -position[d] / advance, true);
                }
            } else {
                let direction = if length > 1e-12 {
                    position / length
                } else {
                    Vec3::X
                };
                let equality = locked(0);
                for (sign, bound) in [(1., lower[start]), (-1., upper[start])] {
                    if bound.is_finite() && !(equality && sign < 0.) {
                        add(
                            start,
                            &(direction * sign).to_array(),
                            sign * (bound - length) / advance,
                            equality,
                        );
                    }
                }
            }
        }
        for d in 0..offsets[j + 1] as usize - start {
            let structural = (kinds[j] <= 1 && locked(d))
                || (kinds[j] == JointType::Ball as u32 && (0..3).all(locked))
                || (kinds[j] == JointType::D6 as u32 && locked(d) && (d < 3 || (3..6).all(locked)));
            let cap = caps[start + d];
            if structural || !cap.is_finite() {
                continue;
            }
            add(start + d, &[1.], -cap, cap == 0.);
            if cap != 0. {
                add(start + d, &[-1.], -cap, false);
            }
        }
    }
    if units.is_empty() {
        return Ok(settled(0., predicted));
    }
    let value_at = |rates: &[Real]| -> Vec<Real> {
        units
            .iter()
            .zip(&targets)
            .map(|(unit, target)| unit.iter().zip(rates).map(|(a, b)| a * b).sum::<Real>() - target)
            .collect()
    };
    let mut residual: Real = 0.;
    let mut violations: Real = 0.;
    for ((&value, &target), domain) in value_at(&predicted).iter().zip(&targets).zip(&domains) {
        let violation = if matches!(domain, Domain::Bilateral) {
            value.abs()
        } else {
            (-value).max(0.)
        };
        violations += violation;
        let relative = violation / (1. + target.abs() + (value + target).abs());
        residual = residual.max(if relative.is_finite() {
            relative
        } else {
            Real::INFINITY
        });
    }
    if reaction == Reaction::Measure || !residual.is_finite() {
        if residual.is_finite() {
            for j in begin..end {
                if enabled[j] == 0
                    || flags[children[j] as usize] & molla_sim::BodyFlags::IMMOVABLE != 0
                {
                    continue;
                }
                for d in offsets[j] as usize..offsets[j + 1] as usize {
                    if caps[d] == 0. {
                        acceleration[d] = -qd[d] / dt;
                    }
                }
            }
        }
        return Ok(MixedPass {
            violation: violations,
            ..settled(residual, predicted)
        });
    }
    let factor = mass.factor(articulation, count)?;
    let responses = factor.solve_batch(&units)?;
    let n = units.len();
    let mut gram = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let dot = |a: &[Real], b: &[Real]| a.iter().zip(b).map(|(a, b)| a * b).sum::<Real>();
            let value = 0.5 * (dot(&units[i], &responses[j]) + dot(&units[j], &responses[i]));
            gram[i * n + j] = value;
            gram[j * n + i] = value;
        }
    }
    let free = if reaction == Reaction::Total {
        let incoming: Vec<_> = (first..first + count)
            .map(|i| qd[i] + dt * base[i])
            .collect();
        value_at(&incoming)
    } else {
        value_at(&predicted)
    };
    let mut impulses =
        crate::rigid_rows::solve_gram(&gram, &free, &domains, &vec![0.; free.len()])?.impulses;
    polish_impulses(&gram, &free, &domains, &mut impulses)?;
    if reaction == Reaction::Total {
        acceleration[first..first + count].copy_from_slice(&base[first..first + count]);
    }
    for (response, impulse) in responses.iter().zip(&impulses) {
        for (d, value) in response.iter().enumerate() {
            acceleration[first + d] += value * impulse / dt;
        }
    }
    let scale = predicted.iter().fold(1., |m: Real, v| m.max(v.abs()));
    let moved = (first..first + count)
        .map(|i| (qd[i] + dt * acceleration[i] - predicted[i - first]).abs())
        .fold(0., Real::max)
        / scale;
    Ok(MixedPass {
        residual,
        violation: violations,
        impulse: impulses.iter().fold(0., |m: Real, v| m.max(v.abs())),
        moved,
        rates: predicted,
    })
}

/// Exact impulses of `gram·λ + free` from an active set started at the rows
/// `impulses` holds active, kept when the set settles with every row's sign
/// and every other row satisfied.
fn polish_impulses(
    gram: &[Real],
    free: &[Real],
    domains: &[crate::rigid_rows::Domain],
    impulses: &mut [Real],
) -> Result<()> {
    use crate::rigid_rows::Domain;
    let n = free.len();
    let bilateral = |i: usize| matches!(domains[i], Domain::Bilateral);
    let value =
        |x: &[Real], i: usize| free[i] + (0..n).map(|j| gram[i * n + j] * x[j]).sum::<Real>();
    let slack = 1e-12 * (1. + free.iter().fold(0., |m: Real, v| m.max(v.abs())));
    let mut active: Vec<bool> = (0..n).map(|i| bilateral(i) || impulses[i] > 0.).collect();
    for _ in 0..2 * n + 2 {
        let rows: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
        let k = rows.len();
        let mut trial = vec![0.; n];
        if k > 0 {
            let mut matrix = vec![0.; k * k];
            for (a, &i) in rows.iter().enumerate() {
                for (b, &j) in rows.iter().enumerate() {
                    matrix[a * k + b] = gram[i * n + j];
                }
            }
            let rhs: Vec<_> = rows.iter().map(|&i| -free[i]).collect();
            let solved = crate::rigid_impulse::MassFactor::new(&matrix, k)?.solve(&rhs)?;
            for (&i, x) in rows.iter().zip(solved) {
                trial[i] = x;
            }
        }
        let leaving = rows
            .iter()
            .copied()
            .filter(|&i| !bilateral(i) && trial[i] < 0.)
            .min_by(|&a, &b| trial[a].total_cmp(&trial[b]));
        if let Some(row) = leaving {
            active[row] = false;
            continue;
        }
        let entering = (0..n)
            .filter(|&i| !active[i])
            .map(|i| (i, value(&trial, i)))
            .filter(|&(_, v)| v < -slack)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((row, _)) = entering {
            active[row] = true;
            continue;
        }
        if trial.iter().all(|v| v.is_finite()) {
            impulses.copy_from_slice(&trial);
        }
        return Ok(());
    }
    Ok(())
}

/// Nonnegative stop impulses from an active set, and whether the set settled
/// within its iteration budget.
fn nonnegative_impulses(gram: &[Real], rhs: &[Real]) -> Result<(Vec<Real>, bool)> {
    let n = rhs.len();
    let mut impulses = vec![0.0; n];
    let mut active = Vec::new();
    for _ in 0..4 * n * n + 1 {
        let entering = (0..n)
            .filter(|i| !active.contains(i))
            .map(|i| {
                (
                    i,
                    rhs[i] - (0..n).map(|j| gram[i * n + j] * impulses[j]).sum::<Real>(),
                )
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let Some((entering, residual)) = entering else {
            return Ok((impulses, true));
        };
        if residual <= 1e-10 {
            return Ok((impulses, true));
        }
        active.push(entering);
        for _ in 0..n + 1 {
            let k = active.len();
            let mut matrix = vec![0.0; k * k];
            let mut target = vec![0.0; k];
            for (i, &row) in active.iter().enumerate() {
                target[i] = rhs[row];
                for (j, &col) in active.iter().enumerate() {
                    matrix[i * k + j] = gram[row * n + col];
                }
            }
            let solved = crate::rigid_impulse::MassFactor::new(&matrix, k)?.solve(&target)?;
            let mut trial = vec![0.0; n];
            for (&i, &value) in active.iter().zip(&solved) {
                trial[i] = value;
            }
            if active.iter().all(|&i| trial[i] > 0.0) {
                impulses = trial;
                break;
            }
            // The first row to reach zero on the way to `trial` leaves the active set.
            let Some((alpha, blocking)) = active
                .iter()
                .filter(|&&i| trial[i] <= 0.0)
                .map(|&i| {
                    let step = if impulses[i] == 0.0 {
                        0.0
                    } else {
                        impulses[i] / (impulses[i] - trial[i])
                    };
                    (step, i)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
            else {
                break;
            };
            for i in 0..n {
                impulses[i] = (impulses[i] + alpha * (trial[i] - impulses[i])).max(0.0);
            }
            impulses[blocking] = 0.0;
            active.retain(|&i| impulses[i] > 0.0);
        }
    }
    Ok((impulses, false))
}

/// Largest complementarity violation of `impulses`, each over `1 + |rhs|`.
fn complementarity(gram: &[Real], rhs: &[Real], impulses: &[Real]) -> Result<Real> {
    let n = rhs.len();
    let mut worst: Real = 0.0;
    for i in 0..n {
        let residual = rhs[i] - (0..n).map(|j| gram[i * n + j] * impulses[j]).sum::<Real>();
        if !impulses[i].is_finite() || impulses[i] < 0.0 || !residual.is_finite() {
            return Err(Error::Solver("invalid joint limit impulse".into()));
        }
        let violation = if impulses[i] > 0.0 {
            residual.abs()
        } else {
            residual.max(0.0)
        };
        worst = worst.max(violation / (1.0 + rhs[i].abs()));
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_set_drops_only_the_stop_that_reaches_zero() {
        for (gram, rhs) in [
            ([42.0, 12.0, 12.0, 5.25], [2.5, 2.0]),
            ([42.0, 25.0, 25.0, 16.25], [2.0, 1.5]),
            ([13.5, 5.0, 5.0, 3.0], [2.5, 1.5]),
            ([2.0, 3.5, 3.5, 33.5], [2.0, 3.5]),
        ] {
            let (impulses, settled) = nonnegative_impulses(&gram, &rhs).unwrap();
            let residual = complementarity(&gram, &rhs, &impulses).unwrap();
            assert!(
                settled && residual <= SCALAR_TOLERANCE,
                "gram {gram:?}: {impulses:?} leaves {residual:e}"
            );
        }
    }

    #[test]
    fn active_set_releases_a_stop_coupled_to_a_stiffer_stop() {
        let gram = [0.01, 0.09, 0.09, 1.0];
        let (result, settled) = nonnegative_impulses(&gram, &[1.0, 2.0]).unwrap();
        assert!(settled && (result[0] - 100.0).abs() < 1e-10);
        assert_eq!(result[1], 0.0);
        assert!(complementarity(&gram, &[1.0, 2.0], &result).unwrap() <= SCALAR_TOLERANCE);
        assert_eq!(
            nonnegative_impulses(&[1.0], &[-1.0]).unwrap(),
            (vec![0.0], true)
        );
    }
}
