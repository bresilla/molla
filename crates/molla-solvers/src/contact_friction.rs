//! Substep contact impulses: a backward-Euler spring-damper row along each
//! normal and a Coulomb disk across it, using articulated effective mass.

use crate::{
    articulated_response::ArticulatedResponse,
    contact_drift::{self, Touch},
    featherstone::JointEffort,
    penalty_contact::{ContactForce, FrictionRegime},
    rigid_rows::{self, Domain, Projection, Rounds, RowSolveStats, Solution},
};
use molla_core::{Error, Result, ShapeId};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::{BodyFlags, Model, State};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct Contact {
    pub reading: usize,
    pub directions: [Vec3; 2],
    /// Ends of the normal row, then of the two tangent rows.
    pub ends: [Vec<(usize, SpatialVector)>; 3],
    /// Velocity of each row less its target.
    pub free: [Real; 3],
    /// Compliance of the normal row.
    pub softness: Real,
    pub friction: bool,
    pub moving: bool,
}

impl Contact {
    /// Rows of the contact: the normal row, then the tangent pair when it has
    /// friction and `normal` gives the impulse its caps scale with.
    pub(crate) fn width(&self, normal: Option<Real>) -> usize {
        if self.friction && normal.is_some() {
            3
        } else {
            1
        }
    }

    pub(crate) fn domains(
        &self,
        reading: &ContactForce,
        normal: Option<Real>,
        out: &mut Vec<Domain>,
    ) {
        out.push(Domain::Nonnegative);
        if let Some(impulse) = normal.filter(|_| self.friction) {
            out.push(Domain::Disk {
                static_cap: impulse * reading.static_friction,
                dynamic_cap: impulse * reading.friction,
                moving: self.moving,
            });
        }
    }

    /// Writes the normal impulse and, with `disk`, the tangent impulses and
    /// the disk's mode into `reading`.
    pub(crate) fn record(
        &self,
        reading: &mut ContactForce,
        impulses: &[Real],
        disk: Option<(bool, bool)>,
        dt: Real,
    ) {
        reading.normal_force = impulses[0] / dt;
        reading.force_on_b = reading.normal * reading.normal_force;
        if let Some((dynamic, sticking)) = disk {
            reading.tangent_impulse =
                self.directions[0] * impulses[1] + self.directions[1] * impulses[2];
            reading.force_on_b += reading.tangent_impulse / dt;
            reading.friction_regime = if !dynamic || sticking {
                FrictionRegime::Sticking
            } else {
                FrictionRegime::Sliding
            };
            reading.applied_friction = if dynamic {
                reading.friction
            } else {
                reading.static_friction
            };
        }
        reading.acted = reading.force_on_b.length_squared() > 0.0;
    }
}

/// Mean offset along the normal of each collider pair's acting points, or
/// `None` when the pair's normals differ.
fn planes(readings: &[ContactForce]) -> BTreeMap<[Option<ShapeId>; 2], Option<Real>> {
    let mut sums: BTreeMap<_, Option<(Vec3, Real, usize)>> = BTreeMap::new();
    for reading in readings.iter().filter(|r| r.normal_force > 0.0) {
        let entry = sums
            .entry(reading.colliders)
            .or_insert(Some((reading.normal, 0.0, 0)));
        *entry = entry
            .filter(|(normal, _, _)| normal.dot(reading.normal) >= 1.0 - 1e-12)
            .map(|(normal, sum, count)| (normal, sum + reading.point.dot(normal), count + 1));
    }
    sums.into_iter()
        .map(|(key, sum)| (key, sum.map(|(_, sum, count)| sum / count as Real)))
        .collect()
}

fn root(parents: &[usize], mut i: usize) -> usize {
    while parents[i] != i {
        i = parents[i];
    }
    i
}

pub(crate) fn prepare(
    model: &Model,
    input: &State,
    readings: &[ContactForce],
    dt: Real,
) -> Result<(Vec<Option<usize>>, BTreeMap<usize, Vec<Contact>>)> {
    let boundary_delta = crate::kinematic_motion::velocity_delta(model, input, dt)?;
    let flags = model.body_flags.host()?;
    let children = model.joint_child.host()?;
    let starts = if model.articulation_count == 0 {
        vec![0, model.joint_count as u32]
    } else {
        model.articulation_start.host()?.to_vec()
    };
    let mut body_art = vec![None; model.body_count];
    for art in 0..starts.len() - 1 {
        for &body in &children[starts[art] as usize..starts[art + 1] as usize] {
            if flags[body as usize] & BodyFlags::IMMOVABLE == 0 {
                body_art[body as usize] = Some(art);
            }
        }
    }
    let mut parents: Vec<_> = (0..starts.len() - 1).collect();
    let poses = input.body_q.host()?;
    let velocities = input.body_qd.host()?;
    let centers = model.body_com.host()?;
    let planes = planes(readings);
    let mut contacts = Vec::new();
    let at = |reading: &ContactForce| match planes.get(&reading.colliders) {
        Some(&Some(offset)) => {
            reading.point + reading.normal * (offset - reading.point.dot(reading.normal))
        }
        _ => reading.point,
    };
    let touches: Vec<_> = readings
        .iter()
        .map(|reading| {
            (reading.normal_force > 0.0 && !reading.law_owned).then(|| Touch {
                colliders: reading.colliders.map(|shape| shape.map(|s| s.index())),
                bodies: reading.bodies.map(|body| body.map(|b| b.index())),
                point: at(reading),
                normal: reading.normal,
            })
        })
        .collect();
    let held = contact_drift::surfaces(model, input, &touches)?;
    for (index, reading) in readings.iter().enumerate() {
        if reading.normal_force <= 0.0 || reading.law_owned {
            continue;
        }
        let point = at(reading);
        let material = crate::penalty_contact::pair_material(
            model,
            reading.colliders.map(|s| s.map(|s| s.index())),
        );
        let gain = material.stiffness * dt + material.damping;
        if gain <= 0.0 {
            continue;
        }
        let normal = reading.normal;
        let basis = if normal.x.abs() < 0.6 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let tangent = normal.cross(basis).normalize();
        let directions = [tangent, normal.cross(tangent)];
        let axes = [normal, directions[0], directions[1]];
        let mut contact = Contact {
            reading: index,
            directions,
            ends: [Vec::new(), Vec::new(), Vec::new()],
            free: [0.0; 3],
            softness: 1.0 / (dt * gain),
            friction: reading.static_friction > 0.0,
            moving: false,
        };
        let mut arts = Vec::new();
        for side in 0..2 {
            let sign = if side == 0 { -1.0 } else { 1.0 };
            let body = reading.bodies[side].map(|b| b.index());
            let mut belt = reading.colliders[side]
                .and_then(|s| model.shape_surface_velocity.get(s.index()).copied())
                .unwrap_or(Vec3::ZERO);
            if let Some(body) = body {
                belt = poses[body].rotation * belt;
                let arm = point - (poses[body].position + poses[body].rotation * centers[body]);
                // The damper sees the end velocity, the spring the way there.
                let share = (material.damping + 0.5 * material.stiffness * dt) / gain;
                let [own, shared] = held[index][side];
                let changes = [own * share, shared, shared];
                for (row, axis) in axes.iter().enumerate() {
                    contact.free[row] += dt * sign * axis.dot(changes[row]);
                    let wrench = SpatialVector::new(*axis * sign, arm.cross(*axis * sign));
                    if flags[body] & BodyFlags::FIXED == 0 {
                        contact.free[row] += wrench.linear.dot(velocities[body].linear)
                            + wrench.angular.dot(velocities[body].angular);
                    }
                    contact.ends[row].push((body, wrench));
                }
                if let Some(art) = body_art[body] {
                    arts.push(art);
                }
            }
            for row in 1..3 {
                contact.free[row] += sign * axes[row].dot(belt);
            }
        }
        contact.moving = contact.free[1].hypot(contact.free[2]) > rigid_rows::CAPTURE_SPEED;
        for row in 0..3 {
            contact.free[row] +=
                crate::kinematic_motion::project(&boundary_delta, &contact.ends[row]);
        }
        contact.free[0] -= material.stiffness * reading.penetration / gain;
        if let Some(&first) = arts.first() {
            for &art in &arts[1..] {
                let a = root(&parents, first);
                let b = root(&parents, art);
                parents[b] = a;
            }
            contacts.push((first, contact));
        }
    }
    let mut groups = BTreeMap::<usize, Vec<Contact>>::new();
    for (art, contact) in contacts {
        groups.entry(root(&parents, art)).or_default().push(contact);
    }
    Ok((body_art, groups))
}

/// Solves one island of `contacts`; with `normals`, the normal impulses of a
/// frictionless solve, the disks join with caps scaled by them. Returns the
/// solution, the first row of each contact, the projections and the prepared
/// [`Rounds`] that re-solve the island for new caps; the solve stops at the
/// proximal `tolerance`.
#[allow(clippy::too_many_arguments)]
fn solve_island(
    response: &mut ArticulatedResponse<'_>,
    contacts: &[&Contact],
    readings: &[ContactForce],
    body_art: &[Option<usize>],
    spans: &[(usize, usize, usize)],
    couplings: &[crate::joint_drives::Coupling],
    rates: &[Real],
    start: &[Real],
    normals: Option<&[Real]>,
    tolerance: Real,
) -> Result<(Solution, Vec<usize>, Vec<Projection>, Rounds)> {
    let normal = |c: usize| normals.map(|n| n[c]);
    let mut bases = Vec::with_capacity(contacts.len());
    let mut count = 0;
    for (c, contact) in contacts.iter().enumerate() {
        bases.push(count);
        count += contact.width(normal(c));
    }
    let slot: BTreeMap<_, _> = spans
        .iter()
        .enumerate()
        .map(|(p, &(art, _, _))| (art, p))
        .collect();
    let mut projections: Vec<_> = spans
        .iter()
        .map(|&(art, first, n)| Projection::new(art, first, n))
        .collect();
    let mut free = Vec::with_capacity(count);
    let mut softness = Vec::with_capacity(count);
    for (c, contact) in contacts.iter().enumerate() {
        let width = contact.width(normal(c));
        for row in 0..width {
            for &(body, wrench) in &contact.ends[row] {
                let Some(&p) = body_art[body].and_then(|art| slot.get(&art)) else {
                    continue;
                };
                let projection = &mut projections[p];
                let (art, n) = (projection.art, projection.dofs);
                let j = response.jacobian(art, body)?;
                let coef = projection.row_mut(bases[c] + row);
                for k in 0..n {
                    coef[k] += wrench.linear.x * j[k]
                        + wrench.linear.y * j[n + k]
                        + wrench.linear.z * j[2 * n + k]
                        + wrench.angular.x * j[3 * n + k]
                        + wrench.angular.y * j[4 * n + k]
                        + wrench.angular.z * j[5 * n + k];
                }
            }
        }
        free.extend_from_slice(&contact.free[..width]);
        softness.push(contact.softness);
        softness.extend(std::iter::repeat_n(0.0, width - 1));
    }
    for (r, row) in couplings.iter().enumerate() {
        let projection = projections
            .iter_mut()
            .find(|p| (p.first..p.first + p.dofs).contains(&row.dof))
            .ok_or_else(|| Error::Solver("coupled drive outside its contact island".into()))?;
        let column = row.dof - projection.first;
        projection.row_mut(count + r)[column] = 1.0;
        free.push(start[row.dof] + row.offset);
        softness.push(row.softness);
    }
    for projection in &projections {
        projection.add_velocity(rates, start, &mut free);
    }
    let domains = island_domains(contacts, readings, couplings, normals);
    let mut rounds = Rounds::new(response, &projections, &free, &domains, &softness)?;
    let solution = rounds.solve(response, &projections, &domains, tolerance)?;
    Ok((solution, bases, projections, rounds))
}

/// Domains of an island's rows: each contact's normal and, given `normals`,
/// its disk capped by them, then each coupled drive's interval.
fn island_domains(
    contacts: &[&Contact],
    readings: &[ContactForce],
    couplings: &[crate::joint_drives::Coupling],
    normals: Option<&[Real]>,
) -> Vec<Domain> {
    let mut domains = Vec::new();
    for (c, contact) in contacts.iter().enumerate() {
        contact.domains(
            &readings[contact.reading],
            normals.map(|n| n[c]),
            &mut domains,
        );
    }
    domains.extend(couplings.iter().map(|row| Domain::Interval {
        lower: row.bounds[0],
        upper: row.bounds[1],
    }));
    domains
}

/// Solves of an island with friction caps rescaled to its latest normal impulses.
const CAP_ROUNDS: usize = 8;
/// Relative gap between a disk's tangent impulse and its cap within which the cap binds.
const BIND: Real = 1e-6;
/// Change of a binding cap, relative to the island's largest binding cap, that
/// calls for another solve.
const CAP_TOLERANCE: Real = 1e-7;
/// Proximal tolerance of the first capped solve of an island.
const LOOSE: Real = 1e-4;
/// Proximal tolerance of a later round per unit of the cap change that called for it.
const LOOSENESS: Real = 0.1;
/// Change of a binding cap, relative to the largest, above which a group counts as unsettled.
const UNSETTLED: Real = 1e-3;
/// Smallest share of its change a cap takes in one round.
const LEAST_SHARE: Real = 0.1;
/// Stored share of a cap whose change has not turned back yet; it takes the whole change.
const NEVER_TURNED: Real = 2.0;

/// Way of one contact's cap towards the normal impulse its rounds solve for.
#[derive(Clone, Copy)]
struct CapStep {
    /// Change the round before called for (N s).
    last: Real,
    share: Real,
}

impl CapStep {
    const START: Self = Self {
        last: 0.0,
        share: NEVER_TURNED,
    };

    /// The next value of `cap` when its round solved for `solved`. Whole changes that
    /// overshoot turn back and forth; from the second turn on a turning cap goes where
    /// the line through its last two changes puts it at rest.
    fn next(&mut self, cap: Real, solved: Real) -> Real {
        let change = solved - cap;
        if change * self.last >= 0.0 {
            self.share = self.share.max(1.0);
        } else if self.share == NEVER_TURNED {
            self.share = 1.0;
        } else {
            self.share = (self.share * self.last / (self.last - change)).clamp(LEAST_SHARE, 1.0);
        }
        self.last = change;
        if self.share < 1.0 {
            cap + self.share * change
        } else {
            solved
        }
    }
}

/// The normal impulses of `solution`, and the largest change between the cap
/// they would give a disk at or beyond its cap and the one `normals` gave it,
/// relative to the largest such cap; zero without a binding disk.
pub(crate) fn cap_change(
    contacts: &[&Contact],
    readings: &[ContactForce],
    solution: &Solution,
    bases: &[usize],
    normals: &[Real],
) -> (Vec<Real>, Real) {
    let next: Vec<_> = bases.iter().map(|&b| solution.impulses[b]).collect();
    let mut domain = 0;
    let (mut moved, mut scale): (Real, Real) = (0.0, 0.0);
    for (c, (contact, &base)) in contacts.iter().zip(bases).enumerate() {
        let disk = domain + 1;
        domain += 1 + usize::from(contact.friction);
        if !contact.friction {
            continue;
        }
        let reading = &readings[contact.reading];
        let mu = if solution.dynamic[disk] {
            reading.friction
        } else {
            reading.static_friction
        };
        let (used, cap) = (mu * normals[c], mu * next[c]);
        let tangent = solution.impulses[base + 1].hypot(solution.impulses[base + 2]);
        if tangent >= used * (1.0 - BIND) || tangent > cap {
            moved = moved.max((cap - used).abs());
            scale = scale.max(used.max(cap));
        }
    }
    let change = if moved > 0.0 { moved / scale } else { 0.0 };
    (next, change)
}

/// Solves an island's caps from `normals` to a fixed point: `round(normals,
/// tolerance)` solves with the caps `normals` give, to that proximal tolerance,
/// and returns the solution, its normal impulses and their [`cap_change`]. The
/// first round solves to `LOOSE`, a later one to `LOOSENESS` times the change
/// that called for it. A [`CapStep`] moves each contact's cap from one round to the
/// next. Once the change is within `CAP_TOLERANCE` or `CAP_ROUNDS`
/// rounds ran, the last caps are solved again to [`rigid_rows::TOLERANCE`]
/// unless their round already was. The stats of the returned solution count
/// the solves, passes and Newton iterations of every round and keep the rest
/// of the last.
pub(crate) fn cap_rounds(
    mut normals: Vec<Real>,
    mut round: impl FnMut(&[Real], Real) -> Result<(Solution, Vec<Real>, Real)>,
) -> Result<Solution> {
    let (mut rounds, mut tolerance) = (1, LOOSE);
    let mut steps = vec![CapStep::START; normals.len()];
    let mut work = RowSolveStats::default();
    loop {
        let (mut solution, next, change) = round(&normals, tolerance)?;
        let stats = &mut solution.stats;
        stats.solves += work.solves;
        stats.passes += work.passes;
        stats.newton_iterations += work.newton_iterations;
        work = *stats;
        if change > CAP_TOLERANCE && rounds < CAP_ROUNDS {
            for ((cap, step), solved) in normals.iter_mut().zip(&mut steps).zip(next) {
                *cap = step.next(*cap, solved);
            }
            rounds += 1;
            tolerance = (LOOSENESS * change).min(LOOSE);
        } else if tolerance > rigid_rows::TOLERANCE {
            tolerance = rigid_rows::TOLERANCE;
        } else {
            solution.stats.unsettled_caps = usize::from(change > UNSETTLED);
            return Ok(solution);
        }
    }
}

pub(crate) fn apply(
    model: &Model,
    input: &State,
    rates: &mut [Real],
    dt: Real,
    readings: &mut [ContactForce],
    efforts: &mut [JointEffort],
) -> Result<Option<RowSolveStats>> {
    if !readings.iter().any(|r| r.normal_force > 0.0) {
        return Ok(None);
    }
    let (body_art, groups) = prepare(model, input, readings, dt)?;
    if groups.is_empty() {
        return Ok(None);
    }
    let offsets = model.joint_dof_offset.host()?;
    let starts = if model.articulation_count == 0 {
        vec![0, model.joint_count as u32]
    } else {
        model.articulation_start.host()?.to_vec()
    };
    let mut stats = RowSolveStats::default();
    let mut response = ArticulatedResponse::new(model, input);
    for contacts in groups.into_values() {
        let contacts: Vec<_> = contacts.iter().collect();
        let arts: BTreeSet<_> = contacts
            .iter()
            .flat_map(|c| &c.ends[0])
            .filter_map(|(body, _)| body_art[*body])
            .collect();
        let spans: Vec<_> = arts
            .into_iter()
            .map(|art| {
                let first = offsets[starts[art] as usize] as usize;
                (
                    art,
                    first,
                    offsets[starts[art + 1] as usize] as usize - first,
                )
            })
            .filter(|&(_, _, n)| n > 0)
            .collect();
        let (solved, coupled) = solve_group(
            &mut response,
            &contacts,
            readings,
            &body_art,
            &spans,
            efforts,
            rates,
            input.joint_qd.host()?,
            dt,
        )?;
        stats.absorb(solved);
        crate::joint_drives::absorb(efforts, &coupled, dt);
    }
    Ok(Some(stats))
}

/// Solves a group of `contacts` that shares no row with a joint: the normal impulses without
/// friction, then the friction caps they give in [`cap_rounds`]. Adds the change to `rates`,
/// writes the forces into `readings` and returns the work and the impulses of the coupled
/// drives. `spans` holds each articulation of the group with its first dof and dof count.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_group(
    response: &mut ArticulatedResponse<'_>,
    contacts: &[&Contact],
    readings: &mut [ContactForce],
    body_art: &[Option<usize>],
    spans: &[(usize, usize, usize)],
    efforts: &[JointEffort],
    rates: &mut [Real],
    start: &[Real],
    dt: Real,
) -> Result<(RowSolveStats, Vec<(crate::joint_drives::Coupling, Real)>)> {
    let mut stats = RowSolveStats::default();
    let friction = contacts.iter().any(|c| c.friction);
    let mut pins = crate::joint_drives::Pins::new();
    let mut passes = 0;
    // A pair whose drive crosses an end of its box solves again.
    let (coupled, solution, bases, projections) = loop {
        let couplings: Vec<_> = spans
            .iter()
            .flat_map(|&(_, first, n)| {
                crate::joint_drives::couplings(efforts, first..first + n, rates, dt, &pins)
            })
            .collect();
        let (mut solution, mut bases, mut projections, _) = solve_island(
            response,
            contacts,
            readings,
            body_art,
            spans,
            &couplings,
            rates,
            start,
            None,
            rigid_rows::TOLERANCE,
        )?;
        stats.absorb(solution.stats);
        if friction {
            let normals: Vec<_> = bases.iter().map(|&b| solution.impulses[b]).collect();
            let mut prepared: Option<Rounds> = None;
            solution = cap_rounds(normals, |normals, tolerance| {
                let solved = if let Some(rounds) = prepared.as_mut() {
                    let domains = island_domains(contacts, readings, &couplings, Some(normals));
                    rounds.solve(response, &projections, &domains, tolerance)?
                } else {
                    let (first, island_bases, island_projections, rounds) = solve_island(
                        response,
                        contacts,
                        readings,
                        body_art,
                        spans,
                        &couplings,
                        rates,
                        start,
                        Some(normals),
                        tolerance,
                    )?;
                    (bases, projections, prepared) =
                        (island_bases, island_projections, Some(rounds));
                    first
                };
                let (next, change) = cap_change(contacts, readings, &solved, &bases, normals);
                Ok((solved, next, change))
            })?;
            stats.absorb(solution.stats);
        }
        let first = solution.impulses.len() - couplings.len();
        let coupled: Vec<_> = couplings
            .into_iter()
            .zip(solution.impulses[first..].iter().copied())
            .collect();
        let after = |dof: usize| {
            rates[dof]
                + projections
                    .iter()
                    .zip(&solution.rates)
                    .find(|(p, _)| (p.first..p.first + p.dofs).contains(&dof))
                    .map_or(0.0, |(p, delta)| delta[dof - p.first])
        };
        if passes == crate::joint_drives::PAIR_PASSES
            || !crate::joint_drives::settle(&coupled, after, &mut pins)
        {
            break (coupled, solution, bases, projections);
        }
        passes += 1;
    };
    for (projection, delta) in projections.iter().zip(&solution.rates) {
        for (k, value) in delta.iter().enumerate() {
            rates[projection.first + k] += value;
        }
    }
    let mut domain = 0;
    for (contact, &base) in contacts.iter().zip(&bases) {
        let disk = (friction && contact.friction)
            .then(|| (solution.dynamic[domain + 1], solution.sticking[domain + 1]));
        domain += 1 + usize::from(disk.is_some());
        contact.record(
            &mut readings[contact.reading],
            &solution.impulses[base..],
            disk,
            dt,
        );
    }
    Ok((stats, coupled))
}

#[cfg(test)]
#[path = "contact_friction_cases.rs"]
mod cases;

#[cfg(test)]
mod tests {
    use super::*;

    /// The (normal, tolerance) of every round `cap_rounds` runs when round `k`
    /// reports the cap change `changes[k]` (zero past the end), the normal
    /// `k + 1` and `k + 1` passes, and the solution it returns.
    fn rounds(changes: &[Real]) -> (Vec<(Real, Real)>, Solution) {
        let mut seen = Vec::new();
        let solution = cap_rounds(vec![0.0], |normals, tolerance| {
            let k = seen.len();
            seen.push((normals[0], tolerance));
            let solution = Solution {
                impulses: vec![k as Real],
                dynamic: Vec::new(),
                sticking: Vec::new(),
                rates: Vec::new(),
                stats: RowSolveStats {
                    solves: 1,
                    passes: k + 1,
                    newton_iterations: 2 * k + 2,
                    residual: tolerance,
                    rows_converged: k % 2 == 0,
                    stalled: k,
                    ..RowSolveStats::default()
                },
            };
            Ok((
                solution,
                vec![k as Real + 1.0],
                changes.get(k).copied().unwrap_or(0.0),
            ))
        })
        .unwrap();
        (seen, solution)
    }

    fn assert_rounds(changes: &[Real], expected: &[(Real, Real)]) {
        let (seen, last) = rounds(changes);
        let n = seen.len();
        assert_eq!(n, expected.len(), "{changes:?}: {seen:?}");
        for (&(normal, tolerance), &(want, loose)) in seen.iter().zip(expected) {
            assert_eq!(normal, want, "{changes:?}: {seen:?}");
            assert!(
                (tolerance - loose).abs() <= 1e-12 * loose,
                "{changes:?}: {seen:?}"
            );
        }
        assert_eq!(last.impulses[0], (n - 1) as Real, "{changes:?}");
        let stats = last.stats;
        assert_eq!(
            (stats.solves, stats.passes, stats.newton_iterations),
            (n, n * (n + 1) / 2, n * (n + 1)),
            "{changes:?}"
        );
        assert_eq!(
            (stats.residual, stats.rows_converged, stats.stalled),
            (rigid_rows::TOLERANCE, (n - 1) % 2 == 0, n - 1),
            "{changes:?}"
        );
    }

    #[test]
    fn cap_rounds_loosen_with_the_cap_change_and_end_on_an_exact_solve() {
        let exact = rigid_rows::TOLERANCE;
        assert_rounds(&[0.0], &[(0.0, LOOSE), (0.0, exact)]);
        assert_rounds(
            &[1e-2, 1e-4, 1e-6, 1e-9],
            &[
                (0.0, LOOSE),
                (1.0, LOOSE),
                (2.0, LOOSENESS * 1e-4),
                (3.0, LOOSENESS * 1e-6),
                (3.0, exact),
            ],
        );
        let mut unsettled: Vec<_> = (0..CAP_ROUNDS).map(|k| (k as Real, LOOSE)).collect();
        unsettled.push(((CAP_ROUNDS - 1) as Real, exact));
        assert_rounds(&[1e-2; 2 * CAP_ROUNDS], &unsettled);
        assert_rounds(
            &[0.0, 1e-3],
            &[(0.0, LOOSE), (0.0, exact), (2.0, LOOSE), (2.0, exact)],
        );
    }
}
