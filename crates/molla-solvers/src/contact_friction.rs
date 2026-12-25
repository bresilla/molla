//! Substep Coulomb impulses using articulated tangential effective mass.

use crate::{
    articulated_response::ArticulatedResponse,
    penalty_contact::{ContactForce, FrictionRegime},
    rigid_rows::{self, Domain, Projection, RowSolveStats},
};
use molla_core::{Result, ShapeId};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::{BodyFlags, Model, State};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct Contact {
    pub reading: usize,
    pub directions: [Vec3; 2],
    pub ends: [Vec<(usize, SpatialVector)>; 2],
    pub rates: [Real; 2],
    pub moving: bool,
}

/// Mean offset `p . n` of each collider pair's loaded points, for pairs whose
/// normals all agree.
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
    for (index, reading) in readings.iter().enumerate() {
        if reading.normal_force <= 0.0 || reading.static_friction == 0.0 {
            continue;
        }
        let point = match planes.get(&reading.colliders) {
            Some(&Some(offset)) => {
                reading.point + reading.normal * (offset - reading.point.dot(reading.normal))
            }
            _ => reading.point,
        };
        let normal = reading.normal;
        let basis = if normal.x.abs() < 0.6 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let tangent = normal.cross(basis).normalize();
        let directions = [tangent, normal.cross(tangent)];
        let mut contact = Contact {
            reading: index,
            directions,
            ends: [Vec::new(), Vec::new()],
            rates: [0.0; 2],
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
                for row in 0..2 {
                    let wrench = SpatialVector::new(
                        directions[row] * sign,
                        arm.cross(directions[row] * sign),
                    );
                    if flags[body] & BodyFlags::FIXED == 0 {
                        contact.rates[row] += wrench.linear.dot(velocities[body].linear)
                            + wrench.angular.dot(velocities[body].angular);
                    }
                    contact.ends[row].push((body, wrench));
                }
                if let Some(art) = body_art[body] {
                    arts.push(art);
                }
            }
            for row in 0..2 {
                contact.rates[row] += sign * directions[row].dot(belt);
            }
        }
        contact.moving = contact.rates[0].hypot(contact.rates[1]) > rigid_rows::CAPTURE_SPEED;
        for row in 0..2 {
            contact.rates[row] +=
                crate::kinematic_motion::project(&boundary_delta, &contact.ends[row]);
        }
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

pub(crate) fn apply(
    model: &Model,
    input: &State,
    rates: &mut [Real],
    dt: Real,
    readings: &mut [ContactForce],
) -> Result<Option<RowSolveStats>> {
    if !readings
        .iter()
        .any(|r| r.normal_force > 0.0 && r.static_friction > 0.0)
    {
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
        let count = 2 * contacts.len();
        let mut free: Vec<_> = contacts.iter().flat_map(|c| c.rates).collect();
        let arts: BTreeSet<_> = contacts
            .iter()
            .flat_map(|c| &c.ends[0])
            .filter_map(|(body, _)| body_art[*body])
            .collect();
        let mut slot = BTreeMap::new();
        let mut projections = Vec::new();
        for art in arts {
            let first = offsets[starts[art] as usize] as usize;
            let n = offsets[starts[art + 1] as usize] as usize - first;
            if n > 0 {
                slot.insert(art, projections.len());
                projections.push(Projection::new(art, first, n));
            }
        }
        for (c, contact) in contacts.iter().enumerate() {
            for row in 0..2 {
                for &(body, wrench) in &contact.ends[row] {
                    let Some(&p) = body_art[body].and_then(|art| slot.get(&art)) else {
                        continue;
                    };
                    let projection = &mut projections[p];
                    let (art, n) = (projection.art, projection.dofs);
                    let j = response.jacobian(art, body)?;
                    let coef = projection.row_mut(2 * c + row);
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
        }
        let start = input.joint_qd.host()?;
        for projection in &projections {
            projection.add_velocity(rates, start, &mut free);
        }
        let domains: Vec<_> = contacts
            .iter()
            .map(|c| {
                let r = &readings[c.reading];
                Domain::Disk {
                    static_cap: r.normal_force * dt * r.static_friction,
                    dynamic_cap: r.normal_force * dt * r.friction,
                    moving: c.moving,
                }
            })
            .collect();
        let solution = rigid_rows::solve(
            &mut response,
            &projections,
            &free,
            &domains,
            &vec![0.0; count],
        )?;
        stats.absorb(solution.stats);
        let impulses = solution.impulses;
        for (projection, delta) in projections.iter().zip(&solution.rates) {
            for (k, value) in delta.iter().enumerate() {
                rates[projection.first + k] += value;
            }
        }
        for (c, contact) in contacts.iter().enumerate() {
            let reading = &mut readings[contact.reading];
            reading.tangent_impulse = contact.directions[0] * impulses[2 * c]
                + contact.directions[1] * impulses[2 * c + 1];
            reading.force_on_b += reading.tangent_impulse / dt;
            reading.friction_regime = if !solution.dynamic[c] || solution.sticking[c] {
                FrictionRegime::Sticking
            } else {
                FrictionRegime::Sliding
            };
            reading.applied_friction = if solution.dynamic[c] {
                reading.friction
            } else {
                reading.static_friction
            };
            reading.acted = reading.force_on_b.length_squared() > 0.0;
        }
    }
    Ok(Some(stats))
}
