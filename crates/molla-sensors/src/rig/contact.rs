//! Contact sensors: MuJoCo's matched and reduced contact slots and Newton's force-matrix entries.

use molla_core::BodyId;
use molla_math::{Real, Vec3};

use super::eval::Context;
use super::{ContactData, ContactMatch, ContactReduce, ContactSample};

/// One matched contact, oriented so its normal runs from the first match to the second.
struct Oriented {
    index: usize,
    normal: Vec3,
    /// Force on the second matched side.
    force: Vec3,
    first: Option<BodyId>,
    second: Option<BodyId>,
}

fn matches(ctx: &Context<'_, '_>, m: ContactMatch, c: &ContactSample, side: usize) -> bool {
    match m {
        ContactMatch::Any => true,
        ContactMatch::World => c.bodies[side].is_none(),
        ContactMatch::Shape(s) => c.shapes[side] == Some(s),
        ContactMatch::Body(b) => c.bodies[side] == Some(b),
        ContactMatch::Subtree(root) => {
            c.bodies[side].is_some_and(|b| ctx.topo.in_subtree(root.index(), b.index()))
        }
    }
}

/// Which side of `c` is the first match, if the contact matches at all.
fn orient(
    ctx: &Context<'_, '_>,
    first: ContactMatch,
    second: ContactMatch,
    c: &ContactSample,
) -> Option<usize> {
    if matches(ctx, first, c, 0) && matches(ctx, second, c, 1) {
        Some(0)
    } else if matches(ctx, first, c, 1) && matches(ctx, second, c, 0) {
        Some(1)
    } else {
        None
    }
}

/// Deterministic unit tangent orthogonal to `n`.
pub(super) fn tangent(n: Vec3) -> Vec3 {
    let helper = if n.x.abs() < 0.57 { Vec3::X } else { Vec3::Y };
    n.cross(helper).cross(n).normalize_or_zero()
}

fn put(out: &mut [Real], at: &mut usize, values: &[Real]) {
    out[*at..*at + values.len()].copy_from_slice(values);
    *at += values.len();
}

pub(super) fn slots(
    ctx: &Context<'_, '_>,
    first: ContactMatch,
    second: ContactMatch,
    num: usize,
    data: ContactData,
    reduce: ContactReduce,
    out: &mut [Real],
) {
    out.fill(0.0);
    let contacts = ctx.frame.contacts;
    let mut found: Vec<Oriented> = contacts
        .iter()
        .enumerate()
        .filter_map(|(index, c)| {
            orient(ctx, first, second, c).map(|side| Oriented {
                index,
                normal: if side == 0 { c.normal } else { -c.normal },
                force: c.force_on(1 - side),
                first: c.bodies[side],
                second: c.bodies[1 - side],
            })
        })
        .collect();
    let count = found.len();
    if count == 0 {
        return;
    }
    let width = data.width();
    if reduce == ContactReduce::NetForce {
        let total: Vec3 = found.iter().map(|o| o.force).sum();
        let weight: Real = found.iter().map(|o| o.force.length()).sum();
        let pos = if weight > 0.0 {
            found
                .iter()
                .map(|o| contacts[o.index].point * o.force.length())
                .sum::<Vec3>()
                / weight
        } else {
            found.iter().map(|o| contacts[o.index].point).sum::<Vec3>() / count as Real
        };
        let torque: Vec3 = found
            .iter()
            .map(|o| (contacts[o.index].point - pos).cross(o.force))
            .sum();
        let dist = found
            .iter()
            .map(|o| -contacts[o.index].depth)
            .fold(Real::INFINITY, Real::min);
        let mut at = 0;
        write_slot(
            data,
            out,
            &mut at,
            count,
            [Vec3::X, Vec3::Y, Vec3::Z],
            total,
            torque,
            dist,
            pos,
            None,
        );
        return;
    }
    match reduce {
        ContactReduce::MinDist => found.sort_by(|a, b| {
            contacts[b.index]
                .depth
                .total_cmp(&contacts[a.index].depth)
                .then(a.index.cmp(&b.index))
        }),
        ContactReduce::MaxForce => found.sort_by(|a, b| {
            b.force
                .length()
                .total_cmp(&a.force.length())
                .then(a.index.cmp(&b.index))
        }),
        ContactReduce::None | ContactReduce::NetForce => {}
    }
    for (slot, o) in found.iter().take(num).enumerate() {
        let c = &contacts[o.index];
        let n = o.normal;
        let t1 = tangent(n);
        let t2 = n.cross(t1);
        let frame = [n, t1, t2];
        let to_frame = |v: Vec3| Vec3::new(v.dot(n), v.dot(t1), v.dot(t2));
        let velocities = (data.contains(ContactData::LINVEL) || data.contains(ContactData::ANGVEL))
            .then(|| {
                let motion = |b: Option<BodyId>| {
                    b.map_or((Vec3::ZERO, Vec3::ZERO), |b| {
                        let k = &ctx.kin.bodies[b.index()];
                        (k.point_velocity(c.point), k.omega)
                    })
                };
                let (v1, w1) = motion(o.first);
                let (v2, w2) = motion(o.second);
                (to_frame(v2 - v1), to_frame(w2 - w1))
            });
        let mut at = slot * width;
        write_slot(
            data,
            out,
            &mut at,
            count,
            frame,
            to_frame(o.force),
            Vec3::ZERO,
            -c.depth,
            c.point,
            velocities,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn write_slot(
    data: ContactData,
    out: &mut [Real],
    at: &mut usize,
    count: usize,
    frame: [Vec3; 3],
    force: Vec3,
    torque: Vec3,
    dist: Real,
    pos: Vec3,
    velocities: Option<(Vec3, Vec3)>,
) {
    let (linvel, angvel) = velocities.unwrap_or_default();
    if data.contains(ContactData::FOUND) {
        put(out, at, &[count as Real]);
    }
    if data.contains(ContactData::FORCE) {
        put(out, at, &force.to_array());
    }
    if data.contains(ContactData::TORQUE) {
        put(out, at, &torque.to_array());
    }
    if data.contains(ContactData::DIST) {
        put(out, at, &[dist]);
    }
    if data.contains(ContactData::POS) {
        put(out, at, &pos.to_array());
    }
    if data.contains(ContactData::NORMAL) {
        put(out, at, &frame[0].to_array());
    }
    if data.contains(ContactData::TANGENT) {
        put(out, at, &frame[1].to_array());
    }
    if data.contains(ContactData::LINVEL) {
        put(out, at, &linvel.to_array());
    }
    if data.contains(ContactData::ANGVEL) {
        put(out, at, &angvel.to_array());
    }
}

/// Total force, friction force and force-weighted position on `sensing` from `counterpart`.
pub(super) fn force_entry(
    ctx: &Context<'_, '_>,
    sensing: ContactMatch,
    counterpart: ContactMatch,
    out: &mut [Real],
) {
    let (mut total, mut friction, mut weighted, mut weight) =
        (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.0);
    for c in ctx.frame.contacts {
        for side in 0..2 {
            if !(matches(ctx, sensing, c, side) && matches(ctx, counterpart, c, 1 - side)) {
                continue;
            }
            let f = c.force_on(side);
            total += f;
            friction += f - c.normal * f.dot(c.normal);
            weighted += c.point * f.length();
            weight += f.length();
        }
    }
    let pos = if weight > 0.0 {
        weighted / weight
    } else {
        Vec3::ZERO
    };
    out[..3].copy_from_slice(&total.to_array());
    out[3..6].copy_from_slice(&friction.to_array());
    out[6..9].copy_from_slice(&pos.to_array());
}
