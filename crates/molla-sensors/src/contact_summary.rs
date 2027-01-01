//! Per-body contact summary: the CPU twin of the GPU [`crate::ContactSensor`],
//! and contact tables with per-body CSR built from [`ContactSample`]s.

use molla_core::{Error, Result};
use molla_math::{Real, Vec3};
use molla_sim::Contacts;
use molla_storage::{Buffer, BufferUsage};

use crate::rig::ContactSample;

/// Index of static geometry in a contact's body slots.
const STATIC_BODY: u32 = u32::MAX;

/// Per-body contact summary.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BodyContactReading {
    /// Number of contacts this body participates in this frame.
    pub count: u32,
    /// Largest penetration depth across the body's contacts (m).
    /// Zero when the body has no contacts.
    pub max_depth: Real,
    /// Unweighted signed normals, negative on the a-side and positive
    /// on the b-side. Zero when the body has no contacts; not a force sum.
    pub normal_sum: Vec3,
    /// Mean contact point in world frame. Zero when no contacts.
    pub centroid: Vec3,
    /// Net contact force on the body in world axes (N).
    pub force: Vec3,
    /// Sum of the pressing normal forces of the body's contacts (N).
    pub normal_force: Real,
}

/// Summary of `contacts` for `body_count` bodies through their CSR; `forces`
/// holds the force on each contact's side b.
pub fn summarize_contacts(
    body_count: usize,
    contacts: &Contacts,
    forces: Option<&[Vec3]>,
) -> Result<Vec<BodyContactReading>> {
    let count = contacts.count as usize;
    if forces.is_some_and(|f| f.len() != count) {
        return Err(Error::Solver(
            "contact summary: force count differs from contact count".into(),
        ));
    }
    let mut out = vec![BodyContactReading::default(); body_count];
    if count == 0 {
        return Ok(out);
    }
    let offsets = contacts.body_contact_offsets.host()?;
    let indices = contacts.body_contact_indices.host()?;
    if offsets.len() != body_count + 1 {
        return Err(Error::Solver(
            "contact summary: CSR does not match bodies".into(),
        ));
    }
    let (normal, depth, point) = (
        contacts.normal.host()?,
        contacts.depth.host()?,
        contacts.point.host()?,
    );
    for (body, reading) in out.iter_mut().enumerate() {
        let (begin, end) = (offsets[body] as usize, offsets[body + 1] as usize);
        let mut position = Vec3::ZERO;
        for &packed in &indices[begin..end] {
            let (c, is_b) = Contacts::decode_index(packed);
            let c = c as usize;
            if c >= count {
                return Err(Error::Solver(
                    "contact summary: CSR index out of range".into(),
                ));
            }
            let n = normal[c];
            reading.max_depth = reading.max_depth.max(depth[c]);
            reading.normal_sum += if is_b { n } else { -n };
            position += point[c];
            if let Some(forces) = forces {
                let f = forces[c];
                reading.force += if is_b { f } else { -f };
                reading.normal_force += f.dot(n).max(0.0);
            }
        }
        reading.count = (end - begin) as u32;
        if reading.count > 0 {
            reading.centroid = position / reading.count as Real;
        }
    }
    Ok(out)
}

/// Contact table with per-body CSR holding `samples`, and the force on each contact's side b.
pub fn contacts_from_samples(
    body_count: usize,
    samples: &[ContactSample],
) -> Result<(Contacts, Vec<Vec3>)> {
    let n = samples.len();
    let mut contacts = Contacts::with_capacity(n.max(1));
    contacts.count =
        u32::try_from(n).map_err(|_| Error::Solver("contact table: too many contacts".into()))?;
    let slot = |b: Option<molla_core::BodyId>| -> Result<u32> {
        match b {
            None => Ok(STATIC_BODY),
            Some(b) if b.index() < body_count => Ok(b.index() as u32),
            Some(_) => Err(Error::Solver("contact table: body out of range".into())),
        }
    };
    let mut sides = Vec::with_capacity(n);
    for s in samples {
        sides.push([slot(s.bodies[0])?, slot(s.bodies[1])?]);
    }
    for (i, s) in samples.iter().enumerate() {
        contacts.a_index.host_mut()?[i] = sides[i][0];
        contacts.b_index.host_mut()?[i] = sides[i][1];
        contacts.a_shape.host_mut()?[i] = s.shapes[0].map_or(u32::MAX, |x| x.index() as u32);
        contacts.b_shape.host_mut()?[i] = s.shapes[1].map_or(u32::MAX, |x| x.index() as u32);
        contacts.point.host_mut()?[i] = s.point;
        contacts.normal.host_mut()?[i] = s.normal;
        contacts.depth.host_mut()?[i] = s.depth;
    }
    let mut offsets = vec![0u32; body_count + 1];
    for side in sides.iter().flatten().filter(|&&b| b != STATIC_BODY) {
        offsets[*side as usize + 1] += 1;
    }
    for b in 0..body_count {
        offsets[b + 1] += offsets[b];
    }
    let mut cursor = offsets.clone();
    let mut indices = vec![0u32; (offsets[body_count] as usize).max(1)];
    for (c, pair) in sides.iter().enumerate() {
        for (side, &b) in pair.iter().enumerate() {
            if b != STATIC_BODY {
                let packed = if side == 1 {
                    c as u32 | Contacts::B_SIDE_BIT
                } else {
                    c as u32
                };
                indices[cursor[b as usize] as usize] = packed;
                cursor[b as usize] += 1;
            }
        }
    }
    contacts.body_contact_offsets = Buffer::from_vec(offsets, BufferUsage::StorageReadWrite);
    contacts.body_contact_indices = Buffer::from_vec(indices, BufferUsage::StorageReadWrite);
    Ok((contacts, samples.iter().map(|s| s.force).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_core::BodyId;

    #[test]
    fn summary_signs_forces_by_side_and_counts_pressing_only() {
        let sample = |a: Option<usize>, b: Option<usize>, force: Vec3| ContactSample {
            bodies: [a.map(BodyId::from_index), b.map(BodyId::from_index)],
            shapes: [None, None],
            point: Vec3::new(1.0, 0.0, 0.0),
            normal: Vec3::Y,
            depth: 0.01,
            force,
        };
        let samples = [
            sample(None, Some(0), Vec3::new(0.5, 9.81, 0.0)),
            sample(Some(0), Some(1), Vec3::new(0.0, 2.0, 0.0)),
            sample(Some(1), None, Vec3::new(0.0, -1.0, 0.0)),
        ];
        let (contacts, forces) = contacts_from_samples(2, &samples).unwrap();
        let s = summarize_contacts(2, &contacts, Some(&forces)).unwrap();
        assert_eq!(s[0].count, 2);
        assert!((s[0].force - Vec3::new(0.5, 7.81, 0.0)).length() < 1e-12);
        assert_eq!(s[0].normal_force, 9.81 + 2.0);
        assert_eq!(s[0].normal_sum, Vec3::ZERO);
        assert_eq!(s[1].force, Vec3::new(0.0, 3.0, 0.0));
        assert_eq!(s[1].normal_force, 2.0);
        assert_eq!(s[1].normal_sum, Vec3::ZERO);
        assert_eq!(s[1].centroid, Vec3::new(1.0, 0.0, 0.0));
        let bare = summarize_contacts(2, &contacts, None).unwrap();
        assert_eq!(bare[0].force, Vec3::ZERO);
        assert!(summarize_contacts(2, &contacts, Some(&forces[..1])).is_err());
    }
}
