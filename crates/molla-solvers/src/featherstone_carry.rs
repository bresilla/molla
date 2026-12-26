//! Contacts of a substep moved with their bodies to the poses of a later stage.

use crate::core::Result;
use crate::math::{Real, Transform, Vec3};
use crate::sim::{Contacts, Model, ShapeGeometry, State};

/// Sine of the angle between a contact normal and a cylinder's axis below which the contact
/// lies on a cap.
const CAP_SINE: Real = 1e-3;

/// One side of a contact at the poses it was found at.
#[derive(Clone, Copy)]
struct Side {
    body: Option<usize>,
    /// Point fixed in the body: the centre or axis point of a round shape, else the contact point.
    core: Vec3,
    /// Radius that rolls around the core, zero for shapes with none.
    radius: Real,
}

/// The contacts found at the body poses `found`, with their normals held.
pub(super) struct Carried<'a> {
    source: &'a Contacts,
    found: Vec<Transform>,
    sides: Vec<[Side; 2]>,
    moved: Contacts,
}

impl<'a> Carried<'a> {
    pub(super) fn new(model: &Model, source: &'a Contacts, state: &State) -> Result<Self> {
        let count = source.count as usize;
        let found = state.body_q.host()?.to_vec();
        let (point, normal) = (source.point.host()?, source.normal.host()?);
        let bodies = [source.a_index.host()?, source.b_index.host()?];
        let shapes = [source.a_shape.host()?, source.b_shape.host()?];
        let local = model.shape_transform.host()?;
        let sides = (0..count)
            .map(|row| {
                [0, 1].map(|side| {
                    let body = Some(bodies[side][row] as usize).filter(|&b| b < found.len());
                    let shape = shapes[side][row] as usize;
                    // Out of the shape, towards the other one.
                    let out = normal[row] * if side == 0 { 1.0 } else { -1.0 };
                    let (offset, radius) =
                        model
                            .shape_geometry
                            .get(shape)
                            .map_or((Vec3::ZERO, 0.0), |geometry| {
                                let turn = body.map_or(local[shape].rotation, |body| {
                                    found[body].rotation * local[shape].rotation
                                });
                                rolling(geometry, turn * Vec3::Y, out)
                            });
                    Side {
                        body,
                        core: point[row] - offset,
                        radius,
                    }
                })
            })
            .collect();
        let mut moved = Contacts::with_capacity(source.capacity);
        moved.count = source.count;
        for (to, from) in [
            (&mut moved.a_index, &source.a_index),
            (&mut moved.b_index, &source.b_index),
            (&mut moved.a_shape, &source.a_shape),
            (&mut moved.b_shape, &source.b_shape),
        ] {
            to.host_mut()?[..count].copy_from_slice(&from.host()?[..count]);
        }
        for (to, from) in [
            (&mut moved.friction, &source.friction),
            (&mut moved.static_friction, &source.static_friction),
            (&mut moved.rolling_friction, &source.rolling_friction),
            (&mut moved.torsional_friction, &source.torsional_friction),
            (&mut moved.restitution, &source.restitution),
        ] {
            to.host_mut()?[..count].copy_from_slice(&from.host()?[..count]);
        }
        moved.normal.host_mut()?[..count].copy_from_slice(&normal[..count]);
        moved.dist.clone_from(&source.dist);
        moved.id.clone_from(&source.id);
        moved.law_force.clone_from(&source.law_force);
        Ok(Self {
            source,
            found,
            sides,
            moved,
        })
    }

    /// The contacts with their points and depths at the body poses of `state`.
    pub(super) fn at(&mut self, state: &State) -> Result<&Contacts> {
        let poses = state.body_q.host()?;
        let (point, depth) = (self.source.point.host()?, self.source.depth.host()?);
        let normal = self.source.normal.host()?;
        for (row, sides) in self.sides.iter().enumerate() {
            let [a, b] = sides.map(|side| {
                side.body.map_or(Vec3::ZERO, |body| {
                    let fixed = self.found[body].inverse_transform_point(side.core);
                    poses[body].transform_point(fixed) - side.core
                })
            });
            self.moved.point.host_mut()?[row] = point[row] + a + (b - a) * share(sides);
            self.moved.depth.host_mut()?[row] = depth[row] - (b - a).dot(normal[row]);
        }
        Ok(&self.moved)
    }
}

/// Share of the second side's motion in the motion of the contact point. The point goes with a
/// round shape, stays on the line between the cores of two, and goes with the side that has a
/// body where neither is round.
fn share([a, b]: &[Side; 2]) -> Real {
    match (a.radius > 0.0, b.radius > 0.0) {
        (true, true) => a.radius / (a.radius + b.radius),
        (true, false) => 0.0,
        (false, true) => 1.0,
        (false, false) => match (a.body, b.body) {
            (Some(_), None) => 0.0,
            (None, Some(_)) => 1.0,
            _ => 0.5,
        },
    }
}

/// Offset of the surface point facing `out` from the core it rolls around, and its radius, for
/// a shape whose local Y axis is `axis`; zero for shapes with no such core.
fn rolling(geometry: &ShapeGeometry, axis: Vec3, out: Vec3) -> (Vec3, Real) {
    let across = out - axis * out.dot(axis);
    let side = |radius: Real| {
        if across.length() > CAP_SINE {
            across.normalize() * radius
        } else {
            Vec3::ZERO
        }
    };
    let offset = match *geometry {
        ShapeGeometry::Sphere { radius } | ShapeGeometry::Capsule { radius, .. } => out * radius,
        ShapeGeometry::Cylinder { radius, .. } => side(radius),
        ShapeGeometry::RoundCylinder {
            radius,
            border_radius,
            ..
        } => side(radius) + out * border_radius,
        _ => Vec3::ZERO,
    };
    (offset, offset.length())
}
