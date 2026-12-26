//! Closed-form rays and distances of the primitive colliders, independent of the engine's.

use crate::harness::Result;
use molla_math::{Transform, Vec3};
use molla_sim::runtime::{BodyHandle, ColliderGeometry};
use molla_solvers::rigid_world::RigidWorld;

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Ball(f64),
    Box(Vec3),
    /// Radius and half height along local Y.
    Cylinder(f64, f64),
}

#[derive(Clone, Copy, Debug)]
pub struct Solid {
    pub body: Option<BodyHandle>,
    /// Collider index, which sensors report as the shape id.
    pub shape_id: u32,
    pub pose: Transform,
    pub shape: Shape,
}

/// Every ball, box and cylinder collider of the world at its current pose; any other shape is
/// an error.
pub fn solids(world: &RigidWorld) -> Result<Vec<Solid>> {
    world
        .scene
        .colliders()
        .map(|(handle, desc)| {
            let shape = match desc.geometry {
                ColliderGeometry::Ball { radius } => Shape::Ball(radius),
                ColliderGeometry::Cuboid { half_extents } => Shape::Box(half_extents),
                ColliderGeometry::Cylinder {
                    half_height,
                    radius,
                } => Shape::Cylinder(radius, half_height),
                _ => return Err("solids: shape without a closed form".into()),
            };
            Ok(Solid {
                body: desc.parent,
                shape_id: world
                    .scene
                    .collider_index(handle)
                    .ok_or("solids: collider without an index")?
                    .index() as u32,
                pose: world.scene.collider_world_pose(handle)?,
                shape,
            })
        })
        .collect()
}

/// Entry and exit of the line `o + t d` through the slab `|x| <= h` of one axis.
fn slab(o: f64, d: f64, h: f64) -> (f64, f64) {
    if d == 0.0 {
        return if o.abs() <= h {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (f64::INFINITY, f64::NEG_INFINITY)
        };
    }
    let (a, b) = ((-h - o) / d, (h - o) / d);
    (a.min(b), a.max(b))
}

/// Entry and exit of a line through a quadric `a t^2 + 2 b t + c <= 0`.
fn quadric(a: f64, b: f64, c: f64) -> (f64, f64) {
    if a < 1e-18 {
        return if c <= 0.0 {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (f64::INFINITY, f64::NEG_INFINITY)
        };
    }
    let disc = b * b - a * c;
    if disc < 0.0 {
        return (f64::INFINITY, f64::NEG_INFINITY);
    }
    let r = disc.sqrt();
    ((-b - r) / a, (-b + r) / a)
}

impl Solid {
    /// Distance along the unit ray to the first surface point, from outside.
    pub fn ray(&self, origin: Vec3, direction: Vec3) -> Option<f64> {
        let o = self.pose.inverse_transform_point(origin);
        let d = self.pose.rotation.conjugate() * direction;
        let (enter, exit) = match self.shape {
            Shape::Ball(r) => quadric(d.length_squared(), o.dot(d), o.length_squared() - r * r),
            Shape::Box(h) => {
                let s = [
                    slab(o.x, d.x, h.x),
                    slab(o.y, d.y, h.y),
                    slab(o.z, d.z, h.z),
                ];
                (
                    s[0].0.max(s[1].0).max(s[2].0),
                    s[0].1.min(s[1].1).min(s[2].1),
                )
            }
            Shape::Cylinder(r, h) => {
                let side = quadric(
                    d.x * d.x + d.z * d.z,
                    o.x * d.x + o.z * d.z,
                    o.x * o.x + o.z * o.z - r * r,
                );
                let caps = slab(o.y, d.y, h);
                (side.0.max(caps.0), side.1.min(caps.1))
            }
        };
        (enter <= exit && enter >= 0.0).then_some(enter)
    }

    /// Outward unit normal at a surface point; `None` within `edge` of an edge.
    pub fn normal(&self, point: Vec3, edge: f64) -> Option<Vec3> {
        let p = self.pose.inverse_transform_point(point);
        let local = match self.shape {
            Shape::Ball(_) => p.normalize(),
            Shape::Box(h) => {
                let q = p.abs() - h;
                let k = (0..3).max_by(|&a, &b| q[a].total_cmp(&q[b]))?;
                if (0..3).any(|j| j != k && q[j] > -edge) {
                    return None;
                }
                let mut n = Vec3::ZERO;
                n[k] = p[k].signum();
                n
            }
            Shape::Cylinder(r, h) => {
                let (radial, axial) = (p.x.hypot(p.z) - r, p.y.abs() - h);
                if radial.min(axial) > -edge {
                    return None;
                }
                if radial > axial {
                    Vec3::new(p.x, 0.0, p.z).normalize()
                } else {
                    Vec3::Y * p.y.signum()
                }
            }
        };
        Some(self.pose.rotation * local)
    }

    /// Signed distance from a point to the surface, negative inside.
    pub fn distance(&self, point: Vec3) -> f64 {
        let p = self.pose.inverse_transform_point(point);
        match self.shape {
            Shape::Ball(r) => p.length() - r,
            Shape::Box(h) => {
                let q = p.abs() - h;
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
            }
            Shape::Cylinder(r, h) => {
                let (radial, axial) = (p.x.hypot(p.z) - r, p.y.abs() - h);
                radial.max(0.0).hypot(axial.max(0.0)) + radial.max(axial).min(0.0)
            }
        }
    }
}

/// Nearest hit of the ray over all solids: distance and index.
pub fn nearest(solids: &[Solid], origin: Vec3, direction: Vec3) -> Option<(f64, usize)> {
    solids
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.ray(origin, direction).map(|t| (t, i)))
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::rigid;
    use molla_math::Quat;

    /// Rays from outside end on the zero level of the distance, and a sphere trace along the
    /// distance finds no earlier surface.
    #[test]
    fn rays_end_where_the_distance_vanishes() {
        let mut world = RigidWorld::new().unwrap();
        let pose = Transform::new(Vec3::new(0.3, 1.0, -0.4), Quat::from_rotation_z(0.6));
        for geometry in [
            ColliderGeometry::Ball { radius: 0.5 },
            ColliderGeometry::Cuboid {
                half_extents: Vec3::new(0.3, 0.6, 0.2),
            },
            ColliderGeometry::Cylinder {
                half_height: 0.5,
                radius: 0.3,
            },
        ] {
            let body = rigid::fixed(&mut world, pose).unwrap();
            rigid::collider(&mut world, body, geometry, 0.5, 0.0).unwrap();
        }
        for solid in solids(&world).unwrap() {
            let mut hits = 0;
            for i in 0..400 {
                let a = f64::from(i) * 2.399_963;
                let y = 1.0 - 2.0 * (f64::from(i) + 0.5) / 400.0;
                let out = Vec3::new(a.cos(), 0.0, a.sin()) * (1.0 - y * y).sqrt() + Vec3::Y * y;
                let origin = pose.position + out * 3.0;
                let aim = pose.position + Vec3::new(out.y, out.z, out.x) * 0.5;
                let d = (aim - origin).normalize();
                let mut t = 0.0;
                while t < 6.0 && solid.distance(origin + d * t) > 1e-9 {
                    t += solid.distance(origin + d * t);
                }
                match solid.ray(origin, d) {
                    Some(hit) => {
                        hits += 1;
                        assert!((hit - t).abs() < 1e-3, "{hit} vs {t}");
                        let p = origin + d * hit;
                        assert!(solid.distance(p).abs() < 1e-9);
                        if let Some(n) = solid.normal(p, 1e-3) {
                            assert!(n.dot(d) < 0.0);
                            assert!((solid.distance(p + n * 1e-3) - 1e-3).abs() < 1e-9);
                        }
                    }
                    None => assert!(t >= 6.0),
                }
            }
            assert!(hits > 100);
        }
    }
}
