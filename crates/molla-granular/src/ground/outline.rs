//! Points along the surface of a body and along its way.

use glam::{Quat, Vec3};

use crate::collider::{Collider, ColliderShape};
use crate::sdf::SdfGrid;

/// Largest box, in points of a lattice about a cell apart, that is searched for a surface.
const LIMIT: i64 = 1 << 23;

/// Points along the surface of a shape, in its own frame.
#[derive(Clone, Debug)]
pub struct Outline {
    pub shape: ColliderShape,
    points: Vec<Vec3>,
    /// Distance of the farthest point from the origin of the shape.
    reach: f32,
}

/// Where the surface of a body is and will be. No part of it is ever farther than one and a half
/// cells from one of the points; no points mean that the box of the body has to do.
#[derive(Clone, Debug, Default)]
pub struct Sweep {
    pub points: Vec<Vec3>,
    /// The first so many are where it is now.
    pub now: usize,
}

impl Outline {
    /// No part of the surface is farther than `cell` from a point. A shape without an extent
    /// has none, and one so large that its box has to do gets no points.
    pub fn new(shape: ColliderShape, grids: &[SdfGrid], cell: f32) -> Option<Self> {
        let still = Collider::new(shape, [0.0; 3]);
        let (low, high) = still.bounds(grids)?;
        // half the diagonal of the lattice is a cell
        let gap = 2.0 * cell / 3.0f32.sqrt();
        let [low, high] = [low, high].map(|v| (v / gap).round().as_ivec3());
        // a sampled distance may grow faster than the way along a diagonal
        let near = match shape {
            ColliderShape::Grid { .. } => 3.0f32.sqrt() * cell,
            _ => cell,
        };
        let mut points = Vec::new();
        if (high - low + 1).as_i64vec3().element_product() <= LIMIT {
            for z in low.z..=high.z {
                for y in low.y..=high.y {
                    for x in low.x..=high.x {
                        let p = gap * Vec3::new(x as f32, y as f32, z as f32);
                        if still.distance_in(grids, p).0.abs() <= near {
                            points.push(p);
                        }
                    }
                }
            }
        }
        let reach = points.iter().map(|p| p.length()).fold(0.0, f32::max);
        Some(Self {
            shape,
            points,
            reach,
        })
    }

    /// The points of `body` now and over the next `time` seconds, moved and turned in steps in
    /// which none goes farther than `cell`.
    pub fn sweep(&self, body: &Collider, cell: f32, time: f32) -> Sweep {
        let [v, w] = [body.linear_velocity, body.angular_velocity].map(Vec3::from);
        let way = (v.length() + w.length() * self.reach) * time;
        let steps = (way / cell).ceil() as usize;
        let start = Quat::from_array(body.rotation).normalize();
        let mut points = Vec::with_capacity(self.points.len() * (steps + 1));
        for i in 0..=steps {
            let t = time * i as f32 / steps.max(1) as f32;
            let turn = Quat::from_scaled_axis(w * t) * start;
            let at = Vec3::from(body.position) + v * t;
            points.extend(self.points.iter().map(|p| at + turn * *p));
        }
        Sweep {
            points,
            now: self.points.len(),
        }
    }
}
