//! Analytic signed-distance colliders acting on the grid.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};

use crate::sdf::{SdfGrid, SdfId};

/// Collider geometry in its local frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColliderShape {
    /// Solid half-space `y < 0`.
    HalfSpace,
    Sphere {
        radius: f32,
    },
    Box {
        half_extents: [f32; 3],
    },
    /// Capsule along local Y.
    Capsule {
        radius: f32,
        half_height: f32,
    },
    /// Cylinder along local Y.
    Cylinder {
        radius: f32,
        half_height: f32,
    },
    /// Sampled signed-distance grid registered with
    /// [`GranularWorld::add_sdf`](crate::GranularWorld::add_sdf).
    Grid {
        sdf: SdfId,
    },
}

/// A rigid collider moving with a prescribed twist during a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Collider {
    pub shape: ColliderShape,
    pub position: [f32; 3],
    /// Orientation quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    pub linear_velocity: [f32; 3],
    /// Angular velocity in world axes, rad/s.
    pub angular_velocity: [f32; 3],
    /// Coulomb friction coefficient against the medium.
    pub friction: f32,
    /// Keeps the sand on both faces apart although the body is thinner than a cell. Boxes only.
    pub thin: bool,
    /// Stops grains that sink into the body before they come out at its far side, which the grid's
    /// contact alone lets happen near edges and in thin walls. For tools pushed through the sand.
    pub tight: bool,
}

/// Force and torque the medium exerted on a collider, averaged over the last step.
/// Torque is taken about the collider centre as it moves through the step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wrench {
    pub force: [f32; 3],
    pub torque: [f32; 3],
}

impl Collider {
    pub fn new(shape: ColliderShape, position: [f32; 3]) -> Self {
        Self {
            shape,
            position,
            rotation: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            friction: 0.5,
            thin: false,
            tight: false,
        }
    }

    pub fn with_rotation(mut self, rotation: [f32; 4]) -> Self {
        self.rotation = rotation;
        self
    }

    pub fn with_velocity(mut self, linear: [f32; 3], angular: [f32; 3]) -> Self {
        self.linear_velocity = linear;
        self.angular_velocity = angular;
        self
    }

    /// Mark a box as a thin blade.
    pub fn with_thin(mut self, thin: bool) -> Self {
        self.thin = thin;
        self
    }

    /// Let no grain through the body, also beside its edges.
    pub fn with_tight(mut self, tight: bool) -> Self {
        self.tight = tight;
        self
    }

    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }

    /// Signed distance and outward unit normal at world point `x`. A
    /// [`ColliderShape::Grid`] needs its grid: use [`Collider::distance_in`].
    pub fn distance(&self, x: Vec3) -> (f32, Vec3) {
        self.distance_in(&[], x)
    }

    /// Signed distance and outward normal at `x`, with `grids` indexed by [`SdfId`].
    /// A grid shape whose grid is missing reports no contact.
    pub fn distance_in(&self, grids: &[SdfGrid], x: Vec3) -> (f32, Vec3) {
        let q = Quat::from_array(self.rotation).normalize();
        let (d, n) = self.local_in(grids, q.inverse() * (x - Vec3::from(self.position)));
        (d, q * n)
    }

    fn local_in(&self, grids: &[SdfGrid], p: Vec3) -> (f32, Vec3) {
        match self.shape {
            ColliderShape::Grid { sdf } => grids
                .get(sdf.0 as usize)
                .map_or((f32::INFINITY, Vec3::Y), |g| g.distance(p)),
            shape => local_distance(shape, p),
        }
    }

    /// The collider after moving with its twist for `time`.
    pub(crate) fn advanced(&self, time: f32) -> Collider {
        let spin = Quat::from_scaled_axis(Vec3::from(self.angular_velocity) * time);
        Collider {
            position: (Vec3::from(self.position) + Vec3::from(self.linear_velocity) * time)
                .to_array(),
            rotation: (spin * Quat::from_array(self.rotation)).to_array(),
            ..*self
        }
    }

    /// State of a grain that moved from `start` to `end` while body `index` moved from `self` to
    /// `after`, or `None` when it ends outside. It belongs to the face its start lay beyond, so
    /// that one near an edge does not count as come in by the edge.
    pub(crate) fn sink(
        &self,
        after: &Collider,
        grids: &[SdfGrid],
        index: usize,
        old: Option<Sunk>,
        start: Vec3,
        end: Vec3,
    ) -> Option<Sunk> {
        let local = |c: &Collider, x: Vec3| {
            Quat::from_array(c.rotation).normalize().inverse() * (x - Vec3::from(c.position))
        };
        let (a, b) = (local(self, start), local(after, end));
        let (d, n) = self.local_in(grids, b);
        if d >= 0.0 {
            return None;
        }
        let (normal, depth) = match (old, self.flat_face(a)) {
            (Some(s), _) => (s.normal, s.depth - (b - a).dot(s.normal)),
            (None, Some((axis, half))) => {
                let mut n = Vec3::ZERO;
                n[axis] = if a[axis] >= 0.0 { 1.0 } else { -1.0 };
                (n, half - b.dot(n))
            }
            (None, None) => (n, -d),
        };
        (depth > 0.0).then_some(Sunk {
            body: index,
            normal: if old.is_some() {
                normal
            } else {
                stored(normal)
            },
            depth,
        })
    }

    /// How deep grains may sink into the body, m, or 0 when it isn't tight. Never past the middle
    /// of a flat one.
    pub(crate) fn sink_limit(&self, deepest: &[f32], cell: f32) -> f32 {
        if !self.tight {
            return 0.0;
        }
        let thickness = self.shape.thickness(deepest).unwrap_or(f32::MAX);
        (SINK_CELLS * cell).min(0.5 * thickness)
    }

    /// Velocity of a grain at `x` in the body, its speed deeper into it taken down the more the
    /// nearer it is to `limit`, and what that adds to the velocity gradient `c` around it.
    pub(crate) fn slow(&self, s: &Sunk, limit: f32, x: Vec3, v: Vec3, c: Mat3) -> (Vec3, Mat3) {
        let n = Quat::from_array(self.rotation).normalize() * s.normal;
        let deeper = (self.velocity_at(x) - v).dot(n);
        if deeper <= 0.0 {
            return (v, Mat3::ZERO);
        }
        let share = (s.depth / limit).min(1.0);
        let along = -share * n.dot(c * n);
        let gradient = Mat3::from_cols(n * n.x, n * n.y, n * n.z) * along;
        (v + n * deeper * share, gradient)
    }

    /// What makes the recorded volume of a grain at `x` in the body follow the space there is: `full`
    /// is the share of it that the grains around would take by their record. While they are too many
    /// the grain is pressed together across its face, at the pace at which the body moves by a cell.
    /// Without it a layer in the body grows without a pressure that keeps more soil out. It sets in
    /// over the first tenth of `limit`, so that a grain that crosses the face gets no kick.
    pub(crate) fn settle(&self, s: &Sunk, limit: f32, full: f32, x: Vec3, cell: f32) -> Mat3 {
        let n = Quat::from_array(self.rotation).normalize() * s.normal;
        let rate = self.velocity_at(x).length() / cell
            * full.max(1.0).ln()
            * (10.0 * s.depth / limit).min(1.0);
        -rate * Mat3::from_cols(n * n.x, n * n.y, n * n.z)
    }

    /// Axis and half thickness of the pair of flat faces that the local point `p` lies furthest
    /// beyond, or `None` for shapes without one there.
    fn flat_face(&self, p: Vec3) -> Option<(usize, f32)> {
        match self.shape {
            ColliderShape::Box { half_extents } => {
                let h = Vec3::from(half_extents);
                let q = p.abs() - h;
                let axis = (0..3).max_by(|&a, &b| q[a].total_cmp(&q[b]))?;
                Some((axis, h[axis]))
            }
            ColliderShape::Cylinder {
                radius,
                half_height,
            } => (p.y.abs() - half_height >= p.x.hypot(p.z) - radius).then_some((1, half_height)),
            _ => None,
        }
    }

    /// World-axis box around the collider; `None` for shapes without an extent
    /// and for a [`ColliderShape::Grid`] whose grid is missing from `grids`.
    pub fn bounds(&self, grids: &[SdfGrid]) -> Option<(Vec3, Vec3)> {
        let (centre, half) = match self.shape {
            ColliderShape::HalfSpace => return None,
            ColliderShape::Sphere { radius } => (Vec3::ZERO, Vec3::splat(radius)),
            ColliderShape::Box { half_extents } => (Vec3::ZERO, Vec3::from(half_extents)),
            ColliderShape::Capsule {
                radius,
                half_height,
            } => (Vec3::ZERO, Vec3::new(radius, half_height + radius, radius)),
            ColliderShape::Cylinder {
                radius,
                half_height,
            } => (Vec3::ZERO, Vec3::new(radius, half_height, radius)),
            ColliderShape::Grid { sdf } => {
                let g = grids.get(sdf.0 as usize)?;
                let n = Vec3::from(g.dims.map(|d| (d - 1) as f32));
                let half = 0.5 * g.cell * n;
                (Vec3::from(g.origin) + half, half)
            }
        };
        let turn = Mat3::from_quat(Quat::from_array(self.rotation).normalize());
        let reach =
            turn.x_axis.abs() * half.x + turn.y_axis.abs() * half.y + turn.z_axis.abs() * half.z;
        let middle = Vec3::from(self.position) + turn * centre;
        Some((middle - reach, middle + reach))
    }

    /// Rigid velocity of the collider surface at world point `x`.
    pub fn velocity_at(&self, x: Vec3) -> Vec3 {
        Vec3::from(self.linear_velocity)
            + Vec3::from(self.angular_velocity).cross(x - Vec3::from(self.position))
    }

    /// Record for the card; `sink` is the depth from [`Collider::sink_limit`].
    pub(crate) fn gpu(&self, sink: f32) -> GpuCollider {
        let (kind, dims) = match self.shape {
            ColliderShape::HalfSpace => (0.0, [0.0; 3]),
            ColliderShape::Sphere { radius } => (1.0, [radius, 0.0, 0.0]),
            ColliderShape::Box { half_extents } => (2.0, half_extents),
            ColliderShape::Capsule {
                radius,
                half_height,
            } => (3.0, [radius, half_height, 0.0]),
            ColliderShape::Cylinder {
                radius,
                half_height,
            } => (4.0, [radius, half_height, 0.0]),
            ColliderShape::Grid { sdf } => (5.0, [sdf.0 as f32, 0.0, 0.0]),
        };
        let q = Quat::from_array(self.rotation).normalize();
        GpuCollider {
            position_kind: [self.position[0], self.position[1], self.position[2], kind],
            rotation: q.to_array(),
            linear_friction: [
                self.linear_velocity[0],
                self.linear_velocity[1],
                self.linear_velocity[2],
                self.friction,
            ],
            angular: [
                self.angular_velocity[0],
                self.angular_velocity[1],
                self.angular_velocity[2],
                0.0,
            ],
            dims: [dims[0], dims[1], dims[2], sink],
        }
    }
}

fn local_distance(shape: ColliderShape, p: Vec3) -> (f32, Vec3) {
    match shape {
        ColliderShape::HalfSpace => (p.y, Vec3::Y),
        ColliderShape::Grid { .. } => (f32::INFINITY, Vec3::Y),
        ColliderShape::Sphere { radius } => {
            let l = p.length();
            let n = if l > 1e-12 { p / l } else { Vec3::Y };
            (l - radius, n)
        }
        ColliderShape::Box { half_extents } => {
            let h = Vec3::from(half_extents);
            let q = p.abs() - h;
            let outside = q.max(Vec3::ZERO);
            let ol = outside.length();
            if ol > 0.0 {
                (ol, (outside * p.signum()) / ol)
            } else {
                let axis = if q.x >= q.y && q.x >= q.z {
                    Vec3::X * p.x.signum()
                } else if q.y >= q.z {
                    Vec3::Y * p.y.signum()
                } else {
                    Vec3::Z * p.z.signum()
                };
                (q.max_element(), axis)
            }
        }
        ColliderShape::Capsule {
            radius,
            half_height,
        } => {
            let axis = Vec3::new(0.0, p.y.clamp(-half_height, half_height), 0.0);
            let d = p - axis;
            let l = d.length();
            let n = if l > 1e-12 { d / l } else { Vec3::X };
            (l - radius, n)
        }
        ColliderShape::Cylinder {
            radius,
            half_height,
        } => {
            let rl = (p.x * p.x + p.z * p.z).sqrt();
            let radial = if rl > 1e-12 {
                Vec3::new(p.x / rl, 0.0, p.z / rl)
            } else {
                Vec3::X
            };
            let dr = rl - radius;
            let dy = p.y.abs() - half_height;
            let axial = Vec3::Y * p.y.signum();
            if dr > 0.0 && dy > 0.0 {
                let l = (dr * dr + dy * dy).sqrt();
                (l, (radial * dr + axial * dy) / l)
            } else if dr > dy {
                (dr, radial)
            } else {
                (dy, axial)
            }
        }
    }
}

/// Depth in grid cells that grains may sink into a tight body. Deeper ones would press only on grid
/// nodes that the body holds, so that nothing could bring them out again.
const SINK_CELLS: f32 = 0.5;

/// The unit vector `n` as the card keeps it, by its place on the octahedron in 255 steps a side.
fn stored(n: Vec3) -> Vec3 {
    let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
    let fold = |x: f32, y: f32| ((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y));
    let n = n / n.abs().element_sum();
    let (x, y) = if n.z >= 0.0 {
        (n.x, n.y)
    } else {
        fold(n.x, n.y)
    };
    let (x, y) = ((x * 127.0).round() / 127.0, (y * 127.0).round() / 127.0);
    let z = 1.0 - x.abs() - y.abs();
    let (x, y) = if z >= 0.0 { (x, y) } else { fold(x, y) };
    Vec3::new(x, y, z).normalize()
}

/// A grain inside a tight body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sunk {
    pub body: usize,
    /// Outward normal, in the body's frame, of the face it came in by.
    pub normal: Vec3,
    /// How far it is below that face, m.
    pub depth: f32,
}

/// Thinnest solid, in grid cells, that keeps grains on one side of it.
pub const HOLDING_CELLS: f32 = 4.0;

/// A collider or body thinner than [`HOLDING_CELLS`] grid cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinCollider {
    /// Position in the collider list, or in the body list when `body` is set.
    pub index: usize,
    pub body: bool,
    /// Thickness in grid cells: the smallest side of a box, the diameter of a round shape,
    /// or twice the depth of the deepest sample of an SDF grid.
    pub cells: f32,
}

impl ColliderShape {
    /// Thickness in metres, given the deepest sample of each SDF grid; `None` for a
    /// half-space.
    pub(crate) fn thickness(&self, sdf_deepest: &[f32]) -> Option<f32> {
        match *self {
            Self::HalfSpace => None,
            Self::Sphere { radius } | Self::Capsule { radius, .. } => Some(2.0 * radius),
            Self::Box { half_extents: h } => Some(2.0 * h[0].min(h[1]).min(h[2])),
            Self::Cylinder {
                radius,
                half_height,
            } => Some(2.0 * radius.min(half_height)),
            Self::Grid { sdf } => sdf_deepest.get(sdf.0 as usize).map(|d| -2.0 * d.min(0.0)),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuCollider {
    pub position_kind: [f32; 4],
    pub rotation: [f32; 4],
    pub linear_friction: [f32; 4],
    pub angular: [f32; 4],
    pub dims: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_hold_a_turned_box() {
        let half_extents = [0.2, 0.1, 0.3];
        let turn = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let c = Collider::new(ColliderShape::Box { half_extents }, [1.0, 2.0, 3.0])
            .with_rotation(turn.to_array());
        let (lo, hi) = c.bounds(&[]).unwrap();
        assert!((lo - Vec3::new(0.9, 1.8, 2.7)).length() < 1e-5, "{lo}");
        assert!((hi - Vec3::new(1.1, 2.2, 3.3)).length() < 1e-5, "{hi}");
        let plane = Collider::new(ColliderShape::HalfSpace, [0.0; 3]);
        assert!(plane.bounds(&[]).is_none());
    }

    #[test]
    fn sphere_and_box_distances() {
        let s = Collider::new(ColliderShape::Sphere { radius: 0.5 }, [1.0, 0.0, 0.0]);
        let (d, n) = s.distance(Vec3::new(1.0, 1.0, 0.0));
        assert!((d - 0.5).abs() < 1e-6 && (n - Vec3::Y).length() < 1e-6);
        let b = Collider::new(
            ColliderShape::Box {
                half_extents: [1.0, 0.5, 0.25],
            },
            [0.0; 3],
        );
        assert!((b.distance(Vec3::new(0.0, 0.0, 0.0)).0 + 0.25).abs() < 1e-6);
        let (d, n) = b.distance(Vec3::new(2.0, 0.0, 0.0));
        assert!((d - 1.0).abs() < 1e-6 && (n - Vec3::X).length() < 1e-6);
    }

    #[test]
    fn rotated_cylinder_axis_follows_rotation() {
        let q = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let c = Collider::new(
            ColliderShape::Cylinder {
                radius: 0.3,
                half_height: 0.1,
            },
            [0.0; 3],
        )
        .with_rotation(q.to_array());
        let (d, n) = c.distance(Vec3::new(0.0, -0.5, 0.0));
        assert!((d - 0.2).abs() < 1e-5, "{d}");
        assert!((n + Vec3::Y).length() < 1e-5);
        let (d, n) = c.distance(Vec3::new(0.0, 0.0, 0.4));
        assert!((d - 0.3).abs() < 1e-5 && (n - Vec3::Z).length() < 1e-5);
    }

    #[test]
    fn thickness_is_the_thinnest_dimension() {
        let deepest = [-0.009, 0.2];
        let t = |shape: ColliderShape| shape.thickness(&deepest);
        assert_eq!(t(ColliderShape::HalfSpace), None);
        assert_eq!(t(ColliderShape::Sphere { radius: 0.03 }), Some(0.06));
        let plate = ColliderShape::Box {
            half_extents: [0.5, 0.015, 0.2],
        };
        assert_eq!(t(plate), Some(0.03));
        let disc = ColliderShape::Cylinder {
            radius: 0.2,
            half_height: 0.01,
        };
        assert_eq!(t(disc), Some(0.02));
        let rod = ColliderShape::Capsule {
            radius: 0.01,
            half_height: 0.5,
        };
        assert_eq!(t(rod), Some(0.02));
        assert_eq!(t(ColliderShape::Grid { sdf: SdfId(0) }), Some(0.018));
        assert_eq!(t(ColliderShape::Grid { sdf: SdfId(1) }), Some(0.0));
        assert_eq!(t(ColliderShape::Grid { sdf: SdfId(2) }), None);
    }

    #[test]
    fn a_grain_near_an_edge_belongs_to_the_face_it_came_in_by() {
        let half_extents = [0.02, 0.1, 0.1];
        let moving = [1.0, 0.0, 0.0];
        let c = Collider::new(ColliderShape::Box { half_extents }, [0.0; 3])
            .with_velocity(moving, [0.0; 3])
            .with_tight(true);
        let after = c.advanced(0.005);
        let x = Vec3::new(0.021, -0.099, 0.0);
        let first = c.sink(&after, &[], 2, None, x, x).unwrap();
        assert!(first.body == 2 && first.normal == Vec3::X);
        assert!((first.depth - 0.004).abs() < 1e-6, "{first:?}");
        let on = after.sink(&after.advanced(0.005), &[], 2, Some(first), x, x);
        let on = on.unwrap();
        assert!(
            (on.depth - 0.009).abs() < 1e-6 && on.normal == Vec3::X,
            "{on:?}"
        );
        let below = Vec3::new(0.021, -0.101, 0.0);
        assert_eq!(c.sink(&after, &[], 2, Some(first), x, below), None);
    }

    #[test]
    fn a_sinking_grain_slows_to_the_body_and_may_always_leave() {
        let half_extents = [0.02, 0.1, 0.1];
        let c = Collider::new(ColliderShape::Box { half_extents }, [0.0; 3])
            .with_velocity([1.0, 0.0, 0.0], [0.0; 3])
            .with_tight(true);
        let limit = c.sink_limit(&[], 0.018);
        assert_eq!(limit, 0.009);
        assert_eq!(c.sink_limit(&[], 0.05), 0.02);
        assert_eq!(c.with_tight(false).sink_limit(&[], 0.05), 0.0);
        let at = |share: f32, v: Vec3| {
            let s = Sunk {
                body: 0,
                normal: Vec3::X,
                depth: share * limit,
            };
            c.slow(&s, limit, Vec3::ZERO, v, Mat3::ZERO).0
        };
        let still = Vec3::new(0.0, 0.3, 0.0);
        for (share, along) in [(0.0, 0.0), (0.25, 0.25), (1.0, 1.0), (1.5, 1.0)] {
            assert!((at(share, still) - Vec3::new(along, 0.3, 0.0)).length() < 1e-6);
        }
        let s = Sunk {
            body: 0,
            normal: Vec3::X,
            depth: 0.5 * limit,
        };
        let c0 = Mat3::from_diagonal(Vec3::new(-8.0, 3.0, 0.0));
        let (_, more) = c.slow(&s, limit, Vec3::ZERO, still, c0);
        assert_eq!(more, Mat3::from_diagonal(Vec3::new(4.0, 0.0, 0.0)));
        let out = Vec3::new(1.4, 0.3, 0.0);
        assert_eq!(at(1.0, out), out);
    }

    #[test]
    fn a_stored_normal_keeps_the_axes_and_turns_by_less_than_a_degree() {
        for a in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!(stored(a) == a && stored(-a) == -a);
        }
        for i in 0..200 {
            let (u, v) = (i as f32 * 0.37, i as f32 * 1.13);
            let n = Vec3::new(u.sin() * v.cos(), u.sin() * v.sin(), u.cos());
            assert!(stored(n).dot(n) > 1f32.to_radians().cos(), "{n}");
        }
    }

    #[test]
    fn only_a_crowded_grain_in_a_moving_body_is_pressed_together() {
        let half_extents = [0.02, 0.1, 0.1];
        let wall = Collider::new(ColliderShape::Box { half_extents }, [0.0; 3]);
        let blade = wall.with_velocity([2.0, 0.0, 0.0], [0.0; 3]);
        let s = Sunk {
            body: 0,
            normal: Vec3::X,
            depth: 0.004,
        };
        let full = 1f32.exp();
        let rate = blade.settle(&s, 0.01, full, Vec3::ZERO, 0.02);
        assert!((rate.x_axis.x + 100.0).abs() < 1e-3, "{rate}");
        assert!(rate.y_axis == Vec3::ZERO && rate.z_axis == Vec3::ZERO);
        let shallow = Sunk { depth: 5e-4, ..s };
        let rate = blade.settle(&shallow, 0.01, full, Vec3::ZERO, 0.02);
        assert!((rate.x_axis.x + 50.0).abs() < 1e-3, "{rate}");
        assert_eq!(blade.settle(&s, 0.01, 0.7, Vec3::ZERO, 0.02).x_axis.x, 0.0);
        assert_eq!(wall.settle(&s, 0.01, full, Vec3::ZERO, 0.02).x_axis.x, 0.0);
    }

    #[test]
    fn spinning_collider_surface_velocity() {
        let c = Collider::new(ColliderShape::Sphere { radius: 1.0 }, [0.0; 3])
            .with_velocity([1.0, 0.0, 0.0], [0.0, 0.0, 2.0]);
        let v = c.velocity_at(Vec3::new(0.0, -1.0, 0.0));
        assert!((v - Vec3::new(3.0, 0.0, 0.0)).length() < 1e-6);
    }
}
