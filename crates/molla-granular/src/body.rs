//! Rigid bodies driven by the loads the granular medium puts on them.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};

use crate::collider::{Collider, ColliderShape};

/// Handle to a body of a [`GranularWorld`](crate::GranularWorld).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BodyId(pub usize);

/// A rigid body coupled two ways with the medium.
///
/// The collider gives shape, pose, velocity and surface friction. Velocity
/// components on free axes follow gravity, the applied load and the medium;
/// the others keep the value set on the collider, so a body can be driven
/// along some axes and free along others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub collider: Collider,
    pub mass: f32,
    /// Principal moments of inertia in the body frame, kg m^2.
    pub inertia: [f32; 3],
    /// World axes whose linear velocity is integrated.
    pub free_linear: [bool; 3],
    /// World axes whose angular velocity is integrated.
    pub free_angular: [bool; 3],
    /// Force applied besides gravity and the medium, world frame, N.
    pub applied_force: [f32; 3],
    /// Torque applied besides the medium, world frame, N m.
    pub applied_torque: [f32; 3],
    /// The faces of the domain box hold the body on its free axes.
    pub confined: bool,
}

impl Body {
    /// Fully free body.
    pub fn new(collider: Collider, mass: f32, inertia: [f32; 3]) -> Self {
        Self {
            collider,
            mass,
            inertia,
            free_linear: [true; 3],
            free_angular: [true; 3],
            applied_force: [0.0; 3],
            applied_torque: [0.0; 3],
            confined: true,
        }
    }

    /// Body with the mass and inertia of a uniform solid of `density` filling `collider`.
    /// Half-spaces and grids have no analytic mass and are rejected.
    pub fn solid(collider: Collider, density: f32) -> Option<Self> {
        let (mass, inertia) = match collider.shape {
            ColliderShape::HalfSpace | ColliderShape::Grid { .. } => return None,
            ColliderShape::Sphere { radius } => {
                let m = density * 4.0 / 3.0 * std::f32::consts::PI * radius.powi(3);
                (m, [0.4 * m * radius * radius; 3])
            }
            ColliderShape::Box { half_extents: h } => {
                let m = density * 8.0 * h[0] * h[1] * h[2];
                let i = |a: f32, b: f32| m / 3.0 * (a * a + b * b);
                (m, [i(h[1], h[2]), i(h[0], h[2]), i(h[0], h[1])])
            }
            ColliderShape::Cylinder {
                radius,
                half_height,
            } => {
                let m = density * std::f32::consts::PI * radius * radius * 2.0 * half_height;
                let side = m / 12.0 * (3.0 * radius * radius + 4.0 * half_height * half_height);
                (m, [side, 0.5 * m * radius * radius, side])
            }
            ColliderShape::Capsule {
                radius,
                half_height,
            } => {
                let cyl = density * std::f32::consts::PI * radius * radius * 2.0 * half_height;
                let caps = density * 4.0 / 3.0 * std::f32::consts::PI * radius.powi(3);
                let m = cyl + caps;
                let axial = 0.5 * cyl * radius * radius + 0.4 * caps * radius * radius;
                let side = cyl / 12.0 * (3.0 * radius * radius + 4.0 * half_height * half_height)
                    + caps
                        * (0.4 * radius * radius
                            + half_height * half_height
                            + 0.75 * half_height * radius);
                (m, [side, axial, side])
            }
        };
        Some(Self::new(collider, mass, inertia))
    }

    pub fn with_free_axes(mut self, linear: [bool; 3], angular: [bool; 3]) -> Self {
        self.free_linear = linear;
        self.free_angular = angular;
        self
    }

    pub fn with_applied(mut self, force: [f32; 3], torque: [f32; 3]) -> Self {
        self.applied_force = force;
        self.applied_torque = torque;
        self
    }

    /// Lets the body leave the domain box, for one whose own ground lies elsewhere.
    pub fn unconfined(mut self) -> Self {
        self.confined = false;
        self
    }

    /// Inverse inertia tensor in the world frame.
    pub fn inverse_inertia_world(&self) -> Mat3 {
        let r = Mat3::from_quat(Quat::from_array(self.collider.rotation).normalize());
        let inv = Vec3::from(self.inertia).recip();
        r * Mat3::from_diagonal(inv) * r.transpose()
    }

    /// GPU record: the world integrates free axes every substep from the medium
    /// impulse, gravity and the applied load.
    pub(crate) fn gpu(&self) -> GpuBody {
        let mask = |free: bool| if free { 1.0 } else { 0.0 };
        let [fx, fy, fz] = self.free_linear.map(mask);
        let [ax, ay, az] = self.free_angular.map(mask);
        let f = self.applied_force;
        let t = self.applied_torque;
        GpuBody {
            inv_mass: [1.0 / self.mass, fx, fy, fz],
            inertia: [
                self.inertia[0],
                self.inertia[1],
                self.inertia[2],
                mask(!self.confined),
            ],
            free_angular: [ax, ay, az, 0.0],
            force: [f[0], f[1], f[2], 0.0],
            torque: [t[0], t[1], t[2], 0.0],
            seen_linear: [0.0; 4],
            seen_angular: [0.0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuBody {
    pub inv_mass: [f32; 4],
    pub inertia: [f32; 4],
    pub free_angular: [f32; 4],
    pub force: [f32; 4],
    pub torque: [f32; 4],
    pub seen_linear: [f32; 4],
    pub seen_angular: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_mass_and_inertia() {
        let s = Body::solid(
            Collider::new(ColliderShape::Sphere { radius: 0.1 }, [0.0; 3]),
            1000.0,
        )
        .unwrap();
        let m = 1000.0 * 4.0 / 3.0 * std::f32::consts::PI * 1e-3;
        assert!((s.mass - m).abs() < 1e-4 && (s.inertia[0] - 0.4 * m * 0.01).abs() < 1e-6);
        let b = Body::solid(
            Collider::new(
                ColliderShape::Box {
                    half_extents: [0.5, 0.1, 0.2],
                },
                [0.0; 3],
            ),
            10.0,
        )
        .unwrap();
        assert!((b.mass - 0.8).abs() < 1e-6);
        assert!((b.inertia[1] - 0.8 / 12.0 * (1.0 + 0.16)).abs() < 1e-6);
        assert!(Body::solid(Collider::new(ColliderShape::HalfSpace, [0.0; 3]), 1.0).is_none());
    }

    #[test]
    fn rotated_inertia_maps_to_world_axes() {
        let q = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let b = Body::new(
            Collider::new(ColliderShape::Sphere { radius: 0.1 }, [0.0; 3])
                .with_rotation(q.to_array()),
            1.0,
            [1.0, 2.0, 4.0],
        );
        let w = b.inverse_inertia_world() * Vec3::Y;
        assert!((w - Vec3::Y * 0.25).length() < 1e-5, "{w}");
    }
}
