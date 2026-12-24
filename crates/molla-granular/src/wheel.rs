//! A rigid wheel driven through the medium at a set forward speed and slip,
//! free to sink under a vertical load: the forced-slip terramechanics rig.
//!
//! The axle lies along world +z and the wheel travels along +x, so a forward
//! roll spins about -z. Slip is `1 - v / (r w)` when driving and
//! `r w / v - 1` when braking, matching [`crate::terramechanics`].

use crate::body::Body;
use crate::collider::{Collider, ColliderShape, Wrench};

/// Forced-slip wheel settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivenWheel {
    pub radius: f32,
    /// Contact width along the axle, m.
    pub width: f32,
    /// Vertical load carried by the wheel, N; also sets its vertical inertia.
    pub load: f32,
    /// Forward speed of the axle, m/s.
    pub forward_speed: f32,
    pub slip: f32,
    /// Coulomb friction of the rim against the medium.
    pub friction: f32,
}

/// Loads on a driven wheel, in the travel frame of [`DrivenWheel`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelReport {
    /// Force of the medium on the wheel, world frame, N.
    pub force: [f32; 3],
    /// Torque of the medium about the axle centre, world frame, N m.
    pub torque: [f32; 3],
    /// Medium force along the travel direction, N.
    pub drawbar_pull: f32,
    /// Torque the drive supplies to hold the spin, N m.
    pub driving_torque: f32,
    /// Vertical force the medium carries, N.
    pub normal_load: f32,
    /// Depth of the rim bottom below the undisturbed surface, m.
    pub sinkage: f32,
    pub slip: f32,
    /// Axle speed along the travel direction, m/s.
    pub forward_speed: f32,
    /// Rim speed `r w`, m/s.
    pub surface_speed: f32,
}

impl DrivenWheel {
    /// Spin rate `w` giving the set slip at the set forward speed, rad/s.
    pub fn angular_speed(&self) -> f32 {
        let v = self.forward_speed;
        if self.slip >= 0.0 {
            v / (self.radius * (1.0 - self.slip).max(1e-6))
        } else {
            v * (1.0 + self.slip) / self.radius
        }
    }

    /// Body of the wheel with its rim bottom at `bottom`, driven along x and in
    /// spin, free to move vertically.
    pub fn body(&self, bottom: [f32; 3], gravity: f32) -> Body {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let collider = Collider::new(
            ColliderShape::Cylinder {
                radius: self.radius,
                half_height: 0.5 * self.width,
            },
            [bottom[0], bottom[1] + self.radius, bottom[2]],
        )
        .with_rotation([half, 0.0, 0.0, half])
        .with_velocity(
            [self.forward_speed, 0.0, 0.0],
            [0.0, 0.0, -self.angular_speed()],
        )
        .with_friction(self.friction);
        let mass = self.load / gravity.abs().max(1e-6);
        let inertia = 0.5 * mass * self.radius * self.radius;
        Body::new(collider, mass, [inertia; 3]).with_free_axes([false, true, false], [false; 3])
    }

    /// Report for `body` under the step-averaged medium `load`, with the
    /// undisturbed surface at height `surface`.
    pub fn report(&self, body: &Body, load: &Wrench, surface: f32) -> WheelReport {
        let c = &body.collider;
        let spin = -c.angular_velocity[2];
        WheelReport {
            force: load.force,
            torque: load.torque,
            drawbar_pull: load.force[0],
            driving_torque: load.torque[2],
            normal_load: load.force[1],
            sinkage: surface - (c.position[1] - self.radius),
            slip: slip(c.linear_velocity[0], spin * self.radius),
            forward_speed: c.linear_velocity[0],
            surface_speed: spin * self.radius,
        }
    }
}

/// Slip from axle speed `v` and rim speed `r w`: `1 - v / (r w)` driving,
/// `r w / v - 1` braking, zero at rest.
pub fn slip(forward_speed: f32, surface_speed: f32) -> f32 {
    let (v, u) = (forward_speed, surface_speed);
    if v.abs() < 1e-9 && u.abs() < 1e-9 {
        0.0
    } else if u.abs() >= v.abs() {
        1.0 - v / u
    } else {
        u / v - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn wheel(slip: f32) -> DrivenWheel {
        DrivenWheel {
            radius: 0.1,
            width: 0.05,
            load: 20.0,
            forward_speed: 0.2,
            slip,
            friction: 0.6,
        }
    }

    #[test]
    fn spin_reproduces_the_slip() {
        for s in [-0.4, -0.1, 0.0, 0.2, 0.6] {
            let w = wheel(s);
            let b = w.body([0.0, 0.1, 0.0], -9.81);
            let r = w.report(&b, &Wrench::default(), 0.1);
            assert!((r.slip - s).abs() < 1e-5, "{s} -> {r:?}");
            assert!((r.forward_speed - 0.2).abs() < 1e-7 && r.sinkage.abs() < 1e-7);
        }
    }

    #[test]
    fn rim_bottom_moves_backwards_when_driving() {
        let w = wheel(0.5);
        let c = w.body([0.0, 0.0, 0.0], -9.81).collider;
        let contact = Vec3::new(0.0, 0.0, 0.0);
        let v = c.velocity_at(contact);
        let expected = w.forward_speed - w.radius * w.angular_speed();
        assert!((v.x - expected).abs() < 1e-6, "contact moves at {v}");
        let (d, _) = c.distance(Vec3::new(0.0, 0.0, 0.5 * w.width - 1e-3));
        assert!(d.abs() < 1e-5, "rim bottom off the surface by {d}");
    }

    #[test]
    fn report_reads_pull_torque_and_load() {
        let w = wheel(0.3);
        let b = w.body([0.0, 0.08, 0.0], -9.81);
        let load = Wrench {
            force: [3.0, 20.0, 0.0],
            torque: [0.0, 0.0, 1.5],
        };
        let r = w.report(&b, &load, 0.1);
        assert_eq!(
            (r.drawbar_pull, r.normal_load, r.driving_torque),
            (3.0, 20.0, 1.5)
        );
        assert!((r.sinkage - 0.02).abs() < 1e-6);
        assert!((b.mass - 20.0 / 9.81).abs() < 1e-6);
    }
}
