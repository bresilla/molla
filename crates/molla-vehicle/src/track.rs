//! Reduced continuous-belt drive and anisotropic contact laws.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackMaterial {
    pub longitudinal_friction: f64,
    pub lateral_friction: f64,
    pub slip_damping: f64,
}

impl Default for TrackMaterial {
    fn default() -> Self {
        Self {
            longitudinal_friction: 0.85,
            lateral_friction: 0.65,
            slip_damping: 8000.0,
        }
    }
}

impl TrackMaterial {
    pub fn is_valid(self) -> bool {
        [
            self.longitudinal_friction,
            self.lateral_friction,
            self.slip_damping,
        ]
        .iter()
        .all(|x| x.is_finite() && *x >= 0.0)
    }

    /// Tangential contact force from the sticking force `desired` and the belt
    /// slip velocity `slip`: `desired` while it lies inside the load-scaled
    /// friction ellipse, otherwise the point of the ellipse along `slip`.
    pub fn limit(
        self,
        desired: [f64; 2],
        slip: [f64; 2],
        normal_load: f64,
        ground_friction: f64,
    ) -> [f64; 2] {
        if !self.is_valid()
            || !normal_load.is_finite()
            || normal_load <= 0.0
            || !ground_friction.is_finite()
            || ground_friction <= 0.0
            || desired.iter().chain(&slip).any(|v| !v.is_finite())
        {
            return [0.0; 2];
        }
        let caps = [self.longitudinal_friction, self.lateral_friction]
            .map(|mu| mu.min(ground_friction) * normal_load);
        let norm = |v: [f64; 2]| {
            let v = [0, 1].map(|i| if caps[i] > 0.0 { v[i] } else { 0.0 });
            let n = (v[0] / caps[0].max(f64::MIN_POSITIVE))
                .hypot(v[1] / caps[1].max(f64::MIN_POSITIVE));
            (v, n)
        };
        let (force, scale) = norm(desired);
        if scale <= 1.0 {
            return force;
        }
        let (slide, scale) = match norm(slip) {
            (v, n) if n > 0.0 => (v, n),
            _ => (force, scale),
        };
        slide.map(|v| v / scale)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackMotor {
    pub max_torque: f64,
    pub max_power: f64,
    pub speed_gain: f64,
}

impl Default for TrackMotor {
    fn default() -> Self {
        Self {
            max_torque: 300.0,
            max_power: 5000.0,
            speed_gain: 120.0,
        }
    }
}

impl TrackMotor {
    pub fn is_valid(self) -> bool {
        [self.max_torque, self.max_power, self.speed_gain]
            .iter()
            .all(|x| x.is_finite() && *x >= 0.0)
    }

    pub fn torque(self, target_omega: f64, omega: f64) -> f64 {
        if !self.is_valid() || !target_omega.is_finite() || !omega.is_finite() {
            return 0.0;
        }
        let cap = self
            .max_torque
            .min(self.max_power / omega.abs().max(1.0e-12));
        ((target_omega - omega) * self.speed_gain).clamp(-cap, cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_slip_respects_ellipse_and_zero_load() {
        let material = TrackMaterial::default();
        let [x, y] = material.limit([5000.0, -2000.0], [5.0, -2.0], 100.0, 1.0);
        assert!(((x / 85.0).powi(2) + (y / 65.0).powi(2) - 1.0).abs() < 1e-12);
        assert_eq!(material.limit([20.0, 10.0], [1.0; 2], 0.0, 1.0), [0.0; 2]);
        assert_eq!(material.limit([20.0, 10.0], [1.0; 2], 100.0, 0.0), [0.0; 2]);
        assert_eq!(
            material.limit([f64::NAN, 0.0], [1.0; 2], 100.0, 1.0),
            [0.0; 2]
        );
        assert_eq!(
            material.limit([1.0, 0.0], [f64::NAN, 0.0], 100.0, 1.0),
            [0.0; 2]
        );
    }

    #[test]
    fn sticking_keeps_the_desired_force_and_sliding_follows_the_slip() {
        let material = TrackMaterial::default();
        assert_eq!(
            material.limit([40.0, -30.0], [0.1, 0.7], 100.0, 1.0),
            [40.0, -30.0]
        );
        let slip = [0.3, -0.4];
        let [x, y] = material.limit([200.0, -9000.0], slip, 100.0, 1.0);
        assert!(((x / 85.0).powi(2) + (y / 65.0).powi(2) - 1.0).abs() < 1e-12);
        assert!((x * slip[1] - y * slip[0]).abs() < 1e-9 && x * slip[0] > 0.0);
        let [x, y] = material.limit([200.0, -9000.0], [0.0; 2], 100.0, 1.0);
        assert!(((x / 85.0).powi(2) + (y / 65.0).powi(2) - 1.0).abs() < 1e-12);
        assert!((x * -9000.0 - y * 200.0).abs() < 1e-9);
    }

    #[test]
    fn drive_and_brake_respect_torque_and_power() {
        let motor = TrackMotor::default();
        for omega in [-100.0, -2.0, 0.0, 2.0, 100.0] {
            for target in [-1000.0, 0.0, 1000.0] {
                let torque = motor.torque(target, omega);
                assert!(torque.abs() <= motor.max_torque);
                assert!((torque * omega).abs() <= motor.max_power + 1e-9);
                assert!(torque * (target - omega) >= 0.0);
            }
        }
    }
}
