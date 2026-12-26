//! State of a two-wheeled balancer worked out from its own sensors.
//!
//! A Kalman filter over lean, lean rate, travel, speed and the offsets of the gyro and the
//! accelerometer. Its inputs are the sensor readings and the motor torque it asked for.

/// One set of sensor readings of the balancer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Readings {
    /// Forward lean rate from the gyro (rad/s).
    pub gyro: f64,
    /// Specific force along the forward axis of the body (m/s^2).
    pub accel: f64,
    /// Forward turning angles of the left and right wheel relative to the body (rad).
    pub wheels: [f64; 2],
}

/// Standard deviations per sample that the filter expects.
#[derive(Clone, Copy, Debug)]
pub struct Trust {
    pub gyro: f64,
    pub accel: f64,
    pub wheel: f64,
}

/// Linear motion of the balancer about its upright pose.
#[derive(Clone, Copy, Debug)]
pub struct Law {
    /// Lean acceleration and travel acceleration per radian of lean.
    pub lean: [f64; 2],
    /// Lean acceleration and travel acceleration per newton metre of wheel torque.
    pub torque: [f64; 2],
    pub wheel_radius: f64,
    /// Half the distance between the wheels.
    pub track: f64,
    /// Height of the motion sensor over the axle.
    pub mount: f64,
}

const N: usize = 6;
const LEAN: usize = 0;
const RATE: usize = 1;
const TRAVEL: usize = 2;
const SPEED: usize = 3;
const GYRO_OFFSET: usize = 4;
const ACCEL_OFFSET: usize = 5;
const GRAVITY: f64 = 9.81;
/// Unmodelled lean and travel accelerations as random walks of the rates (per root second).
const SHOVES: [f64; 2] = [2.0, 1.0];
/// Random walks of the two offsets (per root second).
const WANDER: [f64; 2] = [1e-3, 5e-3];

pub struct Estimator {
    law: Law,
    trust: Trust,
    x: [f64; N],
    p: [[f64; N]; N],
    torque: f64,
    heading: f64,
    turning: f64,
}

impl Estimator {
    pub fn new(law: Law, trust: Trust) -> Self {
        let mut p = [[0.0; N]; N];
        for (i, s) in [0.05, 0.1, 0.01, 0.05, 0.05, 0.3].into_iter().enumerate() {
            p[i][i] = s * s;
        }
        Self {
            law,
            trust,
            x: [0.0; N],
            p,
            torque: 0.0,
            heading: 0.0,
            turning: 0.0,
        }
    }

    pub fn lean(&self) -> f64 {
        self.x[LEAN]
    }

    pub fn rate(&self) -> f64 {
        self.x[RATE]
    }

    pub fn travel(&self) -> f64 {
        self.x[TRAVEL]
    }

    pub fn speed(&self) -> f64 {
        self.x[SPEED]
    }

    /// Heading and its rate from the difference of the two wheels.
    pub fn heading(&self) -> (f64, f64) {
        (self.heading, self.turning)
    }

    pub fn gyro_offset(&self) -> f64 {
        self.x[GYRO_OFFSET]
    }

    /// Expected standard deviation of the lean estimate (rad).
    pub fn doubt(&self) -> f64 {
        self.p[LEAN][LEAN].sqrt()
    }

    /// Take in one set of readings.
    pub fn read(&mut self, seen: Readings, dt: f64) {
        let mut h = [0.0; N];
        h[RATE] = 1.0;
        h[GYRO_OFFSET] = 1.0;
        self.correct(h, seen.gyro, self.trust.gyro);

        let [fall, roll] = self.law.lean;
        let [grip, drive] = self.law.torque;
        let mut h = [0.0; N];
        h[LEAN] = roll + self.law.mount * fall - GRAVITY;
        h[ACCEL_OFFSET] = 1.0;
        let pushed = (drive + self.law.mount * grip) * self.torque;
        self.correct(h, seen.accel - pushed, self.trust.accel);

        let mut h = [0.0; N];
        h[TRAVEL] = 1.0 / self.law.wheel_radius;
        h[LEAN] = -1.0;
        let turned = 0.5 * (seen.wheels[0] + seen.wheels[1]);
        self.correct(h, turned, self.trust.wheel);

        let heading =
            (seen.wheels[1] - seen.wheels[0]) * self.law.wheel_radius / (2.0 * self.law.track);
        let jump = heading - self.heading;
        self.turning += (jump / dt - self.turning) * (dt / 0.05).min(1.0);
        self.heading = heading;
    }

    /// Move the estimate `dt` ahead under the wheel torque just sent to the motors.
    pub fn advance(&mut self, torque: f64, dt: f64) {
        self.torque = torque;
        let mut a = [[0.0; N]; N];
        for (i, row) in a.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        a[LEAN][RATE] = dt;
        a[RATE][LEAN] = dt * self.law.lean[0];
        a[TRAVEL][SPEED] = dt;
        a[SPEED][LEAN] = dt * self.law.lean[1];
        self.x = std::array::from_fn(|i| (0..N).map(|k| a[i][k] * self.x[k]).sum());
        self.x[RATE] += dt * self.law.torque[0] * torque;
        self.x[SPEED] += dt * self.law.torque[1] * torque;
        self.p = sandwich(&a, &self.p);
        self.p[RATE][RATE] += SHOVES[0] * SHOVES[0] * dt;
        self.p[SPEED][SPEED] += SHOVES[1] * SHOVES[1] * dt;
        self.p[GYRO_OFFSET][GYRO_OFFSET] += WANDER[0] * WANDER[0] * dt;
        self.p[ACCEL_OFFSET][ACCEL_OFFSET] += WANDER[1] * WANDER[1] * dt;
    }

    /// Correct the state with the scalar reading `seen = h x + noise`. The covariance takes the
    /// Joseph form `(1 - k h) P (1 - k h)' + k r k'`.
    fn correct(&mut self, h: [f64; N], seen: f64, noise: f64) {
        let surprise = seen - (0..N).map(|k| h[k] * self.x[k]).sum::<f64>();
        let ph: [f64; N] = std::array::from_fn(|i| (0..N).map(|k| self.p[i][k] * h[k]).sum());
        let spread = noise * noise + (0..N).map(|k| h[k] * ph[k]).sum::<f64>();
        let gain = ph.map(|v| v / spread);
        for i in 0..N {
            self.x[i] += gain[i] * surprise;
        }
        let keep: [[f64; N]; N] = std::array::from_fn(|i| {
            std::array::from_fn(|j| f64::from(u8::from(i == j)) - gain[i] * h[j])
        });
        self.p = sandwich(&keep, &self.p);
        for i in 0..N {
            for j in 0..N {
                self.p[i][j] += gain[i] * noise * noise * gain[j];
            }
        }
    }
}

/// Matrix product `a p a'`.
fn sandwich(a: &[[f64; N]; N], p: &[[f64; N]; N]) -> [[f64; N]; N] {
    let ap: [[f64; N]; N] =
        std::array::from_fn(|i| std::array::from_fn(|j| (0..N).map(|k| a[i][k] * p[k][j]).sum()));
    std::array::from_fn(|i| std::array::from_fn(|j| (0..N).map(|k| ap[i][k] * a[j][k]).sum()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncertainty_stays_sound_over_a_minute() {
        let law = Law {
            lean: [64.2, -16.8],
            torque: [-9.9, 3.7],
            wheel_radius: 0.1,
            track: 0.17,
            mount: 0.1,
        };
        let trust = Trust {
            gyro: 0.009,
            accel: 0.09,
            wheel: 0.0013,
        };
        let mut filter = Estimator::new(law, trust);
        let still = Readings {
            gyro: 0.02,
            accel: 0.1,
            wheels: [0.0; 2],
        };
        for _ in 0..60 * 480 {
            filter.read(still, 1.0 / 480.0);
            filter.advance(0.0, 1.0 / 480.0);
        }
        assert!(
            filter.doubt() > 0.0 && filter.doubt() < 0.05,
            "{}",
            filter.doubt()
        );
        for i in 0..N {
            for j in 0..N {
                let scale = (filter.p[i][i] * filter.p[j][j]).sqrt();
                assert!((filter.p[i][j] - filter.p[j][i]).abs() < 1e-9 * scale);
                assert!(filter.p[i][j].abs() <= scale * (1.0 + 1e-9));
            }
        }
    }
}
