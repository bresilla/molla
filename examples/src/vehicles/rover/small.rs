//! Double wishbones for small vehicles on wheels of about 24 cm.

use super::machine::BLANK;
use crate::harness::outdoor;
use crate::harness::prelude::*;
use molla_solvers::suspension::{Arm, DoubleWishbone, Steer, WheelBody, WheelRates};

/// Distance of the steering axes and of the inner pivots of the arms from the middle (m).
pub const KINGPIN: f64 = 0.18;
pub const WAIST: f64 = 0.07;
/// Mass of an upright and of an arm (kg).
pub const UPRIGHT_MASS: f64 = 0.4;
pub const ARM_MASS: f64 = 0.08;
/// Force per travel at a wheel (N/m), share of critical damping, and travel down and up (m).
const WHEEL_RATE: f64 = 1500.0;
const DAMPING: f64 = 0.25;
const TRAVEL: [f64; 2] = [0.035, 0.035];

/// One right-hand wheel of a small vehicle.
pub struct Small {
    /// Place ahead of the body it hangs on, and height of that body's origin (m).
    pub x: f64,
    pub ride: f64,
    /// The toe link runs behind the arms of a front wheel and ahead of those of a rear wheel.
    pub front: bool,
    /// The wheel steers on its own kingpin motor.
    pub steers: bool,
    /// Mass on all four wheels (kg).
    pub carried: f64,
    /// Distance of the wheel from the middle, its radius, width and mass.
    pub side: f64,
    pub radius: f64,
    pub width: f64,
    pub mass: f64,
    /// Friction of a plain tread; `None` for a wheel that gets its own colliders.
    pub friction: Option<f64>,
}

impl Small {
    pub fn wishbone(&self) -> Result<DoubleWishbone> {
        let at = |height: f64, z: f64| Vec3::new(self.x, height - self.ride, z);
        let ball = if self.steers {
            KINGPIN
        } else {
            self.side - 0.5 * self.width - 0.03
        };
        let arm = |inner: f64, outer: f64| Arm {
            pivot: at(inner, WAIST),
            axis: Vec3::X,
            span: 0.06,
            joint: at(outer, ball),
            mass: ARM_MASS,
        };
        let inside = Vec3::X * if self.front { -0.032 } else { 0.032 };
        let rates = WheelRates {
            load: self.carried * 9.81 / 4.0,
            rate: WHEEL_RATE,
            damping: 2.0 * DAMPING * (WHEEL_RATE * self.carried / 4.0).sqrt(),
            travel: TRAVEL,
        };
        let steer = if self.steers {
            Steer::Kingpin {
                stiffness: 400.0,
                damping: 14.0,
                max_torque: 60.0,
            }
        } else {
            Steer::Fixed
        };
        DoubleWishbone {
            lower: arm(0.082, 0.078),
            upper: arm(0.168, 0.165),
            toe_link: [at(0.115, WAIST) + inside, at(0.112, ball) + inside],
            spring_body: at(0.275, 0.092),
            spring_arm: at(0.084, 0.145),
            coil: BLANK,
            steer,
            upright_mass: UPRIGHT_MASS,
            wheel: WheelBody {
                centre: at(self.radius, self.side),
                radius: self.radius,
                width: self.width,
                mass: self.mass,
                camber: 0.0,
                toe: 0.0,
                friction: self.friction,
            },
        }
        .with_wheel_rates(rates)
        .map_err(Into::into)
    }
}

/// Bulkhead that carries the arms at `x` of the body `frame`, and the bridge over it that carries
/// the springs.
pub fn draw_axle(canvas: &mut Canvas, frame: Transform, x: f64, colour: Color32) {
    let dark = palette::GRAPHITE;
    let wall = Vec3::new(0.045, 0.06, WAIST);
    outdoor::block(canvas, frame, Vec3::new(x, -0.04, 0.0), wall, colour);
    let bridge = Vec3::new(0.02, 0.012, 0.10);
    outdoor::block(canvas, frame, Vec3::new(x, 0.105, 0.0), bridge, dark);
    let post = Vec3::new(0.02, 0.02, 0.05);
    outdoor::block(canvas, frame, Vec3::new(x, 0.09, 0.0), post, dark);
}
