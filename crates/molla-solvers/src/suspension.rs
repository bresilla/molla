//! Wheel suspensions built from bodies and joints.
//!
//! Points are given in the frame of the body that carries the suspension:
//! +X forward, +Y up, +Z to the right. The hard points fix how the wheel moves;
//! camber, toe, roll centre and motion ratio follow from them. Springs, dampers
//! and stops are [`Coil`]s of [`crate::devices::Springs`].

use molla_core::{Error, Result};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::joint_control::{DistanceLimits, JointAxis, JointMotor};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, ColliderHandle, JointDesc, JointHandle,
    RigidScene,
};
use molla_sim::{BodyParams, JointTargetMode, JointType, MassProperties};

use crate::devices::{SpringId, SpringSpec};
use crate::rigid_world::RigidWorld;

pub use crate::devices::{BumpRubber, Coil};

mod bar;
mod corner;
mod creep;
mod geometry;
mod leaf;
mod parts;
mod solid;
mod strut;
mod trailing;
mod wishbone;

pub use bar::{AntiRollBar, BarHandle, BarReading};
pub use corner::{Corner, CornerPoints, CornerReading, RubberPoints};
pub use creep::Creep;
pub use geometry::{Linkage, Stance};
pub use leaf::{LeafAxle, LeafHandle, LeafPoints};
pub use solid::SolidAxle;
pub use strut::Strut;
pub use trailing::TrailingArm;
pub use wishbone::DoubleWishbone;

use parts::*;

/// An arm hinged on the body with two bushings and a ball joint at the upright.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arm {
    /// Midpoint between the bushings.
    pub pivot: Vec3,
    /// Hinge axis.
    pub axis: Vec3,
    /// Distance between the bushings (m).
    pub span: Real,
    pub joint: Vec3,
    pub mass: Real,
}

impl Arm {
    fn mirrored(&self) -> Self {
        Self {
            pivot: flip(self.pivot),
            axis: flip(self.axis),
            joint: flip(self.joint),
            ..*self
        }
    }

    fn bushings(&self) -> [Vec3; 2] {
        let half = self.axis.normalize_or_zero() * (0.5 * self.span);
        [self.pivot + half, self.pivot - half]
    }

    /// Two equal rods from the bushings to the ball joint.
    fn rods(&self) -> [Rod; 2] {
        self.bushings()
            .map(|b| Rod::new(b, self.joint, 0.5 * self.mass))
    }

    /// `point` of the arm with the arm turned by `angle` from rest.
    fn turned(&self, angle: Real, point: Vec3) -> Vec3 {
        let turn = Quat::from_axis_angle(self.axis.normalize(), angle);
        self.pivot + turn * (point - self.pivot)
    }
}

/// How a wheel is steered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Steer {
    /// The toe link ends on the body.
    Fixed,
    /// The toe link ends on a sliding rack.
    Rack(Rack),
    /// The upright turns about the line through both ball joints on a position
    /// motor, at any angle, on a carrier that the toe link holds straight.
    Kingpin {
        stiffness: Real,
        damping: Real,
        max_torque: Real,
    },
}

/// Wheel on the hub of an upright.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelBody {
    pub centre: Vec3,
    pub radius: Real,
    pub width: Real,
    pub mass: Real,
    /// Lean at rest (rad), positive with the top outward.
    pub camber: Real,
    /// Turn at rest (rad), positive with the front inward.
    pub toe: Real,
    /// Friction of a cylinder collider on the wheel. `None` adds no collider;
    /// give the wheel a tyre with [`Corner::tyre`] instead.
    pub friction: Option<Real>,
}

impl WheelBody {
    fn mirrored(&self) -> Self {
        Self {
            centre: flip(self.centre),
            ..*self
        }
    }

    /// +1 for a wheel on the right, -1 on the left.
    fn side(&self) -> Real {
        if self.centre.z < 0.0 { -1.0 } else { 1.0 }
    }

    /// Rotation of the wheel at rest, its axle along Z.
    fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.side() * self.toe)
            * Quat::from_rotation_x(self.side() * self.camber)
    }
}

/// Values wanted at the wheel, from which a linkage finds its [`Coil`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelRates {
    /// Load the spring carries at rest (N).
    pub load: Real,
    /// Vertical force per travel at rest (N/m).
    pub rate: Real,
    /// Vertical damping (N·s/m), the same both ways.
    pub damping: Real,
    /// Travel down and up from rest before a stop touches (m).
    pub travel: [Real; 2],
}

/// Steering rack: a bar that slides across the body on a position motor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rack {
    pub body: BodyHandle,
    pub joint: JointHandle,
}

/// Size and servo of a [`Rack`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RackSpec {
    pub centre: Vec3,
    pub length: Real,
    pub mass: Real,
    pub stiffness: Real,
    pub damping: Real,
    pub max_force: Real,
}

impl Rack {
    /// Adds a rack that slides along Z on `chassis`.
    pub fn insert(world: &mut RigidWorld, chassis: BodyHandle, spec: RackSpec) -> Result<Self> {
        let half = Vec3::Z * (0.5 * spec.length);
        let bar = Rod::new(spec.centre - half, spec.centre + half, spec.mass);
        let base = Base::new(world, chassis)?;
        let link = Link::insert(world, base, &[bar])?;
        let joint = connect(
            &mut world.scene,
            [&base.link(), &link],
            spec.centre,
            JointType::Prismatic,
            Vec3::Z,
        )?;
        world.scene.set_joint_motor(
            joint,
            JointAxis::LinX,
            servo(spec.stiffness, spec.damping, spec.max_force),
        )?;
        Ok(Self {
            body: link.body,
            joint,
        })
    }

    /// Moves the rack toward `position` (m), positive to the right.
    pub fn set_position(&self, world: &mut RigidWorld, position: Real) -> Result<()> {
        retarget(world, self.joint, JointAxis::LinX, position)
    }
}

impl Arm {
    fn moved(self, by: Vec3) -> Self {
        Self {
            pivot: self.pivot + by,
            joint: self.joint + by,
            ..self
        }
    }
}

impl WheelBody {
    fn moved(self, by: Vec3) -> Self {
        Self {
            centre: self.centre + by,
            ..self
        }
    }
}
