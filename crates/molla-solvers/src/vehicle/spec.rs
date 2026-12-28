//! Building a [`Vehicle`] from its axles: chassis, suspensions, tyres and steering.

use std::sync::Arc;

use molla_core::{Error, Result};
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle};
use molla_sim::{BodyParams, MassProperties};
use molla_vehicle::TireModel;

use super::{SteerJoint, SteeringMotor, Vehicle, VehicleWheel};
use crate::rigid_world::RigidWorld;
use crate::suspension::{
    AntiRollBar, BarHandle, Corner, DoubleWishbone, Linkage, Rack, RackSpec, SolidAxle, Steer,
    Strut, TrailingArm, WheelBody, WheelRates,
};

const GRAVITY: Real = 9.81;

/// Entries of the table from steering angle to rack travel.
const RACK_TABLE: usize = 41;

/// A vehicle by its axles, front first. Points are in the frame of the
/// chassis, whose origin is its centre of mass: +X forward, +Y up, +Z right.
#[derive(Clone)]
pub struct VehicleSpec {
    pub chassis_mass: Real,
    /// Half extents of the box that gives the chassis its inertia.
    pub chassis_half: Vec3,
    pub axles: Vec<Axle>,
    /// Largest bicycle-model steer angle (rad).
    pub max_steer: Real,
}

/// Two wheels side by side with their suspension.
#[derive(Clone)]
pub struct Axle {
    /// Suspension of the right wheel, or the whole solid axle, with every
    /// point given from `middle`.
    pub kind: AxleKind,
    /// Point midway between the wheel centres at rest.
    pub middle: Vec3,
    pub ride: Ride,
    /// Part of the chassis weight on this axle; `None` shares it between two
    /// axles by the lever law.
    pub share: Option<Real>,
    pub steer: AxleSteer,
    pub bar: Option<AntiRollBar>,
    pub tyre: Tyre,
    pub drive: DriveSide,
    /// Brake torques of one wheel at full pedal and handbrake (N·m).
    pub brake_torque: Real,
    pub handbrake_torque: Real,
}

#[derive(Clone)]
pub enum AxleKind {
    DoubleWishbone(DoubleWishbone),
    Strut(Strut),
    TrailingArm(TrailingArm),
    Solid(SolidAxle),
}

/// Ride of the chassis on one axle's springs, both wheels together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ride {
    /// Undamped frequency (Hz).
    pub frequency: Real,
    pub damping_ratio: Real,
    /// Wheel travel down and up from rest before a stop touches (m).
    pub travel: [Real; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AxleSteer {
    None,
    /// A rack between both toe links that moves by at most `reach` (m) each
    /// way. The hard points set how the inner and outer wheel differ.
    Rack {
        size: RackSpec,
        reach: Real,
    },
    /// A motor on each kingpin with Ackermann angles.
    Kingpin(SteeringMotor),
}

/// Body that the drive torque of a wheel pushes against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriveSide {
    /// Half shafts from a differential on the chassis.
    HalfShafts,
    /// Motors in the hubs, held by the uprights.
    Hub,
}

/// Tyre of an axle with its radial spring and damper.
#[derive(Clone)]
pub struct Tyre {
    pub model: Arc<dyn TireModel>,
    pub stiffness: Real,
    pub damping: Real,
}

/// One axle of a built vehicle; its wheels are right and left.
#[derive(Clone, Debug)]
pub struct AxleHandle {
    pub corners: [Corner; 2],
    pub bar: Option<BarHandle>,
    pub rack: Option<Rack>,
}

/// Rack with its travel over the bicycle-model steer angle.
#[derive(Clone, Debug)]
pub(super) struct RackSteer {
    pub rack: Rack,
    /// First of the two wheels it steers.
    pub wheel: usize,
    /// Angle and travel, rising in angle.
    table: Vec<[Real; 2]>,
}

impl RackSteer {
    fn new(rack: Rack, wheel: usize, kind: &AxleKind, reach: Real) -> Result<Self> {
        let mut table = Vec::with_capacity(RACK_TABLE);
        for i in 0..RACK_TABLE {
            let travel = reach * (2.0 * i as Real / (RACK_TABLE - 1) as Real - 1.0);
            table.push([kind.rack_angle(travel)?, travel]);
        }
        table.sort_by(|a, b| a[0].total_cmp(&b[0]));
        Ok(Self { rack, wheel, table })
    }

    /// Rack travel at a steer angle, held at the ends of the table.
    pub fn travel(&self, angle: Real) -> Real {
        let last = self.table.len() - 1;
        let i = self.table.partition_point(|p| p[0] < angle).clamp(1, last);
        let [[a, s], [b, t]] = [self.table[i - 1], self.table[i]];
        s + (t - s) * ((angle - a) / (b - a)).clamp(0.0, 1.0)
    }
}

impl AxleKind {
    fn linkage(&self) -> &dyn Linkage {
        match self {
            Self::DoubleWishbone(s) => s,
            Self::Strut(s) => s,
            Self::TrailingArm(s) => s,
            Self::Solid(s) => s,
        }
    }

    fn wheel(&self) -> &WheelBody {
        self.linkage().wheel()
    }

    /// The suspension with every point moved by `by`.
    fn moved(self, by: Vec3) -> Self {
        match self {
            Self::DoubleWishbone(s) => Self::DoubleWishbone(s.moved(by)),
            Self::Strut(s) => Self::Strut(s.moved(by)),
            Self::TrailingArm(s) => Self::TrailingArm(s.moved(by)),
            Self::Solid(s) => Self::Solid(s.moved(by)),
        }
    }

    fn with_wheel_rates(self, rates: WheelRates) -> Result<Self> {
        Ok(match self {
            Self::DoubleWishbone(s) => Self::DoubleWishbone(s.with_wheel_rates(rates)?),
            Self::Strut(s) => Self::Strut(s.with_wheel_rates(rates)?),
            Self::TrailingArm(s) => Self::TrailingArm(s.with_wheel_rates(rates)?),
            Self::Solid(s) => Self::Solid(s.with_wheel_rates(rates)?),
        })
    }

    fn steered_by(self, steer: Steer) -> Result<Self> {
        match self {
            Self::DoubleWishbone(s) => Ok(Self::DoubleWishbone(DoubleWishbone { steer, ..s })),
            Self::Strut(s) => Ok(Self::Strut(Strut { steer, ..s })),
            other if steer == Steer::Fixed => Ok(other),
            _ => Err(Error::Build("this axle cannot be steered".into())),
        }
    }

    /// Bicycle-model steer angle, positive to the left, with the rack moved by
    /// `travel`: its cotangent is the mean of those of both wheels.
    fn rack_angle(&self, travel: Real) -> Result<Real> {
        let toe = |shift: Real| match self {
            Self::DoubleWishbone(s) => Ok(s.steered(0.0, shift)?.toe()),
            Self::Strut(s) => Ok(s.steered(0.0, shift)?.toe()),
            _ => Err(Error::Build("this axle has no rack".into())),
        };
        // The left wheel is the right one's mirror image at the opposite travel.
        let straight = toe(0.0)?;
        let (right, left) = (toe(travel)? - straight, straight - toe(-travel)?);
        if right * left <= 0.0 {
            return Ok(0.5 * (right + left));
        }
        Ok((2.0 / (1.0 / right.tan() + 1.0 / left.tan())).atan())
    }

    fn insert(&self, world: &mut RigidWorld, chassis: BodyHandle) -> Result<[Corner; 2]> {
        Ok(match self {
            Self::DoubleWishbone(s) => [
                s.insert(world, chassis)?,
                s.mirrored().insert(world, chassis)?,
            ],
            Self::Strut(s) => [
                s.insert(world, chassis)?,
                s.mirrored().insert(world, chassis)?,
            ],
            Self::TrailingArm(s) => [
                s.insert(world, chassis)?,
                s.mirrored().insert(world, chassis)?,
            ],
            Self::Solid(s) => s.insert(world, chassis)?,
        })
    }
}

impl Ride {
    /// Values at each wheel for `load` on its spring.
    pub fn rates(&self, load: Real) -> WheelRates {
        let mass = load / GRAVITY;
        let pace = std::f64::consts::TAU * self.frequency;
        WheelRates {
            load,
            rate: mass * pace * pace,
            damping: 2.0 * self.damping_ratio * mass * pace,
            travel: self.travel,
        }
    }
}

impl VehicleSpec {
    /// Chassis weight carried by each wheel of axle `i` (N).
    pub fn wheel_load(&self, i: usize) -> Result<Real> {
        let share = match (self.axles[i].share, self.axles.as_slice()) {
            (Some(share), _) => share,
            (None, [front, rear]) => {
                let front_share = -rear.middle.x / (front.middle.x - rear.middle.x);
                if i == 0 {
                    front_share
                } else {
                    1.0 - front_share
                }
            }
            _ => {
                return Err(Error::Build(
                    "an axle needs its share of the weight unless there are two".into(),
                ));
            }
        };
        Ok(0.5 * share * self.chassis_mass * GRAVITY)
    }

    /// Distance between the first and the last axle.
    pub fn wheelbase(&self) -> Real {
        match self.axles.as_slice() {
            [first, .., last] => first.middle.x - last.middle.x,
            _ => 0.0,
        }
    }
}

impl Vehicle {
    /// Builds a vehicle at rest on its springs with the chassis at `pose`. Its
    /// wheels come in the order of the axles, right before left.
    pub fn build(world: &mut RigidWorld, spec: &VehicleSpec, pose: Transform) -> Result<Self> {
        let h = spec.chassis_half;
        let chassis = world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            velocity: SpatialVector::ZERO,
            additional_mass: Some(MassProperties {
                mass: spec.chassis_mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(
                    Vec3::new(
                        h.y * h.y + h.z * h.z,
                        h.x * h.x + h.z * h.z,
                        h.x * h.x + h.y * h.y,
                    ) * (spec.chassis_mass / 3.0),
                ),
            }),
            ..Default::default()
        })?;
        let rear = spec.axles.last().map_or(0.0, |a| a.middle.x);
        let mut steering = SteeringMotor {
            stiffness: 0.0,
            damping: 0.0,
            max_torque: 0.0,
            max_angle: spec.max_steer,
        };
        let (mut wheels, mut axles) = (Vec::new(), Vec::new());
        let (mut racks, mut reactions) = (Vec::new(), Vec::new());
        for (i, axle) in spec.axles.iter().enumerate() {
            let rates = axle.ride.rates(spec.wheel_load(i)?);
            let mut kind = axle.kind.clone().moved(axle.middle);
            let mut rack = None;
            match axle.steer {
                AxleSteer::None => {}
                AxleSteer::Rack { size, reach } => {
                    let place = RackSpec {
                        centre: size.centre + axle.middle,
                        ..size
                    };
                    let made = Rack::insert(world, chassis, place)?;
                    kind = kind.steered_by(Steer::Rack(made))?;
                    racks.push(RackSteer::new(made, wheels.len(), &kind, reach)?);
                    rack = Some(made);
                }
                AxleSteer::Kingpin(motor) => {
                    kind = kind.steered_by(Steer::Kingpin {
                        stiffness: motor.stiffness,
                        damping: motor.damping,
                        max_torque: motor.max_torque,
                    })?;
                    steering = SteeringMotor {
                        max_angle: spec.max_steer,
                        ..motor
                    };
                }
            }
            let kind = kind.with_wheel_rates(rates)?;
            let corners = kind.insert(world, chassis)?;
            for (corner, side) in corners.iter().zip([1.0, -1.0]) {
                let tyre = &axle.tyre;
                let desc = corner.tyre(tyre.stiffness, tyre.damping, tyre.model.clone());
                world.wheels.insert(&world.scene, desc)?;
                let steer = corner.steer.map(|joint| SteerJoint {
                    joint,
                    sign: 1.0,
                    along: axle.middle.x - rear,
                    lateral: -side * kind.wheel().centre.z,
                });
                wheels.push(VehicleWheel {
                    body: corner.wheel,
                    steer,
                    brake_torque: axle.brake_torque,
                    handbrake_torque: axle.handbrake_torque,
                });
                reactions.push((axle.drive == DriveSide::HalfShafts).then_some(chassis));
            }
            let bar = match &axle.bar {
                Some(bar) => {
                    let ends = [&corners[0], &corners[1]];
                    Some(bar.moved(axle.middle).insert(world, ends)?)
                }
                None => None,
            };
            axles.push(AxleHandle { corners, bar, rack });
        }
        let mut vehicle = Self::new(wheels, spec.wheelbase(), steering);
        vehicle.chassis = Some(chassis);
        vehicle.axles = axles;
        vehicle.racks = racks;
        vehicle.reactions = reactions;
        Ok(vehicle)
    }
}
