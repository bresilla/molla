//! One sprung wheel in a world: commands, readings and points for drawing.

use std::sync::Arc;

use molla_vehicle::TireModel;

use super::geometry::{camber, toe};
use super::*;
use crate::wheel_forces::WheelDesc;

/// Bodies, joints and spring of one independently sprung wheel.
#[derive(Clone, Debug)]
pub struct Corner {
    pub chassis: BodyHandle,
    /// Arms from the lowest up.
    pub arms: Vec<BodyHandle>,
    pub(super) parts: Vec<BodyHandle>,
    /// Body between the arms. A kingpin motor turns the wheel against it.
    pub carrier: BodyHandle,
    /// Body that holds the wheel; the carrier itself without a kingpin motor.
    pub upright: BodyHandle,
    pub wheel: BodyHandle,
    /// Joint of the kingpin motor.
    pub steer: Option<JointHandle>,
    pub spin: JointHandle,
    pub spring: SpringId,
    /// Collider of the wheel, if it has one.
    pub tread: Option<ColliderHandle>,
    pub(super) rest: Rest,
}

/// Rest geometry kept for readings and drawing.
#[derive(Clone, Debug)]
pub(super) struct Rest {
    pub wheel: WheelBody,
    /// Bushings and ball joint of each arm in its frame.
    pub arms: Vec<[Vec3; 3]>,
    /// Lower and upper end of the steering axis on the carrier.
    pub kingpin: [Vec3; 2],
    pub closures: Vec<JointHandle>,
    /// Rods with their lengths.
    pub rods: Vec<(JointHandle, Real)>,
}

/// State of a [`Corner`]; forces are means over the last step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CornerReading {
    /// Height of the wheel centre in the chassis frame above rest (m).
    pub travel: Real,
    /// Lean of the wheel to the chassis (rad), positive with the top outward.
    pub camber: Real,
    /// Turn of the carrier (rad), positive with the front inward.
    pub toe: Real,
    /// Angle (rad), rate and torque of the kingpin motor, positive to the left.
    pub steer: Real,
    pub steer_rate: Real,
    pub steer_torque: Real,
    /// Rolling speed of the wheel on its upright (rad/s).
    pub spin: Real,
    pub spring_length: Real,
    /// Forces along the spring (N), positive pushing the wheel down.
    pub spring_force: Real,
    pub damper_force: Real,
    pub stop_force: Real,
    pub rubber_force: Real,
    /// Energy in the spring and its stops (J).
    pub spring_energy: Real,
    pub stop_energy: Real,
    pub rubber_energy: Real,
    /// Energy lost since the start (J).
    pub damper_loss: Real,
    pub stop_loss: Real,
    /// Largest opening of a closed loop or error of a rod's length (m).
    pub gap: Real,
    /// Part of the last step in which the step size limited the damping, and the
    /// longest substep (s) without that limit.
    pub limited: Real,
    pub full_damping_substep: Real,
}

/// World points of a [`Corner`] for drawing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CornerPoints {
    /// Both bushings and the ball joint of each arm, from the lowest up.
    pub arms: Vec<[Vec3; 3]>,
    /// Rods from the body or rack to the carrier.
    pub rods: Vec<[Vec3; 2]>,
    /// Lower and upper end of the steering axis.
    pub kingpin: [Vec3; 2],
    /// Ends of the spring on the body and on the arm.
    pub spring: [Vec3; 2],
    pub rubber: Option<RubberPoints>,
    pub hub: Vec3,
}

/// A bump rubber on the damper rod, in world points.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RubberPoints {
    /// Fixed and free end of the rubber.
    pub ends: [Vec3; 2],
    /// End of the damper's body, which presses on the free end.
    pub tube: Vec3,
    /// Relative squeeze.
    pub squeeze: Real,
}

impl Arm {
    /// Bushings and ball joint in the frame of the arm's body.
    pub(super) fn outline(&self, link: &Link) -> [Vec3; 3] {
        let [a, b] = self.bushings();
        [a, b, self.joint].map(|p| link.local(p))
    }
}

impl Corner {
    /// Turns the kingpin motor toward `angle` (rad), positive to the left.
    pub fn set_steer(&self, world: &mut RigidWorld, angle: Real) -> Result<()> {
        let joint = self.steer.ok_or_else(|| missing("kingpin motor"))?;
        retarget(world, joint, JointAxis::AngX, angle)
    }

    /// Drives the wheel with `torque` (N·m), positive forward, against its upright.
    pub fn set_drive(&self, world: &mut RigidWorld, torque: Real) -> Result<()> {
        world
            .scene
            .set_joint_feedforward(self.spin, JointAxis::AngX, torque)
    }

    /// Tyre for this wheel, to be given to [`crate::wheel_forces::WheelForces::insert`].
    pub fn tyre(
        &self,
        normal_stiffness: Real,
        normal_damping: Real,
        tire: Arc<dyn TireModel>,
    ) -> WheelDesc {
        WheelDesc {
            body: self.wheel,
            spin_joint: self.spin,
            heading_body: self.upright,
            local_heading: self.rest.wheel.rotation() * Vec3::X,
            local_hub: Vec3::ZERO,
            spin_sign: 1.0,
            radius: self.rest.wheel.radius,
            normal_stiffness,
            normal_damping,
            tire,
        }
    }

    /// Every body added with this wheel; a solid axle comes with its right wheel.
    pub fn bodies(&self) -> &[BodyHandle] {
        &self.parts
    }

    /// Puts a bump rubber on the damper rod, fully squeezed at the end of the
    /// upward travel.
    pub fn set_rubber(&self, world: &mut RigidWorld, rubber: Option<BumpRubber>) -> Result<()> {
        world.devices.springs.set_rubber(self.spring, rubber)
    }

    pub fn reading(&self, world: &RigidWorld) -> Result<CornerReading> {
        let scene = &world.scene;
        let chassis = scene.body_pose(self.chassis)?.inverse();
        let wheel = self.rest.wheel;
        let outward = wheel.rotation() * Vec3::Z * wheel.side();
        let axle = |body| -> Result<Vec3> {
            Ok(chassis.rotation * (scene.body_pose(body)?.rotation * outward))
        };
        let centre = chassis.transform_point(scene.body_pose(self.wheel)?.position);
        let springs = &world.devices.springs;
        let (Some(spring), Some(spec)) = (springs.reading(self.spring), springs.spec(self.spring))
        else {
            return Err(missing("spring"));
        };
        let [upper, lower] = springs.ends(scene, self.spring)?;
        let length = upper.distance(lower);
        let [spring_energy, stop_energy] = spec.coil.energies(length);
        let rubber_energy = springs
            .rubber(self.spring, length)
            .map_or(0.0, |(rubber, squeeze)| rubber.energy(squeeze));
        let mut gap: Real = 0.0;
        for &joint in &self.rest.closures {
            let [a, b] = anchors(scene, joint)?;
            gap = gap.max(a.distance(b));
        }
        for &(joint, length) in &self.rest.rods {
            let [a, b] = anchors(scene, joint)?;
            gap = gap.max((a.distance(b) - length).abs());
        }
        let [steer, steer_rate, steer_torque] = match self.steer {
            Some(joint) => hinge(world, joint)?,
            None => [0.0; 3],
        };
        let [_, spin, _] = hinge(world, self.spin)?;
        Ok(CornerReading {
            travel: centre.y - wheel.centre.y,
            camber: camber(axle(self.upright)?),
            toe: toe(axle(self.carrier)?, wheel.centre.z),
            steer,
            steer_rate,
            steer_torque,
            spin,
            spring_length: length,
            spring_force: spring.spring_force,
            damper_force: spring.damper_force,
            stop_force: spring.stop_force,
            rubber_force: spring.rubber_force,
            spring_energy,
            stop_energy,
            rubber_energy,
            damper_loss: spring.damper_loss,
            stop_loss: spring.stop_loss,
            gap,
            limited: spring.limited,
            full_damping_substep: spring.full_damping_substep,
        })
    }

    pub fn points(&self, world: &RigidWorld) -> Result<CornerPoints> {
        let scene = &world.scene;
        let mut arms = Vec::with_capacity(self.arms.len());
        for (&body, outline) in self.arms.iter().zip(&self.rest.arms) {
            let pose = scene.body_pose(body)?;
            arms.push(outline.map(|p| pose.transform_point(p)));
        }
        let mut rods = Vec::with_capacity(self.rest.rods.len());
        for &(joint, _) in &self.rest.rods {
            rods.push(anchors(scene, joint)?);
        }
        let carrier = scene.body_pose(self.carrier)?;
        let spring = world.devices.springs.ends(scene, self.spring)?;
        let [top, foot] = spring;
        let down = (foot - top).normalize_or_zero();
        let held = world
            .devices
            .springs
            .rubber(self.spring, top.distance(foot));
        let rubber = held.map(|(rubber, squeeze)| {
            let tube = rubber.height - squeeze;
            RubberPoints {
                ends: [top, top + down * tube.min(rubber.height)],
                tube: top + down * tube,
                squeeze: squeeze.max(0.0) / rubber.height,
            }
        });
        Ok(CornerPoints {
            arms,
            rods,
            kingpin: self.rest.kingpin.map(|p| carrier.transform_point(p)),
            spring,
            rubber,
            hub: scene.body_pose(self.wheel)?.position,
        })
    }
}
