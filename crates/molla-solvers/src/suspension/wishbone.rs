//! Double wishbone: two arms, an upright between their ball joints and a toe link.

use super::corner::Rest;
use super::geometry::{motion, plane_side, reach, solve_height, trilaterate};
use super::*;

/// Double wishbone suspension of one wheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleWishbone {
    pub lower: Arm,
    pub upper: Arm,
    /// Ends of the toe link on the body or rack and on the upright.
    pub toe_link: [Vec3; 2],
    /// Spring ends on the body and on the lower arm.
    pub spring_body: Vec3,
    pub spring_arm: Vec3,
    pub coil: Coil,
    pub steer: Steer,
    pub upright_mass: Real,
    pub wheel: WheelBody,
}

impl DoubleWishbone {
    /// The same suspension on the other side of the car.
    pub fn mirrored(&self) -> Self {
        Self {
            lower: self.lower.mirrored(),
            upper: self.upper.mirrored(),
            toe_link: self.toe_link.map(flip),
            spring_body: flip(self.spring_body),
            spring_arm: flip(self.spring_arm),
            wheel: self.wheel.mirrored(),
            ..*self
        }
    }

    /// The same with every point moved by `by`.
    pub fn moved(self, by: Vec3) -> Self {
        Self {
            lower: self.lower.moved(by),
            upper: self.upper.moved(by),
            toe_link: self.toe_link.map(|p| p + by),
            spring_body: self.spring_body + by,
            spring_arm: self.spring_arm + by,
            wheel: self.wheel.moved(by),
            ..self
        }
    }

    /// Takes the coil that gives `rates` at the wheel.
    pub fn with_wheel_rates(mut self, rates: WheelRates) -> Result<Self> {
        self.coil = self.coil_for(rates)?;
        Ok(self)
    }

    /// Where the linkage stands at `travel` with its rack moved by `rack`.
    pub fn steered(&self, travel: Real, rack: Real) -> Result<Stance> {
        let height = self.wheel.centre.y + travel;
        solve_height(height, |angle| self.turned(angle, rack))
    }

    /// Stance with the lower arm turned by `angle` from rest.
    fn turned(&self, angle: Real, rack: Real) -> Result<Stance> {
        let [bottom, top] = [self.lower.joint, self.upper.joint];
        let lower = self.lower.turned(angle, bottom);
        let lift = reach(&self.upper, lower, bottom.distance(top))?;
        let upper = self.upper.turned(lift, top);
        let [inner, outer] = self.toe_link;
        let rest = [bottom, top, inner];
        let tie = trilaterate(
            [lower, upper, inner + Vec3::Z * rack],
            rest.map(|p| p.distance(outer)),
            plane_side(rest, outer),
        )?;
        let upright = motion([bottom, top, outer], [lower, upper, tie]);
        let foot = self.lower.turned(angle, self.spring_arm);
        let length = foot.distance(self.spring_body);
        Ok(Stance::new(upright, &self.wheel, length))
    }

    /// Adds the arms, upright, wheel, spring and steering to `chassis` in
    /// their rest position.
    pub fn insert(&self, world: &mut RigidWorld, chassis: BodyHandle) -> Result<Corner> {
        self.coil.validate()?;
        self.at(0.0)?;
        let base = Base::new(world, chassis)?;
        let [bottom, top] = [self.lower.joint, self.upper.joint];
        let half = 0.5 * self.upright_mass;
        let kingpin = Rod::new(bottom, top, half);
        let stub = Rod::new(0.5 * (bottom + top), self.wheel.centre, half);
        let lower = Link::insert(world, base, &self.lower.rods())?;
        let upper = Link::insert(world, base, &self.upper.rods())?;
        let (carrier, upright) = if matches!(self.steer, Steer::Kingpin { .. }) {
            let carrier = Link::insert(world, base, &[kingpin])?;
            (carrier, Link::insert(world, base, &[stub])?)
        } else {
            let upright = Link::insert(world, base, &[kingpin, stub])?;
            (upright, upright)
        };
        let anchor = match self.steer {
            Steer::Rack(rack) => Link::existing(world, base, rack.body)?,
            _ => base.link(),
        };

        let scene = &mut world.scene;
        for (arm, link) in [(&self.lower, &lower), (&self.upper, &upper)] {
            let links = [&base.link(), link];
            let axis = arm.axis.normalize();
            connect(scene, links, arm.pivot, JointType::Revolute, axis)?;
        }
        connect(scene, [&lower, &carrier], bottom, JointType::Ball, Vec3::X)?;
        let closure = close_ball(scene, [&upper, &carrier], top)?;
        let toe_link = add_rod(scene, [&anchor, &carrier], self.toe_link)?;
        let steer = match self.steer {
            Steer::Kingpin {
                stiffness,
                damping,
                max_torque,
            } => {
                let links = [&carrier, &upright];
                let axis = (top - bottom).normalize();
                let joint = connect(scene, links, bottom, JointType::Revolute, axis)?;
                let motor = servo(stiffness, damping, max_torque);
                scene.set_joint_motor(joint, JointAxis::AngX, motor)?;
                Some(joint)
            }
            _ => None,
        };

        let (wheel, spin, tread) = add_wheel(world, base, &upright, &self.wheel)?;
        let mut parts = vec![lower.body, upper.body, carrier.body];
        if upright.body != carrier.body {
            parts.push(upright.body);
        }
        parts.push(wheel);
        let ends = [self.spring_body, self.spring_arm];
        let spring = add_spring(world, base, &lower, ends, self.coil)?;
        Ok(Corner {
            chassis,
            arms: vec![lower.body, upper.body],
            parts,
            carrier: carrier.body,
            upright: upright.body,
            wheel,
            steer,
            spin,
            spring,
            tread,
            rest: Rest {
                wheel: self.wheel,
                arms: vec![self.lower.outline(&lower), self.upper.outline(&upper)],
                kingpin: [bottom, top].map(|p| carrier.local(p)),
                closures: vec![closure],
                rods: vec![toe_link],
            },
        })
    }
}

impl Linkage for DoubleWishbone {
    fn wheel(&self) -> &WheelBody {
        &self.wheel
    }

    fn at(&self, travel: Real) -> Result<Stance> {
        self.steered(travel, 0.0)
    }
}
