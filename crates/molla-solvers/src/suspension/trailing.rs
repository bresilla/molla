//! Trailing arm: the wheel turns on an arm hinged ahead of it.

use super::corner::Rest;
use super::geometry::solve_height;
use super::*;

/// Trailing or semi-trailing arm of one wheel, by the direction of its hinge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrailingArm {
    /// The arm; its `joint` is where it holds the hub.
    pub arm: Arm,
    /// Spring ends on the body and on the arm.
    pub spring_body: Vec3,
    pub spring_arm: Vec3,
    pub coil: Coil,
    pub wheel: WheelBody,
}

impl TrailingArm {
    /// The same suspension on the other side of the car.
    pub fn mirrored(&self) -> Self {
        Self {
            arm: self.arm.mirrored(),
            spring_body: flip(self.spring_body),
            spring_arm: flip(self.spring_arm),
            wheel: self.wheel.mirrored(),
            ..*self
        }
    }

    /// The same with every point moved by `by`.
    pub fn moved(self, by: Vec3) -> Self {
        Self {
            arm: self.arm.moved(by),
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

    /// Adds the arm, wheel and spring to `chassis` in their rest position.
    pub fn insert(&self, world: &mut RigidWorld, chassis: BodyHandle) -> Result<Corner> {
        self.coil.validate()?;
        let base = Base::new(world, chassis)?;
        let link = Link::insert(world, base, &self.arm.rods())?;
        connect(
            &mut world.scene,
            [&base.link(), &link],
            self.arm.pivot,
            JointType::Revolute,
            self.arm.axis.normalize(),
        )?;
        let (wheel, spin, tread) = add_wheel(world, base, &link, &self.wheel)?;
        let ends = [self.spring_body, self.spring_arm];
        let spring = add_spring(world, base, &link, ends, self.coil)?;
        Ok(Corner {
            chassis,
            arms: vec![link.body],
            parts: vec![link.body, wheel],
            carrier: link.body,
            upright: link.body,
            wheel,
            steer: None,
            spin,
            spring,
            tread,
            rest: Rest {
                wheel: self.wheel,
                arms: vec![self.arm.outline(&link)],
                kingpin: [link.local(self.arm.joint); 2],
                closures: Vec::new(),
                rods: Vec::new(),
            },
        })
    }
}

impl Linkage for TrailingArm {
    fn wheel(&self) -> &WheelBody {
        &self.wheel
    }

    fn at(&self, travel: Real) -> Result<Stance> {
        solve_height(self.wheel.centre.y + travel, |angle| {
            let turn = Quat::from_axis_angle(self.arm.axis.normalize(), angle);
            let pivot = self.arm.pivot;
            let upright = Transform::new(pivot - turn * pivot, turn);
            let foot = self.arm.turned(angle, self.spring_arm);
            let length = foot.distance(self.spring_body);
            Ok(Stance::new(upright, &self.wheel, length))
        })
    }
}
