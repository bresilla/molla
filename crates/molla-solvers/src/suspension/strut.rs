//! Strut (MacPherson): one lower arm and a damper tube fixed to the upright,
//! whose rod ends in a ball joint on the body.

use super::corner::Rest;
use super::geometry::{motion, plane_side, solve_height, trilaterate};
use super::*;

/// Strut suspension of one wheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strut {
    pub lower: Arm,
    /// Ball joint of the rod on the body; upper end of the spring.
    pub mount: Vec3,
    /// Lower end of the spring on the tube; the rod slides from it toward `mount`.
    pub seat: Vec3,
    /// Ends of the toe link on the body or rack and on the upright.
    pub toe_link: [Vec3; 2],
    pub coil: Coil,
    /// [`Steer::Fixed`] or [`Steer::Rack`]; the steering axis runs from the lower
    /// ball joint to the mount.
    pub steer: Steer,
    pub upright_mass: Real,
    pub rod_mass: Real,
    pub wheel: WheelBody,
}

impl Strut {
    /// The same suspension on the other side of the car.
    pub fn mirrored(&self) -> Self {
        Self {
            lower: self.lower.mirrored(),
            mount: flip(self.mount),
            seat: flip(self.seat),
            toe_link: self.toe_link.map(flip),
            wheel: self.wheel.mirrored(),
            ..*self
        }
    }

    /// The same with every point moved by `by`.
    pub fn moved(self, by: Vec3) -> Self {
        Self {
            lower: self.lower.moved(by),
            mount: self.mount + by,
            seat: self.seat + by,
            toe_link: self.toe_link.map(|p| p + by),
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
        let bottom = self.lower.joint;
        let lower = self.lower.turned(angle, bottom);
        // Point of the upright that stands in the mount, `length` along the strut.
        let along = (self.mount - self.seat).normalize();
        let offset = self.seat - bottom;
        let half = offset.dot(along);
        let rest = half * half - offset.length_squared() + lower.distance_squared(self.mount);
        let length = rest.sqrt() - half;
        if !(length > 0.0) {
            return Err(Error::Build(
                "the suspension does not reach this travel".into(),
            ));
        }
        let top = self.seat + along * length;
        let [inner, outer] = self.toe_link;
        let tie = trilaterate(
            [lower, self.mount, inner + Vec3::Z * rack],
            [
                bottom.distance(outer),
                top.distance(outer),
                inner.distance(outer),
            ],
            plane_side([bottom, self.mount, inner], outer),
        )?;
        let upright = motion([bottom, top, outer], [lower, self.mount, tie]);
        Ok(Stance::new(upright, &self.wheel, length))
    }

    /// Adds the arm, upright, rod, wheel and spring to `chassis` in their rest position.
    pub fn insert(&self, world: &mut RigidWorld, chassis: BodyHandle) -> Result<Corner> {
        self.coil.validate()?;
        self.at(0.0)?;
        let base = Base::new(world, chassis)?;
        let bottom = self.lower.joint;
        let half = 0.5 * self.upright_mass;
        let tube = Rod::new(bottom, self.seat, half);
        let stub = Rod::new(0.5 * (bottom + self.seat), self.wheel.centre, half);
        let lower = Link::insert(world, base, &self.lower.rods())?;
        let upright = Link::insert(world, base, &[tube, stub])?;
        let rod = Link::insert(
            world,
            base,
            &[Rod::new(self.seat, self.mount, self.rod_mass)],
        )?;
        let anchor = match self.steer {
            Steer::Fixed => base.link(),
            Steer::Rack(rack) => Link::existing(world, base, rack.body)?,
            Steer::Kingpin { .. } => {
                return Err(Error::Build("a strut has no kingpin motor".into()));
            }
        };

        let scene = &mut world.scene;
        let hinge = [&base.link(), &lower];
        let axis = self.lower.axis.normalize();
        connect(scene, hinge, self.lower.pivot, JointType::Revolute, axis)?;
        connect(scene, [&lower, &upright], bottom, JointType::Ball, Vec3::X)?;
        let along = (self.mount - self.seat).normalize();
        let slide = JointType::Prismatic;
        connect(scene, [&upright, &rod], self.seat, slide, along)?;
        let closure = close_ball(scene, [&base.link(), &rod], self.mount)?;
        let toe_link = add_rod(scene, [&anchor, &upright], self.toe_link)?;

        let (wheel, spin, tread) = add_wheel(world, base, &upright, &self.wheel)?;
        let spring = add_spring(world, base, &upright, [self.mount, self.seat], self.coil)?;
        Ok(Corner {
            chassis,
            arms: vec![lower.body],
            parts: vec![lower.body, upright.body, rod.body, wheel],
            carrier: upright.body,
            upright: upright.body,
            wheel,
            steer: None,
            spin,
            spring,
            tread,
            rest: Rest {
                wheel: self.wheel,
                arms: vec![self.lower.outline(&lower)],
                kingpin: [bottom, self.seat].map(|p| upright.local(p)),
                closures: vec![closure],
                rods: vec![toe_link],
            },
        })
    }
}

impl Linkage for Strut {
    fn wheel(&self) -> &WheelBody {
        &self.wheel
    }

    fn at(&self, travel: Real) -> Result<Stance> {
        self.steered(travel, 0.0)
    }
}
