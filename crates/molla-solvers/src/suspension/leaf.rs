//! Solid axle on leaf springs, which carry it and hold it in place.

use super::corner::Rest;
use super::geometry::{STOP_DAMPING, STOP_RATE};
use super::*;

/// Solid axle on a leaf spring at each side, with its own dampers.
///
/// Each spring is two half leaves that bend at the axle. The front eye turns on
/// the body, the rear eye hangs from the body on a shackle.
#[derive(Clone, Debug, PartialEq)]
pub struct LeafAxle {
    /// Front eye of the right spring.
    pub eye: Vec3,
    /// Point of the axle to which the right spring is clamped.
    pub seat: Vec3,
    /// Shackle from the body to the rear eye.
    pub shackle: [Vec3; 2],
    /// Bending stiffness of the front and of the rear half at the axle (N·m/rad).
    pub bending: [Real; 2],
    /// Load on the right spring at rest (N).
    pub load: Real,
    /// Stiffness against twisting a spring along its length (N·m/rad).
    pub twisting: Real,
    /// Mass of one spring.
    pub leaf_mass: Real,
    /// Ends of the right damper on the body and on the axle.
    pub damper_body: Vec3,
    pub damper_axle: Vec3,
    /// Damper with its stops, without a spring.
    pub damper: Coil,
    pub axle_mass: Real,
    /// Right wheel; the left one is its mirror image.
    pub wheel: WheelBody,
}

/// A [`LeafAxle`] in a world.
#[derive(Clone, Debug)]
pub struct LeafHandle {
    /// Right and left wheel; their readings hold the forces of the dampers.
    pub corners: [Corner; 2],
    pub axle: BodyHandle,
    leaves: [LeafParts; 2],
}

#[derive(Clone, Copy, Debug)]
struct LeafParts {
    chassis: BodyHandle,
    axle: BodyHandle,
    rear: BodyHandle,
    /// Front eye on the chassis, seat on the axle, shackle on the chassis and
    /// rear eye on the rear half.
    points: [Vec3; 4],
}

/// World points of one leaf spring for drawing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LeafPoints {
    pub eye: Vec3,
    pub seat: Vec3,
    pub rear_eye: Vec3,
    pub shackle: Vec3,
    /// Forward direction of the axle's clamp.
    pub along: Vec3,
}

impl LeafAxle {
    /// Lengths of the front and of the rear half.
    fn halves(&self) -> [Real; 2] {
        [
            self.eye.distance(self.seat),
            self.shackle[1].distance(self.seat),
        ]
    }

    /// Takes the springs and dampers that give each wheel `rates` while both
    /// move together, with the axle upright under load.
    pub fn with_wheel_rates(mut self, rates: WheelRates) -> Result<Self> {
        let [front, rear] = self.halves();
        // Shares of the halves whose moments on the axle cancel.
        let share = [rear / (front + rear), front / (front + rear)];
        // A leaning shackle presses along the leaves, which makes them softer.
        let hang = self.shackle[0] - self.shackle[1];
        if hang.y <= 0.0 {
            return Err(Error::Build("the shackle must hang from the body".into()));
        }
        let press = -rates.load * share[1] * hang.x / hang.y;
        let rate = rates.rate + press * (1.0 / front + 1.0 / rear);
        self.bending = [
            rate * share[0] * front * front,
            rate * share[1] * rear * rear,
        ];
        self.load = rates.load;
        let ratio = self.motion_ratio(0.0)?;
        let damping = rates.damping / (ratio * ratio);
        let [down, up] = rates.travel;
        self.damper = Coil {
            rate: 0.0,
            free_length: 0.0,
            bump: damping,
            rebound: damping,
            lengths: [self.at(up)?.spring_length, self.at(-down)?.spring_length],
            stop_rate: STOP_RATE * rates.rate / (ratio * ratio),
            stop_damping: STOP_DAMPING * damping,
        };
        Ok(self)
    }

    /// The same with every point moved by `by`.
    pub fn moved(self, by: Vec3) -> Self {
        Self {
            eye: self.eye + by,
            seat: self.seat + by,
            shackle: self.shackle.map(|p| p + by),
            damper_body: self.damper_body + by,
            damper_axle: self.damper_axle + by,
            wheel: self.wheel.moved(by),
            ..self
        }
    }

    /// Adds the axle, springs, dampers and wheels to `chassis` in their rest position.
    pub fn insert(&self, world: &mut RigidWorld, chassis: BodyHandle) -> Result<LeafHandle> {
        self.damper.validate()?;
        self.at(0.0)?;
        let base = Base::new(world, chassis)?;
        let body = base.link();
        let ends = [self.wheel.centre, flip(self.wheel.centre)];
        let axle = Link::insert(world, base, &[Rod::new(ends[0], ends[1], self.axle_mass)])?;
        let [front, rear] = self.halves();
        // Angles by which the free halves would bend up to give the load at rest.
        let moment = self.load * front * rear / (front + rear);
        let bent = self.bending.map(|stiffness| moment / stiffness);
        let mut parts = vec![axle.body];
        let mut leaves = Vec::with_capacity(2);
        let mut closures = Vec::new();
        let mut rods = Vec::new();
        for right in [true, false] {
            let place = |v: Vec3| if right { v } else { flip(v) };
            let [eye, seat] = [self.eye, self.seat].map(place);
            let [hanger, rear_eye] = self.shackle.map(place);
            let half = 0.5 * self.leaf_mass;
            let fore = Link::insert(world, base, &[Rod::new(eye, seat, half)])?;
            let scene = &mut world.scene;
            // The right half carries the axle in the joint tree; the left one closes it.
            let clamp = if right {
                connect(scene, [&body, &fore], eye, JointType::Revolute, Vec3::Z)?;
                connect(scene, [&fore, &axle], seat, JointType::Ball, Vec3::X)?
            } else {
                closures.push(close_ball(scene, [&body, &fore], eye)?);
                connect(scene, [&axle, &fore], seat, JointType::Ball, Vec3::X)?
            };
            let side = if right { -1.0 } else { 1.0 };
            let twist = servo(self.twisting, 0.0, Real::INFINITY);
            let bend = JointMotor {
                target_position: side * bent[0],
                ..servo(self.bending[0], 0.0, Real::INFINITY)
            };
            scene.set_joint_motor(clamp, JointAxis::AngX, twist)?;
            scene.set_joint_motor(clamp, JointAxis::AngZ, bend)?;
            let aft = Link::insert(world, base, &[Rod::new(seat, rear_eye, half)])?;
            let scene = &mut world.scene;
            let clamp = connect(scene, [&axle, &aft], seat, JointType::Revolute, Vec3::Z)?;
            let bend = JointMotor {
                target_position: -bent[1],
                ..servo(self.bending[1], 0.0, Real::INFINITY)
            };
            scene.set_joint_motor(clamp, JointAxis::AngX, bend)?;
            rods.push(add_rod(scene, [&body, &aft], [hanger, rear_eye])?);
            parts.extend([fore.body, aft.body]);
            leaves.push(LeafParts {
                chassis,
                axle: axle.body,
                rear: aft.body,
                points: [eye, axle.local(seat), hanger, aft.local(rear_eye)],
            });
        }
        let mut corner = |right: bool| -> Result<Corner> {
            let place = |v: Vec3| if right { v } else { flip(v) };
            let wheel = if right {
                self.wheel
            } else {
                self.wheel.mirrored()
            };
            let (body, spin, tread) = add_wheel(world, base, &axle, &wheel)?;
            let ends = [self.damper_body, self.damper_axle].map(place);
            let spring = add_spring(world, base, &axle, ends, self.damper)?;
            let mut added = if right { parts.clone() } else { Vec::new() };
            added.push(body);
            Ok(Corner {
                chassis,
                arms: Vec::new(),
                parts: added,
                carrier: axle.body,
                upright: axle.body,
                wheel: body,
                steer: None,
                spin,
                spring,
                tread,
                rest: Rest {
                    wheel,
                    arms: Vec::new(),
                    kingpin: [Vec3::ZERO, axle.local(wheel.centre)],
                    closures: if right { closures.clone() } else { Vec::new() },
                    rods: if right { rods.clone() } else { Vec::new() },
                },
            })
        };
        Ok(LeafHandle {
            corners: [corner(true)?, corner(false)?],
            axle: axle.body,
            leaves: [leaves[0], leaves[1]],
        })
    }
}

impl LeafHandle {
    /// Points of the right and of the left spring.
    pub fn points(&self, world: &RigidWorld) -> Result<[LeafPoints; 2]> {
        let mut out = [LeafPoints::default(); 2];
        for (points, leaf) in out.iter_mut().zip(&self.leaves) {
            let scene = &world.scene;
            let [chassis, axle, rear] = [
                scene.body_pose(leaf.chassis)?,
                scene.body_pose(leaf.axle)?,
                scene.body_pose(leaf.rear)?,
            ];
            let [eye, seat, hanger, rear_eye] = leaf.points;
            *points = LeafPoints {
                eye: chassis.transform_point(eye),
                seat: axle.transform_point(seat),
                rear_eye: rear.transform_point(rear_eye),
                shackle: chassis.transform_point(hanger),
                along: axle.rotation * Vec3::X,
            };
        }
        Ok(out)
    }
}

/// Both wheels moving together on the front halves, with the axle upright.
impl Linkage for LeafAxle {
    fn wheel(&self) -> &WheelBody {
        &self.wheel
    }

    fn at(&self, travel: Real) -> Result<Stance> {
        let arm = self.seat - self.eye;
        let height = arm.y + travel;
        let ahead = arm.x * arm.x + arm.y * arm.y - height * height;
        if ahead <= 0.0 {
            return Err(Error::Build(
                "the suspension does not reach this travel".into(),
            ));
        }
        let shift = Vec3::new(arm.x.signum() * ahead.sqrt() - arm.x, travel, 0.0);
        let foot = self.damper_axle + shift;
        Ok(Stance::new(
            Transform::from_translation(shift),
            &self.wheel,
            foot.distance(self.damper_body),
        ))
    }
}
