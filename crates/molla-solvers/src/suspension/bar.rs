//! Anti-roll bar: a torsion spring across the car with a drop link to each side.

use super::*;

/// Anti-roll bar given by its right half; the left one is its mirror image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AntiRollBar {
    /// Where the bar bends into its lever, on the hinge line across the body.
    pub bend: Vec3,
    /// End of the lever, upper end of the drop link.
    pub lever: Vec3,
    /// Lower end of the drop link on the suspension's lowest arm or axle.
    pub foot: Vec3,
    /// Torque per twist between both ends (N·m/rad).
    pub stiffness: Real,
    /// Torque per twisting speed (N·m·s/rad).
    pub damping: Real,
    pub mass: Real,
}

/// An [`AntiRollBar`] in a world.
#[derive(Clone, Debug)]
pub struct BarHandle {
    /// Right and left half.
    pub halves: [BodyHandle; 2],
    /// Joint in the middle that carries the torsion spring.
    pub twist: JointHandle,
    stiffness: Real,
    outline: [[Vec3; 3]; 2],
    links: [(JointHandle, Real); 2],
}

/// State of an anti-roll bar.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BarReading {
    /// Twist of the left end against the right end (rad).
    pub twist: Real,
    /// Torque in the bar (N·m), mean over the last step.
    pub torque: Real,
    /// Energy in the bar (J).
    pub energy: Real,
    /// Largest error of a drop link's length (m).
    pub gap: Real,
}

impl AntiRollBar {
    /// The same with every point moved by `by`.
    pub fn moved(self, by: Vec3) -> Self {
        Self {
            bend: self.bend + by,
            lever: self.lever + by,
            foot: self.foot + by,
            ..self
        }
    }

    /// Hangs the bar between the right and the left wheel, both at rest.
    pub fn insert(&self, world: &mut RigidWorld, corners: [&Corner; 2]) -> Result<BarHandle> {
        let base = Base::new(world, corners[0].chassis)?;
        let middle = self.bend * Vec3::new(1.0, 1.0, 0.0);
        let half = 0.5 * self.mass;
        let (tube, arm) = (middle.distance(self.bend), self.bend.distance(self.lever));
        let share = |length: Real| half * length / (tube + arm);
        let mut links = Vec::with_capacity(2);
        for place in [|v: Vec3| v, flip] {
            let rods = [
                Rod::new(middle, place(self.bend), share(tube)),
                Rod::new(place(self.bend), place(self.lever), share(arm)),
            ];
            links.push(Link::insert(world, base, &rods)?);
        }
        let [right, left] = [links[0], links[1]];
        let hinge = JointType::Revolute;
        let scene = &mut world.scene;
        connect(scene, [&base.link(), &right], middle, hinge, Vec3::Z)?;
        let twist = connect(scene, [&right, &left], middle, hinge, Vec3::Z)?;
        let spring = servo(self.stiffness, self.damping, Real::INFINITY);
        scene.set_joint_motor(twist, JointAxis::AngX, spring)?;
        let mut drop = |link: &Link, corner: &Corner, ends: [Vec3; 2]| {
            let arm = corner.arms.first().copied().unwrap_or(corner.carrier);
            let arm = Link::existing(world, base, arm)?;
            add_rod(&mut world.scene, [link, &arm], ends)
        };
        let ends = [self.lever, self.foot];
        Ok(BarHandle {
            halves: [right.body, left.body],
            twist,
            stiffness: self.stiffness,
            outline: [
                [middle, self.bend, self.lever].map(|p| right.local(p)),
                [middle, self.bend, self.lever].map(|p| left.local(flip(p))),
            ],
            links: [
                drop(&right, corners[0], ends)?,
                drop(&left, corners[1], ends.map(flip))?,
            ],
        })
    }
}

impl BarHandle {
    pub fn reading(&self, world: &RigidWorld) -> Result<BarReading> {
        let [twist, _, torque] = hinge(world, self.twist)?;
        let mut gap: Real = 0.0;
        for (joint, length) in self.links {
            let [a, b] = anchors(&world.scene, joint)?;
            gap = gap.max((a.distance(b) - length).abs());
        }
        Ok(BarReading {
            twist,
            torque,
            energy: 0.5 * self.stiffness * twist * twist,
            gap,
        })
    }

    /// World points of each half (middle, bend, lever end) and of each drop link.
    pub fn points(&self, world: &RigidWorld) -> Result<([[Vec3; 3]; 2], [[Vec3; 2]; 2])> {
        let mut halves = self.outline;
        for (points, &body) in halves.iter_mut().zip(&self.halves) {
            let pose = world.scene.body_pose(body)?;
            *points = points.map(|p| pose.transform_point(p));
        }
        let [right, left] = self.links.map(|(joint, _)| anchors(&world.scene, joint));
        Ok((halves, [right?, left?]))
    }
}
