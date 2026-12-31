//! Toothed wheels that drive each other by contact: involute spur teeth, spherical-involute
//! bevel teeth, their colliders and their drawing.

use crate::harness::prelude::*;
use molla_core::{Pack, Unpack};
use molla_math::SpatialVector;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{ColliderDesc, JointEquality};
use molla_sim::{CoefficientCombineRule, FrictionCoefficients, JointTargetMode};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Spring (N/m) and damper (N s/m) of one contact point between teeth.
pub const STIFFNESS: f64 = 5.0e5;
pub const DAMPING: f64 = 100.0;
/// Density a gear blank is weighed with (kg/m^3).
pub const DENSITY: f64 = 300.0;
pub const GRAVITY: f64 = 9.81;

/// Cut shared by the spur gears of one train: module, pressure angle, arc taken off each flank
/// at the pitch circle, half width along the shaft and fineness of the flanks.
#[derive(Clone, Copy)]
pub struct Spur {
    pub module: f64,
    pub pressure: f64,
    pub slack: f64,
    pub face: f64,
    /// Facets along the flank of an external tooth, and slices of an internal one.
    pub steps: [usize; 2],
}

impl Spur {
    pub const fn pitch(&self, teeth: usize) -> f64 {
        0.5 * self.module * teeth as f64
    }

    /// Half angle of an external involute tooth at radius `rho`, thinned by `slack` metres of
    /// arc on each flank at the pitch circle.
    pub fn half_angle(&self, teeth: usize, rho: f64, slack: f64) -> f64 {
        let involute = |a: f64| a.tan() - a;
        let r = self.pitch(teeth);
        let base = r * self.pressure.cos();
        let at = (base / rho.max(base)).acos();
        0.5 * PI / teeth as f64 - slack / r + involute(self.pressure) - involute(at)
    }

    /// Outline of a tooth as radius and half-angle pairs, cut into convex slices.
    pub fn slices(&self, teeth: usize, internal: bool) -> Vec<Vec<(f64, f64)>> {
        let [steps, rings] = self.steps;
        let r = self.pitch(teeth);
        if internal {
            let (tip, root) = (r - 0.9 * self.module, r + 1.3 * self.module);
            let at = |i: usize| {
                let rho = tip + (root - tip) * i as f64 / rings as f64;
                let gap = self.half_angle(teeth, rho, -self.slack);
                (rho, PI / teeth as f64 - gap)
            };
            (0..rings).map(|i| vec![at(i), at(i + 1)]).collect()
        } else {
            let (root, tip) = (r - 1.25 * self.module, r + self.module);
            let at = |i: usize| {
                let rho = root + (tip - root) * i as f64 / steps as f64;
                (rho, self.half_angle(teeth, rho, self.slack))
            };
            vec![(0..=steps).map(at).collect()]
        }
    }

    /// Convex prisms of every tooth of a gear about the Z axis in the layer `z`, tooth 0
    /// centred on the angle `phase`.
    pub fn prisms(&self, teeth: usize, phase: f64, z: f64, internal: bool) -> Vec<Vec<Vec3>> {
        let slices = self.slices(teeth, internal);
        let mut parts = Vec::new();
        for k in 0..teeth {
            let middle = phase + TAU * k as f64 / teeth as f64;
            for slice in &slices {
                let at = |rho: f64, a: f64| Vec3::new(a.cos() * rho, a.sin() * rho, 0.0);
                let outline = outline(slice, middle, at);
                parts.push(
                    [z - self.face, z + self.face]
                        .iter()
                        .flat_map(|&z| outline.iter().map(move |p| p.with_z(z)))
                        .collect(),
                );
            }
        }
        parts
    }

    fn base(&self, gear: Toothed) -> f64 {
        self.pitch(gear.teeth) * self.pressure.cos()
    }

    /// Length of the line of action from the pitch point to the tip of `gear` (m).
    fn beyond_pitch(&self, gear: Toothed) -> f64 {
        let r = self.pitch(gear.teeth);
        let tip = r + self.module * if gear.internal { -0.9 } else { 1.0 };
        let base = self.base(gear);
        ((tip * tip - base * base).sqrt() - r * self.pressure.sin()).abs()
    }

    /// Facets of the involute part of a flank; the sag is a length (m).
    pub fn facets(&self, gear: Toothed) -> Facets {
        let half = |rho: f64| {
            if gear.internal {
                PI / gear.teeth as f64 - self.half_angle(gear.teeth, rho, -self.slack)
            } else {
                self.half_angle(gear.teeth, rho, self.slack)
            }
        };
        let at = |rho: f64| Vec3::new(half(rho).cos(), half(rho).sin(), 0.0) * rho;
        let slices = self.slices(gear.teeth, gear.internal);
        let ends = slices.iter().flat_map(|s| s.windows(2));
        let base = self.base(gear);
        let curved: Vec<_> = ends
            .map(|w| [w[0].0.max(base), w[1].0])
            .filter(|[low, high]| low < high)
            .collect();
        let chords: Vec<_> = curved
            .iter()
            .map(|&[low, high]| (at(high) - at(low)).normalize())
            .collect();
        let sag = curved.iter().zip(&chords).map(|(&[low, high], chord)| {
            let middle = at(0.5 * (low + high)) - at(low);
            middle.cross(*chord).length()
        });
        let turn = chords.windows(2).map(|c| c[0].angle_between(c[1]));
        Facets {
            sag: sag.fold(0.0, f64::max),
            turn: turn.fold(0.0, f64::max),
        }
    }

    /// See [`Bevel::lag`].
    pub fn lag(&self, gear: Toothed, mate: Toothed, torque: f64) -> f64 {
        let base = self.base(gear);
        let play = 2.0 * self.slack / self.pitch(gear.teeth);
        let facets = (self.facets(gear).sag + self.facets(mate).sag) / base;
        play + facets + 2.0 * torque / (STIFFNESS * base * base)
    }

    /// See [`Bevel::ripple`].
    pub fn ripple(&self, gear: Toothed, mate: Toothed) -> f64 {
        let turn = 0.5 * self.facets(gear).turn.max(self.facets(mate).turn);
        let away = self.beyond_pitch(gear).max(self.beyond_pitch(mate));
        turn * away * (1.0 / self.base(gear) + 1.0 / self.base(mate))
    }

    /// See [`Bevel::passing_loss`].
    pub fn passing_loss(&self, gear: Toothed, torque: f64) -> f64 {
        (torque / self.base(gear)).powi(2) / STIFFNESS
    }
}

/// A spur gear, with its teeth on the inside of a ring when `internal`.
#[derive(Clone, Copy)]
pub struct Toothed {
    pub teeth: usize,
    pub internal: bool,
}

pub const fn external(teeth: usize) -> Toothed {
    Toothed {
        teeth,
        internal: false,
    }
}

pub const fn internal(teeth: usize) -> Toothed {
    Toothed {
        teeth,
        internal: true,
    }
}

/// Hold the speed of `joint` at `target` with `gain` times the difference, up to `limit`.
pub fn drive(
    world: &mut RigidWorld,
    joint: JointHandle,
    target: f64,
    [gain, limit]: [f64; 2],
) -> Result<()> {
    let motor = JointMotor {
        mode: JointTargetMode::Velocity,
        target_velocity: target,
        damping: gain,
        max_force: limit,
        ..Default::default()
    };
    Ok(world.scene.set_joint_motor(joint, JointAxis::AngX, motor)?)
}

/// Mean effort of the drive of `joint` over the last world step.
pub fn effort(world: &RigidWorld, joint: JointHandle) -> Result<f64> {
    let joint = world.scene.joint_index(joint).ok_or("joint")?;
    let dof = world.scene.model().joint_dof_offset.host()?[joint.index()] as usize;
    let efforts = world.solver.joint_efforts();
    Ok(efforts.get(dof).map_or(0.0, |e| e.drive))
}

/// Smooth rise from 0 to 1 between two times.
pub fn ease(time: f64, [from, to]: [f64; 2]) -> f64 {
    let s = ((time - from) / (to - from)).clamp(0.0, 1.0);
    s * s * (3.0 - 2.0 * s)
}

/// Points along one flank of a tooth and back along the other.
pub fn outline(slice: &[(f64, f64)], middle: f64, at: impl Fn(f64, f64) -> Vec3) -> Vec<Vec3> {
    let up = slice.iter().map(|&(rho, half)| at(rho, middle - half));
    let down = slice
        .iter()
        .rev()
        .map(|&(rho, half)| at(rho, middle + half));
    up.chain(down).collect()
}

/// Straight bevel gear with spherical-involute teeth. Its own frame has the axis along +Z and
/// the apex of its pitch cone at the origin.
#[derive(Clone, Copy)]
pub struct Bevel {
    pub teeth: usize,
    /// Angle of the pitch cone from the axis (rad).
    pub cone: f64,
    /// Distances of the inner and outer ends of the teeth from the apex (m).
    pub reach: [f64; 2],
    pub pressure: f64,
    /// Arc taken off each flank at the outer pitch circle (m).
    pub slack: f64,
}

/// Flat facets that stand in for a curved flank.
#[derive(Clone, Copy, Debug)]
pub struct Facets {
    /// Deepest a facet lies below the flank, as an angle at the apex (rad).
    pub sag: f64,
    /// Largest turn from one facet to the next (rad).
    pub turn: f64,
}

impl Bevel {
    /// Facets along the involute part of a flank.
    const STEPS: usize = 16;

    /// Two gears on crossing shafts at a right angle, with a common apex.
    pub fn pair(teeth: [usize; 2], reach: [f64; 2], pressure: f64, slack: f64) -> [Self; 2] {
        let cone = (teeth[0] as f64).atan2(teeth[1] as f64);
        [(teeth[0], cone), (teeth[1], FRAC_PI_2 - cone)].map(|(teeth, cone)| Self {
            teeth,
            cone,
            reach,
            pressure,
            slack,
        })
    }

    /// Outer pitch radius (m).
    pub fn pitch(&self) -> f64 {
        self.reach[1] * self.cone.sin()
    }

    /// Radius of the base circle at the inner end of the teeth (m).
    pub fn inner_base(&self) -> f64 {
        self.reach[0] * self.base().sin()
    }

    /// Outer module over the outer cone distance: the addendum as an angle (rad).
    fn addendum(&self) -> f64 {
        2.0 * self.cone.sin() / self.teeth as f64
    }

    pub fn tip(&self) -> f64 {
        self.cone + self.addendum()
    }

    pub fn root(&self) -> f64 {
        self.cone - 1.25 * self.addendum()
    }

    /// Angle of the base cone from the axis.
    fn base(&self) -> f64 {
        (self.cone.sin() * self.pressure.cos()).asin()
    }

    /// Arc of the great circle rolled off the base cone where the flank is `theta` from the
    /// axis.
    fn rolled(&self, theta: f64) -> f64 {
        (theta.cos() / self.base().cos()).min(1.0).acos()
    }

    /// Angle around the axis the flank has moved from its start on the base cone.
    fn wound(&self, rolled: f64) -> f64 {
        let s = self.base().sin();
        rolled / s - rolled.sin().atan2(s * rolled.cos())
    }

    /// Angle from the axis and half angle around it of the flank after `rolled`.
    fn flank(&self, rolled: f64) -> (f64, f64) {
        let theta = (self.base().cos() * rolled.cos()).acos();
        let middle = 0.5 * PI / self.teeth as f64 - self.slack / self.pitch();
        let at_pitch = self.wound(self.rolled(self.cone));
        (theta, middle + at_pitch - self.wound(rolled))
    }

    /// Outline of a tooth from root to tip as angles from the axis and around it.
    pub fn profile(&self) -> Vec<(f64, f64)> {
        let (first, last) = (self.rolled(self.root()), self.rolled(self.tip()));
        let step = (last - first) / Self::STEPS as f64;
        let flank = (0..=Self::STEPS).map(|i| self.flank(first + step * i as f64));
        let foot = (self.root() < self.base()).then(|| (self.root(), self.flank(0.0).1));
        foot.into_iter().chain(flank).collect()
    }

    pub fn facets(&self) -> Facets {
        let (first, last) = (self.rolled(self.root()), self.rolled(self.tip()));
        let step = (last - first) / Self::STEPS as f64;
        let at = |i: f64| {
            let (theta, half) = self.flank(first + step * i);
            polar(theta, half)
        };
        let normal = |i: usize| at(i as f64).cross(at(i as f64 + 1.0)).normalize();
        let mut facets = Facets {
            sag: 0.0,
            turn: 0.0,
        };
        for i in 0..Self::STEPS {
            let middle = at(i as f64 + 0.5).dot(normal(i)).abs();
            facets.sag = facets.sag.max(middle);
            if i > 0 {
                facets.turn = facets.turn.max(normal(i).angle_between(normal(i - 1)));
            }
        }
        facets
    }

    /// Convex body of every tooth in the frame `seat` puts the gear in, tooth 0 centred on the
    /// angle `phase`.
    pub fn prisms(&self, phase: f64, seat: Transform) -> Vec<Vec<Vec3>> {
        let profile = self.profile();
        (0..self.teeth)
            .map(|k| {
                let middle = phase + TAU * k as f64 / self.teeth as f64;
                let outline = outline(&profile, middle, polar);
                self.reach
                    .iter()
                    .flat_map(|&reach| {
                        let ends = outline.iter().map(move |&p| p * reach);
                        ends.map(|p| seat.transform_point(p))
                    })
                    .collect()
            })
            .collect()
    }

    /// Blank that carries the teeth, as a closed ring of radius and height along the axis.
    pub fn blank(&self, bore: f64, back: f64) -> [[f64; 2]; 4] {
        let [inner, outer] = self.reach;
        let (sin, cos) = self.root().sin_cos();
        [
            [bore, inner * cos],
            [inner * sin, inner * cos],
            [outer * sin, outer * cos],
            [bore, (outer * cos).max(inner * cos + back)],
        ]
    }

    /// Mass and moments of the pitch cone's disc about its own centre.
    pub fn weight(&self) -> (f64, Vec3) {
        let r = 0.5 * (self.reach[0] + self.reach[1]) * self.cone.sin();
        let width = (self.reach[1] - self.reach[0]) * self.cone.cos().max(0.5);
        disc(r, width)
    }

    /// Height of the middle of the teeth along the axis.
    pub fn centre(&self) -> f64 {
        0.5 * (self.reach[0] + self.reach[1]) * self.cone.cos()
    }

    /// Length of the line of action from the pitch point to the tip, as an angle at the apex.
    fn beyond_pitch(&self) -> f64 {
        self.rolled(self.tip()) - self.rolled(self.cone)
    }

    /// Largest angle this gear can stand off from where `mate` puts it (rad): half the play
    /// between the teeth, both facets below their flanks, and twice the spring travel of one
    /// contact point at the inner end under `torque` on one tooth.
    pub fn lag(&self, mate: &Self, torque: f64) -> f64 {
        let play = (self.slack + mate.slack) / self.pitch();
        let facets = (self.facets().sag + mate.facets().sag) / self.base().sin();
        play + facets + 2.0 * torque / (STIFFNESS * self.inner_base().powi(2))
    }

    /// Largest relative departure of the torque ratio with `mate` from the teeth at one instant.
    /// A facet turned by `n` from the flank turns the line of force by `n` about the contact,
    /// up to `d` from the pitch point, and changes the lever arms `b` by `n d / b` in opposite
    /// directions.
    pub fn ripple(&self, mate: &Self) -> f64 {
        let turn = 0.5 * self.facets().turn.max(mate.facets().turn);
        let away = self.beyond_pitch().max(mate.beyond_pitch());
        turn * away * (1.0 / self.base().sin() + 1.0 / mate.base().sin())
    }

    /// Energy one tooth pair can take up and lose while it passes under `torque` (J): the work
    /// of the spring of one contact point, once stored and once damped away.
    pub fn passing_loss(&self, torque: f64) -> f64 {
        (torque / self.inner_base()).powi(2) / STIFFNESS
    }

    /// Mean number of tooth pairs that carry the load at once, for a mesh with `mate`.
    #[cfg(test)]
    fn overlap(&self, mate: &Self) -> f64 {
        let arc = self.beyond_pitch() + mate.beyond_pitch();
        arc / (TAU / self.teeth as f64 * self.base().sin())
    }

    /// Room between the start of this flank and the tip of `mate`, as an angle at the apex.
    #[cfg(test)]
    fn undercut_room(&self, mate: &Self) -> f64 {
        self.rolled(self.cone) - mate.beyond_pitch()
    }
}

/// Unit vector `theta` from the Z axis and `phi` around it.
fn polar(theta: f64, phi: f64) -> Vec3 {
    let (sin, cos) = theta.sin_cos();
    Vec3::new(sin * phi.cos(), sin * phi.sin(), cos)
}

/// Mass and moments of a solid disc about its centre, its axis along Z.
pub fn disc(radius: f64, width: f64) -> (f64, Vec3) {
    let mass = DENSITY * PI * radius * radius * width;
    let axial = 0.5 * mass * radius * radius;
    (mass, Vec3::new(0.6 * axial, 0.6 * axial, axial))
}

/// Turn that lays the Z axis of a gear along `axis`.
pub fn along(axis: Vec3) -> Quat {
    Quat::from_rotation_arc(Vec3::Z, axis)
}

/// Phase that turns a tooth of a gear on `axis` towards `toward`, or a gap with `gap`.
pub fn phase(teeth: usize, axis: Vec3, toward: Vec3, gap: bool) -> f64 {
    let d = along(axis).inverse() * toward;
    d.y.atan2(d.x) + if gap { PI / teeth as f64 } else { 0.0 }
}

/// Frictionless teeth: see [`rough_teeth`].
pub fn teeth(
    world: &mut RigidWorld,
    body: BodyHandle,
    parts: &[Vec<Vec3>],
    group: u32,
) -> Result<()> {
    rough_teeth(world, body, parts, group, 0.0)
}

/// Collider of the convex `parts` on `body`, touching only its own `group`.
pub fn rough_teeth(
    world: &mut RigidWorld,
    body: BodyHandle,
    parts: &[Vec<Vec3>],
    group: u32,
    friction: f64,
) -> Result<()> {
    let mut desc = ColliderDesc::new(ColliderGeometry::ConvexParts(parts.to_vec()));
    desc.parent = Some(body);
    desc.memberships = group;
    desc.filter = group;
    desc.contact_material.stiffness = STIFFNESS;
    desc.contact_material.damping = DAMPING;
    desc.contact_material.friction = Some(FrictionCoefficients::uniform(friction));
    desc.contact_material.friction_combine = CoefficientCombineRule::Max;
    world.scene.insert_collider(desc)?;
    Ok(())
}

/// Weight on a rope that winds on a drum of a wheel. The joint coupling only moves the weight
/// along. Its pull and its inertia act on the wheel, which makes the two one rigid drive.
pub struct Rope {
    pub mass: f64,
    /// Half size of the weight and radius of the drum (m).
    pub half: Vec3,
    pub drum: f64,
}

impl Rope {
    /// Moments that the weight adds to a wheel with its axis along Z.
    pub fn inertia(&self) -> Vec3 {
        Vec3::new(0.5, 0.5, 1.0) * (self.mass * self.drum * self.drum)
    }

    /// Torque of the weight on the wheel (N m).
    pub fn load(&self) -> f64 {
        self.mass * GRAVITY * self.drum
    }

    /// Weight at `at`, which moves along `way` as `hinge` turns `wheel` about `axis`.
    pub fn hang(
        &self,
        world: &mut RigidWorld,
        (wheel, hinge): (BodyHandle, JointHandle),
        axis: Vec3,
        at: Vec3,
        way: Vec3,
    ) -> Result<BodyHandle> {
        let pose = Transform::from_translation(at);
        let inertia = rigid::box_inertia(self.mass, self.half);
        let weight = rigid::body(world, pose, self.mass, inertia)?;
        let slide = rigid::joint(world, None, weight, JointType::Prismatic, at, way)?;
        let equality = JointEquality {
            driver: hinge,
            polycoef: [0.0, self.drum, 0.0, 0.0, 0.0],
        };
        world.scene.set_joint_equality(slide, Some(equality))?;
        let pull = axis * (self.load() * way.dot(Vec3::NEG_Y));
        let pull = SpatialVector::new(Vec3::ZERO, pull);
        world.scene.add_body_wrench(wheel, pull)?;
        Ok(weight)
    }
}

/// How close a weight comes to free fall. Below one its rope stays taut.
#[derive(Clone, Copy, Default)]
pub struct Fall {
    rate: f64,
    worst: f64,
}

impl Fall {
    /// Takes the speed of the weight downwards after a step of length `h`.
    pub fn follow(&mut self, speed: f64, h: f64) {
        self.worst = self.worst.max((speed - self.rate) / (h * GRAVITY));
        self.rate = speed;
    }

    pub fn check(&self, name: &str) -> Check {
        let name = format!("{name}rope taut: weight's fall over free fall");
        Check::at_most(name, self.worst, 1.0, "")
    }
}

/// Torque times time that frictionless contacts gave `body` about `axis` through `at` in the last
/// world step (N m s).
pub fn contact_twist(world: &RigidWorld, body: BodyHandle, at: Vec3, axis: Vec3) -> f64 {
    let mut twist = 0.0;
    for pair in world.contact_pairs() {
        let sign = match pair.bodies {
            [_, Some(b)] if b == body => 1.0,
            [Some(a), _] if a == body => -1.0,
            _ => continue,
        };
        for contact in &pair.points {
            let push = contact.normal * (sign * contact.normal_impulse);
            twist += (contact.point - at).cross(push).dot(axis);
        }
    }
    twist
}

/// Angle a body has turned about a fixed world axis, followed from step to step.
#[derive(Clone, Copy)]
pub struct Shaft {
    pub body: BodyHandle,
    axis: Vec3,
    last: Quat,
    pub angle: f64,
}

impl Shaft {
    pub fn new(world: &RigidWorld, body: BodyHandle, axis: Vec3) -> Result<Self> {
        Ok(Self {
            body,
            axis,
            last: world.scene.body_pose(body)?.rotation,
            angle: 0.0,
        })
    }

    /// Adds the turn since the last call and returns it.
    pub fn follow(&mut self, world: &RigidWorld) -> Result<f64> {
        let now = world.scene.body_pose(self.body)?.rotation;
        let turn = now * self.last.inverse();
        let sign = if turn.w < 0.0 { -1.0 } else { 1.0 };
        let sine = Vec3::new(turn.x, turn.y, turn.z).dot(self.axis);
        let step = 2.0 * (sign * sine).atan2(sign * turn.w);
        self.last = now;
        self.angle += step;
        Ok(step)
    }

    #[allow(dead_code)]
    pub fn save(&self, pack: &mut Pack) {
        let q = self.last;
        pack.reals(&[q.x, q.y, q.z, q.w, self.angle]);
    }

    #[allow(dead_code)]
    pub fn restore(&mut self, unpack: &mut Unpack) -> Result<()> {
        let [x, y, z, w, angle] = unpack.reals()?;
        self.last = Quat { x, y, z, w };
        self.angle = angle;
        Ok(())
    }

    pub fn rate(&self, world: &RigidWorld) -> f64 {
        let velocity = world.scene.body_velocity(self.body);
        velocity.map_or(f64::NAN, |v| v.angular.dot(self.axis))
    }
}

/// Body with its first half of points on one face and the rest on the other.
pub fn prism(canvas: &mut Canvas, pose: Transform, points: &[Vec3], color: Color32) {
    let world: Vec<Vec3> = points.iter().map(|&p| pose.transform_point(p)).collect();
    let (a, b) = world.split_at(world.len() / 2);
    let inside = world.iter().copied().sum::<Vec3>() / world.len() as f64;
    let n = a.len();
    for i in 0..n {
        let j = (i + 1) % n;
        canvas.quad([a[i], a[j], b[j], b[i]], inside, color);
    }
    for i in 0..n / 2 - 1 {
        let (p, q) = (n - 1 - i, n - 2 - i);
        canvas.quad([a[i], a[i + 1], a[q], a[p]], inside, color);
        canvas.quad([b[i], b[i + 1], b[q], b[p]], inside, color);
    }
    if n % 2 == 1 {
        let m = n / 2;
        for face in [a, b] {
            let [p, q, r] = [m - 1, m, m + 1].map(|i| face[i]);
            canvas.quad([p, q, q.midpoint(r), r], inside, color);
        }
    }
}

/// Ring about the Z axis of `pose` with a convex section of radius and height pairs.
pub fn lathe(canvas: &mut Canvas, pose: Transform, section: &[[f64; 2]], color: Color32) {
    let sides = 72;
    let n = section.len();
    let at = |[r, z]: [f64; 2], k: usize| {
        let a = TAU * k as f64 / sides as f64 + FRAC_PI_2;
        pose.transform_point(Vec3::new(a.cos() * r, a.sin() * r, z))
    };
    let mean = section
        .iter()
        .fold([0.0; 2], |m, p| [m[0] + p[0], m[1] + p[1]])
        .map(|v| v / n as f64);
    for i in 0..sides {
        let inside = (at(mean, i) + at(mean, i + 1)) * 0.5;
        for k in 0..n {
            let (p, q) = (section[k], section[(k + 1) % n]);
            canvas.quad(
                [at(p, i), at(p, i + 1), at(q, i + 1), at(q, i)],
                inside,
                color,
            );
        }
    }
}

/// Flat ring between two radii in the layer `z` +- `half` of `pose`.
pub fn band(
    canvas: &mut Canvas,
    pose: Transform,
    [inner, outer]: [f64; 2],
    [z, half]: [f64; 2],
    color: Color32,
) {
    let (low, high) = (z - half, z + half);
    let section = [[inner, low], [outer, low], [outer, high], [inner, high]];
    lathe(canvas, pose, &section, color);
}

/// Spokes from radius `from` to `to` in the plane `z` of `pose`; the first has its own colour.
pub fn spokes(
    canvas: &mut Canvas,
    pose: Transform,
    count: usize,
    [from, to]: [f64; 2],
    [z, wide, thick]: [f64; 3],
    colours: [Color32; 2],
) {
    for i in 0..count {
        let turn = Quat::from_rotation_z(TAU * i as f64 / count as f64);
        let at = Vec3::new(0.5 * (from + to), 0.0, z);
        canvas.cuboid(
            pose.compose(&Transform::new(turn * at, turn)),
            Vec3::new(0.5 * (to - from), wide, thick),
            colours[usize::from(i == 0)],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRESSURE: f64 = 25.0 * PI / 180.0;

    fn pairs() -> [[Bevel; 2]; 2] {
        [([10, 16], [0.2, 0.3]), ([12, 36], [0.42, 0.56])]
            .map(|(teeth, reach)| Bevel::pair(teeth, reach, PRESSURE, 0.0))
    }

    #[test]
    fn bevel_pairs_share_a_pitch_line_and_a_base_pitch() {
        for [a, b] in pairs() {
            assert!((a.cone + b.cone - FRAC_PI_2).abs() < 1e-12);
            let ratio = a.pitch() / b.pitch();
            assert!((ratio - a.teeth as f64 / b.teeth as f64).abs() < 1e-12);
            let pitch = |g: &Bevel| g.base().sin() * TAU / g.teeth as f64;
            assert!((pitch(&a) - pitch(&b)).abs() < 1e-12);
        }
    }

    #[test]
    fn bevel_tooth_and_gap_are_equal_on_the_pitch_cone() {
        for gear in pairs().as_flattened() {
            let (theta, half) = gear.flank(gear.rolled(gear.cone));
            assert!((theta - gear.cone).abs() < 1e-12);
            assert!((half - 0.5 * PI / gear.teeth as f64).abs() < 1e-12);
            assert!(gear.profile().last().unwrap().1 > 0.0, "tip has a width");
        }
    }

    #[test]
    fn more_than_one_pair_of_bevel_teeth_carries_and_none_undercuts() {
        for [a, b] in pairs() {
            assert!(a.overlap(&b) > 1.2, "{}", a.overlap(&b));
            assert!((a.overlap(&b) - b.overlap(&a)).abs() < 1e-9);
            assert!(a.undercut_room(&b) > 0.0 && b.undercut_room(&a) > 0.0);
        }
    }

    /// Two mating flanks touch at one point of the great circle tangent to both base cones, at
    /// every angle, when the gears turn in the ratio of their teeth.
    #[test]
    fn bevel_flanks_are_conjugate() {
        for [a, b] in pairs() {
            let (at_a, at_b) = (a.rolled(a.cone), b.rolled(b.cone));
            for shift in [-0.06, -0.02, 0.0, 0.03, 0.07] {
                let turn = |g: &Bevel| shift / g.base().sin();
                let (ta, ha) = a.flank(at_a + shift);
                let (tb, hb) = b.flank(at_b - shift);
                // Gear a on +Z with its tooth's leading flank, gear b on +X, meshing between.
                let half = |g: &Bevel| 0.5 * PI / g.teeth as f64;
                let on_a = polar(ta, ha - half(&a) + turn(&a));
                let p = polar(tb, hb - half(&b) - turn(&b));
                let on_b = Vec3::new(p.z, -p.y, p.x);
                assert!((on_a - on_b).length() < 1e-12, "{shift}: {on_a} {on_b}");
            }
        }
    }

    #[test]
    fn facets_stay_close_to_the_flank() {
        for gear in pairs().as_flattened() {
            let facets = gear.facets();
            assert!(facets.sag > 0.0 && facets.sag < 2e-3 * gear.addendum());
            assert!(facets.turn > 0.0 && facets.turn < 0.12, "{facets:?}");
        }
    }

    #[test]
    fn bevel_teeth_are_convex() {
        for gear in pairs().as_flattened() {
            let profile = gear.profile();
            let points = outline(&profile, 0.0, polar);
            let n = points.len();
            for i in 0..n {
                let side = points[i].cross(points[(i + 1) % n]);
                for p in &points {
                    assert!(side.dot(*p) > -1e-12, "{} teeth, edge {i}", gear.teeth);
                }
            }
        }
    }

    #[test]
    fn a_shaft_counts_more_than_a_turn() {
        let mut world = RigidWorld::new().unwrap();
        let axis = Vec3::new(0.6, 0.0, 0.8);
        let pose = |a: f64| Transform::new(Vec3::Y, Quat::from_axis_angle(axis, a));
        let body = rigid::body(&mut world, pose(0.0), 1.0, Vec3::ONE).unwrap();
        let mut shaft = Shaft::new(&world, body, axis).unwrap();
        for i in 1..=40 {
            world
                .scene
                .set_body_pose(body, pose(-0.3 * i as f64))
                .unwrap();
            shaft.follow(&world).unwrap();
        }
        assert!((shaft.angle + 12.0).abs() < 1e-9);
    }
}
