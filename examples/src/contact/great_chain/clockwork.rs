//! A pendulum clock held by an arm on the cam. Once the arm falls, the clock lets its weight
//! down by one step with every swing.

use super::worm_cam::{self, CAM};
use super::{ALUMINIUM, STEEL, made};
use crate::harness::prelude::*;
use crate::harness::rigid::{Part, Solid};
use crate::joints::gears::{GRAVITY, Shaft, band, drive, prism, spokes, teeth};
use crate::joints::pendulum_clock::{
    BALL, DEPTH, Escapement, FRICTION, HALF, LENGTH, MASS, REST, START, TEETH, WHEEL, WHEEL_INERTIA,
};
use molla_core::{Pack, Unpack};
use molla_sim::runtime::ColliderDesc;
use molla_solvers::coupling::{add_wrench, body_state};
use std::f64::consts::TAU;

const ESCAPE: u32 = 1 << 11;
/// Arm from the pendulum's axis to the cam: its length, the radius of its tip and its plane.
const ARM: f64 = 0.45;
const TIP: f64 = 0.008;
const ROD: f64 = 0.009;
const ARM_ROD: f64 = 0.007;
/// Ball that balances the arm, this far on the other side of the axis.
const BALANCE: f64 = 0.12;
/// Weight, half its size, and the drum its rope runs off.
pub const WEIGHT: f64 = 0.51;
pub const HALF_WEIGHT: Vec3 = Vec3::new(0.03, 0.05, 0.03);
const DRUM: f64 = 0.06;
const BEHIND: f64 = -0.06;
/// Spring and damper of the rope (N/m, N s/m).
const ROPE: [f64; 2] = [2500.0, 6.0];
/// Pulley the rope runs over: its distance to the left of the wheel and its radius.
const PULLEY: [f64; 2] = [-0.42, 0.03];
/// Middle of the weight at the start, seen from the pendulum's axis.
pub const WEIGHT_AT: Vec3 = Vec3::new(PULLEY[0] - PULLEY[1], -0.43, BEHIND);

pub struct Clockwork {
    pub anchor: BodyHandle,
    pub wheel: Shaft,
    pub weight: Option<BodyHandle>,
    pub swing: Shaft,
    /// Mass of the weight (kg).
    mass: f64,
    place: Transform,
    parts: [Vec<Vec<Vec3>>; 2],
    /// Pull of the rope in the running step (N), and its largest value.
    pub pull: f64,
    loads: Vec<(BodyHandle, Vec3, Vec3)>,
}

/// Where the axis of the cam lies, seen from the pendulum's axis, for the arm to rest on it.
pub fn cam_axis() -> Vec3 {
    let tip = Quat::from_rotation_z(START) * Vec3::X * ARM;
    tip.with_z(0.0) - Vec3::Y * (TIP + worm_cam::RIM)
}

/// Radius of the steel ball that balances the arm about the pendulum's axis.
fn balance() -> f64 {
    let arm = Solid::Cylinder(ARM_ROD, 0.5 * (ARM + BALANCE)).volume() * ALUMINIUM;
    let ball = arm * 0.5 * (ARM - BALANCE) / BALANCE;
    (ball / (STEEL * Solid::Ball(1.0).volume())).cbrt()
}

/// Arms of the anchor about the pendulum's axis: poses and half extents.
fn anchor_arms() -> [(Transform, Vec3); 2] {
    let [inner, outer] = Escapement::faces();
    let middle = 0.5 * (inner + outer);
    [(-1.0, outer), (1.0, inner)].map(|(side, face)| {
        let end = Escapement::seen(Escapement::tip(face, side)) + side * 0.8 * REST;
        let turn = Quat::from_rotation_z(end);
        let pose = Transform::new(turn * Vec3::X * (0.5 * middle), turn);
        (pose, Vec3::new(0.5 * middle, 0.013, HALF * 0.9))
    })
}

/// Bob, rod, arm with its ball, and anchor, seen from the middle of the bob.
fn pendulum_parts() -> Vec<Part> {
    let front = |x: f64, y: f64| Vec3::new(x, y, worm_cam::FRONT);
    let bob = Part {
        pose: Transform::from_translation(front(0.0, 0.0)),
        solid: Solid::Ball(BALL),
        mass: MASS,
    };
    let rod = Transform::from_translation(front(0.0, 0.5 * LENGTH));
    let arm = Transform::new(
        front(0.5 * (ARM - BALANCE), LENGTH),
        Quat::from_rotation_z(0.25 * TAU),
    );
    let ball = Transform::from_translation(front(-BALANCE, LENGTH));
    let up = Transform::from_translation(Vec3::Y * LENGTH);
    let mut parts = vec![
        bob,
        made(rod, Solid::Cylinder(ROD, 0.5 * LENGTH), ALUMINIUM),
        made(
            arm,
            Solid::Cylinder(ARM_ROD, 0.5 * (ARM + BALANCE)),
            ALUMINIUM,
        ),
        made(ball, Solid::Ball(balance()), STEEL),
    ];
    for (pose, half) in anchor_arms() {
        parts.push(made(up.compose(&pose), Solid::Box(half), ALUMINIUM));
    }
    parts
}

fn wheel_axis() -> Vec3 {
    Vec3::NEG_Y * Escapement::apart()
}

/// The clock with its pendulum's axis at `place`, along Z; without `weighted` its rope is bare.
#[allow(dead_code)]
pub fn add(world: &mut RigidWorld, place: Transform, weighted: bool) -> Result<Clockwork> {
    let mass = if weighted { WEIGHT } else { 0.0 };
    add_with(world, place, mass, worm_cam::RUB)
}

/// [`add`] with a weight of `mass`, none at zero, and the friction `rub` of the arm on the cam.
pub fn add_with(
    world: &mut RigidWorld,
    place: Transform,
    mass: f64,
    rub: f64,
) -> Result<Clockwork> {
    let lean = Quat::from_rotation_z(START);
    let pose = place.compose(&Transform::new(lean * Vec3::NEG_Y * LENGTH, lean));
    let anchor = rigid::body_of(world, pose, &pendulum_parts())?;
    let axis = place.rotation * Vec3::Z;
    let hinge = rigid::joint(
        world,
        None,
        anchor,
        JointType::Revolute,
        place.position,
        axis,
    )?;
    drive(world, hinge, 0.0, [FRICTION, f64::INFINITY])?;
    let pallets = Escapement::pallets();
    let lifted: Vec<Vec<Vec3>> = pallets
        .iter()
        .map(|part| part.iter().map(|&p| p + Vec3::Y * LENGTH).collect())
        .collect();
    teeth(world, anchor, &lifted, ESCAPE)?;
    let mut tip = ColliderDesc::new(ColliderGeometry::Capsule {
        radius: TIP,
        half_height: 0.012,
    });
    tip.parent = Some(anchor);
    tip.pose = Transform::new(
        Vec3::new(ARM, LENGTH, worm_cam::FRONT),
        Quat::from_rotation_x(0.25 * TAU),
    );
    tip.memberships = CAM;
    tip.filter = CAM;
    tip.friction = rub;
    world.scene.insert_collider(tip)?;

    let pose = place.compose(&Transform::from_translation(wheel_axis()));
    let inertia = Vec3::new(0.5, 0.5, 1.0) * WHEEL_INERTIA;
    let wheel = rigid::body(world, pose, 0.2, inertia)?;
    let cogs = Escapement::wheel();
    teeth(world, wheel, &cogs, ESCAPE)?;
    rigid::joint(
        world,
        None,
        wheel,
        JointType::Revolute,
        pose.position,
        -axis,
    )?;

    let weight = if mass > 0.0 {
        let at = place.transform_point(WEIGHT_AT);
        let inertia = rigid::box_inertia(mass, HALF_WEIGHT);
        let body = rigid::body(world, Transform::new(at, place.rotation), mass, inertia)?;
        rigid::joint(world, None, body, JointType::Prismatic, at, Vec3::NEG_Y)?;
        let shape = ColliderGeometry::Cuboid {
            half_extents: HALF_WEIGHT,
        };
        rigid::collider(world, body, shape, 0.1, 0.0)?;
        Some(body)
    } else {
        None
    };
    Ok(Clockwork {
        anchor,
        wheel: Shaft::new(world, wheel, -axis)?,
        weight,
        mass,
        swing: Shaft::new(world, anchor, axis)?,
        place,
        parts: [pallets, cogs],
        pull: 0.0,
        loads: Vec::new(),
    })
}

impl Clockwork {
    /// Angle of the pendulum from the vertical (rad).
    pub fn angle(&self) -> f64 {
        START + self.swing.angle
    }

    /// Whether the arm has just dropped off the cam's edge; true again on later swings.
    pub fn off_the_cam(&self) -> bool {
        self.angle() < 0.95 * START
    }

    /// How far the tip of the arm is below its place on the cam (m).
    pub fn dropped(&self) -> f64 {
        ARM * (START - self.angle())
    }

    /// How far the weight has come down (m).
    pub fn sunk(&self, world: &RigidWorld) -> f64 {
        let start = self.place.transform_point(WEIGHT_AT).y;
        let pose = self.weight.and_then(|w| world.scene.body_pose(w).ok());
        pose.map_or(0.0, |p| start - p.position.y)
    }

    /// Ticks of the wheel so far: it moves on by half a tooth with each.
    pub fn ticks(&self) -> f64 {
        2.0 * self.wheel.angle * TEETH as f64 / TAU
    }

    /// Puts the pull of the rope on the weight and on the wheel.
    pub fn load(&mut self, world: &mut RigidWorld) -> Result<()> {
        self.swing.follow(world)?;
        self.wheel.follow(world)?;
        self.loads.clear();
        let Some(weight) = self.weight else {
            return Ok(());
        };
        let fall = -body_state(world, weight)?.linear_velocity.y;
        let stretch = self.sunk(world) - DRUM * self.wheel.angle + self.mass * GRAVITY / ROPE[0];
        let rate = fall - DRUM * self.wheel.rate(world);
        self.pull = (ROPE[0] * stretch + ROPE[1] * rate).max(0.0);
        let turn = self.place.rotation * Vec3::NEG_Z * (self.pull * DRUM);
        self.loads = vec![
            (weight, Vec3::Y * self.pull, Vec3::ZERO),
            (self.wheel.body, Vec3::ZERO, turn),
        ];
        for &(body, force, torque) in &self.loads {
            add_wrench(world, body, force, torque)?;
        }
        Ok(())
    }

    /// Takes the loads of [`Clockwork::load`] off again.
    pub fn unload(&mut self, world: &mut RigidWorld) -> Result<()> {
        for (body, force, torque) in self.loads.drain(..) {
            add_wrench(world, body, -force, -torque)?;
        }
        Ok(())
    }

    /// What the clock keeps beside its bodies, taken between two steps.
    #[allow(dead_code)]
    pub fn save(&self) -> Result<Vec<u8>> {
        let mut pack = Pack::new();
        self.swing.save(&mut pack);
        self.wheel.save(&mut pack);
        pack.reals(&[self.pull]);
        Ok(pack.finish())
    }

    #[allow(dead_code)]
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut unpack = Unpack::new(saved);
        self.swing.restore(&mut unpack)?;
        self.wheel.restore(&mut unpack)?;
        [self.pull] = unpack.reals()?;
        Ok(unpack.end()?)
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let at = |body: BodyHandle| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        let seat = |p: Vec3| self.place.transform_point(p);
        let bob = at(self.anchor);
        let hub = bob.compose(&Transform::from_translation(Vec3::Y * LENGTH));
        for part in &self.parts[0] {
            prism(canvas, hub, part, palette::CORAL);
        }
        for (arm, half) in anchor_arms() {
            canvas.cuboid(hub.compose(&arm), half, palette::CORAL);
        }
        band(canvas, hub, [0.0, 0.026], [0.0, HALF], palette::CORAL);
        let rod = |y: f64| hub.transform_point(Vec3::new(0.0, y, worm_cam::FRONT));
        canvas.cylinder(rod(0.0), rod(-LENGTH), ROD, palette::CORAL);
        canvas.ball(rod(-LENGTH), BALL, palette::CORAL);
        let end = |x: f64, z: f64| hub.transform_point(Vec3::new(x, 0.0, z));
        let front = worm_cam::FRONT;
        canvas.capsule(
            end(-BALANCE, front),
            end(ARM, front),
            ARM_ROD,
            palette::CORAL,
        );
        canvas.ball(end(-BALANCE, front), balance(), palette::ROSE);
        canvas.cylinder(
            end(ARM, front - 0.016),
            end(ARM, front + 0.016),
            TIP,
            palette::ROSE,
        );
        canvas.cylinder(
            end(0.0, -0.12),
            end(0.0, front + 0.012),
            0.012,
            palette::IVORY,
        );

        let wheel = at(self.wheel.body);
        for (k, part) in self.parts[1].iter().enumerate() {
            let color = if k == 0 { palette::ROSE } else { palette::TEAL };
            prism(canvas, wheel, part, color);
        }
        let foot = WHEEL - DEPTH;
        band(
            canvas,
            wheel,
            [foot - 0.018, foot + 0.003],
            [0.0, HALF],
            palette::TEAL,
        );
        let entry = Escapement::tip(Escapement::faces()[1], -1.0) + 0.1;
        let turn = Transform::new(Vec3::ZERO, Quat::from_rotation_z(entry));
        let colours = [palette::TEAL, palette::ROSE];
        spokes(
            canvas,
            wheel.compose(&turn),
            5,
            [0.02, foot - 0.015],
            [0.0, 0.009, 0.008],
            colours,
        );
        band(canvas, wheel, [0.0, DRUM], [BEHIND, 0.02], palette::AMBER);
        let axle = |z: f64| seat(wheel_axis().with_z(z));
        canvas.cylinder(axle(-0.12), axle(0.03), 0.008, palette::IVORY);

        let mut beam = |a: Vec3, b: Vec3| canvas.cylinder(a, b, 0.014, palette::STEEL);
        let [left, right] = [PULLEY[0], 0.18];
        for y in [0.0, wheel_axis().y] {
            let end = |x: f64| seat(Vec3::new(x, y, -0.12));
            beam(end(left), end(right));
        }
        for x in [left, right] {
            let top = seat(Vec3::new(x, 0.02, -0.12));
            beam(top.with_y(0.0), top);
        }

        let [x, r] = PULLEY;
        let low = wheel_axis().y - DRUM;
        let hub = Vec3::new(x, low - r, BEHIND);
        let line = |canvas: &mut Canvas, a: Vec3, b: Vec3| {
            canvas.cylinder(seat(a), seat(b), 0.0035, palette::GRAPHITE);
        };
        line(
            canvas,
            Vec3::new(0.0, low, BEHIND),
            Vec3::new(x, low, BEHIND),
        );
        let turn = self.place.rotation;
        band(
            canvas,
            Transform::new(seat(hub), turn),
            [0.0, r],
            [0.0, 0.01],
            palette::AMBER,
        );
        canvas.cylinder(
            seat(hub.with_z(-0.12)),
            seat(hub.with_z(-0.04)),
            0.008,
            palette::IVORY,
        );
        if let Some(weight) = self.weight {
            let pose = at(weight);
            let top = pose.position + Vec3::Y * HALF_WEIGHT.y;
            canvas.cylinder(top, top.with_y(seat(hub).y), 0.0035, palette::GRAPHITE);
            canvas.cuboid(pose, HALF_WEIGHT, palette::AMBER);
        }
    }
}

/// Smallest swing with which a tooth still gets off the pallets (rad).
#[cfg(test)]
pub fn least_swing() -> f64 {
    crate::joints::pendulum_clock::LIFT - Escapement::unlock()
}
