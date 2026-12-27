//! The humanoid: 1.5 m, 50 kg, 17 driven joints. X forward, Y up, Z to its right.

use molla_core::{BodyId, Result};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::{
    BodyParams, ContactMaterial, Control, JointTargetMode, Model, ModelBuilder, SolImp, SolRef,
};

/// Driven joints, and bodies with the pelvis.
pub const JOINTS: usize = 17;
pub const BODIES: usize = JOINTS + 1;
/// Coordinates and rates ahead of the driven joints: those of the free pelvis.
pub const ROOT_Q: usize = 7;
pub const ROOT_V: usize = 6;

/// First joint of the left leg, the right leg, the waist and the arms.
pub const LEGS: [usize; 2] = [0, 6];
pub const WAIST: usize = 12;
pub const ARMS: [usize; 2] = [13, 15];
/// Body of each foot, shin and thigh, left then right.
pub const FEET: [usize; 2] = [6, 12];
pub const SHINS: [usize; 2] = [4, 10];
pub const THIGHS: [usize; 2] = [3, 9];
pub const TORSO: usize = 13;

const HIP_SIDE: Real = 0.095;
const THIGH: Real = 0.34;
const SHIN: Real = 0.33;
/// Height of the ankle over the sole (m).
pub const ANKLE: Real = 0.07;
/// Pelvis height over the soles in the home posture (m).
pub const STAND: Real = 0.06 + (THIGH + SHIN) * 0.968_912_4 + ANKLE;

/// One driven hinge and the motor in it.
#[derive(Clone, Copy)]
pub struct Hinge {
    pub parent: usize,
    pub at: Vec3,
    pub axis: Vec3,
    pub range: [Real; 2],
    pub home: Real,
    /// Largest torque (N m) and speed without load (rad/s).
    pub torque: Real,
    pub speed: Real,
    pub stiffness: Real,
    pub damping: Real,
    pub rotor: Real,
}

const fn hinge(parent: usize, at: Vec3, axis: Vec3, range: [Real; 2], home: Real) -> Hinge {
    Hinge {
        parent,
        at,
        axis,
        range,
        home,
        torque: 0.0,
        speed: 0.0,
        stiffness: 0.0,
        damping: 0.0,
        rotor: 0.0,
    }
}

impl Hinge {
    const fn motor(self, torque: Real, speed: Real, gains: [Real; 2], rotor: Real) -> Self {
        Self {
            torque,
            speed,
            stiffness: gains[0],
            damping: gains[1],
            rotor,
            ..self
        }
    }
}

/// Six joints of one leg; `s` is -1 on the left and 1 on the right. Positive angles bend the
/// hip and knee, lift the toes and turn the leg outwards.
const fn leg(first: usize, s: Real) -> [Hinge; 6] {
    let (out, turn) = (Vec3::new(-s, 0.0, 0.0), Vec3::new(0.0, -s, 0.0));
    let o = Vec3::ZERO;
    [
        hinge(
            0,
            Vec3::new(0.0, -0.06, s * HIP_SIDE),
            Vec3::Z,
            [-0.7, 1.9],
            0.25,
        )
        .motor(150.0, 20.0, [150.0, 6.0], 0.04),
        hinge(first + 1, o, out, [-0.35, 0.7], 0.0).motor(140.0, 20.0, [150.0, 6.0], 0.04),
        hinge(first + 2, o, turn, [-0.5, 0.8], 0.0).motor(90.0, 25.0, [100.0, 4.0], 0.02),
        hinge(
            first + 3,
            Vec3::new(0.0, -THIGH, 0.0),
            Vec3::NEG_Z,
            [0.0, 2.3],
            0.5,
        )
        .motor(200.0, 20.0, [200.0, 7.0], 0.05),
        hinge(
            first + 4,
            Vec3::new(0.0, -SHIN, 0.0),
            Vec3::Z,
            [-0.9, 0.6],
            0.25,
        )
        .motor(70.0, 25.0, [60.0, 3.0], 0.015),
        hinge(first + 5, o, out, [-0.4, 0.4], 0.0).motor(40.0, 25.0, [40.0, 2.0], 0.01),
    ]
}

const fn arm(first: usize, s: Real) -> [Hinge; 2] {
    let shoulder = Vec3::new(0.0, 0.33, s * 0.20);
    [
        hinge(TORSO, shoulder, Vec3::Z, [-1.4, 1.8], 0.0).motor(40.0, 20.0, [40.0, 2.0], 0.01),
        hinge(
            first + 1,
            Vec3::new(0.0, -0.24, s * 0.02),
            Vec3::Z,
            [0.0, 2.2],
            0.6,
        )
        .motor(40.0, 20.0, [40.0, 2.0], 0.01),
    ]
}

const LEFT: [Hinge; 6] = leg(LEGS[0], -1.0);
const RIGHT: [Hinge; 6] = leg(LEGS[1], 1.0);
const LEFT_ARM: [Hinge; 2] = arm(ARMS[0], -1.0);
const RIGHT_ARM: [Hinge; 2] = arm(ARMS[1], 1.0);
const SPINE: Hinge = hinge(0, Vec3::new(0.0, 0.08, 0.0), Vec3::Y, [-0.8, 0.8], 0.0).motor(
    100.0,
    20.0,
    [150.0, 6.0],
    0.03,
);

pub const HINGES: [Hinge; JOINTS] = [
    LEFT[0],
    LEFT[1],
    LEFT[2],
    LEFT[3],
    LEFT[4],
    LEFT[5],
    RIGHT[0],
    RIGHT[1],
    RIGHT[2],
    RIGHT[3],
    RIGHT[4],
    RIGHT[5],
    SPINE,
    LEFT_ARM[0],
    LEFT_ARM[1],
    RIGHT_ARM[0],
    RIGHT_ARM[1],
];

/// The joint on the other side of joint `j`, and the sign its angle takes in a mirror.
pub const fn mirror(j: usize) -> (usize, f32) {
    match j {
        0..6 => (j + 6, 1.0),
        6..12 => (j - 6, 1.0),
        WAIST => (j, -1.0),
        13 | 14 => (j + 2, 1.0),
        _ => (j - 2, 1.0),
    }
}

/// Mass (kg), centre and full size (m) of the box that stands for each body's inertia.
const MASSES: [(Real, [Real; 3], [Real; 3]); BODIES] = {
    let hip = (1.3, [0.0, 0.0, 0.0], [0.10, 0.10, 0.10]);
    let thigh = (4.2, [0.0, -0.15, 0.0], [0.13, 0.32, 0.12]);
    let shin = (2.7, [0.0, -0.14, 0.0], [0.10, 0.30, 0.10]);
    let ankle = (0.3, [0.0, 0.0, 0.0], [0.06, 0.06, 0.06]);
    let foot = (0.9, [0.035, -0.04, 0.0], [0.23, 0.05, 0.10]);
    let upper = (1.9, [0.0, -0.11, 0.0], [0.08, 0.24, 0.08]);
    let lower = (1.4, [0.0, -0.11, 0.0], [0.07, 0.24, 0.07]);
    [
        (6.0, [0.0, 0.0, 0.0], [0.16, 0.15, 0.26]),
        hip,
        hip,
        thigh,
        shin,
        ankle,
        foot,
        hip,
        hip,
        thigh,
        shin,
        ankle,
        foot,
        (16.0, [0.0, 0.22, 0.0], [0.18, 0.48, 0.30]),
        upper,
        lower,
        upper,
        lower,
    ]
};

/// Round part of a body that touches the terrain.
#[derive(Clone, Copy)]
pub struct Part {
    pub body: usize,
    pub a: Vec3,
    pub b: Vec3,
    pub radius: Real,
}

const fn part(body: usize, a: [Real; 3], b: [Real; 3], radius: Real) -> Part {
    Part {
        body,
        a: Vec3::new(a[0], a[1], a[2]),
        b: Vec3::new(b[0], b[1], b[2]),
        radius,
    }
}

/// Edge rounding of the soles (m), and the ends of their two long edges in the foot frame.
pub const SOLE: Real = 0.025;
const HEEL: Real = -0.055;
const TOE: Real = 0.125;
const HALF: Real = 0.022;

const fn edge(foot: usize, z: Real) -> Part {
    let y = SOLE - ANKLE;
    part(foot, [HEEL, y, z], [TOE, y, z], SOLE)
}

/// Parts in touch with the terrain; the first four are the long edges of the soles.
pub const PARTS: [Part; 15] = [
    edge(FEET[0], -HALF),
    edge(FEET[0], HALF),
    edge(FEET[1], -HALF),
    edge(FEET[1], HALF),
    part(SHINS[0], [0.0, -0.02, 0.0], [0.0, -0.26, 0.0], 0.045),
    part(SHINS[1], [0.0, -0.02, 0.0], [0.0, -0.26, 0.0], 0.045),
    part(THIGHS[0], [0.0, -0.05, 0.0], [0.0, -0.26, 0.0], 0.060),
    part(THIGHS[1], [0.0, -0.05, 0.0], [0.0, -0.26, 0.0], 0.060),
    part(0, [0.0, 0.0, -0.06], [0.0, 0.0, 0.06], 0.080),
    part(TORSO, [0.0, 0.12, 0.0], [0.0, 0.28, 0.0], 0.120),
    part(TORSO, [0.0, 0.52, 0.0], [0.0, 0.53, 0.0], 0.095),
    part(14, [0.0, 0.0, 0.0], [0.0, -0.22, -0.02], 0.045),
    part(16, [0.0, 0.0, 0.0], [0.0, -0.22, 0.02], 0.045),
    part(15, [0.0, 0.0, 0.0], [0.0, -0.22, 0.0], 0.038),
    part(17, [0.0, 0.0, 0.0], [0.0, -0.22, 0.0], 0.038),
];

/// Pairs of parts of the two legs that push each other apart, with feet as one capsule each.
pub const BETWEEN_LEGS: [(Part, Part); 5] = {
    let y = SOLE - ANKLE;
    let left = part(FEET[0], [HEEL, y, 0.0], [TOE, y, 0.0], HALF + SOLE);
    let right = part(FEET[1], [HEEL, y, 0.0], [TOE, y, 0.0], HALF + SOLE);
    [
        (left, right),
        (PARTS[4], PARTS[5]),
        (PARTS[6], PARTS[7]),
        (left, PARTS[5]),
        (PARTS[4], right),
    ]
};

/// Time in which an overlap with the ground settles (s).
const SETTLE: Real = 0.01;
/// Share of a contact's motion the ground takes up, from touch to 1 mm of overlap.
const FIRM: SolImp = SolImp {
    dmin: 0.95,
    dmax: 0.99,
    width: 0.001,
    midpoint: 0.5,
    power: 2.0,
};
/// Shape whose material all contacts of the robot take.
pub const SURFACE: u32 = 0;

/// Mass of the robot (kg).
#[cfg(test)]
pub fn mass() -> Real {
    MASSES.iter().map(|m| m.0).sum()
}

/// The robot as a model of one free tree, in the home posture with its soles at height 0.
pub fn model() -> Result<Model> {
    let mut b = ModelBuilder::new();
    let mut places = [Vec3::ZERO; BODIES];
    let mut bodies = [BodyId::NONE; BODIES];
    for k in 0..BODIES {
        if k > 0 {
            places[k] = places[HINGES[k - 1].parent] + HINGES[k - 1].at;
        }
        let (mass, centre, size) = MASSES[k];
        let square = size.map(|s| s * s * mass / 12.0);
        let spin = Vec3::new(
            square[1] + square[2],
            square[0] + square[2],
            square[0] + square[1],
        );
        bodies[k] = b.add_body(BodyParams {
            com: Vec3::from_array(centre),
            ..BodyParams::new()
                .with_mass(mass)
                .with_inertia(Mat3::from_diagonal(spin))
                .with_pose(Transform::from_translation(places[k]))
        });
    }
    let id = Transform::IDENTITY;
    b.add_joint_free(BodyId::NONE, bodies[0], id, id)?;
    for (k, h) in HINGES.iter().enumerate() {
        let frame = Transform::from_translation(h.at);
        let joint = b.add_joint_revolute(bodies[h.parent], bodies[k + 1], frame, id, h.axis)?;
        b.set_joint_limits(joint, &[h.range[0]], &[h.range[1]])?;
        b.set_joint_armature(joint, &[h.rotor])?;
    }
    let sole = b.add_shape_sphere(bodies[FEET[0]], SOLE, id)?;
    b.set_shape_contact_material(
        sole,
        ContactMaterial {
            solref: SolRef::new(SETTLE, 1.0),
            solimp: FIRM,
            ..ContactMaterial::default()
        },
    )?;
    b.build()
}

/// Position servos of all joints, holding the home posture.
pub fn control(model: &Model) -> Result<Control> {
    let mut control = Control::for_model(model);
    for (k, h) in HINGES.iter().enumerate() {
        let d = ROOT_V + k;
        control.joint_target_mode.host_mut()?[d] = JointTargetMode::Position as u32;
        control.joint_target_pos.host_mut()?[d] = h.home;
        control.joint_target_kp.host_mut()?[d] = h.stiffness;
        control.joint_target_kd.host_mut()?[d] = h.damping;
        control.joint_motor_max_force.host_mut()?[d] = h.torque;
    }
    Ok(control)
}

/// Largest torque of motor `h` at speed `rate` in the direction it pushes: full up to half of
/// its free speed, then falling to nothing.
pub fn ceiling(h: &Hinge, rate: Real) -> Real {
    h.torque * (2.0 * (1.0 - rate / h.speed)).clamp(0.0, 1.0)
}

/// Coordinates of the robot in the home posture at `at`, facing `yaw`.
pub fn home(at: Vec3, yaw: Real) -> Vec<Real> {
    let r = Quat::from_rotation_y(yaw);
    let mut q = vec![at.x, at.y, at.z, r.x, r.y, r.z, r.w];
    q.extend(HINGES.iter().map(|h| h.home));
    q
}
