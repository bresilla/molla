//! The hand as bodies, joints and skin in a rigid world, and the things it handles.

use super::skeleton::{FINGERS, FLESH, Finger, PALM_AT, PALM_HALF, RUBBER, THUMB, hand};
use crate::harness::prelude::*;
use crate::robots::kit::{self, Slot};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderHandle};
use molla_sim::{
    BodyParams, CoefficientCombineRule, ColliderMass, ContactMaterial, MassProperties,
};

/// Collision groups.
pub const THING: u32 = 2;
pub const SKIN: u32 = 4;
pub const BONE: u32 = 8;

/// Radius of the balls that make up the skin (m).
const BEAD: f64 = 0.005;
/// Pressing stiffness (N/m) and damping (N s/m) of one skin patch.
pub const SOFT: f64 = 3000.0;
const DAMP: f64 = 6.0;
pub const SKIN_FRICTION: f64 = 1.0;

/// Slope of the forearm below the horizontal (rad).
pub const FOREARM: f64 = 0.90;
/// Wrist drives: slides along X, Z and Y, then roll about the forearm and pitch of the palm.
pub const DRIVES: usize = 5;
pub const DRIVE_LIMIT: [f64; DRIVES] = [60.0, 60.0, 80.0, 8.0, 8.0];

/// One touch sensor: a soft bead under the skin.
#[derive(Clone, Copy)]
pub struct Patch {
    /// Finger and bone it sits on; `None` for the palm.
    pub bone: Option<(usize, usize)>,
    /// Bead centre, point on the skin and outward direction in the bone's or palm's frame.
    pub bead: Vec3,
    pub skin: Vec3,
    pub out: Vec3,
    /// Place on the flat map of the hand: towards the thumb, towards the fingertips (m).
    pub flat: [f64; 2],
    pub size: f64,
}

/// Direction of a finger on the flat map, and where its first drawn bone starts.
pub fn lane(finger: usize) -> ([f64; 2], [f64; 2]) {
    match finger {
        THUMB => ([0.052, 0.026], [0.72, 0.69]),
        0 => ([0.034, 0.108], [0.10, 0.995]),
        1 => ([0.0115, 0.112], [0.02, 1.0]),
        2 => ([-0.0115, 0.108], [-0.04, 1.0]),
        _ => ([-0.034, 0.099], [-0.14, 0.99]),
    }
}

/// Every touch sensor of the hand.
pub fn patches(fingers: &[Finger; FINGERS]) -> Vec<Patch> {
    let mut out = Vec::new();
    for (f, finger) in fingers.iter().enumerate() {
        let (start, way) = lane(f);
        let side = [way[1], -way[0]];
        let mut along = 0.0;
        for (b, hinge) in finger.hinges.iter().enumerate() {
            let length = hinge.length;
            if length == 0.0 {
                continue;
            }
            let last = b + 1 == finger.count();
            let mut add = |x: f64, around: f64, lean: f64, size: f64| {
                let (s, c) = around.sin_cos();
                let (up, down) = lean.sin_cos();
                let normal = Vec3::new(up, -c * down, s * down);
                let axis = Vec3::X * x;
                let u = along + x + FLESH * lean;
                let v = -around * FLESH * (0.4 + 0.6 * down);
                out.push(Patch {
                    bone: Some((f, b)),
                    bead: axis + normal * (FLESH - BEAD),
                    skin: axis + normal * FLESH,
                    out: normal,
                    flat: [
                        start[0] + way[0] * u + side[0] * v,
                        start[1] + way[1] * u + side[1] * v,
                    ],
                    size,
                });
            };
            if last {
                for row in 0..4 {
                    for k in -3..=3 {
                        add(
                            length - 0.0038 * f64::from(row),
                            0.436 * f64::from(k),
                            0.0,
                            0.0017,
                        );
                    }
                }
                for k in -2..=2 {
                    add(length, 0.52 * f64::from(k), 0.47, 0.0017);
                }
                for k in -1..=1 {
                    add(length, 0.85 * f64::from(k), 0.94, 0.0017);
                }
            } else if f != THUMB || b > 1 {
                let rows = ((length - 0.012) / 0.0068) as usize;
                for row in 0..rows {
                    let x = 0.5 * length + 0.0068 * (row as f64 - 0.5 * (rows as f64 - 1.0));
                    for k in -1..=1 {
                        add(x, 0.75 * f64::from(k), 0.0, 0.0026);
                    }
                }
            }
            along += length;
        }
    }
    for i in 0..7 {
        for k in 0..6 {
            let x = PALM_AT.x + 0.0118 * (f64::from(i) - 3.0);
            let z = 0.0130 * (f64::from(k) - 2.5);
            let skin = Vec3::new(x, -PALM_HALF.y - RUBBER, z);
            out.push(Patch {
                bone: None,
                bead: skin + Vec3::Y * BEAD,
                skin,
                out: Vec3::NEG_Y,
                flat: [-z, x],
                size: 0.0042,
            });
        }
    }
    out
}

fn material(stiffness: f64, damping: f64) -> ContactMaterial {
    ContactMaterial {
        stiffness,
        damping,
        friction_combine: CoefficientCombineRule::Min,
        ..Default::default()
    }
}

/// Bodies, joints and joint slots of one hand, together with its angles at the build.
pub struct Body {
    pub palm: BodyHandle,
    pub bones: Vec<Vec<BodyHandle>>,
    pub hinges: Vec<Vec<JointHandle>>,
    pub drives: Vec<JointHandle>,
    pub hinge_slots: Vec<Vec<Slot>>,
    pub drive_slots: Vec<Slot>,
    /// Collider of every patch, when the hand has skin.
    pub skin: Vec<ColliderHandle>,
    pub start: ([f64; DRIVES], Vec<Vec<f64>>),
}

/// Direction from the elbow to the wrist.
pub fn forearm() -> Vec3 {
    Vec3::new(FOREARM.cos(), -FOREARM.sin(), 0.0)
}

/// Palm frame in the world at the wrist drives `d`.
pub fn palm_pose(d: &[f64; DRIVES]) -> Transform {
    Transform::new(
        Vec3::new(d[0], d[2], d[1]),
        (Quat::from_axis_angle(forearm(), d[3]) * Quat::from_rotation_z(-d[4])).normalize(),
    )
}

fn rod_mass(mass: f64, length: f64) -> MassProperties {
    let round = 0.5 * mass * FLESH * FLESH;
    let long = mass * length * length / 12.0 + 0.5 * round;
    MassProperties {
        mass,
        local_com: Vec3::X * 0.5 * length,
        inertia: Mat3::from_diagonal(Vec3::new(round, long, long)),
    }
}

fn block_mass(mass: f64, at: Vec3, half: Vec3) -> MassProperties {
    MassProperties {
        mass,
        local_com: at,
        inertia: Mat3::from_diagonal(rigid::box_inertia(mass, half)),
    }
}

/// Insert the hand with its drives at `drives` and its hinges at `angles`; `skin` gives it
/// colliders.
pub fn insert(
    world: &mut RigidWorld,
    fingers: &[Finger; FINGERS],
    patches: &[Patch],
    drives: [f64; DRIVES],
    angles: &[Vec<f64>],
    skin: bool,
) -> Result<Body> {
    let add = |world: &mut RigidWorld, pose: Transform, mass: MassProperties| {
        world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(mass),
            ..Default::default()
        })
    };
    let palm_at = palm_pose(&drives);
    let wrist = palm_at.position;
    let arm = Transform::new(wrist, Quat::from_axis_angle(Vec3::Z, -FOREARM).normalize());
    let rolled = Quat::from_axis_angle(forearm(), drives[3]);
    let small = Vec3::splat(0.03);
    let stages = [
        (
            JointType::Prismatic,
            Vec3::X,
            arm,
            block_mass(0.3, Vec3::ZERO, small),
        ),
        (
            JointType::Prismatic,
            Vec3::Z,
            arm,
            block_mass(0.3, Vec3::ZERO, small),
        ),
        (
            JointType::Prismatic,
            Vec3::Y,
            arm,
            block_mass(0.8, Vec3::X * -0.12, Vec3::new(0.12, 0.03, 0.03)),
        ),
        (
            JointType::Revolute,
            forearm(),
            arm,
            block_mass(0.15, Vec3::ZERO, small),
        ),
        (
            JointType::Revolute,
            rolled * Vec3::NEG_Z,
            palm_at,
            block_mass(0.35, PALM_AT, PALM_HALF),
        ),
    ];
    let mut parent = None;
    let mut joints = Vec::new();
    for (kind, axis, pose, mass) in stages {
        let body = add(world, pose, mass)?;
        let joint = rigid::joint(world, parent, body, kind, wrist, axis)?;
        joints.push(joint);
        parent = Some(body);
    }
    for (&joint, armature) in joints[3..].iter().zip([4e-3, 4e-3]) {
        world
            .scene
            .set_joint_armature(joint, JointAxis::AngX, armature)?;
    }
    let palm = parent.ok_or("the hand has no palm")?;
    let bone_part = |world: &mut RigidWorld, body, pose, geometry| {
        kit::part(world, Some(body), pose, geometry, 0.3, (BONE, THING))
    };
    if skin {
        bone_part(
            world,
            palm,
            Transform::from_translation(PALM_AT),
            ColliderGeometry::Cuboid {
                half_extents: PALM_HALF,
            },
        )?;
    }
    let (mut bones, mut hinges) = (Vec::new(), Vec::new());
    for (finger, q) in fingers.iter().zip(angles) {
        let pose = finger.pose(q);
        let mut parent = palm;
        let (mut row, mut row_joints) = (Vec::new(), Vec::new());
        for (k, h) in finger.hinges.iter().enumerate() {
            let at = palm_at.compose(&pose.bones[k]);
            let body = add(world, at, rod_mass(h.mass, h.length.max(0.008)))?;
            let axis = palm_at.rotation * pose.axes[k];
            let joint = rigid::joint(
                world,
                Some(parent),
                body,
                JointType::Revolute,
                at.position,
                axis,
            )?;
            world
                .scene
                .set_joint_armature(joint, JointAxis::AngX, 5e-4)?;
            let limits = h.range.map(|a| a - q[k]);
            world
                .scene
                .set_joint_limits(joint, JointAxis::AngX, Some(limits))?;
            if skin && h.length > 0.0 {
                bone_part(
                    world,
                    body,
                    Transform::IDENTITY,
                    ColliderGeometry::CapsuleEndpoints {
                        a: Vec3::ZERO,
                        b: Vec3::X * h.length,
                        radius: FLESH - RUBBER,
                    },
                )?;
            }
            row.push(body);
            row_joints.push(joint);
            parent = body;
        }
        bones.push(row);
        hinges.push(row_joints);
    }
    let mut beads = Vec::new();
    if skin {
        for p in patches {
            let mut desc = ColliderDesc::new(ColliderGeometry::Ball { radius: BEAD });
            desc.parent = Some(p.bone.map_or(palm, |(f, b)| bones[f][b]));
            desc.pose = Transform::from_translation(p.bead);
            desc.friction = SKIN_FRICTION;
            desc.contact_material = material(SOFT, DAMP);
            desc.mass = ColliderMass::Mass(0.0);
            (desc.memberships, desc.filter) = (SKIN, THING);
            beads.push(world.scene.insert_collider(desc)?);
        }
    }
    Ok(Body {
        palm,
        bones,
        hinges,
        drives: joints,
        hinge_slots: Vec::new(),
        drive_slots: Vec::new(),
        skin: beads,
        start: (drives, angles.to_vec()),
    })
}

impl Body {
    /// Look up the joint offsets once everything is in the world.
    pub fn locate(&mut self, world: &RigidWorld) -> Result<()> {
        self.drive_slots = self
            .drives
            .iter()
            .map(|&j| kit::slot(world, j))
            .collect::<Result<_>>()?;
        self.hinge_slots = self
            .hinges
            .iter()
            .map(|row| row.iter().map(|&j| kit::slot(world, j)).collect())
            .collect::<Result<_>>()?;
        Ok(())
    }
}

/// Something to pick up: solids of revolution about the vertical, and a foot plate.
pub struct Thing {
    /// Radius, bottom and top of each round part, widest grip part last (m).
    pub rounds: Vec<[f64; 3]>,
    /// Arrow-shaped foot plate: its height, or none.
    pub arrow: Option<f64>,
    pub mass: Vec<f64>,
    pub friction: f64,
    pub from: Vec3,
    pub to: Vec3,
    /// Direction of the arrow at the start, as an angle from X towards Z (rad).
    pub heading: f64,
}

/// Corners of the arrow plate, seen from above, pointing along X.
pub const ARROW: [[f64; 2]; 5] = [
    [-0.024, -0.017],
    [0.012, -0.017],
    [0.032, 0.0],
    [0.012, 0.017],
    [-0.024, 0.017],
];

impl Thing {
    pub fn total(&self) -> f64 {
        self.mass.iter().sum()
    }

    /// Height of the lowest point of the foot above the floor.
    pub fn lowest(&self, pose: &Transform) -> f64 {
        let up = pose.rotation.inverse() * Vec3::Y;
        if self.arrow.is_some() {
            let corner = |&[x, z]: &[f64; 2]| up.dot(Vec3::new(x, 0.0, z));
            pose.position.y + ARROW.iter().map(corner).fold(f64::INFINITY, f64::min)
        } else {
            pose.position.y - self.rounds[0][0] * up.x.hypot(up.z)
        }
    }

    /// Distance of a point in the thing's frame from the surface of its round parts.
    pub fn distance(&self, p: Vec3) -> f64 {
        let r = p.x.hypot(p.z);
        self.rounds
            .iter()
            .map(|&[radius, low, high]| {
                let (a, b) = (r - radius, (low - p.y).max(p.y - high));
                a.max(0.0).hypot(b.max(0.0)) + a.max(b).min(0.0)
            })
            .fold(f64::INFINITY, f64::min)
    }

    pub fn insert(&self, world: &mut RigidWorld) -> Result<BodyHandle> {
        let pose = Transform::new(self.from, Quat::from_rotation_y(-self.heading));
        let body = world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            ..Default::default()
        })?;
        let mut parts = Vec::new();
        if let Some(height) = self.arrow {
            let points = ARROW
                .iter()
                .flat_map(|&[x, z]| [Vec3::new(x, 0.0, z), Vec3::new(x, height, z)])
                .collect();
            parts.push((Vec3::ZERO, ColliderGeometry::ConvexHull(points)));
        }
        for &[radius, low, high] in &self.rounds {
            parts.push((
                Vec3::Y * 0.5 * (low + high),
                ColliderGeometry::Cylinder {
                    half_height: 0.5 * (high - low),
                    radius,
                },
            ));
        }
        for ((at, geometry), &mass) in parts.into_iter().zip(&self.mass) {
            let mut desc = ColliderDesc::new(geometry);
            desc.parent = Some(body);
            desc.pose = Transform::from_translation(at);
            desc.friction = self.friction;
            desc.contact_material = material(SOFT, DAMP);
            desc.mass = ColliderMass::Mass(mass);
            (desc.memberships, desc.filter) = (THING, u32::MAX);
            world.scene.insert_collider(desc)?;
        }
        world.recompute_body_mass(body)?;
        Ok(body)
    }
}

/// How deep a patch's bead reaches into `thing` (m); negative while it is clear of it.
pub fn bite(thing: &Thing, pose: &Transform, bead: Vec3) -> f64 {
    BEAD - thing.distance(pose.inverse_transform_point(bead))
}

/// Hand and patches at rest, for the scene and the controller.
pub fn anatomy() -> ([Finger; FINGERS], Vec<Patch>) {
    let fingers = hand();
    let patches = patches(&fingers);
    (fingers, patches)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_sit_on_the_skin_and_apart_on_the_map() {
        let (_, patches) = anatomy();
        for (i, p) in patches.iter().enumerate() {
            assert!((p.bead + p.out * BEAD).distance(p.skin) < 1e-12);
            for q in &patches[..i] {
                let d = (p.flat[0] - q.flat[0]).hypot(p.flat[1] - q.flat[1]);
                assert!(d > 0.0015, "patch {i} covers another on the map: {d}");
            }
        }
    }

    #[test]
    fn distance_to_a_round_part_from_side_top_and_edge() {
        let thing = Thing {
            rounds: vec![[0.02, 0.0, 0.04]],
            arrow: None,
            mass: vec![1.0],
            friction: 0.5,
            from: Vec3::ZERO,
            to: Vec3::ZERO,
            heading: 0.0,
        };
        let at = |x, y| thing.distance(Vec3::new(x, y, 0.0));
        assert!((at(0.03, 0.02) - 0.01).abs() < 1e-12);
        assert!((at(0.0, 0.05) - 0.01).abs() < 1e-12);
        assert!((at(0.023, 0.044) - 0.005).abs() < 1e-12);
        assert!((at(0.018, 0.02) + 0.002).abs() < 1e-12);
    }
}
