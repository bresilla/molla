//! One overhead crane: beam, trolley, a rope of short links, and a bag with a motion sensor.

use crate::harness::prelude::*;
use molla_core::BodyId;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_solvers::devices::{AIR_DENSITY, DragId, DragSpec};

pub const BAG_MASS: f64 = 120.0;
/// Half the width of the bag, before its natural differences (m).
pub const BAG_HALF: f64 = 0.5;
/// Hook over the middle of the bag (m).
pub const HOOK: f64 = 0.8;
const BAG_DRAG: f64 = 1.1;
const LINK: f64 = 0.45;
/// Rope mass per metre (kg/m).
const ROPE_MASS: f64 = 0.6;
const BEAM_MASS: f64 = 1500.0;
const TROLLEY_MASS: f64 = 300.0;
const BLOCK_MASS: f64 = 5.0;

/// What makes one crane differ from the next.
#[derive(Clone, Copy)]
pub struct Build {
    /// Place across the rail (m).
    pub z: f64,
    /// Pivot at the trolley down to the middle of the bag (m).
    pub length: f64,
    /// Where the bag stands off the plumb line (m).
    pub offset: [f64; 2],
    /// Bag size over the nominal size.
    pub shape: Vec3,
    /// The rope can be let out by a slider over the hook.
    pub winch: bool,
}

pub struct Crane {
    pub build: Build,
    beam: BodyHandle,
    trolley: BodyHandle,
    links: Vec<BodyHandle>,
    block: Option<(BodyHandle, JointHandle)>,
    pub bag: BodyHandle,
    lift: JointHandle,
    travel: JointHandle,
    joints: Vec<JointHandle>,
    drag: DragId,
    /// Commanded trolley position and speed.
    pub at: f64,
    pub speed: f64,
}

fn motor(position: f64, speed: f64, stiffness: f64) -> JointMotor {
    JointMotor {
        mode: JointTargetMode::PositionVelocity,
        target_position: position,
        target_velocity: speed,
        stiffness,
        damping: 0.05 * stiffness,
        ..Default::default()
    }
}

impl Crane {
    pub fn new(world: &mut RigidWorld, build: Build) -> Result<Self> {
        let half = build.shape * BAG_HALF;
        let bag_at = Vec3::new(build.offset[0], half.y, build.z + build.offset[1]);
        let hook = bag_at + Vec3::Y * HOOK;
        let pivot = Vec3::new(0.0, half.y + build.length, build.z);
        let top = Transform::from_translation(pivot);
        let beam = rigid::body(world, top, BEAM_MASS, Vec3::splat(4000.0))?;
        let lift = rigid::joint(world, None, beam, JointType::Prismatic, pivot, Vec3::Y)?;
        let trolley = rigid::body(world, top, TROLLEY_MASS, Vec3::splat(30.0))?;
        let travel = rigid::joint(
            world,
            Some(beam),
            trolley,
            JointType::Prismatic,
            pivot,
            Vec3::X,
        )?;
        let rope = hook - pivot;
        let count = (rope.length() / LINK).round().max(1.0) as usize;
        let piece = rope / count as f64;
        let (size, along) = (piece.length(), piece.normalize());
        let turn = Quat::from_rotation_arc(Vec3::Y, -along);
        let mass = ROPE_MASS * size;
        let (mut links, mut joints, mut last) = (Vec::new(), Vec::new(), trolley);
        for i in 0..count {
            let start = pivot + piece * i as f64;
            let link = rigid::body(
                world,
                Transform::new(start + piece * 0.5, turn),
                mass,
                Vec3::new(1.0, 0.05, 1.0) * (mass * size * size / 12.0),
            )?;
            joints.push(rigid::joint(
                world,
                Some(last),
                link,
                JointType::Ball,
                start,
                along,
            )?);
            links.push(link);
            last = link;
        }
        let mut block = None;
        if build.winch {
            let body = rigid::body(
                world,
                Transform::new(hook, turn),
                BLOCK_MASS,
                Vec3::splat(0.05),
            )?;
            let slide = rigid::joint(world, Some(last), body, JointType::Prismatic, hook, along)?;
            block = Some((body, slide));
            last = body;
        }
        let bag = rigid::body(
            world,
            Transform::from_translation(bag_at),
            BAG_MASS,
            rigid::box_inertia(BAG_MASS, half),
        )?;
        rigid::collider(
            world,
            bag,
            ColliderGeometry::Cuboid { half_extents: half },
            0.6,
            0.0,
        )?;
        joints.push(rigid::joint(
            world,
            Some(last),
            bag,
            JointType::Ball,
            hook,
            along,
        )?);
        let face = |a: f64, b: f64| 4.0 * BAG_DRAG * a * b;
        let drag = world.devices.aero.insert(
            &world.scene,
            DragSpec {
                body: bag,
                frame: Transform::IDENTITY,
                area: Vec3::new(
                    face(half.y, half.z),
                    face(half.x, half.z),
                    face(half.x, half.y),
                ),
                density: AIR_DENSITY,
            },
        )?;
        let mut crane = Self {
            build,
            beam,
            trolley,
            links,
            block,
            bag,
            lift,
            travel,
            joints,
            drag,
            at: 0.0,
            speed: 0.0,
        };
        crane.command(world, 0.0, 0.0, [0.0; 2], [0.0; 2])?;
        Ok(crane)
    }

    /// Order the drives: trolley acceleration held over `h`, lift height and speed, and rope let
    /// out over the hook and its speed.
    pub fn command(
        &mut self,
        world: &mut RigidWorld,
        drive: f64,
        h: f64,
        lift: [f64; 2],
        slack: [f64; 2],
    ) -> Result<()> {
        self.at += h * (self.speed + 0.5 * h * drive);
        self.speed += h * drive;
        let scene = &mut world.scene;
        let axis = JointAxis::LinX;
        scene.set_joint_motor(self.lift, axis, motor(lift[0], lift[1], 2.0e7))?;
        scene.set_joint_motor(self.travel, axis, motor(self.at, self.speed, 5.0e6))?;
        if let Some((_, slide)) = self.block {
            scene.set_joint_motor(slide, axis, motor(slack[0], slack[1], 1.0e6))?;
        }
        Ok(())
    }

    pub fn sensor_mount(&self, world: &RigidWorld) -> Result<(BodyId, Vec3)> {
        let body = world.scene.body_index(self.bag).ok_or("missing bag")?;
        Ok((body, Vec3::Y * HOOK))
    }

    fn pose(&self, world: &RigidWorld, body: BodyHandle) -> Transform {
        let broken = Transform::from_translation(Vec3::NAN);
        world.scene.body_pose(body).unwrap_or(broken)
    }

    pub fn bag_pose(&self, world: &RigidWorld) -> Transform {
        self.pose(world, self.bag)
    }

    pub fn pivot(&self, world: &RigidWorld) -> Vec3 {
        self.pose(world, self.trolley).position
    }

    /// Wind force on the bag along the rail, per kilogram (m/s^2).
    pub fn push(&self, world: &RigidWorld) -> f64 {
        let reading = world.devices.aero.reading(self.drag);
        reading.map_or(f64::NAN, |r| r.force.x / BAG_MASS)
    }

    /// Largest distance between the two halves of a rope joint (m).
    pub fn gap(&self, world: &RigidWorld) -> Result<f64> {
        let mut gap = 0.0_f64;
        for &joint in &self.joints {
            let (a, b) = rigid::joint_anchors(world, joint)?;
            gap = gap.max(a.distance(b));
        }
        Ok(gap)
    }

    /// How far the trolley is from where its drive was told to be (m).
    pub fn lag(&self, world: &RigidWorld) -> f64 {
        (self.pivot(world).x - self.at).abs()
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas, reach: [f64; 2], bag: Color32) {
        let pivot = self.pivot(world);
        let height = self.pose(world, self.beam).position.y + 0.42;
        let z = self.build.z;
        // Fixed columns with the sleeves that carry the beam up
        for x in reach {
            for side in [-1.35, 1.35] {
                let foot = Vec3::new(x, 0.0, z + side);
                canvas.cuboid(
                    Transform::from_translation(foot + Vec3::Y * 0.06),
                    Vec3::new(0.35, 0.06, 0.35),
                    palette::GRAPHITE,
                );
                let tall = 0.5 * (self.build.length + 2.9);
                canvas.cuboid(
                    Transform::from_translation(foot + Vec3::Y * tall),
                    Vec3::new(0.11, tall, 0.11),
                    palette::IVORY,
                );
                canvas.cuboid(
                    Transform::from_translation(foot.with_y(height)),
                    Vec3::new(0.19, 0.3, 0.19),
                    palette::SKY,
                );
            }
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, height, z)),
                Vec3::new(0.13, 0.17, 1.35),
                palette::AMBER,
            );
        }
        let middle = Vec3::new(0.5 * (reach[0] + reach[1]), height, z);
        for side in [-0.3, 0.3] {
            canvas.cuboid(
                Transform::from_translation(middle + Vec3::Z * side),
                Vec3::new(0.5 * (reach[1] - reach[0]), 0.15, 0.09),
                palette::AMBER,
            );
        }
        canvas.hero(|canvas| {
            let body = pivot.with_y(height + 0.28);
            canvas.cuboid(
                Transform::from_translation(body),
                Vec3::new(0.45, 0.13, 0.5),
                palette::VIOLET,
            );
            canvas.cylinder(pivot, body, 0.05, palette::GRAPHITE);
            canvas.ball(pivot, 0.1, palette::GRAPHITE);
            let mut last = pivot;
            for &link in &self.links {
                let end = 2.0 * self.pose(world, link).position - last;
                canvas.capsule(last, end, 0.028, palette::GRAPHITE);
                last = end;
            }
            let pose = self.bag_pose(world);
            let hook = pose.transform_point(Vec3::Y * HOOK);
            canvas.capsule(last, hook, 0.028, palette::GRAPHITE);
            canvas.cuboid(
                Transform::new(hook, pose.rotation),
                Vec3::new(0.1, 0.07, 0.1),
                palette::ROSE,
            );
            let half = self.build.shape * BAG_HALF;
            for (x, z) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                let corner = Vec3::new(0.86 * x * half.x, half.y - 0.03, 0.86 * z * half.z);
                let corner = pose.transform_point(corner);
                canvas.capsule(hook, corner, 0.018, palette::GRAPHITE);
            }
            draw_bag(canvas, pose, half, bag);
        });
    }
}

/// A filled bag: a box with bulging sides and rounded edges.
fn draw_bag(canvas: &mut Canvas, pose: Transform, half: Vec3, colour: Color32) {
    const N: usize = 14;
    let round = |v: f64| v.signum() * v.abs().powf(0.36);
    let (mut points, mut faces) = (Vec::new(), Vec::new());
    for i in 0..=N {
        let up = std::f64::consts::PI * (i as f64 / N as f64 - 0.5);
        for k in 0..2 * N {
            let turn = std::f64::consts::PI * k as f64 / N as f64;
            let p = Vec3::new(
                round(up.cos()) * round(turn.cos()),
                round(up.sin()),
                round(up.cos()) * round(turn.sin()),
            );
            points.push(pose.transform_point(p * half));
        }
    }
    for i in 0..N {
        for k in 0..2 * N {
            let next = (k + 1) % (2 * N);
            let [a, b] = [i * 2 * N + k, i * 2 * N + next];
            let [c, d] = [a + 2 * N, b + 2 * N];
            faces.push([a, c, b]);
            faces.push([b, c, d]);
        }
    }
    canvas.surface(&points, &faces, colour);
}
