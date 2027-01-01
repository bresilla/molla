use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyKind, SphericalConeLimits};
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "ragdoll_stairs",
    about: "Four jointed figures thrown down a flight of stairs, their joints held within limits.",
    look_for: "limbs flail but never bend past their stops, joints stay closed, and every figure comes to rest.",
    view: View::Orbit {
        start: camera([-0.3, 1.22, 0.45], 7.3, 0.95, 0.27),
        rate: -0.03,
    },
    seconds: 9.5,
    limits: Limits {
        budget: 600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const FIGURES: usize = 4;
const STEPS: usize = 9;
const RUN: f64 = 0.3;
const RISE: f64 = 0.17;
const WIDTH: f64 = 1.7;
const FRICTION: f64 = 0.55;
const DENSITY: f64 = 900.0;
const SUBSTEPS: usize = 16;

/// One limb: a capsule from `a` to `b` in the standing figure, and its joint to `parent`.
struct Limb {
    a: Vec3,
    b: Vec3,
    radius: f64,
    parent: usize,
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Kind {
    Root,
    /// Ball joint with the half angle of its cone (deg).
    Cone(f64),
    /// Hinge about the figure's side axis with its range (deg).
    Hinge(f64, f64),
}

/// Standing figure facing +X with its feet at the origin: pelvis, chest, head, arms and legs.
fn limbs() -> Vec<Limb> {
    let v = Vec3::new;
    let limb = |a: Vec3, b: Vec3, radius: f64, parent: usize, kind: Kind| Limb {
        a,
        b,
        radius,
        parent,
        kind,
    };
    let mut limbs = vec![
        limb(v(0.0, 0.66, -0.05), v(0.0, 0.66, 0.05), 0.08, 0, Kind::Root),
        limb(
            v(0.0, 0.80, 0.0),
            v(0.0, 0.97, 0.0),
            0.10,
            0,
            Kind::Cone(35.0),
        ),
        limb(
            v(0.0, 1.17, 0.0),
            v(0.0, 1.21, 0.0),
            0.08,
            1,
            Kind::Cone(35.0),
        ),
    ];
    for side in [-1.0, 1.0] {
        let (arm, leg) = (0.155 * side, 0.085 * side);
        let first = limbs.len();
        limbs.push(limb(
            v(0.0, 0.99, arm),
            v(0.0, 0.79, arm),
            0.038,
            1,
            Kind::Cone(85.0),
        ));
        limbs.push(limb(
            v(0.0, 0.75, arm),
            v(0.0, 0.53, arm),
            0.032,
            first,
            Kind::Hinge(0.0, 130.0),
        ));
        limbs.push(limb(
            v(0.0, 0.55, leg),
            v(0.0, 0.35, leg),
            0.055,
            0,
            Kind::Cone(60.0),
        ));
        limbs.push(limb(
            v(0.0, 0.30, leg),
            v(0.0, 0.05, leg),
            0.042,
            first + 2,
            Kind::Hinge(-130.0, 0.0),
        ));
    }
    limbs
}

struct Joint {
    joint: JointHandle,
    parent: BodyHandle,
    child: BodyHandle,
    kind: Kind,
}

struct RagdollStairs {
    world: RigidWorld,
    bodies: Vec<BodyHandle>,
    joints: Vec<Joint>,
    /// Figures let go so far; the others are held standing.
    thrown: usize,
    steps: Vec<(Transform, Vec3)>,
    past_cone: f64,
    past_hinge: f64,
    gap: f64,
    /// Mean starting position of the figures along the stairs (m).
    start: f64,
    /// Energy the throws still to come will add (J).
    waiting: f64,
    time: f64,
    energy: f64,
}

/// Box of step `i` counted from the top platform.
fn step_box(i: usize) -> (Transform, Vec3) {
    let top = (STEPS - i) as f64 * RISE;
    let (left, right) = if i == 0 {
        (-2.3, -1.2)
    } else {
        (-1.2 + (i - 1) as f64 * RUN, -1.2 + i as f64 * RUN)
    };
    (
        Transform::from_translation(Vec3::new(0.5 * (left + right), 0.5 * top, 0.0)),
        Vec3::new(0.5 * (right - left), 0.5 * top, WIDTH),
    )
}

/// Throws in order: time (s), place on the platform, heading, push speed and tumble rate.
const THROWS: [(f64, Vec3, f64, f64, f64); FIGURES] = [
    (0.5, Vec3::new(-1.55, 0.0, -1.15), 0.15, 2.3, 1.0),
    (1.7, Vec3::new(-1.60, 0.0, 0.45), -0.5, 3.1, 3.5),
    (3.0, Vec3::new(-1.45, 0.0, -0.4), 0.3, 1.9, -1.5),
    (4.3, Vec3::new(-1.60, 0.0, 1.15), 1.1, 2.9, 2.0),
];

/// Stand all figures on the platform, held there.
fn line_up(
    world: &mut RigidWorld,
    bodies: &mut Vec<BodyHandle>,
    joints: &mut Vec<Joint>,
) -> Result<()> {
    for (_, at, turn, ..) in THROWS {
        let at = at + Vec3::Y * (STEPS as f64 * RISE);
        let place = Transform::new(at, Quat::from_rotation_y(turn));
        figure(world, place, bodies, joints)?;
    }
    connect(world, joints, false)?;
    for &b in bodies.iter() {
        world.scene.set_body_kind(b, BodyKind::Fixed)?;
    }
    Ok(())
}

/// Switch `joints` on or off.
fn connect(world: &mut RigidWorld, joints: &[Joint], enabled: bool) -> Result<()> {
    for j in joints {
        let mut settings = world.scene.joint_settings(j.joint).ok_or("missing joint")?;
        settings.enabled = enabled;
        world.scene.set_joint_settings(j.joint, settings)?;
    }
    Ok(())
}

/// Let go of figure `k` with its throwing speed: free its limbs `bodies`, then close its `joints`.
fn throw(world: &mut RigidWorld, k: usize, bodies: &[BodyHandle], joints: &[Joint]) -> Result<()> {
    let (_, at, _, push, tumble) = THROWS[k];
    let velocity = Vec3::new(push, 0.6, 0.0);
    let spin = Vec3::new(0.0, 0.0, -tumble);
    let pivot = at + Vec3::Y * (STEPS as f64 * RISE + 0.7);
    for &b in bodies {
        world.scene.set_body_kind(b, BodyKind::Dynamic)?;
    }
    connect(world, joints, true)?;
    for &b in bodies {
        let arm = world.scene.body_pose(b)?.position - pivot;
        world
            .scene
            .set_body_velocity(b, SpatialVector::new(velocity + spin.cross(arm), spin))?;
    }
    Ok(())
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, FRICTION)?;
    let steps: Vec<_> = (0..STEPS).map(step_box).collect();
    for &(pose, half) in &steps {
        let fixed = rigid::fixed(&mut world, pose)?;
        let shape = ColliderGeometry::Cuboid { half_extents: half };
        rigid::collider(&mut world, fixed, shape, FRICTION, 0.0)?;
    }
    let (mut bodies, mut joints) = (Vec::new(), Vec::new());
    line_up(&mut world, &mut bodies, &mut joints)?;
    let (mut spare, mut all, mut links) = (RigidWorld::new()?, Vec::new(), Vec::new());
    line_up(&mut spare, &mut all, &mut links)?;
    let held = rigid::energy(&spare, &all)?;
    let figures = all
        .chunks(all.len() / FIGURES)
        .zip(links.chunks(links.len() / FIGURES));
    for (k, (limbs, links)) in figures.enumerate() {
        throw(&mut spare, k, limbs, links)?;
    }
    let energy = rigid::energy(&spare, &all)?;
    Ok(Box::new(RagdollStairs {
        world,
        bodies,
        joints,
        thrown: 0,
        steps,
        past_cone: f64::NEG_INFINITY,
        past_hinge: f64::NEG_INFINITY,
        gap: 0.0,
        start: THROWS.iter().map(|throw| throw.1.x).sum::<f64>() / FIGURES as f64,
        waiting: energy - held,
        time: 0.0,
        energy,
    }))
}

/// Add one figure standing at `place`.
fn figure(
    world: &mut RigidWorld,
    place: Transform,
    bodies: &mut Vec<BodyHandle>,
    joints: &mut Vec<Joint>,
) -> Result<()> {
    let first = bodies.len();
    for limb in limbs() {
        let (a, b) = (place.transform_point(limb.a), place.transform_point(limb.b));
        let (length, r) = ((b - a).length(), limb.radius);
        let volume = PI * r * r * (length + 4.0 / 3.0 * r);
        let mass = DENSITY * volume;
        let across = mass * ((length + 1.4 * r).powi(2) / 12.0 + 0.25 * r * r);
        let pose = Transform::new(
            (a + b) * 0.5,
            Quat::from_rotation_arc(Vec3::Y, (a - b) / length),
        );
        let inertia = Vec3::new(across, 0.48 * mass * r * r, across);
        let body = rigid::body(world, pose, mass, inertia)?;
        let shape = ColliderGeometry::Capsule {
            half_height: 0.5 * length,
            radius: r,
        };
        rigid::collider(world, body, shape, FRICTION, 0.0)?;
        bodies.push(body);
        let parent = bodies[first + limb.parent];
        let away = (b - a) / length;
        let anchor = if matches!(limb.kind, Kind::Hinge(..)) {
            a - away * 0.02
        } else {
            a
        };
        let friction = JointMotor {
            mode: JointTargetMode::Velocity,
            damping: 0.12,
            ..Default::default()
        };
        let joint = match limb.kind {
            Kind::Root => continue,
            Kind::Cone(degrees) => {
                let joint = rigid::joint(world, Some(parent), body, JointType::Ball, anchor, away)?;
                let half = Some(degrees.to_radians());
                world.scene.set_cone_limits(
                    joint,
                    SphericalConeLimits {
                        angle0: half,
                        angle1: half,
                    },
                )?;
                for axis in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ] {
                    world.scene.set_joint_motor(joint, axis, friction)?;
                }
                joint
            }
            Kind::Hinge(low, high) => {
                let axis = place.rotation * Vec3::Z;
                let joint =
                    rigid::joint(world, Some(parent), body, JointType::Revolute, anchor, axis)?;
                world.scene.set_joint_limits(
                    joint,
                    JointAxis::AngX,
                    Some([low.to_radians(), high.to_radians()]),
                )?;
                world
                    .scene
                    .set_joint_motor(joint, JointAxis::AngX, friction)?;
                joint
            }
        };
        joints.push(Joint {
            joint,
            parent,
            child: body,
            kind: limb.kind,
        });
    }
    Ok(())
}

impl RagdollStairs {
    fn rotation(&self, b: BodyHandle) -> Quat {
        self.world
            .scene
            .body_pose(b)
            .map_or(Quat::IDENTITY, |p| p.rotation)
    }

    fn centre(&self) -> Vec3 {
        let position = |&b: &BodyHandle| {
            self.world
                .scene
                .body_pose(b)
                .map_or(Vec3::NAN, |p| p.position)
        };
        self.bodies.iter().map(position).sum::<Vec3>() / self.bodies.len() as f64
    }

    fn fastest(&self) -> f64 {
        self.bodies
            .iter()
            .map(|&b| {
                self.world
                    .scene
                    .body_velocity(b)
                    .map_or(f64::NAN, |v| v.linear.length())
            })
            .fold(0.0, f64::max)
    }

    /// Angle of a joint and how far it lies past its nearest stop (rad), from the joint frames.
    fn measure(&self, j: &Joint) -> Result<f64> {
        let desc = self.world.scene.joint(j.joint).ok_or("missing joint")?;
        let parent = self.rotation(j.parent) * desc.frame_parent.rotation;
        let child = self.rotation(j.child) * desc.frame_child.rotation;
        let relative = parent.inverse() * child;
        Ok(match j.kind {
            Kind::Root => 0.0,
            Kind::Cone(limit) => {
                let axis = desc.axis.normalize();
                let swing = axis.dot(relative * axis).clamp(-1.0, 1.0).acos();
                swing - limit.to_radians()
            }
            Kind::Hinge(low, high) => {
                let axis = desc.axis.normalize();
                let mut angle = 2.0
                    * Vec3::new(relative.x, relative.y, relative.z)
                        .dot(axis)
                        .atan2(relative.w);
                angle -= 2.0 * PI * (angle / (2.0 * PI)).round();
                (angle - high.to_radians()).max(low.to_radians() - angle)
            }
        })
    }
}

impl Scene for RagdollStairs {
    fn step(&mut self, dt: f64) -> Result<()> {
        let k = self.thrown;
        if k < FIGURES && self.time >= THROWS[k].0 {
            let count = self.bodies.len() / FIGURES;
            let figure = &self.bodies[k * count..(k + 1) * count];
            let count = self.joints.len() / FIGURES;
            let joints = &self.joints[k * count..(k + 1) * count];
            let held = rigid::energy(&self.world, figure)?;
            throw(&mut self.world, k, figure, joints)?;
            self.waiting -= rigid::energy(&self.world, figure)? - held;
            self.thrown += 1;
        }
        let loose = self.thrown * self.joints.len() / FIGURES;
        self.time += dt;
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
            for j in &self.joints[..loose] {
                let past = self.measure(j)?;
                match j.kind {
                    Kind::Cone(_) => self.past_cone = self.past_cone.max(past),
                    _ => self.past_hinge = self.past_hinge.max(past),
                }
                let (a, b) = rigid::joint_anchors(&self.world, j.joint)?;
                self.gap = self.gap.max((a - b).length());
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        super::draw_steps(canvas, &self.steps);
        let suits = [
            palette::TEAL,
            palette::AMBER,
            palette::VIOLET,
            palette::CORAL,
        ];
        let count = limbs().len();
        let shapes = limbs();
        for (i, &b) in self.bodies.iter().enumerate() {
            let Ok(pose) = self.world.scene.body_pose(b) else {
                continue;
            };
            let limb = &shapes[i % count];
            let suit = suits[i / count % suits.len()];
            let half = 0.5 * (limb.a - limb.b).length();
            let color = match i % count {
                2 => palette::SAND,
                4 | 8 => palette::mix(suit, palette::IVORY, 0.45),
                6 | 10 => palette::mix(suit, palette::GRAPHITE, 0.45),
                _ => suit,
            };
            canvas.capsule_frame(pose, half, limb.radius, color);
        }
        for j in self.joints.iter().skip(1).step_by(count - 1) {
            if let Ok((nape, _)) = rigid::joint_anchors(&self.world, j.joint) {
                let chest = self
                    .world
                    .scene
                    .body_pose(j.parent)
                    .unwrap_or(Transform::IDENTITY);
                canvas.capsule(chest.position, nape, 0.045, palette::SAND);
            }
        }
        for j in &self.joints {
            if let (Kind::Hinge(..), Ok((a, _))) =
                (j.kind, rigid::joint_anchors(&self.world, j.joint))
            {
                canvas.ball(a, 0.04, palette::GRAPHITE);
            }
        }
        canvas.text(format!("figures thrown         {:7}", self.thrown));
        canvas.text(format!(
            "past a cone limit      {:7.3} deg",
            self.past_cone.max(0.0).to_degrees()
        ));
        canvas.text(format!(
            "past a hinge stop      {:7.3} deg",
            self.past_hinge.max(0.0).to_degrees()
        ));
        canvas.text(format!("fastest limb           {:7.3} m/s", self.fastest()));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &self.bodies)? + self.waiting,
                scale: self.energy,
            }),
            clearance: Some(if self.thrown == 0 {
                0.0
            } else {
                rigid::clearance(&self.world)?
            }),
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most(
                "furthest past a cone limit",
                self.past_cone.to_degrees(),
                1.0,
                "deg",
            ),
            Check::at_most(
                "furthest past a hinge stop",
                self.past_hinge.to_degrees(),
                1.0,
                "deg",
            ),
            Check::at_least(
                "stops reached by a cone",
                self.past_cone.to_degrees(),
                -0.5,
                "deg",
            ),
            Check::at_least(
                "stops reached by a hinge",
                self.past_hinge.to_degrees(),
                -0.5,
                "deg",
            ),
            Check::at_most("largest joint separation", self.gap * 1e3, 1.0, "mm"),
            Check::at_least(
                "mean travel down the stairs",
                self.centre().x - self.start,
                1.5,
                "m",
            ),
            Check::at_most("fastest limb at the end", self.fastest(), 0.1, "m/s"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_figure_stands_still_until_it_is_thrown_in_one_piece() {
        let mut world = RigidWorld::new().unwrap();
        let (mut bodies, mut joints) = (Vec::new(), Vec::new());
        line_up(&mut world, &mut bodies, &mut joints).unwrap();
        let poses = |world: &RigidWorld| -> Vec<Transform> {
            let pose = |&b| world.scene.body_pose(b).unwrap();
            bodies.iter().map(pose).collect()
        };
        let before = poses(&world);
        world.step(0.01).unwrap();
        assert_eq!(poses(&world), before);
        let (limbs, links) = (bodies.len() / FIGURES, joints.len() / FIGURES);
        throw(&mut world, 0, &bodies[..limbs], &joints[..links]).unwrap();
        for _ in 0..50 {
            world.step(0.002).unwrap();
        }
        for j in &joints[..links] {
            let (a, b) = rigid::joint_anchors(&world, j.joint).unwrap();
            assert!((a - b).length() < 1e-9);
        }
        let after = poses(&world);
        let moved = |i: usize| (after[i].position - before[i].position).length();
        assert!((0..limbs).all(|i| moved(i) > 0.1));
        assert!((limbs..bodies.len()).all(|i| moved(i) == 0.0));
    }
}
