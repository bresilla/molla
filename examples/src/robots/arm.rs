//! Six-joint arm with a two-finger parallel gripper, driven by joint torques.
//!
//! The controller owns a second copy of the arm model, set to the measured joint state each
//! tick, and turns a wanted tool acceleration into torques with that model's mass matrix,
//! Jacobian and bias forces.

use super::kit::{self, Slot};
use crate::harness::prelude::*;
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::BodyDesc;
use molla_sim::{BodyParams, MassProperties, eval_body_velocities, eval_fk};
use molla_solvers::analysis::{bias_forces, full_mass_matrix, point_jacobian, point_jacobian_dot};

/// Collision groups: scenery, workpieces, finger pads.
pub const SCENE: u32 = 1;
pub const WORK: u32 = 2;
pub const PAD: u32 = 4;

/// Shoulder, elbow and wrist points and the flange in the arm frame at zero joint angles.
const SHOULDER: Vec3 = Vec3::new(0.0, 0.34, 0.0);
const ELBOW: Vec3 = Vec3::new(0.0, 0.70, 0.0);
const FOREARM: Vec3 = Vec3::new(0.12, 0.70, 0.0);
const WRIST: Vec3 = Vec3::new(0.34, 0.70, 0.0);
const FLANGE: Vec3 = Vec3::new(0.34, 0.60, 0.0);
/// Tool point between the pads, and the palm above it.
const TOOL: Vec3 = Vec3::new(0.34, 0.44, 0.0);
const PALM: Vec3 = Vec3::new(0.34, 0.555, 0.0);

pub const PAD_HALF: Vec3 = Vec3::new(0.014, 0.022, 0.006);
const FINGER_MASS: f64 = 0.12;
/// Travel of one finger from the centre plane (m).
pub const STROKE: f64 = 0.05;
pub const TORQUE_LIMIT: [f64; 6] = [90.0, 110.0, 80.0, 24.0, 24.0, 16.0];

/// Tool pose, velocity and acceleration to follow; the tool points along its -Y axis.
#[derive(Clone, Copy)]
pub struct Goal {
    pub at: Vec3,
    pub velocity: Vec3,
    pub accel: Vec3,
    pub rotation: Quat,
    pub spin: Vec3,
    /// Force the tool should press on its load, added open loop (N).
    pub push: Vec3,
}

impl Goal {
    pub fn hold(at: Vec3, rotation: Quat) -> Self {
        Self {
            at,
            velocity: Vec3::ZERO,
            accel: Vec3::ZERO,
            rotation,
            spin: Vec3::ZERO,
            push: Vec3::ZERO,
        }
    }
}

/// Command of the gripper: finger positions, or a closing force per finger.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Grip {
    /// Each pad face this far from the centre plane (m).
    Open(f64),
    /// Each finger presses inwards with this force (N).
    Squeeze(f64),
}

/// Bodies and joints of one arm in one world.
#[derive(Clone)]
struct Links {
    bodies: [BodyHandle; 6],
    joints: [JointHandle; 6],
    fingers: [BodyHandle; 2],
    slides: [JointHandle; 2],
    slots: [Slot; 6],
    slide_slots: [Slot; 2],
}

pub struct Arm {
    links: Links,
    twin: RigidWorld,
    model: Links,
    /// Arm frame in the world.
    pub base: Transform,
    pub gains: (f64, f64),
    /// Load carried at the tool, compensated by the torques (kg).
    pub payload: f64,
    pub grip: Grip,
    /// Largest torque demanded over the motor limit.
    pub demand: f64,
    pub torque: [f64; 6],
}

fn lump(mass: f64, com: Vec3, span: Vec3) -> MassProperties {
    let axis = span.normalize_or(Vec3::Y);
    let length = span.length();
    let slender = mass * length * length / 12.0;
    let along = Mat3::from_cols(axis * axis.x, axis * axis.y, axis * axis.z);
    MassProperties {
        mass,
        local_com: com,
        inertia: Mat3::from_diagonal(Vec3::splat(slender + mass * 0.045 * 0.045 * 0.5))
            - along * slender,
    }
}

/// Insert the arm's bodies and joints with its frame at `base`.
fn insert(world: &mut RigidWorld, base: Transform, friction: f64) -> Result<Links> {
    let points = [
        (Vec3::ZERO, SHOULDER, 4.0, Vec3::Y),
        (SHOULDER, ELBOW, 4.5, Vec3::Z),
        (ELBOW, FOREARM, 1.8, Vec3::Z),
        (FOREARM, WRIST, 1.6, Vec3::X),
        (WRIST, FLANGE, 0.9, Vec3::Z),
        (FLANGE, PALM, 0.7, Vec3::Y),
    ];
    let add = |world: &mut RigidWorld, at: Vec3, mass: MassProperties| {
        world.scene.insert_body(BodyDesc {
            params: BodyParams::new()
                .with_pose(Transform::new(base.transform_point(at), base.rotation)),
            additional_mass: Some(mass),
            ..Default::default()
        })
    };
    let mut bodies = Vec::new();
    let mut joints = Vec::new();
    let mut parent = None;
    for (k, (from, to, mass, axis)) in points.into_iter().enumerate() {
        let span = to - from;
        let body = add(world, from, lump(mass, span * 0.5, span))?;
        let joint = rigid::joint(
            world,
            parent,
            body,
            JointType::Revolute,
            base.transform_point(from),
            base.rotation * axis,
        )?;
        let armature = [0.12, 0.12, 0.08, 0.02, 0.02, 0.01][k];
        world
            .scene
            .set_joint_armature(joint, JointAxis::AngX, armature)?;
        bodies.push(body);
        joints.push(joint);
        parent = Some(body);
    }
    let mut fingers = Vec::new();
    let mut slides = Vec::new();
    for side in [-1.0, 1.0] {
        let origin = Vec3::new(PALM.x, TOOL.y, 0.0);
        let mass = lump(
            FINGER_MASS,
            Vec3::new(0.0, 0.05, 0.02 * side),
            Vec3::Y * 0.1,
        );
        let finger = add(world, origin, mass)?;
        let slide = rigid::joint(
            world,
            parent,
            finger,
            JointType::Prismatic,
            base.transform_point(origin),
            base.rotation * (Vec3::Z * side),
        )?;
        world
            .scene
            .set_joint_limits(slide, JointAxis::LinX, Some([0.0, STROKE]))?;
        world
            .scene
            .set_joint_armature(slide, JointAxis::LinX, 0.25)?;
        kit::part(
            world,
            Some(finger),
            Transform::from_translation(Vec3::Z * side * PAD_HALF.z),
            ColliderGeometry::Cuboid {
                half_extents: PAD_HALF,
            },
            friction,
            (PAD, WORK),
        )?;
        fingers.push(finger);
        slides.push(slide);
    }
    let mut slots = Vec::new();
    for &j in joints.iter().chain(&slides) {
        slots.push(kit::slot(world, j)?);
    }
    Ok(Links {
        bodies: std::array::from_fn(|k| bodies[k]),
        joints: std::array::from_fn(|k| joints[k]),
        fingers: [fingers[0], fingers[1]],
        slides: [slides[0], slides[1]],
        slots: std::array::from_fn(|k| slots[k]),
        slide_slots: [slots[6], slots[7]],
    })
}

impl Arm {
    /// Add an arm to `world`; `friction` is that of the finger pads.
    pub fn new(world: &mut RigidWorld, base: Transform, friction: f64) -> Result<Self> {
        let links = insert(world, base, friction)?;
        let mut twin = RigidWorld::new()?;
        let model = insert(&mut twin, base, friction)?;
        Ok(Self {
            links,
            twin,
            model,
            base,
            gains: (900.0, 60.0),
            payload: 0.0,
            grip: Grip::Open(0.04),
            demand: 0.0,
            torque: [0.0; 6],
        })
    }

    /// Read the joint offsets again after bodies or joints were added to the world.
    pub fn refresh(&mut self, world: &RigidWorld) -> Result<()> {
        for k in 0..6 {
            self.links.slots[k] = kit::slot(world, self.links.joints[k])?;
        }
        for k in 0..2 {
            self.links.slide_slots[k] = kit::slot(world, self.links.slides[k])?;
        }
        Ok(())
    }

    pub fn fingers(&self) -> [BodyHandle; 2] {
        self.links.fingers
    }

    /// Tool frame: at the tool point, axes parallel to the arm frame at zero joint angles.
    pub fn tool(&self, world: &RigidWorld) -> Result<Transform> {
        let hand = world.scene.body_pose(self.links.bodies[5])?;
        Ok(Transform::new(
            hand.transform_point(TOOL - FLANGE),
            hand.rotation,
        ))
    }

    /// Distance of each finger pad face from the centre plane.
    pub fn openings(&self, world: &RigidWorld) -> Result<[f64; 2]> {
        Ok([
            kit::reading(world, self.links.slide_slots[0])?.0,
            kit::reading(world, self.links.slide_slots[1])?.0,
        ])
    }

    /// Set the joint torques and finger forces for `goal`.
    pub fn drive(&mut self, world: &mut RigidWorld, goal: &Goal) -> Result<()> {
        let pairs = self
            .links
            .slots
            .iter()
            .chain(&self.links.slide_slots)
            .zip(self.model.slots.iter().chain(&self.model.slide_slots));
        let readings = pairs
            .map(|(from, to)| Ok((*to, kit::reading(world, *from)?)))
            .collect::<Result<Vec<_>>>()?;
        {
            let state = self.twin.scene.state_mut();
            for &(to, (q, v)) in &readings {
                state.joint_q.host_mut()?[to.q] = q;
                state.joint_qd.host_mut()?[to.v] = v;
            }
        }
        let mut state = self.twin.scene.state().clone_host()?;
        let model = self.twin.scene.model();
        eval_fk(model, &mut state)?;
        eval_body_velocities(model, &mut state)?;

        let hand = self
            .twin
            .scene
            .body_index(self.model.bodies[5])
            .ok_or("missing hand")?;
        let pose = state.body_q.host()?[hand.index()];
        let tool = pose.transform_point(TOOL - FLANGE);
        let rates = state.joint_qd.host()?;
        let jacobian = point_jacobian(model, &state, hand, tool)?;
        let (velocity, spin) = jacobian.mul(rates);
        let (drift, twist) = point_jacobian_dot(model, &state, hand, tool)?.mul(rates);
        let (kp, kd) = self.gains;
        let linear = goal.accel + (goal.at - tool) * kp + (goal.velocity - velocity) * kd - drift;
        let angular = kit::rotation_error(goal.rotation, pose.rotation) * kp
            + (goal.spin - spin) * kd
            - twist;

        let columns: Vec<[f64; 6]> = self
            .model
            .slots
            .iter()
            .map(|s| {
                let (l, a) = (jacobian.linear_column(s.v), jacobian.angular_column(s.v));
                [l.x, l.y, l.z, a.x, a.y, a.z]
            })
            .collect();
        let wanted = [
            linear.x, linear.y, linear.z, angular.x, angular.y, angular.z,
        ];
        let mut normal = vec![0.0; 36];
        let mut right = vec![0.0; 6];
        for r in 0..6 {
            for c in 0..6 {
                normal[6 * r + c] = (0..6).map(|i| columns[r][i] * columns[c][i]).sum();
            }
            normal[7 * r] += 1e-6;
            right[r] = (0..6).map(|i| columns[r][i] * wanted[i]).sum();
        }
        let accel = kit::solve(normal, right);
        let mass = full_mass_matrix(model, &state)?;
        let bias = bias_forces(model, &state)?;
        let dofs = model.joint_dof_total;
        let load = (Vec3::Y * 9.81 + goal.accel) * self.payload + goal.push;
        for r in 0..6 {
            let row = self.model.slots[r].v;
            let mut torque = bias[row] + jacobian.linear_column(row).dot(load);
            for (c, a) in accel.iter().enumerate() {
                torque += mass[row * dofs + self.model.slots[c].v] * a;
            }
            self.demand = self.demand.max(torque.abs() / TORQUE_LIMIT[r]);
            self.torque[r] = torque.clamp(-TORQUE_LIMIT[r], TORQUE_LIMIT[r]);
            kit::effort(world, self.links.joints[r], self.torque[r])?;
        }

        let slides = [readings[6].1, readings[7].1];
        let mean = 0.5 * (slides[0].0 + slides[1].0);
        for k in 0..2 {
            let (x, v) = slides[k];
            let sync = 6000.0 * (mean - x);
            let force = match self.grip {
                Grip::Open(at) => (2500.0 * (at - x) - 60.0 * v).clamp(-60.0, 60.0) + sync,
                Grip::Squeeze(press) => -press + sync - 40.0 * v,
            };
            let row = self.model.slide_slots[k].v;
            kit::effort(world, self.links.slides[k], force + bias[row])?;
        }
        Ok(())
    }

    /// Draw the pedestal, links, wrist and gripper.
    pub fn draw(&self, canvas: &mut Canvas, world: &RigidWorld, tint: Color32) {
        let pose = |b: BodyHandle| world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        let p: Vec<Transform> = self.links.bodies.iter().map(|&b| pose(b)).collect();
        let base = self.base;
        let up = base.rotation * Vec3::Y;
        let foot = base.position;
        kit::hub(
            canvas,
            foot + up * 0.012,
            up,
            0.012,
            0.150,
            kit::METAL,
            kit::ALLOY,
        );
        kit::hub(
            canvas,
            foot + up * 0.060,
            up,
            0.045,
            0.105,
            kit::PAINT,
            kit::CARBON,
        );
        for k in 0..6 {
            let a = std::f64::consts::TAU * f64::from(k) / 6.0;
            let bolt = base.transform_point(Vec3::new(0.128 * a.cos(), 0.027, 0.128 * a.sin()));
            kit::hub(canvas, bolt, up, 0.005, 0.009, kit::METAL, kit::CARBON);
        }
        let turret = [
            kit::ring(0.105, 0.088, 0.088),
            kit::ring(0.118, 0.098, 0.098),
            kit::ring(0.200, 0.094, 0.094),
            kit::ring(0.280, 0.076, 0.090),
            kit::ring(0.340, 0.062, 0.086),
        ];
        let upright = |t: Transform| {
            Transform::new(
                t.position,
                t.rotation * Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            )
        };
        kit::loft(canvas, upright(p[0]), &turret, 3.0, kit::PAINT, kit::SHELL);
        let band = p[0].transform_point(Vec3::Y * 0.150);
        kit::hub(canvas, band, up, 0.010, 0.0995, kit::PAINT, tint);

        let side = p[1].rotation * Vec3::Z;
        let shoulder = p[1].position;
        let elbow = p[2].position;
        kit::hub(
            canvas,
            shoulder,
            side,
            0.108,
            0.070,
            kit::PAINT,
            kit::CARBON,
        );
        for s in [-1.0, 1.0] {
            kit::hub(
                canvas,
                shoulder + side * 0.111 * s,
                side,
                0.006,
                0.050,
                kit::PAINT,
                tint,
            );
            kit::hub(
                canvas,
                elbow + side * 0.079 * s,
                side,
                0.005,
                0.040,
                kit::PAINT,
                tint,
            );
        }
        kit::link(
            canvas,
            shoulder,
            elbow,
            side,
            (0.066, 0.058),
            (0.050, 0.046),
            kit::PAINT,
            kit::SHELL,
        );
        kit::hub(canvas, elbow, side, 0.076, 0.056, kit::PAINT, kit::CARBON);
        let reach = p[2].rotation * Vec3::X;
        let collar = p[3].position;
        kit::link(
            canvas,
            elbow,
            collar,
            side,
            (0.050, 0.052),
            (0.044, 0.044),
            kit::PAINT,
            kit::SHELL,
        );
        kit::hub(
            canvas,
            collar + reach * 0.032,
            reach,
            0.010,
            0.0465,
            kit::PAINT,
            tint,
        );
        let wrist = p[4].position;
        let roll = p[3].rotation * Vec3::Z;
        kit::link(
            canvas,
            collar + reach * 0.03,
            wrist - reach * 0.01,
            roll,
            (0.042, 0.042),
            (0.032, 0.036),
            kit::PAINT,
            kit::SHELL,
        );
        kit::hub(canvas, wrist, roll, 0.050, 0.038, kit::PAINT, kit::CARBON);
        kit::hub(canvas, wrist, roll, 0.054, 0.020, kit::METAL, kit::ALLOY);

        let hand = p[5];
        let down = hand.rotation * -Vec3::Y;
        let flange = hand.position;
        kit::link(
            canvas,
            wrist,
            flange - down * 0.012,
            roll,
            (0.034, 0.032),
            (0.030, 0.030),
            kit::PAINT,
            kit::SHELL,
        );
        kit::hub(canvas, flange, down, 0.010, 0.036, kit::METAL, kit::ALLOY);
        let palm = Transform::new(
            hand.transform_point(PALM - FLANGE + Vec3::Y * 0.010),
            hand.rotation,
        );
        kit::rounded_box(
            canvas,
            palm,
            Vec3::new(0.026, 0.026, 0.066),
            0.008,
            kit::PAINT,
            kit::CARBON,
        );
        for s in [-1.0, 1.0] {
            let light = palm.transform_point(Vec3::new(0.0265, 0.008, 0.045 * s));
            let color = match self.grip {
                Grip::Open(_) => palette::SKY,
                Grip::Squeeze(_) => palette::LIME,
            };
            kit::lamp(canvas, light, 0.004, color);
        }
        for (k, s) in [-1.0, 1.0].into_iter().enumerate() {
            let finger = pose(self.links.fingers[k]);
            let place = |v: Vec3| Transform::new(finger.transform_point(v), finger.rotation);
            kit::rounded_box(
                canvas,
                place(Vec3::new(0.0, 0.082, 0.018 * s)),
                Vec3::new(0.016, 0.010, 0.016),
                0.004,
                kit::METAL,
                kit::ALLOY,
            );
            kit::rounded_box(
                canvas,
                place(Vec3::new(0.0, 0.030, 0.0185 * s)),
                Vec3::new(0.012, 0.052, 0.0065),
                0.003,
                kit::METAL,
                kit::ALLOY,
            );
            canvas.cuboid(place(Vec3::Z * PAD_HALF.z * s), PAD_HALF, kit::RUBBER);
        }
    }
}

/// One leg of a tool path: move to a pose over `time` seconds with `grip` held.
#[derive(Clone, Copy)]
pub struct Move {
    pub to: Vec3,
    pub yaw: f64,
    pub time: f64,
    pub grip: Grip,
}

/// Tool pose along `moves` at `t`, starting from `from`; also the index of the running move.
pub fn follow(from: (Vec3, f64), moves: &[Move], t: f64) -> (Goal, usize) {
    let (mut start, mut left) = (from, t.max(0.0));
    for (i, m) in moves.iter().enumerate() {
        if left < m.time || i + 1 == moves.len() {
            let (s, ds, dds) = kit::blend(left / m.time);
            let span = m.to - start.0;
            let turn = m.yaw - start.1;
            let live = if left < m.time { 1.0 / m.time } else { 0.0 };
            return (
                Goal {
                    at: start.0 + span * s,
                    velocity: span * (ds * live),
                    accel: span * (dds * live * live),
                    rotation: Quat::from_rotation_y(start.1 + turn * s),
                    spin: Vec3::Y * (turn * ds * live),
                    push: Vec3::ZERO,
                },
                i,
            );
        }
        left -= m.time;
        start = (m.to, m.yaw);
    }
    (Goal::hold(from.0, Quat::from_rotation_y(from.1)), 0)
}

/// Tool pose riding along at a constant velocity from the moment it was set.
#[derive(Clone, Copy)]
pub struct Key {
    pub at: Vec3,
    pub velocity: Vec3,
    pub yaw: f64,
    /// Time the tool takes to reach this key from the one before (s).
    pub time: f64,
    pub grip: Grip,
}

/// Point between `a` and `b` at `s`, blended in radius, bearing and height about the Y axis.
fn sweep(a: Vec3, b: Vec3, s: f64) -> Vec3 {
    let polar = |p: Vec3| ((p.x * p.x + p.z * p.z).sqrt(), (-p.z).atan2(p.x));
    let ((ra, ta), (rb, tb)) = (polar(a), polar(b));
    let (r, t) = (ra + (rb - ra) * s, ta + (tb - ta) * s);
    Vec3::new(r * t.cos(), a.y + (b.y - a.y) * s, -r * t.sin())
}

/// Tool goal at `t` seconds after `keys` were set, sweeping about the arm's vertical axis;
/// `keys[0]` is the start. Also returns the index of the key being approached.
pub fn sweep_through(keys: &[Key], t: f64) -> (Goal, usize) {
    let place = |t: f64| {
        let mut left = t.max(0.0);
        for i in 1..keys.len() {
            let (a, b) = (keys[i - 1], keys[i]);
            if left < b.time || i + 1 == keys.len() {
                let s = kit::blend(left / b.time).0;
                let ride = |k: Key| k.at + k.velocity * t;
                let yaw = a.yaw + (b.yaw - a.yaw) * s;
                return (sweep(ride(a), ride(b), s), yaw, i);
            }
            left -= b.time;
        }
        (keys[0].at + keys[0].velocity * t, keys[0].yaw, 0)
    };
    const H: f64 = 1e-3;
    let (at, yaw, i) = place(t);
    let (before, after) = (place(t - H), place(t + H));
    let live = if t > H { 1.0 } else { 0.0 };
    (
        Goal {
            at,
            velocity: (after.0 - before.0) * (0.5 * live / H),
            accel: (after.0 - at * 2.0 + before.0) * (live / (H * H)),
            rotation: Quat::from_rotation_y(yaw),
            spin: Vec3::Y * ((after.1 - before.1) * 0.5 * live / H),
            push: Vec3::ZERO,
        },
        i,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follow_is_continuous_across_moves() {
        let moves = [
            Move {
                to: Vec3::X,
                yaw: 0.5,
                time: 1.0,
                grip: Grip::Open(0.04),
            },
            Move {
                to: Vec3::new(1.0, 1.0, 0.0),
                yaw: 0.5,
                time: 0.5,
                grip: Grip::Open(0.04),
            },
        ];
        let from = (Vec3::ZERO, 0.0);
        let (before, a) = follow(from, &moves, 1.0 - 1e-7);
        let (after, b) = follow(from, &moves, 1.0 + 1e-7);
        assert_eq!((a, b), (0, 1));
        assert!((before.at - after.at).length() < 1e-9);
        assert!((before.velocity - after.velocity).length() < 1e-6);
        let (end, _) = follow(from, &moves, 9.0);
        assert!((end.at - moves[1].to).length() < 1e-12 && end.velocity == Vec3::ZERO);
    }

    #[test]
    fn arm_holds_a_tool_pose_against_gravity() {
        let mut world = RigidWorld::new().unwrap();
        let mut arm = Arm::new(&mut world, Transform::IDENTITY, 0.8).unwrap();
        let start = arm.tool(&world).unwrap();
        let goal = Goal::hold(
            start.position + Vec3::new(0.05, -0.04, 0.03),
            Quat::IDENTITY,
        );
        for _ in 0..240 {
            arm.drive(&mut world, &goal).unwrap();
            world.step(1.0 / 480.0).unwrap();
        }
        let end = arm.tool(&world).unwrap();
        assert!((end.position - goal.at).length() < 1e-3, "{end:?}");
        assert!(end.rotation.angle_between(Quat::IDENTITY) < 1e-3);
    }
}
