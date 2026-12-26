//! Torque-controlled walking machine: any number of three-joint legs on a floating trunk.
//!
//! Stance legs share a trunk wrench as friction-cone-limited ground forces, applied through
//! the transposed foot Jacobians. Swing legs track a foot path by inverse dynamics of the leg
//! and land where the trunk speed and its error ask for.

use super::kit::{self, Slot};
use crate::harness::prelude::*;
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::BodyDesc;
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::analysis::{
    Jacobian, bias_forces, full_mass_matrix, point_jacobian, point_jacobian_dot,
};

pub const GROUND: u32 = 1;
pub const ROBOT: u32 = 2;
const GRAVITY: f64 = 9.81;
/// Vertical load above which a foot counts as standing (N).
const LOADED: f64 = 4.0;
/// Time constant of the trunk height reference (s).
const SETTLE: f64 = 0.12;
/// Rate at which the steady view point closes on the trunk (1/s).
const EASE: f64 = 1.5;

#[derive(Clone, Copy)]
pub struct LegPlan {
    /// First, second and third joint and foot centre in the trunk frame, robot standing.
    pub points: [Vec3; 4],
    pub axes: [Vec3; 3],
    pub masses: [f64; 3],
    /// Start of the stance phase as a fraction of the period.
    pub phase: f64,
}

pub struct Plan {
    pub trunk_mass: f64,
    pub trunk_half: Vec3,
    pub legs: Vec<LegPlan>,
    pub foot_radius: f64,
    pub torque_limit: [f64; 3],
    pub armature: f64,
    pub friction: f64,
    pub period: f64,
    pub duty: f64,
    pub lift: f64,
    /// Weight of the speed error in the foothold (s).
    pub reach: f64,
    /// Rotational inertia of the whole machine about its centre of mass.
    pub inertia: Vec3,
}

pub struct Leg {
    pub plan: LegPlan,
    pub bodies: [BodyHandle; 3],
    pub joints: [JointHandle; 3],
    slots: [Slot; 3],
    /// Joint and foot points in the frames of the links that carry them.
    ends: [Vec3; 3],
    pub standing: bool,
    pub force: Vec3,
    pub contact: Vec3,
    pub target: Vec3,
    lifted_from: Vec3,
    swing_time: f64,
    slip: f64,
    pub torque: [f64; 3],
}

/// Commanded motion of the trunk.
#[derive(Clone, Copy, Default)]
pub struct Command {
    pub velocity: Vec3,
    pub yaw: f64,
    pub stepping: bool,
}

/// Wanted motion of one foot centre in world axes.
#[derive(Clone, Copy)]
pub struct Reach {
    pub at: Vec3,
    pub velocity: Vec3,
    pub accel: Vec3,
}

/// Whole-body goal: accelerations of the centre of mass and the trunk, and one entry per leg.
/// A leg without a [`Reach`] pushes on the ground.
pub struct Drive {
    pub accel: Vec3,
    pub turn: Vec3,
    pub feet: Vec<Option<Reach>>,
}

/// Motion and dynamics of the machine at the start of a control period.
struct Sense {
    com: Vec3,
    velocity: Vec3,
    trunk: Transform,
    spin: Vec3,
    bias: Vec<f64>,
    inertia: Vec<f64>,
    dofs: usize,
    feet: Vec<(Vec3, Vec3, Jacobian)>,
}

impl Sense {
    /// Joint torques of leg `i` that press its foot on the ground with `force`.
    fn push(&self, i: usize, leg: &Leg, force: Vec3) -> [f64; 3] {
        leg.slots
            .map(|s| self.bias[s.v] - self.feet[i].2.linear_column(s.v).dot(force))
    }

    /// Joint torques of leg `i` that give its foot the acceleration `wanted`.
    fn carry(&self, i: usize, leg: &Leg, wanted: Vec3) -> [f64; 3] {
        let column = |k: usize| self.feet[i].2.linear_column(leg.slots[k].v);
        let mut normal = vec![0.0; 9];
        let mut right = vec![0.0; 3];
        for r in 0..3 {
            for c in 0..3 {
                normal[3 * r + c] = column(r).dot(column(c));
            }
            normal[4 * r] += 1e-4;
            right[r] = column(r).dot(wanted);
        }
        let accel = kit::solve(normal, right);
        let mut torque = leg.slots.map(|s| self.bias[s.v]);
        for (r, t) in torque.iter_mut().enumerate() {
            for (c, a) in accel.iter().enumerate() {
                *t += self.inertia[leg.slots[r].v * self.dofs + leg.slots[c].v] * a;
            }
        }
        torque
    }
}

/// Accelerations of all joint coordinates with the trunk speeding up as planned and the
/// standing feet at rest.
struct Brace {
    accel: Vec<f64>,
}

impl Brace {
    /// Joint torques of `leg` that speed its links up.
    fn torque(&self, sense: &Sense, leg: &Leg) -> [f64; 3] {
        leg.slots.map(|s| {
            let row = &sense.inertia[s.v * sense.dofs..(s.v + 1) * sense.dofs];
            row.iter().zip(&self.accel).map(|(m, a)| m * a).sum()
        })
    }
}

/// Foothold rule: a wanted ground point in, the allowed one with its height out.
pub type Terrain = fn(Vec3) -> Vec3;

pub struct Walker {
    pub world: RigidWorld,
    pub trunk: BodyHandle,
    pub legs: Vec<Leg>,
    pub plan: Plan,
    pub terrain: Terrain,
    pub mass: f64,
    /// Height of the centre of mass over the mean stance foot.
    pub height: f64,
    pub reference: Vec3,
    /// Trunk position without the bob of single steps.
    pub view: Vec3,
    pub clock: f64,
    pub time: f64,
    /// Largest torque demanded before clamping over the motor limit.
    pub demand: f64,
    /// Slip distance of every finished stance (m).
    pub slips: Vec<f64>,
    pub support_impulse: f64,
    pub work: f64,
    /// Largest demanded torque over its limit in the last period.
    pub strain: f64,
    /// Energy the motors gave to the machine, less what they took back (J).
    pub net_work: f64,
}

impl Walker {
    /// Stand the machine with its trunk origin at `at` in `world`, which already holds the ground.
    pub fn new(mut world: RigidWorld, plan: Plan, at: Vec3, terrain: Terrain) -> Result<Self> {
        let pose = Transform::from_translation(at);
        let trunk = rigid::body(
            &mut world,
            pose,
            plan.trunk_mass,
            rigid::box_inertia(plan.trunk_mass, plan.trunk_half),
        )?;
        let groups = (ROBOT, GROUND);
        kit::part(
            &mut world,
            Some(trunk),
            Transform::IDENTITY,
            ColliderGeometry::Cuboid {
                half_extents: plan.trunk_half,
            },
            plan.friction,
            groups,
        )?;
        let mut built = Vec::new();
        for leg in &plan.legs {
            let points = leg.points.map(|p| at + p);
            let mut bodies = Vec::new();
            let mut joints = Vec::new();
            let mut ends = Vec::new();
            let mut parent = trunk;
            for k in 0..3 {
                let span = points[k + 1] - points[k];
                let mass = leg.masses[k];
                let length = span.length().max(0.03);
                let axis = span.normalize_or(Vec3::Y);
                let slender = mass * length * length / 12.0;
                let core = mass * 0.018 * 0.018 * 0.5;
                let spread = Mat3::from_diagonal(Vec3::splat(slender + core));
                let along = Mat3::from_cols(axis * axis.x, axis * axis.y, axis * axis.z);
                let body = world.scene.insert_body(BodyDesc {
                    params: BodyParams::new().with_pose(Transform::from_translation(points[k])),
                    additional_mass: Some(MassProperties {
                        mass,
                        local_com: span * 0.5,
                        inertia: spread - along * slender,
                    }),
                    ..Default::default()
                })?;
                let joint = rigid::joint(
                    &mut world,
                    Some(parent),
                    body,
                    JointType::Revolute,
                    points[k],
                    leg.axes[k],
                )?;
                world
                    .scene
                    .set_joint_armature(joint, JointAxis::AngX, plan.armature)?;
                bodies.push(body);
                joints.push(joint);
                ends.push(span);
                parent = body;
            }
            let shank = bodies[2];
            kit::part(
                &mut world,
                Some(shank),
                Transform::from_translation(ends[2]),
                ColliderGeometry::Ball {
                    radius: plan.foot_radius,
                },
                plan.friction,
                groups,
            )?;
            built.push((leg, bodies, joints, ends, points[3]));
        }
        let mut legs = Vec::new();
        for (leg, bodies, joints, ends, foot) in built {
            let slots = [
                kit::slot(&world, joints[0])?,
                kit::slot(&world, joints[1])?,
                kit::slot(&world, joints[2])?,
            ];
            legs.push(Leg {
                plan: *leg,
                bodies: [bodies[0], bodies[1], bodies[2]],
                joints: [joints[0], joints[1], joints[2]],
                slots,
                ends: [ends[0], ends[1], ends[2]],
                standing: true,
                force: Vec3::ZERO,
                contact: foot,
                target: foot,
                lifted_from: foot,
                swing_time: 0.0,
                slip: 0.0,
                torque: [0.0; 3],
            });
        }
        let mass = plan.trunk_mass + plan.legs.iter().flat_map(|l| l.masses).sum::<f64>();
        let mut walker = Self {
            world,
            trunk,
            legs,
            plan,
            terrain,
            mass,
            height: 0.0,
            reference: at,
            view: at,
            clock: 0.0,
            time: 0.0,
            demand: 0.0,
            slips: Vec::new(),
            support_impulse: 0.0,
            work: 0.0,
            strain: 0.0,
            net_work: 0.0,
        };
        let (com, _) = walker.centre()?;
        walker.height = com.y - walker.support();
        walker.reference = com;
        Ok(walker)
    }

    pub fn trunk_pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.trunk)
            .unwrap_or(Transform::from_translation(Vec3::NAN))
    }

    /// Centre of mass and its velocity.
    pub fn centre(&self) -> Result<(Vec3, Vec3)> {
        let scene = &self.world.scene;
        let (mut at, mut velocity) = (Vec3::ZERO, Vec3::ZERO);
        let links = self.legs.iter().flat_map(|l| l.bodies);
        for body in std::iter::once(self.trunk).chain(links) {
            let mass = scene.body_mass_properties(body)?.mass;
            let com = scene.body_world_com(body)?;
            at += com * mass;
            velocity += scene.body_velocity_at_point(body, com)? * mass;
        }
        Ok((at / self.mass, velocity / self.mass))
    }

    /// World velocities of the foot centres.
    pub fn foot_speeds(&self) -> Result<Vec<Vec3>> {
        let scene = &self.world.scene;
        let speed = |i: usize| {
            let foot = self.points(i)[3];
            Ok(scene.body_velocity_at_point(self.legs[i].bodies[2], foot)?)
        };
        (0..self.legs.len()).map(speed).collect()
    }

    /// Kinetic and potential energy of the whole machine, spinning rotors included (J).
    pub fn energy(&self) -> Result<f64> {
        let mut bodies = vec![self.trunk];
        bodies.extend(self.legs.iter().flat_map(|l| l.bodies));
        let rates = self.world.scene.state().joint_qd.host()?;
        let spin: f64 = self
            .legs
            .iter()
            .flat_map(|l| l.slots.map(|s| rates[s.v] * rates[s.v]))
            .sum();
        Ok(rigid::energy(&self.world, &bodies)? + 0.5 * self.plan.armature * spin)
    }

    /// Angular momentum of the whole machine about its centre of mass.
    pub fn momentum(&self) -> Result<Vec3> {
        let scene = &self.world.scene;
        let (centre, drift) = self.centre()?;
        let mut total = Vec3::ZERO;
        let links = self.legs.iter().flat_map(|l| l.bodies);
        for body in std::iter::once(self.trunk).chain(links) {
            let own = scene.body_mass_properties(body)?;
            let com = scene.body_world_com(body)?;
            let turn = Mat3::from_quat(scene.body_pose(body)?.rotation);
            let spin = scene.body_velocity(body)?.angular;
            let velocity = scene.body_velocity_at_point(body, com)? - drift;
            total += (com - centre).cross(velocity) * own.mass
                + turn * (own.inertia * (turn.transpose() * spin));
        }
        Ok(total)
    }

    /// World positions of a leg's three joints and foot centre.
    pub fn points(&self, leg: usize) -> [Vec3; 4] {
        let leg = &self.legs[leg];
        let pose = |k: usize| {
            self.world
                .scene
                .body_pose(leg.bodies[k])
                .unwrap_or(Transform::from_translation(Vec3::NAN))
        };
        let shank = pose(2);
        [
            pose(0).position,
            pose(1).position,
            shank.position,
            shank.transform_point(leg.ends[2]),
        ]
    }

    /// Mean ground height under the standing feet.
    fn support(&self) -> f64 {
        let (mut sum, mut count) = (0.0, 0.0);
        for (i, leg) in self.legs.iter().enumerate() {
            let y = if leg.standing {
                self.points(i)[3].y
            } else {
                (self.terrain)(leg.target).y + self.plan.foot_radius
            };
            sum += y;
            count += 1.0;
        }
        sum / count - self.plan.foot_radius
    }

    fn sense(&self) -> Result<Sense> {
        let (com, velocity) = self.centre()?;
        let model = self.world.scene.model();
        let state = self.world.scene.state();
        let mut feet = Vec::new();
        for (i, leg) in self.legs.iter().enumerate() {
            let foot = self.points(i)[3];
            let body = self
                .world
                .scene
                .body_index(leg.bodies[2])
                .ok_or("missing shank")?;
            let velocity = self
                .world
                .scene
                .body_velocity_at_point(leg.bodies[2], foot)?;
            feet.push((foot, velocity, point_jacobian(model, state, body, foot)?));
        }
        Ok(Sense {
            com,
            velocity,
            trunk: self.trunk_pose(),
            spin: self.world.scene.body_velocity(self.trunk)?.angular,
            bias: bias_forces(model, state)?,
            inertia: full_mass_matrix(model, state)?,
            dofs: model.joint_dof_total,
            feet,
        })
    }

    /// One control period of the gait, then a world step of `dt`.
    pub fn step(&mut self, command: Command, dt: f64) -> Result<()> {
        let sense = self.sense()?;
        self.gait(command, &sense, dt);
        self.reference += command.velocity * dt;
        let level = self.support() + self.height;
        self.reference.y += (level - self.reference.y) * (dt / SETTLE).min(1.0);
        let (accel, turn) = self.steer(command, &sense);
        let forces = self.share(accel, turn, &sense);
        for (i, leg) in self.legs.iter_mut().enumerate() {
            leg.torque = if leg.standing {
                sense.push(i, leg, forces[i])
            } else {
                let (foot, velocity, _) = sense.feet[i];
                let wanted = swing_acceleration(&self.plan, leg, foot, velocity);
                sense.carry(i, leg, wanted)
            };
        }
        self.apply(command.velocity, dt)?;
        if command.stepping {
            self.clock += dt;
        }
        self.measure(dt)
    }

    /// One control period towards `goal`, then a world step of `dt`.
    pub fn drive(&mut self, goal: &Drive, dt: f64) -> Result<()> {
        let sense = self.sense()?;
        for (leg, reach) in self.legs.iter_mut().zip(&goal.feet) {
            leg.standing = reach.is_none();
        }
        let forces = self.share(goal.accel, goal.turn, &sense);
        let brace = self.brace(goal.accel, goal.turn, &sense)?;
        for (i, leg) in self.legs.iter_mut().enumerate() {
            leg.torque = match goal.feet[i] {
                None => {
                    let (hold, speed_up) =
                        (sense.push(i, leg, forces[i]), brace.torque(&sense, leg));
                    std::array::from_fn(|k| hold[k] + speed_up[k])
                }
                Some(reach) => {
                    let (foot, velocity, _) = sense.feet[i];
                    let wanted = reach.accel
                        + (reach.at - foot) * 1600.0
                        + (reach.velocity - velocity) * 70.0;
                    sense.carry(i, leg, wanted)
                }
            };
        }
        self.apply(sense.velocity.with_y(0.0), dt)?;
        self.measure(dt)
    }

    /// Accelerations of the trunk and the standing legs that go with `accel` and `turn`.
    fn brace(&self, accel: Vec3, turn: Vec3, sense: &Sense) -> Result<Brace> {
        let scene = &self.world.scene;
        let (model, state) = (scene.model(), scene.state());
        let speeds = state.joint_qd.host()?.to_vec();
        let mut all = vec![0.0; sense.dofs];
        let hinges: Vec<usize> = self
            .legs
            .iter()
            .flat_map(|l| l.slots.map(|s| s.v))
            .collect();
        let base: Vec<usize> = (0..sense.dofs).filter(|k| !hinges.contains(k)).collect();
        let trunk = scene.body_index(self.trunk).ok_or("missing trunk")?;
        let at = point_jacobian(model, state, trunk, sense.trunk.position)?;
        let rate = point_jacobian_dot(model, state, trunk, sense.trunk.position)?;
        let drift = rate.mul(&speeds).0;
        let mut rows = vec![0.0; 36];
        for (c, &k) in base.iter().enumerate() {
            let (line, spin) = (at.linear_column(k), at.angular_column(k));
            for r in 0..3 {
                rows[6 * r + c] = line[r];
                rows[6 * (r + 3) + c] = spin[r];
            }
        }
        let goal = accel - drift;
        let right = vec![goal.x, goal.y, goal.z, turn.x, turn.y, turn.z];
        for (&k, a) in base.iter().zip(kit::solve(rows, right)) {
            all[k] = a;
        }
        for (leg, (foot, _, jacobian)) in self.legs.iter().zip(&sense.feet) {
            if !leg.standing {
                continue;
            }
            let shank = scene.body_index(leg.bodies[2]).ok_or("missing shank")?;
            let rate = point_jacobian_dot(model, state, shank, *foot)?;
            let carried: Vec3 = base
                .iter()
                .map(|&k| jacobian.linear_column(k) * all[k])
                .sum();
            let goal = -carried - rate.mul(&speeds).0;
            let mut rows = vec![0.0; 9];
            for (c, slot) in leg.slots.iter().enumerate() {
                let column = jacobian.linear_column(slot.v);
                for r in 0..3 {
                    rows[3 * r + c] = column[r];
                }
            }
            let accel = kit::solve(rows, vec![goal.x, goal.y, goal.z]);
            for (slot, a) in leg.slots.iter().zip(accel) {
                all[slot.v] = a;
            }
        }
        Ok(Brace { accel: all })
    }

    /// Stand at the present place and start the gait clock again.
    pub fn stand(&mut self) -> Result<()> {
        self.reference = self.centre()?.0;
        self.clock = 0.0;
        for leg in &mut self.legs {
            leg.standing = true;
        }
        Ok(())
    }

    /// Send the leg torques to the motors within their limits and step the world.
    fn apply(&mut self, drift: Vec3, dt: f64) -> Result<()> {
        let rates = self.world.scene.state().joint_qd.host()?.to_vec();
        self.strain = 0.0;
        for i in 0..self.legs.len() {
            for k in 0..3 {
                let limit = self.plan.torque_limit[k];
                let wanted = self.legs[i].torque[k];
                self.strain = self.strain.max(wanted.abs() / limit);
                let applied = wanted.clamp(-limit, limit);
                self.legs[i].torque[k] = applied;
                self.work += (applied * rates[self.legs[i].slots[k].v]).abs() * dt;
                kit::effort(&mut self.world, self.legs[i].joints[k], applied)?;
            }
        }
        self.demand = self.demand.max(self.strain);
        self.world.step(dt)?;
        let after = self.world.scene.state().joint_qd.host()?;
        for leg in &self.legs {
            for (slot, torque) in leg.slots.iter().zip(leg.torque) {
                self.net_work += 0.5 * torque * (rates[slot.v] + after[slot.v]) * dt;
            }
        }
        let trunk = self.trunk_pose().position;
        self.view += drift * dt + (trunk - self.view) * (EASE * dt);
        self.time += dt;
        Ok(())
    }

    /// Advance stance and swing phases and place the swing targets.
    fn gait(&mut self, command: Command, sense: &Sense, dt: f64) {
        let (trunk, velocity) = (sense.trunk, sense.velocity);
        let plan = &self.plan;
        let stance = plan.duty * plan.period;
        let swing = plan.period - stance;
        let heading = Quat::from_rotation_y(command.yaw);
        for (leg, (foot, _, _)) in self.legs.iter_mut().zip(&sense.feet) {
            let phase = (self.clock / plan.period + 1.0 - leg.plan.phase).fract();
            let loaded = leg.force.y > LOADED;
            let planned = !command.stepping || phase < plan.duty;
            if leg.standing {
                if !planned && self.clock > 0.0 {
                    let progress = (phase - plan.duty) * plan.period;
                    if progress < 0.5 * swing {
                        leg.standing = false;
                        leg.lifted_from = *foot;
                        leg.swing_time = progress;
                    }
                }
            } else {
                leg.swing_time += dt;
                if loaded && leg.swing_time > 0.6 * swing {
                    leg.standing = true;
                }
            }
            if !leg.standing && leg.swing_time < 0.6 * swing {
                let remaining = (swing - leg.swing_time).max(0.0);
                let flat = |v: Vec3| v.with_y(0.0);
                let nominal = trunk.position + heading * leg.plan.points[3];
                let wanted = nominal
                    + flat(velocity) * (remaining + 0.5 * stance)
                    + flat(velocity - command.velocity) * plan.reach;
                leg.target = (self.terrain)(wanted) + Vec3::Y * plan.foot_radius;
            }
        }
    }

    /// Accelerations of the centre of mass and the trunk that follow `command`.
    fn steer(&self, command: Command, sense: &Sense) -> (Vec3, Vec3) {
        let lead = self.reference - sense.com;
        let slow = command.velocity - sense.velocity;
        let accel = Vec3::new(
            (12.0 * lead.x + 9.0 * slow.x).clamp(-4.0, 4.0),
            (220.0 * lead.y + 26.0 * slow.y).clamp(-6.0, 12.0),
            (12.0 * lead.z + 9.0 * slow.z).clamp(-4.0, 4.0),
        );
        let heading = Quat::from_rotation_y(command.yaw);
        let turn = kit::rotation_error(heading, sense.trunk.rotation) * 260.0 - sense.spin * 28.0;
        (accel, turn)
    }

    /// Ground force of every standing foot for the wanted accelerations.
    fn share(&self, accel: Vec3, turn: Vec3, sense: &Sense) -> Vec<Vec3> {
        let trunk = sense.trunk;
        let local = trunk.rotation.inverse() * turn;
        let moment = trunk.rotation * (local * self.plan.inertia);
        let push = (accel + Vec3::Y * GRAVITY) * self.mass;
        let standing: Vec<usize> = (0..self.legs.len())
            .filter(|&i| self.legs[i].standing)
            .collect();
        let arms: Vec<Vec3> = standing
            .iter()
            .map(|&i| sense.feet[i].0 - Vec3::Y * self.plan.foot_radius - sense.com)
            .collect();
        let shared = spread_force(
            push,
            moment,
            &arms,
            0.7 * self.plan.friction,
            2.5 * self.mass * GRAVITY,
        );
        let mut forces = vec![Vec3::ZERO; self.legs.len()];
        for (&i, f) in standing.iter().zip(shared) {
            forces[i] = f;
        }
        forces
    }

    /// Read the feet after a step: loads, slip of each stance and the support impulse.
    fn measure(&mut self, dt: f64) -> Result<()> {
        for leg in &mut self.legs {
            let (force, at) = kit::contact_load(&self.world, leg.bodies[2]);
            leg.force = force;
            self.support_impulse += force.y * dt;
            if force.y > LOADED {
                leg.contact = at;
                let v = self.world.scene.body_velocity_at_point(leg.bodies[2], at)?;
                leg.slip += v.with_y(0.0).length() * dt;
            } else if leg.slip > 0.0 && !leg.standing {
                self.slips.push(leg.slip);
                leg.slip = 0.0;
            }
        }
        Ok(())
    }
}

/// Foot acceleration that tracks the swing path of `leg`.
fn swing_acceleration(plan: &Plan, leg: &Leg, foot: Vec3, velocity: Vec3) -> Vec3 {
    let swing = plan.period * (1.0 - plan.duty);
    let u = (leg.swing_time / swing).min(1.0);
    let (s, ds, dds) = kit::blend(u);
    let rate = 1.0 / swing;
    let span = leg.target - leg.lifted_from;
    let hump = 16.0 * u * u * (1.0 - u) * (1.0 - u);
    let dhump = 32.0 * u * (1.0 - u) * (1.0 - 2.0 * u);
    let ddhump = 32.0 * (1.0 - 6.0 * u + 6.0 * u * u);
    let rise = plan.lift + 0.5 * span.y.abs();
    let mut at = leg.lifted_from + span * s + Vec3::Y * rise * hump;
    let mut speed = (span * ds + Vec3::Y * rise * dhump) * rate;
    let accel = if leg.swing_time < swing {
        (span * dds + Vec3::Y * rise * ddhump) * (rate * rate)
    } else {
        let late = leg.swing_time - swing;
        at.y -= 0.35 * late;
        speed = Vec3::new(0.0, -0.35, 0.0);
        Vec3::ZERO
    };
    accel + (at - foot) * 1600.0 + (speed - velocity) * 70.0
}

/// Contact forces at `arms` from the centre of mass whose sum and moment come closest to
/// `push` and `moment`, each inside the friction cone of `mu` and under `most` newtons.
/// Accelerated projected gradient on the regularised least-squares problem.
fn spread_force(push: Vec3, moment: Vec3, arms: &[Vec3], mu: f64, most: f64) -> Vec<Vec3> {
    const TWIST: f64 = 25.0;
    const RIDGE: f64 = 2e-3;
    let n = arms.len();
    if n == 0 {
        return Vec::new();
    }
    let reach: f64 = arms.iter().map(|r| r.length_squared()).sum();
    let bound = n as f64 + TWIST * reach + RIDGE;
    let start = push / n as f64;
    let mut f = vec![start; n];
    let mut ahead = f.clone();
    let mut t = 1.0_f64;
    for _ in 0..160 {
        let sum: Vec3 = ahead.iter().copied().sum::<Vec3>() - push;
        let twist: Vec3 = arms
            .iter()
            .zip(&ahead)
            .map(|(r, f)| r.cross(*f))
            .sum::<Vec3>()
            - moment;
        let next: Vec<Vec3> = ahead
            .iter()
            .zip(arms)
            .map(|(x, r)| {
                let gradient = sum + twist.cross(*r) * TWIST + *x * RIDGE;
                into_cone(*x - gradient / bound, mu, most)
            })
            .collect();
        let grown = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        ahead = next
            .iter()
            .zip(&f)
            .map(|(a, b)| *a + (*a - *b) * ((t - 1.0) / grown))
            .collect();
        f = next;
        t = grown;
    }
    f
}

/// Nearest point of the upright friction cone of slope `mu`, with its height capped at `most`.
fn into_cone(f: Vec3, mu: f64, most: f64) -> Vec3 {
    let flat = f.with_y(0.0);
    let side = flat.length();
    let point = if side <= mu * f.y {
        f
    } else if mu * side <= -f.y {
        Vec3::ZERO
    } else {
        let up = (f.y + mu * side) / (1.0 + mu * mu);
        flat * (mu * up / side) + Vec3::Y * up
    };
    if point.y > most {
        point * (most / point.y)
    } else {
        point
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_forces_match_a_reachable_wrench_inside_the_cone() {
        let arms = [
            Vec3::new(0.2, -0.3, 0.1),
            Vec3::new(0.2, -0.3, -0.1),
            Vec3::new(-0.2, -0.3, 0.1),
            Vec3::new(-0.2, -0.3, -0.1),
        ];
        let push = Vec3::new(8.0, 120.0, -4.0);
        let moment = Vec3::new(0.5, 0.2, -1.0);
        let f = spread_force(push, moment, &arms, 0.5, 300.0);
        let sum: Vec3 = f.iter().copied().sum();
        let twist: Vec3 = arms.iter().zip(&f).map(|(r, f)| r.cross(*f)).sum();
        assert!((sum - push).length() < 0.2, "{sum}");
        assert!((twist - moment).length() < 0.05, "{twist}");
        assert!(f.iter().all(|f| f.with_y(0.0).length() <= 0.5 * f.y + 1e-9));
    }

    #[test]
    fn cone_projection_is_idempotent_and_never_moves_inside_points() {
        let inside = Vec3::new(1.0, 10.0, -2.0);
        assert!((into_cone(inside, 0.5, 100.0) - inside).length() < 1e-12);
        let outside = into_cone(Vec3::new(30.0, 10.0, 0.0), 0.5, 100.0);
        assert!((outside.x - 0.5 * outside.y).abs() < 1e-12);
        let moved = Vec3::new(30.0, 10.0, 0.0) - outside;
        assert!(moved.dot(outside).abs() < 1e-9, "{outside}");
        assert!((into_cone(outside, 0.5, 100.0) - outside).length() < 1e-12);
        assert_eq!(
            into_cone(Vec3::new(1.0, -10.0, 0.0), 0.5, 100.0),
            Vec3::ZERO
        );
    }
}
