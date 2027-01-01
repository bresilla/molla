//! Physics of the fleet and its checks: one field of arms, a double-precision twin of some of
//! them on the CPU, and a few arms simulated alone.

use super::plan::*;
use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_sim::{BodyParams, Contacts, Control, JointTargetMode, Model, ModelBuilder, State};
use molla_solvers::kernels::{FeatherstoneExecution, FeatherstoneRounding};
use molla_solvers::{BatchIkConfig, BatchIkSolver, FeatherstoneSolver, GpuGravityComp, Solver};

/// Distance between neighbouring arms (m).
pub const SPACING: f64 = 1.4;
const _: () = assert!(SPACING > 2.0 * (UPPER + FORE + HAND));

/// Longest step of the scene (s).
pub const DT: f64 = 1.0 / 240.0;
/// Heights of the seven joints over the floor with the arm upright (m).
const JOINTS: [f64; DOFS] = [
    0.12,
    SHOULDER,
    SHOULDER + 0.13,
    SHOULDER + UPPER,
    SHOULDER + UPPER + 0.12,
    SHOULDER + UPPER + FORE,
    SHOULDER + UPPER + FORE + 0.05,
];
/// Tip in the frame of the last link (m).
pub const TIP: Vec3 = Vec3::new(0.0, 0.0, HAND - 0.05);
/// Mass (kg) and radius (m) of the round links.
const LINKS: [(f64, f64); DOFS] = [
    (1.2, 0.060),
    (0.9, 0.050),
    (0.8, 0.045),
    (0.6, 0.045),
    (0.5, 0.040),
    (0.3, 0.030),
    (0.25, 0.030),
];
/// Turning inertia of the motors behind their gears (kg m²).
const ROTORS: [f64; DOFS] = [0.1, 0.1, 0.06, 0.06, 0.02, 0.02, 0.01];
/// Stiffness (N m/rad) and damping (N m s/rad) of the joint drives.
const KP: [f64; DOFS] = [250.0, 250.0, 100.0, 100.0, 20.0, 20.0, 6.0];
const KD: [f64; DOFS] = [20.0, 20.0, 8.0, 8.0, 1.2, 1.2, 0.4];
/// Largest torque of each motor (N m).
const TORQUE: [f64; DOFS] = [25.0, 25.0, 14.0, 14.0, 5.0, 5.0, 2.0];
const GRAVITY: f64 = 9.81;

/// Tip closer to the goal than this counts as there (m).
pub const THERE: f64 = 0.010;
/// Two arms with every joint closer than this are taken for the same arm (rad).
const SAME: f64 = 1.0e-3;
/// Arms with a twin: columns and rows of an even grid over the field.
const TWINS: [usize; 2] = [8, 5];

/// Deliberate mistake in the simulation, for showing that the checks see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    /// One arm stands 5 mm beside its place.
    Displaced,
    /// The motors do not carry the weight of the links.
    NoGravityCompensation,
    /// One arm does what its neighbour does.
    Copied,
    /// One shoulder motor gives a tenth of its torque.
    WeakMotor,
    /// One arm starts 0.01 rad before the stop of its elbow.
    AtStop,
    /// One forearm is 5 % heavier than in its twin.
    HeavyLink,
    /// The arms simulated alone start 1e-6 rad off.
    Nudged,
}

/// A set of arms with solver, drives and state, on the GPU when built with an engine.
struct Bank {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: FeatherstoneSolver,
    lift: Option<GpuGravityComp>,
    limits: Vec<f64>,
    weightless: bool,
}

/// Arms standing at `places`, floor coordinates with Z up.
fn arms(places: &[Vec3], faulty: usize, fault: Fault) -> Result<Model> {
    let mut b = ModelBuilder::new();
    for (i, &place) in places.iter().enumerate() {
        let world = WorldId(i as u32);
        let hit = i == faulty;
        b.set_world_gravity(world, Vec3::NEG_Z * GRAVITY);
        b.begin_articulation();
        let mut parent = BodyId::NONE;
        for j in 0..DOFS {
            let end = JOINTS
                .get(j + 1)
                .copied()
                .unwrap_or(SHOULDER + UPPER + FORE + HAND);
            let length = end - JOINTS[j];
            let (mut mass, radius) = LINKS[j];
            if hit && fault == Fault::HeavyLink && j == 4 {
                mass *= 1.05;
            }
            let across = mass * (3.0 * radius * radius + length * length) / 12.0;
            let along = 0.5 * mass * radius * radius;
            let body = b.add_body(
                BodyParams::new()
                    .with_world(world)
                    .with_mass(mass)
                    .with_com(Vec3::Z * (0.5 * length))
                    .with_inertia(Mat3::from_diagonal(Vec3::new(across, across, along))),
            );
            let mut at = Vec3::Z * (JOINTS[j] - if j == 0 { 0.0 } else { JOINTS[j - 1] });
            if j == 0 {
                at += place;
                if hit && fault == Fault::Displaced {
                    at.x += 0.005;
                }
            }
            let axis = if j % 2 == 0 { Vec3::Z } else { Vec3::Y };
            let anchor = Transform::from_translation(at);
            let joint = b.add_joint_revolute(parent, body, anchor, Transform::IDENTITY, axis)?;
            let weak = hit && fault == Fault::WeakMotor && j == 1;
            b.set_joint_limits(joint, &[-STOPS[j]], &[STOPS[j]])?;
            b.set_joint_armature(joint, &[ROTORS[j]])?;
            b.set_joint_effort_limit(joint, &[TORQUE[j] * if weak { 0.1 } else { 1.0 }])?;
            parent = body;
        }
    }
    Ok(b.build()?)
}

impl Bank {
    fn new(
        engine: Option<&Engine>,
        places: &[Vec3],
        homes: &[[f64; DOFS]],
        faulty: usize,
        fault: Fault,
    ) -> Result<Self> {
        let mut model = arms(places, faulty, fault)?;
        let mut state = model.state()?;
        state
            .joint_q
            .host_mut()?
            .copy_from_slice(homes.as_flattened());
        molla_sim::eval_fk(&model, &mut state)?;
        let mut next = state.clone_host()?;
        let mut control = model.control();
        let limits = model.joint_effort_limit.host()?.to_vec();
        control
            .joint_target_mode
            .host_mut()?
            .fill(JointTargetMode::PositionVelocity as u32);
        for (d, kp) in control.joint_target_kp.host_mut()?.iter_mut().enumerate() {
            *kp = KP[d % DOFS];
        }
        for (d, kd) in control.joint_target_kd.host_mut()?.iter_mut().enumerate() {
            *kd = KD[d % DOFS];
        }
        control
            .joint_motor_max_force
            .host_mut()?
            .copy_from_slice(&limits);
        control
            .joint_target_pos
            .host_mut()?
            .copy_from_slice(homes.as_flattened());
        let (solver, lift) = if let Some(engine) = engine {
            let device = engine.device().ok_or("no GPU device")?;
            let queue = engine.queue().ok_or("no GPU queue")?;
            model.upload_to_device(device, queue)?;
            state.upload_to_device(device, queue)?;
            next.upload_to_device(device, queue)?;
            control.upload_to_device(device, queue)?;
            let solver = FeatherstoneSolver::new_gpu_with_options(
                engine,
                &model,
                FeatherstoneRounding::Storage,
                FeatherstoneExecution::FlatScratch,
            )?;
            (solver, Some(GpuGravityComp::new(engine, &model)?))
        } else {
            (FeatherstoneSolver::new_cpu(), None)
        };
        Ok(Self {
            model,
            state,
            next,
            control,
            contacts: Contacts::with_capacity(0),
            solver,
            lift,
            limits,
            weightless: fault == Fault::NoGravityCompensation,
        })
    }

    /// Hand the drives their targets and the torques that carry the links.
    fn command(&mut self, engine: Option<&Engine>, q: &[f64], qd: &[f64]) -> Result<()> {
        self.control.joint_target_pos.host_mut()?.copy_from_slice(q);
        self.control
            .joint_target_vel
            .host_mut()?
            .copy_from_slice(qd);
        if let (Some(engine), Some(lift)) = (engine, &self.lift) {
            let queue = engine.queue().ok_or("no GPU queue")?;
            self.control.joint_target_pos.upload(queue)?;
            self.control.joint_target_vel.upload(queue)?;
            if !self.weightless {
                lift.dispatch_into_control(engine, &self.model, &self.state, &self.control)?;
            }
        } else if !self.weightless {
            molla_solvers::apply_gravity_compensation(
                &self.model,
                &self.state,
                &mut self.control,
                true,
            )?;
        }
        Ok(())
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        self.solver.step(
            &self.model,
            &self.state,
            &self.control,
            &self.contacts,
            dt,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        Ok(())
    }

    /// Bring joint angles and rates, link poses and compensation torques to the host.
    fn read(&mut self, engine: Option<&Engine>) -> Result<()> {
        if let Some(engine) = engine {
            let device = engine.device().ok_or("no GPU device")?;
            let queue = engine.queue().ok_or("no GPU queue")?;
            self.state.joint_q.download(device, queue)?;
            self.state.joint_qd.download(device, queue)?;
            self.state.body_q.download(device, queue)?;
            self.control.joint_force.download(device, queue)?;
        }
        Ok(())
    }

    fn tip(&self, arm: usize) -> Result<Vec3> {
        Ok(self.state.body_q.host()?[arm * DOFS + DOFS - 1].transform_point(TIP))
    }
}

/// Allowed gap between the field and its twin: joint angle (rad) and tip (m).
///
/// Rounding of the 32-bit field, turned into a standing offset of each drive: of the angles in
/// the torque law, of the angle after every step, of the torques over 64 operations, and of the
/// link positions, which carry the distance `far` of the arm from the origin. The joints pull on
/// each other, which counts double. The tip adds the rounding of 14 frame changes at `far`.
fn twin_gap(far: f64, dt: f64) -> [f64; 2] {
    let unit = f64::from(f32::EPSILON) / 2.0;
    let joint = (0..DOFS)
        .map(|j| {
            let law = 2.0 * STOPS[j] * unit;
            let stored = KD[j] / KP[j] * STOPS[j] * unit / dt;
            let torque = 64.0 * unit * TORQUE[j] / KP[j];
            let carried: f64 = GRAVITY * LINKS[j..].iter().map(|l| l.0).sum::<f64>();
            let place = unit * far * carried / KP[j];
            2.0 * (law + stored + torque + place)
        })
        .fold(0.0, f64::max);
    let lever = UPPER + FORE + HAND;
    [
        joint,
        DOFS as f64 * joint * lever + 14.0 * 3f64.sqrt() * unit * far,
    ]
}

/// Worst values over the run.
#[derive(Clone)]
struct Audit {
    due: usize,
    reached: usize,
    rest: f64,
    distinct: usize,
    joint_gap: f64,
    tip_gap: f64,
    changed: usize,
    torque: f64,
    room: f64,
}

pub struct Fleet {
    engine: Option<Engine>,
    ik: BatchIkSolver,
    pub plan: Plan,
    pub places: Vec<Vec3>,
    field: Bank,
    twin: Bank,
    solos: Vec<Bank>,
    /// Arms of the field that have a twin, and those that also run alone.
    twins: Vec<usize>,
    alone: Vec<usize>,
    pub time: f64,
    frames: usize,
    /// Tip at the current goal, and how far the colour of the arm shows it (0 to 1).
    pub there: Vec<bool>,
    pub green: Vec<f64>,
    pub touched: usize,
    audit: Audit,
    /// Longest step (s).
    dt: f64,
    q: Vec<f64>,
    qd: Vec<f64>,
}

impl Fleet {
    pub fn new(engine: Option<Engine>, field: [usize; 2], dt: f64, fault: Fault) -> Result<Self> {
        let [columns, rows] = field;
        let count = columns * rows;
        let middle = |k: usize, n: usize| (k as f64 - 0.5 * (n - 1) as f64) * SPACING;
        let places: Vec<Vec3> = (0..count)
            .map(|i| Vec3::new(middle(i % columns, columns), middle(i / columns, rows), 0.0))
            .collect();
        let twins: Vec<usize> = (0..TWINS[0] * TWINS[1])
            .map(|k| {
                let column = (k % TWINS[0]) * (columns - 1) / (TWINS[0] - 1);
                let row = (k / TWINS[0]) * (rows - 1) / (TWINS[1] - 1);
                row * columns + column
            })
            .collect();
        let alone = vec![twins[0], twins[TWINS[0] + 2], twins[20], twins[39]];
        let faulty = twins[TWINS[0] + 1];

        let mut names: Vec<u64> = (0..count as u64).collect();
        if fault == Fault::Copied {
            names[faulty] = names[faulty + 1];
        }
        let mut far: Vec<f64> = places.iter().map(|p| p.length()).collect();
        if fault == Fault::Copied {
            far[faulty] = far[faulty + 1];
        }
        let mut plan = Plan::new(names, &far);
        if fault == Fault::AtStop {
            plan.set_home(faulty, [0.0, 0.0, 0.0, STOPS[3] - 0.01, 0.0, 0.0, 0.0]);
        }
        let homes: Vec<_> = (0..count).map(|a| plan.home(a)).collect();
        let pick = |arms: &[usize]| -> (Vec<Vec3>, Vec<[f64; DOFS]>) {
            arms.iter().map(|&a| (places[a], homes[a])).unzip()
        };

        let one = arms(&[Vec3::ZERO], 1, Fault::None)?;
        let ee = DOFS - 1;
        let mut ik = match &engine {
            Some(engine) => BatchIkSolver::new_gpu(engine, &one, 0, ee)?,
            None => BatchIkSolver::new(&one, 0, ee)?,
        }
        .with_config(BatchIkConfig::default());
        for (j, stop) in STOPS.iter().enumerate() {
            ik.set_limit(j, STOP_ROOM - stop, stop - STOP_ROOM);
        }

        let gpu = engine.as_ref();
        let mut field = Bank::new(gpu, &places, &homes, faulty, fault)?;
        let (at, home) = pick(&twins);
        let twin = Bank::new(None, &at, &home, count, Fault::None)?;
        let mut solos = Vec::new();
        for &a in &alone {
            let (at, mut home) = pick(&[a]);
            if fault == Fault::Nudged {
                home[0][0] += 1e-6;
            }
            solos.push(Bank::new(gpu, &at, &home, count, Fault::None)?);
        }
        field.read(gpu)?;
        let mut fleet = Self {
            engine,
            ik,
            plan,
            places,
            field,
            twin,
            solos,
            twins,
            alone,
            time: 0.0,
            frames: 0,
            there: vec![false; count],
            green: vec![0.0; count],
            touched: 0,
            audit: Audit {
                due: 0,
                reached: 0,
                rest: 0.0,
                distinct: count,
                joint_gap: 0.0,
                tip_gap: 0.0,
                changed: 0,
                torque: 0.0,
                room: f64::INFINITY,
            },
            dt,
            q: vec![0.0; count * DOFS],
            qd: vec![0.0; count * DOFS],
        };
        fleet.count_distinct()?;
        Ok(fleet)
    }

    pub fn count(&self) -> usize {
        self.places.len()
    }

    /// Joint angles and rates asked of every arm at `time`.
    fn commands(plan: &Plan, time: f64, q: &mut [f64], qd: &mut [f64]) {
        let rows = q.chunks_exact_mut(DOFS).zip(qd.chunks_exact_mut(DOFS));
        for (arm, (q, qd)) in rows.enumerate() {
            let [angles, rates] = plan.command(arm, time);
            q.copy_from_slice(&angles);
            qd.copy_from_slice(&rates);
        }
    }

    /// Advance by one frame: close the rests that end in it, give the new goals, step the
    /// field, the twin and the single arms with the same commands, and read everything back.
    pub fn advance(&mut self, dt: f64) -> Result<()> {
        let until = self.time + dt;
        let due = self.plan.due(until);
        for &a in &due {
            if self.plan.cycle[a] > 0 {
                let miss = self.miss(a)?;
                self.audit.due += 1;
                self.audit.reached += usize::from(miss <= THERE);
                self.audit.rest = self.audit.rest.max(miss);
            }
            self.there[a] = false;
        }
        self.plan.renew(&due, &mut self.ik)?;
        let steps = (dt / self.dt).round().max(1.0) as usize;
        let h = dt / steps as f64;
        for k in 0..steps {
            self.command(self.time + k as f64 * h)?;
            self.field.step(h)?;
            self.twin.step(h)?;
            for solo in &mut self.solos {
                solo.step(h)?;
            }
        }
        self.time = until;
        self.frames += 1;
        self.command(until)?;
        let gpu = self.engine.as_ref();
        self.field.read(gpu)?;
        for solo in &mut self.solos {
            solo.read(gpu)?;
        }
        self.look(dt)?;
        self.compare()?;
        if self.frames.is_multiple_of(30) {
            self.count_distinct()?;
        }
        Ok(())
    }

    fn command(&mut self, time: f64) -> Result<()> {
        Self::commands(&self.plan, time, &mut self.q, &mut self.qd);
        let gpu = self.engine.as_ref();
        self.field.command(gpu, &self.q, &self.qd)?;
        let pick = |arms: &[usize], all: &[f64]| -> Vec<f64> {
            arms.iter()
                .flat_map(|&a| all[a * DOFS..(a + 1) * DOFS].iter().copied())
                .collect()
        };
        self.twin.command(
            None,
            &pick(&self.twins, &self.q),
            &pick(&self.twins, &self.qd),
        )?;
        for (solo, a) in self.solos.iter_mut().zip(&self.alone) {
            solo.command(gpu, &pick(&[*a], &self.q), &pick(&[*a], &self.qd))?;
        }
        Ok(())
    }

    /// Distance from the tip of `arm` to its goal (m).
    fn miss(&self, arm: usize) -> Result<f64> {
        let goal = self.places[arm] + self.plan.goal[arm];
        Ok((self.field.tip(arm)? - goal).length())
    }

    /// Arrivals, colours, torques and room before the stops of every arm.
    fn look(&mut self, dt: f64) -> Result<()> {
        for a in 0..self.count() {
            let there = self.plan.cycle[a] > 0 && self.miss(a)? <= THERE;
            self.touched += usize::from(there && !self.there[a]);
            self.there[a] |= there;
            let fade = dt / if there { 0.12 } else { 0.25 };
            let step = if there { fade } else { -fade };
            self.green[a] = (self.green[a] + step).clamp(0.0, 1.0);
        }
        let (q, qd) = (
            self.field.state.joint_q.host()?,
            self.field.state.joint_qd.host()?,
        );
        let lift = self.field.control.joint_force.host()?;
        for d in 0..q.len() {
            let j = d % DOFS;
            let drive = KP[j] * (self.q[d] - q[d]) + KD[j] * (self.qd[d] - qd[d]);
            let share = drive.abs().max((drive + lift[d]).abs()) / self.field.limits[d];
            self.audit.torque = self.audit.torque.max(share);
            self.audit.room = self.audit.room.min(STOPS[j] - q[d].abs());
        }
        Ok(())
    }

    /// Field against twin, and field against the arms simulated alone.
    fn compare(&mut self) -> Result<()> {
        let q = self.field.state.joint_q.host()?;
        let qd = self.field.state.joint_qd.host()?;
        let twin = self.twin.state.joint_q.host()?;
        for (k, &a) in self.twins.iter().enumerate() {
            for j in 0..DOFS {
                let gap = (q[a * DOFS + j] - twin[k * DOFS + j]).abs();
                self.audit.joint_gap = self.audit.joint_gap.max(gap);
            }
            let gap = (self.field.tip(a)? - self.twin.tip(k)?).length();
            self.audit.tip_gap = self.audit.tip_gap.max(gap);
        }
        for (solo, &a) in self.solos.iter().zip(&self.alone) {
            let own = [solo.state.joint_q.host()?, solo.state.joint_qd.host()?];
            for (all, own) in [q, qd].into_iter().zip(own) {
                let field = &all[a * DOFS..(a + 1) * DOFS];
                let differ = |(a, b): &(&f64, &f64)| a.to_bits() != b.to_bits();
                self.audit.changed += field.iter().zip(own).filter(differ).count();
            }
        }
        Ok(())
    }

    /// Arms that no other arm equals within [`SAME`] in every joint, by a sweep over the angle
    /// of the first joint.
    fn count_distinct(&mut self) -> Result<()> {
        let q = self.field.state.joint_q.host()?;
        let pose = |a: usize| &q[a * DOFS..(a + 1) * DOFS];
        let mut order: Vec<usize> = (0..self.count()).collect();
        order.sort_by(|&a, &b| pose(a)[0].total_cmp(&pose(b)[0]));
        let mut own = vec![true; self.count()];
        for (k, &a) in order.iter().enumerate() {
            for &b in &order[k + 1..] {
                if pose(b)[0] - pose(a)[0] > SAME {
                    break;
                }
                if pose(a)
                    .iter()
                    .zip(pose(b))
                    .all(|(x, y)| (x - y).abs() <= SAME)
                {
                    (own[a], own[b]) = (false, false);
                }
            }
        }
        let distinct = own.iter().filter(|own| **own).count();
        self.audit.distinct = self.audit.distinct.min(distinct);
        Ok(())
    }

    /// Link poses of `arm`, Z up.
    pub fn links(&self, arm: usize) -> &[Transform] {
        self.field
            .state
            .body_q
            .host()
            .map_or(&[], |poses| &poses[arm * DOFS..(arm + 1) * DOFS])
    }

    pub fn sample(&self) -> Result<Sample> {
        let state = &self.field.state;
        let numbers = [
            &state.joint_q,
            &state.joint_qd,
            &self.field.control.joint_force,
        ];
        let mut finite = true;
        for list in numbers {
            finite &= list.host()?.iter().all(|v| v.is_finite());
        }
        let mut low = f64::INFINITY;
        for (b, pose) in state.body_q.host()?.iter().enumerate() {
            finite &= pose.position.is_finite() && pose.rotation.is_finite();
            let radius = LINKS[b % DOFS].1;
            low = low.min(pose.position.z - radius);
            if b % DOFS == DOFS - 1 {
                low = low.min(pose.transform_point(TIP).z - radius);
            }
        }
        Ok(Sample {
            finite,
            energy: None,
            clearance: Some(low),
        })
    }

    pub fn checks(&self) -> Vec<Check> {
        let far = self.places.iter().map(|p| p.length()).fold(0.0, f64::max);
        let [joint, tip] = twin_gap(far, self.dt);
        let a = &self.audit;
        let count = self.count() as f64;
        vec![
            Check::at_least("arms in a state of their own", a.distinct as f64, count, ""),
            Check::at_least(
                format!("targets held to the end of the rest, of {} due", a.due),
                a.reached as f64,
                a.due as f64,
                "",
            ),
            Check::at_most(
                "farthest tip from its target after the rest",
                1e3 * a.rest,
                1e3 * (GOAL_FIT + tip),
                "mm",
            ),
            Check::at_most(
                format!(
                    "joint angle against {} double-precision twins",
                    self.twins.len()
                ),
                1e6 * a.joint_gap,
                1e6 * joint,
                "urad",
            ),
            Check::at_most(
                "tip against the double-precision twins",
                1e6 * a.tip_gap,
                1e6 * tip,
                "um",
            ),
            Check::at_most(
                format!(
                    "numbers that change when {} arms run alone",
                    self.alone.len()
                ),
                a.changed as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "largest motor torque asked for",
                100.0 * a.torque,
                100.0,
                "%",
            ),
            Check::at_least("smallest room before a joint stop", a.room, 0.08, "rad"),
        ]
    }
}

#[cfg(test)]
mod speed;
