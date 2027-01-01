//! Pure-Rust vectorized multi-arm RL manipulation environment built on Molla's
//! Featherstone solver, per-joint armature, batched HJCD-LM IK, RNEA gravity
//! compensation, and masked per-world reset.

#[cfg(feature = "gpu")]
use crate::compute::Engine;
use crate::core::{BodyId, Error, Result, WorldId};
#[cfg(feature = "gpu")]
use crate::kernels::{FeatherstoneExecution, FeatherstoneRounding};
use crate::math::{Mat3, Quat, Real, Transform, Vec3};
use crate::sim::{BodyParams, Contacts, Control, Model, ModelBuilder, State, eval_fk};
use crate::{
    ArmController, ArmPdConfig, BatchIkConfig, FeatherstoneSolver, IkTarget, Solver, WorldResetter,
};

const ARM_DOFS: usize = 7;
const LINK_LENGTHS: [Real; ARM_DOFS] = [0.28, 0.30, 0.25, 0.25, 0.20, 0.16, 0.12];
const JOINT_AXES: [Vec3; ARM_DOFS] = [
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
];
const HOME_Q: [Real; ARM_DOFS] = [0.0, -0.45, 0.0, 1.05, 0.0, 0.55, 0.0];

/// Action-space parameterization for [`VectorizedArmEnv`].
#[derive(Clone, Copy, Debug)]
pub enum ArmActionMode {
    /// Per-env 7-D delta joint targets clamped to joint limits.
    JointPosition { max_delta: Real },
    /// Per-env 3-D (position) or 6-D (position + axis-angle) delta EE pose
    /// solved across all worlds in one [`BatchIkSolver`](crate::BatchIkSolver) call.
    CartesianDeltaPose {
        max_pos_delta: Real,
        max_rot_delta: Real,
        control_orientation: bool,
    },
}

impl Default for ArmActionMode {
    fn default() -> Self {
        Self::CartesianDeltaPose {
            max_pos_delta: 0.05,
            max_rot_delta: 0.15,
            control_orientation: false,
        }
    }
}

/// Configuration for [`VectorizedArmEnv`].
#[derive(Clone, Debug)]
pub struct ArmEnvConfig {
    pub num_envs: usize,
    /// Picks the targets: target `n` of world `i` depends on `seed`, `i` and `n` only.
    pub seed: u64,
    pub dt: Real,
    pub control_decimation: usize,
    pub max_episode_steps: u32,
    pub action_mode: ArmActionMode,
    pub kp: Real,
    pub kd: Real,
    pub max_force: Real,
    pub armature: Real,
    pub gravity: Vec3,
    pub gravity_compensation: bool,
    pub ik_config: BatchIkConfig,
    pub success_threshold: Real,
}

impl Default for ArmEnvConfig {
    fn default() -> Self {
        Self {
            num_envs: 100,
            seed: 0,
            dt: 1.0 / 240.0,
            control_decimation: 4,
            max_episode_steps: 200,
            action_mode: ArmActionMode::default(),
            kp: 220.0,
            kd: 28.0,
            max_force: 250.0,
            armature: 0.08,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            gravity_compensation: true,
            ik_config: BatchIkConfig::realtime_rl(),
            success_threshold: 0.025,
        }
    }
}

/// Contiguous batched step output for all parallel arm environments.
#[derive(Clone, Debug)]
pub struct ArmStepOutput {
    /// Flat row-major observations `[num_envs * obs_dim]`:
    /// `[q(7), qd(7), ee_pos(3), goal_pos(3), goal_pos - ee_pos(3)]`.
    pub obs: Vec<f32>,
    pub rewards: Vec<f32>,
    pub dones: Vec<bool>,
    pub ee_pos: Vec<Vec3>,
    pub ee_err: Vec<f32>,
}

/// Vectorized parallel 7-DOF robot-arm RL environment (CPU or GPU).
pub struct VectorizedArmEnv {
    cfg: ArmEnvConfig,
    model: Model,
    ee_bodies: Vec<usize>,
    state_a: State,
    state_b: State,
    control: Control,
    contacts: Contacts,
    solver: FeatherstoneSolver,
    controller: ArmController,
    resetter: WorldResetter,
    goals: Vec<Vec3>,
    goal_rots: Vec<Quat>,
    episode_steps: Vec<u32>,
    /// Targets drawn so far in each world.
    targets_drawn: Vec<u32>,
    target_scratch: Vec<IkTarget>,
    q_target_scratch: Vec<Real>,
    #[cfg(feature = "gpu")]
    engine: Option<Engine>,
}

impl VectorizedArmEnv {
    /// Construct a CPU vectorized environment with `cfg.num_envs` isolated worlds.
    pub fn new_cpu(cfg: ArmEnvConfig) -> Result<Self> {
        validate_cfg(&cfg)?;
        let (model, ee_bodies) = build_multi_arm_model(&cfg)?;
        let mut initial = model.state()?;
        set_home_pose(&model, &mut initial, cfg.num_envs)?;

        let state_a = initial.clone_host()?;
        let state_b = initial.clone_host()?;
        let resetter = WorldResetter::new_cpu(initial);

        let arts: Vec<usize> = (0..cfg.num_envs).collect();
        let mut pd = ArmPdConfig::uniform(ARM_DOFS, cfg.kp, cfg.kd, cfg.max_force);
        pd.gravity_compensation = cfg.gravity_compensation;
        let controller =
            ArmController::new_cpu(&model, arts, BodyId(ee_bodies[0] as u32), cfg.ik_config, pd)?;

        let mut control = model.control();
        controller.configure_drives(&mut control)?;
        let home_targets = repeat_home(cfg.num_envs);
        controller.set_joint_targets(&home_targets, &mut control)?;

        let solver = FeatherstoneSolver::new_cpu();
        let mut env = Self {
            goals: vec![Vec3::ZERO; cfg.num_envs],
            goal_rots: vec![Quat::IDENTITY; cfg.num_envs],
            episode_steps: vec![0; cfg.num_envs],
            targets_drawn: vec![0; cfg.num_envs],
            target_scratch: Vec::with_capacity(cfg.num_envs),
            q_target_scratch: vec![0.0; cfg.num_envs * ARM_DOFS],
            cfg,
            model,
            ee_bodies,
            state_a,
            state_b,
            control,
            contacts: Contacts::with_capacity(0),
            solver,
            controller,
            resetter,
            #[cfg(feature = "gpu")]
            engine: None,
        };
        env.sample_goals_for_mask(&vec![true; env.cfg.num_envs]);
        Ok(env)
    }

    /// Construct a GPU-accelerated vectorized environment using `FlatScratch`
    /// Featherstone, GPU `BatchIkSolver`, `GpuGravityComp`, and GPU `WorldResetter`.
    #[cfg(feature = "gpu")]
    pub fn new_gpu(engine: Engine, cfg: ArmEnvConfig) -> Result<Self> {
        validate_cfg(&cfg)?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("VectorizedArmEnv::new_gpu: no device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("VectorizedArmEnv::new_gpu: no queue".into()))?
            .clone();

        let (mut model, ee_bodies) = build_multi_arm_model(&cfg)?;
        model.upload_to_device(&device, &queue)?;

        let mut initial = model.state()?;
        set_home_pose(&model, &mut initial, cfg.num_envs)?;

        let mut state_a = initial.clone_host()?;
        let mut state_b = initial.clone_host()?;
        state_a.upload_to_device(&device, &queue)?;
        state_b.upload_to_device(&device, &queue)?;
        let resetter = WorldResetter::new_gpu(&engine, &model, initial)?;

        let arts: Vec<usize> = (0..cfg.num_envs).collect();
        let mut pd = ArmPdConfig::uniform(ARM_DOFS, cfg.kp, cfg.kd, cfg.max_force);
        pd.gravity_compensation = cfg.gravity_compensation;
        let controller = ArmController::new_gpu(
            &engine,
            &model,
            arts,
            BodyId(ee_bodies[0] as u32),
            cfg.ik_config,
            pd,
        )?;

        let mut control = model.control();
        controller.configure_drives(&mut control)?;
        let home_targets = repeat_home(cfg.num_envs);
        controller.set_joint_targets(&home_targets, &mut control)?;
        control.upload_to_device(&device, &queue)?;

        let solver = FeatherstoneSolver::new_gpu_with_options(
            &engine,
            &model,
            FeatherstoneRounding::Storage,
            FeatherstoneExecution::FlatScratch,
        )?;

        let mut env = Self {
            goals: vec![Vec3::ZERO; cfg.num_envs],
            goal_rots: vec![Quat::IDENTITY; cfg.num_envs],
            episode_steps: vec![0; cfg.num_envs],
            targets_drawn: vec![0; cfg.num_envs],
            target_scratch: Vec::with_capacity(cfg.num_envs),
            q_target_scratch: vec![0.0; cfg.num_envs * ARM_DOFS],
            cfg,
            model,
            ee_bodies,
            state_a,
            state_b,
            control,
            contacts: Contacts::with_capacity(0),
            solver,
            controller,
            resetter,
            engine: Some(engine),
        };
        env.sample_goals_for_mask(&vec![true; env.cfg.num_envs]);
        Ok(env)
    }

    pub fn num_envs(&self) -> usize {
        self.cfg.num_envs
    }

    pub fn n_dofs(&self) -> usize {
        ARM_DOFS
    }

    pub fn obs_dim(&self) -> usize {
        2 * ARM_DOFS + 9
    }

    pub fn action_dim(&self) -> usize {
        match self.cfg.action_mode {
            ArmActionMode::JointPosition { .. } => ARM_DOFS,
            ArmActionMode::CartesianDeltaPose {
                control_orientation,
                ..
            } => {
                if control_orientation {
                    6
                } else {
                    3
                }
            }
        }
    }

    pub fn goals(&self) -> &[Vec3] {
        &self.goals
    }

    pub fn set_goals(&mut self, goals: &[Vec3]) -> Result<()> {
        if goals.len() != self.cfg.num_envs {
            return Err(Error::Build(format!(
                "VectorizedArmEnv::set_goals: len {} != num_envs {}",
                goals.len(),
                self.cfg.num_envs
            )));
        }
        self.goals.copy_from_slice(goals);
        Ok(())
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn state(&self) -> &State {
        &self.state_a
    }

    /// Reset all environments to home pose with freshly sampled reachable goals.
    pub fn reset_all(&mut self) -> Result<Vec<f32>> {
        let mask = vec![true; self.cfg.num_envs];
        self.reset_masked(&mask)?;
        self.observe()
    }

    /// Reset only environments where `mask[i]` is true; unmasked environments
    /// retain their exact physics state, velocity, and goals.
    pub fn reset_masked(&mut self, mask: &[bool]) -> Result<()> {
        if mask.len() != self.cfg.num_envs {
            return Err(Error::Build(format!(
                "VectorizedArmEnv::reset_masked: mask len {} != num_envs {}",
                mask.len(),
                self.cfg.num_envs
            )));
        }
        if !mask.iter().any(|&m| m) {
            return Ok(());
        }
        self.resetter
            .reset_worlds(&self.model, &mut self.state_a, mask)?;
        // Sync host state mirrors when GPU-backed so subsequent observations/IK see reset poses.
        #[cfg(feature = "gpu")]
        if let Some(engine) = &self.engine {
            let device = engine.device().unwrap();
            let queue = engine.queue().unwrap();
            self.state_a.joint_q.download(device, queue)?;
            self.state_a.joint_qd.download(device, queue)?;
            self.state_a.body_q.download(device, queue)?;
        }

        let target_pos = self.control.joint_target_pos.host_mut()?;
        for (w, &do_reset) in mask.iter().enumerate() {
            if do_reset {
                self.episode_steps[w] = 0;
                target_pos[w * ARM_DOFS..(w + 1) * ARM_DOFS].copy_from_slice(&HOME_Q);
            }
        }
        self.sample_goals_for_mask(mask);
        Ok(())
    }

    /// Collect current observations `[num_envs * obs_dim]`.
    pub fn observe(&self) -> Result<Vec<f32>> {
        let q = self.state_a.joint_q.host()?;
        let qd = self.state_a.joint_qd.host()?;
        let body_q = self.state_a.body_q.host()?;
        let mut obs = Vec::with_capacity(self.cfg.num_envs * self.obs_dim());
        for w in 0..self.cfg.num_envs {
            let base = w * ARM_DOFS;
            for d in 0..ARM_DOFS {
                obs.push(q[base + d] as f32);
            }
            for d in 0..ARM_DOFS {
                obs.push(qd[base + d] as f32);
            }
            let ee = body_q[self.ee_bodies[w]].position;
            let goal = self.goals[w];
            let delta = goal - ee;
            obs.extend_from_slice(&[
                ee.x as f32,
                ee.y as f32,
                ee.z as f32,
                goal.x as f32,
                goal.y as f32,
                goal.z as f32,
                delta.x as f32,
                delta.y as f32,
                delta.z as f32,
            ]);
        }
        Ok(obs)
    }

    /// Advance all parallel environments by one RL step (`control_decimation`
    /// physics substeps of `dt`) using normalized actions in `[-1, 1]`.
    pub fn step(&mut self, actions: &[f32]) -> Result<ArmStepOutput> {
        let act_dim = self.action_dim();
        let expected = self.cfg.num_envs * act_dim;
        if actions.len() != expected {
            return Err(Error::Build(format!(
                "VectorizedArmEnv::step: actions len {} != expected {expected}",
                actions.len()
            )));
        }

        // Convert RL actions into joint targets (either direct delta-q or batched Cartesian IK).
        match self.cfg.action_mode {
            ArmActionMode::JointPosition { max_delta } => {
                let q_cur = self.state_a.joint_q.host()?;
                for i in 0..self.cfg.num_envs * ARM_DOFS {
                    let a = (actions[i] as Real).clamp(-1.0, 1.0);
                    self.q_target_scratch[i] = q_cur[i] + a * max_delta;
                }
                self.controller
                    .set_joint_targets(&self.q_target_scratch, &mut self.control)?;
            }
            ArmActionMode::CartesianDeltaPose {
                max_pos_delta,
                max_rot_delta,
                control_orientation,
            } => {
                let body_q = self.state_a.body_q.host()?;
                self.target_scratch.clear();
                for w in 0..self.cfg.num_envs {
                    let a = &actions[w * act_dim..(w + 1) * act_dim];
                    let cur = body_q[self.ee_bodies[w]];
                    let dp = Vec3::new(
                        (a[0] as Real).clamp(-1.0, 1.0) * max_pos_delta,
                        (a[1] as Real).clamp(-1.0, 1.0) * max_pos_delta,
                        (a[2] as Real).clamp(-1.0, 1.0) * max_pos_delta,
                    );
                    let target_pos = cur.position + dp;
                    let target = if control_orientation {
                        let rot_vec = Vec3::new(
                            (a[3] as Real).clamp(-1.0, 1.0) * max_rot_delta,
                            (a[4] as Real).clamp(-1.0, 1.0) * max_rot_delta,
                            (a[5] as Real).clamp(-1.0, 1.0) * max_rot_delta,
                        );
                        let angle = rot_vec.length();
                        let dq = if angle > 1.0e-8 {
                            Quat::from_axis_angle(rot_vec / angle, angle)
                        } else {
                            Quat::IDENTITY
                        };
                        IkTarget::pose(target_pos, (dq * cur.rotation).normalize())
                    } else {
                        IkTarget::position(target_pos)
                    };
                    self.target_scratch.push(target);
                }
                let _ = self.controller.set_cartesian_targets(
                    &self.state_a,
                    &self.target_scratch,
                    &mut self.control,
                )?;
            }
        }

        // Upload updated joint position targets once per RL step on GPU.
        #[cfg(feature = "gpu")]
        let is_gpu = self.engine.is_some();
        #[cfg(not(feature = "gpu"))]
        let is_gpu = false;

        if is_gpu {
            #[cfg(feature = "gpu")]
            {
                let engine = self.engine.as_ref().unwrap();
                let device = engine.device().unwrap();
                let queue = engine.queue().unwrap();
                self.control.joint_target_pos.upload(queue)?;
                for _ in 0..self.cfg.control_decimation {
                    self.controller.apply_feedforward_gpu(
                        engine,
                        &self.model,
                        &self.state_a,
                        &self.control,
                    )?;
                    self.solver.step(
                        &self.model,
                        &self.state_a,
                        &self.control,
                        &self.contacts,
                        self.cfg.dt,
                        &mut self.state_b,
                    )?;
                    std::mem::swap(&mut self.state_a, &mut self.state_b);
                }
                self.state_a.joint_q.download(device, queue)?;
                self.state_a.joint_qd.download(device, queue)?;
                self.state_a.body_q.download(device, queue)?;
            }
        } else {
            for _ in 0..self.cfg.control_decimation {
                self.controller.apply_feedforward_cpu(
                    &self.model,
                    &self.state_a,
                    &mut self.control,
                )?;
                self.solver.step(
                    &self.model,
                    &self.state_a,
                    &self.control,
                    &self.contacts,
                    self.cfg.dt,
                    &mut self.state_b,
                )?;
                std::mem::swap(&mut self.state_a, &mut self.state_b);
            }
        }

        // Compute observations, rewards, and episode termination flags.
        let obs = self.observe()?;
        let body_q = self.state_a.body_q.host()?;
        let mut rewards = Vec::with_capacity(self.cfg.num_envs);
        let mut dones = Vec::with_capacity(self.cfg.num_envs);
        let mut ee_pos = Vec::with_capacity(self.cfg.num_envs);
        let mut ee_err = Vec::with_capacity(self.cfg.num_envs);
        for w in 0..self.cfg.num_envs {
            self.episode_steps[w] += 1;
            let pos = body_q[self.ee_bodies[w]].position;
            let dist = (self.goals[w] - pos).length();
            let reached = dist <= self.cfg.success_threshold;
            let done = reached || self.episode_steps[w] >= self.cfg.max_episode_steps;
            let reward = (-dist + if reached { 1.0 } else { 0.0 }) as f32;
            ee_pos.push(pos);
            ee_err.push(dist as f32);
            rewards.push(reward);
            dones.push(done);
        }

        Ok(ArmStepOutput {
            obs,
            rewards,
            dones,
            ee_pos,
            ee_err,
        })
    }

    /// Step all environments and automatically reset any finished episodes via
    /// [`Self::reset_masked`], returning the terminal rewards/dones and post-reset
    /// observations.
    pub fn step_auto_reset(&mut self, actions: &[f32]) -> Result<ArmStepOutput> {
        let mut out = self.step(actions)?;
        if out.dones.iter().any(|&d| d) {
            self.reset_masked(&out.dones)?;
            out.obs = self.observe()?;
        }
        Ok(out)
    }

    /// Shares (0 to 1) of the joint ranges at which the next target of `world` lies.
    fn next_target_shares(&self, world: usize) -> [Real; ARM_DOFS] {
        target_shares(self.cfg.seed, world as u32, self.targets_drawn[world])
    }

    fn sample_goals_for_mask(&mut self, mask: &[bool]) {
        let chain = self.controller.chain();
        for (w, &do_sample) in mask.iter().enumerate() {
            if !do_sample {
                continue;
            }
            let shares = self.next_target_shares(w);
            let mut q = [0.0; ARM_DOFS];
            for d in 0..ARM_DOFS {
                let span = if d % 2 == 0 { 0.7 } else { 0.55 };
                q[d] = HOME_Q[d] + (shares[d] - 0.5) * 2.0 * span;
            }
            let tf = chain.fk(Transform::IDENTITY, Vec3::ZERO, &q);
            self.goals[w] = tf.position;
            self.goal_rots[w] = tf.rotation;
            self.targets_drawn[w] = self.targets_drawn[w].wrapping_add(1);
        }
    }
}

/// Random bits of a counter: the pcg4d hash of Jarzynski and Olano, on `u32` only.
fn pcg4d(counter: [u32; 4]) -> [u32; 4] {
    let mut v = counter.map(|c| c.wrapping_mul(1_664_525).wrapping_add(1_013_904_223));
    let mix = |v: &mut [u32; 4]| {
        for (to, a, b) in [(0, 1, 3), (1, 2, 0), (2, 0, 1), (3, 1, 2)] {
            v[to] = v[to].wrapping_add(v[a].wrapping_mul(v[b]));
        }
    };
    mix(&mut v);
    v = v.map(|c| c ^ (c >> 16));
    mix(&mut v);
    v
}

/// Shares (0 to 1) of the joint ranges at which target number `draw` of `world` lies.
fn target_shares(seed: u64, world: u32, draw: u32) -> [Real; ARM_DOFS] {
    let key = pcg4d([seed as u32, (seed >> 32) as u32, world, draw]);
    let bits = [
        pcg4d(key),
        pcg4d([key[0], key[1], key[2], key[3].wrapping_add(1)]),
    ]
    .concat();
    std::array::from_fn(|d| Real::from(bits[d]) / 4_294_967_296.0)
}

fn validate_cfg(cfg: &ArmEnvConfig) -> Result<()> {
    if cfg.num_envs == 0 {
        return Err(Error::Build(
            "VectorizedArmEnv: num_envs must be > 0".into(),
        ));
    }
    if !cfg.dt.is_finite() || cfg.dt <= 0.0 {
        return Err(Error::Build("VectorizedArmEnv: dt must be positive".into()));
    }
    if cfg.control_decimation == 0 {
        return Err(Error::Build(
            "VectorizedArmEnv: control_decimation must be >= 1".into(),
        ));
    }
    Ok(())
}

fn build_multi_arm_model(cfg: &ArmEnvConfig) -> Result<(Model, Vec<usize>)> {
    let mut b = ModelBuilder::new();
    let mut ee_bodies = Vec::with_capacity(cfg.num_envs);
    for w in 0..cfg.num_envs {
        b.set_world_gravity(WorldId(w as u32), cfg.gravity);
        b.begin_articulation();
        let mut parent = BodyId::NONE;
        for d in 0..ARM_DOFS {
            let len = LINK_LENGTHS[d];
            let mass = 2.5 - 0.25 * (d as Real);
            let body = b.add_body(
                BodyParams::new()
                    .with_world(WorldId(w as u32))
                    .with_mass(mass)
                    .with_com(Vec3::new(0.5 * len, 0.0, 0.0))
                    .with_inertia(Mat3::from_diagonal(Vec3::splat(0.02 * mass))),
            );
            let x_p = if d == 0 {
                Transform::from_translation(Vec3::new(0.0, 0.0, 0.5))
            } else {
                Transform::from_translation(Vec3::new(LINK_LENGTHS[d - 1], 0.0, 0.0))
            };
            let j = b.add_joint_revolute(parent, body, x_p, Transform::IDENTITY, JOINT_AXES[d])?;
            b.set_joint_limits(j, &[-2.8], &[2.8])?;
            b.set_joint_armature(j, &[cfg.armature])?;
            parent = body;
        }
        ee_bodies.push(parent.0 as usize);
    }
    Ok((b.build()?, ee_bodies))
}

fn set_home_pose(model: &Model, state: &mut State, num_envs: usize) -> Result<()> {
    let q = state.joint_q.host_mut()?;
    for w in 0..num_envs {
        q[w * ARM_DOFS..(w + 1) * ARM_DOFS].copy_from_slice(&HOME_Q);
    }
    eval_fk(model, state)
}

fn repeat_home(num_envs: usize) -> Vec<Real> {
    let mut out = Vec::with_capacity(num_envs * ARM_DOFS);
    for _ in 0..num_envs {
        out.extend_from_slice(&HOME_Q);
    }
    out
}

#[cfg(test)]
mod target_tests {
    use super::*;

    const RESTARTS: usize = 2000;
    /// World counts, with `count + 1` divisible by a small prime in all but the last.
    const COUNTS: [usize; 5] = [1, 3, 16, 64, 192];
    /// Chi-square that a uniform draw passes with a chance below 1e-6: 10 bins and 9 degrees of
    /// freedom, 100 cells and 99 degrees of freedom.
    const BINS_LIMIT: Real = 45.0;
    const CELLS_LIMIT: Real = 181.0;

    /// Joint shares of the targets of world 0 over its restarts beside `count - 1` others.
    fn draws(count: usize) -> Vec<[Real; ARM_DOFS]> {
        let mut env = VectorizedArmEnv::new_cpu(ArmEnvConfig {
            num_envs: count,
            ..Default::default()
        })
        .unwrap();
        let mask: Vec<bool> = (0..count).map(|w| w == 0).collect();
        (0..RESTARTS)
            .map(|_| {
                let shares = env.next_target_shares(0);
                env.sample_goals_for_mask(&mask);
                shares
            })
            .collect()
    }

    fn chi_square(cells: &[usize]) -> Real {
        let expected = RESTARTS as Real / cells.len() as Real;
        let square = |&n: &usize| (n as Real - expected).powi(2) / expected;
        cells.iter().map(square).sum()
    }

    fn bin(share: Real) -> usize {
        ((10.0 * share) as usize).min(9)
    }

    /// Fails with every line of `worst` over its limit.
    fn all_within(worst: Vec<(String, Real, bool)>) {
        let red: Vec<String> = worst
            .into_iter()
            .filter(|(_, _, pass)| !pass)
            .map(|(name, value, _)| format!("{name}: {value:.3}"))
            .collect();
        assert!(red.is_empty(), "\n{}", red.join("\n"));
    }

    #[test]
    fn restarts_cover_the_range_of_every_joint() {
        let mut lines = Vec::new();
        for count in COUNTS {
            let draws = draws(count);
            for d in 0..ARM_DOFS {
                let shares = || draws.iter().map(|s| s[d]);
                let range = shares().fold(0.0, Real::max) - shares().fold(1.0, Real::min);
                let name = format!("{count} worlds, joint {}, range covered", d + 1);
                lines.push((name, range, range >= 0.9));
            }
        }
        all_within(lines);
    }

    #[test]
    fn restarts_spread_evenly_over_the_range_of_every_joint() {
        let mut lines = Vec::new();
        for count in COUNTS {
            let draws = draws(count);
            for d in 0..ARM_DOFS {
                let mut bins = [0; 10];
                draws.iter().for_each(|s| bins[bin(s[d])] += 1);
                let value = chi_square(&bins);
                let name = format!("{count} worlds, joint {}, chi-square", d + 1);
                lines.push((name, value, value <= BINS_LIMIT));
            }
        }
        all_within(lines);
    }

    #[test]
    fn no_joint_follows_another() {
        let mut lines = Vec::new();
        for count in COUNTS {
            let draws = draws(count);
            for (a, b) in (0..ARM_DOFS).flat_map(|b| (0..b).map(move |a| (a, b))) {
                let mut cells = [0; 100];
                draws
                    .iter()
                    .for_each(|s| cells[10 * bin(s[a]) + bin(s[b])] += 1);
                let value = chi_square(&cells);
                let name = format!("{count} worlds, joints {} and {}, chi-square", a + 1, b + 1);
                lines.push((name, value, value <= CELLS_LIMIT));
            }
        }
        all_within(lines);
    }

    #[test]
    fn the_hash_gives_its_fixed_values_for_every_target() {
        for (counter, bits) in [
            ([0; 4], [0x0f02_f829, 0x2d56_8769, 0x32b0_c43b, 0xd325_48ea]),
            (
                [1, 2, 3, 4],
                [0x3622_cd16, 0xf114_71d8, 0xe110_9b3f, 0x02b9_4c2f],
            ),
            (
                [u32::MAX; 4],
                [0x974e_d892, 0xc015_dc67, 0x9f95_5760, 0xa1bb_a208],
            ),
            (
                [0, 0, 1, 0],
                [0x2eda_6c9d, 0x681d_2eed, 0x306c_117d, 0xb060_7dce],
            ),
            (
                [0, 0, 0, 1],
                [0x8d9e_ffe2, 0xa833_f3dc, 0x8246_b1b2, 0x58ab_6650],
            ),
        ] {
            assert_eq!(pcg4d(counter), bits, "{counter:?}");
        }
    }

    #[test]
    fn seed_world_and_draw_each_give_other_targets() {
        let base = target_shares(0, 0, 0);
        for (seed, world, draw) in [(1, 0, 0), (1 << 32, 0, 0), (0, 1, 0), (0, 0, 1)] {
            let other = target_shares(seed, world, draw);
            assert!(
                (0..ARM_DOFS).all(|d| base[d] != other[d]),
                "{seed} {world} {draw}"
            );
        }
    }
}
