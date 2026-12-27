//! [`ConvexConstraintSolver`]: a MuJoCo-style rigid step over a `Model`.

use molla_core::{Error, Result};
use molla_math::{Quat, Real, SpatialVector, Vec3};
use molla_sim::joint_control::MotorModel;
use molla_sim::{
    ContactMaterial, Contacts, Control, EqualityType, JointTargetMode, JointType, Model, SolImp,
    SolRef, State, eval_body_velocities, eval_fk,
};

use super::multibody::{DofSource, Multibody};
use super::primal::{ConstraintSolution, ConvexSolveStats, Scratch, solve_with_scratch};
use super::rows::{ConstraintKind, ConstraintRows};
use super::tree::{TreeMass, TreeWork};
use super::{ConvexSolverConfig, Integrator};

/// Per-step cache of body inverse weights (MuJoCo `body_invweight0`): the
/// mean diagonal of the translational and rotational blocks of `J M^{-1} J'`
/// at each body's centre of mass, evaluated at the current configuration in the first solve of
/// a step.
#[derive(Debug, Default)]
struct BodyWeights {
    cache: Vec<[Real; 2]>,
    row: Vec<(usize, Real)>,
    idx: Vec<u32>,
    val: Vec<Real>,
}

impl BodyWeights {
    fn reset(&mut self, bodies: usize) {
        self.cache.clear();
        self.cache.resize(bodies, [Real::NAN; 2]);
    }

    fn get(
        &mut self,
        mass: &TreeMass,
        mb: &Multibody,
        work: &mut TreeWork,
        body: Option<usize>,
    ) -> [Real; 2] {
        let Some(b) = body.filter(|&b| mb.body_last_dof[b] >= 0) else {
            return [0.0; 2];
        };
        if self.cache[b][0].is_nan() {
            let mut out = [0.0; 2];
            for dir in [Vec3::X, Vec3::Y, Vec3::Z] {
                for (part, w) in out.iter_mut().enumerate() {
                    self.row.clear();
                    if part == 0 {
                        mb.point_jacobian(b, mb.body_com[b], dir, 1.0, &mut self.row);
                    } else {
                        mb.angular_jacobian(b, dir, 1.0, &mut self.row);
                    }
                    self.idx.clear();
                    self.val.clear();
                    for &(k, v) in &self.row {
                        self.idx.push(k as u32);
                        self.val.push(v);
                    }
                    *w += mass.inv_quadratic(&self.idx, &self.val, work) / 3.0;
                }
            }
            self.cache[b] = out;
        }
        self.cache[b]
    }

    fn pair(
        &mut self,
        mass: &TreeMass,
        mb: &Multibody,
        work: &mut TreeWork,
        a: Option<usize>,
        b: Option<usize>,
    ) -> [Real; 2] {
        let (wa, wb) = (self.get(mass, mb, work, a), self.get(mass, mb, work, b));
        [wa[0] + wb[0], wa[1] + wb[1]]
    }
}

/// Impedance of a closing gap.
const GAP: SolImp = SolImp {
    dmin: 0.9999,
    dmax: 0.9999,
    width: 0.0,
    midpoint: 0.5,
    power: 1.0,
};

/// Overlap up to which a gap closes, so that the next step finds a contact.
const TOUCH: Real = 1.0e-4;

/// Solves of a step after which the grip of closed gaps stays as it is, and the relative change
/// of a grip that asks for another solve.
const GRIPS: usize = 4;
const GRIP_CHANGE: Real = 0.01;

/// Contact whose gap may close in the step.
#[derive(Debug)]
struct Gap {
    contact: usize,
    /// Row of the normal, and of the first of two friction rows once there are any.
    normal: usize,
    slide: Option<usize>,
    friction: Real,
    tangents: [Vec<(usize, Real)>; 2],
    offsets: [Real; 2],
}

/// Grip of a closed gap: direction of the slide it works against and the largest force.
#[derive(Clone, Copy, Debug)]
struct Grip {
    along: [Real; 2],
    most: Real,
}

/// Share of its limit a motor may pass before it is held.
const DRIVE_SLACK: Real = 1.0e-9;

/// Solves of a step after which held motors stay held.
const RELEASES: usize = 12;

/// Motor of one dof in a step.
#[derive(Clone, Copy, Debug)]
struct Drive {
    /// Force of its law at zero acceleration and its fall per unit of acceleration.
    force: Real,
    slope: Real,
    bounds: [Real; 2],
    /// Limit the motor is held at while its law is past it.
    held: Option<Real>,
}

impl Drive {
    const IDLE: Self = Self {
        force: 0.0,
        slope: 0.0,
        bounds: [Real::NEG_INFINITY, Real::INFINITY],
        held: None,
    };

    fn law(&self, acceleration: Real) -> Real {
        self.force - self.slope * acceleration
    }

    /// Limit to hold the motor at for `acceleration`, or none where its law is within them.
    fn wanted(&self, acceleration: Real) -> Option<Real> {
        let (law, [lo, hi]) = (self.law(acceleration), self.bounds);
        let slack = DRIVE_SLACK * lo.abs().max(hi.abs());
        if law > hi + slack {
            Some(hi)
        } else if law < lo - slack {
            Some(lo)
        } else {
            None
        }
    }
}

/// Rigid-body step in generalized coordinates with one convex constraint
/// solve per step, repeated with the motors held that went past their limit: contacts with pyramidal or elliptic cones (condim 1/3/4/6),
/// joint limits and compliance bounds, equality constraints, PD drives and
/// joint damping integrated implicitly.
#[derive(Debug)]
pub struct ConvexConstraintSolver {
    config: ConvexSolverConfig,
    mass: TreeMass,
    rows: ConstraintRows,
    work: TreeWork,
    scratch: Scratch,
    solution: ConstraintSolution,
    warm: Vec<Real>,
    bias: Vec<Real>,
    qfrc_smooth: Vec<Real>,
    qacc_smooth: Vec<Real>,
    implicit: Vec<Real>,
    drives: Vec<Drive>,
    gaps: Vec<Gap>,
    grips: Vec<Option<Grip>>,
    solves: usize,
    contact_blocks: Vec<(u32, u32)>,
    frame: [Vec<(usize, Real)>; 6],
    weights: BodyWeights,
}

impl ConvexConstraintSolver {
    #[must_use]
    pub fn new(config: ConvexSolverConfig) -> Self {
        Self {
            rows: ConstraintRows::new(0, config.cone),
            config,
            mass: TreeMass::default(),
            work: TreeWork::default(),
            scratch: Scratch::default(),
            solution: ConstraintSolution::default(),
            warm: Vec::new(),
            bias: Vec::new(),
            qfrc_smooth: Vec::new(),
            qacc_smooth: Vec::new(),
            implicit: Vec::new(),
            drives: Vec::new(),
            gaps: Vec::new(),
            grips: Vec::new(),
            solves: 0,
            contact_blocks: Vec::new(),
            frame: Default::default(),
            weights: BodyWeights::default(),
        }
    }

    #[must_use]
    pub fn config(&self) -> &ConvexSolverConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut ConvexSolverConfig {
        &mut self.config
    }

    /// Diagnostics of the last constraint solve.
    #[must_use]
    pub fn stats(&self) -> ConvexSolveStats {
        self.solution.stats
    }

    /// Accelerations and row forces of the last step.
    #[must_use]
    pub fn solution(&self) -> &ConstraintSolution {
        &self.solution
    }

    /// Constraint rows of the last step.
    #[must_use]
    pub fn rows(&self) -> &ConstraintRows {
        &self.rows
    }

    /// Joint-space mass matrix of the last step, implicit damping included.
    #[must_use]
    pub fn mass(&self) -> &TreeMass {
        &self.mass
    }

    /// Unconstrained accelerations of the last step.
    #[must_use]
    pub fn smooth_acceleration(&self) -> &[Real] {
        &self.qacc_smooth
    }

    /// Force of the motor on tree dof `k` at the end of the last step.
    #[must_use]
    pub fn drive_force(&self, k: usize) -> Option<Real> {
        let (drive, &a) = (self.drives.get(k)?, self.solution.qacc.get(k)?);
        Some(drive.held.unwrap_or_else(|| drive.law(a)))
    }

    /// Constraint solves of the last step.
    #[must_use]
    pub fn solves(&self) -> usize {
        self.solves
    }

    /// Whether every motor of the last step follows its law, or is held at a limit the law
    /// is past.
    #[must_use]
    pub fn drives_settled(&self) -> bool {
        self.drives
            .iter()
            .zip(&self.solution.qacc)
            .all(|(d, &a)| d.held == d.wanted(a))
    }

    /// Hold the motors whose law went past a limit in the last solve and free those whose law
    /// came back. After too many rounds only add holds.
    fn hold_drives(&mut self, round: usize) -> bool {
        let mut any = false;
        for (drive, &a) in self.drives.iter_mut().zip(&self.solution.qacc) {
            let wanted = drive.wanted(a);
            if wanted != drive.held && (round < RELEASES || drive.held.is_none()) {
                drive.held = wanted;
                any = true;
            }
        }
        any
    }

    /// Set the grip of every gap from the load it carried in the last solve: against the slide
    /// that was left without friction, at most friction times load.
    fn grip_gaps(&mut self, qvel: &[Real], dt: Real) -> bool {
        let (force, qacc) = (&self.solution.force, &self.solution.qacc);
        let mut any = false;
        for gap in &self.gaps {
            let most = gap.friction * force[gap.normal].max(0.0);
            let grip = &mut self.grips[gap.contact];
            let before = grip.map_or(0.0, |g| g.most);
            if (most - before).abs() <= GRIP_CHANGE * most.max(before) {
                continue;
            }
            let along = grip.map_or_else(
                || {
                    let slide = [0, 1].map(|k| {
                        let terms = gap.tangents[k].iter();
                        let rate: Real = terms.map(|&(i, v)| v * (qvel[i] + dt * qacc[i])).sum();
                        rate + gap.offsets[k]
                    });
                    let size = slide[0].hypot(slide[1]);
                    if size > 0.0 {
                        slide.map(|v| v.abs() / size)
                    } else {
                        [std::f64::consts::FRAC_1_SQRT_2; 2]
                    }
                },
                |g| g.along,
            );
            *grip = Some(Grip { along, most });
            any = true;
        }
        any
    }

    /// Forget the previous accelerations used to warm-start the next solve.
    pub fn reset_warm_start(&mut self) {
        self.warm.clear();
    }

    /// Normal force and frame friction forces of contact `contact` in the
    /// last step: `[normal, slide1, slide2, torsion, roll1, roll2]`.
    #[must_use]
    pub fn contact_force(&self, contact: usize) -> Option<[Real; 6]> {
        let &(_, block) = self
            .contact_blocks
            .iter()
            .find(|(c, _)| *c as usize == contact)?;
        let block = block as usize;
        let rows = self.rows.block_rows(block);
        let f = &self.solution.force;
        let mut out = [0.0; 6];
        match self.rows.block_kind(block) {
            ConstraintKind::ContactPyramidal => {
                let mu = self.rows.block_friction(block);
                for j in 0..self.rows.block_dim(block) - 1 {
                    let (fp, fm) = (f[rows.start + 2 * j], f[rows.start + 2 * j + 1]);
                    out[0] += fp + fm;
                    out[j + 1] = mu[j] * (fp - fm);
                }
            }
            _ => {
                for (o, i) in out.iter_mut().zip(rows) {
                    *o = f[i];
                }
            }
        }
        let slide = self.gaps.iter().find(|g| g.contact == contact);
        if let Some(row) = slide.and_then(|g| g.slide) {
            out[1..3].copy_from_slice(&f[row..row + 2]);
        }
        Some(out)
    }

    fn actuation(
        &mut self,
        model: &Model,
        control: &Control,
        mb: &Multibody,
        q: &[Real],
        dt: Real,
        first: bool,
    ) -> Result<()> {
        let nv = mb.nv;
        let coord = model.joint_coord_offset.host()?;
        let friction = model.joint_friction.host()?;
        let effort_limit = model.joint_effort_limit.host()?;
        let mode = control.joint_target_mode.host()?;
        let kp = control.joint_target_kp.host()?;
        let kd = control.joint_target_kd.host()?;
        let target_q = control.joint_target_pos.host()?;
        let target_v = control.joint_target_vel.host()?;
        let motor = control.joint_motor_model.host()?;
        let motor_cap = control.joint_motor_max_force.host()?;
        let feed = control.joint_force.host()?;
        let brake = control.joint_damping.host()?;
        let get = |v: &[Real], i: usize| v.get(i).copied().unwrap_or(0.0);
        let integrator = self.config.integrator;
        self.qfrc_smooth.clear();
        self.qfrc_smooth.resize(nv, 0.0);
        self.implicit.clear();
        self.implicit.resize(nv, 0.0);
        for k in 0..nv {
            let DofSource::Joint { joint, dof } = mb.dof_source[k] else {
                continue;
            };
            let (j, d) = (joint as usize, dof as usize);
            let v = mb.qvel[k];
            let damping = get(friction, d).max(0.0) + get(brake, d).max(0.0);
            self.qfrc_smooth[k] -= damping * v;
            if integrator != Integrator::Explicit {
                self.implicit[k] += damping;
            }
            let drive = JointTargetMode::from_u32(mode.get(d).copied().unwrap_or(0));
            let scalar = matches!(mb.joint_kind[j], JointType::Revolute | JointType::Prismatic);
            if !scalar
                && matches!(
                    drive,
                    JointTargetMode::Position | JointTargetMode::PositionVelocity
                )
            {
                return Err(Error::Solver(format!(
                    "position drives need a revolute or prismatic joint (joint {j})"
                )));
            }
            let scale = if motor.get(d).copied().unwrap_or(0) == MotorModel::Acceleration as u32 {
                self.mass.diagonal(k)
            } else {
                1.0
            };
            let (p_gain, d_gain) = (get(kp, d) * scale, get(kd, d) * scale);
            let error = if scalar {
                get(target_q, d) - q[coord[j] as usize]
            } else {
                0.0
            };
            let (mut tau, mut ikd, mut ikp) = match drive {
                JointTargetMode::None => (0.0, 0.0, 0.0),
                JointTargetMode::Position => (p_gain * error - d_gain * v, d_gain, p_gain),
                JointTargetMode::Velocity => (d_gain * (get(target_v, d) - v), d_gain, 0.0),
                JointTargetMode::PositionVelocity => (
                    p_gain * error + d_gain * (get(target_v, d) - v),
                    d_gain,
                    p_gain,
                ),
                JointTargetMode::Effort => (get(target_q, d), 0.0, 0.0),
            };
            if integrator != Integrator::ImplicitFast {
                ikd = 0.0;
                ikp = 0.0;
            }
            let cap = motor_cap.get(d).copied().unwrap_or(Real::INFINITY);
            let fed = get(feed, d);
            let limit = effort_limit.get(d).copied().unwrap_or(Real::NAN);
            let mut bounds = [-cap, cap];
            if limit.is_finite() && limit >= 0.0 {
                bounds = bounds.map(|b| b.clamp(-limit - fed, limit - fed));
            }
            let over = tau.abs() > cap;
            tau -= dt * ikp * v;
            let gain = ikd + dt * ikp;
            let mut motor = Drive {
                force: tau,
                slope: dt * gain,
                bounds,
                held: self.drives[k].held,
            };
            if first {
                motor.held = if over {
                    Some(if tau > 0.0 { bounds[1] } else { bounds[0] })
                } else {
                    motor.wanted(0.0)
                };
            }
            self.drives[k] = motor;
            let gain = if motor.held.is_some() { 0.0 } else { gain };
            self.qfrc_smooth[k] += motor.held.unwrap_or(tau) + fed;
            self.implicit[k] += gain;
        }
        Ok(())
    }

    fn contact_rows(
        &mut self,
        model: &Model,
        contacts: &Contacts,
        mb: &Multibody,
        dt: Real,
    ) -> Result<()> {
        let n = contacts.count as usize;
        if n == 0 {
            return Ok(());
        }
        let a_index = contacts.a_index.host()?;
        let b_index = contacts.b_index.host()?;
        let a_shape = contacts.a_shape.host()?;
        let b_shape = contacts.b_shape.host()?;
        let point = contacts.point.host()?;
        let normal = contacts.normal.host()?;
        let depth = contacts.depth.host()?;
        let friction = contacts.friction.host()?;
        let rolling = contacts.rolling_friction.host()?;
        let torsional = contacts.torsional_friction.host()?;
        let shape_body = model.shape_body.host()?;
        let default_material = ContactMaterial::default();
        let material = |s: u32| {
            model
                .shape_contact_material
                .get(s as usize)
                .copied()
                .unwrap_or(default_material)
        };
        let surface = |s: u32| -> Vec3 {
            let Some(&v) = model.shape_surface_velocity.get(s as usize) else {
                return Vec3::ZERO;
            };
            match shape_body.get(s as usize).copied().unwrap_or(-1) {
                b if b >= 0 => mb.body_pose[b as usize].rotation * v,
                _ => v,
            }
        };
        let body =
            |i: u32| (i != u32::MAX && (i as usize) < mb.body_mode.len()).then_some(i as usize);
        let has_dofs = |b: Option<usize>| b.is_some_and(|b| mb.body_last_dof[b] >= 0);
        for c in 0..n {
            let (a, b) = (body(a_index[c]), body(b_index[c]));
            if !has_dofs(a) && !has_dofs(b) {
                continue;
            }
            let (ma, mb_mat) = (material(a_shape[c]), material(b_shape[c]));
            let mu = friction[c].max(0.0);
            let mut dim = ma.cone_dim.max(mb_mat.cone_dim).condim();
            let gap = self.config.closing_gaps && depth[c] < 0.0;
            if mu <= 0.0 || gap {
                dim = 1;
            }
            let mu_t = torsional[c]
                .max(ma.torsional_friction)
                .max(mb_mat.torsional_friction)
                .max(0.0);
            let mu_r = rolling[c]
                .max(ma.rolling_friction)
                .max(mb_mat.rolling_friction)
                .max(0.0);
            let nrm = normal[c].normalize_or_zero();
            if nrm == Vec3::ZERO {
                continue;
            }
            let (t1, t2) = nrm.any_orthonormal_pair();
            let p = point[c];
            let dirs = [nrm, t1, t2, nrm, t1, t2];
            let mut v_rel = mb.point_velocity(b, p) - mb.point_velocity(a, p);
            let slip = surface(b_shape[c]) - surface(a_shape[c]);
            v_rel += slip - nrm * slip.dot(nrm);
            let w_rel = mb.angular_velocity(b) - mb.angular_velocity(a);
            let mut offsets = [0.0; 6];
            let framed = if gap && mu > 0.0 { 3 } else { dim };
            for (r, dir) in dirs.iter().enumerate().take(framed) {
                let row = &mut self.frame[r];
                row.clear();
                for (side, sign) in [(b, 1.0), (a, -1.0)] {
                    let Some(s) = side else { continue };
                    if r < 3 {
                        mb.point_jacobian(s, p, *dir, sign, row);
                    } else {
                        mb.angular_jacobian(s, *dir, sign, row);
                    }
                }
                let jv: Real = row.iter().map(|&(k, v)| v * mb.qvel[k]).sum();
                let full = if r < 3 {
                    dir.dot(v_rel)
                } else {
                    dir.dot(w_rel)
                };
                offsets[r] = full - jv;
            }
            let frame: [&[(usize, Real)]; 6] = [
                &self.frame[0],
                &self.frame[1],
                &self.frame[2],
                &self.frame[3],
                &self.frame[4],
                &self.frame[5],
            ];
            let (solref, solimp) = if gap {
                let d = GAP.dmax;
                (SolRef::direct(d / (dt * dt), d / dt), GAP)
            } else {
                (ma.solref.mix(mb_mat.solref), ma.solimp.mix(mb_mat.solimp))
            };
            let block = self.rows.add_contact(
                &frame[..dim],
                &offsets[..dim],
                -depth[c],
                if gap { -TOUCH } else { 0.0 },
                [mu, mu, mu_t, mu_r, mu_r],
                solref,
                solimp,
                c as u64,
            )?;
            let [tran, rot] = self.weights.pair(&self.mass, mb, &mut self.work, a, b);
            self.rows.set_body_weights(block, tran, rot)?;
            self.contact_blocks.push((c as u32, block as u32));
            if gap && mu > 0.0 {
                let normal = self.rows.block_rows(block).start;
                let mut slide = None;
                if let Some(grip) = self.grips[c] {
                    slide = Some(self.rows.nefc());
                    for k in 0..2 {
                        self.rows.add_friction_loss(
                            &self.frame[k + 1],
                            grip.along[k] * grip.most,
                            offsets[k + 1],
                            solref,
                            solimp,
                            c as u64,
                        )?;
                    }
                }
                self.gaps.push(Gap {
                    contact: c,
                    normal,
                    slide,
                    friction: mu,
                    tangents: [self.frame[1].clone(), self.frame[2].clone()],
                    offsets: [offsets[1], offsets[2]],
                });
            }
        }
        Ok(())
    }

    fn joint_rows(&mut self, model: &Model, mb: &Multibody, q: &[Real]) -> Result<()> {
        let lower = model.joint_limit_lower.host()?;
        let upper = model.joint_limit_upper.host()?;
        let coord = model.joint_coord_offset.host()?;
        let compliance = model.joint_compliance.host()?;
        let (solref, solimp) = (self.config.joint_solref, self.config.joint_solimp);
        for k in 0..mb.nv {
            let DofSource::Joint { joint, dof } = mb.dof_source[k] else {
                continue;
            };
            let (j, d) = (joint as usize, dof as usize);
            let (lo, hi) = (lower[d], upper[d]);
            let scalar = matches!(mb.joint_kind[j], JointType::Revolute | JointType::Prismatic);
            if !scalar {
                if lo.is_finite() || hi.is_finite() {
                    return Err(Error::Solver(format!(
                        "ConvexConstraintSolver supports limits on revolute and prismatic joints only (joint {j})"
                    )));
                }
                continue;
            }
            let qv = q[coord[j] as usize];
            if lo.is_finite() && hi.is_finite() && (hi - lo).abs() < 1.0e-12 {
                self.rows.add_equality(
                    &[&[(k, 1.0)]],
                    &[qv - lo],
                    &[0.0],
                    solref,
                    solimp,
                    k as u64,
                )?;
                continue;
            }
            let bound = |rows: &mut ConstraintRows, dist: Real, sign: Real, sr| -> Result<()> {
                if dist < 0.0 {
                    rows.add_limit(&[(k, sign)], dist, 0.0, 0.0, sr, solimp, k as u64)?;
                }
                Ok(())
            };
            if lo.is_finite() {
                bound(&mut self.rows, qv - lo, 1.0, solref)?;
            }
            if hi.is_finite() {
                bound(&mut self.rows, hi - qv, -1.0, solref)?;
            }
            if let Some(spring) = compliance.get(d).filter(|c| c.enabled != 0) {
                let omega = std::f64::consts::TAU * spring.natural_frequency;
                let soft = SolRef::direct(omega * omega, 2.0 * spring.damping_ratio * omega);
                if spring.lower.is_finite() {
                    bound(&mut self.rows, qv - spring.lower, 1.0, soft)?;
                }
                if spring.upper.is_finite() {
                    bound(&mut self.rows, spring.upper - qv, -1.0, soft)?;
                }
            }
        }
        Ok(())
    }

    fn equality_rows(
        &mut self,
        model: &Model,
        mb: &Multibody,
        q: &[Real],
        map: &[i32],
    ) -> Result<()> {
        let (solref, solimp) = (self.config.equality_solref, self.config.equality_solimp);
        let coord = model.joint_coord_offset.host()?;
        let dof_off = model.joint_dof_offset.host()?;
        let scalar_dof = |j: i32| -> Option<(usize, i32)> {
            let j = usize::try_from(j).ok()?;
            (dof_off[j + 1] - dof_off[j] == 1)
                .then(|| (coord[j] as usize, map[dof_off[j] as usize]))
        };
        let push_joint_row = |rows: &mut ConstraintRows,
                              driven: i32,
                              driver: i32,
                              value: Real,
                              slope: [Real; 2],
                              tag: u64|
         -> Result<()> {
            let (Some((cn, kn)), Some((_, kd))) = (scalar_dof(driven), scalar_dof(driver)) else {
                return Err(Error::Solver("joint equalities need one-dof joints".into()));
            };
            let mut terms = Vec::with_capacity(2);
            if kn >= 0 {
                terms.push((kn as usize, 1.0));
            }
            let mut bias = 0.0;
            if kd >= 0 {
                terms.push((kd as usize, -slope[0]));
                bias = -slope[1] * mb.qvel[kd as usize] * mb.qvel[kd as usize];
            }
            if !terms.is_empty() {
                let block =
                    rows.add_equality(&[&terms], &[q[cn] - value], &[0.0], solref, solimp, tag)?;
                rows.set_bias_acceleration(block, &[bias])?;
            }
            Ok(())
        };
        if model.equality_count > 0 {
            let kinds = model.equality_type.host()?;
            let enabled = model.equality_enabled.host()?;
            let body_a = model.equality_body_a.host()?;
            let body_b = model.equality_body_b.host()?;
            let anchor_a = model.equality_anchor_a.host()?;
            let anchor_b = model.equality_anchor_b.host()?;
            let relrot = model.equality_relative_rotation.host()?;
            let driver = model.equality_joint_driver.host()?;
            let driven = model.equality_joint_driven.host()?;
            let poly = model.equality_polycoef.host()?;
            for e in 0..model.equality_count {
                if enabled[e] == 0 {
                    continue;
                }
                let tag = (1u64 << 40) | e as u64;
                let Some(kind) = EqualityType::from_u32(kinds[e]) else {
                    return Err(Error::Solver(format!(
                        "equality row {e} has unknown type {}",
                        kinds[e]
                    )));
                };
                match kind {
                    EqualityType::Joint => {
                        let Some((cd, _)) = scalar_dof(driver[e]) else {
                            return Err(Error::Solver(
                                "joint equalities need one-dof joints".into(),
                            ));
                        };
                        let x = q[cd];
                        let c = &poly[5 * e..5 * e + 5];
                        let value = c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * c[4])));
                        let slope = c[1] + x * (2.0 * c[2] + x * (3.0 * c[3] + x * 4.0 * c[4]));
                        let curve = 2.0 * c[2] + x * (6.0 * c[3] + x * 12.0 * c[4]);
                        push_joint_row(
                            &mut self.rows,
                            driven[e],
                            driver[e],
                            value,
                            [slope, curve],
                            tag,
                        )?;
                    }
                    kind => {
                        let side = |i: i32| usize::try_from(i).ok();
                        let (a, b) = (side(body_a[e]), side(body_b[e]));
                        let pose = |s: Option<usize>| {
                            s.map_or(molla_math::Transform::IDENTITY, |s| mb.body_pose[s])
                        };
                        let (pa, pb) = (
                            pose(a).transform_point(anchor_a[e]),
                            pose(b).transform_point(anchor_b[e]),
                        );
                        let dofs = |s: Option<usize>| s.is_some_and(|s| mb.body_last_dof[s] >= 0);
                        if !dofs(a) && !dofs(b) {
                            continue;
                        }
                        let mut rows: Vec<Vec<(usize, Real)>> = Vec::new();
                        let mut pos = Vec::new();
                        let mut offset = Vec::new();
                        let mut bias = Vec::new();
                        let dv = mb.point_velocity(b, pb) - mb.point_velocity(a, pa);
                        let da = mb.point_bias(b, pb) - mb.point_bias(a, pa);
                        for (axis, dir) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
                            bias.push(da[axis]);
                            let mut row = Vec::new();
                            if let Some(s) = b {
                                mb.point_jacobian(s, pb, dir, 1.0, &mut row);
                            }
                            if let Some(s) = a {
                                mb.point_jacobian(s, pa, dir, -1.0, &mut row);
                            }
                            let jv: Real = row.iter().map(|&(k, v)| v * mb.qvel[k]).sum();
                            offset.push(dir.dot(dv) - jv);
                            pos.push((pb - pa)[axis]);
                            rows.push(row);
                        }
                        if kind == EqualityType::Weld {
                            let qa = pose(a).rotation;
                            let qb = pose(b).rotation;
                            let err = qb * (qa * relrot[e]).conjugate();
                            let sign = if err.w < 0.0 { -2.0 } else { 2.0 };
                            let theta = Vec3::new(err.x, err.y, err.z) * sign;
                            let dw = mb.angular_velocity(b) - mb.angular_velocity(a);
                            let dalpha = mb.angular_bias(b) - mb.angular_bias(a);
                            for (axis, dir) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
                                bias.push(dalpha[axis]);
                                let mut row = Vec::new();
                                if let Some(s) = b {
                                    mb.angular_jacobian(s, dir, 1.0, &mut row);
                                }
                                if let Some(s) = a {
                                    mb.angular_jacobian(s, dir, -1.0, &mut row);
                                }
                                let jv: Real = row.iter().map(|&(k, v)| v * mb.qvel[k]).sum();
                                offset.push(dir.dot(dw) - jv);
                                pos.push(theta[axis]);
                                rows.push(row);
                            }
                        }
                        let refs: Vec<&[(usize, Real)]> = rows.iter().map(Vec::as_slice).collect();
                        let block = self
                            .rows
                            .add_equality(&refs, &pos, &offset, solref, solimp, tag)?;
                        self.rows.set_bias_acceleration(block, &bias)?;
                        let [tran, rot] = self.weights.pair(&self.mass, mb, &mut self.work, a, b);
                        self.rows.set_body_weights(block, tran, rot)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn integrate(
        &mut self,
        model: &Model,
        mb: &Multibody,
        dt: Real,
        state: &mut State,
    ) -> Result<()> {
        let qacc = &self.solution.qacc;
        let coord = model.joint_coord_offset.host()?;
        let dof_off = model.joint_dof_offset.host()?;
        let vlimit = model.joint_velocity_limit.host()?;
        let com_local = model.body_com.host()?;
        let lin_decay = (-model.linear_damping.max(0.0) * dt).exp();
        let ang_decay = (-model.angular_damping.max(0.0) * dt).exp();
        let mut vel: Vec<Real> = (0..mb.nv).map(|k| mb.qvel[k] + dt * qacc[k]).collect();
        for (k, v) in vel.iter_mut().enumerate() {
            if let DofSource::Joint { dof, .. } = mb.dof_source[k] {
                let cap = vlimit.get(dof as usize).copied().unwrap_or(Real::NAN);
                if cap.is_finite() {
                    *v = v.clamp(-cap, cap);
                }
            }
        }
        {
            let q = state.joint_q.host_mut()?;
            let qd = state.joint_qd.host_mut()?;
            for j in 0..model.joint_count {
                if !mb.joint_active[j] {
                    qd[dof_off[j] as usize..dof_off[j + 1] as usize].fill(0.0);
                }
            }
            for k in 0..mb.nv {
                if let DofSource::Joint { dof, .. } = mb.dof_source[k] {
                    qd[dof as usize] = vel[k];
                }
            }
            for j in 0..model.joint_count {
                if !mb.joint_active[j] {
                    continue;
                }
                let (c, d) = (coord[j] as usize, dof_off[j] as usize);
                match mb.joint_kind[j] {
                    JointType::Revolute | JointType::Prismatic => q[c] += dt * qd[d],
                    JointType::Ball => {
                        let w = Vec3::new(qd[d], qd[d + 1], qd[d + 2]);
                        let r = rotate(Quat::from_xyzw(q[c], q[c + 1], q[c + 2], q[c + 3]), w, dt);
                        q[c..c + 4].copy_from_slice(&[r.x, r.y, r.z, r.w]);
                    }
                    JointType::Free => {
                        for i in 0..3 {
                            q[c + i] += dt * qd[d + i];
                        }
                        let w = Vec3::new(qd[d + 3], qd[d + 4], qd[d + 5]);
                        let r = rotate(
                            Quat::from_xyzw(q[c + 3], q[c + 4], q[c + 5], q[c + 6]),
                            w,
                            dt,
                        );
                        q[c + 3..c + 7].copy_from_slice(&[r.x, r.y, r.z, r.w]);
                    }
                    _ => {}
                }
            }
        }
        {
            let poses = state.body_q.host_mut()?;
            let velocities = state.body_qd.host_mut()?;
            for b in 0..mb.body_mode.len() {
                if mb.body_joint[b] >= 0 || mb.body_first_dof[b] < 0 {
                    continue;
                }
                let f = mb.body_first_dof[b] as usize;
                let v = Vec3::new(vel[f], vel[f + 1], vel[f + 2]) * lin_decay;
                let w = Vec3::new(vel[f + 3], vel[f + 4], vel[f + 5]) * ang_decay;
                let com = mb.body_com[b] + v * dt;
                let rotation = rotate(poses[b].rotation, w, dt);
                poses[b].rotation = rotation;
                poses[b].position = com - rotation * com_local[b];
                velocities[b] = SpatialVector::new(v, w);
            }
        }
        eval_fk(model, state)?;
        eval_body_velocities(model, state)
    }
}

fn rotate(q: Quat, w: Vec3, dt: Real) -> Quat {
    (Quat::from_scaled_axis(w * dt) * q).normalize()
}

impl crate::Solver for ConvexConstraintSolver {
    fn step(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(Error::Solver("step dt must be positive and finite".into()));
        }
        crate::require_no_elastic_elements(model)?;
        if model.particle_count > 0 || model.muscle_count > 0 {
            return Err(Error::Solver(
                "ConvexConstraintSolver steps rigid bodies only; particles and muscles need another solver".into(),
            ));
        }
        state_out.copy_host_from(state_in)?;
        eval_fk(model, state_out)?;
        let mb = Multibody::build(model, state_out)?;
        let nv = mb.nv;
        if self.mass.parent() != mb.dof_parent.as_slice() {
            self.mass = TreeMass::new(&mb.dof_parent)?;
            self.warm.clear();
        }
        mb.mass_matrix(model, &mut self.mass)?;
        mb.bias(model, state_out, control, &mut self.bias)?;
        let q = state_out.joint_q.host()?.to_vec();
        self.drives.clear();
        self.drives.resize(nv, Drive::IDLE);
        self.grips.clear();
        self.grips.resize(contacts.count as usize, None);
        let mut map = vec![-1i32; model.joint_dof_total];
        for (k, src) in mb.dof_source.iter().enumerate() {
            if let DofSource::Joint { dof, .. } = *src {
                map[dof as usize] = k as i32;
            }
        }
        self.weights.reset(mb.body_mode.len());
        for round in 0.. {
            self.solves = round + 1;
            self.actuation(model, control, &mb, &q, dt, round == 0)?;
            for k in 0..nv {
                self.qfrc_smooth[k] -= self.bias[k];
                if self.implicit[k] != 0.0 {
                    self.mass.add(k, k, dt * self.implicit[k]);
                }
            }
            self.mass.factor()?;
            self.qacc_smooth.clone_from(&self.qfrc_smooth);
            self.mass.solve(&mut self.qacc_smooth);

            self.rows.reset(nv, self.config.cone);
            self.contact_blocks.clear();
            self.gaps.clear();
            self.contact_rows(model, contacts, &mb, dt)?;
            self.joint_rows(model, &mb, &q)?;
            self.equality_rows(model, &mb, &q, &map)?;
            self.rows.prepare(
                &self.mass,
                &mb.qvel,
                dt,
                self.config.impratio,
                &mut self.work,
            )?;
            let warm = (self.warm.len() == nv).then_some(self.warm.as_slice());
            solve_with_scratch(
                &self.config,
                &self.mass,
                &self.rows,
                &self.qacc_smooth,
                &self.qfrc_smooth,
                warm,
                &mut self.solution,
                &mut self.scratch,
            )?;
            let held = self.hold_drives(round);
            let gripped = round < GRIPS && self.grip_gaps(&mb.qvel, dt);
            if !held && !gripped {
                break;
            }
            for k in 0..nv {
                if self.implicit[k] != 0.0 {
                    self.mass.add(k, k, -dt * self.implicit[k]);
                }
            }
        }
        self.warm.clone_from(&self.solution.qacc);
        self.integrate(model, &mb, dt, state_out)
    }
}
