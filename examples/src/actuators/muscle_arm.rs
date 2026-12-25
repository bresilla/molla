use crate::harness::look::z_up;
use crate::harness::prelude::*;
use molla_core::{BodyId, JointId, SiteId, TendonId, WorldId};
use molla_sim::actuator::{actuator_transmission, muscle_bias};
use molla_sim::tendon::all_tendon_kinematics;
use molla_sim::{
    ActuatorState, BodyParams, Contacts, Control, GeneralActuator, GeneralActuatorBank, Model,
    ModelBuilder, MuscleCurve, PointKinematics, SpatialTendon, State, TendonWaypoint, Transmission,
    tendon_kinematics,
};
use molla_solvers::{FeatherstoneSolver, LengthRangeOptions, Solver, compile_actuator_constants};

pub const SPEC: Spec = Spec {
    name: "muscle_arm",
    about: "Four MuJoCo muscles on wrapping tendons drive a planar two-link arm on Featherstone. \
            Length ranges and peak forces (200 / acc0) come from the compiled actuator constants.",
    look_for: "the hand reaches each target in turn and the marker turns green; a tendon glows and \
               thickens as its muscle activates, and the extensors wrap the shoulder and elbow \
               drums as the arm flexes.",
    view: View::Orbit {
        start: camera([0.22, 0.9, -0.12], 1.3, 0.45, 0.8),
        rate: 0.01,
    },
    seconds: 15.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 960.0;
const LINK: [f64; 2] = [0.36, 0.32];
const MASS: [f64; 2] = [1.2, 0.8];
const SHOULDER: Vec3 = Vec3::new(0.0, 0.0, 0.9);
const SHOULDER_R: f64 = 0.06;
const ELBOW_R: f64 = 0.045;
const LIMITS: [[f64; 2]; 2] = [[-1.0, 1.3], [0.0, 2.2]];
const REST: [f64; 2] = [-0.6, 0.4];
const TARGETS: [[f64; 2]; 5] = [
    [0.6, 1.2],
    [-0.4, 0.5],
    [1.0, 0.08],
    [-0.5, 1.8],
    [0.3, 2.0],
];
const HOLD: f64 = 2.6;
const START: f64 = 1.2;
const REACH: f64 = 0.01;
const BASELINE: f64 = 0.04;
const KP: [f64; 2] = [45.0, 12.0];
const KI: [f64; 2] = [60.0, 16.0];
const KD: [f64; 2] = [4.5, 0.8];
const MOVE: f64 = 0.9;
const INTEGRATE_BELOW: f64 = 0.1;
const INTEGRAL_LIMIT: f64 = 0.05;
const NAMES: [&str; 4] = [
    "shoulder_flexor",
    "shoulder_extensor",
    "elbow_flexor",
    "elbow_extensor",
];
const FORE_INSERTION: [Vec3; 2] = [Vec3::new(0.13, 0.03, 0.0), Vec3::new(0.0, -0.06, 0.0)];

struct Arm {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: FeatherstoneSolver,
    actuators: GeneralActuatorBank,
    links: [BodyId; 2],
    joints: [JointId; 2],
    tendons: [TendonId; 4],
    drums: [SiteId; 2],
    peak: [f64; 4],
    bound: [f64; 4],
    time: f64,
    integral: [f64; 2],
    states: Vec<ActuatorState>,
    force_ratio: f64,
    outside: f64,
    reached: Vec<f64>,
    wraps: [usize; 4],
}

fn link(b: &mut ModelBuilder, mass: f64, length: f64) -> BodyId {
    let i = mass * length * length / 12.0 + 1e-3;
    b.add_body(
        BodyParams::new()
            .with_world(WorldId(0))
            .with_mass(mass)
            .with_com(Vec3::X * (0.5 * length))
            .with_inertia(Mat3::from_diagonal(Vec3::new(1e-3, i, i))),
    )
}

fn at(p: Vec3) -> Transform {
    Transform::from_translation(p)
}

/// Sites of one muscle: origin, wrap side and insertion.
struct Path {
    name: &'static str,
    origin: (BodyId, Vec3),
    side: (BodyId, Vec3),
    insertion: (BodyId, Vec3),
    drum: SiteId,
    radius: f64,
}

fn add_muscle(b: &mut ModelBuilder, p: Path) -> Result<TendonId> {
    let n = p.name;
    let origin = b.add_site(&format!("{n}_origin"), p.origin.0, at(p.origin.1))?;
    let side = b.add_site(&format!("{n}_side"), p.side.0, at(p.side.1))?;
    let insertion = b.add_site(&format!("{n}_insertion"), p.insertion.0, at(p.insertion.1))?;
    let path = vec![
        TendonWaypoint::Site(origin),
        TendonWaypoint::WrapCylinder {
            center_site: p.drum,
            radius: p.radius,
            side_site: Some(side),
        },
        TendonWaypoint::Site(insertion),
    ];
    let tendon = b.add_spatial_tendon(SpatialTendon::new(n, path, WorldId(0)))?;
    b.add_actuator(GeneralActuator::muscle(
        n,
        Transmission::Tendon(tendon),
        MuscleCurve::default(),
        [0.0, 0.0],
    ))?;
    Ok(tendon)
}

fn build_model() -> Result<Arm> {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    b.begin_articulation();
    let upper = link(&mut b, MASS[0], LINK[0]);
    let shoulder = b.add_joint_revolute(
        BodyId::NONE,
        upper,
        at(SHOULDER),
        Transform::IDENTITY,
        Vec3::Z,
    )?;
    let fore = link(&mut b, MASS[1], LINK[1]);
    let elbow = b.add_joint_revolute(
        upper,
        fore,
        at(Vec3::X * LINK[0]),
        Transform::IDENTITY,
        Vec3::Z,
    )?;
    for (j, [lo, hi]) in [shoulder, elbow].into_iter().zip(LIMITS) {
        b.set_joint_limits(j, &[lo], &[hi])?;
    }
    let shoulder_drum = b.add_site("shoulder_drum", BodyId::NONE, at(SHOULDER))?;
    let elbow_drum = b.add_site("elbow_drum", upper, at(Vec3::X * LINK[0]))?;
    let mut tendons = Vec::new();
    for (k, side) in [1.0, -1.0].into_iter().enumerate() {
        tendons.push(add_muscle(
            &mut b,
            Path {
                name: NAMES[k],
                origin: (BodyId::NONE, SHOULDER + Vec3::new(-0.22, 0.1 * side, 0.0)),
                side: (BodyId::NONE, SHOULDER + Vec3::Y * (0.2 * side)),
                insertion: (upper, Vec3::new(0.2, 0.03 * side, 0.0)),
                drum: shoulder_drum,
                radius: SHOULDER_R,
            },
        )?);
    }
    for (k, side) in [1.0, -1.0].into_iter().enumerate() {
        tendons.push(add_muscle(
            &mut b,
            Path {
                name: NAMES[2 + k],
                origin: (upper, Vec3::new(0.08, 0.035 * side, 0.0)),
                side: (upper, Vec3::new(LINK[0], 0.15 * side, 0.0)),
                insertion: (fore, FORE_INSERTION[k]),
                drum: elbow_drum,
                radius: ELBOW_R,
            },
        )?);
    }
    let mut model = b.build()?;
    compile_actuator_constants(&mut model, &LengthRangeOptions::default())?;
    let mut peak = [0.0; 4];
    let mut bound = [0.0; 4];
    for (i, a) in model.actuators().iter().enumerate() {
        let curve = MuscleCurve::default().resolved(a.acc0);
        let passive = -muscle_bias(&curve, a.length_range[1], a.length_range);
        peak[i] = curve.force;
        bound[i] = curve.force * curve.fvmax + passive;
    }
    let mut state = model.state()?;
    let q = state.joint_q.host_mut()?;
    q[shoulder.index()] = REST[0];
    q[elbow.index()] = REST[1];
    molla_sim::eval_fk(&model, &mut state)?;
    let next = state.clone_host()?;
    let mut control = model.control();
    control
        .joint_damping
        .host_mut()?
        .copy_from_slice(&[0.05, 0.02]);
    Ok(Arm {
        actuators: GeneralActuatorBank::from_model(&model),
        model,
        state,
        next,
        control,
        contacts: Contacts::with_capacity(0),
        solver: FeatherstoneSolver::new_cpu(),
        links: [upper, fore],
        joints: [shoulder, elbow],
        tendons: [tendons[0], tendons[1], tendons[2], tendons[3]],
        drums: [shoulder_drum, elbow_drum],
        peak,
        bound,
        time: 0.0,
        integral: [0.0; 2],
        states: Vec::new(),
        force_ratio: 0.0,
        outside: 0.0,
        reached: Vec::new(),
        wraps: [0; 4],
    })
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(build_model()?))
}

/// Joint target at time `t` and the index of the hold it belongs to.
fn target(t: f64) -> ([f64; 2], Option<usize>) {
    if t < START {
        return (REST, None);
    }
    let k = (((t - START) / HOLD).floor() as usize).min(TARGETS.len() - 1);
    (TARGETS[k], Some(k))
}

/// Smoothstep joint reference (angles, rates) from the previous target to the current one.
fn reference(t: f64) -> ([f64; 2], [f64; 2]) {
    let (to, hold) = target(t);
    let Some(k) = hold else {
        return (to, [0.0; 2]);
    };
    let from = if k == 0 { REST } else { TARGETS[k - 1] };
    let x = ((t - START - HOLD * k as f64) / MOVE).clamp(0.0, 1.0);
    let s = x * x * (3.0 - 2.0 * x);
    let rate = 6.0 * x * (1.0 - x) / MOVE;
    (
        [0, 1].map(|j| from[j] + (to[j] - from[j]) * s),
        [0, 1].map(|j| (to[j] - from[j]) * rate),
    )
}

/// Hand position at joint angles `q` (rotation about +Z takes +X towards +Y).
fn tip_at(q: [f64; 2]) -> Vec3 {
    let dir = |a: f64| Vec3::new(a.cos(), a.sin(), 0.0);
    SHOULDER + dir(q[0]) * LINK[0] + dir(q[0] + q[1]) * LINK[1]
}

impl Arm {
    fn pose(&self, body: BodyId) -> Transform {
        self.state
            .body_q
            .host()
            .ok()
            .and_then(|p| p.get(body.index()).copied())
            .unwrap_or(Transform::IDENTITY)
    }

    fn tip(&self) -> Vec3 {
        self.pose(self.links[1]).transform_point(Vec3::X * LINK[1])
    }

    fn joint_q(&self) -> Result<([f64; 2], [f64; 2])> {
        let (q, qd) = (self.state.joint_q.host()?, self.state.joint_qd.host()?);
        let (a, b) = (self.joints[0].index(), self.joints[1].index());
        Ok(([q[a], q[b]], [qd[a], qd[b]]))
    }

    /// Muscle controls that track the target: PID torques split over agonist and antagonist.
    fn controls(&mut self) -> Result<[f64; 4]> {
        let (goal, rate) = reference(self.time);
        let (q, qd) = self.joint_q()?;
        let mut torque = [0.0; 2];
        for j in 0..2 {
            let e = goal[j] - q[j];
            if e.abs() < INTEGRATE_BELOW {
                self.integral[j] =
                    (self.integral[j] + e * DT).clamp(-INTEGRAL_LIMIT, INTEGRAL_LIMIT);
            }
            torque[j] = KP[j] * e + KI[j] * self.integral[j] + KD[j] * (rate[j] - qd[j]);
        }
        let kin = PointKinematics::new(&self.model, &self.state)?;
        let tendons = all_tendon_kinematics(&self.model, &kin)?;
        let dof = self.model.joint_dof_offset.host()?;
        let mut u = [BASELINE; 4];
        for (i, a) in self.model.actuators().iter().enumerate() {
            let trn = actuator_transmission(&kin, a, &tendons, None)?;
            let j = usize::from(i >= 2);
            let arm = trn.moment.joint[dof[self.joints[j].index()] as usize];
            let per_unit = -arm * self.peak[i];
            if per_unit * torque[j] > 0.0 {
                u[i] = (BASELINE + torque[j] / per_unit).clamp(0.0, 1.0);
            }
        }
        Ok(u)
    }

    fn substep(&mut self) -> Result<()> {
        let u = self.controls()?;
        self.control.joint_force.host_mut()?.fill(0.0);
        let (model, state) = (&self.model, &self.state);
        self.states = self
            .actuators
            .apply(model, state, &u, DT, &mut self.control)?;
        let (model, state, control) = (&self.model, &self.state, &self.control);
        self.solver
            .step(model, state, control, &self.contacts, DT, &mut self.next)?;
        std::mem::swap(&mut self.state, &mut self.next);
        self.time += DT;
        for (i, s) in self.states.iter().enumerate() {
            self.force_ratio = self.force_ratio.max(s.force.abs() / self.bound[i]);
            let [lo, hi] = self.model.actuators()[i].length_range;
            self.outside = self.outside.max(lo - s.length).max(s.length - hi);
        }
        Ok(())
    }
}

impl Scene for Arm {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.substep()?;
        }
        for (t, wraps) in self.tendons.iter().zip(&mut self.wraps) {
            let k = tendon_kinematics(&self.model, &self.state, *t)?;
            *wraps += usize::from(!k.arcs.is_empty());
        }
        if let (goal, Some(hold)) = target(self.time) {
            let end = START + HOLD * (hold as f64 + 1.0);
            if self.reached.len() == hold && self.time + dt >= end - 1e-9 {
                self.reached.push((self.tip() - tip_at(goal)).length());
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let table = SHOULDER.z - 0.05;
        canvas.cuboid(
            at(z_up(Vec3::new(0.2, 0.0, table - 0.02))),
            Vec3::new(0.75, 0.02, 0.75),
            palette::GRAPHITE,
        );
        canvas.cuboid(
            at(z_up(SHOULDER + Vec3::new(-0.26, 0.0, -0.025))),
            Vec3::new(0.05, 0.02, 0.16),
            palette::STEEL,
        );
        for (drum, r) in self.drums.iter().zip([SHOULDER_R, ELBOW_R]) {
            let p = self
                .model
                .site_world_pose(*drum, &self.state)
                .unwrap_or(Transform::IDENTITY);
            let axis = Vec3::Z * 0.02;
            canvas.cylinder(
                z_up(p.position - axis),
                z_up(p.position + axis),
                r,
                palette::SKY,
            );
        }
        let lift = Vec3::Z * 0.045;
        for (i, body) in self.links.iter().enumerate() {
            let p = self.pose(*body);
            canvas.capsule(
                z_up(p.position + lift),
                z_up(p.transform_point(Vec3::X * LINK[i]) + lift),
                0.022,
                palette::IVORY,
            );
        }
        for (i, t) in self.tendons.iter().enumerate() {
            let act = self
                .states
                .get(i)
                .map_or(0.0, |s| s.activation.clamp(0.0, 1.0).sqrt());
            let color = palette::mix(palette::STEEL, palette::CORAL, act);
            if let Ok(k) = tendon_kinematics(&self.model, &self.state, *t) {
                for branch in k.polyline(16) {
                    let pts: Vec<Vec3> = branch.into_iter().map(z_up).collect();
                    canvas.polyline(&pts, 0.005 + 0.01 * act, color);
                }
            }
        }
        let (goal, hold) = target(self.time);
        let error = (self.tip() - tip_at(goal)).length();
        let mark = if error < REACH {
            palette::LIME
        } else {
            palette::AMBER
        };
        canvas.ball(z_up(tip_at(goal) + lift), 0.03, mark);
        canvas.ball(z_up(self.tip() + lift), 0.02, palette::VIOLET);
        for (i, s) in self.states.iter().enumerate() {
            let [lo, hi] = self.model.actuators()[i].length_range;
            canvas.text(format!(
                "{:<17} peak {:5.0} N  act {:4.2}  force {:6.1} N  length {:5.3} in [{:5.3}, {:5.3}] m",
                NAMES[i], self.peak[i], s.activation, s.force, s.length, lo, hi
            ));
        }
        let target = hold.map_or("rest".to_owned(), |k| {
            format!("{} of {}", k + 1, TARGETS.len())
        });
        canvas.text(format!("target {target}  hand error {:5.3} m", error));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.state.joint_q.host()?.iter().all(|q| q.is_finite());
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let worst = self.reached.iter().copied().fold(0.0, f64::max);
        let reached = self.reached.iter().filter(|e| **e < REACH).count();
        let mut checks = vec![
            Check::at_most(
                "muscle force / (peak fvmax + passive at range end)",
                self.force_ratio,
                1.0,
                "",
            ),
            Check::at_most(
                "tendon length outside compiled range",
                self.outside,
                1e-9,
                "m",
            ),
            Check::at_least("targets reached", reached as f64, TARGETS.len() as f64, ""),
            Check::at_most("worst hand error at hold end", worst, REACH, "m"),
        ];
        for (name, wraps) in NAMES.iter().zip(self.wraps) {
            checks.push(Check::at_least(
                format!("frames {name} wraps its drum"),
                wraps as f64,
                30.0,
                "",
            ));
        }
        checks
    }
}
