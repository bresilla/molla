//! One humanoid in a world of its own on the shared terrain: contacts, motors and readings.

use super::body::{self, BODIES, HINGES, JOINTS, PARTS, ROOT_Q, ROOT_V};
use molla_core::Result;
use molla_geometry::block_field::BlockField;
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sim::{Contacts, Control, JointTargetMode, Model, State, eval_body_velocities, eval_fk};
use molla_solvers::Solver;
use molla_solvers::convex_constraints::{ConvexConstraintSolver, ConvexSolverConfig};

const FRICTION: Real = 0.8;
const GRAVITY: Real = 9.81;
const MOST_CONTACTS: usize = 96;
/// Gap at which even a part at rest lists a contact (m).
const NEAR: Real = 0.001;
/// Marks a contact between the two legs in the list of touching parts.
const LEG: usize = usize::MAX;

/// Work done on the robot since its last start (J).
#[derive(Clone, Copy, Debug, Default)]
pub struct Work {
    pub motors: Real,
    /// By contacts and joint stops.
    pub contacts: Real,
}

pub struct Walker {
    pub state: State,
    next: State,
    control: Control,
    pub contacts: Contacts,
    pub touching: Vec<usize>,
    pub solver: ConvexConstraintSolver,
    /// Mass centres in the body frames.
    centres: Vec<Vec3>,
    /// Joint angles the motors pull towards.
    pub aim: [Real; JOINTS],
    /// Torque each motor gave in the last step (N m).
    pub torque: [Real; JOINTS],
    /// Upward force of the ground on each foot (N).
    pub load: [Real; 2],
    /// Speed at which each loaded sole slides, averaged over its contacts by their force (m/s).
    pub slide: [Real; 2],
    /// Whether anything but a foot touches the ground.
    pub down: bool,
    /// Whether nothing holds the robot.
    pub free: bool,
    /// Deepest overlap of a sole with the ground in the last step (m).
    pub sunk: Real,
    /// Work account, kept when wanted.
    pub audit: Option<Work>,
}

/// Room for contacts that all take the material of the soles.
fn contacts() -> Result<Contacts> {
    let mut contacts = Contacts::with_capacity(MOST_CONTACTS);
    contacts.a_shape.host_mut()?.fill(body::SURFACE);
    contacts.b_shape.host_mut()?.fill(body::SURFACE);
    Ok(contacts)
}

impl Walker {
    pub fn new(model: &Model) -> Result<Self> {
        let config = ConvexSolverConfig {
            iterations: 20,
            tolerance: 1.0e-6,
            ls_iterations: 20,
            closing_gaps: true,
            ..ConvexSolverConfig::default()
        };
        Ok(Self {
            state: model.state()?,
            next: model.state()?,
            control: body::control(model)?,
            contacts: contacts()?,
            touching: Vec::with_capacity(MOST_CONTACTS),
            solver: ConvexConstraintSolver::new(config),
            centres: model.body_com.host()?.to_vec(),
            aim: HINGES.map(|h| h.home),
            torque: [0.0; JOINTS],
            load: [0.0; 2],
            slide: [0.0; 2],
            down: false,
            free: false,
            sunk: 0.0,
            audit: None,
        })
    }

    /// Start at the coordinates `q` with the rates `qd`.
    pub fn place(&mut self, model: &Model, q: &[Real], qd: &[Real]) -> Result<()> {
        self.state.joint_q.host_mut()?.copy_from_slice(q);
        self.state.joint_qd.host_mut()?.copy_from_slice(qd);
        eval_fk(model, &mut self.state)?;
        eval_body_velocities(model, &mut self.state)?;
        self.solver.reset_warm_start();
        self.aim = HINGES.map(|h| h.home);
        self.torque = [0.0; JOINTS];
        self.load = [0.0; 2];
        self.down = false;
        self.sunk = 0.0;
        self.audit = self.audit.map(|_| Work::default());
        Ok(())
    }

    pub fn q(&self) -> &[Real] {
        self.state.joint_q.host().unwrap_or(&[])
    }

    pub fn qd(&self) -> &[Real] {
        self.state.joint_qd.host().unwrap_or(&[])
    }

    pub fn pose(&self, body: usize) -> Transform {
        self.state
            .body_q
            .host()
            .map_or(Transform::IDENTITY, |p| p[body])
    }

    /// Place and attitude of the pelvis.
    pub fn root(&self) -> (Vec3, Quat) {
        let q = self.q();
        (
            Vec3::new(q[0], q[1], q[2]),
            Quat::from_xyzw(q[3], q[4], q[5], q[6]),
        )
    }

    /// Velocity of the world point `at` of `body`.
    pub fn speed_at(&self, body: usize, at: Vec3) -> Vec3 {
        let (Ok(poses), Ok(speeds)) = (self.state.body_q.host(), self.state.body_qd.host()) else {
            return Vec3::NAN;
        };
        let centre = poses[body].transform_point(self.centres[body]);
        speeds[body].linear + speeds[body].angular.cross(at - centre)
    }

    /// Change the speed of the whole robot by `push` along X and Z (m/s).
    pub fn shove(&mut self, model: &Model, push: [Real; 2]) -> Result<()> {
        let qd = self.state.joint_qd.host_mut()?;
        qd[0] += push[0];
        qd[2] += push[1];
        eval_body_velocities(model, &mut self.state)
    }

    /// One physics step of `dt` on `field`.
    pub fn step(&mut self, model: &Model, field: &BlockField, dt: Real) -> Result<()> {
        self.meet(field, dt)?;
        let before: [Real; JOINTS] = std::array::from_fn(|k| self.qd()[ROOT_V + k]);
        let angles: [Real; JOINTS] = std::array::from_fn(|k| self.q()[ROOT_Q + k]);
        let start = match self.audit {
            Some(_) => self.qd().to_vec(),
            None => Vec::new(),
        };
        let pull: [Real; JOINTS] = std::array::from_fn(|k| {
            let h = &HINGES[k];
            h.stiffness * (self.aim[k] - angles[k]) - h.damping * before[k]
        });
        let caps: [Real; JOINTS] =
            std::array::from_fn(|k| body::ceiling(&HINGES[k], before[k] * pull[k].signum()));
        let mut full = [None; JOINTS];
        for k in 0..JOINTS {
            if pull[k].abs() > caps[k] {
                full[k] = Some(pull[k].signum() * caps[k]);
            }
        }
        self.drive(&full)?;
        self.solver.step(
            model,
            &self.state,
            &self.control,
            &self.contacts,
            dt,
            &mut self.next,
        )?;
        for (k, t) in self.torque.iter_mut().enumerate() {
            *t = self.solver.drive_force(ROOT_V + k).unwrap_or(Real::NAN);
        }
        std::mem::swap(&mut self.state, &mut self.next);
        self.read()?;
        if let Some(mut work) = self.audit {
            let mean: Vec<Real> = start
                .iter()
                .zip(self.qd())
                .map(|(a, b)| 0.5 * (a + b))
                .collect();
            for (t, v) in self.torque.iter().zip(&mean[ROOT_V..]) {
                work.motors += t * v * dt;
            }
            let rows = self.solver.rows();
            for (r, f) in self.solver.solution().force.iter().enumerate() {
                let (columns, values) = rows.jacobian_row(r);
                let rate: Real = columns
                    .iter()
                    .zip(values)
                    .map(|(&c, v)| v * mean[c as usize])
                    .sum();
                work.contacts += f * rate * dt;
            }
            self.audit = Some(work);
        }
        Ok(())
    }

    /// Set the motors: servos towards the aim, or the constant torque in `full`.
    fn drive(&mut self, full: &[Option<Real>; JOINTS]) -> Result<()> {
        let modes = self.control.joint_target_mode.host_mut()?;
        let aims = self.control.joint_target_pos.host_mut()?;
        for (k, torque) in full.iter().enumerate() {
            let mode = match torque {
                Some(_) => JointTargetMode::Effort,
                None => JointTargetMode::Position,
            };
            modes[ROOT_V + k] = mode as u32;
            aims[ROOT_V + k] = torque.unwrap_or(self.aim[k]);
        }
        Ok(())
    }

    /// List the contacts of all parts at the present pose, and those they can reach within `dt`.
    fn meet(&mut self, field: &BlockField, dt: Real) -> Result<()> {
        self.contacts.clear();
        self.touching.clear();
        self.sunk = 0.0;
        let mut ahead = [0.0; PARTS.len()];
        for (way, part) in ahead.iter_mut().zip(&PARTS) {
            let pose = self.pose(part.body);
            let speed = |at| self.speed_at(part.body, pose.transform_point(at)).length();
            *way = NEAR + dt * speed(part.a).max(speed(part.b));
        }
        let poses = self.state.body_q.host()?;
        let c = &mut self.contacts;
        let (body_a, body_b) = (c.a_index.host_mut()?, c.b_index.host_mut()?);
        let (point, normal) = (c.point.host_mut()?, c.normal.host_mut()?);
        let (depth, friction) = (c.depth.host_mut()?, c.friction.host_mut()?);
        let touching = &mut self.touching;
        let mut add = |part: usize, a: u32, b: u32, at: Vec3, n: Vec3, overlap: Real| {
            let i = touching.len();
            if i < MOST_CONTACTS {
                touching.push(part);
                (body_a[i], body_b[i]) = (a, b);
                (point[i], normal[i]) = (at, n);
                (depth[i], friction[i]) = (overlap, FRICTION);
            }
        };
        for (k, part) in PARTS.iter().enumerate() {
            let pose = poses[part.body];
            let (a, b) = (pose.transform_point(part.a), pose.transform_point(part.b));
            field.capsule(a, b, part.radius, ahead[k], &mut |c| {
                add(
                    k,
                    u32::MAX,
                    part.body as u32,
                    c.point,
                    c.normal,
                    -c.separation,
                );
                if k < 4 {
                    self.sunk = self.sunk.max(-c.separation);
                }
            });
        }
        for (l, r) in &body::BETWEEN_LEGS {
            let ends = |p: &body::Part| {
                let pose = poses[p.body];
                [pose.transform_point(p.a), pose.transform_point(p.b)]
            };
            let (p, q) = nearest(ends(l), ends(r));
            let (way, reach) = (q - p, l.radius + r.radius);
            let distance = way.length();
            if distance < reach && distance > 1.0e-6 {
                let n = way / distance;
                let at = p + n * (l.radius - 0.5 * (reach - distance));
                add(LEG, l.body as u32, r.body as u32, at, n, reach - distance);
            }
        }
        c.count = touching.len() as u32;
        Ok(())
    }

    /// Foot loads, sliding and falls from the contacts of the last step.
    fn read(&mut self) -> Result<()> {
        (self.load, self.slide) = ([0.0; 2], [0.0; 2]);
        (self.down, self.free) = (false, true);
        let mut pressed = [0.0; 2];
        for (i, &part) in self.touching.iter().enumerate() {
            if part == LEG {
                continue;
            }
            let force = self.solver.contact_force(i).unwrap_or_default()[0];
            if force <= 0.0 {
                continue;
            }
            self.free = false;
            if part >= 6 {
                self.down = true;
            } else if part < 4 {
                let (at, n) = (
                    self.contacts.point.host()?[i],
                    self.contacts.normal.host()?[i],
                );
                let speed = self.speed_at(PARTS[part].body, at);
                self.load[part / 2] += force * n.y.max(0.0);
                self.slide[part / 2] += force * (speed - n * speed.dot(n)).length();
                pressed[part / 2] += force;
            }
        }
        for (slide, force) in self.slide.iter_mut().zip(pressed) {
            *slide /= force.max(1.0);
        }
        Ok(())
    }

    /// Kinetic and potential energy, turning rotors included (J).
    pub fn energy(&self, model: &Model) -> Result<Real> {
        let (mass, inertia) = (model.body_mass.host()?, model.body_inertia.host()?);
        let com = model.body_com.host()?;
        let (poses, speeds) = (self.state.body_q.host()?, self.state.body_qd.host()?);
        let mut sum = 0.0;
        for b in 0..BODIES {
            let spin = poses[b].rotation.inverse() * speeds[b].angular;
            sum += 0.5 * mass[b] * speeds[b].linear.length_squared()
                + 0.5 * spin.dot(inertia[b] * spin)
                + mass[b] * GRAVITY * poses[b].transform_point(com[b]).y;
        }
        let rotors = HINGES.iter().zip(&self.qd()[ROOT_V..]);
        Ok(sum + rotors.map(|(h, v)| 0.5 * h.rotor * v * v).sum::<Real>())
    }

    pub fn finite(&self) -> bool {
        self.q().iter().chain(self.qd()).all(|v| v.is_finite())
    }
}

/// Nearest points of two segments.
fn nearest([a, b]: [Vec3; 2], [c, d]: [Vec3; 2]) -> (Vec3, Vec3) {
    let (u, v, w) = (b - a, d - c, a - c);
    let (uu, uv, vv) = (u.dot(u), u.dot(v), v.dot(v));
    let (uw, vw) = (u.dot(w), v.dot(w));
    let spread = uu * vv - uv * uv;
    let mut s = if spread > 1.0e-9 * uu * vv {
        ((uv * vw - vv * uw) / spread).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let t = ((uv * s + vw) / vv).clamp(0.0, 1.0);
    s = ((uv * t - uw) / uu).clamp(0.0, 1.0);
    (a + u * s, c + v * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat() -> BlockField {
        BlockField::new(4, 4, 1.0, [-2.0, -2.0], vec![0.0; 16]).unwrap()
    }

    fn standing(model: &Model) -> Walker {
        let mut w = Walker::new(model).unwrap();
        w.audit = Some(Work::default());
        let q = body::home(Vec3::new(0.0, body::STAND + 0.002, 0.0), 0.3);
        w.place(model, &q, &[0.0; ROOT_V + JOINTS]).unwrap();
        w
    }

    #[test]
    fn the_robot_stands_on_both_feet_and_the_ground_carries_its_weight() {
        let model = body::model().unwrap();
        let mut w = standing(&model);
        let mut repeated = 0;
        for _ in 0..240 {
            w.step(&model, &flat(), 1.0 / 240.0).unwrap();
            repeated += usize::from(w.solver.solves() > 1);
        }
        let weight = body::mass() * GRAVITY;
        let load = w.load[0] + w.load[1];
        assert!((load / weight - 1.0).abs() < 0.05, "{load} {weight}");
        assert!((w.load[0] - w.load[1]).abs() < 0.05 * weight);
        assert!(!w.down && w.sunk < 0.002, "{}", w.sunk);
        assert!(repeated < 24, "{repeated} of 240 steps solved again");
    }

    #[test]
    fn a_pushed_robot_falls_and_every_joule_is_accounted_for() {
        let model = body::model().unwrap();
        let mut w = standing(&model);
        w.state.joint_qd.host_mut().unwrap()[0] = -1.5;
        eval_body_velocities(&model, &mut w.state).unwrap();
        let start = w.energy(&model).unwrap();
        for _ in 0..800 {
            w.step(&model, &flat(), 0.0025).unwrap();
        }
        let work = w.audit.unwrap();
        let change = w.energy(&model).unwrap() - start;
        let error = change - work.motors - work.contacts;
        assert!(w.down && w.root().0.y < 0.35, "{}", w.root().0);
        assert!(change < -150.0, "{change}");
        assert!(
            error.abs() < 0.005 * change.abs(),
            "{error} {change} {work:?}"
        );
    }

    /// A robot thrown down feet first cannot get more torque than its motors have.
    #[test]
    fn motors_stay_within_their_torque_in_a_hard_landing() {
        let model = body::model().unwrap();
        let mut w = standing(&model);
        w.state.joint_qd.host_mut().unwrap()[1] = -6.0;
        eval_body_velocities(&model, &mut w.state).unwrap();
        let mut most: Real = 0.0;
        for _ in 0..120 {
            w.step(&model, &flat(), 1.0 / 240.0).unwrap();
            for (t, h) in w.torque.iter().zip(&HINGES) {
                most = most.max(t.abs() / h.torque);
            }
        }
        assert!(most > 0.9 && most < 1.001, "{most}");
        assert!(w.audit.unwrap().motors.is_finite());
    }

    #[test]
    fn segments_find_their_nearest_points() {
        let (p, q) = nearest(
            [Vec3::ZERO, Vec3::X],
            [Vec3::new(0.3, 1.0, -1.0), Vec3::new(0.3, 1.0, 1.0)],
        );
        assert!(p.distance(Vec3::X * 0.3) < 1e-12 && q.distance(Vec3::new(0.3, 1.0, 0.0)) < 1e-12);
    }
}
