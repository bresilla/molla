use super::craft;
use crate::harness::prelude::*;
use crate::robots::kit::{self, Slot};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::BodyDesc;
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::analysis::{bias_forces, full_mass_matrix, point_jacobian, point_jacobian_dot};
use std::f64::consts::FRAC_PI_2;

pub const SPEC: Spec = Spec {
    name: "satellite_catch",
    about: "A robot arm on a small station catches a slowly tumbling satellite and brings it to rest.",
    look_for: "the hand first turns along with the satellite, then closes on its handle and slows it down; the station drifts and turns a little, because it takes over the motion.",
    view: View::Orbit {
        start: camera([1.7, 3.7, 0.0], 8.6, 0.42, 0.16),
        rate: 0.0,
    },
    seconds: 24.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const STEP: f64 = 1.0 / 480.0;
/// Seconds shown in one second of film.
const LAPSE: f64 = 2.0;
/// Height of the station's axis over the floor.
const LEVEL: f64 = 3.0;
const STATION_MASS: f64 = 1400.0;
const STATION: (f64, f64) = (1.55, 0.95);
const TARGET_MASS: f64 = 320.0;
const TARGET: Vec3 = Vec3::new(0.50, 0.55, 0.50);
/// Handle in the frame of the satellite: a bar along Y held off its -X face.
const HANDLE: Vec3 = Vec3::new(-0.68, 0.22, 0.0);
const BAR: Vec3 = Vec3::new(0.022, 0.15, 0.016);
/// Drift (m/s) and tumbling (rad/s) of the satellite.
const DRIFT: Vec3 = Vec3::new(-0.012, 0.018, 0.022);
const TUMBLE: Vec3 = Vec3::new(0.11, 0.012, -0.018);
/// Place and turn of the satellite at the moment the hand should close.
const MEET: Vec3 = Vec3::new(3.95, 3.95, 0.10);
const MEET_ROLL: f64 = 0.45;

/// Points of the arm in the station frame: foot, shoulder, elbow and wrist.
const FOOT: Vec3 = Vec3::new(0.95, 0.95, 0.0);
const SHOULDER: Vec3 = Vec3::new(0.95, 1.35, 0.0);
const ELBOW: Vec3 = Vec3::new(0.75, 2.85, 0.0);
const WRIST: Vec3 = Vec3::new(1.70, 1.62, 0.0);
const YAW: Vec3 = Vec3::new(1.92, 1.62, 0.0);
const ROLL: Vec3 = Vec3::new(2.10, 1.62, 0.0);
const PALM: Vec3 = Vec3::new(2.28, 1.62, 0.0);
const TOOL: Vec3 = Vec3::new(2.44, 1.62, 0.0);
/// Mass of each link and its joint axis.
const LINKS: [(Vec3, Vec3, f64, Vec3); 6] = [
    (FOOT, SHOULDER, 12.0, Vec3::Y),
    (SHOULDER, ELBOW, 14.0, Vec3::Z),
    (ELBOW, WRIST, 10.0, Vec3::Z),
    (WRIST, YAW, 4.0, Vec3::Z),
    (YAW, ROLL, 3.0, Vec3::Y),
    (ROLL, PALM, 3.0, Vec3::X),
];
const LIMIT: [f64; 6] = [150.0, 150.0, 120.0, 60.0, 60.0, 60.0];
const FINGER: f64 = 0.8;
const PAD: Vec3 = Vec3::new(0.030, 0.055, 0.010);
const OPEN: f64 = 0.085;
const FRICTION: f64 = 0.6;
/// Closing force of each finger (N).
const SQUEEZE: f64 = 220.0;
/// Way to a point before the handle, on to the handle, closing, and slowing down (s).
const REACH: f64 = 13.0;
const SLIDE_IN: f64 = 5.0;
const CLOSE: f64 = 1.5;
const SLOW: f64 = 12.0;
const STANDOFF: f64 = 0.38;
const GRASP: f64 = REACH + SLIDE_IN;
const HELD: f64 = GRASP + CLOSE;
/// Position and velocity gains of the hand, empty and with the satellite.
const GAINS: [(f64, f64); 2] = [(60.0, 16.0), (4.0, 4.0)];

/// Wanted pose, velocity and acceleration of the hand.
#[derive(Clone, Copy)]
struct Goal {
    at: Transform,
    velocity: SpatialVector,
    accel: SpatialVector,
}

/// Motion of the hand against the station when it starts to slow down.
#[derive(Clone, Copy)]
struct Catch {
    at: Transform,
    velocity: SpatialVector,
}

struct SatelliteCatch {
    world: RigidWorld,
    station: BodyHandle,
    links: [BodyHandle; 6],
    fingers: [BodyHandle; 2],
    joints: [JointHandle; 6],
    slides: [JointHandle; 2],
    slots: [Slot; 6],
    slide_slots: [Slot; 2],
    target: BodyHandle,
    home: Transform,
    caught: Option<Catch>,
    time: f64,
    start: SpatialVector,
    leak: [f64; 2],
    demand: f64,
    /// Speed of the handle against the hand when the pads first touch (m/s).
    touch: Option<f64>,
    held: Option<Transform>,
    creep: f64,
    cone: f64,
    came: Vec3,
}

/// Slender link from `a` to `b` with its frame at `a`.
fn rod(a: Vec3, b: Vec3, mass: f64) -> MassProperties {
    let span = b - a;
    let axis = span.normalize_or(Vec3::Y);
    let slender = mass * span.length_squared() / 12.0;
    let along = Mat3::from_cols(axis * axis.x, axis * axis.y, axis * axis.z);
    MassProperties {
        mass,
        local_com: span * 0.5,
        inertia: Mat3::from_diagonal(Vec3::splat(slender + 0.5 * mass * 0.07 * 0.07))
            - along * slender,
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.scene.set_gravity(Vec3::ZERO)?;
    world.solver.substeps = 2;
    let origin = Vec3::Y * LEVEL;
    let (half, radius) = STATION;
    let across = STATION_MASS * (0.25 * radius * radius + half * half / 3.0) + 260.0;
    let station = rigid::body(
        &mut world,
        Transform::from_translation(origin),
        STATION_MASS,
        Vec3::new(0.5 * STATION_MASS * radius * radius + 260.0, across, across),
    )?;
    let (mut links, mut joints) = (Vec::new(), Vec::new());
    let mut parent = station;
    let free = |world: &mut RigidWorld, pose: Transform, mass: MassProperties, v: SpatialVector| {
        world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(mass),
            velocity: v,
            ..Default::default()
        })
    };
    let still = SpatialVector::ZERO;
    for (from, to, mass, axis) in LINKS {
        let pose = Transform::from_translation(origin + from);
        let link = free(&mut world, pose, rod(from, to, mass), still)?;
        joints.push(rigid::joint(
            &mut world,
            Some(parent),
            link,
            JointType::Revolute,
            origin + from,
            axis,
        )?);
        links.push(link);
        parent = link;
    }
    let (mut fingers, mut slides) = (Vec::new(), Vec::new());
    for side in [-1.0, 1.0] {
        let mass = MassProperties {
            mass: FINGER,
            local_com: Vec3::new(-0.05, 0.0, 0.02 * side),
            inertia: Mat3::from_diagonal(Vec3::splat(FINGER * 0.002)),
        };
        let pose = Transform::from_translation(origin + TOOL);
        let finger = free(&mut world, pose, mass, still)?;
        let slide = rigid::joint(
            &mut world,
            Some(parent),
            finger,
            JointType::Prismatic,
            origin + TOOL,
            Vec3::Z * side,
        )?;
        world
            .scene
            .set_joint_limits(slide, JointAxis::LinX, Some([-0.002, 0.11]))?;
        kit::part(
            &mut world,
            Some(finger),
            Transform::from_translation(Vec3::Z * side * PAD.z),
            ColliderGeometry::Cuboid { half_extents: PAD },
            FRICTION,
            (1, 2),
        )?;
        fingers.push(finger);
        slides.push(slide);
    }
    let back = Quat::from_scaled_axis(TUMBLE * -HELD);
    let pose = Transform::new(
        MEET - DRIFT * HELD,
        back * Quat::from_rotation_x(MEET_ROLL) * Quat::from_rotation_z(0.06),
    );
    let mass = MassProperties {
        mass: TARGET_MASS,
        local_com: Vec3::ZERO,
        inertia: Mat3::from_diagonal(Vec3::new(62.0, 58.0, 66.0)),
    };
    let target = free(&mut world, pose, mass, SpatialVector::new(DRIFT, TUMBLE))?;
    kit::part(
        &mut world,
        Some(target),
        Transform::from_translation(HANDLE),
        ColliderGeometry::Cuboid { half_extents: BAR },
        FRICTION,
        (2, 1),
    )?;
    let slots = |world: &RigidWorld, joints: &[JointHandle]| {
        joints
            .iter()
            .map(|j| kit::slot(world, *j))
            .collect::<Result<Vec<_>>>()
    };
    let (arm, grip) = (slots(&world, &joints)?, slots(&world, &slides)?);
    for (slot, slide) in grip.iter().zip(&slides) {
        world.scene.state_mut().joint_q.host_mut()?[slot.q] = OPEN;
        let _ = slide;
    }
    let mut state = world.scene.state().clone_host()?;
    molla_sim::eval_fk(world.scene.model(), &mut state)?;
    molla_sim::eval_body_velocities(world.scene.model(), &mut state)?;
    *world.scene.state_mut() = state;
    let mut scene = SatelliteCatch {
        world,
        station,
        links: links.try_into().map_err(|_| "links")?,
        fingers: fingers.try_into().map_err(|_| "fingers")?,
        joints: joints.try_into().map_err(|_| "joints")?,
        slides: slides.try_into().map_err(|_| "slides")?,
        slots: arm.try_into().map_err(|_| "slots")?,
        slide_slots: grip.try_into().map_err(|_| "slots")?,
        target,
        home: Transform::from_translation(origin + TOOL),
        caught: None,
        time: 0.0,
        start: still,
        leak: [0.0; 2],
        demand: 0.0,
        touch: None,
        held: None,
        creep: 0.0,
        cone: 0.0,
        came: DRIFT,
    };
    scene.start = rigid::momentum(&scene.world, &scene.bodies())?;
    Ok(Box::new(scene))
}

impl SatelliteCatch {
    fn bodies(&self) -> Vec<BodyHandle> {
        let arm = self.links.into_iter().chain(self.fingers);
        [self.station, self.target].into_iter().chain(arm).collect()
    }

    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::from_translation(Vec3::NAN))
    }

    /// Pose and velocity of the point between the pads.
    fn hand(&self) -> Result<(Transform, SpatialVector)> {
        let pose = self.pose(self.links[5]);
        let at = pose.transform_point(TOOL - ROLL);
        let velocity = self.world.scene.body_velocity_at_point(self.links[5], at)?;
        let spin = self.world.scene.body_velocity(self.links[5])?.angular;
        Ok((
            Transform::new(at, pose.rotation),
            SpatialVector::new(velocity, spin),
        ))
    }

    /// Handle `off` metres short of the grasp, moving with the satellite; `off` changes at
    /// `rate` and `gain`.
    fn handle(&self, off: f64, rate: f64, gain: f64) -> Result<Goal> {
        let pose = self.pose(self.target);
        let motion = self.world.scene.body_velocity(self.target)?;
        let w = motion.angular;
        let out = pose.rotation * Vec3::NEG_X;
        let at = pose.transform_point(HANDLE) + out * off;
        let arm = at - pose.position;
        let turn = Mat3::from_quat(pose.rotation);
        let body = self.world.scene.body_mass_properties(self.target)?.inertia;
        let inertia = turn * body * turn.transpose();
        let twist = inertia.inverse() * -(w.cross(inertia * w));
        let velocity = motion.linear + w.cross(arm) + out * rate;
        let accel =
            w.cross(w.cross(arm)) + twist.cross(arm) + w.cross(out) * (2.0 * rate) + out * gain;
        Ok(Goal {
            at: Transform::new(at, pose.rotation),
            velocity: SpatialVector::new(velocity, w),
            accel: SpatialVector::new(accel, twist),
        })
    }

    fn goal(&mut self) -> Result<Goal> {
        let t = self.time;
        if t < REACH {
            let (s, ds, dds) = kit::blend(t / REACH);
            let (ds, dds) = (ds / REACH, dds / (REACH * REACH));
            let to = self.handle(STANDOFF, 0.0, 0.0)?;
            let way = to.at.position - self.home.position;
            let turn = kit::rotation_error(to.at.rotation, self.home.rotation);
            return Ok(Goal {
                at: Transform::new(
                    self.home.position + way * s,
                    Quat::from_scaled_axis(turn * s) * self.home.rotation,
                ),
                velocity: SpatialVector::new(
                    to.velocity.linear * s + way * ds,
                    to.velocity.angular * s + turn * ds,
                ),
                accel: SpatialVector::new(
                    to.accel.linear * s + to.velocity.linear * (2.0 * ds) + way * dds,
                    to.accel.angular * s + to.velocity.angular * (2.0 * ds) + turn * dds,
                ),
            });
        }
        if t < HELD {
            let (s, ds, dds) = kit::blend((t - REACH) / SLIDE_IN);
            return self.handle(
                STANDOFF * (1.0 - s),
                -STANDOFF * ds / SLIDE_IN,
                -STANDOFF * dds / (SLIDE_IN * SLIDE_IN),
            );
        }
        let base = self.pose(self.station);
        let drift = self.world.scene.body_velocity(self.station)?;
        if self.caught.is_none() {
            let (at, v) = self.hand()?;
            let carried = self
                .world
                .scene
                .body_velocity_at_point(self.station, at.position)?;
            let inverse = base.rotation.inverse();
            self.caught = Some(Catch {
                at: base.inverse().compose(&at),
                velocity: SpatialVector::new(
                    inverse * (v.linear - carried),
                    inverse * (v.angular - drift.angular),
                ),
            });
        }
        let Some(catch) = self.caught else {
            return Err("nothing caught".into());
        };
        // The speed fades with a quintic blend; the way is its integral.
        let u = ((t - HELD) / SLOW).clamp(0.0, 1.0);
        let (s, ds, _) = kit::blend(u);
        let way = SLOW * (u - u.powi(4) * (2.5 - 3.0 * u + u * u));
        let (v, w) = (catch.velocity.linear, catch.velocity.angular);
        let local = Transform::new(
            catch.at.position + v * way,
            Quat::from_scaled_axis(w * way) * catch.at.rotation,
        );
        let at = base.compose(&local);
        let turn = base.rotation;
        let arm = at.position - self.world.scene.body_world_com(self.station)?;
        Ok(Goal {
            at,
            velocity: SpatialVector::new(
                drift.linear + drift.angular.cross(arm) + turn * v * (1.0 - s),
                drift.angular + turn * w * (1.0 - s),
            ),
            accel: SpatialVector::new(turn * v * (-ds / SLOW), turn * w * (-ds / SLOW)),
        })
    }

    /// Torques that give the hand the wanted acceleration while the station floats freely.
    fn drive(&mut self) -> Result<()> {
        let goal = self.goal()?;
        let (hand, v) = self.hand()?;
        let model = self.world.scene.model();
        let state = self.world.scene.state();
        let body = self
            .world
            .scene
            .body_index(self.links[5])
            .ok_or("missing hand")?;
        let n = model.joint_dof_total;
        let mut mass = full_mass_matrix(model, state)?;
        let bias = bias_forces(model, state)?;
        let jacobian = point_jacobian(model, state, body, hand.position)?;
        let rates = state.joint_qd.host()?;
        let (fall, twist) = point_jacobian_dot(model, state, body, hand.position)?.mul(rates);
        let (kp, kd) = GAINS[usize::from(self.time >= HELD)];
        let linear = goal.accel.linear
            + (goal.at.position - hand.position) * kp
            + (goal.velocity.linear - v.linear) * kd;
        let angular = goal.accel.angular
            + kit::rotation_error(goal.at.rotation, hand.rotation) * kp
            + (goal.velocity.angular - v.angular) * kd;

        // Fingers: together towards their opening, or pressing on the handle.
        let mut grip = [0.0; 2];
        let read = |s: Slot| kit::reading(&self.world, s);
        let (a, b) = (read(self.slide_slots[0])?, read(self.slide_slots[1])?);
        let mean = 0.5 * (a.0 + b.0);
        for (k, (x, rate)) in [a, b].into_iter().enumerate() {
            let sync = 4000.0 * (mean - x);
            let want = if self.time < GRASP {
                1500.0 * (OPEN - x)
            } else {
                let part = (self.time - GRASP) / CLOSE;
                let close = OPEN + (BAR.z - OPEN) * kit::blend(part / 0.6).0;
                1500.0 * (close - x).min(0.0) - SQUEEZE * kit::blend((part - 0.6) / 0.4).0
            };
            grip[k] = want + sync - 90.0 * rate;
        }

        // A caught satellite counts as part of the hand.
        let mut known: Vec<f64> = bias.iter().map(|b| -b).collect();
        if self.time >= HELD {
            let pose = self.pose(self.target);
            let turn = Mat3::from_quat(pose.rotation);
            let own = self.world.scene.body_mass_properties(self.target)?.inertia;
            let inertia = turn * own * turn.transpose();
            let carried = point_jacobian(model, state, body, pose.position)?;
            let (rise, swing) = point_jacobian_dot(model, state, body, pose.position)?.mul(rates);
            for c in 0..n {
                let (l, a) = (carried.linear_column(c), carried.angular_column(c));
                let column = carried.transpose_mul(l * TARGET_MASS, inertia * a);
                for r in 0..n {
                    mass[r * n + c] += column[r];
                }
            }
            let gyro = v.angular.cross(inertia * v.angular);
            let lag = carried.transpose_mul(rise * TARGET_MASS, inertia * swing + gyro);
            for (known, lag) in known.iter_mut().zip(lag) {
                *known -= lag;
            }
        }
        for (slot, force) in self.slide_slots.iter().zip(grip) {
            known[slot.v] += force;
        }
        let row = |rates: &[f64]| {
            let (l, a) = jacobian.mul(rates);
            [l.x, l.y, l.z, a.x, a.y, a.z]
        };
        let coast = row(&kit::solve(mass.clone(), known));
        let wanted = linear - fall;
        let spin = angular - twist;
        let aim = [wanted.x, wanted.y, wanted.z, spin.x, spin.y, spin.z];
        let mut system = vec![0.0; 36];
        for (c, slot) in self.slots.iter().enumerate() {
            let mut unit = vec![0.0; n];
            unit[slot.v] = 1.0;
            let answer = row(&kit::solve(mass.clone(), unit));
            for r in 0..6 {
                system[6 * r + c] = answer[r];
            }
        }
        let right = (0..6).map(|r| aim[r] - coast[r]).collect();
        let torque = kit::solve(system, right);
        for k in 0..6 {
            self.demand = self.demand.max(torque[k].abs() / LIMIT[k]);
            let held = torque[k].clamp(-LIMIT[k], LIMIT[k]);
            kit::effort(&mut self.world, self.joints[k], held)?;
        }
        for (slide, force) in self.slides.into_iter().zip(grip) {
            kit::effort(&mut self.world, slide, force)?;
        }
        Ok(())
    }

    fn watch(&mut self) -> Result<()> {
        let loads = self
            .fingers
            .map(|finger| kit::contact_load(&self.world, finger).0);
        let (hand, v) = self.hand()?;
        let grip = self.pose(self.target).transform_point(HANDLE);
        let slide = self.world.scene.body_velocity_at_point(self.target, grip)? - v.linear;
        if self.touch.is_none() && loads.iter().any(|l| l.length() > 0.0) {
            self.touch = Some(slide.length());
            self.came = self.world.scene.body_velocity(self.target)?.linear;
        }
        if self.time < HELD {
            return Ok(());
        }
        let place = hand.inverse().compose(&self.pose(self.target));
        let first = *self.held.get_or_insert(place);
        self.creep = self.creep.max(
            place
                .transform_point(HANDLE)
                .distance(first.transform_point(HANDLE)),
        );
        let across = hand.rotation * Vec3::Z;
        for load in loads {
            let normal = load.dot(across).abs();
            let side = (load - across * load.dot(across)).length();
            self.cone = self.cone.max(side / (FRICTION * normal).max(1e-9));
        }
        Ok(())
    }

    /// Velocity and spin that everything would have as one rigid body with today's momentum.
    fn as_one(&self) -> Result<SpatialVector> {
        let bodies = self.bodies();
        let total = rigid::momentum(&self.world, &bodies)?;
        let (mut mass, mut centre) = (0.0, Vec3::ZERO);
        for &b in &bodies {
            let m = self.world.scene.body_mass_properties(b)?.mass;
            mass += m;
            centre += self.world.scene.body_world_com(b)? * m;
        }
        centre /= mass;
        let mut inertia = Mat3::ZERO;
        for &b in &bodies {
            let own = self.world.scene.body_mass_properties(b)?;
            let turn = Mat3::from_quat(self.pose(b).rotation);
            let r = self.world.scene.body_world_com(b)? - centre;
            let outer = Mat3::from_cols(r * r.x, r * r.y, r * r.z);
            inertia += turn * own.inertia * turn.transpose()
                + (Mat3::from_diagonal(Vec3::splat(r.length_squared())) - outer) * own.mass;
        }
        let spin = inertia.inverse() * (total.angular - centre.cross(total.linear));
        let at = self.world.scene.body_world_com(self.station)?;
        Ok(SpatialVector::new(
            total.linear / mass + spin.cross(at - centre),
            spin,
        ))
    }
}

impl Scene for SatelliteCatch {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / STEP).round() as usize {
            self.drive()?;
            self.world.step(STEP)?;
            self.time += STEP;
            self.watch()?;
        }
        let now = rigid::momentum(&self.world, &self.bodies())?;
        self.leak[0] = self.leak[0].max((now.linear - self.start.linear).length());
        self.leak[1] = self.leak[1].max((now.angular - self.start.angular).length());
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        1.0 / LAPSE
    }

    fn draw(&self, canvas: &mut Canvas) {
        // The camera moves in on the hand while it closes and backs off for the slowing down.
        let near = kit::blend((self.time - 4.0) / 12.0).0;
        let far = kit::blend((self.time - HELD - 1.0) / 12.0).0;
        let mut view = SPEC.view.at(0.0);
        let grip = self.pose(self.links[5]).transform_point(TOOL - ROLL);
        view.target = view.target.lerp(grip, near * (1.0 - far));
        view.distance -= 6.0 * near * (1.0 - far) + 0.6 * far;
        // From the side of the station the satellite does not hide the handle.
        view.yaw -= 0.8 * near * (1.0 - far);
        canvas.camera = Some(view);
        draw_station(canvas, self.pose(self.station));
        canvas.hero(|canvas| {
            draw_target(canvas, self.pose(self.target));
            self.draw_arm(canvas);
        });
        let speed = |body: BodyHandle| {
            let v = self.world.scene.body_velocity(body).unwrap_or_default();
            (1e3 * v.linear.length(), v.angular.length().to_degrees())
        };
        let (a, b) = (speed(self.target), speed(self.station));
        canvas.text(format!(
            "{:<28} shown {LAPSE:.0} x faster",
            if self.time < REACH {
                "hand joins the tumbling"
            } else if self.time < GRASP {
                "hand slides onto the handle"
            } else if self.time < HELD {
                "fingers close"
            } else if self.time < HELD + SLOW {
                "arm slows the satellite"
            } else {
                "both move as one"
            }
        ));
        canvas.text(format!("satellite {:5.1} mm/s {:5.2} deg/s", a.0, a.1));
        canvas.text(format!("station   {:5.1} mm/s {:5.2} deg/s", b.0, b.1));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let velocity = |b: BodyHandle| self.world.scene.body_velocity(b).unwrap_or_default();
        let (station, target) = (velocity(self.station), velocity(self.target));
        let one = self
            .as_one()
            .unwrap_or(SpatialVector::new(Vec3::NAN, Vec3::NAN));
        let off = |a: Vec3, b: Vec3| 100.0 * (a - b).length() / b.length();
        let spin = (target.angular - station.angular).length();
        vec![
            Check::at_most(
                "total momentum gained or lost",
                self.leak[0] / self.start.linear.length(),
                1e-9,
                "",
            ),
            Check::at_most(
                "total spin gained or lost",
                self.leak[1] / self.start.angular.length(),
                1e-9,
                "",
            ),
            Check::at_most(
                "speed of handle against hand at first touch",
                1e3 * self.touch.unwrap_or(f64::NAN),
                2.0,
                "mm/s",
            ),
            Check::at_most(
                "spin of the satellite against the station at the end",
                1e3 * spin.to_degrees(),
                5.0,
                "mdeg/s",
            ),
            Check::at_most(
                "station drift off the shared momentum",
                off(station.linear, one.linear),
                2.0,
                "%",
            ),
            Check::at_most(
                "station spin off the shared momentum",
                off(station.angular, one.angular),
                2.0,
                "%",
            ),
            Check::at_most("handle creep between the pads", 1e3 * self.creep, 1.0, "mm"),
            Check::at_most(
                "friction in use of what the pads can hold",
                self.cone,
                0.8,
                "",
            ),
            Check::at_most("largest torque over the motor limit", self.demand, 1.0, ""),
        ]
    }
}

impl SatelliteCatch {
    fn draw_arm(&self, canvas: &mut Canvas) {
        let p: Vec<Transform> = self.links.iter().map(|&b| self.pose(b)).collect();
        let station = self.pose(self.station);
        let foot = station.transform_point(FOOT);
        let up = station.rotation * Vec3::Y;
        kit::hub(
            canvas,
            foot + up * 0.03,
            up,
            0.05,
            0.24,
            kit::METAL,
            kit::ALLOY,
        );
        kit::hub(
            canvas,
            foot + up * 0.20,
            up,
            0.13,
            0.15,
            kit::PAINT,
            kit::SHELL,
        );
        let side = p[1].rotation * Vec3::Z;
        let (s, e, w) = (p[1].position, p[2].position, p[3].position);
        // The booms run side by side, so that the elbow can fold.
        for (a, b, z, from, to) in [(s, e, 0.13, 0.105, 0.085), (e, w, -0.13, 0.085, 0.070)] {
            let shift = side * z;
            kit::link(
                canvas,
                a + shift,
                b + shift,
                side,
                (from, 0.075),
                (to, 0.065),
                kit::PAINT,
                kit::SHELL,
            );
            let (near, far) = (a + (b - a) * 0.30, a + (b - a) * 0.36);
            kit::link(
                canvas,
                near + shift,
                far + shift,
                side,
                (from * 0.98, 0.079),
                (from * 0.98, 0.079),
                kit::PAINT,
                palette::AMBER,
            );
        }
        for (at, z, half, r) in [
            (s, 0.03, 0.19, 0.12),
            (e, 0.0, 0.22, 0.10),
            (w, -0.05, 0.16, 0.085),
        ] {
            kit::hub(
                canvas,
                at + side * z,
                side,
                half,
                r,
                kit::PAINT,
                kit::CARBON,
            );
            kit::hub(
                canvas,
                at + side * z,
                side,
                half + 0.006,
                0.72 * r,
                kit::PAINT,
                palette::AMBER,
            );
        }
        let (yaw, roll) = (p[4].position, p[5].position);
        let axis = p[4].rotation * Vec3::X;
        canvas.cylinder(w, yaw, 0.055, palette::IVORY);
        kit::hub(
            canvas,
            yaw,
            p[4].rotation * Vec3::Y,
            0.10,
            0.075,
            kit::PAINT,
            kit::CARBON,
        );
        canvas.cylinder(yaw, roll, 0.055, palette::IVORY);
        kit::hub(canvas, roll, axis, 0.05, 0.085, kit::PAINT, palette::AMBER);
        let hand = p[5];
        let place = |at: Vec3| Transform::new(hand.transform_point(at - ROLL), hand.rotation);
        kit::hub(
            canvas,
            place(ROLL + Vec3::X * 0.09).position,
            hand.rotation * Vec3::X,
            0.05,
            0.07,
            kit::PAINT,
            kit::SHELL,
        );
        kit::rounded_box(
            canvas,
            place(PALM - Vec3::X * 0.02),
            Vec3::new(0.03, 0.06, 0.135),
            0.012,
            kit::PAINT,
            kit::CARBON,
        );
        for (finger, side) in self.fingers.into_iter().zip([-1.0, 1.0]) {
            let pose = self.pose(finger);
            let part = |at: Vec3| Transform::new(pose.transform_point(at), pose.rotation);
            kit::rounded_box(
                canvas,
                part(Vec3::new(-0.05, 0.0, side * (2.0 * PAD.z + 0.012))),
                Vec3::new(0.085, 0.045, 0.012),
                0.006,
                kit::METAL,
                kit::ALLOY,
            );
            canvas.cuboid(part(Vec3::Z * side * PAD.z), PAD, kit::RUBBER);
        }
    }
}

fn draw_target(canvas: &mut Canvas, pose: Transform) {
    let turned = pose.compose(&Transform::new(
        Vec3::ZERO,
        Quat::from_rotation_y(std::f64::consts::PI),
    ));
    craft::bus(canvas, turned, TARGET, palette::VIOLET);
    let place =
        |at: Vec3, turn: Quat| Transform::new(pose.transform_point(at), pose.rotation * turn);
    for side in [-1.0, 1.0] {
        craft::solar_panel(
            canvas,
            place(
                Vec3::new(0.1, side * (TARGET.y + 0.75), 0.0),
                Quat::from_rotation_y(-0.5),
            ),
            Vec3::new(0.32, 0.58, 0.012),
            palette::VIOLET,
        );
        let mast = |y: f64| pose.transform_point(Vec3::new(0.1, side * y, 0.0));
        canvas.cylinder(mast(TARGET.y), mast(TARGET.y + 0.2), 0.02, palette::STEEL);
        let post = HANDLE + Vec3::Y * side * (BAR.y - 0.012);
        canvas.cylinder(
            pose.transform_point(post),
            pose.transform_point(post.with_x(-TARGET.x)),
            0.014,
            palette::STEEL,
        );
    }
    kit::rounded_box(
        canvas,
        place(Vec3::new(-TARGET.x - 0.006, HANDLE.y, 0.0), Quat::IDENTITY),
        Vec3::new(0.01, 0.2, 0.12),
        0.006,
        kit::PAINT,
        palette::IVORY,
    );
    canvas.cuboid(place(HANDLE, Quat::IDENTITY), BAR, palette::LIME);
    craft::dish(
        canvas,
        pose.transform_point(Vec3::new(-TARGET.x, -0.25, 0.2)),
        pose.rotation * Vec3::new(-1.0, -0.3, 0.2),
        0.16,
    );
}

fn draw_station(canvas: &mut Canvas, pose: Transform) {
    let (half, radius) = STATION;
    let shell = |canvas: &mut Canvas, rings: &[(f64, f64)], material: f32, color: Color32| {
        let rings: Vec<_> = rings.iter().map(|&(x, r)| kit::ring(x, r, r)).collect();
        kit::loft(canvas, pose, &rings, 2.0, material, color);
    };
    shell(
        canvas,
        &[
            (-half, 0.55),
            (-half + 0.3, 0.97 * radius),
            (-half + 0.34, radius),
            (half - 0.34, radius),
            (half - 0.3, 0.97 * radius),
            (half, 0.55),
        ],
        kit::PAINT,
        palette::IVORY,
    );
    for (x, wide, color) in [
        (-0.95, 0.10, palette::TEAL),
        (-0.70, 0.04, palette::TEAL),
        (0.55, 0.05, palette::GRAPHITE),
    ] {
        let r = radius + 0.006;
        shell(canvas, &[(x - wide, r), (x + wide, r)], kit::PAINT, color);
    }
    shell(
        canvas,
        &[(half - 0.02, 0.5), (half + 0.12, 0.5), (half + 0.14, 0.44)],
        kit::METAL,
        palette::GRAPHITE,
    );
    shell(
        canvas,
        &[(-half - 0.12, 0.42), (-half + 0.02, 0.5)],
        kit::METAL,
        craft::FOIL,
    );
    for x in [-0.25, 0.15] {
        let out = pose.rotation * Vec3::new(0.0, 0.35, 0.94).normalize();
        let at = pose.transform_point(Vec3::new(x, 0.0, 0.0)) + out * radius;
        kit::hub(canvas, at, out, 0.015, 0.13, kit::METAL, kit::ALLOY);
        kit::hub(
            canvas,
            at,
            out,
            0.02,
            0.095,
            kit::PAINT,
            crate::harness::outdoor::GLASS,
        );
    }
    for side in [-1.0, 1.0] {
        let wing = pose.compose(&Transform::new(
            Vec3::new(-0.8, -0.1, side * (radius + 1.25)),
            Quat::from_rotation_x(-FRAC_PI_2) * Quat::from_rotation_z(FRAC_PI_2),
        ));
        craft::solar_panel(canvas, wing, Vec3::new(1.0, 0.45, 0.015), palette::TEAL);
        let root = pose.transform_point(Vec3::new(-0.8, -0.1, side * 0.9 * radius));
        let tip = pose.transform_point(Vec3::new(-0.8, -0.1, side * (radius + 0.28)));
        canvas.cylinder(root, tip, 0.04, palette::STEEL);
    }
}
