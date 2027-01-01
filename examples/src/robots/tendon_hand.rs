use super::kit::{self, Slot};
use crate::harness::prelude::*;
use molla_core::{BodyId, JointId, TendonId, WorldId};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::BodyDesc;
use molla_sim::{
    BodyParams, MassProperties, Model, ModelBuilder, SpatialTendon, State, TendonWaypoint,
    eval_body_velocities, eval_fk, tendon_kinematics,
};

use molla_solvers::tendon_forces;
use std::f64::consts::{FRAC_PI_2, TAU};

pub const SPEC: Spec = Spec {
    name: "tendon_hand",
    about: "A five-finger hand turns a free drum; twenty cables over pulleys drive every finger joint.",
    look_for: "the cables light up with tension as the fingers close, sweep the drum round, let go \
               and reach back for the next stroke.",
    view: View::Orbit {
        start: camera([0.0, 0.435, 0.0], 0.70, 0.35, 0.44),
        rate: 0.018,
    },
    seconds: 15.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 960.0;
const FINGERS: usize = 5;
const PALM_Y: f64 = 0.34;
const PALM_R: f64 = 0.12;
const LINKS: [f64; 2] = [0.11, 0.09];
const TIP: f64 = 0.018;
const DRUM_R: f64 = 0.064;
const DRUM_H: f64 = 0.042;
const DRUM_MASS: f64 = 0.5;
const DRUM_Y: f64 = PALM_Y + 0.165;
const POST_R: f64 = 0.030;
const MU: f64 = 0.8;
/// Pulley radii of the sweep, knuckle and middle joints (m).
const PULLEY: [f64; 3] = [0.020, 0.020, 0.014];
/// Clearance of a cable anchor from its pulley (m).
const LIP: f64 = 0.0005;
/// Sweep pulley offset out from the knuckle (m).
const OUT: f64 = 0.036;
/// Return springs of the two flexion joints: stiffness (N m/rad) and rest angle (rad).
const SPRING: [(f64, f64); 2] = [(0.35, -1.1), (0.12, -0.3)];
const SLACK: f64 = 2.0;
/// Time the colour of a cable takes to follow its tension (s).
const FADE: f64 = 0.25;
const TENSION_LIMIT: f64 = 90.0;
/// Tip stiffness (N/m), damping (N s/m) and grip force per finger (N).
const STIFF: f64 = 600.0;
const DAMP: f64 = 11.0;
const GRIP: f64 = 4.0;
const OPEN: f64 = 0.030;
const SWEEP: f64 = 0.66;
const STROKES: usize = 5;
/// Durations of close, turn, open and return (s).
const PHASE: [f64; 4] = [0.40, 1.35, 0.30, 0.80];
const LEAD: f64 = 0.25;
const HAND: u32 = 1;
const DRUM: u32 = 2;
const POST: u32 = 4;

/// Tip command at time `t`: angle about the drum, distance from its axis and stroke phase.
fn plan(t: f64) -> (f64, f64, usize) {
    let (far, near) = (DRUM_R + TIP + OPEN, DRUM_R + TIP - GRIP / STIFF);
    let cycle: f64 = PHASE.iter().sum();
    let k = ((t - LEAD) / cycle).floor();
    if k < 0.0 || k >= STROKES as f64 {
        return (-SWEEP, far, 3);
    }
    let mut left = t - LEAD - k * cycle;
    let mut phase = 0;
    while phase < 3 && left >= PHASE[phase] {
        left -= PHASE[phase];
        phase += 1;
    }
    let s = kit::blend(left / PHASE[phase]).0;
    match phase {
        0 => (-SWEEP, far + (near - far) * s, 0),
        1 => (-SWEEP + 2.0 * SWEEP * s, near, 1),
        2 => (SWEEP, near + (far - near) * s, 2),
        _ => (SWEEP - 2.0 * SWEEP * s, far, 3),
    }
}

/// Rotation of finger `i`: X points out from the palm centre, Y up.
fn base(i: usize) -> Transform {
    let turn = Quat::from_rotation_y(-TAU * i as f64 / FINGERS as f64);
    Transform::new(Vec3::Y * PALM_Y + turn * Vec3::X * PALM_R, turn)
}

/// Middle joint and tip in the finger frame at joint angles `q`.
fn reach(q: [f64; 3]) -> (Vec3, Vec3) {
    let tilt = Quat::from_rotation_x(q[0]);
    let along = |a: f64, l: f64| Vec3::new(-l * a.sin(), l * a.cos(), 0.0);
    let middle = along(q[1], LINKS[0]);
    let tip = middle + along(q[1] + q[2], LINKS[1]);
    (tilt * middle, tilt * tip)
}

/// Joint angles that put the tip at `p` in the finger frame.
fn angles(p: Vec3) -> [f64; 3] {
    let up = p.y.hypot(p.z);
    let d = up.hypot(p.x);
    let [a, b] = LINKS;
    let q2 = ((d * d - a * a - b * b) / (2.0 * a * b))
        .clamp(-1.0, 1.0)
        .acos();
    let q1 = (-p.x).atan2(up) - (b * q2.sin()).atan2(a + b * q2.cos());
    [p.z.atan2(p.y), q1, q2]
}

/// Velocity of the tip per unit rate of each joint, in the finger frame.
fn columns(q: [f64; 3]) -> [Vec3; 3] {
    let (middle, tip) = reach(q);
    let flex = Quat::from_rotation_x(q[0]) * Vec3::Z;
    [
        Vec3::X.cross(tip),
        flex.cross(tip),
        flex.cross(tip - middle),
    ]
}

/// Cable lengths relative to all joints at zero: deep flexor, short flexor, sweep pair.
fn excursion(q: [f64; 3]) -> [f64; 4] {
    let [r0, r1, r2] = PULLEY;
    [-r1 * q[1] - r2 * q[2], -r1 * q[1], r0 * q[0], -r0 * q[0]]
}

/// Cable model of the hand: the finger tree with sites, pulleys and spatial tendons.
struct Cables {
    model: Model,
    state: State,
    ids: Vec<TendonId>,
    offset: Vec<usize>,
    rate: Vec<usize>,
}

fn cables() -> Result<Cables> {
    let mut b = ModelBuilder::new();
    let mut ids = Vec::new();
    let mut joints: Vec<JointId> = Vec::new();
    let at = Transform::from_translation;
    for i in 0..FINGERS {
        b.begin_articulation();
        let frame = base(i);
        let mut parent = BodyId::NONE;
        let mut links = Vec::new();
        for k in 0..3 {
            let body = b.add_body(
                BodyParams::new()
                    .with_world(WorldId(0))
                    .with_mass(0.1)
                    .with_inertia(Mat3::from_diagonal(Vec3::splat(1e-4))),
            );
            let origin = [frame, Transform::IDENTITY, at(Vec3::Y * LINKS[0])][k];
            let axis = [Vec3::X, Vec3::Z, Vec3::Z][k];
            joints.push(b.add_joint_revolute(parent, body, origin, Transform::IDENTITY, axis)?);
            links.push(body);
            parent = body;
        }
        let [yoke, near, far] = [links[0], links[1], links[2]];
        let [r0, r1, r2] = PULLEY;
        let world = |p: Vec3| frame.compose(&at(p));
        let mut site = |name: &str, body: BodyId, pose: Transform| {
            b.add_site(&format!("{name}_{i}"), body, pose)
        };
        let x1 = -r1 - LIP;
        let foot = site("foot", BodyId::NONE, world(Vec3::new(x1, -0.055, 0.0)))?;
        let gate = site("gate", yoke, at(Vec3::new(x1, 0.0, 0.0)))?;
        let knuckle = site("knuckle", yoke, Transform::IDENTITY)?;
        let palmar = site("palmar", yoke, at(Vec3::new(-2.0 * r1, 0.012, 0.0)))?;
        let short_end = site("short_end", near, at(Vec3::new(x1, 0.050, 0.0)))?;
        let guide = site(
            "guide",
            near,
            at(Vec3::new(-r2 - LIP, LINKS[0] - 0.030, 0.0)),
        )?;
        let middle = site("middle", near, at(Vec3::Y * LINKS[0]))?;
        let over = site(
            "over",
            near,
            at(Vec3::new(-0.5 * r2, LINKS[0] + 2.0 * r2, 0.0)),
        )?;
        let (s, c) = 0.5_f64.sin_cos();
        let deep_end = site("deep_end", far, at(Vec3::new(c, s, 0.0) * (r2 + LIP)))?;
        let hub = site(
            "hub",
            BodyId::NONE,
            world(Vec3::X * OUT).compose(&Transform::new(
                Vec3::ZERO,
                Quat::from_rotation_y(FRAC_PI_2),
            )),
        )?;
        let top = site("top", BodyId::NONE, world(Vec3::new(OUT, 2.0 * r0, 0.0)))?;
        let mut sweeps = Vec::new();
        for side in [-1.0, 1.0] {
            let from = site(
                &format!("sweep_from_{side}"),
                BodyId::NONE,
                world(Vec3::new(OUT, -0.055, side * (r0 + LIP))),
            )?;
            let to = site(
                &format!("sweep_to_{side}"),
                yoke,
                at(Vec3::new(
                    OUT,
                    0.65_f64.cos() * (r0 + LIP),
                    -side * 0.65_f64.sin() * (r0 + LIP),
                )),
            )?;
            sweeps.push(vec![
                TendonWaypoint::Site(from),
                TendonWaypoint::WrapCylinder {
                    center_site: hub,
                    radius: r0,
                    side_site: Some(top),
                },
                TendonWaypoint::Site(to),
            ]);
        }
        let root = vec![
            TendonWaypoint::Site(foot),
            TendonWaypoint::Site(gate),
            TendonWaypoint::WrapCylinder {
                center_site: knuckle,
                radius: r1,
                side_site: Some(palmar),
            },
            TendonWaypoint::Site(short_end),
        ];
        let mut deep = root.clone();
        deep.extend([
            TendonWaypoint::Site(guide),
            TendonWaypoint::WrapCylinder {
                center_site: middle,
                radius: r2,
                side_site: Some(over),
            },
            TendonWaypoint::Site(deep_end),
        ]);
        for (path, name) in [deep, root]
            .into_iter()
            .chain(sweeps)
            .zip(["deep", "short", "left", "right"])
        {
            ids.push(b.add_spatial_tendon(SpatialTendon::new(
                &format!("{name}_{i}"),
                path,
                WorldId(0),
            ))?);
        }
    }
    let model = b.build()?;
    let state = model.state()?;
    let (coords, dofs) = (
        model.joint_coord_offset.host()?,
        model.joint_dof_offset.host()?,
    );
    let offset = joints.iter().map(|j| coords[j.index()] as usize).collect();
    let rate = joints.iter().map(|j| dofs[j.index()] as usize).collect();
    Ok(Cables {
        model,
        state,
        ids,
        offset,
        rate,
    })
}

struct Finger {
    bodies: [BodyHandle; 3],
    joints: [JointHandle; 3],
    slots: [Slot; 3],
}

struct Hand {
    world: RigidWorld,
    fingers: Vec<Finger>,
    drum: BodyHandle,
    cables: Cables,
    rest: Vec<f64>,
    tension: Vec<f64>,
    /// Tension the cable colours show, smoothed over [`FADE`] (N).
    shown: Vec<f64>,
    time: f64,
    heading: f64,
    turned: f64,
    drift: f64,
    pulley_error: f64,
    peak: f64,
    lowest: f64,
    grip: (f64, usize),
    support: f64,
    fall: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 2;
    let post = rigid::fixed(
        &mut world,
        Transform::from_translation(Vec3::Y * (DRUM_Y - DRUM_H - 0.05)),
    )?;
    kit::part(
        &mut world,
        Some(post),
        Transform::IDENTITY,
        ColliderGeometry::Cylinder {
            half_height: 0.05,
            radius: POST_R,
        },
        0.3,
        (POST, DRUM),
    )?;
    let drum = rigid::body(
        &mut world,
        Transform::from_translation(Vec3::Y * DRUM_Y),
        DRUM_MASS,
        {
            let side = DRUM_MASS * (0.25 * DRUM_R * DRUM_R + DRUM_H * DRUM_H / 3.0);
            Vec3::new(side, 0.5 * DRUM_MASS * DRUM_R * DRUM_R, side)
        },
    )?;
    kit::part(
        &mut world,
        Some(drum),
        Transform::IDENTITY,
        ColliderGeometry::Cylinder {
            half_height: DRUM_H,
            radius: DRUM_R,
        },
        MU,
        (DRUM, POST | HAND),
    )?;
    let mut fingers = Vec::new();
    for i in 0..FINGERS {
        fingers.push(finger(&mut world, i)?);
    }
    for f in &mut fingers {
        for k in 0..3 {
            f.slots[k] = kit::slot(&world, f.joints[k])?;
        }
    }
    let mut cables = cables()?;
    let rest = (0..cables.ids.len())
        .map(|k| {
            let q = start_angles();
            for i in 0..FINGERS {
                for (j, &angle) in q.iter().enumerate() {
                    let at = cables.offset[3 * i + j];
                    cables.state.joint_q.host_mut()?[at] = angle;
                }
            }
            eval_fk(&cables.model, &mut cables.state)?;
            let now = tendon_kinematics(&cables.model, &cables.state, cables.ids[k])?.length;
            Ok(now - excursion(q)[k % 4])
        })
        .collect::<Result<Vec<f64>>>()?;
    let count = cables.ids.len();
    Ok(Box::new(Hand {
        world,
        fingers,
        drum,
        cables,
        rest,
        tension: vec![0.0; count],
        shown: vec![0.0; count],
        time: 0.0,
        heading: 0.0,
        turned: 0.0,
        drift: 0.0,
        pulley_error: 0.0,
        peak: 0.0,
        lowest: f64::INFINITY,
        grip: (0.0, 0),
        support: 0.0,
        fall: 0.0,
    }))
}

/// Tip target of finger `i` in its own frame.
fn target(i: usize, turn: f64, radius: f64) -> Vec3 {
    let a = TAU * i as f64 / FINGERS as f64 + turn;
    let at = Vec3::new(radius * a.cos(), DRUM_Y, radius * a.sin());
    base(i).inverse().transform_point(at)
}

fn start_angles() -> [f64; 3] {
    let (turn, radius, _) = plan(0.0);
    angles(target(0, turn, radius))
}

/// Yoke, near and far links of finger `i`, placed at the starting pose.
fn finger(world: &mut RigidWorld, i: usize) -> Result<Finger> {
    let q = start_angles();
    let frame = base(i);
    let yoke = frame.compose(&Transform::from_rotation(Quat::from_rotation_x(q[0])));
    let near = yoke.compose(&Transform::from_rotation(Quat::from_rotation_z(q[1])));
    let far = near.compose(&Transform::new(
        Vec3::Y * LINKS[0],
        Quat::from_rotation_z(q[2]),
    ));
    let mut bodies = Vec::new();
    let mut joints = Vec::new();
    let mut parent = None;
    for (k, pose) in [yoke, near, far].into_iter().enumerate() {
        let mass = [0.08, 0.10, 0.06][k];
        let half = [0.0, 0.5 * LINKS[0], 0.5 * LINKS[1]][k];
        let body = world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::Y * half,
                inertia: Mat3::from_diagonal(rigid::box_inertia(
                    mass,
                    Vec3::new(0.014, half.max(0.014), 0.014),
                )),
            }),
            ..Default::default()
        })?;
        let axis = pose.rotation * [Vec3::X, Vec3::Z, Vec3::Z][k];
        let joint = rigid::joint(
            world,
            parent,
            body,
            JointType::Revolute,
            pose.position,
            axis,
        )?;
        world
            .scene
            .set_joint_armature(joint, JointAxis::AngX, 3e-4)?;
        bodies.push(body);
        joints.push(joint);
        parent = Some(body);
    }
    kit::part(
        world,
        Some(bodies[2]),
        Transform::from_translation(Vec3::Y * LINKS[1]),
        ColliderGeometry::Ball { radius: TIP },
        MU,
        (HAND, DRUM),
    )?;
    let empty = Slot { q: 0, v: 0 };
    Ok(Finger {
        bodies: [bodies[0], bodies[1], bodies[2]],
        joints: [joints[0], joints[1], joints[2]],
        slots: [empty; 3],
    })
}

/// Tensions of deep flexor, short flexor and sweep pair that give the joint torques `wanted`.
fn pull(wanted: [f64; 3]) -> [f64; 4] {
    let [r0, r1, r2] = PULLEY;
    let limit = |t: f64| t.clamp(SLACK, TENSION_LIMIT);
    let deep = limit(wanted[2] / r2);
    let short = limit(wanted[1] / r1 - deep);
    let pair = 0.5 * wanted[0].abs() / r0;
    let sweep = wanted[0] / r0;
    let left = limit(SLACK + pair - 0.5 * sweep);
    let right = limit(SLACK + pair + 0.5 * sweep);
    [deep, short, left, right]
}

impl Hand {
    /// Angles relative to the straight finger, and rates, of finger `i`.
    fn joints(&self, i: usize) -> Result<([f64; 3], [f64; 3])> {
        let start = start_angles();
        let (mut q, mut v) = ([0.0; 3], [0.0; 3]);
        for k in 0..3 {
            let (a, b) = kit::reading(&self.world, self.fingers[i].slots[k])?;
            (q[k], v[k]) = (a + start[k], b);
        }
        Ok((q, v))
    }

    fn drive(&mut self) -> Result<()> {
        let (turn, radius, _) = plan(self.time + DT);
        let before = plan(self.time);
        let mut springs = Vec::new();
        for i in 0..FINGERS {
            let (q, v) = self.joints(i)?;
            let goal = target(i, turn, radius);
            let speed = (goal - target(i, before.0, before.1)) / DT;
            let lever = columns(q);
            let velocity: Vec3 = (0..3).map(|k| lever[k] * v[k]).sum();
            let force = (goal - reach(q).1) * STIFF + (speed - velocity) * DAMP;
            let spring: [f64; 3] = std::array::from_fn(|k| match k {
                0 => 0.0,
                _ => -SPRING[k - 1].0 * (q[k] - SPRING[k - 1].1),
            });
            let wanted = std::array::from_fn(|k| lever[k].dot(force) - spring[k]);
            self.tension[4 * i..4 * i + 4].copy_from_slice(&pull(wanted));
            springs.extend(spring);
            for k in 0..3 {
                let at = 3 * i + k;
                self.cables.state.joint_q.host_mut()?[self.cables.offset[at]] = q[k];
                self.cables.state.joint_qd.host_mut()?[self.cables.rate[at]] = v[k];
            }
        }
        eval_fk(&self.cables.model, &mut self.cables.state)?;
        eval_body_velocities(&self.cables.model, &mut self.cables.state)?;
        let (_, lengths, force) =
            tendon_forces(&self.cables.model, &self.cables.state, &[], &self.tension)?;
        for i in 0..FINGERS {
            let (q, _) = self.joints(i)?;
            for (c, law) in excursion(q).into_iter().enumerate() {
                let measured = lengths[4 * i + c].length - self.rest[4 * i + c];
                self.pulley_error = self.pulley_error.max((measured - law).abs());
            }
            for k in 0..3 {
                let at = 3 * i + k;
                let effort = force.joint[self.cables.rate[at]] + springs[at];
                kit::effort(&mut self.world, self.fingers[i].joints[k], effort)?;
            }
        }
        for &t in &self.tension {
            self.peak = self.peak.max(t);
            self.lowest = self.lowest.min(t);
        }
        Ok(())
    }

    fn drum_pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.drum)
            .unwrap_or(Transform::from_translation(Vec3::NAN))
    }
}

impl Scene for Hand {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.drive()?;
            for (shown, now) in self.shown.iter_mut().zip(&self.tension) {
                *shown += (now - *shown) * DT / FADE;
            }
            self.world.step(DT)?;
            self.time += DT;
            let pose = self.drum_pose();
            let ahead = pose.rotation * Vec3::X;
            let heading = ahead.z.atan2(ahead.x);
            let change = heading - self.heading;
            self.turned += change - TAU * (change / TAU).round();
            self.heading = heading;
            self.drift = self.drift.max(pose.position.x.hypot(pose.position.z));
            self.support += kit::contact_load(&self.world, self.drum).0.y * DT;
            self.fall = self.world.scene.body_velocity(self.drum)?.linear.y;
            if plan(self.time).2 == 1 {
                for f in &self.fingers {
                    let (force, at) = kit::contact_load(&self.world, f.bodies[2]);
                    let out = (at - pose.position).with_y(0.0).normalize_or_zero();
                    self.grip.0 += force.dot(out);
                    self.grip.1 += 1;
                }
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        draw_stand(canvas);
        self.draw_drum(canvas);
        for i in 0..FINGERS {
            self.draw_finger(canvas, i);
        }
        self.draw_cables(canvas);
        let (_, _, phase) = plan(self.time);
        let ended = self.time > LEAD + STROKES as f64 * PHASE.iter().sum::<f64>();
        canvas.text(format!(
            "drum turned      {:6.1} deg",
            self.turned.to_degrees()
        ));
        canvas.text(format!(
            "hand             {}",
            if ended {
                "done"
            } else {
                ["closing", "turning", "letting go", "reaching back"][phase]
            }
        ));
        let now = self.tension.iter().copied().fold(0.0, f64::max);
        canvas.text(format!(
            "highest tension  {now:6.1} N   peak {:5.1} N",
            self.peak
        ));
        canvas.text(format!(
            "drum off centre  {:6.2} mm at worst",
            1e3 * self.drift
        ));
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
        let command = STROKES as f64 * 2.0 * SWEEP * (1.0 + TIP / DRUM_R);
        let weight = DRUM_MASS * (9.81 * self.time + self.fall);
        let grip = self.grip.0 / self.grip.1 as f64;
        vec![
            Check::at_most(
                "drum turn against tips rolling without slip",
                100.0 * (self.turned / command - 1.0).abs(),
                3.0,
                "%",
            ),
            Check::at_most(
                "cable length against the pulley law r * angle",
                1e3 * self.pulley_error,
                0.05,
                "mm",
            ),
            Check::at_most(
                "mean grip force against the commanded tip force",
                100.0 * (grip / GRIP - 1.0).abs(),
                5.0,
                "%",
            ),
            Check::at_most(
                "support impulse against drum weight and momentum",
                100.0 * (self.support / weight - 1.0).abs(),
                1.0,
                "%",
            ),
            Check::at_most("drum off centre", 1e3 * self.drift, 3.0, "mm"),
            Check::at_most(
                "highest cable tension",
                self.peak,
                0.95 * TENSION_LIMIT,
                "N",
            ),
            Check::at_least("lowest cable tension", self.lowest, SLACK, "N"),
        ]
    }
}

impl Hand {
    fn draw_drum(&self, canvas: &mut Canvas) {
        let pose = self.drum_pose();
        let up = pose.rotation * Vec3::Y;
        kit::hub(
            canvas,
            pose.position,
            up,
            DRUM_H,
            DRUM_R,
            kit::PAINT,
            kit::SHELL,
        );
        let top = pose.position + up * DRUM_H;
        kit::hub(
            canvas,
            top,
            up,
            0.0015,
            0.050,
            kit::PAINT,
            palette::GRAPHITE,
        );
        for k in 0..12 {
            let spin = Quat::from_rotation_y(TAU * f64::from(k) / 12.0);
            let tint = if k == 0 {
                palette::CORAL
            } else {
                palette::TEAL
            };
            for s in [-1.0, 1.0] {
                kit::rounded_box(
                    canvas,
                    pose.compose(&Transform::new(
                        spin * Vec3::new(DRUM_R - 0.0025, 0.0, 0.0) + Vec3::Y * s * 0.031,
                        spin,
                    )),
                    Vec3::new(0.0032, 0.007, 0.006),
                    0.002,
                    kit::PAINT,
                    tint,
                );
            }
            let size = if k == 0 { 0.016 } else { 0.006 };
            canvas.cuboid(
                pose.compose(&Transform::new(
                    spin * Vec3::new(0.046 - size, 0.0, 0.0) + Vec3::Y * (DRUM_H + 0.0018),
                    spin,
                )),
                Vec3::new(size, 0.0010, 0.0024),
                tint,
            );
        }
    }

    fn draw_finger(&self, canvas: &mut Canvas, i: usize) {
        let pose = |k: usize| {
            self.world
                .scene
                .body_pose(self.fingers[i].bodies[k])
                .unwrap_or(Transform::IDENTITY)
        };
        let (yoke, near, far) = (pose(0), pose(1), pose(2));
        let radial = yoke.rotation * Vec3::X;
        let side = near.rotation * Vec3::Z;
        let (knuckle, middle) = (yoke.position, far.position);
        let tip = far.transform_point(Vec3::Y * LINKS[1]);
        let hub = knuckle + radial * OUT;
        kit::hub(
            canvas,
            hub,
            radial,
            0.006,
            PULLEY[0],
            kit::METAL,
            kit::ALLOY,
        );
        for s in [-1.0, 1.0] {
            kit::hub(
                canvas,
                hub + radial * 0.008 * s,
                radial,
                0.0015,
                0.024,
                kit::PAINT,
                kit::CARBON,
            );
            let cheek = side * 0.013 * s;
            kit::hub(
                canvas,
                knuckle + cheek,
                side,
                0.004,
                0.024,
                kit::PAINT,
                kit::CARBON,
            );
            kit::hub(
                canvas,
                middle + cheek,
                side,
                0.004,
                0.018,
                kit::PAINT,
                palette::AMBER,
            );
            kit::link(
                canvas,
                knuckle + cheek,
                middle + cheek,
                side,
                (0.010, 0.0045),
                (0.008, 0.0040),
                kit::PAINT,
                kit::SHELL,
            );
        }
        canvas.cylinder(knuckle, hub, 0.007, kit::ALLOY);
        kit::hub(
            canvas,
            knuckle,
            side,
            0.008,
            PULLEY[1],
            kit::METAL,
            kit::ALLOY,
        );
        kit::hub(
            canvas,
            middle,
            side,
            0.008,
            PULLEY[2],
            kit::METAL,
            kit::ALLOY,
        );
        kit::link(
            canvas,
            middle + (tip - middle) * 0.16,
            tip,
            side,
            (0.010, 0.010),
            (0.012, 0.012),
            kit::PAINT,
            kit::SHELL,
        );
        canvas.ball(tip, TIP, palette::CORAL);
    }

    fn draw_cables(&self, canvas: &mut Canvas) {
        for (k, &id) in self.cables.ids.iter().enumerate() {
            let Ok(path) = tendon_kinematics(&self.cables.model, &self.cables.state, id) else {
                continue;
            };
            let load = (self.shown[k] / 25.0).clamp(0.0, 1.0);
            let color = palette::mix(palette::SKY, palette::AMBER, load);
            let first = canvas.triangles.len();
            for line in &path.branches {
                for p in line.windows(2) {
                    let wrapped = path
                        .arcs
                        .iter()
                        .any(|a| a.first.distance(p[0]) < 1e-9 && a.second.distance(p[1]) < 1e-9);
                    if !wrapped {
                        canvas.cylinder(p[0], p[1], 0.0022, color);
                    }
                }
            }
            for arc in &path.arcs {
                let (a, b) = (arc.first - arc.center, arc.second - arc.center);
                let axis = arc.frame.z_axis;
                let turn = axis.dot(a.cross(b)).atan2(a.dot(b));
                let point = |s: f64| arc.center + Quat::from_axis_angle(axis, turn * s) * a * 1.05;
                for n in 0..10 {
                    let (s, e) = (f64::from(n) / 10.0, f64::from(n + 1) / 10.0);
                    canvas.cylinder(point(s), point(e), 0.0022, color);
                }
            }
            for t in &mut canvas.triangles[first..] {
                t.material = kit::GLOW;
            }
        }
    }
}

/// Column, palm plate and the post under the drum.
fn draw_stand(canvas: &mut Canvas) {
    let up = Vec3::Y;
    kit::hub(canvas, up * 0.012, up, 0.012, 0.150, kit::METAL, kit::ALLOY);
    kit::hub(
        canvas,
        up * 0.135,
        up,
        0.120,
        0.060,
        kit::PAINT,
        palette::VIOLET,
    );
    kit::hub(
        canvas,
        up * 0.262,
        up,
        0.016,
        0.085,
        kit::PAINT,
        kit::CARBON,
    );
    kit::hub(
        canvas,
        up * (PALM_Y - 0.052),
        up,
        0.012,
        0.172,
        kit::PAINT,
        kit::SHELL,
    );
    kit::hub(
        canvas,
        up * (PALM_Y - 0.038),
        up,
        0.003,
        0.090,
        kit::PAINT,
        kit::CARBON,
    );
    let seat = DRUM_Y - DRUM_H;
    let foot = PALM_Y - 0.036;
    canvas.cylinder(up * foot, up * (seat - 0.012), 0.020, kit::ALLOY);
    kit::hub(
        canvas,
        up * (seat - 0.006),
        up,
        0.006,
        POST_R,
        kit::METAL,
        kit::ALLOY,
    );
    for i in 0..FINGERS {
        let frame = base(i);
        for s in [-1.0, 1.0] {
            kit::rounded_box(
                canvas,
                frame.compose(&Transform::from_translation(Vec3::new(
                    OUT + 0.014 * s,
                    -0.016,
                    0.0,
                ))),
                Vec3::new(0.0030, 0.026, 0.012),
                0.002,
                kit::METAL,
                kit::ALLOY,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finger_kinematics_invert() {
        for k in 0..80 {
            let (turn, radius, _) = plan(0.19 * f64::from(k));
            let goal = target(2, turn, radius);
            assert!((reach(angles(goal)).1 - goal).length() < 1e-12);
        }
    }

    #[test]
    fn tensions_give_the_wanted_torques() {
        let [r0, r1, r2] = PULLEY;
        let wanted = [-0.12, 0.70, 0.31];
        let [deep, short, left, right] = pull(wanted);
        assert!((r2 * deep - wanted[2]).abs() < 1e-12);
        assert!((r1 * (deep + short) - wanted[1]).abs() < 1e-12);
        assert!((r0 * (right - left) - wanted[0]).abs() < 1e-12);
    }
}
