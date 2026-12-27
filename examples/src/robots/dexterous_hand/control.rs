//! The controller of the hand. It knows its own joint angles, what its skin feels and where a
//! thing roughly stands; it is never told where the thing really is or how it turns.

use super::body::{self, Body, DRIVE_LIMIT, DRIVES, Patch};
use super::skeleton::{Aim, FINGERS, Finger, Pose, THUMB};
use crate::harness::prelude::*;
use crate::robots::kit;
use molla_sim::{eval_body_velocities, eval_fk};
use molla_solvers::analysis::{bias_forces, full_mass_matrix};

const DEG: f64 = std::f64::consts::PI / 180.0;

/// Downward pitch of the palm while it holds something (rad).
const PITCH: f64 = 20.83 * DEG;
/// Middle of the grasp in the palm frame.
const GRASP: Vec3 = Vec3::new(0.11675, -0.07405, -0.00983);
/// Angle of each fingertip about the vertical axis of the thing, from X towards Z.
const AROUND: [f64; FINGERS] = [
    -55.2 * DEG,
    -18.4 * DEG,
    18.4 * DEG,
    55.2 * DEG,
    191.8 * DEG,
];
/// How far fingers and thumb reach back before a turn (rad); one turn of the fingers is twice that.
const BACK: f64 = 17.0 * DEG;
/// Distance of the open fingertips from the axis (m).
const OPEN: f64 = 0.044;
/// Fingers that let go one after another between the two turns.
const ORDER: [usize; 4] = [0, 1, 2, 3];

/// Grip every grasp starts with: summed pressing force of all fingertips (N).
pub const LIGHT: f64 = 6.0;
/// Extra grip over the smallest that holds, once a slip has shown the friction.
const MARGIN: f64 = 1.15;
/// Ease of sideways against pressing force with all fingers on the thing and with one away.
const SHY: f64 = 0.05;
const BOLD: f64 = 0.5;
/// Stiffness and damping: of the wrist per unit of inertia, of a fingertip (N/m, N s/m), and
/// of the hinges (N m/rad, N m s/rad) while a finger follows angles and while its tip leads.
const WRIST: [f64; 2] = [1600.0, 80.0];
const TIP: [f64; 2] = [500.0, 9.0];
const HINGE_FREE: [f64; 2] = [1.6, 0.055];
const HINGE_HELD: [f64; 2] = [0.12, 0.006];
/// Part of the fingertip stiffness that acts along the pressing direction of a hold.
const GIVE: f64 = 0.3;
/// Rate at which the pressing force of a finger is corrected to its share (1/s).
const PRESS: f64 = 8.0;
/// Rate at which a felt slope of the thing is taken out (1/s).
const LEVEL: f64 = 4.0;
/// Time in which the believed axis moves onto the touched points (s).
const FIT: f64 = 0.05;
/// Skin speed that counts as slip (m/s), and how fast the grip grows while it lasts (N/s).
const SLIP: f64 = 0.004;
const TIGHTEN: f64 = 16.0;
/// How fast the grip fades once the thing stands (N/s).
const LOOSEN: f64 = 90.0;
/// Speeds of lifting and of closing a fingertip (m/s), and of turning (rad/s).
const LIFT_SPEED: f64 = 0.085;
const CLOSE_SPEED: f64 = 0.045;
const TURN_SPEED: f64 = 45.0 * DEG;
/// Lifting height (m).
const LIFT: f64 = 0.055;

/// What one patch reports: pressing force, sideways force and the whole force on the skin in
/// the axes of its bone.
#[derive(Clone, Copy, Default)]
pub struct Feel {
    pub press: f64,
    pub shear: f64,
    pub force: Vec3,
}

/// Everything the controller gets: joint angles and rates, patches, slip speed under each tip.
pub struct Senses {
    pub drives: [(f64, f64); DRIVES],
    pub hinges: Vec<Vec<(f64, f64)>>,
    pub patches: Vec<Feel>,
    pub slip: [f64; FINGERS],
}

pub struct Orders {
    pub drives: [f64; DRIVES],
    pub hinges: Vec<Vec<f64>>,
}

/// One thing to handle: where the grip part roughly is, where it should go and how far to turn it.
#[derive(Clone, Copy)]
pub struct Errand {
    pub from: Vec3,
    pub to: Vec3,
    pub turn: f64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Stage {
    Show,
    Over,
    Down,
    Close,
    Squeeze,
    Lift,
    Weigh,
    Turn(usize),
    Regrasp(usize),
    Carry,
    Lower,
    Release,
    Away,
    Rest,
}

/// What a finger is doing with its tip.
#[derive(Clone, Copy, PartialEq)]
enum Task {
    /// Follow joint angles.
    Pose,
    /// Move the tip towards the axis until it feels something.
    Close,
    Hold,
    /// Let go: ease off, swing back, then close again.
    Swing,
    /// Move away from the thing.
    Leave,
}

/// Summed touch under one fingertip, in the palm frame.
#[derive(Clone, Copy, Default)]
pub struct Touch {
    pub press: f64,
    pub shear: f64,
    pub force: Vec3,
    pub at: Vec3,
}

struct Digit {
    task: Task,
    since: f64,
    /// Share of the tip control against the joint control.
    tip_share: f64,
    /// Tip goal about the axis: angle, distance and height, and their start of a swing.
    angle: f64,
    reach: f64,
    height: f64,
    from: [f64; 2],
    goal: Vec3,
    speed: Vec3,
    /// Share of the grip this finger takes.
    weight: f64,
    /// Pressing force added until the skin feels that share (N).
    extra: f64,
    joints: Vec<f64>,
    rates: Vec<f64>,
}

/// Quintic move of the wrist.
struct Move {
    from: [f64; DRIVES],
    to: [f64; DRIVES],
    start: f64,
    time: f64,
}

/// Move of the point the picture looks at; a later one takes over from it without a jump.
struct Glide {
    start: f64,
    time: f64,
    to: Vec3,
}

pub struct Brain {
    fingers: [Finger; FINGERS],
    patches: Vec<Patch>,
    twin: RigidWorld,
    model: Body,
    inertia: [f64; DRIVES],
    errands: Vec<Errand>,
    pub errand: usize,
    pub stage: Stage,
    since: f64,
    pub time: f64,
    digits: Vec<Digit>,
    ready: Vec<Vec<f64>>,
    open: Vec<Vec<f64>>,
    begin: Vec<Vec<f64>>,
    wrist: [f64; DRIVES],
    wrist_speed: [f64; DRIVES],
    wrist_push: [f64; DRIVES],
    plan: Option<Move>,
    /// Wrist height at which the thing stood on the floor.
    floor: f64,
    pub touches: [Touch; FINGERS],
    /// Axis of the thing and its radius as felt, relative to the palm in level axes.
    pub centre: Vec3,
    pub radius: f64,
    /// Axis the fingertips hold and turn about.
    axis: Vec3,
    /// Felt sinking of the thing, and its felt slopes along X and Z.
    lean: [f64; 3],
    /// Measured place of the wrist.
    place: Vec3,
    /// How freely fingers push sideways to share the grip: more while one of them is away.
    sideways: f64,
    turn: f64,
    turn_speed: f64,
    /// Turn of the thing as felt through the skin (rad).
    pub felt: f64,
    /// Wanted summed grip (N).
    pub grip: f64,
    /// Felt load, slow for the fingers and quick for events (N).
    pub load: f64,
    quick: f64,
    pub weight: f64,
    pub slipping: bool,
    /// Friction read off a slip.
    pub friction: Option<f64>,
    pub slips: usize,
    quiet: f64,
    /// Grip over the smallest that holds, after a slip.
    pub margin: f64,
    glides: Vec<Glide>,
    /// Largest torque asked for over the motor limit.
    pub demand: f64,
}

/// Level axes to palm axes while holding.
fn to_palm(v: Vec3) -> Vec3 {
    Quat::from_rotation_z(PITCH) * v
}

fn to_level(v: Vec3) -> Vec3 {
    Quat::from_rotation_z(-PITCH) * v
}

/// Unit vector at angle `a` from X towards Z.
fn around(a: f64) -> Vec3 {
    Vec3::new(a.cos(), 0.0, a.sin())
}

fn ease(value: &mut f64, goal: f64, time: f64, dt: f64) {
    *value += (goal - *value) * (dt / time).min(1.0);
}

fn slew(value: &mut f64, goal: f64, rate: f64, dt: f64) {
    *value += (goal - *value).clamp(-rate * dt, rate * dt);
}

/// Joint angles of the opened hand it shows at the start.
fn opened(fingers: &[Finger; FINGERS]) -> Vec<Vec<f64>> {
    let spread = [-9.0, -2.0, 5.0, 12.0];
    fingers
        .iter()
        .enumerate()
        .map(|(f, finger)| match f {
            THUMB => vec![-25.0, -20.0, -5.0, 5.0, 8.0],
            _ => {
                let mut q = vec![-spread[f], 8.0, 14.0, 8.0];
                if finger.count() == 5 {
                    q.insert(0, 0.0);
                }
                q
            }
        })
        .map(|q| q.into_iter().map(|a| a * DEG).collect())
        .collect()
}

/// Wrist drives that hold the palm facing the viewer above `at`.
fn showing(at: Vec3) -> [f64; DRIVES] {
    [at.x - 0.075, at.z, at.y + 0.20, 80.0 * DEG, 45.0 * DEG]
}

impl Brain {
    pub fn new(errands: Vec<Errand>) -> Result<Self> {
        let (fingers, patches) = body::anatomy();
        let open = opened(&fingers);
        let wrist = showing(errands[0].from);
        let first = between(&marks(&errands));
        let mut twin = RigidWorld::new()?;
        let mut model = body::insert(&mut twin, &fingers, &patches, wrist, &open, false)?;
        model.locate(&twin)?;
        let mut state = twin.scene.state().clone_host()?;
        eval_fk(twin.scene.model(), &mut state)?;
        let mass = full_mass_matrix(twin.scene.model(), &state)?;
        let dofs = twin.scene.model().joint_dof_total;
        let inertia = std::array::from_fn(|k| {
            let v = model.drive_slots[k].v;
            mass[v * dofs + v]
        });
        let centre = to_level(GRASP);
        let ready = fingers
            .iter()
            .enumerate()
            .map(|(f, finger)| {
                let middle: Vec<f64> = finger
                    .hinges
                    .iter()
                    .map(|h| 0.55 * h.range[0] + 0.45 * h.range[1])
                    .collect();
                let there = finger.follow(middle, &aim(centre, AROUND[f], OPEN, 0.0), 60);
                finger.follow(there, &aim(centre, back(f), OPEN, 0.0), 60)
            })
            .collect();
        let digits = open
            .iter()
            .map(|q| Digit {
                task: Task::Pose,
                since: 0.0,
                tip_share: 0.0,
                angle: 0.0,
                reach: OPEN,
                height: 0.0,
                from: [0.0; 2],
                goal: Vec3::ZERO,
                speed: Vec3::ZERO,
                weight: 0.0,
                extra: 0.0,
                joints: q.clone(),
                rates: vec![0.0; q.len()],
            })
            .collect();
        Ok(Self {
            fingers,
            patches,
            twin,
            model,
            inertia,
            errands,
            errand: 0,
            stage: Stage::Show,
            since: 0.0,
            time: 0.0,
            digits,
            ready,
            begin: open.clone(),
            open,
            wrist,
            wrist_speed: [0.0; DRIVES],
            wrist_push: [0.0; DRIVES],
            plan: None,
            floor: 0.0,
            touches: [Touch::default(); FINGERS],
            centre,
            radius: 0.0,
            axis: centre,
            lean: [0.0; 3],
            place: Vec3::new(wrist[0], wrist[2], wrist[1]),
            sideways: SHY,
            turn: 0.0,
            turn_speed: 0.0,
            felt: 0.0,
            grip: 0.0,
            load: 0.0,
            quick: 0.0,
            weight: 0.0,
            slipping: false,
            friction: None,
            slips: 0,
            quiet: 0.0,
            margin: MARGIN,
            glides: vec![Glide {
                start: -1.0,
                time: 1.0,
                to: first,
            }],
            demand: 0.0,
        })
    }

    /// Wrist drives and joint angles to build the hand with.
    pub fn start(&self) -> ([f64; DRIVES], Vec<Vec<f64>>) {
        (self.wrist, self.open.clone())
    }

    pub fn fingers(&self) -> &[Finger; FINGERS] {
        &self.fingers
    }

    pub fn patches(&self) -> &[Patch] {
        &self.patches
    }

    /// Fingers that are pressing on the thing.
    pub fn holding(&self) -> usize {
        self.touches.iter().filter(|t| t.press > 0.1).count()
    }

    /// Where the hand believes the axis of the thing is, in the world.
    pub fn believed(&self) -> Vec3 {
        self.place + self.centre
    }

    /// One tick: feel, decide, and work out every motor torque.
    pub fn think(&mut self, senses: &Senses, dt: f64) -> Result<Orders> {
        let poses: Vec<Pose> = self
            .fingers
            .iter()
            .zip(&senses.hinges)
            .map(|(f, row)| f.pose(&row.iter().map(|r| r.0).collect::<Vec<_>>()))
            .collect();
        self.place = Vec3::new(senses.drives[0].0, senses.drives[2].0, senses.drives[1].0);
        self.feel(senses, &poses, dt);
        self.decide(&poses, dt);
        self.steer(&poses, dt);
        let orders = self.push(senses, &poses, dt)?;
        self.time += dt;
        self.since += dt;
        Ok(orders)
    }

    /// Sum the patches under each fingertip and follow the thing by how the skin moves on it.
    fn feel(&mut self, senses: &Senses, poses: &[Pose], dt: f64) {
        let mut touches = [Touch::default(); FINGERS];
        for (patch, feel) in self.patches.iter().zip(&senses.patches) {
            let Some((f, b)) = patch.bone.filter(|_| feel.press > 0.0) else {
                continue;
            };
            let bone = &poses[f].bones[b];
            let touch = &mut touches[f];
            touch.press += feel.press;
            touch.shear += feel.shear;
            touch.force += bone.rotation * feel.force;
            touch.at += bone.transform_point(patch.skin) * feel.press;
        }
        for t in &mut touches {
            if t.press > 0.0 {
                t.at /= t.press;
            }
        }
        self.touches = touches;
        let up = to_palm(Vec3::Y);
        let load: f64 = touches.iter().map(|t| -t.force.dot(up)).sum();
        ease(&mut self.quick, load, 0.015, dt);
        let time = if self.load < load { 0.10 } else { 0.05 };
        ease(&mut self.load, load, time, dt);

        // Slip: some tip that presses moves over the surface
        let mut felt = Vec::new();
        for (t, &slip) in touches.iter().zip(&senses.slip) {
            if t.press > 0.3 && slip > SLIP {
                felt.push(t.shear / t.press);
            }
        }
        let watching = matches!(self.stage, Stage::Lift | Stage::Weigh | Stage::Carry);
        self.slipping = watching && !felt.is_empty();
        if self.slipping {
            let mean = felt.iter().sum::<f64>() / felt.len() as f64;
            let known = self.friction.get_or_insert(mean);
            ease(known, mean, 0.05, dt);
            if self.quiet > 0.1 {
                self.slips += 1;
            }
        }
        self.quiet = if self.slipping { 0.0 } else { self.quiet + dt };

        // Motion in the plane, sinking and leaning that fit the skin velocity at every touch
        let (mut a, mut up_a) = (vec![0.0; 9], vec![0.0; 9]);
        let (mut b, mut up_b) = (vec![0.0; 3], vec![0.0; 3]);
        let mut count = 0;
        for (f, t) in touches.iter().enumerate() {
            if t.press < 0.15 {
                continue;
            }
            count += 1;
            let r = to_level(t.at) - self.centre;
            let v = to_level(skin_speed(&poses[f], &senses.hinges[f], t.at));
            for (row, value) in [([1.0, 0.0, -r.z], v.x), ([0.0, 1.0, r.x], v.z)] {
                for i in 0..3 {
                    for j in 0..3 {
                        a[3 * i + j] += t.press * row[i] * row[j];
                    }
                    b[i] += t.press * row[i] * value;
                }
            }
            let row = [1.0, r.x, r.z];
            for i in 0..3 {
                for j in 0..3 {
                    up_a[3 * i + j] += t.press * row[i] * row[j];
                }
                up_b[i] += t.press * row[i] * v.y;
            }
        }
        if count < 3 || !self.lifted() {
            return;
        }
        let sink = kit::solve(up_a, up_b);
        for (lean, rate) in self.lean.iter_mut().zip(sink) {
            *lean += rate * dt;
        }
        if self.stage != Stage::Lift {
            let m = kit::solve(a, b);
            self.felt += m[2] * dt;
            self.centre += Vec3::new(m[0], 0.0, m[1]) * dt;
            self.centre += self.misfit() * (dt / FIT).min(1.0);
        }
    }

    /// Whether the thing hangs in the fingers or is on its way up or down.
    fn lifted(&self) -> bool {
        matches!(
            self.stage,
            Stage::Lift
                | Stage::Weigh
                | Stage::Turn(_)
                | Stage::Regrasp(_)
                | Stage::Carry
                | Stage::Lower
        )
    }

    /// Shift of the believed axis that brings every touched point onto the round cap.
    fn misfit(&self) -> Vec3 {
        let (mut a, mut b) = (vec![1e-4, 0.0, 0.0, 1e-4], vec![0.0; 2]);
        for t in self.touches.iter().filter(|t| t.press > 0.1) {
            let r = to_level(t.at) - self.centre;
            let far = r.x.hypot(r.z);
            let n = [r.x / far, r.z / far];
            let w = t.press / (t.press + 0.3);
            for i in 0..2 {
                for j in 0..2 {
                    a[2 * i + j] += w * n[i] * n[j];
                }
                b[i] += w * n[i] * (far - self.radius);
            }
        }
        let m = kit::solve(a, b);
        Vec3::new(m[0], 0.0, m[1]).clamp_length_max(0.01)
    }

    fn enter(&mut self, stage: Stage) {
        self.stage = stage;
        self.since = 0.0;
        self.watch();
    }

    fn task(&mut self, f: usize, task: Task) {
        let d = &mut self.digits[f];
        d.task = task;
        d.since = 0.0;
        d.from = [d.angle, d.reach];
    }

    /// Start a wrist move to `to`.
    fn go(&mut self, to: [f64; DRIVES], time: f64) {
        self.plan = Some(Move {
            from: self.wrist,
            to,
            start: self.time,
            time,
        });
    }

    /// Wrist drives that put the grasp middle at the world point `at`.
    fn over(&self, at: Vec3, centre: Vec3) -> [f64; DRIVES] {
        let p = at - centre;
        [p.x, p.z, p.y, 0.0, PITCH]
    }

    /// Bring the wrist height to `goal` speed.
    fn rise(&mut self, goal: f64, dt: f64) {
        let before = self.wrist_speed[2];
        slew(&mut self.wrist_speed[2], goal, 0.6, dt);
        self.wrist_push[2] = (self.wrist_speed[2] - before) / dt;
        self.wrist[2] += self.wrist_speed[2] * dt;
    }

    /// Step the work list on when the current stage has done its part.
    fn decide(&mut self, poses: &[Pose], dt: f64) {
        let errand = self.errands[self.errand];
        let nominal = to_level(GRASP);
        match self.stage {
            Stage::Show => {
                let t = self.since;
                for (f, d) in self.digits.iter_mut().enumerate() {
                    let wave = (4.6 * t - 0.75 * f as f64).clamp(0.0, std::f64::consts::PI);
                    let curl = wave.sin().powi(2);
                    let rate = if wave > 0.0 && wave < std::f64::consts::PI {
                        4.6 * (2.0 * wave).sin()
                    } else {
                        0.0
                    };
                    let n = d.joints.len();
                    let first = if f == THUMB { 3 } else { n - 3 };
                    for k in first..n {
                        d.joints[k] = self.open[f][k] + 0.55 * curl;
                        d.rates[k] = 0.55 * rate;
                    }
                }
                if t > 1.5 {
                    self.set_out(1.25, errand, nominal);
                }
            }
            Stage::Over => {
                if self.plan.is_none() {
                    let to = self.over(errand.from, nominal);
                    self.floor = to[2];
                    self.go(to, 0.45);
                    self.enter(Stage::Down);
                }
            }
            Stage::Down => {
                if self.plan.is_none() {
                    self.centre = nominal;
                    self.axis = nominal;
                    self.lean = [0.0; 3];
                    self.turn = 0.0;
                    self.felt = 0.0;
                    self.friction = None;
                    self.slips = 0;
                    for f in 0..FINGERS {
                        let d = &mut self.digits[f];
                        let angle = if errand.turn == 0.0 {
                            AROUND[f]
                        } else {
                            back(f)
                        };
                        (d.angle, d.reach, d.height, d.extra) = (angle, OPEN, 0.0, 0.0);
                        self.task(f, Task::Close);
                    }
                    self.enter(Stage::Close);
                }
            }
            Stage::Close => {
                let all = self.digits.iter().all(|d| d.task == Task::Hold);
                if all || self.since > 1.6 {
                    for f in 0..FINGERS {
                        self.grab(f, poses);
                    }
                    self.enter(Stage::Squeeze);
                }
            }
            Stage::Squeeze => {
                let s = kit::blend(self.since / 0.30).0;
                self.grip = LIGHT * s;
                for d in &mut self.digits {
                    d.weight = 1.0;
                }
                if self.since > 0.40 {
                    self.locate();
                    for f in 0..FINGERS {
                        self.grab(f, poses);
                    }
                    self.enter(Stage::Lift);
                }
            }
            Stage::Lift => {
                let left = self.floor + LIFT - self.wrist[2];
                let mut speed = (2.0 * 0.3 * left.max(0.0)).sqrt().min(LIFT_SPEED);
                if self.slipping {
                    speed = speed.min(0.006);
                }
                self.rise(speed, dt);
                if left < 5e-4 && self.quiet > 0.1 {
                    self.enter(Stage::Weigh);
                }
            }
            Stage::Weigh => {
                self.rise(0.0, dt);
                self.weight = self.load;
                let mut enough = self.grip;
                if let Some(friction) = self.friction {
                    enough = (self.margin * self.weight / friction).max(LIGHT);
                    slew(&mut self.grip, enough, 10.0, dt);
                }
                if self.since > 0.25 && self.grip > enough - 0.2 {
                    if errand.turn == 0.0 {
                        self.carry(errand);
                    } else {
                        self.enter(Stage::Turn(0));
                    }
                }
            }
            Stage::Turn(k) => {
                let left = if k == 0 {
                    2.0 * BACK - self.turn
                } else {
                    (errand.turn - self.felt).min(90.0 * DEG - self.turn)
                };
                let goal = (2.0 * 1.2 * left.max(0.0)).sqrt().min(TURN_SPEED);
                slew(&mut self.turn_speed, goal, 4.0, dt);
                self.turn += self.turn_speed * dt;
                if left < 2e-3 {
                    self.turn_speed = 0.0;
                    if k == 0 {
                        self.task(ORDER[0], Task::Swing);
                        self.enter(Stage::Regrasp(0));
                    } else {
                        self.carry(errand);
                    }
                }
            }
            Stage::Regrasp(k) => {
                let f = ORDER[k];
                if self.digits[f].task == Task::Hold && self.digits[f].weight >= 1.0 {
                    if k + 1 < ORDER.len() {
                        self.task(ORDER[k + 1], Task::Swing);
                        self.enter(Stage::Regrasp(k + 1));
                    } else {
                        self.enter(Stage::Turn(1));
                    }
                }
            }
            Stage::Carry => {
                if self.plan.is_none() {
                    self.enter(Stage::Lower);
                }
            }
            Stage::Lower => {
                let left = (self.wrist[2] - self.floor).max(0.0);
                let quick = (2.0 * 0.25 * left).sqrt().clamp(0.018, 0.10);
                self.rise(-quick, dt);
                let there = self.over(errand.to, self.centre);
                for k in 0..2 {
                    slew(&mut self.wrist[k], there[k], 0.03, dt);
                    self.wrist_speed[k] = 0.0;
                    self.wrist_push[k] = 0.0;
                }
                let landed = self.quick < 0.4 * self.weight && self.since > 0.15;
                if landed || self.wrist[2] < self.floor - 0.006 {
                    self.enter(Stage::Release);
                }
            }
            Stage::Release => {
                self.rise(0.0, dt);
                slew(&mut self.grip, 0.0, LOOSEN, dt);
                for f in 0..FINGERS {
                    if self.grip == 0.0 && self.digits[f].task == Task::Hold {
                        self.digits[f].weight = 0.0;
                        self.task(f, Task::Leave);
                    }
                }
                if self.since > 0.50 {
                    self.wrist_speed[2] = 0.0;
                    let mut up = self.wrist;
                    up[2] += 0.095;
                    self.go(up, 0.45);
                    self.enter(Stage::Away);
                }
            }
            Stage::Away => {
                if self.plan.is_none() {
                    if self.errand + 1 < self.errands.len() {
                        self.errand += 1;
                        self.set_out(0.85, self.errands[self.errand], nominal);
                    } else {
                        self.enter(Stage::Rest);
                        self.begin = self.digits.iter().map(|d| d.joints.clone()).collect();
                        for f in 0..FINGERS {
                            self.task(f, Task::Pose);
                        }
                        let mut aside = self.wrist;
                        aside[0] += 0.03;
                        aside[2] -= 0.02;
                        aside[3] = 0.6 * showing(errand.from)[3];
                        self.go(aside, 1.0);
                    }
                }
            }
            Stage::Rest => {}
        }

        // Fingers that follow joint angles to the ready or the open hand
        let (goal, time) = match self.stage {
            Stage::Over => (&self.ready, 0.8),
            Stage::Rest => (&self.open, 0.9),
            _ => return,
        };
        let (s, v, _) = kit::blend(self.since / time);
        for (f, d) in self.digits.iter_mut().enumerate() {
            for k in 0..d.joints.len() {
                let (a, b) = (self.begin[f][k], goal[f][k]);
                d.joints[k] = a + (b - a) * s;
                d.rates[k] = (b - a) * v / time;
            }
        }
    }

    /// Move over the next thing while the fingers get ready.
    fn set_out(&mut self, time: f64, errand: Errand, nominal: Vec3) {
        self.begin = self.digits.iter().map(|d| d.joints.clone()).collect();
        for f in 0..FINGERS {
            self.task(f, Task::Pose);
        }
        self.go(self.over(errand.from + Vec3::Y * 0.05, nominal), time);
        self.enter(Stage::Over);
    }

    /// Bring the felt axis over the mark.
    fn carry(&mut self, errand: Errand) {
        let mut to = self.over(errand.to, self.centre);
        to[2] = self.wrist[2];
        self.go(to, 1.0);
        self.enter(Stage::Carry);
    }

    /// Hold on to the thing where the tip is now.
    fn grab(&mut self, f: usize, poses: &[Pose]) {
        let r = to_level(poses[f].tip) - self.axis;
        let again = matches!(self.stage, Stage::Regrasp(_));
        let d = &mut self.digits[f];
        d.angle = r.z.atan2(r.x) - self.turn;
        d.reach = r.x.hypot(r.z);
        d.extra = 0.0;
        if !again {
            d.height = r.y;
        }
        if d.task != Task::Hold {
            d.reach -= 5e-4;
        }
        d.task = Task::Hold;
        d.since = 0.0;
    }

    /// Fit a circle to the touched skin: where the axis of the thing is, and its radius.
    fn locate(&mut self) {
        let points: Vec<Vec3> = self
            .touches
            .iter()
            .filter(|t| t.press > 0.1)
            .map(|t| to_level(t.at))
            .collect();
        if points.len() < 4 {
            return;
        }
        let (mut a, mut b) = (vec![0.0; 9], vec![0.0; 3]);
        for p in points {
            let q = p - self.centre;
            let row = [q.x, q.z, 1.0];
            let value = q.x * q.x + q.z * q.z;
            for i in 0..3 {
                for j in 0..3 {
                    a[3 * i + j] += row[i] * row[j];
                }
                b[i] += row[i] * value;
            }
        }
        let c = kit::solve(a, b);
        let off = Vec3::new(0.5 * c[0], 0.0, 0.5 * c[1]);
        if off.length() < 0.015 {
            self.radius = (c[2] + off.length_squared()).max(0.0).sqrt();
            self.centre += off;
            self.axis = self.centre;
        }
    }

    /// Goals of the wrist and of every fingertip for this tick.
    fn steer(&mut self, poses: &[Pose], dt: f64) {
        if let Some(plan) = &self.plan {
            let u = (self.time - plan.start) / plan.time;
            let (s, v, a) = kit::blend(u);
            for k in 0..DRIVES {
                let far = plan.to[k] - plan.from[k];
                self.wrist[k] = plan.from[k] + far * s;
                self.wrist_speed[k] = far * v / plan.time;
                self.wrist_push[k] = far * a / (plan.time * plan.time);
            }
            if u >= 1.0 {
                self.plan = None;
            }
        }
        for f in 0..FINGERS {
            let before = self.digits[f].goal;
            let fresh = self.digits[f].tip_share == 0.0;
            let turn = self.turn;
            let d = &mut self.digits[f];
            slew(
                &mut d.tip_share,
                if d.task == Task::Pose { 0.0 } else { 1.0 },
                10.0,
                dt,
            );
            d.since += dt;
            let mut turn_here = turn;
            match d.task {
                Task::Pose => {
                    d.goal = poses[f].tip;
                    d.speed = Vec3::ZERO;
                    continue;
                }
                Task::Close => {
                    turn_here = 0.0;
                    if d.since > 0.08 {
                        d.reach -= CLOSE_SPEED * dt;
                    }
                    if self.touches[f].press > 0.15 {
                        self.grab(f, poses);
                        turn_here = turn;
                    } else if d.reach < 0.022 {
                        d.reach = 0.022;
                    }
                }
                Task::Hold => {
                    slew_weight(d, self.stage, dt);
                    let r = around(d.angle + turn) * d.reach;
                    let low = self.lean[0] + self.lean[1] * r.x + self.lean[2] * r.z;
                    d.height -= (LEVEL * low).clamp(-0.02, 0.02) * dt;
                }
                Task::Swing => {
                    turn_here = 0.0;
                    const EASE: f64 = 0.10;
                    const SWING: f64 = 0.30;
                    if d.weight > 0.0 {
                        d.weight = (d.weight - dt / EASE).max(0.0);
                        if d.weight == 0.0 {
                            d.since = 0.0;
                        }
                        d.angle = d.from[0];
                        turn_here = turn;
                    } else {
                        let u = d.since / SWING;
                        let start = d.from[0] + turn;
                        let clear = kit::blend(3.0 * u).0 * kit::blend(3.0 * (1.0 - u)).0;
                        d.angle = start - 2.0 * BACK * kit::blend((u - 0.12) / 0.76).0;
                        d.reach = d.from[1] + 0.0025 * kit::blend(3.0 * u).0 + 0.010 * clear;
                        if u >= 1.0 {
                            d.task = Task::Close;
                        }
                    }
                }
                Task::Leave => {
                    d.reach = d.from[1] + (OPEN - d.from[1]) * kit::blend(d.since / 0.30).0;
                }
            }
            let d = &mut self.digits[f];
            let level = self.axis + around(d.angle + turn_here) * d.reach + Vec3::Y * d.height;
            d.goal = to_palm(level);
            d.speed = if fresh || d.since < 1.5 * dt {
                Vec3::ZERO
            } else {
                ((d.goal - before) / dt).clamp_length_max(0.4)
            };
        }
    }

    /// Pressing and sideways force of each finger that hold the thing in balance, for a summed
    /// press of one.
    fn shares(&self, way: &[f64; FINGERS]) -> [[f64; 2]; FINGERS] {
        let weight: [f64; FINGERS] = std::array::from_fn(|f| match self.digits[f].task {
            Task::Hold | Task::Swing => self.digits[f].weight.clamp(1e-6, 1.0),
            _ => 1e-6,
        });
        let rows = |f: usize| {
            let (s, c) = way[f].sin_cos();
            [[-c, -s, 0.0], [-s, c, 1.0]]
        };
        let side = self.sideways;
        let (mut a, mut b) = (vec![0.0; 9], vec![0.0; 3]);
        for f in 0..FINGERS {
            let [n, t] = rows(f);
            for i in 0..3 {
                b[i] -= weight[f] * n[i];
                for j in 0..3 {
                    a[3 * i + j] += weight[f] * (n[i] * n[j] + side * t[i] * t[j]);
                }
            }
        }
        for i in 0..3 {
            a[4 * i] += 1e-9;
        }
        let m = kit::solve(a, b);
        let mut out: [[f64; 2]; FINGERS] = std::array::from_fn(|f| {
            let [n, t] = rows(f);
            let dot = |r: [f64; 3]| (0..3).map(|i| r[i] * m[i]).sum::<f64>();
            [
                (weight[f] * (1.0 + dot(n))).max(0.0),
                weight[f] * side * dot(t),
            ]
        });
        let sum: f64 = out.iter().map(|s| s[0]).sum();
        for s in &mut out {
            *s = s.map(|v| v / sum.max(1e-6));
        }
        out
    }

    /// Torques: gravity and motion from the hand's own model, a spring at each fingertip, the
    /// grip, and a soft pull towards a comfortable posture.
    fn push(&mut self, senses: &Senses, poses: &[Pose], dt: f64) -> Result<Orders> {
        let bias = self.bias(senses)?;
        let held = self
            .digits
            .iter()
            .any(|d| d.task == Task::Hold && d.weight > 0.0);
        if self.slipping {
            self.grip += TIGHTEN * dt;
        }
        let grip = if held { self.grip } else { 0.0 };
        // Direction of each fingertip about the thing: felt where it presses, planned elsewhere
        let ways: [f64; FINGERS] = std::array::from_fn(|f| {
            let (d, t) = (&self.digits[f], &self.touches[f]);
            let r = to_level(t.at) - self.centre;
            if d.task == Task::Hold && t.press > 0.1 {
                r.z.atan2(r.x)
            } else {
                d.angle + self.turn
            }
        });
        let goal = if matches!(self.stage, Stage::Regrasp(_)) {
            BOLD
        } else {
            SHY
        };
        slew(&mut self.sideways, goal, 5.0, dt);
        let shares = self.shares(&ways);
        let load = if self.lifted() {
            self.load.max(0.0)
        } else {
            0.0
        };

        let mut drives = [0.0; DRIVES];
        // The felt load bears on the lift, and through its lever on the two hinges of the wrist
        let lever = self.centre.cross(Vec3::Y * load);
        let roll = Quat::from_axis_angle(body::forearm(), senses.drives[3].0);
        let bearing = [
            0.0,
            0.0,
            load,
            lever.dot(body::forearm()),
            lever.dot(roll * Vec3::NEG_Z),
        ];
        for k in 0..DRIVES {
            let (q, v) = senses.drives[k];
            let accel = self.wrist_push[k]
                + WRIST[0] * (self.wrist[k] - q)
                + WRIST[1] * (self.wrist_speed[k] - v);
            let force = bias[self.model.drive_slots[k].v] + self.inertia[k] * accel + bearing[k];
            drives[k] = self.limit(force, DRIVE_LIMIT[k]);
        }

        let [stiff, damp] = TIP;
        let mut hinges = Vec::new();
        for f in 0..FINGERS {
            let pose = &poses[f];
            let touch = self.touches[f];
            let way = ways[f];
            let [press, side] = shares[f];
            let d = &mut self.digits[f];
            let mut off = d.goal - pose.tip;
            if d.task == Task::Hold && d.weight > 0.0 {
                let out = to_palm(around(way));
                off -= out * (out.dot(off) * (1.0 - GIVE));
                let step = PRESS * (press * grip - touch.press) - 0.5 * d.extra;
                let room = 0.5 * press * grip + 0.3;
                d.extra = (d.extra + step * dt).clamp(-room, room);
            } else {
                d.extra = 0.0;
            }
            let spring =
                off * stiff + (d.speed - skin_speed(pose, &senses.hinges[f], pose.tip)) * damp;
            let hold = to_palm(
                around(way) * (-press * grip - d.extra)
                    + around(way + 0.5 * std::f64::consts::PI) * (side * grip)
                    + Vec3::Y * (press * load),
            );
            let hold = if d.task == Task::Hold || d.task == Task::Swing {
                hold
            } else {
                Vec3::ZERO
            };
            let at = if touch.press > 0.02 {
                touch.at
            } else {
                pose.tip
            };
            let share = d.tip_share;
            if d.task != Task::Pose {
                let face = to_palm(-around(way_of(d, self.turn)));
                let aim = Aim {
                    tip: d.goal,
                    face,
                    point: to_palm(Vec3::NEG_Y),
                };
                let next = self.fingers[f].follow(d.joints.clone(), &aim, 1);
                let d = &mut self.digits[f];
                for (k, q) in next.into_iter().enumerate() {
                    d.rates[k] = 0.0;
                    slew(&mut d.joints[k], q, 6.0, dt);
                }
            }
            let d = &self.digits[f];
            let [kq, dq]: [f64; 2] =
                std::array::from_fn(|i| HINGE_FREE[i] * (1.0 - share) + HINGE_HELD[i] * share);
            let mut row = Vec::new();
            for k in 0..self.fingers[f].count() {
                let (q, v) = senses.hinges[f][k];
                let (axis, from) = (pose.axes[k], pose.bones[k].position);
                let mut torque = bias[self.model.hinge_slots[f][k].v];
                torque += axis.dot((pose.tip - from).cross(spring)) * share;
                torque += axis.dot((at - from).cross(hold));
                torque += kq * (d.joints[k] - q) + dq * (d.rates[k] - v);
                row.push((torque, self.fingers[f].hinges[k].torque));
            }
            hinges.push(
                row.into_iter()
                    .map(|(torque, limit)| self.limit(torque, limit))
                    .collect(),
            );
        }
        Ok(Orders { drives, hinges })
    }

    fn limit(&mut self, value: f64, limit: f64) -> f64 {
        self.demand = self.demand.max(value.abs() / limit);
        value.clamp(-limit, limit)
    }

    /// Joint forces that carry the hand's own weight and motion.
    fn bias(&mut self, senses: &Senses) -> Result<Vec<f64>> {
        {
            let (drives, angles) = &self.model.start;
            let state = self.twin.scene.state_mut();
            let slots = self
                .model
                .drive_slots
                .iter()
                .zip(&senses.drives)
                .zip(drives);
            for ((slot, &(q, v)), &from) in slots {
                state.joint_q.host_mut()?[slot.q] = q - from;
                state.joint_qd.host_mut()?[slot.v] = v;
            }
            for (f, row) in self.model.hinge_slots.iter().enumerate() {
                for (k, slot) in row.iter().enumerate() {
                    let (q, v) = senses.hinges[f][k];
                    state.joint_q.host_mut()?[slot.q] = q - angles[f][k];
                    state.joint_qd.host_mut()?[slot.v] = v;
                }
            }
        }
        let mut state = self.twin.scene.state().clone_host()?;
        let model = self.twin.scene.model();
        eval_fk(model, &mut state)?;
        eval_body_velocities(model, &mut state)?;
        Ok(bias_forces(model, &state)?)
    }

    /// World point the picture should stay on.
    pub fn focus(&self) -> Vec3 {
        self.glides.iter().fold(Vec3::ZERO, |at, glide| {
            at.lerp(
                glide.to,
                kit::blend((self.time - glide.start) / glide.time).0,
            )
        })
    }

    /// Send the view on: to the next thing and its mark on letting go, back to all marks on
    /// carrying.
    fn watch(&mut self) {
        let (to, time) = match (self.stage, self.errands.get(self.errand + 1)) {
            (Stage::Release, Some(next)) => (between(&[next.from, next.to]), 1.5),
            (Stage::Carry, _) => (between(&marks(&self.errands)), 1.6),
            _ => return,
        };
        self.glides.push(Glide {
            start: self.time,
            time,
            to,
        });
    }
}

/// Where the things belong.
fn marks(errands: &[Errand]) -> Vec<Vec3> {
    errands.iter().map(|errand| errand.to).collect()
}

/// Point to look at so that `places` stand a little right of the middle, above the value panel.
fn between(places: &[Vec3]) -> Vec3 {
    let sum: f64 = places.iter().map(|p| p.x).sum();
    Vec3::new(sum / places.len() as f64 - 0.020, 0.165, 0.0)
}

/// Angle of a finger before a turn: reached back, the thumb twice as far as the fingers.
fn back(f: usize) -> f64 {
    AROUND[f] - if f == THUMB { 2.0 * BACK } else { BACK }
}

/// Direction from the axis to the tip goal; a swinging finger has its turn in its own angle.
fn way_of(d: &Digit, turn: f64) -> f64 {
    match d.task {
        Task::Swing if d.weight == 0.0 => d.angle,
        Task::Close => d.angle,
        _ => d.angle + turn,
    }
}

/// A finger that has taken hold again takes its share of the grip back.
fn slew_weight(d: &mut Digit, stage: Stage, dt: f64) {
    if matches!(stage, Stage::Regrasp(_)) {
        d.weight = (d.weight + dt / 0.12).min(1.0);
    }
}

/// Tip aim at `angle` about `centre` (level axes), `reach` from the axis.
fn aim(centre: Vec3, angle: f64, reach: f64, height: f64) -> Aim {
    let out = around(angle);
    Aim {
        tip: to_palm(centre + out * reach + Vec3::Y * height),
        face: to_palm(-out),
        point: to_palm(Vec3::NEG_Y),
    }
}

/// Velocity of the point `at` moving with the last bone, in the palm frame.
fn skin_speed(pose: &Pose, joints: &[(f64, f64)], at: Vec3) -> Vec3 {
    pose.axes
        .iter()
        .zip(&pose.bones)
        .zip(joints)
        .map(|((axis, bone), &(_, rate))| axis.cross(at - bone.position) * rate)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::follow::Follow;

    fn brain() -> Brain {
        let errand = Errand {
            from: Vec3::Y * 0.075,
            to: Vec3::new(0.14, 0.075, 0.0),
            turn: 1.0,
        };
        let mut brain = Brain::new(vec![errand]).unwrap();
        for d in &mut brain.digits {
            (d.task, d.weight) = (Task::Hold, 1.0);
        }
        brain
    }

    /// Stages at the times of the scene; the camera stands 0.66 m away.
    #[test]
    fn the_view_follows_the_work_without_a_jolt() {
        let errand = |from: f64, to: f64| Errand {
            from: Vec3::new(from, 0.075, 0.0),
            to: Vec3::new(to, 0.075, 0.0),
            turn: 0.0,
        };
        let mut brain = Brain::new(vec![errand(0.0, 0.14), errand(-0.15, 0.0)]).unwrap();
        let work = [
            (1.5, 0, Stage::Over),
            (3.95, 0, Stage::Lift),
            (9.7, 0, Stage::Carry),
            (11.45, 0, Stage::Release),
            (12.4, 1, Stage::Over),
            (14.5, 1, Stage::Lift),
            (16.2, 1, Stage::Carry),
            (17.85, 1, Stage::Release),
        ];
        let dt = 1.0 / 30.0;
        let mut follow = Follow::default();
        let mut seen = Vec::new();
        for frame in 0..630 {
            let now = f64::from(frame) * dt;
            brain.time = now;
            for (start, errand, stage) in work {
                if start > now - dt && start <= now {
                    brain.errand = errand;
                    brain.enter(stage);
                }
            }
            seen.push(follow.step(0, brain.focus(), 0.5, dt));
        }
        for (i, p) in seen.windows(4).enumerate() {
            let change = p[3] - p[2] * 3.0 + p[1] * 3.0 - p[0];
            let jolt = change.length() / (dt * dt * 0.66);
            assert!(jolt < 0.25, "jolt {jolt} at frame {i}");
        }
        for (frame, x) in [(0, 0.05), (330, 0.05), (480, -0.095), (629, 0.05)] {
            let at = seen[frame];
            assert!(
                at.distance(Vec3::new(x, 0.165, 0.0)) < 5e-3,
                "{frame}: {at}"
            );
        }
    }

    #[test]
    fn grip_shares_balance_with_all_fingers_and_with_one_away() {
        let mut brain = brain();
        for away in [None, Some(0), Some(1), Some(2), Some(3)] {
            brain.sideways = if away.is_some() { BOLD } else { SHY };
            for (f, d) in brain.digits.iter_mut().enumerate() {
                d.weight = if away == Some(f) { 0.0 } else { 1.0 };
            }
            let ways: [f64; FINGERS] = std::array::from_fn(|f| {
                let turn = if f == THUMB || away.is_some_and(|a| f < a) {
                    0.0
                } else {
                    BACK
                };
                AROUND[f] + turn
            });
            let shares = brain.shares(&ways);
            let mut sum = Vec3::ZERO;
            for ([press, side], way) in shares.into_iter().zip(ways) {
                let (out, across) = (around(way), around(way + 0.5 * std::f64::consts::PI));
                sum += across * side - out * press + Vec3::Y * side;
            }
            assert!(sum.length() < 1e-4, "{away:?}: {sum}");
            for (f, [press, _]) in shares.into_iter().enumerate() {
                let idle = away == Some(f);
                assert!(
                    if idle { press < 1e-4 } else { press > 0.05 },
                    "{away:?} {f}"
                );
            }
        }
    }

    #[test]
    fn touches_on_a_circle_pull_the_believed_axis_onto_its_middle() {
        let mut brain = brain();
        let truth = brain.centre + Vec3::new(0.003, 0.0, -0.002);
        brain.radius = 0.027;
        for (t, way) in brain.touches.iter_mut().zip(AROUND) {
            t.press = 1.0;
            t.at = to_palm(truth + around(way) * 0.027);
        }
        for _ in 0..8 {
            brain.centre += brain.misfit();
        }
        assert!(brain.centre.distance(truth) < 1e-6);
    }

    /// Pull of the posture spring at a 60 mm lever, against the friction of one tip at the
    /// lightest grip on the slippery weight.
    #[test]
    fn the_posture_never_drags_a_tip_off_its_place() {
        let spring = HINGE_HELD[0] / 0.06f64.powi(2);
        let friction = 0.30 * LIGHT / FINGERS as f64;
        let brain = brain();
        let centre = to_level(GRASP);
        for (f, finger) in brain.fingers.iter().enumerate() {
            let mut q = brain.ready[f].clone();
            for step in 0..=8 {
                let way = back(f) + 2.0 * BACK * f64::from(step) / 8.0;
                let goal = aim(centre, way, 0.0355, 0.0);
                q = finger.follow(q, &goal, 20);
                let miss = finger.pose(&q).tip.distance(goal.tip);
                assert!(
                    spring * miss < friction,
                    "finger {f} at step {step}: {miss}"
                );
            }
        }
    }
}
