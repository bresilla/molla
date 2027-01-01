use super::gears::{
    self, Fall, GRAVITY, Rope, Shaft, band, drive, ease, effort, prism, spokes, teeth,
};
use super::pendulum::elliptic_k;
use crate::harness::prelude::*;
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "pendulum_clock",
    about: "Two equal pendulums start together. A toothed wheel gives the left one back what friction takes.",
    look_for: "at every swing the anchor lets one tooth go, and the tooth pushes the pendulum as it slides off; the right pendulum has the same friction but no wheel, so its swing dies away.",
    view: View::Orbit {
        start: camera([0.02, 0.72, 0.0], 2.2, -0.12, 0.08),
        rate: 0.008,
    },
    seconds: 30.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Teeth of the escape wheel, its radius (m) and the depth of a tooth (m).
pub const TEETH: usize = 15;
pub const WHEEL: f64 = 0.2;
pub const DEPTH: f64 = 0.055;
/// Angles of the front and the back of a tooth behind its tip, at the foot (rad).
const LEAN: [f64; 2] = [6.0 * PI / 180.0, 9.5 * PI / 180.0];
/// Teeth between the two pallets, and the thickness of a pallet (m).
const SPAN: f64 = 3.5;
const PALLET: f64 = 0.036;
/// Turn of the anchor while a tooth pushes it, and how deep a tooth is locked (rad).
pub const LIFT: f64 = 4.0 * PI / 180.0;
const LOCK: f64 = 0.5 * PI / 180.0;
/// Turn of the anchor for which the locking faces reach (rad), and their facets.
pub const REST: f64 = 20.0 * PI / 180.0;
const FACETS: usize = 10;
pub const HALF: f64 = 0.012;
/// Steel ball at the end of a light rod: its radius (m), mass (kg) and distance (m).
pub const BALL: f64 = 0.07;
pub const MASS: f64 = 11.3;
pub const LENGTH: f64 = 0.6;
/// Friction of each pendulum (N m s/rad), and the swing it starts with (rad). There the pushes
/// and friction balance in a model of two rigid bodies with a hard contact, within `SPREAD`
/// for teeth that keep none to 0.73 of their speed.
pub const FRICTION: f64 = 0.15;
pub const START: f64 = 11.0 * PI / 180.0;
const SPREAD: f64 = 0.018;
/// Escape wheel (kg m^2), the drum its rope winds on (m) and the weight that drives it (kg).
pub const WHEEL_INERTIA: f64 = 0.003;
const DRUM: f64 = 0.02;
const WEIGHT: f64 = 1.53;
const LOAD: Rope = Rope {
    mass: WEIGHT,
    half: Vec3::new(0.025, 0.05, 0.025),
    drum: DRUM,
};
/// Height of the escape wheel's axis (m), and the places of the free pendulum and the pulley.
const HEIGHT: f64 = 0.86;
const FREE: f64 = 0.52;
const PULLEY: [f64; 2] = [-0.42, 0.03];
const HANG: f64 = 0.66;
/// Layers of the pendulum rods and of the rope (m).
const ROD: f64 = 0.07;
const ROPE: f64 = -0.06;
/// Point the close-up of the escapement looks at and its distance (m), and when the camera
/// pulls back from it (s).
const CLOSE: Vec3 = Vec3::new(-0.12, 0.97, 0.0);
const NEAR: f64 = 0.95;
const BACK: [f64; 2] = [9.0, 16.0];
/// When measuring starts (s).
const FROM: f64 = 4.0;
const SUBSTEPS: usize = 16;

/// A Graham deadbeat escapement: the locking faces are arcs about the anchor's axis, so a
/// waiting tooth neither pushes nor brakes the pendulum.
pub struct Escapement;

impl Escapement {
    /// Half the angle at the wheel between the two pallets.
    const fn reach() -> f64 {
        PI * SPAN / TEETH as f64
    }

    /// Distance of the anchor's axis from the wheel's: a tooth's path meets the middle of a
    /// pallet at a right angle.
    pub fn apart() -> f64 {
        WHEEL / Self::reach().cos()
    }

    /// Radii of the inner and outer pallet face about the anchor's axis.
    pub fn faces() -> [f64; 2] {
        let arm = WHEEL * Self::reach().tan();
        [arm - 0.5 * PALLET, arm + 0.5 * PALLET]
    }

    /// Angle at the wheel where a tooth tip crosses the radius `r` about the anchor's axis, on
    /// the entry side (-1) or the exit side (1).
    pub fn tip(r: f64, side: f64) -> f64 {
        let apart = Self::apart();
        let cos = (apart * apart + WHEEL * WHEEL - r * r) / (2.0 * apart * WHEEL);
        0.5 * PI - side * cos.acos()
    }

    /// Direction of a tooth tip at the wheel angle `t` seen from the anchor's axis.
    pub fn seen(t: f64) -> f64 {
        (WHEEL * t.sin() - Self::apart()).atan2(WHEEL * t.cos())
    }

    /// Swing at which a tooth leaves the locking face and starts to push (rad).
    pub fn unlock() -> f64 {
        0.5 * LIFT - LOCK
    }

    /// Convex prisms of the two pallets about the anchor's axis.
    pub fn pallets() -> Vec<Vec<Vec3>> {
        let [inner, outer] = Self::faces();
        let at = |r: f64, a: f64| Vec3::new(r * a.cos(), r * a.sin(), 0.0);
        let mut parts = Vec::new();
        // Each pallet starts pushing on `first` and releases the tooth on `last`; `way` leads
        // from the pushing face up along the locking face.
        for (first, last, side, way) in [(outer, inner, -1.0, -1.0), (inner, outer, 1.0, 1.0)] {
            let push = Self::seen(Self::tip(first, side)) + way * Self::unlock();
            let release = Self::seen(Self::tip(last, side)) + way * (Self::unlock() - LIFT);
            let step = way * REST / FACETS as f64;
            for i in 0..FACETS {
                let (a, b) = (push + step * i as f64, push + step * (i + 1) as f64);
                parts.push(slab(&[
                    at(inner, a),
                    at(outer, a),
                    at(outer, b),
                    at(inner, b),
                ]));
            }
            let corners = [at(first, push), at(last, release), at(last, push)];
            parts.push(slab(&corners));
        }
        parts
    }

    /// Convex prisms of the teeth about the wheel's axis, tooth 0 with its tip on the entry
    /// pallet's locking face. The wheel turns clockwise, tips first.
    pub fn wheel() -> Vec<Vec<Vec3>> {
        let entry = Self::tip(Self::faces()[1], -1.0);
        let at = |r: f64, a: f64| Vec3::new(r * a.cos(), r * a.sin(), 0.0);
        (0..TEETH)
            .map(|k| {
                let a = entry + TAU * k as f64 / TEETH as f64;
                let foot = WHEEL - DEPTH;
                slab(&[
                    at(WHEEL, a),
                    at(WHEEL, a + 0.02),
                    at(foot, a + LEAN[1]),
                    at(foot, a + LEAN[0]),
                ])
            })
            .collect()
    }
}

/// Prism over a flat outline.
fn slab(outline: &[Vec3]) -> Vec<Vec3> {
    [-HALF, HALF]
        .iter()
        .flat_map(|&z| outline.iter().map(move |p| p.with_z(z)))
        .collect()
}

/// Inertia of a pendulum about its axis.
fn inertia() -> f64 {
    MASS * (LENGTH * LENGTH + 0.4 * BALL * BALL)
}

fn stiffness() -> f64 {
    MASS * GRAVITY * LENGTH
}

/// Rate of small swings (rad/s).
fn rate() -> f64 {
    (stiffness() / inertia()).sqrt()
}

/// Period of a swing to `amplitude` on both sides without a wheel.
fn period(amplitude: f64) -> f64 {
    4.0 / rate() * elliptic_k((0.5 * amplitude).sin())
}

/// Energy a pendulum stores at the angle `at` and the rate `turning`.
fn stored(at: f64, turning: f64) -> f64 {
    0.5 * inertia() * turning * turning + stiffness() * (1.0 - at.cos())
}

/// Largest share by which pushes with the energy `given` a swing can shift the period. A push
/// `dE` at the phase `psi` moves the phase by `dE tan(psi) / (2 E)`, and every push lies within the
/// lift.
fn shift(amplitude: f64, given: f64) -> f64 {
    let farthest = LIFT - Escapement::unlock();
    let phase = (farthest / amplitude).asin();
    phase.tan() * given / (2.0 * stored(amplitude, 0.0)) / PI
}

/// One pendulum followed from swing to swing.
struct Swing {
    shaft: Shaft,
    joint: JointHandle,
    rate: f64,
    /// Work of the wheel on it and of its friction (J).
    given: f64,
    lost: f64,
    /// Largest angle since the last pass to the right, and time, energies and amplitude at
    /// each pass.
    largest: f64,
    passes: Vec<Pass>,
}

#[derive(Clone, Copy)]
struct Pass {
    time: f64,
    given: f64,
    lost: f64,
    stored: f64,
    amplitude: f64,
}

/// Means over the full swings to both sides between two passes.
struct Mean {
    period: f64,
    /// Energy given, lost, and lost with the change of the stored energy, per half period.
    given: f64,
    lost: f64,
    needed: f64,
    amplitude: f64,
    turns: usize,
}

impl Swing {
    fn angle(&self) -> f64 {
        START + self.shaft.angle
    }

    fn follow(&mut self, world: &RigidWorld, torque: f64, time: f64, h: f64) -> Result<()> {
        let before = (self.angle(), self.rate);
        let turned = self.shaft.follow(world)?;
        self.rate = self.shaft.rate(world);
        self.given += torque * turned;
        self.lost -= effort(world, self.joint)? * turned;
        self.largest = self.largest.max(self.angle().abs());
        if before.0 < 0.0 && self.angle() >= 0.0 {
            let part = -before.0 / (self.angle() - before.0);
            self.passes.push(Pass {
                time: time - h * (1.0 - part),
                given: self.given,
                lost: self.lost,
                stored: stored(self.angle(), self.rate),
                amplitude: self.largest,
            });
            self.largest = 0.0;
        }
        Ok(())
    }

    /// Means over the passes after `from`, at most the last `count` periods.
    fn mean(&self, from: f64, count: usize) -> Option<Mean> {
        let skip = self.passes.partition_point(|p| p.time < from);
        let used = &self.passes[skip.max(self.passes.len().saturating_sub(count + 1))..];
        let (a, b) = (used.first()?, used.last()?);
        let turns = used.len() - 1;
        if turns == 0 {
            return None;
        }
        let halves = 2.0 * turns as f64;
        let amplitudes = used[1..].iter().map(|p| p.amplitude);
        Some(Mean {
            period: (b.time - a.time) / turns as f64,
            given: (b.given - a.given) / halves,
            lost: (b.lost - a.lost) / halves,
            needed: (b.lost - a.lost + b.stored - a.stored) / halves,
            amplitude: amplitudes.sum::<f64>() / turns as f64,
            turns,
        })
    }
}

struct PendulumClock {
    world: RigidWorld,
    clock: Swing,
    free: Swing,
    wheel: Shaft,
    fall: Fall,
    weight: BodyHandle,
    parts: [Vec<Vec<Vec3>>; 2],
    time: f64,
    /// Turn of the wheel at each pass of the clock's pendulum.
    turns: Vec<f64>,
}

fn pivot(x: f64) -> Vec3 {
    Vec3::new(x, HEIGHT + Escapement::apart(), 0.0)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let mut hang = |x: f64| -> Result<(BodyHandle, JointHandle)> {
        let turn = Quat::from_rotation_z(START);
        let body = rigid::body(
            &mut world,
            Transform::new(pivot(x) - turn * Vec3::Y * LENGTH, turn),
            MASS,
            rigid::ball_inertia(MASS, BALL),
        )?;
        let joint = rigid::joint(
            &mut world,
            None,
            body,
            JointType::Revolute,
            pivot(x),
            Vec3::Z,
        )?;
        drive(&mut world, joint, 0.0, [FRICTION, f64::INFINITY])?;
        Ok((body, joint))
    };
    let (anchor, clock) = hang(0.0)?;
    let (bob, free) = hang(FREE)?;
    let pallets = Escapement::pallets();
    let lifted: Vec<Vec<Vec3>> = pallets
        .iter()
        .map(|part| part.iter().map(|&p| p + Vec3::Y * LENGTH).collect())
        .collect();
    teeth(&mut world, anchor, &lifted, 1)?;
    let axis = Vec3::Y * HEIGHT;
    let wheel = rigid::body(
        &mut world,
        Transform::from_translation(axis),
        0.2,
        Vec3::new(0.5, 0.5, 1.0) * WHEEL_INERTIA + LOAD.inertia(),
    )?;
    let cogs = Escapement::wheel();
    teeth(&mut world, wheel, &cogs, 1)?;
    let turn = rigid::joint(
        &mut world,
        None,
        wheel,
        JointType::Revolute,
        axis,
        Vec3::NEG_Z,
    )?;
    let at = Vec3::new(PULLEY[0] - PULLEY[1], HANG, ROPE);
    let weight = LOAD.hang(&mut world, (wheel, turn), Vec3::NEG_Z, at, Vec3::NEG_Y)?;
    let swing = |body: BodyHandle, joint: JointHandle| -> Result<Swing> {
        Ok(Swing {
            shaft: Shaft::new(&world, body, Vec3::Z)?,
            joint,
            rate: 0.0,
            given: 0.0,
            lost: 0.0,
            largest: 0.0,
            passes: Vec::new(),
        })
    };
    let (clock, free) = (swing(anchor, clock)?, swing(bob, free)?);
    let wheel = Shaft::new(&world, wheel, Vec3::NEG_Z)?;
    Ok(Box::new(PendulumClock {
        world,
        clock,
        free,
        wheel,
        fall: Fall::default(),
        weight,
        parts: [pallets, cogs],
        time: 0.0,
        turns: Vec::new(),
    }))
}

impl Scene for PendulumClock {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            self.time += h;
            let anchor = self.clock.shaft.body;
            let twist = gears::contact_twist(&self.world, anchor, pivot(0.0), Vec3::Z);
            let known = self.clock.passes.len();
            self.clock.follow(&self.world, twist / h, self.time, h)?;
            self.free.follow(&self.world, 0.0, self.time, h)?;
            self.wheel.follow(&self.world)?;
            self.fall.follow(DRUM * self.wheel.rate(&self.world), h);
            if self.clock.passes.len() > known {
                self.turns.push(self.wheel.angle);
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let mut view = SPEC.view.at(self.time);
        let wide = ease(self.time, BACK);
        view.target = CLOSE + (view.target - CLOSE) * wide;
        view.distance = NEAR * (view.distance / NEAR).powf(wide);
        canvas.camera = Some(view);
        let pose = |body: BodyHandle| {
            let pose = self.world.scene.body_pose(body);
            pose.unwrap_or(Transform::IDENTITY)
        };
        draw_pendulum(canvas, pose(self.clock.shaft.body), palette::CORAL);
        draw_pendulum(canvas, pose(self.free.shaft.body), palette::VIOLET);
        self.draw_anchor(canvas, pose(self.clock.shaft.body));
        self.draw_wheel(canvas, pose(self.wheel.body), pose(self.weight));
        draw_stand(canvas);
        let degrees = |s: &Swing| {
            let seen = s.passes.last().map_or(START, |p| p.amplitude);
            seen * 360.0 / TAU
        };
        canvas.text(format!(
            "with the wheel    {:4.1} deg",
            degrees(&self.clock)
        ));
        canvas.text(format!("without           {:4.1} deg", degrees(&self.free)));
        let last = self.clock.mean(0.0, 1);
        let milli = |v: fn(&Mean) -> f64| last.as_ref().map_or(0.0, |m| 1000.0 * v(m));
        canvas.text(format!("friction takes    {:4.1} mJ", milli(|m| m.lost)));
        canvas.text(format!("the wheel gives   {:4.1} mJ", milli(|m| m.given)));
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
        let (Some(clock), Some(free)) = (
            self.clock.mean(FROM, usize::MAX - 1),
            self.free.mean(FROM, usize::MAX - 1),
        ) else {
            return vec![Check::at_least("full swings", 0.0, 1.0, "")];
        };
        // Forces and rates are read once a world step, in which a rate moves by this share.
        let read = SPEC_STEP * rate();
        let dying = (-0.5 * FRICTION / inertia() * free.period).exp();
        let first = self.free.passes.partition_point(|p| p.time < FROM);
        let seen = &self.free.passes[first..];
        let kept = seen.last().map_or(0.0, |p| p.amplitude) / seen[0].amplitude;
        let fallen = dying.powi(free.turns as i32);
        let expected = period(clock.amplitude);
        let begin = self.turns.len() - 1 - clock.turns;
        let passed = (self.turns[self.turns.len() - 1] - self.turns[begin]) * TEETH as f64 / TAU;
        let weight = LOAD.load() * PI / TEETH as f64;
        vec![
            self.fall.check(""),
            Check::within(
                format!("period off {expected:.4} s of its swing"),
                100.0 * (clock.period / expected - 1.0),
                100.0 * shift(clock.amplitude, clock.given.abs()),
                "%",
            ),
            Check::within(
                format!(
                    "free period off {:.4} s of its swing",
                    period(free.amplitude)
                ),
                100.0 * (free.period / period(free.amplitude) - 1.0),
                100.0 * free_limit(seen, free.amplitude),
                "%",
            ),
            Check::within(
                format!(
                    "friction takes {:.1} mJ a swing, wheel off it",
                    1000.0 * clock.lost
                ),
                100.0 * (clock.given / clock.lost - 1.0),
                100.0 * (SPREAD + read),
                "%",
            ),
            Check::within(
                format!(
                    "wheel gives {:.1} mJ, off friction and swing",
                    1000.0 * clock.given
                ),
                100.0 * (clock.given / clock.needed - 1.0),
                100.0 * 2.0 * read,
                "%",
            ),
            Check::at_most(
                "energy given / energy the weight loses",
                clock.given / weight,
                1.0,
                "",
            ),
            Check::within(
                format!("teeth passed off {} periods", clock.turns),
                passed - clock.turns as f64,
                0.5,
                "",
            ),
            Check::within(
                format!("free swing left off {:.1} %", 100.0 * fallen),
                100.0 * (kept - fallen),
                100.0 * fallen * START * START / 8.0,
                "%",
            ),
        ]
    }
}

/// Length of a world step (s).
const SPEC_STEP: f64 = 1.0 / (30.0 * SUBSTEPS as f64);

/// Share by which the mean period of a dying swing can leave the period of its mean swing: the
/// period grows with the square of the swing, and friction slows it by a share of its own.
fn free_limit(passes: &[Pass], mean: f64) -> f64 {
    let squares = passes.iter().skip(1).map(|p| p.amplitude * p.amplitude);
    let square = squares.sum::<f64>() / (passes.len() - 1) as f64;
    let damping = 0.5 * FRICTION / inertia() / rate();
    let largest = passes[0].amplitude;
    let step = 0.5 * (1.0 - passes[1].amplitude / largest) * largest * largest;
    (square - mean * mean + step) / 16.0 + 0.5 * damping * damping
}

/// Rod and ball, the hanger above the axis in `color`.
fn draw_pendulum(canvas: &mut Canvas, pose: Transform, color: Color32) {
    let at = |y: f64, z: f64| pose.transform_point(Vec3::new(0.0, y, z));
    canvas.cylinder(at(0.0, ROD), at(LENGTH + 0.02, ROD), 0.008, palette::STEEL);
    canvas.ball(at(0.0, ROD), BALL, color);
    canvas.cylinder(
        at(LENGTH, -0.02),
        at(LENGTH, ROD + 0.02),
        0.014,
        palette::IVORY,
    );
}

impl PendulumClock {
    fn draw_anchor(&self, canvas: &mut Canvas, pose: Transform) {
        let hub = pose.compose(&Transform::from_translation(Vec3::Y * LENGTH));
        for part in &self.parts[0] {
            prism(canvas, hub, part, palette::CORAL);
        }
        // Arms from the axis to the upper ends of the pallets.
        let middle = 0.5 * (Escapement::faces()[0] + Escapement::faces()[1]);
        for (side, way) in [(-1.0, -1.0), (1.0, 1.0)] {
            let face = Escapement::faces()[if side < 0.0 { 1 } else { 0 }];
            let end = Escapement::seen(Escapement::tip(face, side)) + way * 0.8 * REST;
            let turn = Quat::from_rotation_z(end);
            canvas.cuboid(
                hub.compose(&Transform::new(turn * Vec3::X * (0.5 * middle), turn)),
                Vec3::new(0.5 * middle, 0.013, HALF * 0.9),
                palette::CORAL,
            );
        }
        band(canvas, hub, [0.0, 0.026], [0.0, HALF], palette::CORAL);
    }

    fn draw_wheel(&self, canvas: &mut Canvas, pose: Transform, weight: Transform) {
        for (k, part) in self.parts[1].iter().enumerate() {
            let color = if k == 0 { palette::ROSE } else { palette::TEAL };
            prism(canvas, pose, part, color);
        }
        let foot = WHEEL - DEPTH;
        band(
            canvas,
            pose,
            [foot - 0.018, foot + 0.003],
            [0.0, HALF],
            palette::TEAL,
        );
        let entry = Escapement::tip(Escapement::faces()[1], -1.0) + LEAN[0];
        spokes(
            canvas,
            pose.compose(&Transform::new(Vec3::ZERO, Quat::from_rotation_z(entry))),
            5,
            [0.02, foot - 0.015],
            [0.0, 0.009, 0.008],
            [palette::TEAL, palette::ROSE],
        );
        band(
            canvas,
            pose,
            [0.0, 0.028],
            [0.0, HALF + 0.004],
            palette::TEAL,
        );
        band(canvas, pose, [0.0, DRUM], [ROPE, 0.02], palette::AMBER);
        let axis = |z: f64| Vec3::new(0.0, HEIGHT, z);
        canvas.cylinder(axis(-0.12), axis(0.03), 0.008, palette::IVORY);
        // Rope from the drum over the pulley down to the weight.
        let low = HEIGHT - DRUM;
        let [x, r] = PULLEY;
        let hub = Vec3::new(x, low - r, ROPE);
        canvas.cylinder(
            Vec3::new(0.0, low, ROPE),
            Vec3::new(x, low, ROPE),
            0.003,
            palette::GRAPHITE,
        );
        gears::band(
            canvas,
            Transform::from_translation(hub),
            [0.0, r - 0.003],
            [0.0, 0.01],
            palette::AMBER,
        );
        canvas.cylinder(
            hub.with_z(-0.12),
            hub.with_z(ROPE + 0.02),
            0.008,
            palette::IVORY,
        );
        let load = weight.position;
        canvas.cylinder(load, load.with_y(hub.y), 0.003, palette::GRAPHITE);
        canvas.cylinder(
            load - Vec3::Y * 0.05,
            load + Vec3::Y * 0.05,
            0.025,
            palette::AMBER,
        );
    }
}

/// Posts behind the clock with the bearings of both pendulums and of the wheel.
fn draw_stand(canvas: &mut Canvas) {
    let mut block = |at: [f64; 3], half: [f64; 3]| {
        let at = Transform::from_translation(Vec3::from(at));
        canvas.cuboid(at, Vec3::from(half), palette::STEEL);
    };
    let (back, top) = (-0.13, pivot(0.0).y);
    let [left, right] = [PULLEY[0], FREE + 0.22];
    let middle = 0.5 * (left + right);
    let wide = 0.5 * (right - left) + 0.02;
    for x in [left, right] {
        block(
            [x, 0.5 * (top + 0.03), back],
            [0.02, 0.5 * (top + 0.03), 0.012],
        );
        block([x, 0.012, -0.04], [0.05, 0.012, 0.16]);
    }
    block([middle, top, back], [wide, 0.03, 0.012]);
    block(
        [0.5 * left, HEIGHT, back],
        [0.5 * -left + 0.03, 0.02, 0.011],
    );
    block(
        [0.0, 0.5 * (top + HEIGHT), back],
        [0.02, 0.5 * (top - HEIGHT), 0.01],
    );
    for x in [0.0, FREE] {
        let axis = |z: f64| pivot(x).with_z(z);
        canvas.cylinder(axis(back), axis(-0.018), 0.012, palette::IVORY);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `p` lies more than `depth` inside a prism, seen along Z.
    fn inside(part: &[Vec3], p: Vec3, depth: f64) -> bool {
        let outline = &part[..part.len() / 2];
        let n = outline.len();
        let off = |i: usize| {
            let (a, b) = (outline[i], outline[(i + 1) % n]);
            let along = (b - a).with_z(0.0).normalize();
            along.x * (p.y - a.y) - along.y * (p.x - a.x)
        };
        (0..n).all(|i| off(i) > depth) || (0..n).all(|i| off(i) < -depth)
    }

    /// Points along the edges of a prism's outline.
    fn along(part: &[Vec3]) -> Vec<Vec3> {
        let n = part.len() / 2;
        (0..n)
            .flat_map(|i| (0..8).map(move |k| part[i].lerp(part[(i + 1) % n], k as f64 / 8.0)))
            .collect()
    }

    #[test]
    fn a_locked_tooth_clears_the_anchor_over_the_whole_swing() {
        let exit = Escapement::tip(Escapement::faces()[0], 1.0);
        let entry = Escapement::tip(Escapement::faces()[1], -1.0);
        for (side, tooth) in [(1.0, entry), (-1.0, exit)] {
            for i in 0..=26 {
                let swing = side * (Escapement::unlock() + 0.5 * i as f64 * PI / 180.0);
                let turn = Quat::from_rotation_z(swing);
                let wheel = Quat::from_rotation_z(tooth - entry);
                let up = Vec3::Y * Escapement::apart();
                let place = |parts: Vec<Vec<Vec3>>, turn: Quat, up: Vec3| -> Vec<Vec<Vec3>> {
                    parts
                        .iter()
                        .map(|part| part.iter().map(|&p| turn * p + up).collect())
                        .collect()
                };
                let pallets = place(Escapement::pallets(), turn, up);
                let teeth = place(Escapement::wheel(), wheel, Vec3::ZERO);
                for (a, b) in [(&pallets, &teeth), (&teeth, &pallets)] {
                    for part in a {
                        for p in b.iter().flat_map(|part| along(part)) {
                            assert!(!inside(part, p, 1e-4), "swing {swing}, {p}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_locked_exit_tooth_is_half_a_pitch_on() {
        let exit = Escapement::tip(Escapement::faces()[0], 1.0);
        let entry = Escapement::tip(Escapement::faces()[1], -1.0);
        let pitches = (entry - exit) * TEETH as f64 / TAU;
        assert!((pitches - SPAN).abs() < 1e-4, "{pitches}");
    }

    #[test]
    fn the_period_grows_with_the_swing_more_than_the_wheel_can_shift_it() {
        let small = TAU / rate();
        assert!((period(1e-6) / small - 1.0).abs() < 1e-9);
        let grown = period(START) / small - 1.0;
        assert!((grown - START * START / 16.0).abs() < 1e-5);
        let all = LOAD.load() * PI / TEETH as f64;
        assert!(shift(START, all) < grown);
    }
}
