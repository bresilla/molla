//! A five-finger hand with touch sensors picks things up, turns one in its fingers and holds
//! a slippery one just tightly enough.

mod body;
mod control;
mod skeleton;
mod tune;
mod view;

use crate::harness::prelude::*;
use crate::robots::kit;
use body::{Body, Thing};
use control::{Brain, Errand, Feel, Senses, Stage};
use molla_sensors::{ContactData, ContactMatch, ContactReduce, SensorId, SensorKind, SensorRig};
use molla_solvers::devices::WorldReadout;
use skeleton::{FINGERS, Pose, RUBBER, finger_gap};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub const SPEC: Spec = Spec {
    name: "dexterous_hand",
    about: "Guided by touch: it turns a knob, then stops a weight from slipping.",
    look_for: "the patches on the fingertips light up where they press; four fingers let go one after another and take hold again while the others keep the knob; the steel weight starts to slip, and the grip rises until it stops.",
    view: View::Orbit {
        start: camera([0.0, 0.12, 0.0], 0.54, 3.25, 0.12),
        rate: 0.015,
    },
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build: || {
        let fault = match tune::knob("fault", 0.0) as i32 {
            1 => Fault::Swapped,
            2 => Fault::Numb,
            3 => Fault::Greasy,
            4 => Fault::NoReflex,
            5 => Fault::Strong,
            _ => Fault::None,
        };
        Ok(Box::new(Scenario::new(fault)?))
    },
};

const DT: f64 = 1.0 / 960.0;
const G: f64 = 9.81;
/// Height of the middle of the grip part of both things (m).
const GRIP_HEIGHT: f64 = 0.075;
const QUARTER: f64 = FRAC_PI_2;
/// How far the things stand from where the hand expects them (m).
const ASTRAY: [Vec3; 2] = [
    Vec3::new(0.003, 0.0, -0.0025),
    Vec3::new(-0.0025, 0.0, 0.002),
];

/// One thing gone wrong on purpose, to see that the checks notice.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub enum Fault {
    None,
    /// Two patches of the index fingertip are wired to each other's place.
    Swapped,
    /// The controller gets no touch readings.
    Numb,
    /// The knob is greasy: a fifth of the friction.
    Greasy,
    /// The slip reflex does nothing.
    NoReflex,
    /// Every grip is three times as strong as asked for.
    Strong,
}

/// Knob on an arrow-shaped foot, and a steel weight with a handle.
fn things(fault: Fault) -> [Thing; 2] {
    let at = |x: f64| Vec3::new(x, 0.0, 0.0);
    [
        Thing {
            rounds: vec![[0.009, 0.010, 0.062], [0.027, 0.062, 0.088]],
            arrow: Some(0.010),
            mass: vec![0.080, 0.020, 0.060],
            friction: if fault == Fault::Greasy {
                tune::knob("mu", 0.18)
            } else {
                0.9
            },
            from: at(0.0) + ASTRAY[0],
            to: at(0.14),
            heading: -QUARTER,
        },
        Thing {
            rounds: vec![
                [0.026, 0.0, 0.044],
                [0.011, 0.044, 0.062],
                [0.025, 0.062, 0.088],
            ],
            arrow: None,
            mass: vec![0.300, 0.030, 0.120],
            friction: 0.30,
            from: at(-0.15) + ASTRAY[1],
            to: at(0.0),
            heading: 0.0,
        },
    ]
}

/// Largest values seen over the run, for the checks.
#[derive(Default)]
struct Score {
    /// Impulse of all patches on the held thing while it hangs free, with what it must be.
    impulse: Vec3,
    expected: Vec3,
    /// Velocity of the thing one step ago.
    velocity: Vec3,
    /// Patches that report a touch where there is none, and that miss one.
    ghosts: usize,
    blind: usize,
    /// Largest distance between the felt and the worked-out middle of a touch (m).
    centre: f64,
    touches: usize,
    deepest: f64,
    /// Drop of a thing in the fingers after it was lifted (m).
    dropped: f64,
    hung: Option<f64>,
    fewest: usize,
    /// Largest distance between the believed and the true axis of a held thing (m).
    astray: f64,
    /// Smallest gap between two fingers, and which two.
    gap: f64,
    closest: [usize; 2],
    turned: f64,
    heading: Option<f64>,
    felt_turn: f64,
    /// Summed press and time while the weight is carried after the slip (N s, s).
    firm: (f64, f64),
    /// Grip at which the weight first slipped (N).
    first_slip: Option<f64>,
    lifted: [bool; 2],
}

pub(super) struct Scenario {
    world: RigidWorld,
    hand: Body,
    brain: Brain,
    things: [Thing; 2],
    bodies: Vec<BodyHandle>,
    rig: SensorRig,
    touch: Vec<SensorId>,
    slide: Vec<SensorId>,
    readout: WorldReadout,
    fault: Fault,
    /// Latest readings, and their fading glow for the picture (N).
    feels: Vec<Feel>,
    glow: Vec<f64>,
    time: f64,
    score: Score,
    /// Time, summed grip and felt load for the plot.
    history: Vec<(f64, f64, f64)>,
    slip_marks: Vec<f64>,
    /// When the hand set out for the weight.
    weight_since: Option<f64>,
}

impl Scenario {
    pub(super) fn new(fault: Fault) -> Result<Self> {
        let things = things(fault);
        let plan = |i: usize, turn: f64| Errand {
            from: things[i].from - ASTRAY[i] + Vec3::Y * GRIP_HEIGHT,
            to: things[i].to + Vec3::Y * GRIP_HEIGHT,
            turn,
        };
        let brain = Brain::new(vec![plan(0, QUARTER), plan(1, 0.0)])?;
        let mut world = RigidWorld::new()?;
        world.solver.substeps = tune::knob("substeps", 2.0) as usize;
        rigid::ground(&mut world, 0.6)?;
        let (drives, angles) = brain.start();
        let mut hand = body::insert(
            &mut world,
            brain.fingers(),
            brain.patches(),
            drives,
            &angles,
            true,
        )?;
        let bodies = things
            .iter()
            .map(|t| t.insert(&mut world))
            .collect::<Result<Vec<_>>>()?;
        hand.locate(&world)?;

        let model = world.scene.model();
        let mut rig = SensorRig::new(model, 7)?;
        let mut touch = Vec::new();
        for &skin in &hand.skin {
            let shape = world.scene.collider_index(skin).ok_or("missing patch")?;
            touch.push(rig.add(
                model,
                SensorKind::ContactForce {
                    sensing: ContactMatch::Shape(shape),
                    counterpart: ContactMatch::Any,
                },
            )?);
        }
        let mut slide = Vec::new();
        for bones in &hand.bones {
            let tip = *bones.last().ok_or("finger without bones")?;
            let body = world.scene.body_index(tip).ok_or("missing fingertip")?;
            slide.push(rig.add(
                model,
                SensorKind::Contact {
                    first: ContactMatch::Body(body),
                    second: ContactMatch::Any,
                    num: 1,
                    data: ContactData::LINVEL,
                    reduce: ContactReduce::MaxForce,
                },
            )?);
        }
        if fault == Fault::Swapped {
            let tip: Vec<usize> = (0..touch.len())
                .filter(|&i| {
                    brain.patches()[i]
                        .bone
                        .is_some_and(|(f, b)| f == 0 && b == 3)
                })
                .collect();
            for (a, b) in [(1, 23), (2, 24), (3, 25), (4, 26), (5, 27)] {
                touch.swap(tip[a], tip[b]);
            }
        }
        let count = touch.len();
        Ok(Self {
            world,
            hand,
            brain,
            things,
            bodies,
            rig,
            touch,
            slide,
            readout: WorldReadout::new(),
            fault,
            feels: vec![Feel::default(); count],
            glow: vec![0.0; count],
            time: 0.0,
            score: Score {
                fewest: FINGERS,
                gap: f64::INFINITY,
                ..Score::default()
            },
            history: Vec::new(),
            slip_marks: Vec::new(),
            weight_since: None,
        })
    }

    /// Joint angles and rates, patch forces in their own axes and slip speeds: all the
    /// controller gets to know.
    fn sense(&self) -> Result<Senses> {
        let (drives, angles) = &self.hand.start;
        let read = |slot, from: f64| -> Result<(f64, f64)> {
            let (q, v) = kit::reading(&self.world, slot)?;
            Ok((q + from, v))
        };
        let mut row = [(0.0, 0.0); body::DRIVES];
        for (k, r) in row.iter_mut().enumerate() {
            *r = read(self.hand.drive_slots[k], drives[k])?;
        }
        let hinges = self
            .hand
            .hinge_slots
            .iter()
            .zip(angles)
            .map(|(slots, from)| slots.iter().zip(from).map(|(&s, &a)| read(s, a)).collect())
            .collect::<Result<Vec<Vec<_>>>>()?;
        let mut slip = [0.0; FINGERS];
        for (s, &id) in slip.iter_mut().zip(&self.slide) {
            let v = self.rig.read(id);
            *s = v[1].hypot(v[2]);
        }
        let mut patches = self.feels.clone();
        match self.fault {
            Fault::Numb => {
                patches.fill(Feel::default());
                slip = [0.0; FINGERS];
            }
            Fault::NoReflex => slip = [0.0; FINGERS],
            Fault::Strong => {
                for p in &mut patches {
                    p.press /= 3.0;
                }
            }
            _ => {}
        }
        Ok(Senses {
            drives: row,
            hinges,
            patches,
            slip,
        })
    }

    fn bone_pose(&self, bone: Option<(usize, usize)>) -> Transform {
        let body = bone.map_or(self.hand.palm, |(f, b)| self.hand.bones[f][b]);
        self.pose(body)
    }

    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::from_translation(Vec3::NAN))
    }

    /// Read every patch, in the axes of the bone it sits on.
    fn read(&mut self) -> Result<()> {
        self.readout.capture(&self.world, DT)?;
        self.rig.evaluate(self.readout.frame(&self.world))?;
        for i in 0..self.touch.len() {
            let r = self.rig.read(self.touch[i]);
            let force = Vec3::new(r[0], r[1], r[2]);
            let shear = Vec3::new(r[3], r[4], r[5]);
            let bone = self.bone_pose(self.brain.patches()[i].bone);
            self.feels[i] = Feel {
                press: (force - shear).length(),
                shear: shear.length(),
                force: bone.rotation.inverse() * force,
            };
        }
        Ok(())
    }

    /// Level distance from the true axis of the thing in hand to the one the hand believes in.
    fn astray(&self) -> Vec3 {
        let pose = self.pose(self.bodies[self.brain.errand]);
        let off = self.brain.believed() - pose.transform_point(Vec3::Y * GRIP_HEIGHT);
        Vec3::new(off.x, 0.0, off.z)
    }

    /// Angle of the arrow about the vertical, from X towards Z.
    fn heading(&self, thing: usize) -> f64 {
        let ahead = self.pose(self.bodies[thing]).rotation * Vec3::X;
        ahead.z.atan2(ahead.x)
    }

    /// Compare the readings with the true state of the thing in hand.
    fn judge(&mut self) -> Result<()> {
        let stage = self.brain.stage;
        let k = self.brain.errand;
        let (body, thing) = (self.bodies[k], &self.things[k]);
        let pose = self.pose(body);
        let velocity = self.world.scene.body_velocity(body)?.linear;
        let mass = thing.total();

        let mut total = Vec3::ZERO;
        let mut felt = [(Vec3::ZERO, 0.0); FINGERS];
        let mut known = [(Vec3::ZERO, 0.0); FINGERS];
        for (i, patch) in self.brain.patches().iter().enumerate() {
            let bone = self.bone_pose(patch.bone);
            let feel = self.feels[i];
            total -= bone.rotation * feel.force;
            let deep = body::bite(thing, &pose, bone.transform_point(patch.bead));
            self.score.deepest = self.score.deepest.max(deep);
            if feel.press > 0.02 && deep < -TOUCH_SLACK {
                self.score.ghosts += 1;
            }
            if deep > 2.0 * TOUCH_SLACK && feel.press == 0.0 {
                self.score.blind += 1;
            }
            if let Some((f, _)) = patch.bone {
                let skin = bone.transform_point(patch.skin);
                felt[f].0 += skin * feel.press;
                felt[f].1 += feel.press;
                known[f].0 += skin * deep.max(0.0);
                known[f].1 += deep.max(0.0);
            }
        }
        for (a, b) in felt.iter().zip(&known) {
            if a.1 > 0.3 && b.1 > 0.0 {
                self.score.touches += 1;
                self.score.centre = self.score.centre.max((a.0 / a.1).distance(b.0 / b.1));
            }
        }

        // Free flight in the fingers: impulse of the skin against weight and momentum
        if thing.lowest(&pose) > 5e-4 {
            self.score.impulse += total * DT;
            self.score.expected +=
                Vec3::Y * (mass * G * DT) + (velocity - self.score.velocity) * mass;
        }
        self.score.velocity = velocity;

        let palm = self.pose(self.hand.palm);
        let hold = matches!(
            stage,
            Stage::Weigh | Stage::Turn(_) | Stage::Regrasp(_) | Stage::Carry
        );
        if hold {
            self.score.lifted[k] |= pose.position.y > 0.03;
            let hung = pose.position.y - palm.position.y;
            let from = *self.score.hung.get_or_insert(hung);
            self.score.dropped = self.score.dropped.max(from - hung);
            self.score.fewest = self.score.fewest.min(self.brain.holding());
            self.score.astray = self.score.astray.max(self.astray().length());
        } else {
            self.score.hung = None;
        }
        if k == 0 {
            let heading = self.heading(0);
            if hold || stage == Stage::Lower {
                if let Some(before) = self.score.heading {
                    let step = heading - before;
                    self.score.turned += step - TAU * (step / TAU).round();
                }
                self.score.felt_turn = self.brain.felt;
            }
            self.score.heading = Some(heading);
        } else {
            if stage == Stage::Lift && self.brain.slipping && self.score.first_slip.is_none() {
                self.score.first_slip = Some(self.pressed());
            }
            if stage == Stage::Carry {
                self.score.firm.0 += self.pressed() * DT;
                self.score.firm.1 += DT;
            }
        }
        Ok(())
    }

    /// Summed pressing force on all patches (N).
    fn pressed(&self) -> f64 {
        self.feels.iter().map(|f| f.press).sum()
    }

    /// Smallest summed press that holds thing `k` by friction (N).
    fn least(&self, k: usize) -> f64 {
        self.things[k].total() * G / self.things[k].friction
    }

    /// Distance of a set-down thing from its mark and the angle of the arrow off its mark.
    fn placement(&self, k: usize) -> (f64, f64) {
        let pose = self.pose(self.bodies[k]);
        let off = (self.heading(0) - self.things[0].heading - QUARTER + PI).rem_euclid(TAU) - PI;
        (
            pose.position.distance(self.things[k].to),
            if k == 0 { off.abs() } else { 0.0 },
        )
    }

    fn tick(&mut self) -> Result<()> {
        let senses = self.sense()?;
        let orders = self.brain.think(&senses, DT)?;
        for (&joint, force) in self.hand.drives.iter().zip(orders.drives) {
            kit::effort(&mut self.world, joint, force)?;
        }
        for (row, torques) in self.hand.hinges.iter().zip(&orders.hinges) {
            for (&joint, &torque) in row.iter().zip(torques) {
                kit::effort(&mut self.world, joint, torque)?;
            }
        }
        let slips = self.brain.slips;
        self.world.step(DT)?;
        self.time += DT;
        self.read()?;
        self.judge()?;
        if self.brain.slips > slips {
            self.slip_marks.push(self.time);
        }
        if self.brain.errand == 1 && self.weight_since.is_none() {
            self.weight_since = Some(self.time);
        }
        let poses: Vec<Pose> = self
            .brain
            .fingers()
            .iter()
            .zip(&senses.hinges)
            .map(|(f, row)| f.pose(&row.iter().map(|r| r.0).collect::<Vec<_>>()))
            .collect();
        let (gap, pair) = finger_gap(&poses);
        if gap < self.score.gap {
            (self.score.gap, self.score.closest) = (gap, pair);
        }
        Ok(())
    }

    fn trace(&self) {
        let k = self.brain.errand;
        let pose = self.pose(self.bodies[k]);
        let b = &self.brain;
        let press: Vec<String> = b
            .touches
            .iter()
            .map(|t| format!("{:4.1}", t.press))
            .collect();
        println!(
            "{:6.3} {:12} y {:6.1} felt {:6.1} true {:6.1} arrow {:6.1} grip {:5.1}/{:5.1} load {:5.2} [{}] slips {} mu {:4.2} deep {:4.2} gap {:4.1} {:?} tilt {:4.1} off {:4.1} {:4.1} dem {:4.2} {} ghosts {} blind {} cent {:3.1} few {} astray {:4.1}",
            self.time,
            format!("{:?}", b.stage),
            1e3 * pose.position.y,
            b.felt.to_degrees(),
            self.score.turned.to_degrees(),
            self.heading(0).to_degrees(),
            b.grip,
            self.pressed(),
            b.load,
            press.join(" "),
            b.slips,
            b.friction.unwrap_or(0.0),
            1e3 * self.score.deepest,
            1e3 * self.score.gap,
            self.score.closest,
            (pose.rotation * Vec3::Y)
                .y
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees(),
            1e3 * self.astray().x,
            1e3 * self.astray().z,
            b.demand,
            b.worst,
            self.score.ghosts,
            self.score.blind,
            1e3 * self.score.centre,
            self.score.fewest,
            1e3 * self.score.astray,
        );
    }
}

/// Motion of the skin within one step at its quickest, 50 mm/s (m).
const TOUCH_SLACK: f64 = 0.05 * DT;

impl Scene for Scenario {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / DT).round() as usize;
        let mut mean = vec![0.0; self.feels.len()];
        for _ in 0..steps {
            self.tick()?;
            for (m, f) in mean.iter_mut().zip(&self.feels) {
                *m += f.press / steps as f64;
            }
        }
        for (glow, press) in self.glow.iter_mut().zip(mean) {
            *glow = press.max(0.6 * *glow);
        }
        self.history
            .push((self.time, self.brain.pressing, self.brain.load));
        if tune::knob("trace", 0.0) > 0.0 {
            self.trace();
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        view::draw(self, canvas);
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let s = &self.score;
        let balance = (s.impulse - s.expected).length() / s.expected.length().max(1e-9);
        let firm = s.firm.0 / s.firm.1.max(1e-9) / self.least(1);
        let placed = [self.placement(0), self.placement(1)];
        let lifted = s.lifted.iter().filter(|l| **l).count();
        vec![
            Check::at_most(
                "touch impulse off weight and momentum",
                100.0 * balance,
                1.0,
                "%",
            ),
            Check::at_most(
                "patches lit where nothing touches",
                s.ghosts as f64,
                0.0,
                "",
            ),
            Check::at_most("touched patches that stay dark", s.blind as f64, 0.0, ""),
            Check::at_most(
                "felt centre of a touch off the true one",
                1e3 * s.centre,
                1.9,
                "mm",
            ),
            Check::at_least("things lifted", lifted as f64, 2.0, ""),
            Check::at_least("fingers holding at any time", s.fewest as f64, 4.0, ""),
            Check::at_most(
                "turn off a quarter turn",
                (s.turned - QUARTER).abs().to_degrees(),
                3.0,
                "deg",
            ),
            Check::at_most(
                "felt turn off the true turn",
                (s.felt_turn - s.turned).abs().to_degrees(),
                3.0,
                "deg",
            ),
            Check::at_most("believed place off the true one", 1e3 * s.astray, 3.0, "mm"),
            Check::at_most(
                "first grip on the weight / least grip",
                s.first_slip.map_or(f64::INFINITY, |g| g / self.least(1)),
                1.0,
                "",
            ),
            Check::at_least("grip after the slip / least grip", firm, 1.0, ""),
            Check::at_most("grip after the slip / least grip, top", firm, 1.3, ""),
            Check::at_most("sinking in the fingers", 1e3 * s.dropped, 3.0, "mm"),
            Check::at_most(
                "deepest dent in the skin",
                1e3 * s.deepest,
                1e3 * RUBBER,
                "mm",
            ),
            Check::at_most("knob off its mark", 1e3 * placed[0].0, 3.0, "mm"),
            Check::at_most("arrow off its mark", placed[0].1.to_degrees(), 3.0, "deg"),
            Check::at_most("weight off its mark", 1e3 * placed[1].0, 3.0, "mm"),
            Check::at_least("gap between fingers", 1e3 * s.gap, 0.0, "mm"),
            Check::at_most("torque asked for / motor limit", self.brain.demand, 1.0, ""),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::video_capture::FPS;

    fn failed(fault: Fault) -> Vec<String> {
        let mut scene = Scenario::new(fault).unwrap();
        for _ in 0..(SPEC.seconds * f64::from(FPS)) as usize {
            scene.step(1.0 / f64::from(FPS)).unwrap();
        }
        let checks = scene.checks();
        checks
            .iter()
            .filter(|c| !c.pass())
            .map(Check::short)
            .collect()
    }

    #[test]
    #[ignore = "steps the whole scene six times"]
    fn every_fault_turns_a_check_red() {
        assert_eq!(failed(Fault::None), Vec::<String>::new());
        for fault in [
            Fault::Swapped,
            Fault::Numb,
            Fault::Greasy,
            Fault::NoReflex,
            Fault::Strong,
        ] {
            let red = failed(fault);
            println!("{fault:?}: {}", red.join("; "));
            assert!(!red.is_empty(), "{fault:?} goes unnoticed");
        }
    }
}
