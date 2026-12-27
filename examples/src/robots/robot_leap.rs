use super::kit;
use super::legged::{Command, Drive, Plan, Reach, Walker};
use super::quadruped_walk;
use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "robot_leap",
    about: "A 15 kg robot runs up and leaps two gaps; amber dots are the plan, teal is the flight.",
    look_for: "the robot sits back and crouches, pushes off with all four feet, flies \
               along the amber dots and lands on the marked pads; the second gap is wider than the robot is long.",
    view: View::Fixed(camera([-1.4, 0.50, 0.0], 2.10, 0.50, 0.16)),
    seconds: 12.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 480.0;
const GRAVITY: f64 = 9.81;
const MU: f64 = 0.9;
const START: f64 = -1.55;
const STAND: f64 = 0.25;
const CRUISE: f64 = 0.62;
const BLOCK_HALF: f64 = 0.34;
const EDGE: f64 = 0.05;

/// Start, end and top height of a block (m).
type Block = (f64, f64, f64);
const BLOCKS: [Block; 3] = [(-2.0, 0.0, 0.20), (0.45, 2.45, 0.25), (3.15, 5.4, 0.35)];

/// Extra width of the second gap on the course that is too hard (m).
const TOO_WIDE: f64 = 0.50;
/// Distances of the take-off and the gather point from the edge, and of the landing past it (m).
const TAKE_OFF: f64 = 0.18;
const GATHER: f64 = 0.34;
const PAST_EDGE: f64 = 0.10;
/// Height of the centre of mass over its standing height at the landing (m).
const ARRIVE: f64 = 0.02;
/// Upward take-off speeds of the two leaps (m/s).
const RISE: [f64; 2] = [2.3, 2.6];
/// Time the run-up takes to change speed (s) and its last speed (m/s).
const RAMP: f64 = 0.8;
const CREEP: f64 = 0.12;
/// Crouch: time (s), distance back from the feet and height over them (m).
const CROUCH: f64 = 0.60;
const SIT: f64 = 0.15;
const LOW: f64 = 0.15;
/// Push time (s) and trunk pitch rate at take-off (rad/s).
const PUSH: f64 = 0.56;
const SPIN: f64 = -0.30;
/// Accelerations of the centre of mass at both ends of the push and at touch-down (m/s^2).
const START_PUSH: Vec3 = Vec3::new(1.5, 1.0, 0.0);
const END_PUSH: Vec3 = Vec3::new(14.0, 17.0, 0.0);
const BRAKE: Vec3 = Vec3::new(-14.0, 18.0, 0.0);
/// Landing time (s) and resting place ahead of the feet (m).
const LANDING: f64 = 0.60;
const AHEAD: f64 = 0.06;
/// Stiffness and damping of the path and of the trunk attitude.
const FOLLOW: (f64, f64) = (300.0, 36.0);
const LEVEL: (f64, f64) = (260.0, 28.0);
/// Foot from its hip with the leg folded, and stretched out for the landing (m).
const FOLDED: Vec3 = Vec3::new(0.02, -0.21, 0.0);
const READY: Vec3 = Vec3::new(0.20, -0.30, 0.0);
/// Shares of the flight at which the legs are folded and ready.
const FOLD: f64 = 0.20;
const REACHED: f64 = 0.90;
/// Speed at which a hanging foot feels for the ground (m/s).
const FEEL: f64 = 0.35;
/// Pause after a landing (s).
const REST: f64 = 0.45;
/// Load that counts as a landing (N).
const TOUCH: f64 = 4.0;
/// Trunk centre ahead of the centre of mass at rest (m).
const TRUNK: f64 = 0.0206;
/// Aim of the camera ahead of the trunk centre and over the top of the block (m).
const AIM: Vec3 = Vec3::new(0.15, 0.30, 0.0);

/// The blocks of the course, the second gap wider by [`TOO_WIDE`] when `WIDE`.
fn blocks<const WIDE: bool>() -> [Block; 3] {
    let [a, b, (from, to, top)] = BLOCKS;
    let more = if WIDE { TOO_WIDE } else { 0.0 };
    [a, b, (from + more, to + more, top)]
}

/// Point nearest to `p` on the block below or closest to it, clear of the block ends.
fn foothold<const WIDE: bool>(p: Vec3) -> Vec3 {
    let inside = |b: &(f64, f64, f64)| p.x.clamp(b.0 + EDGE, b.1 - EDGE);
    blocks::<WIDE>()
        .iter()
        .min_by(|a, b| (inside(a) - p.x).abs().total_cmp(&(inside(b) - p.x).abs()))
        .map_or(p, |b| Vec3::new(inside(b), b.2, p.z))
}

/// Fifth-order path between two states of position, speed and acceleration.
#[derive(Clone, Copy)]
struct Path {
    c: [Vec3; 6],
    span: f64,
}

impl Path {
    fn new(from: [Vec3; 3], to: [Vec3; 3], span: f64) -> Self {
        let t = span;
        let d = to[0] - from[0] - from[1] * t - from[2] * (0.5 * t * t);
        let v = (to[1] - from[1] - from[2] * t) * t;
        let a = (to[2] - from[2]) * (t * t);
        Self {
            c: [
                from[0],
                from[1],
                from[2] * 0.5,
                (d * 10.0 - v * 4.0 + a * 0.5) / t.powi(3),
                (d * -15.0 + v * 7.0 - a) / t.powi(4),
                (d * 6.0 - v * 3.0 + a * 0.5) / t.powi(5),
            ],
            span,
        }
    }

    /// Position, speed and acceleration at `t`, held inside the span.
    fn at(&self, t: f64) -> [Vec3; 3] {
        let t = t.clamp(0.0, self.span);
        let mut out = [Vec3::ZERO; 3];
        for c in self.c.iter().rev() {
            out[2] = out[2] * t + out[1] * 2.0;
            out[1] = out[1] * t + out[0];
            out[0] = out[0] * t + *c;
        }
        out
    }
}

/// One jump worked out from the blocks alone, before the robot moves.
#[derive(Clone, Copy)]
struct Leap {
    gather: f64,
    from: Vec3,
    velocity: Vec3,
    flight: f64,
    mark: Vec3,
}

impl Leap {
    /// Jump from the end of block `a` to the start of block `b`, `stand` being the height of
    /// the centre of mass over the feet at rest.
    fn new(a: Block, b: Block, up: f64, stand: f64) -> Self {
        let from = Vec3::new(a.1 - TAKE_OFF, a.2 + stand, 0.0);
        let mark = Vec3::new(b.0 + PAST_EDGE, b.2 + stand + ARRIVE, 0.0);
        let rise = mark.y - from.y;
        let flight = (up + (up * up - 2.0 * GRAVITY * rise).max(0.0).sqrt()) / GRAVITY;
        Self {
            gather: a.1 - GATHER,
            from,
            velocity: Vec3::new((mark.x - from.x) / flight, up, 0.0),
            flight,
            mark,
        }
    }

    fn arc(&self, t: f64) -> Vec3 {
        ballistic(self.from, self.velocity, t)
    }
}

fn ballistic(from: Vec3, velocity: Vec3, t: f64) -> Vec3 {
    from + velocity * t - Vec3::Y * (0.5 * GRAVITY * t * t)
}

#[derive(Clone, Copy)]
enum Stage {
    Stand {
        until: f64,
    },
    Run {
        since: f64,
        periods: f64,
        top: f64,
    },
    Crouch {
        since: f64,
        body: Path,
        tilt: Path,
    },
    Push {
        since: f64,
        body: Path,
        tilt: Path,
    },
    Fly {
        since: f64,
        from: [[Vec3; 2]; 4],
    },
    Land {
        since: f64,
        body: Path,
        down: [bool; 4],
        tilt: Path,
    },
}

/// Free flight as measured from the first moment without ground contact.
struct Flight {
    time: f64,
    from: Vec3,
    velocity: Vec3,
    momentum: Vec3,
    trace: Vec<Vec3>,
    off_path: f64,
    drift: f64,
    lasted: f64,
    miss: Option<f64>,
}

/// Motor load and energy of one leap.
#[derive(Clone, Copy, Default)]
struct Toll {
    /// Largest demanded torque over its limit in the push, the flight and the landing.
    push: f64,
    air: f64,
    land: f64,
    /// Motor work and energy at the start of the push, then their change up to take-off (J).
    work: f64,
    gain: f64,
    /// Take-off velocity less the planned one.
    speed_error: Vec3,
}

struct Leaper {
    blocks: [Block; 3],
    tolls: [Toll; 2],
    robot: Walker,
    leaps: Vec<Leap>,
    flights: Vec<Flight>,
    next: usize,
    stage: Stage,
    /// Start time and path of the camera aim over the present leap.
    glide: Option<(f64, Path)>,
}

fn plan() -> Plan {
    let mut plan = quadruped_walk::plan();
    plan.friction = MU;
    plan
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(course::<false>()?))
}

fn course<const WIDE: bool>() -> Result<Leaper> {
    let blocks = blocks::<WIDE>();
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, MU)?;
    for (from, to, top) in blocks {
        let half = Vec3::new(0.5 * (to - from), 0.5 * top, BLOCK_HALF);
        let pose = Transform::from_translation(Vec3::new(0.5 * (from + to), half.y, 0.0));
        let block = rigid::fixed(&mut world, pose)?;
        let shape = ColliderGeometry::Cuboid { half_extents: half };
        rigid::collider(&mut world, block, shape, MU, 0.0)?;
    }
    let plan = plan();
    let at = Vec3::new(START, blocks[0].2 + 0.30 + plan.foot_radius, 0.0);
    let robot = Walker::new(world, plan, at, foothold::<WIDE>)?;
    let leaps = (0..2)
        .map(|i| Leap::new(blocks[i], blocks[i + 1], RISE[i], robot.height))
        .collect();
    Ok(Leaper {
        blocks,
        robot,
        leaps,
        flights: Vec::new(),
        tolls: [Toll::default(); 2],
        next: 0,
        stage: Stage::Stand { until: STAND },
        glide: None,
    })
}

impl Leaper {
    /// Run-up from the present place that reaches the gather point on a whole gait period.
    fn run_up(&self) -> Result<Stage> {
        let t = self.robot.time;
        let Some(leap) = self.leaps.get(self.next) else {
            return Ok(Stage::Stand {
                until: f64::INFINITY,
            });
        };
        let period = self.robot.plan.period;
        let way = leap.gather - self.robot.centre()?.0.x;
        let periods = ((way / CRUISE + RAMP) / period).ceil().max(5.0);
        let top = (way - 0.5 * RAMP * CREEP) / (periods * period - RAMP);
        Ok(Stage::Run {
            since: t,
            periods,
            top,
        })
    }

    /// Acceleration goals that follow `path` and hold the trunk pitch to `tilt`.
    fn track(&self, path: [Vec3; 3], tilt: [Vec3; 3]) -> Result<(Vec3, Vec3)> {
        let (com, velocity) = self.robot.centre()?;
        let accel = path[2] + (path[0] - com) * FOLLOW.0 + (path[1] - velocity) * FOLLOW.1;
        let [_, spin, _] = self.pitch()?;
        let wanted = Quat::from_scaled_axis(tilt[0]);
        let turn = tilt[2]
            + kit::rotation_error(wanted, self.robot.trunk_pose().rotation) * LEVEL.0
            + (tilt[1] - spin) * LEVEL.1;
        Ok((accel, turn))
    }

    /// Rotation vector and spin of the trunk, with zero acceleration.
    fn pitch(&self) -> Result<[Vec3; 3]> {
        let spin = self
            .robot
            .world
            .scene
            .body_velocity(self.robot.trunk)?
            .angular;
        let pitch = kit::rotation_error(self.robot.trunk_pose().rotation, Quat::IDENTITY);
        Ok([pitch, spin, Vec3::ZERO])
    }

    /// Hip centres and their velocities.
    fn hips(&self) -> Result<Vec<(Vec3, Vec3)>> {
        let trunk = self.robot.trunk_pose();
        self.robot
            .legs
            .iter()
            .map(|leg| {
                let hip = trunk.transform_point(leg.plan.points[1]);
                let v = self
                    .robot
                    .world
                    .scene
                    .body_velocity_at_point(self.robot.trunk, hip)?;
                Ok((hip, v))
            })
            .collect()
    }

    /// Foot goals in the air: tuck the legs, then hold them ready for the landing.
    /// `from` holds place and speed of every foot relative to its hip at take-off.
    fn tuck(&self, t: f64, from: &[[Vec3; 2]; 4]) -> Result<Vec<Option<Reach>>> {
        let flight = self.leaps[self.next].flight;
        let half = FOLD * flight;
        let rest = [Vec3::ZERO; 2];
        Ok(self
            .hips()?
            .iter()
            .zip(from)
            .map(|((hip, v), start)| {
                let [at, speed, accel] = if t < half {
                    let end = [FOLDED, rest[0], rest[1]];
                    Path::new([start[0], start[1], Vec3::ZERO], end, half).at(t)
                } else {
                    let span = REACHED * flight - half;
                    Path::new([FOLDED, rest[0], rest[1]], [READY, rest[0], rest[1]], span)
                        .at(t - half)
                };
                Some(Reach {
                    at: *hip + at,
                    velocity: *v + speed,
                    accel: accel - Vec3::Y * GRAVITY,
                })
            })
            .collect())
    }

    fn advance(&mut self) -> Result<()> {
        let t = self.robot.time;
        match self.stage {
            Stage::Stand { until } => {
                if t >= until {
                    self.robot.stand()?;
                    self.stage = self.run_up()?;
                    return self.advance();
                }
                self.robot.step(Command::default(), DT)?;
            }
            Stage::Run {
                since,
                periods,
                top,
            } => {
                let whole = periods * self.robot.plan.period;
                let s = t - since;
                let (rise, ..) = kit::blend(s / RAMP);
                let (fall, ..) = kit::blend((s - whole + RAMP) / RAMP);
                let running = s < whole;
                let command = Command {
                    velocity: Vec3::X * (top * rise + (CREEP - top) * fall),
                    yaw: 0.0,
                    stepping: running,
                };
                self.robot.step(command, DT)?;
                if !running && self.robot.legs.iter().all(|l| l.standing) {
                    self.crouch()?;
                }
            }
            Stage::Crouch { since, body, tilt } => {
                let s = t - since;
                let (accel, turn) = self.track(body.at(s), tilt.at(s))?;
                let feet = vec![None; 4];
                self.robot.drive(&Drive { accel, turn, feet }, DT)?;
                if s + DT >= body.span {
                    self.push_off()?;
                }
            }
            Stage::Push { since, body, tilt } => {
                let s = t - since;
                let (accel, turn) = self.track(body.at(s), tilt.at(s))?;
                let feet = vec![None; 4];
                self.robot.drive(&Drive { accel, turn, feet }, DT)?;
                if s + DT >= body.span {
                    let hips = self.hips()?;
                    let feet = self.robot.foot_speeds()?;
                    let from = std::array::from_fn(|i| {
                        [self.robot.points(i)[3] - hips[i].0, feet[i] - hips[i].1]
                    });
                    self.stage = Stage::Fly {
                        since: self.robot.time,
                        from,
                    };
                }
            }
            Stage::Fly { since, from } => {
                let s = t - since;
                let feet = self.tuck(s, &from)?;
                let drive = Drive {
                    accel: Vec3::ZERO,
                    turn: Vec3::ZERO,
                    feet,
                };
                self.robot.drive(&drive, DT)?;
                let down = std::array::from_fn(|i| self.robot.legs[i].force.y > TOUCH);
                if s > 0.5 * self.leaps[self.next].flight && down.contains(&true) {
                    self.touch_down(down)?;
                }
            }
            Stage::Land {
                since,
                body,
                mut down,
                tilt,
            } => {
                let s = t - since;
                let (accel, turn) = self.track(body.at(s), tilt.at(s))?;
                let part = down.iter().filter(|d| **d).count() as f64 / 4.0;
                let lift = Vec3::Y * GRAVITY;
                let (accel, turn) = ((accel + lift) * part - lift, turn * part);
                let hang = READY - Vec3::Y * (FEEL * s);
                let feet = self
                    .hips()?
                    .iter()
                    .zip(down)
                    .map(|((hip, v), d)| {
                        (!d).then_some(Reach {
                            at: *hip + hang,
                            velocity: *v - Vec3::Y * FEEL,
                            accel: Vec3::ZERO,
                        })
                    })
                    .collect();
                self.robot.drive(&Drive { accel, turn, feet }, DT)?;
                for (d, leg) in down.iter_mut().zip(&self.robot.legs) {
                    *d |= leg.force.y > TOUCH;
                }
                self.stage = Stage::Land {
                    since,
                    body,
                    down,
                    tilt,
                };
                if s >= body.span + 0.05 {
                    self.next += 1;
                    self.glide = None;
                    self.robot.stand()?;
                    self.robot.reference.x = self.middle();
                    self.robot.reference.z = 0.0;
                    self.stage = Stage::Stand {
                        until: self.robot.time + REST,
                    };
                }
            }
        }
        self.watch()
    }

    /// Mean forward place of the feet.
    fn middle(&self) -> f64 {
        (0..4).map(|i| self.robot.points(i)[3].x).sum::<f64>() / 4.0
    }

    /// Body path that sits back and down over the feet.
    fn crouch(&mut self) -> Result<()> {
        let (com, velocity) = self.robot.centre()?;
        let floor = self.leaps[self.next].from.y - self.robot.height;
        let low = Vec3::new(self.middle() - SIT, floor + LOW, 0.0);
        let rest = [Vec3::ZERO; 3];
        self.stage = Stage::Crouch {
            since: self.robot.time,
            body: Path::new(
                [com, velocity, Vec3::ZERO],
                [low, rest[0], START_PUSH],
                CROUCH,
            ),
            tilt: Path::new(self.pitch()?, rest, CROUCH),
        };
        self.glide = Some((self.robot.time, self.glide_over()));
        Ok(())
    }

    /// Even path of the trunk centre over the block tops, from here to rest after the leap.
    fn glide_over(&self) -> Path {
        let leap = self.leaps[self.next];
        let [here, there] = [self.next, self.next + 1].map(|i| self.blocks[i].2);
        let from = Vec3::new(self.robot.trunk_pose().position.x, here, 0.0);
        let to = Vec3::new(leap.mark.x + 2.0 * TRUNK + READY.x + AHEAD, there, 0.0);
        Path::new(
            [from, Vec3::X * CREEP, Vec3::ZERO],
            [to, Vec3::ZERO, Vec3::ZERO],
            CROUCH + PUSH + leap.flight + LANDING,
        )
    }

    /// Number and place of what the camera looks at: the walking robot, or the glide of a leap.
    fn aim(&self) -> (u32, Vec3) {
        let walk = 2 * self.next as u32;
        let (subject, at) = match self.glide {
            Some((since, path)) => (walk + 1, path.at(self.robot.time - since)[0]),
            None => {
                let x = self.robot.trunk_pose().position.x;
                (walk, Vec3::new(x, self.blocks[self.next].2, 0.0))
            }
        };
        (subject, at + AIM)
    }

    /// Body path from the present state to the planned take-off.
    fn push_off(&mut self) -> Result<()> {
        let leap = self.leaps[self.next];
        let (com, velocity) = self.robot.centre()?;
        self.tolls[self.next].work = self.robot.net_work;
        self.tolls[self.next].gain = self.robot.energy()?;
        let end = [leap.from, leap.velocity, END_PUSH];
        let body = Path::new([com, velocity, START_PUSH], end, PUSH);
        let level = [Vec3::ZERO, Vec3::Z * SPIN, Vec3::ZERO];
        let tilt = Path::new(self.pitch()?, level, PUSH);
        self.stage = Stage::Push {
            since: self.robot.time,
            body,
            tilt,
        };
        Ok(())
    }

    /// Body path from the touch-down state to rest over the feet.
    fn touch_down(&mut self, down: [bool; 4]) -> Result<()> {
        let leap = self.leaps[self.next];
        let (com, velocity) = self.robot.centre()?;
        let floor = leap.mark.y - ARRIVE;
        let rest = Vec3::new(self.middle() + AHEAD, floor, 0.0);
        self.stage = Stage::Land {
            since: self.robot.time,
            body: Path::new(
                [com, velocity, BRAKE],
                [rest, Vec3::ZERO, Vec3::ZERO],
                LANDING,
            ),
            down,
            tilt: Path::new(self.pitch()?, [Vec3::ZERO; 3], LANDING),
        };
        Ok(())
    }

    /// Follow the centre of mass and the angular momentum while no foot touches anything.
    fn watch(&mut self) -> Result<()> {
        let airborne = self.robot.legs.iter().all(|l| l.force == Vec3::ZERO);
        let (com, velocity) = self.robot.centre()?;
        let time = self.robot.time;
        if let Some(toll) = self.tolls.get_mut(self.next) {
            let part = match self.stage {
                Stage::Crouch { .. } | Stage::Push { .. } => Some(&mut toll.push),
                Stage::Fly { .. } => Some(&mut toll.air),
                Stage::Land { .. } => Some(&mut toll.land),
                _ => None,
            };
            if let Some(part) = part {
                *part = part.max(self.robot.strain);
            }
        }
        match self.stage {
            Stage::Fly { since, .. } if airborne => {
                let momentum = self.robot.momentum()?;
                if self.flights.len() <= self.next {
                    let planned = self.leaps[self.next].velocity;
                    let energy = self.robot.energy()?;
                    let toll = &mut self.tolls[self.next];
                    toll.work = self.robot.net_work - toll.work;
                    toll.gain = energy - toll.gain;
                    toll.speed_error = velocity - (planned - Vec3::Y * (GRAVITY * (time - since)));
                    self.flights.push(Flight {
                        time,
                        from: com,
                        velocity,
                        momentum,
                        trace: Vec::new(),
                        off_path: 0.0,
                        drift: 0.0,
                        lasted: 0.0,
                        miss: None,
                    });
                }
                let flight = &mut self.flights[self.next];
                let s = time - flight.time;
                let path = ballistic(flight.from, flight.velocity, s);
                flight.off_path = flight.off_path.max((com - path).length());
                flight.drift = flight.drift.max((momentum - flight.momentum).length());
                flight.lasted = s;
                flight.trace.push(com);
            }
            Stage::Land { .. } => {
                let leap = self.leaps[self.next];
                if let Some(flight) = self.flights.get_mut(self.next) {
                    let last = flight.trace.last().copied().unwrap_or(com);
                    flight
                        .miss
                        .get_or_insert_with(|| (last.x - leap.mark.x).hypot(last.z));
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl Scene for Leaper {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.advance()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (i, (from, to, top)) in self.blocks.into_iter().enumerate() {
            kit::rounded_box(
                canvas,
                Transform::from_translation(Vec3::new(0.5 * (from + to), 0.5 * top, 0.0)),
                Vec3::new(0.5 * (to - from), 0.5 * top, BLOCK_HALF),
                0.008,
                kit::PAINT,
                palette::mix(palette::SAND, palette::BRICK, 0.22 + 0.16 * i as f64),
            );
        }
        for leap in &self.leaps {
            let n = 26;
            for k in 0..=n {
                let p = leap.arc(leap.flight * k as f64 / n as f64);
                canvas.ball(p, 0.0065, palette::AMBER);
            }
            for leg in &self.robot.plan.legs {
                let floor = leap.mark.y - ARRIVE - self.robot.height;
                let pad = Vec3::new(
                    leap.mark.x + leg.points[1].x + TRUNK + READY.x,
                    floor,
                    leg.points[3].z,
                );
                canvas.cylinder(pad, pad + Vec3::Y * 0.003, 0.036, palette::AMBER);
            }
        }
        for flight in &self.flights {
            if flight.trace.len() > 1 {
                canvas.polyline(&flight.trace, 0.005, palette::TEAL);
            }
        }
        canvas.hero(|canvas| {
            quadruped_walk::draw_trunk(canvas, self.robot.trunk_pose());
            for i in 0..self.robot.legs.len() {
                quadruped_walk::draw_leg(canvas, &self.robot, i);
            }
        });
        for leg in &self.robot.legs {
            if leg.standing && leg.force.y > 1.0 {
                kit::arrow(
                    canvas,
                    leg.contact,
                    leg.force,
                    0.0016,
                    0.0045,
                    palette::LIME,
                );
            }
        }
        let (subject, aim) = self.aim();
        (canvas.subject, canvas.focus) = (subject, Some(aim));
        let i = self.next.min(self.leaps.len() - 1);
        let b = self.blocks;
        canvas.text(format!(
            "leap {}   gap {:.2} m, {:.0} cm up   robot 0.63 m long",
            i + 1,
            b[i + 1].0 - b[i].1,
            100.0 * (b[i + 1].2 - b[i].2)
        ));
        let flight = self.flights.get(i);
        canvas.text(format!(
            "flight   {} s   {} mm off a thrown ball   landing {} mm off the mark",
            reading(flight.map(|f| f.lasted), 4, 2),
            reading(flight.map(|f| 1e3 * f.off_path), 4, 1),
            reading(flight.and_then(|f| f.miss).map(|m| 1e3 * m), 4, 1)
        ));
        let toll = self.tolls[i];
        let [push, air, land] = [toll.push, toll.air, toll.land].map(|part| {
            if part > 0.0 {
                format!("{:2.0} %", 100.0 * part)
            } else {
                "  - ".into()
            }
        });
        let torque = |push: &str, air: &str, land: &str| {
            format!("torque   push {push}   air {air}   landing {land}   of the limit")
        };
        canvas.reserve([torque("100 %", "100 %", "100 %")]);
        canvas.text(torque(&push, &air, &land));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.robot.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.robot.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.robot.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let worst = |of: fn(&Flight) -> f64| {
            if self.flights.len() == self.leaps.len() {
                self.flights.iter().map(of).fold(0.0, f64::max)
            } else {
                f64::NAN
            }
        };
        let up = self.robot.trunk_pose().rotation * Vec3::Y;
        let last = self.blocks[2];
        let safe = (0..4)
            .filter(|&i| {
                let foot = self.robot.points(i)[3];
                (last.0..last.1).contains(&foot.x) && foot.y > last.2
            })
            .count();
        vec![
            Check::at_least("feet on the last block at the end", safe as f64, 4.0, ""),
            Check::at_most(
                "trunk tilt at the end",
                up.angle_between(Vec3::Y).to_degrees(),
                3.0,
                "deg",
            ),
            Check::at_most(
                "flight off the ballistic path from take-off",
                1e3 * worst(|f| f.off_path),
                3.0,
                "mm",
            ),
            Check::at_most(
                "angular momentum change in the air",
                1e3 * worst(|f| f.drift),
                5.0,
                "g m^2/s",
            ),
            Check::at_most(
                "landing off the mark",
                1e3 * worst(|f| f.miss.unwrap_or(f64::NAN)),
                40.0,
                "mm",
            ),
            Check::at_most(
                "take-off speed off the plan",
                self.tolls
                    .iter()
                    .map(|t| t.speed_error.length())
                    .fold(0.0, f64::max),
                0.05,
                "m/s",
            ),
            Check::at_most(
                "motor work in the push against energy gained",
                self.tolls
                    .iter()
                    .map(|t| 100.0 * (t.work / t.gain - 1.0).abs())
                    .fold(0.0, f64::max),
                5.0,
                "%",
            ),
            Check::at_most(
                "peak demanded torque / motor limit",
                self.robot.demand,
                1.0,
                "",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::follow::{CameraPath, Operator};
    use eframe::egui::{Pos2, Rect, pos2};

    /// Names of the checks that fail at the end of the scene.
    fn failures(mut scene: Leaper) -> Vec<String> {
        while scene.robot.time < SPEC.seconds {
            scene.advance().unwrap();
        }
        let checks = scene.checks().into_iter();
        checks.filter(|c| !c.pass()).map(|c| c.name).collect()
    }

    #[test]
    fn a_gap_beyond_the_legs_is_not_made() {
        let failed = failures(course::<true>().unwrap());
        for name in ["feet on the last block at the end", "landing off the mark"] {
            assert!(failed.iter().any(|f| f == name), "{failed:?}");
        }
    }

    #[test]
    fn weaker_motors_cannot_follow_the_plan() {
        let mut scene = course::<false>().unwrap();
        let limit = &mut scene.robot.plan.torque_limit;
        *limit = limit.map(|l| 0.7 * l);
        let failed = failures(scene);
        let name = "peak demanded torque / motor limit";
        assert!(failed.iter().any(|f| f == name), "{failed:?}");
    }

    /// Corners of the trunk with its sensor, and the joints and feet of all legs.
    fn outline(scene: &Leaper) -> Vec<Vec3> {
        let trunk = scene.robot.trunk_pose();
        let corners = (0..8).map(|i| {
            let side = |bit: usize, low: f64, high: f64| if i & bit == 0 { low } else { high };
            let corner = Vec3::new(
                side(1, -0.36, 0.36),
                side(2, -0.06, 0.15),
                side(4, -0.09, 0.09),
            );
            trunk.transform_point(corner)
        });
        corners
            .chain((0..4).flat_map(|leg| scene.robot.points(leg)))
            .collect()
    }

    #[test]
    fn the_camera_glides_and_keeps_the_robot_in_the_picture() {
        let picture = Rect::from_min_max(Pos2::ZERO, pos2(1920.0, 1080.0));
        let texts = [
            Rect::from_min_max(pos2(0.0, 0.0), pos2(895.0, 140.0)),
            Rect::from_min_max(pos2(0.0, 895.0), pos2(1020.0, 1080.0)),
            Rect::from_min_max(pos2(1615.0, 990.0), pos2(1920.0, 1080.0)),
        ];
        let mut scene = course::<false>().unwrap();
        let (mut operator, mut path) = (Operator::default(), CameraPath::new(1.0 / 30.0));
        for frame in 0..(30.0 * SPEC.seconds) as usize {
            let time = frame as f64 / 30.0;
            let mut canvas = Canvas::default();
            scene.draw(&mut canvas);
            let camera = operator.camera(&SPEC, &canvas, time, 1.0);
            path.add(&camera);
            for p in outline(&scene) {
                let (at, _) = camera.project(p, picture);
                assert!(picture.shrink(30.0).contains(at), "{at:?} at {time:.2} s");
                assert!(
                    !texts.iter().any(|t| t.expand(30.0).contains(at)),
                    "{at:?} at {time:.2} s"
                );
            }
            scene.step(1.0 / 30.0).unwrap();
        }
        assert!(!path.report().contains("WARNING"), "{}", path.report());
        println!("{}", path.report());
    }

    #[test]
    fn paths_meet_both_end_states() {
        let from = [
            Vec3::new(0.1, 0.3, 0.0),
            Vec3::new(0.5, -0.1, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
        ];
        let to = [
            Vec3::new(0.4, 0.33, 0.0),
            Vec3::new(1.8, 2.6, 0.0),
            Vec3::new(10.0, 14.0, 0.0),
        ];
        let path = Path::new(from, to, 0.5);
        for (t, state) in [(0.0, from), (0.5, to)] {
            for (a, b) in path.at(t).iter().zip(state) {
                assert!((*a - b).length() < 1e-9, "{a} {b}");
            }
        }
    }
}
