//! Row 1 of the great chain, left to right at the back: solid bodies.

use super::funnel;
use super::kit::{Kit, Look, free_box, slide, stuff};
use super::seesaw::{self, Seesaw};
use super::stairs::{self, Stairs};
use super::swing::{self, Swing};
use super::track::{self, Track};
use super::trampoline::Trampoline;
use super::wrecker::{self, Wrecker};
use crate::harness::prelude::*;
use molla_core::{Pack, Unpack};

/// Middle of the row in depth.
pub const DEPTH: f64 = -1.0;
/// Lowest point of the marble's middle in the loop.
const LOW: Vec3 = Vec3::new(1.0, 1.71, DEPTH - 0.5 * track::SHIFT);
/// First swinging ball, seen from the end of the marble's track. It hangs where the flying marble meets its
/// middle: hit from above, it threw the marble up into the way of its strings.
const SWING: Vec3 = Vec3::new(0.36, 0.07, 0.0);

/// What has to happen, in this order; each number is the stage it belongs to.
pub const EVENTS: [(usize, &str); 9] = [
    (1, "marble through the loop"),
    (2, "last swinging ball leaves"),
    (3, "first domino falls"),
    (3, "last domino falls"),
    (4, "ball is thrown"),
    (5, "ball bounces off the cloth"),
    (6, "gate lets the wrecking ball go"),
    (7, "wrecking ball hits the wall"),
    (8, "trough tips"),
];

/// Lean at which a domino counts as tipping: past it, it falls by itself (rad).
const TIPS: f64 = 0.25;
/// Middle of the cloth and its turn, and hinge of the cup's lever (x and y; z is the ball's).
const CLOTH: [f64; 2] = [5.12, 1.64];
const TILT: f64 = -0.10;
const LEVER: [f64; 2] = [6.07, 1.50];

pub struct Row1 {
    kit: Kit,
    pub track: Track,
    pub swing: Swing,
    pub stairs: Stairs,
    pub seesaw: Seesaw,
    pub cloth: Trampoline,
    pub wrecker: Wrecker,
    funnel: BodyHandle,
    /// Where the dominoes stand.
    steps: Vec<Vec3>,
    held: Vec3,
    /// The cloth has thrown the ball back.
    bounced: bool,
    seat: Vec3,
    hanging: Vec3,
    /// Highest point of the thrown ball so far.
    pub highest: f64,
}

/// What is missing in a counter-test; of the swinging balls the middle one weighs ten thousand times as much.
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Without {
    pub marble: bool,
    pub swing: bool,
    pub stairs: bool,
}

impl Row1 {
    pub fn add(world: &mut RigidWorld, without: Without, drop: f64) -> Result<Self> {
        let mut kit = Kit::default();
        let track = Track::add(&mut kit, world, LOW, drop)?;
        let first = track.end + SWING;
        let swing = swing::add(&mut kit, world, first)?;
        let hanging = swing::last(first);
        let foot = hanging + Vec3::new(swing::RADIUS + 0.03, -0.05, 0.0);
        let stairs = stairs::add(&mut kit, world, foot)?;
        let pivot = seesaw::pivot(stairs.edge, stairs.tallest);
        let seesaw = seesaw::add(&mut kit, world, pivot)?;
        for (missing, body) in [
            (without.marble, track.marble),
            (without.stairs, stairs.tiles[4]),
        ] {
            if missing {
                world.scene.remove_body(body)?;
            }
        }
        if without.swing {
            let middle = swing.balls[swing::COUNT / 2];
            let mut heavy = world.scene.body_mass_properties(middle)?;
            heavy.mass *= 1e4;
            heavy.inertia *= 1e4;
            world.scene.set_body_mass_properties(middle, heavy)?;
        }
        let stand = rigid::fixed(world, Transform::IDENTITY)?;
        let back = DEPTH - 0.18;
        let steel = stuff(0.5, palette::STEEL);
        let mut post = |world: &mut RigidWorld, x: f64, holds: &[(f64, f64)], on: &[BodyHandle]| {
            let top = holds.iter().map(|h| h.0).fold(0.0, f64::max) + 0.012;
            let points = vec![Vec3::new(x, 0.0, back), Vec3::new(x, top, back)];
            kit.rod(world, stand, points, 0.012, steel)?;
            for &(y, front) in holds {
                let points = vec![Vec3::new(x, y, back), Vec3::new(x, y, front)];
                kit.show(stand, points, 0.007, palette::STEEL);
                kit.bears(on);
            }
            Ok::<(), Box<dyn std::error::Error>>(())
        };
        let (near, far) = (LOW.z + 0.03, track.end.z + 0.03);
        for part in [0.12, 0.7] {
            let hold = track.under(part);
            post(world, hold.x, &[(hold.y, near)], &[])?;
        }
        let loops = [(LOW.y - 0.0476, far), (LOW.y + track::OVER, far)];
        post(world, LOW.x, &loops, &[])?;
        let bar = first.y + swing::STRING;
        for x in [first.x - 0.07, hanging.x + 0.07] {
            post(world, x, &[(bar, first.z + 0.06)], &swing.balls)?;
        }
        for tile in [1, 5, 9] {
            let at = world.scene.body_pose(stairs.tiles[tile])?.position;
            let low = stairs.floor[tile] - 0.037;
            post(world, at.x, &[(low, at.z + 0.07)], &[])?;
        }
        let board = [seesaw.board];
        post(world, pivot.x, &[(pivot.y, pivot.z + 0.07)], &board)?;
        let stop = seesaw::stop(pivot);
        post(world, stop.x, &[(stop.y, stop.z)], &board)?;
        let seat = world.scene.body_pose(seesaw.ball)?.position;
        let at = |[x, y]: [f64; 2]| Vec3::new(x, y, seat.z);
        let radius = seesaw::BALL;
        let cloth = Trampoline::add(&mut kit, world, at(CLOTH), TILT, seesaw.ball, radius)?;
        let wrecker = wrecker::add(&mut kit, world, at(LEVER))?;
        let funnel = funnel::add(&mut kit, world, wrecker::cup(at(LEVER)))?;
        let held = world.scene.body_pose(wrecker.ball)?.position;
        let step = |&tile: &BodyHandle| world.scene.body_pose(tile).map(|p| p.position);
        let steps = stairs.tiles.iter().filter_map(|t| step(t).ok()).collect();
        Ok(Self {
            kit,
            track,
            swing,
            stairs,
            seesaw,
            cloth,
            wrecker,
            funnel,
            steps,
            held,
            bounced: false,
            seat,
            hanging,
            highest: seat.y,
        })
    }

    /// Moves `world` and the cloth on by `h`.
    /// `look` sees the world after every small step in it, with the time since the start.
    pub fn step(&mut self, world: &mut RigidWorld, h: f64, look: &mut Look<'_>) -> Result<()> {
        if self.cloth.wants(world) {
            return self.cloth.step(world, h, look);
        }
        self.cloth.settle(world, h)?;
        let stepped = world.step(h);
        self.cloth.settled(world)?;
        stepped?;
        look(world, h)
    }

    /// What the row knows besides the bodies in the world.
    pub fn save(&self) -> Result<Vec<u8>> {
        let mut pack = Pack::new();
        pack.flag(self.bounced);
        pack.reals(&[self.highest, self.track.passed, self.track.reserve]);
        pack.bytes(&self.cloth.save()?);
        Ok(pack.finish())
    }

    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut saved = Unpack::new(saved);
        self.bounced = saved.flag()?;
        [self.highest, self.track.passed, self.track.reserve] = saved.reals()?;
        self.cloth.restore(saved.bytes()?)?;
        saved.end()?;
        Ok(())
    }

    /// Gate of 1.5 kg on the trough's lever, in place of the silo's.
    pub fn stand_in(&mut self, world: &mut RigidWorld) -> Result<BodyHandle> {
        let pose = Transform::from_translation(self.wrecker.tip + Vec3::Y * 0.0405);
        let half = Vec3::new(0.03, 0.03, 0.05);
        let look = stuff(0.1, palette::GRAPHITE);
        let gate = free_box(&mut self.kit, world, pose, half, 1.5, look)?;
        let stand = rigid::fixed(world, Transform::IDENTITY)?;
        for side in [-0.056, 0.056] {
            let top = pose.position + Vec3::new(0.0, 0.32, side);
            let rail = vec![top.with_y(0.0), top];
            self.kit.show(stand, rail, 0.005, palette::STEEL);
            self.kit.bears(&[gate]);
        }
        slide(world, gate, Vec3::Y, [0.0, 0.3])?;
        Ok(gate)
    }

    #[cfg(test)]
    pub fn bounced(&self) -> bool {
        self.bounced
    }

    /// Reads the bodies after a step.
    pub fn follow(&mut self, world: &RigidWorld) -> Result<()> {
        if world.scene.body_pose(self.track.marble).is_ok() {
            self.track.follow(world)?;
        }
        let ball = world.scene.body_pose(self.seesaw.ball)?.position;
        self.highest = self.highest.max(ball.y);
        let rises = world.scene.body_velocity(self.seesaw.ball)?.linear.y > 1.0;
        self.bounced |= rises && ball.x > CLOTH[0] - 0.15;
        Ok(())
    }

    /// Whether the ball is in the cloth or less than its own width away from it.
    pub fn at_the_cloth(&self, world: &RigidWorld) -> bool {
        world.scene.body_pose(self.seesaw.ball).is_ok_and(|p| {
            let from = p.position - Vec3::new(CLOTH[0], CLOTH[1], self.seat.z);
            from.x.abs() < 0.2 && (-0.15..0.11).contains(&from.y)
        })
    }

    /// Whether the thrown ball is below the funnel's upper edge.
    pub fn in_the_funnel(&self, world: &RigidWorld) -> bool {
        let edge = wrecker::cup(Vec3::new(LEVER[0], LEVER[1], 0.0)).y + funnel::TALL;
        world
            .scene
            .body_pose(self.seesaw.ball)
            .is_ok_and(|p| p.position.x > CLOTH[0] + 0.3 && p.position.y < edge)
    }

    /// Where the action of `stage` is.
    pub fn focus(&self, world: &RigidWorld, stage: usize) -> Result<Vec3> {
        let at = |body| world.scene.body_pose(body).map(|p| p.position);
        Ok(match stage {
            1 => at(self.track.marble)?.lerp(LOW + Vec3::Y * track::LOOP, 0.5),
            2 => self.hanging + Vec3::new(-0.15, 0.12, 0.0),
            3 => {
                let last = self.steps.len() - 1;
                let front = self.stairs.front(world).min(last as f64);
                let k = (front as usize).min(last - 1);
                self.steps[k].lerp(self.steps[k + 1], front - k as f64)
            }
            5 => at(self.seesaw.ball)?.lerp(Vec3::new(CLOTH[0], CLOTH[1], self.seat.z), 0.95),
            6 => at(self.seesaw.ball)?.lerp(self.held, 0.4),
            7 => at(self.wrecker.ball)?.lerp(self.wrecker.foot, 0.65),
            8 => {
                // Middle of the bricks, those on the floor counted as if they lay in the trough.
                let low = at(self.wrecker.trough)?.y;
                let bricks = &self.wrecker.bricks;
                let mut middle = Vec3::ZERO;
                for &brick in bricks {
                    let p = at(brick)?;
                    middle += p.with_y(p.y.max(low)) / bricks.len() as f64;
                }
                middle.lerp(self.wrecker.tip, 0.25)
            }
            _ => {
                let board = at(self.seesaw.board)?;
                let ball = at(self.seesaw.ball)?;
                board.lerp(self.seat, 0.5).lerp(ball, 0.3) + Vec3::Y * 0.12
            }
        })
    }

    /// Gives the row's parts the names that [`expected`] uses.
    pub fn name(&self, seen: &mut Touches) {
        seen.name(self.track.marble, "marble");
        for (i, &ball) in self.swing.balls.iter().enumerate() {
            seen.name(ball, format!("ball {}", i + 1));
        }
        for (i, &tile) in self.stairs.tiles.iter().enumerate() {
            seen.name(tile, format!("domino {}", i + 1));
        }
        seen.name(self.seesaw.board, "seesaw");
        seen.name(self.seesaw.ball, "thrown ball");
        seen.name(self.funnel, "funnel");
        seen.name(self.wrecker.lever, "lever");
        seen.name(self.wrecker.gate, "gate");
        seen.name(self.wrecker.ball, "wrecking ball");
        for &brick in &self.wrecker.bricks {
            seen.name(brick, "wall");
        }
        seen.name(self.wrecker.trough, "trough");
    }

    /// Notes what the row did in the step that ended at `time`, besides the touches of bodies.
    pub fn note(&self, world: &RigidWorld, seen: &mut Touches, time: f64) {
        let pushes = self.cloth.wants(world) && self.cloth.pushes();
        if pushes {
            seen.touch("cloth", "thrown ball", time);
        }
        seen.state("ball in the cloth", pushes, time);
    }

    /// Whether each of the row's events has happened by now.

    pub fn happened(&self, world: &RigidWorld) -> [bool; EVENTS.len()] {
        let at = |body| world.scene.body_pose(body).map(|p| p.position);
        let last = at(self.swing.balls[swing::COUNT - 1]);
        let ball = at(self.seesaw.ball).ok();
        let fallen = self.stairs.fallen(world, TIPS);
        let end = self.stairs.tiles[stairs::COUNT - 1];
        let swung = at(self.wrecker.ball).map_or(0.0, |p| (p - self.held).length());
        let turn = world.scene.body_pose(self.wrecker.trough);
        let turn = turn.map_or(0.0, |p| (p.rotation * Vec3::X).y);
        let leans = world.scene.body_pose(end).map(|p| (p.rotation * Vec3::Y).y);
        [
            self.track.passed > 6.0,
            last.is_ok_and(|p| (p - self.hanging).length() > 0.01),
            fallen > 0,
            leans.is_ok_and(|up| up < 0.98),
            ball.is_some_and(|p| (p - self.seat).length() > 0.05),
            self.bounced && ball.is_some_and(|p| p.x > CLOTH[0] + 0.3),
            swung > 0.02,
            swung > wrecker::WAY,
            turn > 0.05,
        ]
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        self.kit.draw(world, canvas);
        self.cloth.draw(canvas);
    }
}

/// What sets off what in stages 1 to 8, as planned.
pub fn expected() -> Vec<Link> {
    let mut list = vec![Link::starts("marble"), Link::hits("marble", "ball 1")];
    for i in 1..swing::COUNT {
        list.push(Link::hits(&format!("ball {i}"), &format!("ball {}", i + 1)));
    }
    let last = format!("ball {}", swing::COUNT);
    list.push(Link::hits(&last, "domino 1"));
    for i in 1..stairs::COUNT {
        let next = format!("domino {}", i + 1);
        list.push(Link::hits(&format!("domino {i}"), &next));
    }
    let last = format!("domino {}", stairs::COUNT);
    list.extend([
        Link::hits(&last, "seesaw"),
        Link::after("seesaw", "thrown ball"),
        Link::turns("ball in the cloth", true),
        Link::turns("ball in the cloth", false),
        Link::hits("thrown ball", "lever"),
        Link::hits("lever", "gate"),
        Link::after("gate", "wrecking ball"),
        Link::hits("wrecking ball", "wall"),
        Link::hits("wall", "trough"),
        Link::hits("trough", "silo gate"),
    ]);
    list
}

#[cfg(test)]
mod tests {

    use super::*;

    const H: f64 = 1.0 / 300.0;

    /// Runs the row for nine seconds: when each event happened, and the row at the end.
    fn run(without: Without, drop: f64) -> ([Option<f64>; EVENTS.len()], Row1) {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5).unwrap();
        let mut row = Row1::add(&mut world, without, drop).unwrap();
        let mut events = [None; EVENTS.len()];
        for step in 1..=2700 {
            row.step(&mut world, H, &mut |_, _| Ok(())).unwrap();
            row.follow(&world).unwrap();
            if events[4].is_some() && events[6].is_none() && step % 6 == 0 {
                let at = world.scene.body_pose(row.seesaw.ball).unwrap().position;
                let v = world.scene.body_velocity(row.seesaw.ball).unwrap().linear;
                println!(
                    "thrown ball {:.3} s at {at:.3} speed {v:.2}",
                    f64::from(step) * H
                );
            }
            for (event, now) in events.iter_mut().zip(row.happened(&world)) {
                if now && event.is_none() {
                    *event = Some(f64::from(step) * H);
                }
            }
        }
        println!(
            "drop {drop}: {events:?}, loop {:.3} with {:.2} of the least speed squared, thrown {:.3} m",
            row.track.passed,
            row.track.reserve,
            row.highest - row.seat.y
        );
        (events, row)
    }

    /// Runs the row with the stand-in for the silo's gate and watches it; at `nudge` (s) a hand
    /// tips the domino in the middle.
    fn watched(nudge: Option<f64>) -> Touches {
        let mut nudge = nudge;
        watched_with(|row, world, time| {
            if nudge.is_some_and(|at| time >= at) {
                nudge = None;
                let tile = row.stairs.tiles[stairs::COUNT / 2 - 1];
                let push = SpatialVector::new(Vec3::X * 0.1, Vec3::Z * -4.0);
                world.scene.set_body_velocity(tile, push).unwrap();
            }
        })
    }

    /// Runs the row with the stand-in for the silo's gate and watches it; `meddle` sees it before
    /// every step.
    fn watched_with(meddle: impl FnMut(&Row1, &mut RigidWorld, f64)) -> Touches {
        watched_from(track::DROP, meddle)
    }

    /// The same with the marble let go at `drop`.
    fn watched_from(drop: f64, mut meddle: impl FnMut(&Row1, &mut RigidWorld, f64)) -> Touches {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5).unwrap();
        let mut row = Row1::add(&mut world, Without::default(), drop).unwrap();
        let gate = row.stand_in(&mut world).unwrap();
        let mut seen = Touches::default();
        row.name(&mut seen);
        seen.name(gate, "silo gate");
        for step in 1..=2400 {
            let time = f64::from(step) * H;
            meddle(&row, &mut world, time);
            let mut look = |world: &RigidWorld, part: f64| seen.watch(world, time - H + part);
            row.step(&mut world, H, &mut look).unwrap();
            row.note(&world, &mut seen, time);
        }
        seen
    }

    /// Every part lies still until the one before it touches it or lets it go.
    #[test]
    fn each_part_waits_for_the_one_before() {
        let seen = watched(None);
        println!("{}", seen.story());
        let faults = seen.faults(&expected());
        assert!(faults.is_empty(), "{faults:#?}");
        let ball: Vec<&str> = seen.touches_of("thrown ball").iter().map(|t| t.1).collect();
        assert_eq!(ball.first(), Some(&"cloth"));
        let lever = ball.iter().position(|&by| by == "lever").unwrap();
        assert!(
            ball[1..lever].iter().all(|&by| by == "funnel"),
            "the ball touches {ball:?}"
        );
    }

    /// How much the last domino's speed scatters when the stages before it are shifted, and how far beside
    /// the funnel's middle the thrown ball comes down for that and for a shifted domino.
    #[test]
    #[ignore = "a probe, run by hand"]
    fn scatter_of_the_throw() {
        type Pick = fn(&Row1) -> BodyHandle;
        let last: Pick = |r| r.stairs.tiles[stairs::COUNT - 1];
        let base = watched(None);
        let first = |part: &str, by: &str| {
            let touches = base.touches_of(part);
            touches.iter().find(|t| t.1 == by).expect("a touch").0
        };
        let hit = first("seesaw", &format!("domino {}", stairs::COUNT)) - 0.03;
        let marble = first("ball 1", "marble") - 0.03;
        let ball = first("domino 1", "ball 5") - 0.007;
        let mut cases: Vec<(&str, f64, f64, f64, Pick, f64)> = vec![
            ("as planned", 0.0, hit, 1.0, last, 0.0),
            ("marble 1 cm lower", -0.01, hit, 1.0, last, 0.0),
            ("marble 1 cm higher", 0.01, hit, 1.0, last, 0.0),
            ("marble", 0.0, marble, 0.9, |r| r.track.marble, 0.0),
            ("marble", 0.0, marble, 1.1, |r| r.track.marble, 0.0),
            ("last ball", 0.0, ball, 0.9, |r| r.swing.balls[4], 0.0),
            ("last ball", 0.0, ball, 1.1, |r| r.swing.balls[4], 0.0),
            ("last domino aside", 0.0, hit, 1.0, last, 0.03),
        ];
        for share in [0.9, 0.95, 0.98, 1.02, 1.05, 1.1] {
            cases.push(("last domino", 0.0, hit, share, last, 0.0));
        }
        std::thread::scope(|scope| {
            for part in cases.chunks(4.max(cases.len() / 4)) {
                scope.spawn(move || {
                    for &(what, drop, at, share, pick, aside) in part {
                        let (mut open, mut speed) = (true, f64::NAN);
                        let mut low = f64::NAN;
                        let foot = wrecker::cup(Vec3::new(LEVER[0], LEVER[1], DEPTH));
                        watched_from(track::DROP + drop, |row, world, time| {
                            if open && time >= at {
                                open = false;
                                let body = pick(row);
                                let mut v = world.scene.body_velocity(body).unwrap();
                                v.linear = v.linear * share + Vec3::Z * aside;
                                v.angular *= share;
                                world.scene.set_body_velocity(body, v).unwrap();
                            }
                            // The last domino's speed when it leans by 1 rad, short of the seesaw.
                            let tile = row.stairs.tiles[stairs::COUNT - 1];
                            let up = world.scene.body_pose(tile).unwrap().rotation * Vec3::Y;
                            if speed.is_nan() && up.y < 1.0_f64.cos() {
                                speed = world.scene.body_velocity(tile).unwrap().angular.length();
                            }
                            let p = world.scene.body_pose(row.seesaw.ball).unwrap().position;
                            let v = world.scene.body_velocity(row.seesaw.ball).unwrap().linear;
                            if low.is_nan() && v.y < 0.0 && p.x > CLOTH[0] + 0.2 && p.y < foot.y + funnel::TALL {
                                low = p.x - foot.x;
                                println!("THROW {what}, {drop:+.2} m, {share} of the speed: {:.1} mm along the row from the funnel's middle", 1e3 * low);
                            }
                        });
                        println!("DOMINO {what}, {drop:+.2} m, {share} of the speed: {speed:.4} rad/s at a lean of 1 rad");
                    }
                });
            }
        });
    }

    /// Every hand-over of the row three times: as it is, and with what sets it off a tenth faster or
    /// slower and about 1 mm off to the side.
    #[test]
    #[ignore]
    fn three_starts_for_every_stage() {
        let list = expected();
        let base = watched(None);
        let first = |part: &str, by: &str| {
            let touches = base.touches_of(part);
            touches.iter().find(|t| t.1 == by).expect("a touch").0
        };
        type Pick = fn(&Row1) -> BodyHandle;
        let last = format!("domino {}", stairs::COUNT);
        let cases: [(usize, f64, Pick); 6] = [
            (2, first("ball 1", "marble") - 0.03, |r| r.track.marble),
            (3, first("domino 1", "ball 5") - 0.007, |r| r.swing.balls[4]),
            (4, first("seesaw", &last) - 0.03, |r| {
                r.stairs.tiles[stairs::COUNT - 1]
            }),
            (5, first("thrown ball", "cloth") - 0.03, |r| r.seesaw.ball),
            (6, first("thrown ball", "lever") - 0.03, |r| r.seesaw.ball),
            (7, first("wall", "wrecking ball") - 0.03, |r| r.wrecker.ball),
        ];
        let mut bad = Vec::new();
        // One stage by itself with ONLY=4.
        let only = std::env::var("ONLY")
            .ok()
            .and_then(|n| n.parse::<usize>().ok());
        let wanted = |stage: usize| only.is_none_or(|n| n == stage);
        for off in [-0.01, 0.01].into_iter().filter(|_| wanted(1)) {
            let seen = watched_from(track::DROP + off, |_, _, _| {});
            let faults = seen.faults(&list);
            println!("SCATTER stage 1, marble {off} m higher: {faults:?}");
            if !faults.is_empty() {
                bad.push((1, off));
            }
        }
        for (stage, at, pick) in cases.into_iter().filter(|c| wanted(c.0)) {
            for share in [0.9, 1.1] {
                let mut open = true;
                let seen = watched_with(|row, world, time| {
                    if open && time >= at {
                        open = false;
                        let body = pick(row);
                        let mut v = world.scene.body_velocity(body).unwrap();
                        v.linear = v.linear * share + Vec3::Z * (0.3 * (share - 0.9) - 0.03);
                        v.angular *= share;
                        world.scene.set_body_velocity(body, v).unwrap();
                    }
                });
                let faults = seen.faults(&list);
                println!("SCATTER stage {stage}, {share} of the speed: {faults:?}");
                if !faults.is_empty() {
                    bad.push((stage, share));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// The last domino falls up to a tenth slower or faster, straight and pushed to both sides: everything
    /// after it still goes off in order.
    #[test]
    #[ignore = "twelve runs of the row"]
    fn a_tenth_on_the_last_domino_is_no_matter() {
        let list = expected();
        let base = watched(None);
        let last = format!("domino {}", stairs::COUNT);
        let touches = base.touches_of("seesaw");
        let hit = touches.iter().find(|t| t.1 == last).expect("a touch").0 - 0.03;
        let mut cases = Vec::new();
        for share in [0.9, 0.95, 1.05, 1.1] {
            for aside in [0.0, -0.03, 0.03] {
                cases.push((share, aside));
            }
        }
        let foot = wrecker::cup(Vec3::new(LEVER[0], LEVER[1], DEPTH));
        let list = &list;
        let run = move |(share, aside): (f64, f64)| {
            let mut open = true;
            let (mut low, mut far) = (f64::NAN, f64::NEG_INFINITY);
            let seen = watched_with(|row, world, time| {
                if open && time >= hit {
                    open = false;
                    let body = row.stairs.tiles[stairs::COUNT - 1];
                    let mut v = world.scene.body_velocity(body).unwrap();
                    v.linear = v.linear * share + Vec3::Z * aside;
                    v.angular *= share;
                    world.scene.set_body_velocity(body, v).unwrap();
                }
                let p = world.scene.body_pose(row.seesaw.ball).unwrap().position;
                let v = world.scene.body_velocity(row.seesaw.ball).unwrap().linear;
                let above = p.y > foot.y + funnel::TALL;
                if above {
                    far = far.max(p.x + seesaw::BALL - foot.x);
                } else if low.is_nan() && v.y < 0.0 && p.x > CLOTH[0] + 0.2 {
                    low = p.x - foot.x;
                }
            });
            let faults = seen.faults(list);
            let wall = seen.touches_of("wall");
            let hits = wall.iter().find(|t| t.1 == "wrecking ball");
            let free = hits.map_or(f64::NAN, |t| t.0);
            println!(
                "TENTH domino {share}, aside {aside:+} m/s: ball {:.1} mm from the funnel's middle, front edge at most {:.1} mm, wall hit at {free:.3} s, faults {faults:?}",
                1e3 * low,
                1e3 * far
            );
            faults.is_empty()
        };
        let bad: Vec<(f64, f64)> = std::thread::scope(|scope| {
            let runs: Vec<_> = cases
                .chunks(3)
                .map(|part| {
                    scope.spawn(move || {
                        let part = part.iter().copied();
                        part.filter(|&case| !run(case)).collect::<Vec<_>>()
                    })
                })
                .collect();
            runs.into_iter().flat_map(|r| r.join().unwrap()).collect()
        });
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// The row as planned: every touch, the last domino's speed, where the thrown ball comes down, and that
    /// nothing passes through a post, a string or a weight that is only drawn.
    #[test]
    #[ignore = "part of the check of drawn parts"]
    fn nothing_passes_through_a_drawn_part() {
        let mut gaps = super::super::gaps::Gaps::default();
        let (mut speed, mut low) = (f64::NAN, f64::NAN);
        let foot = wrecker::cup(Vec3::new(LEVER[0], LEVER[1], DEPTH));
        let seen = watched_from(track::DROP, |row, world, time| {
            gaps.watch(&[&row.kit], world, time).unwrap();
            let tile = row.stairs.tiles[stairs::COUNT - 1];
            let up = world.scene.body_pose(tile).unwrap().rotation * Vec3::Y;
            if speed.is_nan() && up.y < 1.0_f64.cos() {
                speed = world.scene.body_velocity(tile).unwrap().angular.length();
            }
            let p = world.scene.body_pose(row.seesaw.ball).unwrap().position;
            let v = world.scene.body_velocity(row.seesaw.ball).unwrap().linear;
            let near = p.x > CLOTH[0] + 0.2 && p.y < foot.y + funnel::TALL;
            if low.is_nan() && v.y < 0.0 && near {
                low = p.x - foot.x;
            }
        });
        println!("{}", seen.story());
        let place = 1e3 * low;
        println!(
            "PLANNED last domino {speed:.4} rad/s, ball {place:.1} mm from the funnel's middle"
        );
        gaps.tell("row 1");
        let faults = seen.faults(&expected());
        assert!(faults.is_empty(), "{faults:#?}");
        assert!(gaps.closer(0.01).iter().all(|n| n.0 > 0.0));
    }

    /// A domino nudged by hand long before its turn, or just before it, is noticed.
    #[test]
    fn a_nudged_domino_is_noticed() {
        let turn = watched(None).touches_of("domino 6")[0].0;
        for at in [0.5, turn - 0.03] {
            let faults = watched(Some(at)).faults(&expected());
            println!("nudged at {at:.3} s, its turn is at {turn:.3} s: {faults:#?}");
            assert!(faults.iter().any(|f| f.contains("domino 6")));
        }
    }

    #[test]
    fn every_part_sets_off_the_next() {
        let (events, row) = run(Without::default(), track::DROP);
        let times: Vec<f64> = events.iter().flatten().copied().collect();
        assert_eq!(times.len(), EVENTS.len());
        assert!(times.is_sorted());
        assert!(row.track.reserve > 1.5, "{}", row.track.reserve);
        assert!(row.highest - row.seat.y > 0.4);
    }

    /// The marble still gets through the loop with two thirds of its height.
    #[test]
    fn two_thirds_of_the_height_are_enough() {
        let (events, _) = run(Without::default(), track::DROP / 1.5);
        assert!(events.iter().all(Option::is_some), "{events:?}");
    }

    /// Without one part the chain stops there.
    #[test]
    fn a_missing_part_stops_the_chain() {
        let none = Without::default();
        for (without, reached) in [
            (
                Without {
                    marble: true,
                    ..none
                },
                0,
            ),
            (
                Without {
                    swing: true,
                    ..none
                },
                1,
            ),
            (
                Without {
                    stairs: true,
                    ..none
                },
                3,
            ),
        ] {
            let (events, _) = run(without, track::DROP);
            let count = events.iter().filter(|e| e.is_some()).count();
            assert_eq!(count, reached, "{events:?}");
        }
    }

    /// The last domino presses the seesaw's short arm down to its stop and holds it there as long as it
    /// leans on it, and the ball gets its speed from the cup meanwhile. Prints the throw every 0.02 s.
    #[test]
    fn the_domino_throws_the_ball_and_holds_the_seesaw_down() {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5).unwrap();
        let row = Row1::add(&mut world, Without::default(), track::DROP).unwrap();
        let (board, ball, stop) = (row.seesaw.board, row.seesaw.ball, row.seesaw.stop);
        let tile = row.stairs.tiles[stairs::COUNT - 1];
        let mut left = None;
        let mut furthest: f64 = 0.0;
        println!(
            "time, lean of the cup side, turn speed, ball height, ball speed, N s domino-arm, ball-cup, arm-stop"
        );
        let mut sums = [0.0; 3];
        for step in 1..=1110 {
            world.step(H).unwrap();
            let mut pushes = [0.0; 3];
            for pair in world.contact_pairs() {
                let push: f64 = pair.points.iter().map(|p| p.normal_impulse).sum();
                for (k, other) in [tile, ball, stop].into_iter().enumerate() {
                    if pair.bodies.contains(&Some(board)) && pair.bodies.contains(&Some(other)) {
                        pushes[k] += push;
                    }
                }
            }
            for k in 0..3 {
                sums[k] += pushes[k];
            }
            let turned = world.scene.body_pose(board).unwrap().rotation * Vec3::X;
            let turned = turned.y.atan2(turned.x);
            let spin = world.scene.body_velocity(board).unwrap().angular.z;
            let at = world.scene.body_pose(ball).unwrap().position;
            let v = world.scene.body_velocity(ball).unwrap().linear;
            let time = f64::from(step) * H;
            furthest = furthest.max(turned);
            if left.is_none() && furthest > 0.5 * seesaw::TURN && pushes[1] == 0.0 {
                left = Some((time, turned, v));
            }
            if time > 2.895 && step % 6 == 0 {
                println!(
                    "{time:.2}  {:6.1} deg  {spin:6.2} rad/s  {:.3} m  {:.2} m/s ({:.2}, {:.2})  {:.4}  {:.4}  {:.4}",
                    (seesaw::LEAN - turned).to_degrees(),
                    at.y,
                    v.length(),
                    v.x,
                    v.y,
                    sums[0],
                    sums[1],
                    sums[2]
                );
                sums = [0.0; 3];
            }
            if left.is_some() && pushes[0] > 0.0 {
                assert!(
                    turned > seesaw::TURN - 0.02,
                    "falls back to {turned} at {time} s"
                );
            }
        }
        let (time, turned, v) = left.expect("the ball leaves the cup");
        println!("the ball leaves the cup at {time:.3} s, turned {turned:.3}, with {v:.2} m/s");
        assert!(v.y > 1.5);
    }

    /// Highest point of the thrown ball and its speed along the row, as measured in the whole row.
    const APEX: [f64; 2] = [4.782, 1.966];
    const ALONG: f64 = 1.37;

    /// Lets the ball fall from the top of its flight, `off` (m) beside it and with `share` of its
    /// speed: whether it lifts the gate, and its place at the height of the funnel's upper edge.
    fn catch(off: [f64; 2], share: f64) -> (bool, f64) {
        caught(off, share, 0.0, 0.12)
    }

    /// The same with a speed `aside` (m/s) and a ball of `mass`.
    fn caught(off: [f64; 2], share: f64, aside: f64, mass: f64) -> (bool, f64) {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let mut kit = Kit::default();
        let at = |[x, y]: [f64; 2]| Vec3::new(x, y, DEPTH);
        let steel = super::super::kit::stuff(0.5, palette::AMBER);
        let start = at([APEX[0] + off[0], APEX[1] + off[1]]);
        let radius = seesaw::BALL;
        let ball =
            super::super::kit::free_ball(&mut kit, &mut world, start, radius, mass, steel).unwrap();
        let mut twist = world.scene.body_velocity(ball).unwrap();
        twist.linear.x = share * ALONG;
        twist.linear.z = aside;
        world.scene.set_body_velocity(ball, twist).unwrap();
        let mut cloth =
            Trampoline::add(&mut kit, &mut world, at(CLOTH), TILT, ball, radius).unwrap();
        let wrecker = wrecker::add(&mut kit, &mut world, at(LEVER)).unwrap();
        let foot = wrecker::cup(at(LEVER));
        funnel::add(&mut kit, &mut world, foot).unwrap();
        let held = world.scene.body_pose(wrecker.ball).unwrap().position;
        let mut crossed = f64::NAN;
        let mut free = f64::NAN;
        let trace = std::env::var_os("TRACE").is_some();
        // Long enough for a ball that runs round in the funnel for half a second before it is in the cup.
        for step in 0..900 {
            if cloth.wants(&world) {
                cloth.step(&mut world, H, &mut |_, _| Ok(())).unwrap();
            } else {
                cloth.settle(&mut world, H).unwrap();
                world.step(H).unwrap();
                cloth.settled(&mut world).unwrap();
            }
            let p = world.scene.body_pose(ball).unwrap().position;
            let v = world.scene.body_velocity(ball).unwrap();
            let down = v.linear.y < 0.0;
            if trace && p.x > CLOTH[0] {
                // Energy for each kilogram of the ball: way, spin and height above the cup.
                let spin = 0.2 * radius * radius * v.angular.length_squared();
                let energy = 0.5 * v.linear.length_squared() + spin + 9.81 * (p.y - foot.y);
                println!(
                    "PATH {share} {aside} {mass}: {:.4} s at {:.4} speed {:.3} spin {:.1}, {energy:.4} J/kg",
                    f64::from(step) * H,
                    p - foot,
                    v.linear,
                    v.angular
                );
                for pair in world.contact_pairs() {
                    let push = pair.points.iter().map(|p| p.normal_impulse).sum::<f64>();
                    if push > 1e-3 && pair.bodies.contains(&Some(ball)) {
                        println!(
                            "TOUCH {share} {aside} {mass}: {:?} normal {:.3} push {push:.4}",
                            pair.bodies, pair.normal
                        );
                    }
                }
            }
            if crossed.is_nan() && down && p.x > CLOTH[0] + 0.2 && p.y < foot.y + 0.11 {
                crossed = p.x - foot.x;
            }
            let now = world.scene.body_pose(wrecker.ball).unwrap().position;
            if free.is_nan() && (now - held).length() > 0.02 {
                free = f64::from(step) * H;
            }
        }
        let freed = !free.is_nan();
        println!(
            "off {off:?}, speed {share}, aside {aside} m/s, ball {mass} kg: {crossed:.4} m beside the funnel's middle, gate {freed} at {free:.3} s"
        );
        (freed, crossed)
    }

    /// The ball leaves the seesaw up to a tenth slower than planned or a twentieth faster, or a little aside:
    /// it still gets into the cup, and one with two thirds of its mass still lifts the gate.
    #[test]
    fn the_ball_may_be_slower_or_faster() {
        thrown(&[0.9, 0.914, 0.95, 1.0, 1.05]);
    }

    /// Faster throws than a last domino that is a tenth too fast gives.
    #[test]
    #[ignore = "a probe, run by hand"]
    fn how_fast_the_ball_may_be() {
        thrown(&[1.086, 1.1]);
    }

    fn thrown(shares: &[f64]) {
        let mut bad = Vec::new();
        let only = std::env::var("SHARE")
            .ok()
            .and_then(|n| n.parse::<f64>().ok());
        for share in shares
            .iter()
            .copied()
            .filter(|&s| only.is_none_or(|o| o == s))
        {
            // Highest point of the throw from the seesaw, against the planned one.
            let more = share * share - 1.0;
            let off = [0.4022 * more, 0.4228 * more];
            let cases = [(0.0, 0.12), (0.05, 0.12), (-0.05, 0.12), (0.0, 0.08)];
            std::thread::scope(|scope| {
                let runs = cases.map(|(aside, mass)| {
                    let run = scope.spawn(move || caught(off, share, aside, mass).0);
                    (aside, mass, run)
                });
                for (aside, mass, run) in runs {
                    if !run.join().unwrap() {
                        bad.push((share, aside, mass));
                    }
                }
            });
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// The bounce is off by up to 3.4 % between the cloth's steps, and the throw may differ: the
    /// funnel still leads the ball into the cup with the speed 5 % and the height 2 cm away.
    #[test]
    fn the_funnel_catches_the_spread() {
        for (off, share) in [
            ([0.0, 0.0], 1.0),
            ([0.0, 0.02], 1.05),
            ([0.0, -0.02], 0.95),
            ([0.02, 0.0], 1.0),
            ([-0.02, 0.0], 1.0),
        ] {
            assert!(catch(off, share).0, "{off:?} {share}");
        }
    }
}
