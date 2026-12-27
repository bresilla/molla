use super::gears::{
    self, Shaft, Spur, Toothed, band, disc, drive, ease, effort, external, prism, spokes, teeth,
};
use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "gear_shift",
    about: "Every gear pair always turns. A sliding pink sleeve picks the one that drives the wheel.",
    look_for: "before each shift the motor lets go, the sleeve slides out, the motor matches the speed of the next gear and turns its dogs to face the gaps, and the other sleeve slides in; the wheel then turns 4, 2.3 and 1 times slower than the motor.",
    view: View::Orbit {
        start: camera([-0.05, 0.66, 0.0], 2.55, 0.36, 0.2),
        rate: 0.006,
    },
    seconds: 22.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const CUT: Spur = Spur {
    module: 0.02,
    pressure: 25.0 * PI / 180.0,
    slack: 0.0004,
    face: 0.03,
    steps: [16, 3],
};
/// Teeth on the input shaft, along the lay shaft and on the two loose gears of the main shaft.
const INPUT: usize = 18;
const LAY: [usize; 3] = [30, 20, 14];
const SECOND: usize = 28;
const FIRST: usize = 34;
/// Height of the main shaft over the floor, and of the lay shaft below it (m).
const MAIN: f64 = 0.88;
const BELOW: f64 = 0.48;
/// Places along the shafts: the three gear pairs and the two sleeves out of gear (m).
const LAYERS: [f64; 3] = [-0.42, -0.1, 0.22];
const SLEEVES: [f64; 2] = [-0.26, 0.06];
const AXLE: Vec3 = Vec3::X;
/// Dogs around a sleeve or gear, their radii, height and half width (rad).
const DOGS: usize = 6;
const DOG_RADII: [f64; 2] = [0.055, 0.105];
const DOG_TALL: f64 = 0.035;
const DOG_HALF: f64 = 13.0 * PI / 180.0;
/// Room on each side of a dog that sits in the middle of its gap (rad).
const DOG_ROOM: f64 = PI / DOGS as f64 - 2.0 * DOG_HALF;
const SLEEVE_HALF: f64 = 0.035;
/// Slide of a sleeve from the middle into a gear, and the part of it before dogs overlap (m).
const TRAVEL: f64 = 0.055;
const FREE: f64 = TRAVEL - 0.03;
const SLEEVE_MASS: f64 = 1.5;
/// Fork that moves a sleeve: spring, damper and largest force (N/m, N s/m, N).
const FORK: [f64; 3] = [4000.0, 160.0, 80.0];
/// Motor speed in gear (rad/s), gain (N m s/rad) and torque limit (N m).
const SPEED: f64 = 2.5;
const GAIN: f64 = 2000.0;
const MOTOR_LIMIT: f64 = 80.0;
/// Torque limit of the motor while a sleeve moves (N m).
const EASED: f64 = 2.0;
/// Rate at which the motor turns the dogs to face the gaps (1/s), and its largest extra speed.
const ALIGN: f64 = 8.0;
const ALIGN_LIMIT: f64 = 1.2;
/// Fastest change of the motor speed while it matches (rad/s^2).
const CHANGE: f64 = 20.0;
/// Speed at which the motor lays the dogs against each other after a shift (rad/s).
const CLOSE: f64 = 0.1;
/// Brake on the wheel (N m) and its gain.
const LOAD: f64 = 40.0;
const WHEEL_RADIUS: f64 = 0.2;
const WHEEL_MASS: f64 = 14.0;
const WHEEL: f64 = 0.62;
const SUBSTEPS: usize = 16;
/// Video frames the shown speeds and torques are averaged over: half a second.
const SHOWN: usize = 15;

/// Times within a shift, from its start: motor and brake let go, the old sleeve slides out, the
/// motor matches speed, the new sleeve slides in, and motor and brake take hold. Before that the
/// motor gently lays the dogs against each other.
const LET_GO: [f64; 2] = [0.0, 0.3];
const OUT: [f64; 2] = [0.3, 0.7];
const MATCH: [f64; 2] = [0.7, 1.9];
const IN: [f64; 2] = [1.9, 2.2];
const TAKE: [f64; 2] = [3.1, 3.7];

struct Gear {
    name: &'static str,
    /// Which sleeve engages it, and which way.
    sleeve: usize,
    side: f64,
    /// Start of the shift into it, and the stretch over which it is measured.
    shift: f64,
    window: [f64; 2],
}

const GEARS: [Gear; 3] = [
    Gear {
        name: "1st gear",
        sleeve: 1,
        side: 1.0,
        shift: 0.0,
        window: [3.9, 7.3],
    },
    Gear {
        name: "2nd gear",
        sleeve: 1,
        side: -1.0,
        shift: 7.3,
        window: [11.2, 14.6],
    },
    Gear {
        name: "3rd gear",
        sleeve: 0,
        side: -1.0,
        shift: 14.6,
        window: [18.5, 21.9],
    },
];

/// Turns of the motor for one turn of the shaft that gear `k` drives.
fn ratio(k: usize) -> f64 {
    let lay = LAY[0] as f64 / INPUT as f64;
    match k {
        0 => lay * FIRST as f64 / LAY[2] as f64,
        1 => lay * SECOND as f64 / LAY[1] as f64,
        _ => 1.0,
    }
}

/// Meshes that carry the load in gear `k`: driving gear, driven gear, and turns of the first
/// for one turn of the wheel.
fn path(k: usize) -> Vec<(Toothed, Toothed, f64)> {
    let first = (external(INPUT), external(LAY[0]), ratio(k));
    let on_lay = ratio(k) * INPUT as f64 / LAY[0] as f64;
    match k {
        0 => vec![first, (external(LAY[2]), external(FIRST), on_lay)],
        1 => vec![first, (external(LAY[1]), external(SECOND), on_lay)],
        _ => Vec::new(),
    }
}

/// Largest angle the wheel can stand off the motor in gear `k`, by play, facets and springs of
/// the teeth and dogs (rad).
fn wheel_lag(k: usize) -> f64 {
    let dogs = 2.0 * LOAD / (gears::STIFFNESS * DOG_RADII[0].powi(2) * DOGS as f64);
    let mesh = path(k).into_iter().map(|(gear, mate, turns)| {
        let torque = LOAD / turns;
        CUT.lag(gear, mate, torque) / turns
    });
    dogs + mesh.sum::<f64>()
}

/// Largest relative error of the turns ratio over the window of gear `k`.
fn ratio_limit(k: usize) -> f64 {
    let [from, to] = GEARS[k].window;
    2.0 * wheel_lag(k) * ratio(k) / (SPEED * (to - from))
}

/// Largest relative error of the torque ratio: the part of one tooth's ripple left in the mean
/// at both ends, and what the passing teeth can lose.
fn torque_limit(k: usize) -> f64 {
    let [from, to] = GEARS[k].window;
    let turned = SPEED * (to - from) / ratio(k);
    let mesh = path(k).into_iter().map(|(gear, mate, turns)| {
        let passed = turned * turns * gear.teeth as f64 / TAU;
        let loss = passed * CUT.passing_loss(gear, LOAD / turns) / (LOAD * turned);
        CUT.ripple(gear, mate) / passed + loss
    });
    ratio_limit(k) + mesh.sum::<f64>()
}

/// Fastest a dog may drift in its gap so that it cannot cross half of the room while the sleeve
/// slides in (rad/s).
fn speed_gap_limit() -> f64 {
    0.5 * DOG_ROOM / (IN[1] - IN[0])
}

/// Largest jump of the speed difference when the dogs strike before the load comes on (rad/s): a
/// full rebound from the fastest drift or from the closing speed.
fn knock_limit() -> f64 {
    2.0 * speed_gap_limit().max(CLOSE)
}

/// What the machine is doing at one moment.
struct Stage {
    gear: usize,
    /// Seconds since the shift into `gear` began.
    since: f64,
}

fn stage(time: f64) -> Stage {
    let gear = GEARS.iter().rposition(|g| g.shift <= time).unwrap_or(0);
    Stage {
        gear,
        since: time - GEARS[gear].shift,
    }
}

impl Stage {
    /// Slides asked of both sleeves (m).
    fn slides(&self) -> [f64; 2] {
        let mut slides = [0.0; 2];
        if self.gear > 0 {
            let old = &GEARS[self.gear - 1];
            slides[old.sleeve] = old.side * TRAVEL * (1.0 - ease(self.since, OUT));
        }
        let new = &GEARS[self.gear];
        if self.since >= OUT[1] {
            slides[new.sleeve] = new.side * TRAVEL * ease(self.since, IN);
        }
        slides
    }

    /// Share of full load and motor torque.
    fn hold(&self) -> f64 {
        let let_go = if self.gear == 0 {
            1.0
        } else {
            ease(self.since, LET_GO)
        };
        1.0 - let_go + ease(self.since, TAKE)
    }

    fn matching(&self) -> bool {
        (MATCH[0]..IN[1]).contains(&self.since)
    }

    fn closing(&self) -> bool {
        (IN[1]..TAKE[0]).contains(&self.since)
    }

    fn words(&self) -> String {
        let name = GEARS[self.gear].name;
        if self.since < OUT[1] {
            "motor lets go".into()
        } else if self.since < IN[0] {
            format!("matching speed for {name}")
        } else if self.since < TAKE[0] {
            format!("sleeve slides into {name}")
        } else {
            format!("{name}, {:.2} to 1", ratio(self.gear))
        }
    }
}

/// Teeth or dogs of a body, for drawing.
struct Part {
    body: BodyHandle,
    parts: Vec<Vec<Vec3>>,
    color: Color32,
    marked: bool,
}

#[derive(Clone, Copy, Default)]
struct Totals {
    motor: f64,
    wheel: f64,
    /// Torque times time of motor and brake.
    pushed: f64,
    braked: f64,
}

struct GearShift {
    world: RigidWorld,
    parts: Vec<Part>,
    /// Input shaft, lay shaft, first and second gear, wheel shaft.
    shafts: [Shaft; 5],
    sleeves: [BodyHandle; 2],
    forks: [JointHandle; 2],
    motor: JointHandle,
    brake: JointHandle,
    time: f64,
    speed: f64,
    totals: Totals,
    windows: [Option<[Totals; 2]>; 3],
    /// Largest departure of a mesh from its teeth, in limits.
    mesh_error: f64,
    /// Speed difference of the dogs when they first overlap, for each gear.
    met: [Option<f64>; 3],
    /// Speed difference of those dogs after the last step, and its largest jump in one step.
    gap: f64,
    knock: [f64; 3],
    /// Motor speed that matches the wheel.
    matched: f64,
    /// Time and totals at the last video frames.
    recent: VecDeque<(f64, Totals)>,
}

/// Prisms of the dogs from the plane `from` to `to`, the first centred on `phase`.
fn dogs(phase: f64, from: f64, to: f64) -> Vec<Vec<Vec3>> {
    let [inner, outer] = DOG_RADII;
    (0..DOGS)
        .map(|k| {
            let middle = phase + TAU * k as f64 / DOGS as f64;
            let at =
                |r: f64, a: f64| Vec3::new(r * (middle + a).cos(), r * (middle + a).sin(), 0.0);
            let outline = [
                at(inner, -DOG_HALF),
                at(outer, -DOG_HALF),
                at(outer / DOG_HALF.cos(), 0.0),
                at(outer, DOG_HALF),
                at(inner, DOG_HALF),
                at(inner * DOG_HALF.cos(), 0.0),
            ];
            [from, to]
                .iter()
                .flat_map(|&z| outline.map(|p| p.with_z(z)))
                .collect()
        })
        .collect()
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let mut parts = Vec::new();
    let turn = gears::along(AXLE);
    let main = Vec3::Y * MAIN;
    let lay_at = main - Vec3::Y * BELOW;
    let mut shaft = |world: &mut RigidWorld,
                     at: Vec3,
                     rims: &[(usize, f64)],
                     extra: Vec3,
                     mass: f64,
                     color: Color32|
     -> Result<BodyHandle> {
        let (mut total, mut inertia) = (mass, extra);
        for &(n, _) in rims {
            let (m, i) = disc(CUT.pitch(n), 2.0 * CUT.face);
            total += m;
            inertia += i;
        }
        let body = rigid::body(world, Transform::new(at, turn), total, inertia)?;
        let up = at == lay_at;
        for &(n, layer) in rims {
            let toward = if up { Vec3::Y } else { Vec3::NEG_Y };
            let phase = gears::phase(n, AXLE, toward, !up);
            let prisms = CUT.prisms(n, phase, layer, false);
            teeth(world, body, &prisms, 1)?;
            parts.push(Part {
                body,
                parts: prisms,
                color,
                marked: true,
            });
        }
        Ok(body)
    };
    let slim = Vec3::new(0.02, 0.02, 0.01);
    let input = shaft(
        &mut world,
        main,
        &[(INPUT, LAYERS[0])],
        slim,
        2.0,
        palette::CORAL,
    )?;
    let lay = shaft(
        &mut world,
        lay_at,
        &[
            (LAY[0], LAYERS[0]),
            (LAY[1], LAYERS[1]),
            (LAY[2], LAYERS[2]),
        ],
        slim,
        2.0,
        palette::AMBER,
    )?;
    let none = Vec3::splat(1.0e-3);
    let second = shaft(
        &mut world,
        main,
        &[(SECOND, LAYERS[1])],
        none,
        0.1,
        palette::TEAL,
    )?;
    let first = shaft(
        &mut world,
        main,
        &[(FIRST, LAYERS[2])],
        none,
        0.1,
        palette::VIOLET,
    )?;
    let spin = 0.5 * WHEEL_MASS * WHEEL_RADIUS * WHEEL_RADIUS;
    let heavy = Vec3::new(spin, spin, spin);
    let wheel = shaft(&mut world, main, &[], heavy, WHEEL_MASS, palette::LIME)?;
    let mut dog_ring = |world: &mut RigidWorld,
                        body: BodyHandle,
                        rings: &[(f64, f64, f64)],
                        group: u32,
                        color: Color32|
     -> Result<()> {
        let prisms: Vec<_> = rings.iter().flat_map(|&(p, a, b)| dogs(p, a, b)).collect();
        teeth(world, body, &prisms, group)?;
        parts.push(Part {
            body,
            parts: prisms,
            color,
            marked: false,
        });
        Ok(())
    };
    // Dogs of the gears face the gaps between the dogs of the sleeves.
    let face = |layer: usize, side: f64| {
        let near = LAYERS[layer] + side * CUT.face;
        (0.0, near, near + side * DOG_TALL)
    };
    dog_ring(&mut world, input, &[face(0, 1.0)], 2, palette::CORAL)?;
    dog_ring(&mut world, second, &[face(1, 1.0)], 4, palette::TEAL)?;
    dog_ring(&mut world, first, &[face(2, -1.0)], 4, palette::VIOLET)?;
    let gap = PI / DOGS as f64;
    let mut sleeves = Vec::new();
    for (k, &place) in SLEEVES.iter().enumerate() {
        let r = DOG_RADII[1];
        let axial = 0.5 * SLEEVE_MASS * r * r;
        let pose = Transform::new(main + AXLE * place, turn);
        let body = rigid::body(&mut world, pose, SLEEVE_MASS, Vec3::splat(axial))?;
        let left = (gap, -SLEEVE_HALF, -SLEEVE_HALF - DOG_TALL);
        let right = (gap, SLEEVE_HALF, SLEEVE_HALF + DOG_TALL);
        let rings = if k == 0 {
            vec![left]
        } else {
            vec![left, right]
        };
        dog_ring(&mut world, body, &rings, 2 << k, palette::ROSE)?;
        sleeves.push(body);
    }
    let mut hinge = |body: BodyHandle, at: Vec3| {
        rigid::joint(&mut world, None, body, JointType::Revolute, at, AXLE)
    };
    let motor = hinge(input, main)?;
    hinge(lay, lay_at)?;
    hinge(second, main)?;
    hinge(first, main)?;
    let brake = hinge(wheel, main)?;
    let forks = [0, 1].map(|k| {
        let at = main + AXLE * SLEEVES[k];
        rigid::joint(
            &mut world,
            Some(wheel),
            sleeves[k],
            JointType::Prismatic,
            at,
            AXLE,
        )
    });
    let [left, right] = forks;
    let forks = [left?, right?];
    let shafts = [
        Shaft::new(&world, input, AXLE)?,
        Shaft::new(&world, lay, AXLE)?,
        Shaft::new(&world, first, AXLE)?,
        Shaft::new(&world, second, AXLE)?,
        Shaft::new(&world, wheel, AXLE)?,
    ];
    Ok(Box::new(GearShift {
        world,
        parts,
        shafts,
        sleeves: [sleeves[0], sleeves[1]],
        forks,
        motor,
        brake,
        time: 0.0,
        speed: 0.0,
        totals: Totals::default(),
        windows: [None; 3],
        mesh_error: 0.0,
        met: [None; 3],
        gap: 0.0,
        knock: [0.0; 3],
        matched: 0.0,
        recent: VecDeque::from([(0.0, Totals::default())]),
    }))
}

impl GearShift {
    fn rate(&self, k: usize) -> f64 {
        self.shafts[k].rate(&self.world)
    }

    /// Shaft that gear `k` locks to the wheel.
    fn driven(k: usize) -> usize {
        [2, 3, 0][k]
    }

    /// Angle the dogs of gear `k` stand from the middle of the sleeve's gaps (rad).
    fn off_gap(&self, k: usize) -> f64 {
        let pitch = TAU / DOGS as f64;
        let off = self.shafts[4].angle - self.shafts[Self::driven(k)].angle;
        off - (off / pitch).round() * pitch
    }

    /// Slide of sleeve `k` along the wheel's shaft (m).
    fn slide(&self, k: usize) -> f64 {
        let pose = self.world.scene.body_pose(self.sleeves[k]);
        pose.map_or(f64::NAN, |p| p.position.x - SLEEVES[k])
    }

    /// Speed asked of the motor.
    fn wanted(&mut self, stage: &Stage, h: f64) -> f64 {
        let ratio = ratio(stage.gear);
        let (speed, change) = if stage.matching() {
            let align = (ALIGN * self.off_gap(stage.gear)).clamp(-ALIGN_LIMIT, ALIGN_LIMIT);
            self.matched = self.rate(4) * ratio;
            (self.matched + align * ratio, CHANGE)
        } else if stage.closing() {
            (self.matched + CLOSE * ratio, CHANGE)
        } else if stage.since >= TAKE[0] {
            (SPEED, SPEED / (TAKE[1] - TAKE[0]))
        } else {
            (self.speed, CHANGE)
        };
        self.speed + (speed - self.speed).clamp(-change * h, change * h)
    }

    fn control(&mut self, h: f64) -> Result<()> {
        let stage = stage(self.time + h);
        self.speed = self.wanted(&stage, h);
        let sliding = stage.since < OUT[1] || (IN[0]..TAKE[0]).contains(&stage.since);
        let limit = if sliding {
            EASED + (MOTOR_LIMIT - EASED) * stage.hold()
        } else {
            MOTOR_LIMIT
        };
        drive(&mut self.world, self.motor, self.speed, [GAIN, limit])?;
        let load = LOAD * stage.hold();
        drive(&mut self.world, self.brake, 0.0, [GAIN, load])?;
        for (&fork, slide) in self.forks.iter().zip(stage.slides()) {
            let motor = JointMotor {
                mode: JointTargetMode::Position,
                target_position: slide,
                stiffness: FORK[0],
                damping: FORK[1],
                max_force: FORK[2],
                ..Default::default()
            };
            self.world
                .scene
                .set_joint_motor(fork, JointAxis::LinX, motor)?;
        }
        Ok(())
    }

    /// Departure of every mesh from its teeth, as a share of what play and springs allow.
    fn mesh_errors(&self) -> [f64; 3] {
        let [input, lay, first, second, _] = self.shafts.map(|s| s.angle);
        let lay_teeth = LAY.map(|n| n as f64 * lay);
        let torque = LOAD;
        [
            (input, INPUT, 0, torque),
            (first, FIRST, 2, torque),
            (second, SECOND, 1, torque),
        ]
        .map(|(angle, n, k, torque)| {
            let off = (angle + lay_teeth[k] / n as f64).abs();
            off / CUT.lag(external(n), external(LAY[k]), torque)
        })
    }

    fn advance(&mut self, h: f64) -> Result<()> {
        self.world.step(h)?;
        self.time += h;
        let mut turned = [0.0; 5];
        for (turn, shaft) in turned.iter_mut().zip(&mut self.shafts) {
            *turn = shaft.follow(&self.world)?;
        }
        let (push, hold) = (
            effort(&self.world, self.motor)?,
            -effort(&self.world, self.brake)?,
        );
        self.totals.motor += turned[0];
        self.totals.wheel += turned[4];
        self.totals.pushed += push * h;
        self.totals.braked += hold * h;
        self.mesh_error = self
            .mesh_errors()
            .into_iter()
            .fold(self.mesh_error, f64::max);
        let stage = stage(self.time);
        let gear = &GEARS[stage.gear];
        let gap = self.rate(4) - self.rate(Self::driven(stage.gear));
        if self.met[stage.gear].is_some() && stage.since < TAKE[0] {
            let knock = &mut self.knock[stage.gear];
            *knock = knock.max((gap - self.gap).abs());
        }
        self.gap = gap;
        if stage.since > MATCH[0]
            && self.met[stage.gear].is_none()
            && gear.side * self.slide(gear.sleeve) > FREE
        {
            self.met[stage.gear] = Some(gap.abs());
        }
        for (window, gear) in self.windows.iter_mut().zip(&GEARS) {
            if (gear.window[0]..=gear.window[1]).contains(&self.time) {
                let first = window.map_or(self.totals, |w| w[0]);
                *window = Some([first, self.totals]);
            }
        }
        Ok(())
    }
}

impl Scene for GearShift {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.control(h)?;
            self.advance(h)?;
        }
        self.recent.push_back((self.time, self.totals));
        if self.recent.len() > SHOWN + 1 {
            self.recent.pop_front();
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for part in &self.parts {
            let at = self.pose(part.body);
            for (k, points) in part.parts.iter().enumerate() {
                let marked = part.marked && k == 0;
                let color = if marked { palette::IVORY } else { part.color };
                prism(canvas, at, points, color);
            }
        }
        self.draw_shafts(canvas);
        self.draw_sleeves(canvas);
        self.draw_ends(canvas);
        let (from, before) = self.recent[0];
        let span = (self.time - from).max(f64::MIN_POSITIVE);
        let rpm = |turned: f64| (turned / span).abs() * 60.0 / TAU;
        let torque = |given: f64| (given / span).max(0.0);
        let now = self.totals;
        canvas.text(format!("{:<34}", stage(self.time).words()));
        canvas.text(format!(
            "motor {:5.1} rpm {:5.1} Nm",
            rpm(now.motor - before.motor),
            torque(now.pushed - before.pushed)
        ));
        canvas.text(format!(
            "wheel {:5.1} rpm {:5.1} Nm",
            rpm(now.wheel - before.wheel),
            torque(now.braked - before.braked)
        ));
        canvas.text("average over 0.5 s");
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
        let mut checks = Vec::new();
        for (k, gear) in GEARS.iter().enumerate() {
            let [a, b] = self.windows[k].unwrap_or([Totals::default(); 2]);
            let turns = (b.motor - a.motor) / (b.wheel - a.wheel);
            let torque = (b.braked - a.braked) / (b.pushed - a.pushed);
            let name = gear.name;
            checks.push(Check::within(
                format!("{name}: motor / wheel speed off {:.3}", ratio(k)),
                100.0 * (turns / ratio(k) - 1.0),
                100.0 * ratio_limit(k),
                "%",
            ));
            checks.push(Check::within(
                format!("{name}: wheel / motor torque off {:.3}", ratio(k)),
                100.0 * (torque / ratio(k) - 1.0),
                100.0 * torque_limit(k),
                "%",
            ));
            checks.push(Check::at_most(
                format!("{name}: dogs meet at a speed difference of"),
                self.met[k].unwrap_or(f64::NAN),
                speed_gap_limit(),
                "rad/s",
            ));
            checks.push(Check::at_most(
                format!("{name}: dogs strike, largest jump of that"),
                self.knock[k],
                knock_limit(),
                "rad/s",
            ));
        }
        checks.push(Check::at_most(
            "gear off its teeth, share of the play",
            self.mesh_error,
            1.0,
            "",
        ));
        checks
    }
}

const FRAME: Color32 = palette::STEEL;

impl GearShift {
    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Gear blanks with a pale spoke behind the marked tooth, and the shafts.
    fn draw_shafts(&self, canvas: &mut Canvas) {
        let main = Vec3::Y * MAIN;
        let lay = main - Vec3::Y * BELOW;
        let rims = [
            (0, INPUT, 0, palette::CORAL),
            (1, LAY[0], 0, palette::AMBER),
            (1, LAY[1], 1, palette::AMBER),
            (1, LAY[2], 2, palette::AMBER),
            (3, SECOND, 1, palette::TEAL),
            (2, FIRST, 2, palette::VIOLET),
        ];
        for (shaft, n, layer, color) in rims {
            let pose = self.pose(self.shafts[shaft].body);
            let root = CUT.pitch(n) - 1.2 * CUT.module;
            let z = LAYERS[layer];
            if root < 0.17 {
                band(canvas, pose, [0.02, root], [z, CUT.face], color);
                continue;
            }
            band(canvas, pose, [root - 0.05, root], [z, CUT.face], color);
            band(canvas, pose, [0.02, 0.115], [z, CUT.face], color);
            let up = if shaft == 1 { 1.0 } else { -1.0 };
            let half = if shaft == 1 { 0.0 } else { PI / n as f64 };
            let marked = gears::phase(n, AXLE, Vec3::Y * up, false) + half;
            let turned = pose.compose(&Transform::new(Vec3::ZERO, Quat::from_rotation_z(marked)));
            let dark = palette::mix(color, palette::GRAPHITE, 0.2);
            spokes(
                canvas,
                turned,
                6,
                [0.11, root - 0.04],
                [z, 0.018, 0.018],
                [dark, palette::IVORY],
            );
        }
        let along = |at: Vec3, x: f64| at + AXLE * x;
        canvas.cylinder(along(main, -0.62), along(main, -0.4), 0.024, palette::IVORY);
        canvas.cylinder(
            along(main, -0.35),
            along(main, WHEEL),
            0.022,
            palette::IVORY,
        );
        canvas.cylinder(along(lay, -0.56), along(lay, 0.36), 0.022, palette::IVORY);
    }

    /// Sleeves with their grooves, and the forks that hang from a rail and move them.
    fn draw_sleeves(&self, canvas: &mut Canvas) {
        let rail = MAIN + 0.4;
        let reach = DOG_RADII[1];
        for &sleeve in &self.sleeves {
            let pose = self.pose(sleeve);
            band(
                canvas,
                pose,
                [0.023, reach],
                [0.0, SLEEVE_HALF],
                palette::ROSE,
            );
            for z in [-0.028, 0.028] {
                band(canvas, pose, [0.09, 0.125], [z, 0.007], palette::ROSE);
            }
            let x = pose.position.x;
            let at = |y: f64| Vec3::new(x, y, 0.0);
            canvas.cuboid(
                Transform::from_translation(at(0.5 * (MAIN + 0.11 + rail))),
                Vec3::new(0.012, 0.5 * (rail - MAIN - 0.11), 0.022),
                palette::GRAPHITE,
            );
            canvas.cuboid(
                Transform::from_translation(at(rail)),
                Vec3::new(0.035, 0.026, 0.026),
                palette::GRAPHITE,
            );
        }
        let end = |x: f64| Vec3::new(x, rail, 0.0);
        canvas.cylinder(end(-0.56), end(0.36), 0.014, FRAME);
        for x in [-0.56, 0.36] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.5 * (rail + 0.02), 0.0)),
                Vec3::new(0.014, 0.5 * (rail + 0.02), 0.035),
                FRAME,
            );
            for y in [MAIN, MAIN - BELOW] {
                let at = Vec3::new(x, y, 0.0);
                canvas.cylinder(at - AXLE * 0.025, at + AXLE * 0.025, 0.06, FRAME);
            }
        }
    }

    /// Motor at one end, and the braked wheel at the other.
    fn draw_ends(&self, canvas: &mut Canvas) {
        let main = Vec3::Y * MAIN;
        canvas.cylinder(main - AXLE * 0.86, main - AXLE * 0.62, 0.11, palette::CORAL);
        canvas.cuboid(
            Transform::from_translation(Vec3::new(-0.74, 0.5 * (MAIN - 0.1), 0.0)),
            Vec3::new(0.05, 0.5 * (MAIN - 0.1), 0.05),
            FRAME,
        );
        let wheel = self.pose(self.shafts[4].body);
        let rim = WHEEL_RADIUS;
        band(
            canvas,
            wheel,
            [rim - 0.045, rim],
            [WHEEL, 0.035],
            palette::LIME,
        );
        band(canvas, wheel, [0.022, 0.06], [WHEEL, 0.035], palette::LIME);
        let hues = [palette::LIME, palette::IVORY];
        spokes(
            canvas,
            wheel,
            5,
            [0.055, rim - 0.04],
            [WHEEL, 0.02, 0.018],
            hues,
        );
        let gap = 0.02 * (1.0 - stage(self.time).hold());
        let low = MAIN - rim;
        for side in [-1.0, 1.0] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(
                    WHEEL + side * (0.047 + gap),
                    low + 0.02,
                    0.0,
                )),
                Vec3::new(0.012, 0.04, 0.06),
                palette::GRAPHITE,
            );
        }
        canvas.cuboid(
            Transform::from_translation(Vec3::new(WHEEL, low - 0.04, 0.0)),
            Vec3::new(0.085, 0.016, 0.06),
            FRAME,
        );
        canvas.cuboid(
            Transform::from_translation(Vec3::new(WHEEL, 0.5 * (low - 0.05), 0.0)),
            Vec3::new(0.025, 0.5 * (low - 0.05), 0.03),
            FRAME,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_pairs_fit_between_the_two_shafts() {
        let pairs = [(INPUT, LAY[0]), (SECOND, LAY[1]), (FIRST, LAY[2])];
        for (a, b) in pairs {
            assert!((CUT.pitch(a + b) - BELOW).abs() < 1e-12);
        }
        assert!((ratio(0) - 4.047_619_047_619).abs() < 1e-9);
        assert!((ratio(1) - 2.333_333_333_333).abs() < 1e-9);
    }

    #[test]
    fn dogs_overlap_only_in_gear() {
        let tip = SLEEVE_HALF + DOG_TALL;
        for (sleeve, layer, side) in [(1, 2, 1.0), (1, 1, -1.0), (0, 0, -1.0)] {
            let face = LAYERS[layer] - side * (CUT.face + DOG_TALL);
            let room = side * (face - SLEEVES[sleeve]) - tip;
            assert!((room - FREE).abs() < 1e-12, "{room}");
            let to_gear = side * (LAYERS[layer] - SLEEVES[sleeve]) - CUT.face;
            assert!(to_gear - tip - TRAVEL > 0.004);
        }
        const { assert!(DOG_ROOM > 0.05) };
    }

    #[test]
    fn one_sleeve_at_a_time_leaves_the_middle() {
        for i in 0..2200 {
            let slides = stage(i as f64 * 0.01).slides();
            assert!(slides[0] * slides[1] == 0.0);
            assert!(slides.iter().all(|s| s.abs() <= TRAVEL));
        }
    }

    #[test]
    fn gears_are_measured_under_full_load() {
        for gear in &GEARS {
            assert!(gear.window[0] > gear.shift + TAKE[1]);
            for t in gear.window {
                assert_eq!(stage(t - 1e-6).hold(), 1.0);
            }
        }
    }

    #[test]
    fn limits_are_far_below_one_tooth() {
        for k in 0..3 {
            assert!(ratio_limit(k) < 0.02 && torque_limit(k) < 0.05);
        }
        assert!(SPEED / 30.0 * INPUT as f64 / TAU < 0.25);
    }
}
