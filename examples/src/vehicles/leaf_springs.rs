use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc};
use molla_solvers::suspension::{Coil, LeafAxle, LeafHandle, LeafPoints, WheelBody, WheelRates};
use std::f64::consts::{FRAC_PI_2, TAU};

pub const SPEC: Spec = Spec {
    name: "leaf_springs",
    about: "A stiff axle on two stacks of steel leaves rolls on two rollers and then brakes.",
    look_for: "the leaves carry the axle and hold it in place; one lifted wheel tilts the other, and braking twists the axle until the leaves bend into an S and slide on each other.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], FAR[0], FAR[1], FAR[2])),
    seconds: 17.4,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const STEP: f64 = 1.0 / 480.0;
/// Height of the axle at rest (m).
const HEIGHT: f64 = 1.06;
const RADIUS: f64 = 0.42;
const WIDTH: f64 = 0.24;
/// Half length of the thin disk under the round tread (m).
const TREAD_CORE: f64 = 1e-4;
/// Radius and half length of the rollers (m), and speed of their surface (m/s).
const ROLLER: f64 = 0.3;
const ROLLER_HALF: f64 = 0.17;
const SPEED: f64 = 2.0;
/// Mass of a roller and of the slide that lets it move sideways (kg).
const ROLLER_MASS: f64 = 80.0;
const SLIDE_MASS: f64 = 15.0;
/// Distance of the wheels and of the springs from the middle; the springs stand outside,
/// where they can be seen (m).
const WHEELS: f64 = 0.55;
const SPRINGS: f64 = 0.86;
const DAMPERS: f64 = 0.3;
/// Length of each half of a spring (m).
const HALF: f64 = 0.6;
const RATES: WheelRates = WheelRates {
    load: 20_000.0,
    rate: 120_000.0,
    damping: 3000.0,
    travel: [0.12, 0.12],
};
/// Mass of the axle, of one wheel and of one spring (kg).
const MASSES: [f64; 3] = [90.0, 45.0, 22.0];
const GRIP: f64 = 0.8;
/// Brake torque of one wheel (N m).
const BRAKE: f64 = 6000.0;

/// Seconds in which both wheels rise together, and in which they rise in turn.
const BOTH: [f64; 2] = [1.0, 4.2];
const TURNS: [f64; 2] = [4.4, 7.6];
const WAVES: f64 = 2.0;
const LIFT: f64 = 0.05;
/// Seconds of braking, time in which the brakes take hold and let go (s).
const BRAKES: [f64; 2] = [9.5, 10.5];
const GRAB: f64 = 0.2;
/// Seconds of the run that the film shows slowly, and time in which the speed changes.
const SLOW: [f64; 2] = [9.4, 11.0];
const SLOWER: f64 = 4.0;
const EASE: f64 = 0.4;
/// Seconds in which the camera comes close to the near spring.
const COME_CLOSE: [f64; 2] = [5.8, 8.3];
/// Distance, yaw and pitch of the camera for the whole axle and for the near spring.
const FAR: [f64; 3] = [4.6, 0.5, 0.16];
const NEAR: [f64; 3] = [1.95, 0.16, 0.07];

/// Leaves of a stack, thickness and width of one, and by how much each is shorter (m).
const LEAVES: usize = 5;
const THICK: f64 = 0.022;
const BROAD: f64 = 0.08;
const SHORTER: f64 = 0.105;
const COLOURS: [Color32; 2] = [palette::CORAL, palette::SKY];

struct Leaves {
    world: RigidWorld,
    axle: LeafHandle,
    spec: LeafAxle,
    /// Forks that rise and fall, and the rollers that slide sideways on them.
    forks: [BodyHandle; 2],
    rollers: [BodyHandle; 2],
    time: f64,
    /// Length of the last step (s).
    span: f64,
    /// Travel and load of the right and the left wheel, while both move together and in turn.
    loads: [Vec<[[f64; 2]; 2]>; 2],
    /// Brake torque and twist of the axle for every frame.
    winds: Vec<[f64; 2]>,
    /// Largest error of a wheel load in each part, relative to the load at rest.
    load_error: [f64; 2],
    /// Largest sideways force between a roller and its wheel (N).
    aside: f64,
    /// Twist while the brakes hold fast: sum and number of values.
    held: [f64; 2],
    tilt: f64,
    gap: f64,
}

/// From 0 to 1 over the stretch `ends`, without a jerk.
fn ease(x: f64, ends: [f64; 2]) -> f64 {
    let s = ((x - ends[0]) / (ends[1] - ends[0])).clamp(0.0, 1.0);
    s.powi(3) * (10.0 + s * (6.0 * s - 15.0))
}

fn axle() -> Result<LeafAxle> {
    let none = Coil {
        rate: 0.0,
        free_length: 0.0,
        bump: 0.0,
        rebound: 0.0,
        lengths: [0.0, f64::INFINITY],
        stop_rate: 0.0,
        stop_damping: 0.0,
    };
    let at = |x: f64, y: f64| Vec3::new(x, y, SPRINGS);
    let axle = LeafAxle {
        eye: at(HALF, 0.0),
        seat: at(0.0, 0.0),
        shackle: [at(-HALF, 0.16), at(-HALF, 0.0)],
        bending: [1.0; 2],
        load: 0.0,
        twisting: 400.0,
        leaf_mass: MASSES[2],
        damper_body: Vec3::new(-0.12, 0.44, DAMPERS),
        damper_axle: Vec3::new(-0.05, 0.0, DAMPERS),
        damper: none,
        axle_mass: MASSES[0],
        wheel: WheelBody {
            centre: Vec3::Z * WHEELS,
            radius: RADIUS,
            width: WIDTH,
            mass: MASSES[1],
            camber: 0.0,
            toe: 0.0,
            friction: None,
        },
    };
    Ok(axle.with_wheel_rates(RATES)?)
}

/// Lift of the roller under the right (`side` = 1) or left (-1) wheel (m).
fn lift(time: f64, side: f64) -> f64 {
    let wave = |[from, to]: [f64; 2]| {
        let s = ((time - from) / (to - from)).clamp(0.0, 1.0);
        let grown = ease(s, [0.0, 0.2]) - ease(s, [0.8, 1.0]);
        LIFT * grown * (TAU * WAVES * s).sin()
    };
    wave(BOTH) + side * wave(TURNS)
}

/// Brake torque of one wheel (N m).
fn brake(time: f64) -> f64 {
    let [from, to] = BRAKES;
    BRAKE * (ease(time, [from, from + GRAB]) - ease(time, [to, to + GRAB]))
}

/// Twist of the axle by hand: the brake torque of both wheels over the bending stiffness of
/// both springs, each `k a b` with the halves `a` and `b`.
fn twist_by_hand(torque: f64) -> f64 {
    torque / (2.0 * RATES.rate * HALF * HALF)
}

/// Load on a wheel at rest by hand: its spring, and the weight of the wheel, of half the axle
/// and of the half of a spring that hangs on it (N).
fn load_at_rest() -> f64 {
    let [axle, wheel, leaf] = MASSES;
    RATES.load + 9.81 * (0.5 * axle + wheel + 0.5 * leaf)
}

/// Rate and damping at a wheel by hand, for both wheels together and for one up, one down.
/// In turn, springs and dampers act with the square of their distance from the middle, and
/// the loads help the axle to tilt, because the round treads carry it beside its middle.
fn rates_by_hand() -> [[f64; 2]; 2] {
    let tread = RADIUS - 0.5 * WIDTH;
    let square = WHEELS * WHEELS;
    let rate = (RATES.rate * SPRINGS * SPRINGS - load_at_rest() * tread) / square;
    let damping = RATES.damping * DAMPERS * DAMPERS / square;
    [[RATES.rate, RATES.damping], [rate, damping]]
}

/// Loads on both wheels by hand from their travels and speeds: the mean moves both wheels
/// together, half the difference tilts the axle.
fn loads_by_hand(travels: [f64; 2], speeds: [f64; 2]) -> [f64; 2] {
    let [both, turn] = rates_by_hand();
    let push = |[rate, damping]: [f64; 2], share: fn([f64; 2]) -> f64| {
        rate * share(travels) + damping * share(speeds)
    };
    let mean = load_at_rest() + push(both, |[a, b]| 0.5 * (a + b));
    let half = push(turn, |[a, b]| 0.5 * (a - b));
    [mean + half, mean - half]
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(leaves()?))
}

fn leaves() -> Result<Leaves> {
    let mut world = RigidWorld::new()?;
    let frame = rigid::fixed(&mut world, Transform::from_translation(Vec3::Y * HEIGHT))?;
    let spec = axle()?;
    let axle = spec.insert(&mut world, frame)?;
    let (mut forks, mut rollers) = ([frame; 2], [frame; 2]);
    for i in 0..2 {
        let side = [1.0, -1.0][i];
        let place = Vec3::new(0.0, HEIGHT - RADIUS - ROLLER, side * WHEELS);
        forks[i] = world.scene.insert_body(BodyDesc {
            kind: BodyKind::Kinematic,
            params: molla_sim::BodyParams::new().with_pose(Transform::from_translation(place)),
            ..Default::default()
        })?;
        world
            .scene
            .set_kinematic_acceleration(forks[i], Some(SpatialVector::ZERO))?;
        // The slide leaves the roller free to follow its wheel sideways; a soft spring brings
        // it back to the middle.
        let at = Transform::from_translation(place);
        let slide = rigid::body(&mut world, at, SLIDE_MASS, Vec3::splat(0.2))?;
        let track = rigid::joint(
            &mut world,
            Some(forks[i]),
            slide,
            JointType::Prismatic,
            place,
            Vec3::Z,
        )?;
        let centring = JointMotor {
            mode: JointTargetMode::Position,
            stiffness: 2000.0,
            damping: 300.0,
            ..Default::default()
        };
        world
            .scene
            .set_joint_motor(track, JointAxis::LinX, centring)?;
        let across = ROLLER_MASS * (0.25 * ROLLER * ROLLER + ROLLER_HALF * ROLLER_HALF / 3.0);
        let inertia = Vec3::new(across, across, 0.5 * ROLLER_MASS * ROLLER * ROLLER);
        rollers[i] = rigid::body(&mut world, at, ROLLER_MASS, inertia)?;
        let shaft = rigid::joint(
            &mut world,
            Some(slide),
            rollers[i],
            JointType::Revolute,
            place,
            Vec3::Z,
        )?;
        let drive = JointMotor {
            mode: JointTargetMode::Velocity,
            target_velocity: SPEED / ROLLER,
            damping: 1e5,
            ..Default::default()
        };
        world.scene.set_joint_motor(shaft, JointAxis::AngX, drive)?;
        let mut drum = ColliderDesc::new(ColliderGeometry::Cylinder {
            radius: ROLLER,
            half_height: ROLLER_HALF,
        });
        drum.parent = Some(rollers[i]);
        drum.pose = Transform::from_rotation(Quat::from_rotation_x(FRAC_PI_2));
        drum.friction = GRIP;
        // Contacts take the mean of both materials: 20 MN/m against the wheels.
        drum.contact_material.stiffness = 4e7;
        drum.contact_material.damping = 2.6e4;
        world.scene.insert_collider(drum)?;
    }
    let edge = 0.5 * WIDTH;
    for corner in &axle.corners {
        let mut tread = ColliderDesc::new(ColliderGeometry::RoundCylinder {
            half_height: TREAD_CORE,
            radius: RADIUS - edge,
            border_radius: edge,
        });
        tread.parent = Some(corner.wheel);
        tread.pose = Transform::from_rotation(Quat::from_rotation_x(FRAC_PI_2));
        tread.friction = GRIP;
        world.scene.insert_collider(tread)?;
    }
    let mut leaves = Leaves {
        world,
        axle,
        spec,
        forks,
        rollers,
        time: -1.5,
        span: STEP,
        loads: Default::default(),
        winds: Vec::new(),
        load_error: [0.0; 2],
        aside: 0.0,
        held: [0.0; 2],
        tilt: 0.0,
        gap: 0.0,
    };
    // The rollers bring the wheels up to speed before the film.
    while leaves.time < -0.5 * STEP {
        leaves.advance(STEP)?;
    }
    Ok(leaves)
}

impl Leaves {
    fn advance(&mut self, h: f64) -> Result<()> {
        for (fork, side) in self.forks.iter().zip([1.0, -1.0]) {
            let climb = (lift(self.time + h, side) - lift(self.time, side)) / h;
            let motion = SpatialVector::new(Vec3::Y * climb, Vec3::ZERO);
            self.world.scene.set_body_velocity(*fork, motion)?;
        }
        let torque = brake(self.time + 0.5 * h);
        for corner in &self.axle.corners {
            corner.set_drive(&mut self.world, -torque)?;
        }
        self.world.step(h)?;
        self.time += h;
        self.span = h;
        Ok(())
    }

    /// Upward and sideways force between a roller and its wheel, averaged over the last step (N).
    fn load(&self, wheel: BodyHandle) -> [f64; 2] {
        let pairs = self.world.contact_pairs();
        let pairs = pairs.iter().filter(|p| p.bodies.contains(&Some(wheel)));
        let mut sum = [0.0; 2];
        for p in pairs.flat_map(|p| &p.points) {
            sum[0] += p.normal_impulse * p.normal.y.abs();
            sum[1] += p.tangent_impulse.z;
        }
        sum.map(|impulse| impulse / self.span)
    }

    /// Forward and downward turn of the axle about its own line (rad).
    fn twist(&self) -> f64 {
        let pose = self.world.scene.body_pose(self.axle.axle);
        pose.map_or(0.0, |p| -(p.rotation * Vec3::X).y.asin())
    }

    fn measure(&mut self) -> Result<()> {
        let mut now = [[0.0; 2]; 2];
        let mut speeds = [0.0; 2];
        for ((value, speed), corner) in now.iter_mut().zip(&mut speeds).zip(&self.axle.corners) {
            let r = corner.reading(&self.world)?;
            self.gap = self.gap.max(r.gap);
            let [load, aside] = self.load(corner.wheel);
            self.aside = self.aside.max(aside.abs());
            *value = [r.travel, load];
            *speed = self.world.scene.body_velocity(corner.wheel)?.linear.y;
        }
        for (i, [from, to]) in [BOTH, TURNS].into_iter().enumerate() {
            if self.time < from || self.time > to {
                continue;
            }
            self.loads[i].push(now);
            let hands = loads_by_hand(now.map(|[travel, _]| travel), speeds);
            for ([_, load], hand) in now.iter().zip(hands) {
                let error = (load - hand).abs() / RATES.load;
                self.load_error[i] = self.load_error[i].max(error);
            }
        }
        let rise = (now[0][0] - now[1][0]) / (2.0 * WHEELS);
        self.tilt = self.tilt.max(rise.atan().abs());
        let twist = self.twist();
        self.winds.push([2.0 * brake(self.time), twist]);
        if self.time > BRAKES[0] + 2.0 * GRAB && self.time < BRAKES[1] {
            self.held = [self.held[0] + twist, self.held[1] + 1.0];
        }
        Ok(())
    }

    fn sheet(&self) -> Panel {
        let (width, height) = (620, 960);
        let mut sheet = Sheet::new(width, height).with_letters(21.0);
        let (load, wind) = (Area(62, 50, 530, 300), Area(62, 564, 530, 270));
        let map = sheet.axes(
            load,
            &Axes {
                x: (-60.0, 60.0),
                y: (0.0, 40.0),
                x_ticks: &[-50.0, -25.0, 0.0, 25.0, 50.0],
                y_ticks: &[0.0, 10.0, 20.0, 30.0, 40.0],
            },
        );
        for [rate, _] in rates_by_hand() {
            let line =
                [-55.0, 55.0].map(|mm: f64| (mm, 1e-3 * (load_at_rest() + rate * 1e-3 * mm)));
            sheet.curve(load, &map, line, 10.0, palette::AMBER);
        }
        // The near wheel is a thin line on top of the wider one of the far wheel.
        for (side, colour, width) in [(1, palette::VIOLET, 4.8), (0, palette::LIME, 2.0)] {
            for part in &self.loads {
                let points = part.iter().map(|l| (1e3 * l[side][0], 1e-3 * l[side][1]));
                sheet.curve(load, &map, points, width, colour);
            }
        }
        let map = sheet.axes(
            wind,
            &Axes {
                x: (0.0, 14.0),
                y: (0.0, 10.0),
                x_ticks: &[0.0, 4.0, 8.0, 12.0],
                y_ticks: &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            },
        );
        let line = [0.0, 14.0].map(|t: f64| (t, twist_by_hand(1e3 * t).to_degrees()));
        sheet.curve(wind, &map, line, 10.0, palette::AMBER);
        let points = self.winds.iter().map(|w| (1e-3 * w[0], w[1].to_degrees()));
        sheet.curve(wind, &map, points, 3.0, palette::CORAL);
        sheet.text(62, 14, "load on the wheel, kN", tone::INK);
        sheet.text(330, 388, "wheel up or down, mm", tone::INK);
        sheet.text(62, 424, "near wheel", palette::LIME);
        sheet.text(330, 424, "far wheel", palette::VIOLET);
        sheet.text(62, 454, "flat: both together   steep: in turn", tone::INK);
        sheet.text(62, 484, "the loops are the work of the dampers", tone::INK);
        sheet.text(62, 528, "twist of the axle, degrees", tone::INK);
        sheet.text(330, 868, "brake torque, kN m", tone::INK);
        sheet.text(62, 916, "pale: by hand   dark: simulated", tone::INK);
        sheet.into_panel("What the leaves carry")
    }

    /// Frame over the springs with the front pins and the shackles.
    fn draw_frame(&self, canvas: &mut Canvas, points: &[LeafPoints; 2]) {
        let beam = HEIGHT + 0.46;
        let dark = palette::GRAPHITE;
        for (p, side) in points.iter().zip([1.0, -1.0]) {
            let at = |x: f64, y: f64| Vec3::new(x, y, side * SPRINGS);
            canvas.capsule(at(-1.02, beam), at(1.02, beam), 0.05, dark);
            for x in [-1.02, 1.02] {
                canvas.cylinder(at(x, 0.0), at(x, beam), 0.05, palette::STEEL);
            }
            for pin in [p.eye, p.shackle] {
                canvas.cylinder(pin, at(pin.x, beam), 0.032, dark);
                let half = Vec3::Z * (0.5 * BROAD + 0.02);
                canvas.cylinder(pin - half, pin + half, 0.03, palette::STEEL);
            }
            for z in [-0.5 * BROAD - 0.01, 0.5 * BROAD + 0.01] {
                let shift = Vec3::Z * z;
                canvas.capsule(p.shackle + shift, p.rear_eye + shift, 0.018, palette::LIME);
            }
        }
        for (x, size) in [(-1.02, 0.05), (1.02, 0.05), (-0.12, 0.04)] {
            let at = |z: f64| Vec3::new(x, beam, z);
            canvas.capsule(at(-SPRINGS), at(SPRINGS), size, dark);
        }
    }

    /// Rollers with the forks that lift them by their shafts.
    fn draw_rollers(&self, canvas: &mut Canvas) {
        for roller in self.rollers {
            let Ok(pose) = self.world.scene.body_pose(roller) else {
                continue;
            };
            let (centre, half) = (pose.position, Vec3::Z * ROLLER_HALF);
            canvas.cylinder(centre - half, centre + half, ROLLER, palette::TEAL);
            // A pale stripe over the roller and both its faces shows it turning.
            let rim = pose.rotation * Vec3::X * (ROLLER - 0.012);
            canvas.cylinder(
                centre + rim - half,
                centre + rim + half,
                0.026,
                palette::IVORY,
            );
            for face in [half * -1.01, half * 1.01] {
                canvas.capsule(centre + face, centre + rim + face, 0.026, palette::IVORY);
            }
            let shaft = half + Vec3::Z * 0.05;
            canvas.cylinder(centre - shaft, centre + shaft, 0.035, palette::GRAPHITE);
            for end in [centre - shaft, centre + shaft] {
                canvas.cylinder(end.with_y(0.0), end, 0.03, palette::GRAPHITE);
                canvas.cylinder(end.with_y(0.0), end.with_y(0.16), 0.045, palette::STEEL);
            }
        }
    }

    fn draw_dampers(&self, canvas: &mut Canvas) {
        let Ok(axle) = self.world.scene.body_pose(self.axle.axle) else {
            return;
        };
        for side in [1.0, -1.0] {
            let beside = |v: Vec3| Vec3::new(v.x, v.y, side * v.z);
            let top = Vec3::Y * HEIGHT + beside(self.spec.damper_body);
            let foot = axle.transform_point(beside(self.spec.damper_axle));
            canvas.cylinder(foot, foot.lerp(top, 0.55), 0.034, palette::GRAPHITE);
            canvas.cylinder(foot, top, 0.016, palette::IVORY);
        }
    }
}

/// Point at the share `u` of a half of the main leaf from the clamp to the eye, and the slope
/// there: a beam that is clamped along the axle and loaded at its end.
fn half_curve(seat: Vec3, eye: Vec3, along: Vec3, u: f64) -> (Vec3, Vec3) {
    let chord = eye - seat;
    let length = chord.length();
    let ahead = chord / length;
    let up = Vec3::Z.cross(ahead);
    let slope = along.dot(up) / along.dot(ahead);
    let bend = slope * length * u * (1.0 + u * (0.5 * u - 1.5));
    let turn = slope * (1.0 + u * (1.5 * u - 3.0));
    (
        seat + chord * u + up * bend,
        (ahead + up * turn).normalize(),
    )
}

/// Upward normal of a leaf with the slope `slope`.
fn upward(slope: Vec3) -> Vec3 {
    let up = Vec3::Z.cross(slope);
    if up.y < 0.0 { -up } else { up }
}

/// Point `s` metres along a leaf that lies `deep` below the main leaf, and its upward normal.
/// Every leaf keeps its length, so its points slide along the main leaf by the depth times the
/// turn of the stack.
fn leaf_point(seat: Vec3, eye: Vec3, along: Vec3, deep: f64, s: f64) -> (Vec3, Vec3) {
    let length = eye.distance(seat);
    let clamp = upward(along);
    let mut main = s;
    for _ in 0..6 {
        let (_, slope) = half_curve(seat, eye, along, (main / length).clamp(0.0, 1.0));
        main = s - deep * clamp.dot(slope);
    }
    let u = (main / length).clamp(0.0, 1.0);
    let (at, slope) = half_curve(seat, eye, along, u);
    let up = upward(slope);
    (at + slope * (main - u * length) - up * deep, up)
}

/// One stack of leaves in two colours, its clamp on the axle and a pointer that turns with it.
fn draw_stack(canvas: &mut Canvas, p: &LeafPoints) {
    const PIECES: usize = 24;
    let broad = Vec3::Z * (0.5 * BROAD);
    let half = 0.47 * THICK;
    for (eye, along) in [(p.eye, p.along), (p.rear_eye, -p.along)] {
        for leaf in 0..LEAVES {
            let place = |s: f64| leaf_point(p.seat, eye, along, leaf as f64 * THICK, s);
            let length = HALF - leaf as f64 * SHORTER;
            let colour = COLOURS[leaf % 2];
            let ring = |k: usize| {
                let (at, up) = place(length * k as f64 / PIECES as f64);
                let up = up * half;
                [
                    at + up + broad,
                    at + up - broad,
                    at - up - broad,
                    at - up + broad,
                ]
            };
            let middle = |ring: &[Vec3; 4]| ring.iter().fold(Vec3::ZERO, |a, b| a + *b) / 4.0;
            let rings: Vec<[Vec3; 4]> = (0..=PIECES).map(ring).collect();
            for pair in rings.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                let inside = 0.5 * (middle(&a) + middle(&b));
                for k in 0..4 {
                    let j = (k + 1) % 4;
                    canvas.quad([a[k], b[k], b[j], a[j]], inside, colour);
                }
            }
            canvas.quad(rings[PIECES], middle(&rings[PIECES - 1]), colour);
            // Marks on the leaf edges, in one line while the stack is flat.
            let face = Vec3::Z * (p.seat.z.signum() * (0.5 * BROAD + 0.001));
            let [(a, up), (b, _)] = [place(0.155), place(0.167)];
            let up = up * half;
            let mark = [a + up + face, b + up + face, b - up + face, a - up + face];
            canvas.quad(mark, a, palette::GRAPHITE);
        }
    }
    let up = upward(p.along);
    let frame = Quat::from_rotation_z(p.along.y.atan2(p.along.x));
    let deep = LEAVES as f64 * THICK;
    let block = Vec3::new(0.055, 0.5 * deep + 0.022, 0.5 * BROAD + 0.014);
    let middle = p.seat - up * (0.5 * (deep - THICK));
    canvas.cuboid(Transform::new(middle, frame), block, palette::GRAPHITE);
    let tip = p.seat + up * 0.3;
    canvas.capsule(p.seat, tip, 0.012, palette::AMBER);
    canvas.ball(tip, 0.026, palette::AMBER);
}

impl Scene for Leaves {
    fn slowdown(&self) -> f64 {
        let [from, to] = SLOW;
        let slow = ease(self.time, [from - EASE, from]) - ease(self.time, [to, to + EASE]);
        SLOWER.powf(slow)
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP).ceil().max(1.0) as usize;
        for _ in 0..steps {
            self.advance(dt / steps as f64)?;
        }
        self.measure()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        canvas.side = Some(0.34);
        let Ok(points) = self.axle.points(&self.world) else {
            return;
        };
        self.draw_frame(canvas, &points);
        self.draw_rollers(canvas);
        self.draw_dampers(canvas);
        canvas.hero(|canvas| points.iter().for_each(|p| draw_stack(canvas, p)));
        canvas.capsule(points[0].seat, points[1].seat, 0.05, palette::AMBER);
        for corner in &self.axle.corners {
            if let Ok(pose) = self.world.scene.body_pose(corner.wheel) {
                outdoor::wheel(canvas, pose, RADIUS, WIDTH, palette::STEEL);
            }
        }
        let near = ease(self.time, COME_CLOSE);
        let far = Vec3::new(0.0, HEIGHT - 0.12, 0.0);
        let close = Vec3::new(0.0, HEIGHT + 0.04, SPRINGS);
        canvas.focus = Some(far.lerp(close, near));
        canvas.locked = true;
        if let View::Fixed(view) = SPEC.view {
            let [distance, yaw, pitch] = [0, 1, 2].map(|i| FAR[i] + (NEAR[i] - FAR[i]) * near);
            canvas.camera = Some(crate::render::draw::Camera {
                distance,
                yaw,
                pitch,
                ..view
            });
        }
        canvas.panel_with(|| self.sheet());
        canvas.reserve(["brakes on, four times slower"]);
        let slow = self.slowdown() > 0.5 * SLOWER;
        canvas.text(if self.time < BOTH[0] {
            "leaves at rest"
        } else if self.time < 0.5 * (BOTH[1] + TURNS[0]) {
            "both wheels up and down"
        } else if self.time < TURNS[1] {
            "one wheel up, one down"
        } else if slow && brake(self.time) > 0.5 * BRAKE {
            "brakes on, four times slower"
        } else if slow {
            "four times slower"
        } else {
            "wheels rolling"
        });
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
        let twist = self.held[0] / self.held[1].max(1.0);
        let hand = twist_by_hand(2.0 * BRAKE);
        let last = self.winds.last().map_or(f64::INFINITY, |w| w[1].abs());
        vec![
            Check::at_most(
                "wheel load off the hand value, both together",
                100.0 * self.load_error[0],
                3.0,
                "%",
            ),
            Check::at_most(
                "wheel load off the hand value, one up, one down",
                100.0 * self.load_error[1],
                3.0,
                "%",
            ),
            Check::at_most(
                "sideways force on a wheel over its load at rest",
                100.0 * self.aside / RATES.load,
                2.0,
                "%",
            ),
            Check::at_most(
                "twist when braking off the hand value",
                100.0 * (twist / hand - 1.0).abs(),
                5.0,
                "%",
            ),
            Check::at_least("twist when braking", twist.to_degrees(), 5.0, "deg"),
            Check::at_most("twist left at the end", last.to_degrees(), 0.1, "deg"),
            Check::at_least("tilt of the axle", self.tilt.to_degrees(), 4.0, "deg"),
            Check::at_most("closing gap of the springs", 1e3 * self.gap, 0.05, "mm"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::run::rehearse;
    use eframe::egui::{Pos2, Rect, pos2};

    /// End of the run in the film (s).
    const END: f64 = 11.6;

    #[test]
    fn the_camera_glides_and_keeps_the_near_spring_in_the_picture() {
        let mut scene = leaves().unwrap();
        let mut margin = f32::INFINITY;
        let path = rehearse(&SPEC, &mut scene, |scene, canvas, camera, _| {
            let picture = pos2(1920.0 * canvas.view_share(), 1080.0);
            let picture = Rect::from_min_max(Pos2::ZERO, picture);
            let p = scene.axle.points(&scene.world).unwrap()[0];
            for p in [p.eye, p.seat, p.rear_eye, p.shackle] {
                let at = camera.project(p, picture).0;
                let high = (picture.max.x - at.x).min(picture.max.y - at.y);
                margin = margin.min(at.x.min(at.y - 145.0)).min(high);
            }
        });
        println!("{}", path.report());
        println!(
            "least margin {margin:.0} px, run ends at {:.2} s",
            scene.time
        );
        assert!(!path.report().contains("WARNING"), "{}", path.report());
        assert!(margin > 30.0, "{margin}");
        assert!((scene.time - END).abs() < 0.1);
    }

    /// A bent half starts along the clamp and ends at the eye; a deeper leaf keeps its length.
    #[test]
    fn bent_leaves_keep_their_ends_and_lengths() {
        let along = Vec3::new(0.1_f64.cos(), 0.1_f64.sin(), 0.0);
        let eye = Vec3::X * HALF;
        let (start, slope) = half_curve(Vec3::ZERO, eye, along, 0.0);
        assert!(start.length() < 1e-12 && (slope - along).length() < 1e-9);
        assert!((half_curve(Vec3::ZERO, eye, along, 1.0).0 - eye).length() < 1e-12);
        let point = |deep: f64, k: usize| {
            let s = 0.3 * k as f64 / 300.0;
            leaf_point(Vec3::ZERO, eye, along, deep, s).0
        };
        let length = |deep: f64| -> f64 {
            let pieces = (0..300).map(|k| point(deep, k).distance(point(deep, k + 1)));
            pieces.sum()
        };
        assert!((length(0.088) - 0.3).abs() < 1e-3, "{}", length(0.088));
        let slid = point(0.0, 300) - point(0.088, 300);
        assert!(slid.x.abs() > 2e-3, "{slid}");
    }
}
