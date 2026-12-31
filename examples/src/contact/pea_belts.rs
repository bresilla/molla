use super::pea_crop::{
    PEA_MASS, PEA_RADIUS, PEA_YELLOW, POD, SHELL_MASS, Stuff, between_shots, draw_shell,
    half_shell, pea, slab,
};
use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_sim::ColliderMass;
use molla_sim::runtime::{BodyKind, ColliderDesc};

pub const SPEC: Spec = Spec {
    name: "pea_belts",
    about: "Peas roll down two sloping belts while flat shells ride up, and a fan blows the last leaves aside.",
    look_for: "round peas roll to the middle, flat pieces travel up and over the edge, the wind carries leaves past the pea tray, and a few peas miss their tray: they bounce among the leaves or ride out in the hollow of a shell.",
    view: View::Fixed(SHOTS[0]),
    seconds: 15.0,
    limits: Limits {
        budget: 3600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const SLOW: f64 = 2.0;
/// Longest solver step (s).
const STEP: f64 = 1.0e-4;
const GRAVITY: f64 = 9.81;
/// Rise of the left and of the right belt from the horizontal (rad).
const SLOPES: [f64; 2] = [23.4_f64.to_radians(), 33.0_f64.to_radians()];
const BELT_SPEED: f64 = 0.5;
const BELT_LENGTH: f64 = 0.50;
/// Half width of the middle belt and height of its top (m).
const MIDDLE: f64 = 0.10;
const TOP: f64 = 0.26;
const MIDDLE_SPEED: f64 = 0.5;
/// Fall of the middle belt towards its open end (rad), and where that end lies (m).
const FALL: f64 = 3.0_f64.to_radians();
const END: f64 = 0.42;
/// Height of the skirts along the belts (m).
const SKIRT: f64 = 0.06;
/// Half width of the sloping belts (m).
const REACH: f64 = 0.25;
const THICK: f64 = 0.006;
const BELT: Stuff = Stuff {
    stiffness: 2e3,
    damping: 0.2,
    friction: 0.6,
};
/// Peas, trays and skirts. A pea falling on a tray keeps about 0.6 of its speed, as measured for green peas on steel.
const PEA: Stuff = Stuff {
    damping: 0.12,
    friction: 0.2,
    ..BELT
};
/// Shells and leaves; the solver averages the damping of the two bodies in a contact.
const FLAT: Stuff = Stuff {
    damping: 0.58,
    friction: 1.0,
    ..BELT
};
const LEAF: Vec3 = Vec3::new(0.018, 0.0005, 0.011);
const LEAF_MASS: f64 = 2e-4;
const WIND: f64 = 5.0;
/// Box in which the fan blows along +x (m).
const JET: [Vec3; 2] = [Vec3::new(-0.14, 0.08, 0.42), Vec3::new(0.35, 0.24, 0.75)];
/// Outer edge of the pea tray, where the leaf tray begins (m).
const SPLIT: f64 = 0.28;
/// Height above the belts from which the pieces drop (m).
const DROP: f64 = 0.05;
/// Time between two pieces of crop (s).
const FEED: f64 = 0.015;
const PIECES: usize = 240;
/// Radius of the ring of the fan (m).
const FAN: f64 = 0.13;
/// Streaks drawn in the air stream.
const STREAKS: usize = 26;
/// The whole machine, and the end of the middle belt with the air stream.
const SHOTS: [Camera; 2] = [
    camera([0.0, 0.20, 0.22], 1.90, 0.10, 0.50),
    camera([0.06, 0.20, 0.30], 1.55, 0.18, 0.50),
];
/// Film time in which the camera moves from the first shot to the second (s).
const MOVE: [f64; 2] = [3.5, 6.5];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Pea,
    Shell,
    Leaf,
}

impl Kind {
    fn mass(self) -> f64 {
        match self {
            Self::Pea => PEA_MASS,
            Self::Shell => SHELL_MASS,
            Self::Leaf => LEAF_MASS,
        }
    }

    /// Falling speed at which air drag carries the piece (m/s).
    fn fall_speed(self) -> f64 {
        match self {
            Self::Pea => 10.0,
            Self::Shell => 4.24,
            Self::Leaf => 1.5,
        }
    }

    /// Air drag of a piece moving at `velocity` in the wind `air` (N).
    fn drag(self, velocity: Vec3, air: Vec3) -> Vec3 {
        let flow = air - velocity;
        flow * (self.mass() * GRAVITY * flow.length() / self.fall_speed().powi(2))
    }
}

struct Piece {
    body: BodyHandle,
    kind: Kind,
    /// Release time and place (s, m).
    start: f64,
    at: Vec3,
    released: bool,
}

/// Where a piece has come to.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Waiting,
    Moving,
    Outside,
    PeaTray,
    LeafTray,
    Lost,
}

struct Belts {
    world: RigidWorld,
    pieces: Vec<Piece>,
    time: f64,
    trials: Trials,
}

/// Measurements on single pieces, in percent of the expected value.
struct Trials {
    /// Largest error of a rolling pea's acceleration on the two moving belts.
    rolling: f64,
    /// Largest slip of a shell lying on the two sloping belts.
    slip: f64,
    /// Speed error of a shell lying on the middle belt.
    belt: f64,
    /// Largest error of the terminal fall speeds.
    falling: f64,
}

/// Empty world in which contacts act through their springs only.
fn spring_world() -> Result<RigidWorld> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 1;
    world.solver.contact_impacts = false;
    Ok(world)
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(belts_scene()?))
}

fn belts_scene() -> Result<Belts> {
    let trials = trials()?;
    let mut world = spring_world()?;
    rigid::ground(&mut world, 0.5)?;
    frame(&mut world)?;
    let mut pieces = Vec::new();
    for i in 0..PIECES {
        let (kind, across) = load(i);
        // Pieces wait in rows far above the belts until their release.
        let wait = Vec3::new(0.1 * (i % 15) as f64, 5.0 + 0.1 * (i / 15) as f64, 0.0);
        let body = piece(&mut world, kind, Transform::from_translation(wait))?;
        world.scene.set_body_kind(body, BodyKind::Fixed)?;
        let along = -0.20 + 0.25 * spread(i, 0.754_877);
        pieces.push(Piece {
            body,
            kind,
            start: i as f64 * FEED,
            at: Vec3::new(across, surface(across) + DROP, along),
            released: false,
        });
    }
    Ok(Belts {
        world,
        pieces,
        time: 0.0,
        trials,
    })
}

/// Kind of piece `i` and the distance from the middle at which it drops.
fn load(i: usize) -> (Kind, f64) {
    let side = if i.is_multiple_of(2) { -1.0 } else { 1.0 };
    let out = side * (0.17 + 0.17 * spread(i, 0.618_034));
    match i % 15 {
        2 | 7 | 11 => (Kind::Shell, out),
        5 => (Kind::Leaf, out),
        9 | 12 => (Kind::Leaf, 0.10 * spread(i, 0.618_034) - 0.05),
        _ => (Kind::Pea, out),
    }
}

/// Evenly spread value in 0..1 for index `i`.
fn spread(i: usize, step: f64) -> f64 {
    (i as f64 * step).fract()
}

fn piece(world: &mut RigidWorld, kind: Kind, pose: Transform) -> Result<BodyHandle> {
    match kind {
        Kind::Pea => pea(world, pose.position, PEA),
        Kind::Shell => half_shell(world, pose, -1.0, FLAT),
        Kind::Leaf => {
            let body = rigid::body(world, pose, LEAF_MASS, rigid::box_inertia(LEAF_MASS, LEAF))?;
            slab(world, body, Transform::IDENTITY, LEAF, FLAT)?;
            Ok(body)
        }
    }
}

/// Pose, half extents and surface velocity of the left, right and middle belt.
fn belts() -> [(Transform, Vec3, Vec3); 3] {
    let sloping = |side: f64, slope: f64| {
        let up = Vec3::new(side * slope.cos(), slope.sin(), 0.0);
        let normal = Vec3::new(-side * slope.sin(), slope.cos(), 0.0);
        let foot = Vec3::new(side * (MIDDLE + 0.004), TOP + 0.012, 0.0);
        let centre = foot + up * 0.5 * BELT_LENGTH - normal * THICK;
        let turn = Quat::from_rotation_z(side * slope);
        let half = Vec3::new(0.5 * BELT_LENGTH, THICK, REACH);
        (
            Transform::new(centre, turn),
            half,
            Vec3::X * side * BELT_SPEED,
        )
    };
    let half = Vec3::new(MIDDLE + 0.02, THICK, 0.5 * (END + REACH) / FALL.cos());
    let turn = Quat::from_rotation_x(FALL);
    let back = Vec3::new(0.0, TOP, -REACH);
    let middle = Transform::new(back + turn * Vec3::new(0.0, -THICK, half.z), turn);
    [
        sloping(-1.0, SLOPES[0]),
        sloping(1.0, SLOPES[1]),
        (middle, half, Vec3::Z * MIDDLE_SPEED),
    ]
}

/// Height of the belts at the distance `x` from the middle.
fn surface(x: f64) -> f64 {
    let slope = SLOPES[usize::from(x > 0.0)];
    TOP + 0.012 + (x.abs() - MIDDLE).max(0.0) * slope.tan()
}

fn add_belt(
    world: &mut RigidWorld,
    frame: BodyHandle,
    belt: (Transform, Vec3, Vec3),
) -> Result<()> {
    let (pose, half, velocity) = belt;
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.parent = Some(frame);
    desc.pose = pose;
    desc.friction = BELT.friction;
    desc.mass = ColliderMass::Mass(0.0);
    desc.contact_material.stiffness = BELT.stiffness;
    desc.contact_material.damping = BELT.damping;
    desc.surface_velocity = velocity;
    world.scene.insert_collider(desc)?;
    Ok(())
}

/// Skirts that keep the crop on the belts, as poses and half extents: along the front and back of
/// the sloping belts, 5 mm below their lower edges, and around the middle belt up to its open end.
fn skirts() -> Vec<(Transform, Vec3)> {
    let [left, right, middle] = belts();
    let mut skirts = Vec::new();
    for (pose, half, _) in [left, right] {
        for s in [-1.0, 1.0] {
            let at = Vec3::new(0.0, 0.5 * SKIRT, s * (REACH + 0.004));
            let size = Vec3::new(half.x, 0.5 * SKIRT + THICK, 0.004);
            skirts.push((pose.compose(&Transform::from_translation(at)), size));
        }
    }
    for s in [-1.0, 1.0] {
        let at = Vec3::new(s * (MIDDLE + 0.006), TOP - 0.017, 0.0);
        let size = Vec3::new(0.002, 0.024, REACH);
        skirts.push((Transform::from_translation(at), size));
        let long = 0.5 * (END - REACH);
        let at = Vec3::new(s * (MIDDLE + 0.006), 0.5 * SKIRT, middle.1.z - long);
        let size = Vec3::new(0.004, 0.5 * SKIRT + THICK, long);
        skirts.push((middle.0.compose(&Transform::from_translation(at)), size));
    }
    let at = Vec3::new(0.0, TOP + 0.5 * SKIRT, -REACH - 0.004);
    let size = Vec3::new(MIDDLE + 0.02, 0.5 * SKIRT + 2.0 * THICK, 0.004);
    skirts.push((Transform::from_translation(at), size));
    skirts
}

/// Trays as inner low and high corners: left, right, peas, leaves.
fn trays() -> [[Vec3; 2]; 4] {
    [
        [Vec3::new(-1.02, 0.01, -0.36), Vec3::new(-0.48, 0.10, 0.345)],
        [Vec3::new(0.46, 0.01, -0.36), Vec3::new(1.02, 0.10, 0.345)],
        [Vec3::new(-0.16, 0.01, 0.36), Vec3::new(SPLIT, 0.08, 0.80)],
        [
            Vec3::new(SPLIT + 0.006, 0.01, 0.36),
            Vec3::new(0.95, 0.08, 0.80),
        ],
    ]
}

/// Floor and four sides of a tray as centres and half extents; trays that
/// stand in front of the machine have a low lip towards the viewer.
fn tray_parts([low, high]: [Vec3; 2]) -> [(Vec3, Vec3); 5] {
    let (centre, half) = ((low + high) * 0.5, (high - low) * 0.5);
    let wall = 0.003;
    let end = Vec3::new(wall, half.y, half.z);
    let side = Vec3::new(half.x + 2.0 * wall, half.y, wall);
    let near = if low.z > 0.0 { 0.72 } else { 1.0 };
    let lip = side.with_y(near * half.y);
    [
        (centre.with_y(0.005), Vec3::new(half.x, 0.005, half.z)),
        (centre - Vec3::X * (half.x + wall), end),
        (centre + Vec3::X * (half.x + wall), end),
        (centre - Vec3::Z * (half.z + wall), side),
        (
            (centre + Vec3::Z * (half.z + wall)).with_y(low.y + lip.y),
            lip,
        ),
    ]
}

fn frame(world: &mut RigidWorld) -> Result<()> {
    let frame = rigid::fixed(world, Transform::IDENTITY)?;
    for belt in belts() {
        add_belt(world, frame, belt)?;
    }
    let trays = trays().into_iter().flat_map(tray_parts);
    let trays = trays.map(|(at, half)| (Transform::from_translation(at), half));
    for (pose, half) in skirts().into_iter().chain(trays) {
        slab(world, frame, pose, half, PEA)?;
    }
    Ok(())
}

/// Air speed at the place `at` when the fan blows at `speed`.
fn wind(at: Vec3, speed: f64) -> Vec3 {
    let [low, high] = JET;
    let within = at.cmpge(low).all() && at.cmple(high).all();
    if within { Vec3::X * speed } else { Vec3::ZERO }
}

/// Step with the air drag of every piece in `flying` while the fan blows at `speed`.
fn step_in_air(
    world: &mut RigidWorld,
    h: f64,
    flying: &[(BodyHandle, Kind)],
    speed: f64,
) -> Result<()> {
    world.step_with_forces(
        h,
        |_, _| false,
        |scene, state, _, wrenches| {
            let (poses, speeds) = (state.body_q.host()?, state.body_qd.host()?);
            for &(body, kind) in flying {
                if let Some(i) = scene.body_index(body).map(|i| i.index()) {
                    let drag = kind.drag(speeds[i].linear, wind(poses[i].position, speed));
                    wrenches[i].linear += drag;
                }
            }
            Ok(())
        },
    )?;
    Ok(())
}

fn trials() -> Result<Trials> {
    let mut trials = Trials {
        rolling: 0.0,
        slip: 0.0,
        belt: 0.0,
        falling: 0.0,
    };
    let velocity =
        |world: &RigidWorld, b| -> Result<Vec3> { Ok(world.scene.body_velocity(b)?.linear) };

    // One pea and one shell on each belt, without air.
    let [left, right, middle] = belts();
    for (k, belt) in [left, right, middle].into_iter().enumerate() {
        let mut world = spring_world()?;
        let frame = rigid::fixed(&mut world, Transform::IDENTITY)?;
        add_belt(&mut world, frame, belt)?;
        let (pose, half, moving) = belt;
        let on = |x: f64, z: f64, high: f64| {
            let at = pose.transform_point(Vec3::new(x, half.y + high, z));
            Transform::new(at, pose.rotation)
        };
        let flat = piece(&mut world, Kind::Shell, on(0.0, -0.2, POD.y))?;
        let round = piece(&mut world, Kind::Pea, on(0.0, 0.2, PEA_RADIUS))?;
        let run = pose.rotation * moving;
        for _ in 0..3000 {
            world.step(STEP)?;
        }
        let before = velocity(&world, round)?;
        for _ in 0..750 {
            world.step(STEP)?;
        }
        let gain = (velocity(&world, round)? - before) / (750.0 * STEP);
        // The shell needs longer until it moves with the belt.
        for _ in 0..2250 {
            world.step(STEP)?;
        }
        let off = 100.0 * (1.0 - velocity(&world, flat)?.dot(run) / run.length_squared());
        if k < 2 {
            let expected = GRAVITY * SLOPES[k].sin() / 1.4;
            let downhill = -gain.dot(run.normalize());
            trials.rolling = trials
                .rolling
                .max(100.0 * (downhill / expected - 1.0).abs());
            trials.slip = trials.slip.max(off);
        } else {
            trials.belt = off.abs();
        }
    }

    // Free fall of each kind in still air until the speed holds.
    let mut world = spring_world()?;
    let mut falling = Vec::new();
    for (i, kind) in [Kind::Pea, Kind::Shell, Kind::Leaf].into_iter().enumerate() {
        let at = Transform::from_translation(Vec3::new(i as f64 - 1.0, 100.0, 0.0));
        falling.push((piece(&mut world, kind, at)?, kind));
    }
    for _ in 0..5000 {
        step_in_air(&mut world, 1e-3, &falling, 0.0)?;
    }
    for &(body, kind) in &falling {
        let error = velocity(&world, body)?.length() / kind.fall_speed() - 1.0;
        trials.falling = trials.falling.max(100.0 * error.abs());
    }
    Ok(trials)
}

/// Where a released piece at the position `at` has come to.
fn place_of(at: Vec3) -> Place {
    let into = |[low, high]: [Vec3; 2]| {
        at.x > low.x && at.x < high.x && at.z > low.z && at.z < high.z && at.y < high.y
    };
    let [left, right, peas, leaves] = trays();
    if at.y < 0.0 || at.x.abs() > 1.2 || at.z.abs() > 0.85 {
        Place::Lost
    } else if into(left) || into(right) {
        Place::Outside
    } else if into(peas) {
        Place::PeaTray
    } else if into(leaves) {
        Place::LeafTray
    } else if at.y < 0.1 {
        Place::Lost
    } else {
        Place::Moving
    }
}

impl Belts {
    fn pose(&self, body: BodyHandle) -> Transform {
        let pose = self.world.scene.body_pose(body);
        pose.unwrap_or(Transform::IDENTITY)
    }

    fn place(&self, piece: &Piece) -> Place {
        if !piece.released {
            return Place::Waiting;
        }
        place_of(self.pose(piece.body).position)
    }

    /// Pieces of the wanted kinds that lie in one of `places` (%).
    fn share(&self, wanted: &[Kind], places: &[Place]) -> f64 {
        let ours = || self.pieces.iter().filter(|p| wanted.contains(&p.kind));
        let there = ours().filter(|p| places.contains(&self.place(p)));
        100.0 * there.count() as f64 / ours().count() as f64
    }

    fn count(&self, wanted: Place, kinds: &[Kind]) -> usize {
        self.pieces
            .iter()
            .filter(|p| kinds.contains(&p.kind) && self.place(p) == wanted)
            .count()
    }

    /// Pieces in none of the trays that lie still, or that still move or wait.
    fn outside(&self, resting: bool) -> usize {
        let still = |p: &Piece| {
            let velocity = self.world.scene.body_velocity(p.body);
            p.released && velocity.is_ok_and(|v| v.linear.length() < 0.02)
        };
        let trays = [Place::Outside, Place::PeaTray, Place::LeafTray];
        let out = |p: &&Piece| !trays.contains(&self.place(p)) && still(p) == resting;
        self.pieces.iter().filter(out).count()
    }

    fn release(&mut self) -> Result<()> {
        for (i, piece) in self.pieces.iter_mut().enumerate() {
            if piece.released || piece.start > self.time {
                continue;
            }
            // Every second shell lies with its hollow side down.
            let over = if (i / 2) % 2 == 1 {
                std::f64::consts::PI
            } else {
                0.0
            };
            let turn = Quat::from_rotation_y(piece.start * 40.0) * Quat::from_rotation_x(over);
            let scene = &mut self.world.scene;
            scene.set_body_kind(piece.body, BodyKind::Dynamic)?;
            scene.set_body_pose(piece.body, Transform::new(piece.at, turn))?;
            scene.set_body_velocity(piece.body, SpatialVector::ZERO)?;
            piece.released = true;
        }
        Ok(())
    }

    fn draw_belts(&self, canvas: &mut Canvas) {
        let colours = [palette::TEAL, palette::VIOLET, palette::SKY];
        for (k, ((pose, half, moving), colour)) in belts().into_iter().zip(colours).enumerate() {
            canvas.cuboid(pose, half, colour);
            // Cross ribs move with the belt surface.
            let along = moving.normalize();
            let length = 2.0 * along.abs().dot(half);
            let pitch = length / 10.0;
            let shift = (self.time * moving.length()).rem_euclid(pitch);
            for i in 0..10 {
                let at = along * (i as f64 * pitch + shift - 0.5 * length) + Vec3::Y * half.y;
                let rib = if k < 2 {
                    Vec3::new(0.003, 0.0006, half.z)
                } else {
                    Vec3::new(half.x, 0.0006, 0.003)
                };
                let paint = palette::mix(colour, palette::IVORY, 0.5);
                canvas.cuboid(pose.compose(&Transform::from_translation(at)), rib, paint);
            }
        }
    }

    /// Legs, trays and the fan.
    fn draw_stand(&self, canvas: &mut Canvas) {
        // The sloping belts stand on their high ends, the middle one behind the pea tray.
        let feet = [
            (&[-0.8][..], [-0.9, 0.9]),
            (&[0.8][..], [-0.9, 0.9]),
            (&[-0.8, 0.8][..], [-0.9, 0.5]),
        ];
        for ((pose, half, _), (across, along)) in belts().into_iter().zip(feet) {
            for z in along {
                for &x in across {
                    let head = pose.transform_point(Vec3::new(x * half.x, -half.y, z * half.z));
                    canvas.cylinder(head.with_y(0.0), head, 0.010, palette::GRAPHITE);
                }
            }
        }
        let paints = [
            palette::AMBER,
            palette::AMBER,
            palette::CORAL,
            palette::AMBER,
        ];
        for (tray, paint) in trays().into_iter().zip(paints) {
            for (at, half) in tray_parts(tray) {
                canvas.cuboid(Transform::from_translation(at), half, paint);
            }
        }

        for (pose, half) in skirts() {
            canvas.cuboid(pose, half, palette::IVORY);
        }

        // Fan: a ring on a post with turning blades.
        let hub = Vec3::new(JET[0].x - 0.05, 0.17, 0.5 * (JET[0].z + JET[1].z));
        let foot = hub - Vec3::X * 0.05;
        canvas.cylinder(foot.with_y(0.0), foot, 0.012, palette::GRAPHITE);
        canvas.cylinder(foot, hub + Vec3::X * 0.02, 0.022, palette::VIOLET);
        let rim = |i: usize| {
            let turn = Quat::from_rotation_x(i as f64 * std::f64::consts::TAU / 36.0);
            hub + turn * Vec3::Y * FAN
        };
        for i in 0..36 {
            canvas.capsule(rim(i), rim(i + 1), 0.007, palette::VIOLET);
        }
        for i in 0..5 {
            let t = 25.0 * self.time + i as f64 * std::f64::consts::TAU / 5.0;
            let turn = Quat::from_rotation_x(t);
            let at = hub + Vec3::X * 0.02 + turn * Vec3::Y * 0.5 * FAN;
            let tilt = turn * Quat::from_rotation_y(0.6);
            canvas.cuboid(
                Transform::new(at, tilt),
                Vec3::new(0.002, 0.5 * FAN - 0.01, 0.030),
                palette::ROSE,
            );
        }
    }

    /// Streaks that drift with the air of the fan, thinner at both ends of the stream.
    fn draw_wind(&self, canvas: &mut Canvas) {
        let [low, high] = JET;
        let size = high - low;
        for i in 0..STREAKS {
            let place = Vec3::new(
                (spread(i, 0.618_034) + self.time * WIND / size.x).fract(),
                spread(i, 0.754_877) * 0.9 + 0.05,
                spread(i, 0.569_840) * 0.9 + 0.05,
            );
            let head = low + place * size;
            let tail = head.with_x((head.x - 0.10).max(low.x));
            let thick = 0.0022 * (std::f64::consts::PI * place.x).sin();
            canvas.polyline(&[tail, head], thick.max(2e-4), palette::SKY);
        }
    }

    fn draw_crop(&self, canvas: &mut Canvas) {
        let leaf = Color32::from_rgb(24, 92, 48);
        for piece in self.pieces.iter().filter(|p| p.released) {
            let pose = self.pose(piece.body);
            match piece.kind {
                Kind::Pea => canvas.ball(pose.position, PEA_RADIUS, PEA_YELLOW),
                Kind::Leaf => canvas.cuboid(pose, LEAF, leaf),
                Kind::Shell => draw_shell(canvas, pose, -1.0, palette::LIME),
            }
        }
    }
}

impl Scene for Belts {
    fn slowdown(&self) -> f64 {
        SLOW
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        self.release()?;
        let loose = self.pieces.iter().filter(|p| p.released);
        let flying: Vec<_> = loose.map(|p| (p.body, p.kind)).collect();
        let steps = (dt / STEP).ceil() as usize;
        for _ in 0..steps {
            step_in_air(&mut self.world, dt / steps as f64, &flying, WIND)?;
        }
        self.time += dt;
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.camera = Some(between_shots(SHOTS, MOVE, self.time * SLOW));
        canvas.tile = Some(tile::ROBOT);
        self.draw_stand(canvas);
        self.draw_wind(canvas);
        canvas.hero(|canvas| {
            self.draw_belts(canvas);
            self.draw_crop(canvas);
        });
        let all = |kinds: &[Kind]| {
            self.pieces
                .iter()
                .filter(|p| kinds.contains(&p.kind))
                .count()
        };
        let flat = [Kind::Shell, Kind::Leaf];
        let peas = all(&[Kind::Pea]);
        canvas.text(format!(
            "peas in the red tray                  {:3} of {peas}",
            self.count(Place::PeaTray, &[Kind::Pea])
        ));
        canvas.text(format!(
            "shells and leaves in the amber trays  {:3} of {}",
            self.count(Place::Outside, &flat) + self.count(Place::LeafTray, &flat),
            all(&flat)
        ));
        canvas.text(format!(
            "wind {WIND:.0} m/s   shown at 1/{SLOW:.0} of real speed"
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let flat = [Kind::Shell, Kind::Leaf];
        let aside = [Place::Outside, Place::LeafTray];
        vec![
            Check::at_most(
                "rolling pea off g sin(slope) / 1.4",
                self.trials.rolling,
                3.0,
                "%",
            ),
            Check::at_most(
                "shell carried off the belt speed",
                self.trials.belt,
                1.0,
                "%",
            ),
            Check::at_most(
                "slip of a shell on a sloping belt",
                self.trials.slip,
                5.0,
                "%",
            ),
            Check::at_most("terminal fall speed error", self.trials.falling, 2.0, "%"),
            Check::at_least(
                "peas in the pea tray",
                self.share(&[Kind::Pea], &[Place::PeaTray]),
                95.0,
                "%",
            ),
            Check::at_least(
                "shells and leaves in the other trays",
                self.share(&flat, &aside),
                90.0,
                "%",
            ),
            Check::at_most(
                "pieces resting outside the trays",
                self.outside(true) as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "pieces moving outside the trays at the end",
                self.outside(false) as f64,
                0.0,
                "",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where a piece that leaves the open end of the middle belt comes down.
    fn landing(kind: Kind, speed: f64) -> Place {
        let mut world = spring_world().unwrap();
        frame(&mut world).unwrap();
        let end = Vec3::new(0.0, TOP - (END + REACH) * FALL.tan() + 0.01, END + 0.02);
        let body = piece(&mut world, kind, Transform::from_translation(end)).unwrap();
        let leaving = SpatialVector::new(Vec3::Z * MIDDLE_SPEED, Vec3::ZERO);
        world.scene.set_body_velocity(body, leaving).unwrap();
        for _ in 0..10_500 {
            step_in_air(&mut world, STEP, &[(body, kind)], speed).unwrap();
        }
        place_of(world.scene.body_pose(body).unwrap().position)
    }

    #[test]
    fn the_wind_parts_leaves_from_peas() {
        assert!(landing(Kind::Pea, WIND) == Place::PeaTray);
        assert!(landing(Kind::Leaf, WIND) == Place::LeafTray);
        assert!(landing(Kind::Leaf, 0.0) == Place::PeaTray);
    }

    /// Share of its speed that a pea falling straight down on `plate` keeps.
    fn bounce(plate: Stuff, speed: f64) -> f64 {
        let mut world = spring_world().unwrap();
        world.scene.set_gravity(Vec3::ZERO).unwrap();
        let frame = rigid::fixed(&mut world, Transform::IDENTITY).unwrap();
        let half = Vec3::new(0.1, 0.02, 0.1);
        slab(&mut world, frame, Transform::IDENTITY, half, plate).unwrap();
        let above = Vec3::Y * (half.y + PEA_RADIUS + 1.3e-4);
        let body = pea(&mut world, above, PEA).unwrap();
        let falling = SpatialVector::new(Vec3::Y * -speed, Vec3::ZERO);
        world.scene.set_body_velocity(body, falling).unwrap();
        for _ in 0..200 {
            world.step(STEP).unwrap();
        }
        world.scene.body_velocity(body).unwrap().linear.y / speed
    }

    #[test]
    fn a_pea_bounces_as_measured() {
        for speed in [1.0, 2.0, 3.0] {
            for plate in [PEA, BELT] {
                let kept = bounce(plate, speed);
                assert!((0.57..0.65).contains(&kept), "{kept} at {speed} m/s");
            }
        }
    }

    /// A shell at rest on the lower edge of the steep belt is carried up.
    #[test]
    fn a_shell_leaves_the_foot_of_a_belt() {
        let mut world = spring_world().unwrap();
        frame(&mut world).unwrap();
        let turn = Quat::from_rotation_z(SLOPES[1]) * Quat::from_rotation_y(-0.342);
        let foot = Transform::new(Vec3::new(0.1071, 0.2765, -0.0087), turn);
        let shell = piece(&mut world, Kind::Shell, foot).unwrap();
        world.scene.set_body_pose(shell, foot).unwrap();
        for _ in 0..10_000 {
            world.step(STEP).unwrap();
        }
        let x = world.scene.body_pose(shell).unwrap().position.x;
        assert!(x > 0.2, "{x}");
    }

    /// Sixteen starts with the drops shifted by up to 0.4 mm lose nothing.
    #[test]
    #[ignore = "takes hours"]
    fn no_piece_is_lost_in_sixteen_starts() {
        let shifts = [0.0, 0.05, 0.1, 0.2, 0.4, -0.05, -0.1, -0.2];
        let fresh = [0.03, 0.07, 0.15, 0.3, -0.03, -0.07, -0.15, -0.3];
        let lost = |shift: f64| {
            let mut scene = belts_scene().unwrap();
            for piece in &mut scene.pieces {
                piece.at += Vec3::new(1e-3 * shift, 0.0, 1e-3 * shift);
            }
            for _ in 0..449 {
                scene.step(1.0 / 60.0).unwrap();
            }
            (shift, scene.outside(true) + scene.outside(false))
        };
        let ends: Vec<_> = std::thread::scope(|s| {
            let runs: Vec<_> = shifts
                .into_iter()
                .chain(fresh)
                .map(|shift| s.spawn(move || lost(shift)))
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        assert!(ends.iter().all(|e| e.1 == 0), "{ends:?}");
    }

    #[test]
    fn peas_roll_and_shells_ride_as_expected() {
        let t = trials().unwrap();
        assert!(t.rolling < 3.0 && t.belt < 1.0, "{} {}", t.rolling, t.belt);
        assert!(t.slip < 5.0 && t.falling < 2.0, "{} {}", t.slip, t.falling);
    }
}
