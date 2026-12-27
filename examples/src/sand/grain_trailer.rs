use crate::harness::follow::passing;
use crate::harness::outdoor::{block, wheel};
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand, slope, surface_height};
use crate::render::draw::Camera;
use molla_granular::{
    Body, BodyId, Collider, ColliderShape, Emitter, EmitterId, GranularConfig, GranularMaterial,
    SdfGrid,
};

pub const SPEC: Spec = Spec {
    name: "grain_trailer",
    about: "The box is long and narrow. A fixed spout spills over the side, a moving one fills it.",
    look_for: "under the fixed spout the cone reaches the long sides and grain runs over them onto the floor while both ends stay empty; the moving spout goes back and forth, fills the same box level and loses hardly any.",
    view: View::Orbit {
        start: camera([-0.35, 0.75, 0.25], 8.0, -0.09, 0.52),
        rate: 0.0075,
    },
    seconds: 27.0,
    limits: Limits {
        budget: 400.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const G: f64 = 9.81;
const CELL: f32 = 0.03;
/// Inside of the box: length, side height and width (m).
const LENGTH: f64 = 4.0;
const SIDE: f64 = 0.6;
const WIDTH: f64 = 1.2;
/// Thickness of the walls and of the floor plate as drawn (m).
const WALL: f64 = 0.06;
const PLATE: f64 = 0.09;
/// Thickness of the floor plate and of the lower part of the walls as a collider (m).
const DEPTH: f64 = 0.24;
const STOUT: f64 = 0.15;
/// Height over which the outer face of a wall slopes out to `STOUT` (m).
const SLOPED: f64 = 0.2;
/// Depth from the outer face of a wall counts this many times when it decides which way to push.
const LEAN: f64 = 4.0;
/// A grain that gets outside from more than this below the rim went through the box (m).
const RIM: f64 = 0.1;
/// Height of the empty trailer's box floor above the ground (m).
const FLOOR: f64 = 0.8;
/// Friction of grain on sheet steel.
const STEEL: f32 = 0.35;
const TARE: f64 = 700.0;
/// Axles ahead of and behind the middle of the box, wheel radius and half the track (m).
const AXLE: f64 = 1.25;
const WHEEL: f64 = 0.28;
const HALF_TRACK: f64 = 0.55;
/// Stiffness (N/m) and damping (N s/m) of the springs of one axle.
const SPRING: f64 = 177.0e3;
const DAMPER: f64 = 5.5e3;
/// Middle of each trailer along the line they stand on (m).
const TRAILERS: [f64; 2] = [-2.55, 2.55];

/// Height, radius and exit speed of a spout, and where the fixed one stands in its trailer.
const SPOUT: f64 = 2.15;
const RADIUS: f64 = 0.15;
const EXIT: f64 = 2.0;
const FIXED: f64 = 0.0;
/// Top speed (m/s), acceleration (m/s^2) and reach to either side (m) of the moving spout.
const SPEED: f64 = 0.8;
const HASTE: f64 = 2.0;
const REACH: f64 = 1.75;
/// Spots along the trailer where the height of the grain is read.
const SPOTS: usize = 9;
const START: f64 = 0.5;
/// Time over which the grain keeps one tone (s).
const BAND: f64 = 2.0;
const TONES: [Color32; 2] = [
    Color32::from_rgb(250, 212, 126),
    Color32::from_rgb(208, 146, 66),
];

/// Camera on the spot under the fixed spout, and the time in which it moves back (s).
const CLOSE: Camera = camera([TRAILERS[0] - 0.2, FLOOR + 0.1, 0.05], 1.25, -0.09, 0.95);
const PULL: (f64, f64) = (3.5, 7.5);
/// Camera on the long side the grain runs over, and the times in which it gets there and leaves (s).
const SIDE_ON: Camera = camera([TRAILERS[0], 0.8, 0.5], 3.7, -0.09, 0.38);
const NEAR: (f64, f64) = (11.5, 14.0);
const LEAVE: (f64, f64) = (19.0, 21.5);

/// Heap angle of the solver's cone for a friction angle of 27 deg, and the band allowed (deg).
const HEAP: f64 = 27.7;
const SLOPES: (f64, f64) = (24.0, 32.0);
/// Grain on the ground that counts as the first spill (kg).
const SPILL: f64 = 5.0;
/// Grains faster than this are falling or sliding, not part of the heap (m/s).
const FALLING: f64 = 0.5;
const SUBSTEPS: usize = 4;

/// Mass of the grain of one trailer by where it is, and the part of `ground` that got there through
/// the box instead of over its rim (kg).
#[derive(Clone, Copy, Default)]
struct Masses {
    poured: f64,
    held: f64,
    rim: f64,
    ground: f64,
    leaked: f64,
}

/// Opening that goes to the lowest spot of the grain and looks again when it gets there.
#[derive(Clone, Copy)]
struct Spout {
    at: f64,
    speed: f64,
    goal: f64,
}

struct Trailer {
    x: f64,
    color: Color32,
    body: BodyId,
    emitter: EmitterId,
    spout: Spout,
    moving: bool,
    /// Load on the front and rear axle (N).
    axles: [f64; 2],
    masses: Masses,
    /// Share of a level load in the box when the first grain lay on the ground (%).
    first_spill: Option<f64>,
}

struct Loading {
    sand: Sand,
    trailers: Vec<Trailer>,
    /// Height above the box floor where each grain, by its id, was last seen inside the outer half
    /// of the walls (m).
    last: Vec<f64>,
    time: f64,
}

/// Camera at `time`: close to where the first grain lands, back to the view of both trailers, to the
/// side the grain runs over, and back to both.
fn film(time: f64) -> Camera {
    let wide = SPEC.view.at(time);
    let part = |span: (f64, f64)| passing((time - span.0) / (span.1 - span.0));
    if time < NEAR.0 {
        between(&CLOSE, &wide, part(PULL))
    } else {
        between(&wide, &SIDE_ON, part(NEAR) - part(LEAVE))
    }
}

/// Camera at share `s` of the straight way from `a` to `b`, its distance changing by equal factors.
fn between(a: &Camera, b: &Camera, s: f64) -> Camera {
    let distance = a.distance.powf(1.0 - s) * b.distance.powf(s);
    let along = (distance - a.distance) / (b.distance - a.distance);
    Camera {
        yaw: a.yaw + (b.yaw - a.yaw) * s,
        pitch: a.pitch + (b.pitch - a.pitch) * s,
        distance,
        target: a.target.lerp(b.target, along),
    }
}

/// Volume flow of one spout (m^3/s).
fn flow() -> f64 {
    std::f64::consts::PI * RADIUS * RADIUS * EXIT
}

/// Time in which one spout delivers a level load (s).
fn pour_time() -> f64 {
    LENGTH * WIDTH * SIDE / flow()
}

/// Place of reading `i` along the trailer (m from its middle).
fn spot(i: usize) -> f64 {
    REACH * (2.0 * i as f64 / (SPOTS - 1) as f64 - 1.0)
}

/// Mean thickness of the layer one pass of the moving spout lays down (m).
fn pass_layer() -> f64 {
    flow() / (SPEED * WIDTH)
}

/// Tip of a cone of `angle` (deg) in the middle of the box that reaches the top of the side walls (m).
fn touching(angle: f64) -> f64 {
    SIDE + 0.5 * WIDTH * angle.to_radians().tan()
}

/// Share of a level load (%) in the box under a cone of `angle` (deg) with its tip in the middle at
/// height `top` (m).
fn cone_fill(angle: f64, top: f64) -> f64 {
    let tan = angle.to_radians().tan();
    let n = 200;
    let mut sum = 0.0;
    for i in 0..n {
        for k in 0..n {
            let x = 0.5 * LENGTH * (f64::from(i) + 0.5) / f64::from(n);
            let z = 0.5 * WIDTH * (f64::from(k) + 0.5) / f64::from(n);
            sum += (top - tan * x.hypot(z)).max(0.0);
        }
    }
    100.0 * sum / f64::from(n * n) / SIDE
}

/// Thickness of a wall as a collider at height `y` (m): as drawn at the rim, `STOUT` further down.
fn thickness(y: f64) -> f64 {
    WALL + (STOUT - WALL) * ((SIDE - RIM - y) / SLOPED).clamp(0.0, 1.0)
}

/// Signed distance to the open box, its floor at y = 0. All but the outer fifth of a wall pushes
/// back into the box.
fn shell(p: Vec3) -> f64 {
    let (x, z) = (p.x.abs(), p.z.abs());
    let wall = thickness(p.y);
    let q = Vec3::new(
        x - 0.5 * LENGTH - wall,
        (p.y - 0.5 * (SIDE - DEPTH)).abs() - 0.5 * (SIDE + DEPTH),
        z - 0.5 * WIDTH - wall,
    );
    let within = q.y.max(LEAN * q.x.max(q.z)).min(0.0);
    let outer = q.max(Vec3::ZERO).length() + within;
    let room = (x - 0.5 * LENGTH).max(z - 0.5 * WIDTH).max(-p.y);
    outer.max(-room)
}

impl Spout {
    /// Advance by `dt`; `read` gives the height of the grain at every spot.
    fn advance(&mut self, dt: f64, read: impl FnOnce() -> [f64; SPOTS]) {
        let braking = self.speed * self.speed / (2.0 * HASTE);
        if (self.goal - self.at).abs() <= braking + 0.01 {
            let heights = read();
            let away = |i: usize| (spot(i) - self.at).abs();
            let lowest = (0..SPOTS).min_by(|&a, &b| {
                heights[a]
                    .total_cmp(&heights[b])
                    .then(away(a).total_cmp(&away(b)))
            });
            self.goal = lowest.map_or(self.goal, spot);
        }
        let left = self.goal - self.at;
        let wanted = left.signum() * (2.0 * HASTE * left.abs()).sqrt().min(SPEED);
        let wanted = wanted.clamp(-left.abs() / dt, left.abs() / dt);
        self.speed += (wanted - self.speed).clamp(-HASTE * dt, HASTE * dt);
        self.at = (self.at + self.speed * dt).clamp(-REACH, REACH);
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([-5.01, 0.0, -2.4], [5.01, 2.25, 2.4]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.5;
    cfg.floor_friction = 0.5;
    let load = LENGTH * WIDTH * SIDE / f64::from(cfg.particle_volume());
    cfg.max_particles = (2.06 * load) as u32;
    let mut sand = Sand::new(cfg, GranularMaterial::grain())?;
    let (long, wide) = (0.5 * LENGTH + STOUT + 0.06, 0.5 * WIDTH + STOUT + 0.06);
    let sdf = sand.world.add_sdf(SdfGrid::from_fn(
        [-long as f32, -(DEPTH + 0.06) as f32, -wide as f32],
        [long as f32, (SIDE + 0.06) as f32, wide as f32],
        0.5 * CELL,
        |p| shell(Vec3::new(p.x.into(), p.y.into(), p.z.into())) as f32,
    ))?;
    let half = Vec3::new(0.5 * LENGTH, 0.5 * SIDE, 0.5 * WIDTH);
    let inertia = rigid::box_inertia(TARE, half).to_array().map(|i| i as f32);
    let mut wheels = Vec::new();
    let mut trailers = Vec::new();
    for (i, x) in TRAILERS.into_iter().enumerate() {
        for (dx, z) in [(-AXLE, -1.0), (-AXLE, 1.0), (AXLE, -1.0), (AXLE, 1.0)] {
            let shape = ColliderShape::Cylinder {
                radius: WHEEL as f32,
                half_height: 0.1,
            };
            let hub = [(x + dx) as f32, WHEEL as f32, (z * HALF_TRACK) as f32];
            let quarter = std::f32::consts::FRAC_1_SQRT_2;
            wheels.push(Collider::new(shape, hub).with_rotation([quarter, 0.0, 0.0, quarter]));
        }
        let shape = ColliderShape::Grid { sdf };
        let collider = Collider::new(shape, [x as f32, FLOOR as f32, 0.0]).with_friction(STEEL);
        let body = Body::new(collider, TARE as f32, inertia)
            .with_free_axes([false, true, false], [false, false, true]);
        let mut nozzle = Emitter::new(
            [(x + FIXED) as f32, SPOUT as f32, 0.0],
            [0.0, -1.0, 0.0],
            RADIUS as f32,
            EXIT as f32,
        );
        nozzle.jitter = 1.0;
        nozzle.enabled = false;
        trailers.push(Trailer {
            x,
            color: [palette::CORAL, palette::TEAL][i],
            body: sand.world.add_body(body)?,
            emitter: sand.world.add_emitter(nozzle),
            spout: Spout {
                at: FIXED,
                speed: 0.0,
                goal: FIXED,
            },
            moving: i == 1,
            axles: [0.5 * TARE * G; 2],
            masses: Masses::default(),
            first_spill: None,
        });
    }
    sand.world.set_colliders(&wheels)?;
    Ok(Box::new(Loading {
        sand,
        trailers,
        last: Vec::new(),
        time: 0.0,
    }))
}

impl Trailer {
    /// Pose of the box, its origin in the middle of the floor.
    fn pose(&self, sand: &Sand) -> Transform {
        let Some(body) = sand.world.body(self.body) else {
            return Transform::IDENTITY;
        };
        let [x, y, z, w] = body.collider.rotation.map(f64::from);
        Transform::new(
            Vec3::from(body.collider.position.map(f64::from)),
            Quat::from_xyzw(x, y, z, w),
        )
    }

    /// Spring force on the box at each axle from its height and speed there.
    fn suspend(&mut self, sand: &mut Sand) {
        let Some(body) = sand.world.body_mut(self.body) else {
            return;
        };
        let c = &body.collider;
        let tilt = 2.0 * f64::from(c.rotation[2]).atan2(f64::from(c.rotation[3]));
        let (sin, cos) = tilt.sin_cos();
        self.axles = [-AXLE, AXLE].map(|x| {
            let sag = FLOOR - f64::from(c.position[1]) - x * sin;
            let rate = f64::from(c.linear_velocity[1]) + f64::from(c.angular_velocity[2]) * x * cos;
            0.5 * TARE * G + SPRING * sag - DAMPER * rate
        });
        let [front, rear] = self.axles;
        body.applied_force = [0.0, (front + rear) as f32, 0.0];
        body.applied_torque = [0.0, 0.0, (AXLE * cos * (rear - front)) as f32];
    }

    /// Grains of this trailer in the frame of its box, with their speeds and ids.
    fn grains<'a>(&self, sand: &'a Sand) -> impl Iterator<Item = (Vec3, f64, usize)> + use<'a> {
        let pose = self.pose(sand);
        let mine = u32::from(self.moving);
        sand.grains
            .iter()
            .filter(move |g| g.tag / 2 == mine)
            .map(move |g| {
                let v = Vec3::from(g.velocity.map(f64::from));
                let p = Vec3::from(g.position.map(f64::from));
                (pose.inverse_transform_point(p), v.length(), g.id as usize)
            })
    }

    /// Count the grain poured, in the box, on top of its walls and on the ground. `last` keeps the
    /// height at which each grain was last seen in the box.
    fn weigh(&self, sand: &Sand, last: &mut Vec<f64>) -> Masses {
        let grain = sand.grain_mass();
        let mut m = Masses::default();
        for (p, speed, id) in self.grains(sand) {
            if id >= last.len() {
                last.resize(id + 1, f64::INFINITY);
            }
            m.poured += grain;
            let past = (p.x.abs() - 0.5 * LENGTH).max(p.z.abs() - 0.5 * WIDTH);
            if past > WALL || p.y < -PLATE {
                m.ground += grain;
                if last[id] < SIDE - RIM {
                    m.leaked += grain;
                }
                continue;
            }
            if past < 0.5 * WALL {
                last[id] = p.y;
            }
            if past > 0.0 {
                m.rim += grain;
            } else if p.y < SIDE || speed < 2.0 {
                m.held += grain;
            }
        }
        m
    }

    /// Mean height of the resting grain over each strip of x, within `half` of the middle line.
    fn height(&self, sand: &Sand, strips: &[(f64, f64)], half: f64) -> Vec<f64> {
        let cube = 2.0 * f64::from(CELL);
        let number = 1.0 / f64::from(sand.world.config().particle_volume());
        let mut points = vec![Vec::new(); strips.len()];
        for (p, speed, _) in self.grains(sand) {
            if speed > FALLING || p.z.abs() > half || p.y < -0.5 * PLATE {
                continue;
            }
            if let Some(i) = strips.iter().position(|s| (s.0..s.1).contains(&p.x)) {
                points[i].push([p.x, p.y, p.z + half]);
            }
        }
        strips
            .iter()
            .zip(&points)
            .map(|(&x, points)| surface_height(points, x, 2.0 * half, cube, number))
            .collect()
    }

    /// Mean height across the box around every spot.
    fn heights(&self, sand: &Sand) -> [f64; SPOTS] {
        let half = 0.5 * (spot(1) - spot(0));
        let strips: Vec<_> = (0..SPOTS)
            .map(|i| (spot(i) - half, spot(i) + half))
            .collect();
        let heights = self.height(sand, &strips, 0.5 * WIDTH);
        std::array::from_fn(|i| heights[i])
    }

    /// Highest less lowest of the strip heights along the box (m).
    fn spread(&self, sand: &Sand) -> f64 {
        let h = self.heights(sand);
        let top = h.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        top - h.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// Slope (deg) of the middle line from beside the peak towards both ends, and the height (m) at
    /// which its line meets the middle.
    fn flank(&self, sand: &Sand) -> (f64, f64) {
        let strips: Vec<_> = (0..9)
            .flat_map(|i| {
                let near = 0.45 + 0.1 * f64::from(i);
                [(near, near + 0.1), (-near - 0.1, -near)]
            })
            .collect();
        let heights = self.height(sand, &strips, 0.12);
        let away: Vec<f64> = strips.iter().map(|s| 0.5 * (s.0 + s.1).abs()).collect();
        let fall = -slope(&away, &heights);
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let top = mean(&heights) + fall * mean(&away);
        (fall.atan().to_degrees(), top)
    }

    /// Load on each axle by statics from the place of every grain on the box, with the tare (N).
    fn statics(&self, sand: &Sand) -> [f64; 2] {
        let weight = sand.grain_mass() * G;
        let mut axles = [0.5 * TARE * G; 2];
        for (p, ..) in self.grains(sand) {
            let past = (p.x.abs() - 0.5 * LENGTH).max(p.z.abs() - 0.5 * WIDTH);
            if past <= WALL && p.y >= -PLATE {
                let rear = 0.5 + 0.5 * p.x / AXLE;
                axles[0] += weight * (1.0 - rear);
                axles[1] += weight * rear;
            }
        }
        axles
    }

    /// Pose and half extents of the floor plate, the end walls, the far wall and, left out of the
    /// picture, the near wall.
    fn panels(&self, sand: &Sand) -> [(Transform, Vec3); 5] {
        let pose = self.pose(sand);
        let (long, high, wide) = (0.5 * LENGTH, 0.5 * SIDE, 0.5 * WIDTH);
        let (thick, plate) = (0.5 * WALL, 0.5 * PLATE);
        let end = [thick, high, wide + WALL];
        [
            ([0.0, -plate, 0.0], [long + WALL, plate, wide + WALL]),
            ([-long - thick, high, 0.0], end),
            ([long + thick, high, 0.0], end),
            ([0.0, high, -wide - thick], [long, high, thick]),
            ([0.0, high, wide + thick], [long, high, thick]),
        ]
        .map(|(at, half)| {
            let at = Transform::from_translation(at.into());
            (pose.compose(&at), half.into())
        })
    }

    fn draw(&self, canvas: &mut Canvas, sand: &Sand) {
        for &(pose, half) in &self.panels(sand)[..4] {
            canvas.cuboid(pose, half, self.color);
        }
        let pose = self.pose(sand);
        let (long, wide) = (0.5 * LENGTH, 0.5 * WIDTH);
        let thick = 0.5 * WALL;
        let (frame, trim) = (palette::GRAPHITE, palette::VIOLET);
        let mut part = |at: [f64; 3], half: [f64; 3], color| {
            block(canvas, pose, at.into(), half.into(), color);
        };
        for side in [-1.0, 1.0] {
            part(
                [0.0, -PLATE - 0.035, 0.34 * side],
                [long, 0.035, 0.04],
                frame,
            );
            part([side * AXLE, -PLATE - 0.085, 0.0], [0.05, 0.02, 0.4], frame);
        }
        // Rim, bottom edge and posts of the near wall.
        for y in [0.03, SIDE - 0.025] {
            part([0.0, y, wide + thick], [long, 0.025, thick], trim);
        }
        for i in 0..5 {
            let x = (0.25 * f64::from(i) - 0.5) * (LENGTH + WALL);
            part(
                [x, 0.5 * SIDE, wide + WALL + 0.012],
                [0.03, 0.5 * SIDE, 0.012],
                trim,
            );
        }
        for x in [-AXLE, AXLE] {
            let hub = Vec3::new(self.x + x, WHEEL, 0.0);
            let half = Vec3::Z * HALF_TRACK;
            canvas.rod(hub - half, hub + half, 0.035, 16, palette::STEEL);
            for side in [-1.0, 1.0] {
                let at = Transform::from_translation(hub + half * side);
                wheel(canvas, at, WHEEL, 0.2, palette::IVORY);
                let top = pose.transform_point(Vec3::new(x, -PLATE - 0.1, 0.34 * side));
                spring(canvas, hub + Vec3::new(0.0, 0.035, 0.34 * side), top);
            }
        }
        let ring = Vec3::new(self.x - long - WALL - 0.6, 0.42, 0.0);
        for side in [-1.0, 1.0] {
            let foot = Vec3::new(self.x - AXLE, WHEEL, 0.34 * side);
            canvas.rod(foot, ring, 0.03, 12, palette::STEEL);
        }
        canvas.rod(ring - Vec3::Y * 0.03, ring + Vec3::Y * 0.03, 0.08, 20, trim);
        collar(canvas, Vec3::new(self.x + self.spout.at, SPOUT, 0.0));
    }
}

/// Coil spring between two points.
fn spring(canvas: &mut Canvas, foot: Vec3, top: Vec3) {
    let steps = 48;
    let at = |i: i32| {
        let s = f64::from(i) / f64::from(steps);
        let (sin, cos) = (s * 4.0 * std::f64::consts::TAU).sin_cos();
        foot + (top - foot) * s + Vec3::new(cos, 0.0, sin) * 0.05
    };
    for i in 0..steps {
        canvas.rod(at(i), at(i + 1), 0.011, 6, palette::LIME);
    }
}

/// Short open tube around the stream, filled with grain, its lower edge at `at`.
fn collar(canvas: &mut Canvas, at: Vec3) {
    let (inner, outer, high) = (RADIUS + 0.01, RADIUS + 0.05, 0.16);
    let segments = 32;
    let ring = |i: i32, radius: f64, y: f64| {
        let turn = std::f64::consts::TAU * f64::from(i) / f64::from(segments);
        at + Vec3::new(radius * turn.cos(), y, radius * turn.sin())
    };
    for i in 0..segments {
        let quad = |a: f64, ya: f64, b: f64, yb: f64| {
            [
                ring(i, a, ya),
                ring(i + 1, a, ya),
                ring(i + 1, b, yb),
                ring(i, b, yb),
            ]
        };
        let middle = at + Vec3::Y * (0.5 * high);
        let wall = ring(i, 0.5 * (inner + outer), 0.5 * high);
        canvas.quad(quad(outer, 0.0, outer, high), middle, palette::SKY);
        canvas.quad(quad(inner, 0.0, inner, high), wall, palette::SKY);
        canvas.quad(quad(inner, high, outer, high), middle, palette::SKY);
        canvas.quad(quad(inner, 0.0, outer, 0.0), middle, palette::SKY);
        let grain = 0.8 * high;
        canvas.quad(quad(0.0, grain, inner, grain), at, TONES[0]);
    }
}

impl Scene for Loading {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        let mut seen = None;
        for _ in 0..SUBSTEPS {
            let since = self.time - START;
            let pouring = (0.0..pour_time()).contains(&since);
            for t in &mut self.trailers {
                if t.moving && pouring {
                    let mut spout = t.spout;
                    spout.advance(h, || *seen.get_or_insert_with(|| t.heights(&self.sand)));
                    t.spout = spout;
                }
                t.suspend(&mut self.sand);
                if let Some(e) = self.sand.world.emitter_mut(t.emitter) {
                    e.enabled = pouring;
                    e.position[0] = (t.x + t.spout.at) as f32;
                    e.tag = 2 * u32::from(t.moving) + (since.max(0.0) / BAND) as u32 % 2;
                }
            }
            self.sand.world.step(h as f32)?;
            self.time += h;
        }
        self.sand.read()?;
        let level = f64::from(self.sand.world.materials()[0].density) * LENGTH * WIDTH * SIDE;
        for t in &mut self.trailers {
            t.masses = t.weigh(&self.sand, &mut self.last);
            if t.first_spill.is_none() && t.masses.ground >= SPILL {
                t.first_spill = Some(100.0 * t.masses.held / level);
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.camera = Some(film(self.time));
        let panels = [&self.trailers[0], &self.trailers[1]].map(|t| t.panels(&self.sand));
        let solid = [&panels[0][..4], &panels[1][..4]].concat();
        let clear = [panels[0][4], panels[1][4]];
        canvas.hero(|canvas| {
            for t in &self.trailers {
                t.draw(canvas, &self.sand);
            }
            self.sand.draw_grains(
                canvas,
                GrainView {
                    colors: &[TONES[0], TONES[1], TONES[0], TONES[1]],
                    hidden: &[[1, 0]],
                    solid: &solid,
                    clear: &clear,
                    ..Default::default()
                },
            );
        });
        let [a, b] = [&self.trailers[0], &self.trailers[1]];
        canvas.text(format!("{:<15}{:>13}{:>13}", "spout", "stays put", "moves"));
        let kg = |mass: f64| match mass {
            m if m <= 0.0 => "0 kg".to_owned(),
            m if m < 1.0 => "under 1 kg".to_owned(),
            m => format!("{m:.0} kg"),
        };
        let mut row = |name: &str, of: &dyn Fn(&Trailer) -> f64| {
            canvas.text(format!("{name:<15}{:>13}{:>13}", kg(of(a)), kg(of(b))));
        };
        row("in the trailer", &|t| t.masses.held + t.masses.rim);
        row("spilled", &|t| t.masses.ground);
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let density = f64::from(self.sand.world.materials()[0].density);
        let given = density * flow() * pour_time();
        let mut checks = Vec::new();
        for (t, name) in self.trailers.iter().zip(["fixed", "moving"]) {
            let m = t.masses;
            let on = m.held + m.rim;
            checks.push(Check::within(
                format!("{name}: poured off flow times time"),
                100.0 * (m.poured / given - 1.0),
                2.0,
                "%",
            ));
            checks.push(Check::within(
                format!("{name}: box, rim and floor off poured"),
                100.0 * ((on + m.ground) / m.poured - 1.0),
                0.1,
                "%",
            ));
            checks.push(Check::at_most(
                format!("{name}: through the box of poured"),
                100.0 * m.leaked / m.poured,
                0.1,
                "%",
            ));
            checks.push(Check::within(
                format!("{name}: springs weigh off counted grain"),
                100.0 * ((t.axles[0] + t.axles[1]) / G - TARE - on) / on,
                3.0,
                "%",
            ));
            checks.push(Check::within(
                format!("{name}: springs and floor off poured"),
                100.0 * (((t.axles[0] + t.axles[1]) / G - TARE + m.ground) / m.poured - 1.0),
                3.0,
                "%",
            ));
            let statics = t.statics(&self.sand);
            for (i, axle) in ["front", "rear"].into_iter().enumerate() {
                checks.push(Check::within(
                    format!("{name}: {axle} axle off statics"),
                    100.0 * (t.axles[i] / statics[i] - 1.0),
                    3.0,
                    "%",
                ));
            }
        }
        let [fixed, moving] = [&self.trailers[0], &self.trailers[1]];
        let (flank, top) = fixed.flank(&self.sand);
        let level = density * LENGTH * WIDTH * SIDE;
        let spilled = |t: &Trailer| 100.0 * t.masses.ground / t.masses.poured;
        checks.extend([
            Check::at_least("fixed: cone slope", flank, SLOPES.0, "deg"),
            Check::at_most("fixed: cone slope", flank, SLOPES.1, "deg"),
            Check::within(
                "fixed: fill at first spill off the cone",
                fixed.first_spill.unwrap_or(f64::NAN) - cone_fill(HEAP, touching(HEAP)),
                10.0,
                "points",
            ),
            Check::at_most(
                "fixed: spilled of poured",
                spilled(fixed),
                100.0 - cone_fill(SLOPES.1, touching(SLOPES.1)),
                "%",
            ),
            Check::within(
                "fixed: grain in the box off the cone of its flank",
                100.0 * fixed.masses.held / level - cone_fill(flank, top),
                5.0,
                "points",
            ),
            Check::at_least(
                "fixed: spilled times the moving one",
                spilled(fixed) / spilled(moving),
                10.0,
                "",
            ),
            Check::at_most("moving: spilled of poured", spilled(moving), 1.0, "%"),
            Check::at_most(
                "moving: height spread along the box",
                moving.spread(&self.sand),
                pass_layer(),
                "m",
            ),
            Check::at_least(
                "fixed: height spread along the box",
                fixed.spread(&self.sand),
                3.0 * pass_layer(),
                "m",
            ),
        ]);
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::follow::CameraPath;

    #[test]
    fn the_spout_goes_to_the_lowest_spot_within_its_speed() {
        let mut heights = [0.3; SPOTS];
        heights[7] = 0.1;
        let mut spout = Spout {
            at: 0.0,
            speed: 0.0,
            goal: 0.0,
        };
        let dt = 1.0 / 120.0;
        for _ in 0..360 {
            let (at, speed) = (spout.at, spout.speed);
            spout.advance(dt, || heights);
            assert!((spout.at - at).abs() <= SPEED * dt + 1e-12);
            assert!((spout.speed - speed).abs() <= HASTE * dt + 1e-12);
        }
        assert!((spout.at - spot(7)).abs() < 0.01, "{}", spout.at);
    }

    #[test]
    fn a_steeper_or_lower_cone_leaves_the_box_emptier() {
        let fill = |angle: f64, lift: f64| cone_fill(angle, touching(angle) + lift);
        assert!((fill(0.0, 0.0) - 100.0).abs() < 1e-9);
        assert!((fill(HEAP, 0.0) - 59.7).abs() < 0.1);
        assert!(fill(22.2, 0.0) > fill(HEAP, 0.0) + 5.0);
        let cell = f64::from(CELL);
        assert!((4.0..5.0).contains(&(fill(HEAP, 5.0 * cell) - fill(HEAP, 4.0 * cell))));
    }

    #[test]
    fn the_box_is_open_at_the_top_and_closed_below() {
        assert!((shell(Vec3::new(0.0, 0.3, 0.0)) - 0.3).abs() < 1e-12);
        assert!(shell(Vec3::new(0.0, 1.0, 0.0)) > 0.3);
        assert!(shell(Vec3::new(0.0, -0.5 * PLATE, 0.0)) < 0.0);
        assert!(shell(Vec3::new(0.0, 0.3, 0.5 * (WIDTH + WALL))) < 0.0);
        assert!(shell(Vec3::new(0.5 * (LENGTH + WALL), 0.3, 0.0)) < 0.0);
        assert!(shell(Vec3::new(0.0, 0.3, 0.5 * WIDTH + 1.2 * STOUT)) > 0.0);
    }

    #[test]
    fn a_wall_pushes_inward_until_its_outer_fifth() {
        for y in [0.15, SIDE - 0.08] {
            let side = |part: f64| shell(Vec3::new(0.0, y, 0.5 * WIDTH + part * thickness(y)));
            assert!(side(0.75) < side(0.5) && side(0.5) < side(0.25));
            assert!(side(0.95) > side(0.8) && side(1.05) > 0.0);
        }
        let plate = |y: f64| shell(Vec3::new(0.0, y, 0.0));
        assert!(plate(-0.45 * DEPTH) < plate(-0.25 * DEPTH));
        assert!((plate(-DEPTH - 0.1) - 0.1).abs() < 1e-12);
    }

    #[test]
    fn the_camera_starts_close_and_moves_back_calmly() {
        let dt = 1.0 / 30.0;
        let mut path = CameraPath::new(dt);
        for i in 0..810 {
            path.add(&film(f64::from(i) * dt));
        }
        assert!(!path.report().contains("WARNING"), "{}", path.report());
        assert!((film(3.0).distance - CLOSE.distance).abs() < 1e-9);
        assert!((film(8.0).distance - SPEC.view.at(8.0).distance).abs() < 1e-9);
        assert!((film(16.0).distance - SIDE_ON.distance).abs() < 1e-9);
        assert!((film(23.0).distance - SPEC.view.at(23.0).distance).abs() < 1e-9);
    }
}
