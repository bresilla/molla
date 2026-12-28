use crate::harness::look::Tag;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::joints::pendulum::elliptic_k;
use crate::render::draw::{Camera, Triangle};
use crate::render::studio::TILES;
use molla_core::{BodyId, WorldId};
use molla_sim::{
    BodyParams, Contacts, Control, MassProperties, Model, ModelBuilder, State,
    eval_body_velocities, eval_fk,
};
use molla_solvers::{FeatherstoneSolver, Integrator, Solver};

pub const SPEC: Spec = Spec {
    name: "flip_waves",
    about: "No gravity, and nobody touches them: 3000 spinning nuts turn over by themselves.",
    look_for: "nobody touches a nut after the start; those in the middle began a little more tilted and turn over first, so rings of orange and blue run outwards and get narrower; of the three large nuts beside the field the middle one spins about its stable axis and never turns over.",
    view: View::Fixed(VIEW),
    seconds: 30.0,
    limits: Limits {
        budget: 1200.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

/// The view close to a few nuts near the middle, and the one of the whole field.
const NEAR: Camera = camera([0.3, 0.05, 0.2], 3.0, 0.5, 0.36);
const VIEW: Camera = camera([-5.18, 0.42, 0.045], 44.0, 0.0, 0.98);
/// Time in which the camera rises from one to the other (s), and its slow circle after (rad/s).
const RISE: [f64; 2] = [5.8, 12.5];
/// Time over which the words at the large nuts are in the picture.
const WORDS: [f64; 2] = [11.0, 20.0];
const CIRCLE: f64 = 0.012;
const ORANGE: Color32 = Color32::from_rgb(255, 126, 28);
const BLUE: Color32 = Color32::from_rgb(34, 104, 232);

const NUTS: usize = 3000;
/// Distance between neighbours (m).
const PITCH: f64 = 0.5;
/// Height of the point all nuts of the bowl-shaped field spin towards (m).
const FOCUS: f64 = 42.0;
/// Rate of spin (rad/s).
const SPIN: f64 = 4.6;
/// Tilt of the middle axis off the angular momentum at the start: in the middle of the field
/// (rad), and the exponent by which it falls towards the rim.
const TILT: f64 = 0.026;
const FALL: f64 = 6.0;
const DENSITY: f64 = 1000.0;
/// Physics steps per second.
const RATE: f64 = 240.0;

/// The three large nuts: place in the picture from -1 to 1, and whether the nut spins about its
/// stable axis.
const LARGE: [([f64; 2], bool); 3] = [
    ([-0.75, 0.43], false),
    ([-0.75, -0.01], true),
    ([-0.75, -0.45], false),
];
const SCALE: f64 = 8.0;
/// Distance of the large nuts above the level of the field, towards the camera (m).
const FRONT: f64 = 6.0;
/// Height of the tiled floor, far below everything (m).
const FLOOR: f64 = -12.0;

/// Block of a wing nut: middle, half size, turn about the local Z axis and colour.
type Block = ([f64; 3], [f64; 3], f64, Color32);
const BLOCKS: [Block; 4] = [
    ([0.0, 0.06, 0.0], [0.07, 0.06, 0.075], 0.0, ORANGE),
    ([0.125, 0.08, 0.0], [0.078, 0.046, 0.07], 0.4, ORANGE),
    ([-0.125, 0.08, 0.0], [0.078, 0.046, 0.07], -0.4, ORANGE),
    ([0.0, -0.055, 0.0], [0.195, 0.055, 0.075], 0.0, BLUE),
];

/// Mass of a nut of usual size, its principal moments about its local axes, and its shape about
/// its centre of mass.
struct Shape {
    mass: f64,
    moments: Vec3,
    faces: Vec<Triangle>,
    /// Largest distance of a corner from the centre of mass (m).
    reach: f64,
}

fn shape() -> Result<Shape> {
    let mut sum = MassProperties::ZERO;
    let mut canvas = Canvas::default();
    for (at, half, turn, colour) in BLOCKS {
        let pose = Transform::new(Vec3::from_array(at), Quat::from_rotation_z(turn));
        let half = Vec3::from_array(half);
        let (mass, square) = (8.0 * half.element_product() * DENSITY, half * half);
        let block = MassProperties {
            mass,
            local_com: Vec3::ZERO,
            inertia: Mat3::from_diagonal(Vec3::new(
                square.y + square.z,
                square.x + square.z,
                square.x + square.y,
            )) * (mass / 3.0),
        };
        sum = sum.combined(block.transformed(pose)?)?;
        canvas.cuboid(pose, half, colour);
    }
    let mut faces = canvas.triangles;
    for p in faces.iter_mut().flat_map(|f| f.p.iter_mut()) {
        *p -= sum.local_com;
    }
    let corners = faces.iter().flat_map(|f| f.p);
    Ok(Shape {
        mass: sum.mass,
        moments: Vec3::new(
            sum.inertia.x_axis.x,
            sum.inertia.y_axis.y,
            sum.inertia.z_axis.z,
        ),
        reach: corners.map(|p| p.length()).fold(0.0, f64::max),
        faces,
    })
}

/// Start of a nut: angular momentum in its own axes for a spin at `SPIN` with the middle axis
/// tilted by `tilt` towards the long axis, or with `stable` the axis of the largest moment tilted
/// towards the middle one, the side to which it leans most.
fn start(moments: Vec3, tilt: f64, stable: bool) -> Vec3 {
    let (axis, side, moment) = if stable {
        (Vec3::Z, Vec3::Y, moments.z)
    } else {
        (Vec3::Y, Vec3::X, moments.y)
    };
    (side * tilt.sin() + axis * tilt.cos()) * moment * SPIN
}

/// Time between two flips of a free body with these moments and body rates: half the period of
/// the Jacobi functions that solve Euler's equations.
fn flip_time(i: Vec3, rates: Vec3) -> f64 {
    let l2 = (i * rates).length_squared();
    let e2 = rates.dot(i * rates);
    let (a, c) = if l2 > e2 * i.y {
        (i.x, i.z)
    } else {
        (i.z, i.x)
    };
    let rate = ((c - i.y) * (l2 - e2 * a) / (i.x * i.y * i.z)).sqrt();
    let k2 = (i.y - a) * (e2 * c - l2) / ((c - i.y) * (l2 - e2 * a));
    2.0 * elliptic_k(k2.sqrt()) / rate
}

struct Nut {
    at: Vec3,
    scale: f64,
    stable: bool,
    moments: Vec3,
    /// Angular momentum at the start in world axes (kg m^2/s), and energy (J).
    momentum: Vec3,
    energy: f64,
    /// Exact time between flips (s).
    period: f64,
    /// Share of the angular momentum along the middle axis after the last step.
    along: f64,
    flips: usize,
    first: f64,
    last: f64,
}

/// Places of the field, the middle one first.
fn field() -> Vec<Vec3> {
    let n = 45;
    let mut places: Vec<Vec3> = (-n..=n)
        .flat_map(|row: i32| (-n..=n).map(move |k| (row, k)))
        .map(|(row, k)| {
            let x = PITCH * (f64::from(k) + 0.5 * f64::from(row.rem_euclid(2)));
            let z = PITCH * 0.75_f64.sqrt() * f64::from(row);
            Vec3::new(x, (x * x + z * z) / (2.0 * FOCUS), z)
        })
        .collect();
    places.sort_by(|a, b| (a.x.hypot(a.z)).total_cmp(&b.x.hypot(b.z)));
    places.truncate(NUTS);
    places
}

/// Camera at a time of the film: close to a few nuts, up to the whole field, slowly around it.
fn camera_at(time: f64) -> Camera {
    let part = ((time - RISE[0]) / (RISE[1] - RISE[0])).clamp(0.0, 1.0);
    let part = part * part * part * (10.0 - part * (15.0 - 6.0 * part));
    let mix = |a: f64, b: f64| a + (b - a) * part;
    Camera {
        yaw: mix(NEAR.yaw, VIEW.yaw) - CIRCLE * time,
        pitch: mix(NEAR.pitch, VIEW.pitch),
        distance: mix(NEAR.distance.ln(), VIEW.distance.ln()).exp(),
        target: NEAR.target.lerp(VIEW.target, part),
    }
}

/// Place nearer than the field at `spot` in the picture, half way through the circle.
fn front(spot: [f64; 2]) -> Vec3 {
    let (sin, cos) = VIEW.pitch.sin_cos();
    let (toward, up) = (Vec3::new(0.0, sin, cos), Vec3::new(0.0, cos, -sin));
    let half = 0.4 * (VIEW.distance - FRONT);
    let wide = half * 0.7 * 16.0 / 9.0;
    let from = toward * FRONT + Vec3::X * (spot[0] * wide) + up * (spot[1] * half);
    let middle = 0.5 * (RISE[1] + SPEC.seconds);
    VIEW.target + Quat::from_rotation_y(-CIRCLE * middle) * from
}

/// Everything that flies, stepped as one model.
struct Swarm {
    shape: Shape,
    nuts: Vec<Nut>,
    model: Model,
    control: Control,
    contacts: Contacts,
    solver: FeatherstoneSolver,
    state: State,
    next: State,
    time: f64,
    /// Largest relative error of the energy and of the angular momentum of any nut.
    energy: f64,
    momentum: f64,
    /// Tilt of the stable nut at the start and its largest (rad).
    lean: [f64; 2],
}

impl Swarm {
    /// `count` nuts of the field, evenly picked from the middle to the rim, and the large ones.
    fn new(count: usize, integrator: Integrator) -> Result<Self> {
        let shape = shape()?;
        let places = field();
        let rim = places.last().map_or(1.0, |p| p.x.hypot(p.z));
        let mut b = ModelBuilder::new();
        b.set_world_gravity(WorldId(0), Vec3::ZERO);
        let (mut nuts, mut q, mut qd) = (Vec::new(), Vec::new(), Vec::new());
        let small = (0..count).map(|k| places[k * NUTS / count]).map(|at| {
            let tilt = TILT * (-FALL * at.x.hypot(at.z) / rim).exp();
            (at, Vec3::Y * FOCUS - at, 1.0, tilt, false)
        });
        let large = LARGE.map(|(spot, stable)| {
            let at = front(spot);
            (at, Vec3::new(0.0, 0.8, 0.6), SCALE, TILT, stable)
        });
        for (at, toward, scale, tilt, stable) in small.chain(large) {
            let moments = shape.moments * scale.powi(5);
            let inner = start(moments, tilt, stable);
            let rates = inner / moments;
            let rotation = Quat::from_rotation_arc(Vec3::Y, toward.normalize())
                * Quat::from_rotation_arc(inner.normalize(), Vec3::Y);
            let body = b.add_body(
                BodyParams::new()
                    .with_mass(shape.mass * scale.powi(3))
                    .with_inertia(Mat3::from_diagonal(moments))
                    .with_pose(Transform::new(at, rotation)),
            );
            b.add_joint_free(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)?;
            q.extend(at.to_array());
            q.extend(rotation.to_array());
            qd.extend([0.0; 3]);
            qd.extend((rotation * rates).to_array());
            nuts.push(Nut {
                at,
                scale,
                stable,
                moments,
                momentum: rotation * inner,
                energy: 0.5 * rates.dot(inner),
                period: flip_time(moments, rates),
                along: tilt.cos(),
                flips: 0,
                first: 0.0,
                last: 0.0,
            });
        }
        let model = b.build()?;
        let mut state = model.state()?;
        state.joint_q.host_mut()?.copy_from_slice(&q);
        state.joint_qd.host_mut()?.copy_from_slice(&qd);
        eval_fk(&model, &mut state)?;
        eval_body_velocities(&model, &mut state)?;
        let mut swarm = Self {
            shape,
            nuts,
            control: model.control(),
            contacts: Contacts::with_capacity(0),
            solver: FeatherstoneSolver::new_cpu().with_integrator(integrator),
            next: state.clone_host()?,
            state,
            model,
            time: 0.0,
            energy: 0.0,
            momentum: 0.0,
            lean: [TILT; 2],
        };
        swarm.measure(0.0)?;
        Ok(swarm)
    }

    fn step(&mut self, h: f64) -> Result<()> {
        self.solver.step(
            &self.model,
            &self.state,
            &self.control,
            &self.contacts,
            h,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        self.time += h;
        self.measure(h)
    }

    /// Compare every nut with its start and note the flips of the last step.
    fn measure(&mut self, h: f64) -> Result<()> {
        let (poses, speeds) = (self.state.body_q.host()?, self.state.body_qd.host()?);
        for (nut, (pose, speed)) in self.nuts.iter_mut().zip(poses.iter().zip(speeds)) {
            let rates = pose.rotation.inverse() * speed.angular;
            let inner = nut.moments * rates;
            let size = nut.momentum.length();
            let energy = 0.5 * rates.dot(inner) / nut.energy - 1.0;
            let drift = (pose.rotation * inner - nut.momentum).length() / size;
            self.energy = self.energy.max(energy.abs());
            self.momentum = self.momentum.max(drift);
            if nut.stable {
                let axis = pose.rotation * Vec3::Z;
                let lean = axis.angle_between(nut.momentum);
                self.lean[1] = self.lean[1].max(lean);
            }
            let along = (pose.rotation * Vec3::Y).dot(nut.momentum) / size;
            if !nut.stable && along * nut.along < 0.0 {
                let part = along.abs() / (along - nut.along).abs();
                nut.last = self.time - h * part;
                if nut.flips == 0 {
                    nut.first = nut.last;
                }
                nut.flips += 1;
            }
            nut.along = along;
        }
        Ok(())
    }

    fn small(&self) -> impl Iterator<Item = &Nut> {
        self.nuts.iter().filter(|n| n.scale == 1.0)
    }

    /// Share of the small nuts with the orange side towards the viewer (%).
    fn orange(&self) -> f64 {
        let up = self.small().filter(|n| n.along > 0.0).count();
        100.0 * up as f64 / self.small().count() as f64
    }

    /// Fewest flips of any nut that should flip, and the largest relative error of a mean flip
    /// time against the exact one.
    fn flips(&self) -> (usize, f64) {
        let turning = || self.nuts.iter().filter(|n| !n.stable);
        let error = turning().map(|n| match n.flips {
            0 | 1 => f64::INFINITY,
            k => ((n.last - n.first) / (k - 1) as f64 / n.period - 1.0).abs(),
        });
        (
            turning().map(|n| n.flips).min().unwrap_or(0),
            error.fold(0.0, f64::max),
        )
    }
}

/// Nuts of the lower chart: number from the middle outwards, colour and name.
const WATCHED: [(usize, Color32, &str); 3] = [
    (0, palette::CORAL, "middle"),
    (NUTS / 4, palette::LIME, "halfway"),
    (NUTS - 1, palette::VIOLET, "rim"),
];

struct Waves {
    swarm: Swarm,
    /// Time, orange share, and tilt of the watched nuts (degrees).
    history: Vec<[f64; 5]>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut waves = Waves {
        swarm: Swarm::new(NUTS, Integrator::Rk4)?,
        history: Vec::new(),
    };
    waves.note();
    Ok(Box::new(waves))
}

impl Waves {
    fn note(&mut self) {
        let tilt = WATCHED.map(|(k, ..)| {
            let along = self.swarm.nuts[k].along.clamp(-1.0, 1.0);
            along.acos().to_degrees()
        });
        let s = &self.swarm;
        self.history
            .push([s.time, s.orange(), tilt[0], tilt[1], tilt[2]]);
    }

    fn sheet(&self) -> Panel {
        let mut sheet = Sheet::new(536, 900).with_letters(24.0);
        let curves = WATCHED.map(|(_, colour, _)| colour);
        for (top, high, ticks, lines) in [
            (56, 100.0, [0.0, 50.0, 100.0], &[(1, ORANGE)][..]),
            (
                452,
                180.0,
                [0.0, 90.0, 180.0],
                &[(2, curves[0]), (3, curves[1]), (4, curves[2])][..],
            ),
        ] {
            let area = Area(66, top, 440, 270);
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y: (-0.03 * high, 1.03 * high),
                x_ticks: &[0.0, 10.0, 20.0, 30.0],
                y_ticks: &ticks,
            };
            let map = sheet.axes(area, &axes);
            for &(k, colour) in lines {
                let points = self.history.iter().map(|h| (h[0], h[k]));
                sheet.curve(area, &map, points, 4.0, colour);
            }
        }
        for (x, y, text, colour) in [
            (16, 16, "orange side up (% of the nuts)", tone::INK),
            (16, 412, "tilt of three nuts (degrees)", tone::INK),
            (220, 762, "time (s)", tone::INK),
            (40, 830, WATCHED[0].2, curves[0]),
            (200, 830, WATCHED[1].2, curves[1]),
            (380, 830, WATCHED[2].2, curves[2]),
        ] {
            sheet.text(x, y, text, colour);
        }
        sheet.into_panel("")
    }
}

impl Scene for Waves {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt * RATE).round().max(1.0);
        for _ in 0..steps as usize {
            self.swarm.step(dt / steps)?;
        }
        self.note();
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.relief = true;
        canvas.ground(|canvas| {
            let corner = |x: f64, z: f64| Vec3::new(120.0 * x, FLOOR, 120.0 * z);
            let (a, c) = (corner(-1.0, -1.0), corner(1.0, 1.0));
            for p in [[a, corner(-1.0, 1.0), c], [a, c, corner(1.0, -1.0)]] {
                canvas.triangles.push(Triangle {
                    p,
                    color: Color32::WHITE,
                    material: TILES,
                    surface: None,
                });
            }
        });
        canvas.tile = Some(tile::VEHICLE);
        let s = &self.swarm;
        let Ok(poses) = s.state.body_q.host() else {
            return;
        };
        for (nut, pose) in s.nuts.iter().zip(poses) {
            canvas
                .triangles
                .extend(s.shape.faces.iter().map(|f| Triangle {
                    p: f.p.map(|p| pose.transform_point(p * nut.scale)),
                    color: f.color,
                    material: f.material,
                    surface: None,
                }));
        }
        let flips: usize = s.small().map(|n| n.flips).sum();
        canvas.camera = Some(camera_at(s.time));
        let strength = (s.time - WORDS[0]).min((WORDS[1] - s.time) / 1.5);
        if strength > 0.0 {
            let away = Vec3::new(0.0, VIEW.pitch.sin(), VIEW.pitch.cos());
            let up = Quat::from_rotation_y(-CIRCLE * s.time) * away.cross(Vec3::X);
            for nut in s.nuts.iter().filter(|n| n.scale > 1.0) {
                let word = if nut.stable { "never flips" } else { "flips" };
                canvas.tags.push(Tag {
                    place: nut.at + up * 2.9,
                    word: word.to_string(),
                    strength: strength.min(1.0) as f32,
                });
            }
        }
        canvas.side = Some(0.3);
        canvas.panel(self.sheet());
        canvas.text(format!("wing nuts:       {NUTS:6}"));
        canvas.text(format!("flips so far:    {flips:6}"));
        canvas.text(format!("orange side up:  {:6.0} %", s.orange()));
    }

    fn sample(&self) -> Result<Sample> {
        let speeds = self.swarm.state.body_qd.host()?;
        Ok(Sample {
            finite: speeds.iter().all(|v| v.angular.is_finite())
                && self.swarm.nuts.iter().all(|n| n.along.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let s = &self.swarm;
        let (flips, error) = s.flips();
        let poses = s.state.body_q.host().unwrap_or_default();
        let moved = s.nuts.iter().zip(poses);
        let moved = moved.map(|(n, p)| (p.position - n.at).length());
        vec![
            Check::at_least(
                "wing nuts in the field",
                s.small().count() as f64,
                3000.0,
                "",
            ),
            Check::at_most(
                "widest turn of a nut, of the distance to the next",
                100.0 * 2.0 * s.shape.reach / PITCH,
                100.0,
                "%",
            ),
            Check::at_most(
                "farthest a nut left its place",
                1000.0 * moved.fold(0.0, f64::max),
                0.001,
                "mm",
            ),
            Check::at_least("fewest flips of a nut", flips as f64, 2.0, ""),
            Check::at_most(
                "worst flip time off the elliptic integral",
                100.0 * error,
                1.0,
                "%",
            ),
            Check::at_most("worst energy error of a nut", 100.0 * s.energy, 0.1, "%"),
            Check::at_most(
                "worst angular momentum error of a nut",
                100.0 * s.momentum,
                0.1,
                "%",
            ),
            Check::at_most(
                "stable nut tilts more than at the start",
                (s.lean[1] - s.lean[0]).to_degrees(),
                1.0,
                "deg",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use eframe::egui;
    use super::*;

    #[test]
    fn the_camera_rises_without_jumps() {
        let mut before = camera_at(0.0);
        for k in 1..=(30.0 * SPEC.seconds) as i32 {
            let c = camera_at(f64::from(k) / 30.0);
            assert!((c.distance / before.distance - 1.0).abs() < 0.04);
            assert!((c.yaw - before.yaw).abs() < 0.01 && (c.pitch - before.pitch).abs() < 0.01);
            before = c;
        }
    }

    fn film(count: usize, integrator: Integrator, rate: f64) -> Swarm {
        let mut swarm = Swarm::new(count, integrator).unwrap();
        for _ in 0..(SPEC.seconds * rate) as usize {
            swarm.step(1.0 / rate).unwrap();
        }
        swarm
    }

    #[test]
    fn the_middle_axis_has_the_middle_moment_and_the_nuts_cannot_touch() {
        let shape = shape().unwrap();
        let i = shape.moments;
        assert!(1.1 * i.x < i.y && 1.1 * i.y < i.z, "{i}");
        assert!(2.0 * shape.reach < PITCH, "{}", shape.reach);
    }

    /// A few nuts from the middle to the rim keep energy and angular momentum and flip on time.
    #[test]
    fn nuts_flip_at_the_exact_time_and_the_stable_one_does_not() {
        let s = film(6, Integrator::Rk4, RATE);
        let (flips, error) = s.flips();
        assert!(flips >= 2 && error < 0.01, "{flips} {error}");
        assert!(s.energy < 1e-3 && s.momentum < 1e-3);
        assert!(s.lean[1] - s.lean[0] < 1_f64.to_radians(), "{:?}", s.lean);
        let times: Vec<f64> = s.small().map(|n| n.first).collect();
        assert!(times.is_sorted(), "{times:?}");
    }

    /// An integrator that damps the spin does not pass for a free one.
    #[test]
    fn a_damped_spin_is_noticed() {
        let s = film(3, Integrator::ImplicitGyroscopic, RATE);
        assert!(s.energy > 1e-3, "{}", s.energy);
    }

    /// In the wide view the large nuts and the field stay apart from each other, from the title
    /// and from the values.
    #[test]
    fn the_large_nuts_stand_beside_the_field() {
        let view = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1344.0, 1080.0));
        let places = field();
        for time in [RISE[1], 21.0, SPEC.seconds] {
            let camera = camera_at(time);
            let at = |p: Vec3| camera.project(p, view).0;
            for (spot, _) in LARGE {
                let nut = at(front(spot));
                assert!(nut.x > 75.0 && nut.y > 213.0 && nut.y < 855.0, "{nut:?}");
                let gap = places.iter().map(|p| at(*p).distance(nut));
                assert!(gap.fold(f32::MAX, f32::min) > 150.0, "{nut:?}");
            }
            for p in places.iter().map(|p| at(*p)) {
                assert!(p.x < 1334.0 && p.y < 1070.0, "{p:?}");
                assert!(p.x > 880.0 || p.y > 145.0, "{p:?}");
                assert!(p.x > 425.0 || p.y < 925.0, "{p:?}");
            }
        }
    }

    /// Errors over the film for several step rates. Prints a table.
    #[test]
    #[ignore = "prints measurements"]
    fn errors_by_step_rate() {
        for integrator in [Integrator::Rk4, Integrator::SymplecticEuler] {
            for rate in [60.0, 120.0, 240.0, 480.0] {
                let clock = std::time::Instant::now();
                let s = film(60, integrator, rate);
                let each = clock.elapsed().as_secs_f64() / (SPEC.seconds * rate) / 63.0;
                let (flips, error) = s.flips();
                println!(
                    "{integrator:?} {rate} Hz: flips {flips}, flip time {:.1e}, energy {:.1e}, momentum {:.1e}, lean {:.4} deg, {:.2} us a nut and step",
                    error,
                    s.energy,
                    s.momentum,
                    (s.lean[1] - s.lean[0]).to_degrees(),
                    1e6 * each
                );
            }
        }
    }

    /// Time a symplectic step takes per nut, for several numbers of nuts.
    #[test]
    #[ignore = "prints measurements"]
    fn cost_by_number_of_nuts() {
        for count in [12, 57, 237, 957] {
            let mut swarm = Swarm::new(count, Integrator::SymplecticEuler).unwrap();
            let clock = std::time::Instant::now();
            for _ in 0..60 {
                swarm.step(1.0 / RATE).unwrap();
            }
            let each = 1e6 * clock.elapsed().as_secs_f64() / 60.0 / (count + 3) as f64;
            println!("{} nuts: {each:.1} us a nut and step", count + 3);
        }
    }
}
