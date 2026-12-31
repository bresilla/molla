use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::joints::pendulum::elliptic_k;
use molla_core::{BodyId, WorldId};
use molla_geometry::mass_properties::collider_mass_properties;
use molla_sim::runtime::ColliderDesc;
use molla_sim::{
    BodyParams, ColliderMass, Contacts, Control, MassProperties, Model, ModelBuilder, State,
};
use molla_solvers::{FeatherstoneSolver, Integrator, Solver};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "wing_flower",
    about: "Loose petals, nothing drives them. Each ring was spun just right to be back at 24 s.",
    look_for: "every petal turns over by itself again and again. The rings drift out of step into \
               ripples, stand as light and dark rings at 12 s, and all face you again at 24 s, \
               because the spin of each ring was chosen for it.",
    view: View::Orbit {
        start: camera(CENTRE, 25.2, -0.55, PITCH),
        rate: 0.55 / (RETURN + HOLD),
    },
    seconds: RETURN + HOLD,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const FRAME: f64 = 1.0 / 30.0;
/// Steps of the physics in one frame.
const SUBSTEPS: usize = 32;
/// Time after which every ring has turned over a whole number of times and faces as at the start (s).
const RETURN: f64 = 24.0;
/// How long the last picture then stands still (s).
const HOLD: f64 = 1.6;
/// Rings of the flower; how often the outermost turns over until then, and how much oftener each
/// next one does. Even numbers, so all end with the same face in front.
const RINGS: usize = 16;
const FLIPS: [usize; 2] = [8, 2];
/// Angle between the spin and the middle axis of a petal at the start (deg), chosen so that two flips
/// turn it by half about its front as well, which looks the same.
const LEAN: f64 = 5.3890;

/// Middle of the flower (m); its axis points at the last place of the camera, `PITCH` above level.
const CENTRE: [f64; 3] = [0.0, 8.3, 0.0];
const PITCH: f64 = 0.12;
/// Radius of the ball on which the rings lie, way from the axis to the first ring and growth of the
/// way from ring to ring (m).
const DOME: f64 = 15.0;
const PITCHES: [f64; 2] = [0.29, 1.06];
/// Span of a petal over the way between its ring and the next.
const FILL: f64 = 0.97;

/// Half axes of a petal of length 1: along it, in depth from front to back and in width. The depth
/// lies between the two others, so the front looks along the middle axis of inertia.
const HALF: Vec3 = Vec3::new(0.5, 0.29, 0.18);
const DENSITY: f64 = 1000.0;
/// The petal that the lower graph follows: the first one of this ring, counted from the middle.
const WATCHED: usize = 8;

/// Principal moments of a petal of length 1 and mass 1, by hand.
fn moments() -> Vec3 {
    let sq = HALF * HALF;
    Vec3::new(sq.y + sq.z, sq.x + sq.z, sq.x + sq.y) / 5.0
}

/// Rates about the axes of a petal that turns at one rad/s in all.
fn start() -> Vec3 {
    let (sin, cos) = LEAN.to_radians().sin_cos();
    Vec3::new(sin, cos, 0.0)
}

/// Time between two flips of a free body: half the period of its Jacobi functions.
fn flip_time(moments: Vec3, rates: Vec3) -> f64 {
    let i = moments;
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

/// Flips that a petal of `ring`, counted from the middle, makes until `RETURN`.
fn flips(ring: usize) -> usize {
    FLIPS[0] + FLIPS[1] * (RINGS - 1 - ring)
}

/// Spin of the petals of `ring` (rad/s). A free body at twice the spin does the same in half the time.
fn spin(ring: usize) -> f64 {
    flips(ring) as f64 * flip_time(moments(), start()) / RETURN
}

/// Direction from the flower to the last place of the camera.
fn facing() -> Vec3 {
    let (sin, cos) = PITCH.sin_cos();
    Vec3::new(0.0, sin, cos)
}

/// Way between `ring` and the one inside it (m).
fn pitch(ring: usize) -> f64 {
    PITCHES[0] * PITCHES[1].powi(ring as i32)
}

/// Places of the petals of `ring` and the way out of the dome there.
fn places(ring: usize) -> Vec<[Vec3; 2]> {
    let angle = (0..=ring).map(pitch).sum::<f64>() / DOME;
    let count = (TAU * DOME * angle.sin() / pitch(ring)).floor() as usize;
    let axis = facing();
    let side = Vec3::X;
    let up = axis.cross(side);
    (0..count)
        .map(|k| {
            let round = TAU * (k as f64 + 0.5 * (ring % 2) as f64) / count as f64;
            let out = axis * angle.cos() + (side * round.cos() + up * round.sin()) * angle.sin();
            [Vec3::from(CENTRE) + (out - axis) * DOME, out]
        })
        .collect()
}

/// Colour of the front half of the petals of `ring`.
fn tint(ring: usize) -> Color32 {
    const ROW: [Color32; 5] = [
        palette::AMBER,
        palette::CORAL,
        palette::ROSE,
        palette::VIOLET,
        palette::SKY,
    ];
    let place = ring as f64 / (RINGS - 1) as f64 * (ROW.len() - 1) as f64;
    let k = (place as usize).min(ROW.len() - 2);
    palette::mix(ROW[k], ROW[k + 1], place - k as f64)
}

/// Mass and moments of a petal of `ring`, from molla's own rule for the shape.
fn mass(ring: usize) -> Result<MassProperties> {
    let mut desc = ColliderDesc::new(ColliderGeometry::Ellipsoid {
        half_axes: HALF * span(ring),
    });
    desc.mass = ColliderMass::Density(DENSITY);
    Ok(collider_mass_properties(&desc)?)
}

/// Length of the petals of `ring` (m).
fn span(ring: usize) -> f64 {
    FILL * pitch(ring)
}

/// A petal that touches nothing, and what is known of its motion.
struct Petal {
    ring: usize,
    place: Vec3,
    /// Principal moments (kg m^2).
    moments: Vec3,
    /// Way out of the dome, where the front points at the start.
    out: Vec3,
    /// Turn at the start.
    turn: Quat,
    /// Spin momentum in space and energy at the start, and the largest change of each over it.
    momentum: Vec3,
    energy: f64,
    drift: [f64; 2],
    /// Rate about the front axis, and when it changed sign: the flips.
    rate: f64,
    flips: Vec<f64>,
}

impl Petal {
    /// Spin momentum in space, energy and rate about the front axis of the petal in `pose`.
    fn motion(&self, pose: &Transform, velocity: &SpatialVector) -> (Vec3, f64, f64) {
        let rates = pose.rotation.inverse() * velocity.angular;
        let momentum = self.moments * rates;
        (pose.rotation * momentum, 0.5 * rates.dot(momentum), rates.y)
    }
}

struct WingFlower {
    model: Model,
    state: State,
    next: State,
    control: Control,
    solver: FeatherstoneSolver,
    petals: Vec<Petal>,
    /// The first petal of every ring.
    first: Vec<usize>,
    time: f64,
    /// Time and angle of the front of the watched petal (deg).
    history: Vec<(f64, f64)>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let (mut petals, mut first, mut start_rates) = (Vec::new(), Vec::new(), Vec::new());
    for ring in 0..RINGS {
        first.push(petals.len());
        let mass = mass(ring)?;
        let axes = mass.inertia;
        let moments = Vec3::new(axes.x_axis.x, axes.y_axis.y, axes.z_axis.z);
        let rates = start() * spin(ring);
        // Turn that puts the spin momentum along the way out of the dome.
        let lean = Quat::from_rotation_arc((moments * rates).normalize(), Vec3::Y);
        for [place, out] in places(ring) {
            b.begin_articulation();
            let body = b.add_body(
                BodyParams::new()
                    .with_world(WorldId(0))
                    .with_mass(mass.mass)
                    .with_inertia(mass.inertia),
            );
            // The petals lie along the way out from the middle of the flower.
            let along = out.cross(facing().cross(out)).normalize();
            let turn = Mat3::from_cols(along, out, along.cross(out));
            let pose = Transform::new(place, Quat::from_mat3(&turn) * lean);
            b.add_joint_free(BodyId::NONE, body, pose, Transform::IDENTITY)?;
            start_rates.extend([0.0, 0.0, 0.0, rates.x, rates.y, rates.z]);
            petals.push(Petal {
                ring,
                place,
                moments,
                out,
                turn: pose.rotation,
                momentum: Vec3::ZERO,
                energy: 0.0,
                drift: [0.0; 2],
                rate: 0.0,
                flips: Vec::new(),
            });
        }
    }
    let model = b.build()?;
    let mut state = model.state()?;
    state.joint_qd.host_mut()?.copy_from_slice(&start_rates);
    molla_sim::eval_fk(&model, &mut state)?;
    molla_sim::eval_body_velocities(&model, &mut state)?;
    let bodies = state.body_q.host()?.iter().zip(state.body_qd.host()?);
    for (petal, (pose, velocity)) in petals.iter_mut().zip(bodies) {
        (petal.momentum, petal.energy, petal.rate) = petal.motion(pose, velocity);
    }
    let mut solver = FeatherstoneSolver::new_cpu();
    solver.integrator = Integrator::SymplecticEuler;
    let mut scene = WingFlower {
        next: state.clone_host()?,
        control: model.control(),
        model,
        state,
        solver,
        petals,
        first,
        time: 0.0,
        history: Vec::new(),
    };
    scene.history.push((0.0, scene.turned(WATCHED - 1)));
    Ok(Box::new(scene))
}

/// Half of a petal, in front of its middle or behind it, in the frame of `pose`.
fn half(canvas: &mut Canvas, pose: &Transform, length: f64, front: bool, color: Color32) {
    const ROUND: usize = 20;
    const UP: usize = 4;
    let point = |k: usize, up: usize| {
        let (sin, cos) = (TAU * k as f64 / ROUND as f64).sin_cos();
        let (rise, flat) = (0.25 * TAU * up as f64 / UP as f64).sin_cos();
        let rise = if front { rise } else { -rise };
        let unit = Vec3::new(flat * cos, rise, flat * sin);
        let place = pose.transform_point(unit * HALF * length);
        (place, (pose.rotation * (unit / HALF)).normalize())
    };
    for k in 0..ROUND {
        for up in 0..UP {
            let [a, b, c, d] =
                [(k, up), (k + 1, up), (k + 1, up + 1), (k, up + 1)].map(|(k, up)| point(k, up));
            canvas.smooth([a.0, b.0, c.0], [a.1, b.1, c.1], color);
            if up + 1 < UP {
                canvas.smooth([a.0, c.0, d.0], [a.1, c.1, d.1], color);
            }
        }
    }
}

impl WingFlower {
    fn returned(&self) -> bool {
        self.time > RETURN - 0.5 * FRAME
    }

    /// One step of the physics, and what every petal did in it.
    fn advance(&mut self, h: f64) -> Result<()> {
        self.solver.step(
            &self.model,
            &self.state,
            &self.control,
            &Contacts::with_capacity(0),
            h,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        self.time += h;
        let bodies = self
            .state
            .body_q
            .host()?
            .iter()
            .zip(self.state.body_qd.host()?);
        for (petal, (pose, velocity)) in self.petals.iter_mut().zip(bodies) {
            let (momentum, energy, rate) = petal.motion(pose, velocity);
            let off = (momentum - petal.momentum).length() / petal.momentum.length();
            petal.drift[0] = petal.drift[0].max(off);
            petal.drift[1] = petal.drift[1].max((energy / petal.energy - 1.0).abs());
            if rate * petal.rate < 0.0 {
                let part = rate.abs() / (rate - petal.rate).abs();
                petal.flips.push(self.time - part * h);
            }
            petal.rate = rate;
        }
        Ok(())
    }

    /// Angle between the front of petal `i` and where it pointed at the start (deg).
    fn away(&self, i: usize) -> f64 {
        self.state.body_q.host().map_or(f64::NAN, |poses| {
            let front = poses[i].rotation * Vec3::Y;
            front
                .dot(self.petals[i].out)
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees()
        })
    }

    /// Angle by which petal `i` is turned from its pose at the start, in any direction (deg). Half a
    /// turn about the front axis looks the same.
    fn astray(&self, i: usize) -> f64 {
        self.state.body_q.host().map_or(f64::NAN, |poses| {
            let turn = self.petals[i].turn.inverse() * poses[i].rotation;
            2.0 * turn.w.abs().max(turn.y.abs()).min(1.0).acos().to_degrees()
        })
    }

    /// [`Self::away`] of the first petal of `ring`; its other petals do the same.
    fn turned(&self, ring: usize) -> f64 {
        self.away(self.first[ring])
    }

    /// Largest value of `of` over all petals; not a number where one is.
    fn worst(&self, of: impl Fn(&Petal) -> f64) -> f64 {
        self.petals.iter().map(of).fold(0.0, |most, value| {
            if value.is_nan() || value > most {
                value
            } else {
                most
            }
        })
    }

    /// Which way every ring faces now, and one petal over time.
    fn plot(&self) -> Panel {
        let mut sheet = Sheet::new(820, 1040);
        let area = Area(72, 70, 720, 380);
        let axes = Axes {
            x: (0.0, RINGS as f64 + 1.0),
            y: (-6.0, 190.0),
            x_ticks: &[1.0, 4.0, 8.0, 12.0, 16.0],
            y_ticks: &[0.0, 45.0, 90.0, 135.0, 180.0],
        };
        let map = sheet.axes(area, &axes);
        for ring in 0..RINGS {
            let x = ring as f64 + 1.0;
            let [left, top] = map(x - 0.36, self.turned(ring).max(2.0)).into();
            let [right, foot] = map(x + 0.36, 0.0).into();
            let bar = Area(
                left as usize,
                top as usize,
                (right - left) as usize,
                (foot - top) as usize,
            );
            sheet.fill(bar, tone::readable(tint(ring), tone::GROUND, tone::LINE));
        }
        sheet.text(
            72,
            40,
            "how far each ring is turned away now, degrees",
            tone::INK,
        );
        sheet.text(560, 480, "ring, from the middle", tone::INK);
        let area = Area(72, 580, 720, 380);
        let axes = Axes {
            x: (0.0, RETURN),
            y: (-6.0, 190.0),
            x_ticks: &[0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0],
            y_ticks: &[0.0, 45.0, 90.0, 135.0, 180.0],
        };
        let map = sheet.axes(area, &axes);
        let line = self.history.iter().copied();
        sheet.curve(area, &map, line, 3.0, tint(WATCHED - 1));
        sheet.text(
            72,
            550,
            format!("one petal of ring {WATCHED}, degrees"),
            tone::INK,
        );
        sheet.text(730, 990, "time, s", tone::INK);
        sheet.into_panel("Front or back")
    }
}

impl Scene for WingFlower {
    fn slowdown(&self) -> f64 {
        if self.returned() { f64::INFINITY } else { 1.0 }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        if dt == 0.0 {
            return Ok(());
        }
        let steps = (dt / FRAME * SUBSTEPS as f64).round().max(1.0);
        for _ in 0..steps as usize {
            self.advance(dt / steps)?;
        }
        self.history.push((self.time, self.turned(WATCHED - 1)));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let Ok(poses) = self.state.body_q.host() else {
            return;
        };
        for (petal, pose) in self.petals.iter().zip(poses) {
            let front = tint(petal.ring);
            let back = palette::mix(front, palette::GRAPHITE, 0.92);
            let span = span(petal.ring);
            half(canvas, pose, span, true, front);
            half(canvas, pose, span, false, back);
        }
        let made = |ring: usize| self.petals[self.first[ring]].flips.len();
        canvas.text(format!(
            "turned over  outer ring {:2} times, inner ring {:2} times",
            made(RINGS - 1),
            made(0)
        ));
        canvas.text(if !self.returned() {
            format!("all face the front again in {:4.1} s", RETURN - self.time)
        } else {
            "back: all face the front again".into()
        });
        canvas.side = Some(0.38);
        canvas.panel(self.plot());
    }

    fn sample(&self) -> Result<Sample> {
        let mut finite = true;
        for value in [&self.state.joint_q, &self.state.joint_qd] {
            finite &= value.host()?.iter().all(|v| v.is_finite());
        }
        Ok(Sample {
            finite,
            ..Default::default()
        })
    }

    fn checks(&self) -> Vec<Check> {
        let gap = |petal: &Petal| RETURN / flips(petal.ring) as f64;
        let count = |petal: &Petal| {
            let last = petal.flips.last().copied().unwrap_or(f64::NAN);
            (last / gap(petal) - (petal.flips.len() as f64 - 0.5)).abs()
                + petal.flips.len().abs_diff(flips(petal.ring)) as f64
        };
        let time = |petal: &Petal| match petal.flips[..] {
            [first, .., last] => {
                let mean = (last - first) / (petal.flips.len() - 1) as f64;
                100.0 * (mean / gap(petal) - 1.0).abs()
            }
            _ => f64::NAN,
        };
        let away = (0..self.petals.len())
            .map(|i| self.away(i))
            .fold(0.0, f64::max);
        let astray = (0..self.petals.len())
            .map(|i| self.astray(i))
            .fold(0.0, f64::max);
        let by_hand = self.worst(|petal| {
            let mass = 4.0 / 3.0 * PI * HALF.element_product() * DENSITY;
            let own = moments() * mass * span(petal.ring).powi(5);
            (own - petal.moments).length() / petal.moments.length()
        });
        let mut room = f64::INFINITY;
        for (i, a) in self.petals.iter().enumerate() {
            for b in &self.petals[i + 1..] {
                let reach = HALF.x * (span(a.ring) + span(b.ring));
                room = room.min((a.place - b.place).length() - reach);
            }
        }
        vec![
            Check::at_most(
                "flips off the count asked, any petal",
                self.worst(count),
                0.1,
                "",
            ),
            Check::at_most(
                "time between flips off the exact formula",
                self.worst(time),
                0.2,
                "%",
            ),
            Check::at_most(
                "change of a petal's spin momentum",
                100.0 * self.worst(|petal| petal.drift[0]),
                1e-4,
                "%",
            ),
            Check::at_most(
                "change of a petal's energy",
                100.0 * self.worst(|petal| petal.drift[1]),
                0.01,
                "%",
            ),
            Check::at_most(
                "farthest that a front is turned away at the end",
                away,
                15.0,
                "deg",
            ),
            Check::at_most(
                "farthest that a petal is turned from its start at the end",
                astray,
                5.0,
                "deg",
            ),
            Check::at_most(
                "moments by hand off those of molla",
                100.0 * by_hand,
                1e-9,
                "%",
            ),
            Check::at_least(
                "room between petals that turn any way",
                1e3 * room,
                0.0,
                "mm",
            ),
        ]
    }
}
