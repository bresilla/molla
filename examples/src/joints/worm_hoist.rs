use super::gears::{
    self, Fall, Rope, Shaft, Spur, band, disc, drive, ease, effort, external, prism, rough_teeth,
    spokes,
};
use crate::harness::prelude::*;
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "worm_hoist",
    about: "Two screws lift the same weight. When the motors let go, the shallow one holds it, the steep one does not.",
    look_for: "the left worm has one shallow thread and turns 30 times for one turn of its wheel, the right one has four steep threads and turns 7.5 times; the friction is the same, but only below the friction angle of the teeth can the wheel not push the worm round.",
    view: View::Orbit {
        start: camera([-0.06, 0.6, 0.0], 2.1, 0.3, 0.14),
        rate: 0.016,
    },
    seconds: 14.0,
    limits: Limits {
        budget: 1200.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

pub const WHEEL: usize = 30;
pub const CUT: Spur = Spur {
    module: 0.012,
    pressure: 20.0 * PI / 180.0,
    slack: 0.0003,
    face: 0.02,
    steps: [7, 3],
};
/// Pitch radius of the worms (m), and half the length of their threads (m).
pub const WORM: f64 = 0.06;
pub const HALF_LENGTH: f64 = 0.07;
/// Radii of the root and the tip of the thread (m).
const THREAD: [f64; 2] = [WORM - 1.25 * CUT.module, WORM + CUT.module];
pub const FRICTION: f64 = 0.15;
const WEIGHT: f64 = 10.0;
/// Radius of the drums the ropes wind on (m).
const DRUM: f64 = 0.1;
const LOAD: Rope = Rope {
    mass: WEIGHT,
    half: Vec3::splat(0.06),
    drum: DRUM,
};
/// Heights of the wheels' axes and of the weights at the start (m).
const HEIGHT: f64 = 0.95;
const LOW: f64 = 0.16;
/// Speed of both wheels while the motors lift (rad/s).
const SPEED: f64 = 0.5;
const GAIN: f64 = 500.0;
/// Torque a motor that is switched off still resists with, over its speed (N m s/rad).
const DRAG: f64 = 0.2;
const RAMP: f64 = 1.0;
const OFF: f64 = 7.0;
const LIFTING: [f64; 2] = [1.5, 7.0];
const LET_GO: [f64; 2] = [8.0, 13.8];
const SUBSTEPS: usize = 16;
/// Video frames the shown values are averaged over: half a second.
const SHOWN: usize = 15;

pub struct Hoist {
    pub name: &'static str,
    pub starts: usize,
    /// Facets of one turn of thread, and slices along a wheel tooth.
    pub facets: usize,
    pub slices: usize,
    pub x: f64,
    pub worm: Color32,
    pub wheel: Color32,
}

const HOISTS: [Hoist; 2] = [
    Hoist {
        name: "shallow",
        starts: 1,
        facets: 72,
        slices: 6,
        x: -0.34,
        worm: palette::CORAL,
        wheel: palette::TEAL,
    },
    Hoist {
        name: "steep  ",
        starts: 4,
        facets: 72,
        slices: 10,
        x: 0.34,
        worm: palette::VIOLET,
        wheel: palette::AMBER,
    },
];

/// Mean torques on a worm and how far a facet or a contact off the pitch circle can move them.
struct Torque {
    value: f64,
    spread: f64,
}

impl Hoist {
    /// Advance of the thread per radian of the worm (m).
    fn advance(&self) -> f64 {
        0.5 * CUT.module * self.starts as f64
    }

    /// Turns of the worm for one turn of the wheel.
    pub fn ratio(&self) -> f64 {
        WHEEL as f64 / self.starts as f64
    }

    /// Torque on the worm over the force along its axis, at a contact `rho` from the axis with
    /// the flank normal `n` given around, along and out from the axis. The thread slides
    /// against the push with `sign` 1 and with it at -1.
    fn lever(&self, rho: f64, n: [f64; 3], sign: f64) -> f64 {
        let lead = (self.advance() / rho).atan();
        let (around, along) = (n[0].abs(), n[1].abs());
        rho * (around + sign * FRICTION * lead.cos()) / (along - sign * FRICTION * lead.sin())
    }

    /// Normal of the true flank at `rho`.
    fn normal(&self, rho: f64) -> [f64; 3] {
        let slope = self.advance() / rho;
        let out = CUT.pressure.tan();
        let size = (1.0 + slope * slope + out * out).sqrt();
        [slope / size, 1.0 / size, out / size]
    }

    /// Torque on the worm against the weight (`sign` 1), or that the weight puts on it (-1).
    fn torque(&self, sign: f64) -> Torque {
        let push = LOAD.load() / CUT.pitch(WHEEL);
        let value = push * self.lever(WORM, self.normal(WORM), sign);
        // A facet spans one step around the axis and leans by up to half of it.
        let lean = PI / self.facets as f64;
        let [around, along, out] = self.normal(WORM);
        let tilted = |a: f64| [around * a.cos() + out * a.sin(), along, out * a.cos()];
        let facet = [lean, -lean]
            .map(|a| (push * self.lever(WORM, tilted(a), sign) - value).abs())
            .into_iter()
            .fold(0.0, f64::max);
        // Contacts wander by one module to both sides of the pitch circle.
        let wander = [CUT.module, -CUT.module]
            .map(|d| push * self.lever(WORM + d, self.normal(WORM + d), sign) - value);
        let bias = 0.5 * (wander[0] + wander[1]).abs();
        let passed = SPEED * (LIFTING[1] - LIFTING[0]) * WHEEL as f64 / TAU;
        let left = (facet + wander[0].abs().max(wander[1].abs())) / passed;
        Torque {
            value,
            spread: (left + bias) / value.abs(),
        }
    }

    /// Angle the wheel can stand off its worm (rad).
    fn lag(&self) -> f64 {
        let load = LOAD.load();
        let thinned = 2.0 * (self.thread_bulge() + self.tooth_bulge());
        let mesh = CUT.lag(external(WHEEL), external(WHEEL), load);
        mesh + thinned / CUT.pitch(WHEEL)
    }

    /// How far the flat pieces of a thread stand out of its true flank along the axis (m). The
    /// highest line of a piece joins its root at one end to its tip at the other.
    fn thread_bulge(&self) -> f64 {
        let [root, tip] = THREAD;
        let half = PI / self.facets as f64;
        self.advance() * (half.tan() * (tip - root) / (tip + root)).atan()
    }

    /// How far the convex slices of a wheel tooth stand out of its cut flanks, along the pitch
    /// circle (m).
    fn tooth_bulge(&self) -> f64 {
        let rows: Vec<_> = (0..=self.slices).map(|i| self.layer(i)).collect();
        let mut bulge: f64 = 0.0;
        for ends in rows.windows(2) {
            for side in [-1.0, 1.0] {
                let [low, high] = [ends[0], ends[1]].map(|z| self.flank(z, side));
                for a in &low {
                    for b in &high {
                        let middle = 0.5 * (ends[0] + ends[1]);
                        let (rho, angle) = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]));
                        let out = side * (angle - self.cut_angle(middle, side, rho));
                        bulge = bulge.max(out * CUT.pitch(WHEEL));
                    }
                }
            }
        }
        bulge
    }

    /// Place of the plane `i` between slices of the wheel along its axis (m).
    fn layer(&self, i: usize) -> f64 {
        CUT.face * (2.0 * i as f64 / self.slices as f64 - 1.0)
    }

    /// Side of the gap of the thread at the distance `z` in front of the worm's axis and the
    /// height `v` over its pitch line: place along the worm from the middle of the gap, and its
    /// slope over `v`.
    fn gap_side(&self, z: f64, side: f64, v: f64) -> [f64; 2] {
        let y = WORM + v;
        let rho = y.hypot(z);
        let wide = 0.25 * PI * CUT.module + (rho - WORM) * CUT.pressure.tan();
        [
            self.advance() * z.atan2(y) + side * wide,
            side * CUT.pressure.tan() * y / rho - self.advance() * z / (rho * rho),
        ]
    }

    /// Radius and angle on the wheel that this side of the gap cuts at the height `v`. The gap
    /// moves along like a rack and touches the flank where its normal meets the pitch point.
    fn hobbed(&self, z: f64, side: f64, v: f64) -> [f64; 2] {
        let r = CUT.pitch(WHEEL);
        let [place, slope] = self.gap_side(z, side, v);
        let along = -v / slope;
        let turn = (along - place) / r;
        [along.hypot(r - v), along.atan2(r - v) - turn]
    }

    /// Angle of the cut flank at `rho` from the middle of the tooth, straight towards the axis
    /// where the thread no longer cuts.
    fn cut_angle(&self, z: f64, side: f64, rho: f64) -> f64 {
        let step = 0.01 * CUT.module;
        let radius = |v: f64| self.hobbed(z, side, v)[0];
        let mut high = 0.0;
        while radius(high) > rho && radius(high + step) < radius(high) {
            high += step;
        }
        let mut low = -2.0 * CUT.module;
        for _ in 0..50 {
            let v = 0.5 * (low + high);
            if radius(v) > rho {
                low = v;
            } else {
                high = v;
            }
        }
        self.hobbed(z, side, high)[1]
    }

    /// Radii and angles along one flank of a wheel tooth from root to tip.
    fn flank(&self, z: f64, side: f64) -> Vec<[f64; 2]> {
        let steps = CUT.steps[0];
        let root = CUT.pitch(WHEEL) - 1.25 * CUT.module;
        (0..=steps)
            .map(|i| root + 2.25 * CUT.module * i as f64 / steps as f64)
            .map(|rho| [rho, self.cut_angle(z, side, rho)])
            .collect()
    }

    /// Speed at which the weight turns the released worm backwards (rad/s).
    fn runaway(&self) -> f64 {
        self.torque(-1.0).value / DRAG
    }

    /// Convex pieces of the thread about Z, a ridge at the height 0 on the +Y side.
    pub fn thread(&self) -> Vec<Vec<Vec3>> {
        let pitch = PI * CUT.module;
        let [root, tip] = THREAD;
        let thin = CUT.slack + self.thread_bulge();
        let half = |rho: f64| 0.25 * pitch - thin - (rho - WORM) * CUT.pressure.tan();
        let step = TAU / self.facets as f64;
        let section = |start: usize, k: i64| {
            let phi = 0.5 * PI + step * k as f64;
            let z = self.advance() * step * k as f64 + pitch * start as f64;
            [(root, -1.0), (root, 1.0), (tip, 1.0), (tip, -1.0)].map(|(rho, side): (f64, f64)| {
                Vec3::new(rho * phi.cos(), rho * phi.sin(), z + side * half(rho))
            })
        };
        let mut parts = Vec::new();
        for start in 0..self.starts {
            let middle = -pitch * start as f64 / (self.advance() * step);
            let count = (HALF_LENGTH / (self.advance() * step)).round();
            for k in (middle - count).round() as i64..(middle + count).round() as i64 {
                let (a, b) = (section(start, k), section(start, k + 1));
                parts.push(a.into_iter().chain(b).collect());
            }
        }
        parts
    }

    /// Teeth of the wheel about Z, cut by the thread, a gap towards -Y.
    pub fn wheel_teeth(&self) -> Vec<Vec<Vec3>> {
        let thin = (CUT.slack + self.tooth_bulge()) / CUT.pitch(WHEEL);
        let faces: Vec<_> = (0..=self.slices)
            .map(|i| {
                let z = self.layer(i);
                let [left, right] = [-1.0, 1.0].map(|side| {
                    let flank = self.flank(z, side).into_iter();
                    flank.map(move |[rho, angle]| (rho, angle - side * thin, z))
                });
                left.chain(right.rev()).collect::<Vec<_>>()
            })
            .collect();
        let mut parts = Vec::new();
        for k in 0..WHEEL {
            let middle = -0.5 * PI + TAU * (k as f64 + 0.5) / WHEEL as f64;
            for ends in faces.windows(2) {
                let points = ends.iter().flatten().map(|&(rho, angle, z)| {
                    let a = middle + angle;
                    Vec3::new(rho * a.cos(), rho * a.sin(), z)
                });
                parts.push(points.collect());
            }
        }
        parts
    }

    fn axis(&self) -> Vec3 {
        Vec3::new(self.x, HEIGHT, 0.0)
    }

    fn worm_axis(&self) -> Vec3 {
        self.axis() - Vec3::Y * (CUT.pitch(WHEEL) + WORM)
    }
}

#[derive(Clone, Copy, Default)]
struct Totals {
    worm: f64,
    wheel: f64,
    /// Motor torque times time.
    pushed: f64,
}

struct Unit {
    worm: Shaft,
    wheel: Shaft,
    weight: BodyHandle,
    motor: JointHandle,
    parts: [Vec<Vec<Vec3>>; 2],
    totals: Totals,
    lifting: Option<[Totals; 2]>,
    let_go: Option<[Totals; 2]>,
    /// Largest angle of the wheel off its worm (rad).
    off: f64,
    fall: Fall,
    /// Time and totals at the last video frames.
    recent: VecDeque<(f64, Totals)>,
}

struct WormHoist {
    world: RigidWorld,
    units: Vec<Unit>,
    time: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let mut units = Vec::new();
    for (k, hoist) in HOISTS.iter().enumerate() {
        let group = 1 << k;
        let (mass, inertia) = disc(WORM, 2.0 * HALF_LENGTH);
        let worm = rigid::body(
            &mut world,
            Transform::new(hoist.worm_axis(), gears::along(Vec3::X)),
            mass + 0.5,
            inertia + Vec3::splat(5.0e-4),
        )?;
        let thread = hoist.thread();
        rough_teeth(&mut world, worm, &thread, group, FRICTION)?;
        let (mass, inertia) = disc(CUT.pitch(WHEEL), 0.06);
        let wheel = rigid::body(
            &mut world,
            Transform::from_translation(hoist.axis()),
            mass,
            inertia + LOAD.inertia(),
        )?;
        let teeth = hoist.wheel_teeth();
        rough_teeth(&mut world, wheel, &teeth, group, FRICTION)?;
        let at = Vec3::new(hoist.x - DRUM, LOW, 0.1);
        let mut join = |body: BodyHandle, at: Vec3, axis: Vec3| {
            rigid::joint(&mut world, None, body, JointType::Revolute, at, axis)
        };
        let motor = join(worm, hoist.worm_axis(), Vec3::X)?;
        let turn = join(wheel, hoist.axis(), Vec3::NEG_Z)?;
        let weight = LOAD.hang(&mut world, (wheel, turn), Vec3::NEG_Z, at, Vec3::Y)?;
        units.push(Unit {
            worm: Shaft::new(&world, worm, Vec3::X)?,
            wheel: Shaft::new(&world, wheel, Vec3::NEG_Z)?,
            weight,
            motor,
            parts: [thread, teeth],
            totals: Totals::default(),
            lifting: None,
            let_go: None,
            off: 0.0,
            fall: Fall::default(),
            recent: VecDeque::from([(0.0, Totals::default())]),
        });
    }
    Ok(Box::new(WormHoist {
        world,
        units,
        time: 0.0,
    }))
}

impl Scene for WormHoist {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let rise = ease(self.time + h, [0.0, RAMP]);
            for (unit, hoist) in self.units.iter().zip(&HOISTS) {
                let (speed, gain) = if self.time < OFF {
                    (SPEED * hoist.ratio() * rise, GAIN)
                } else {
                    (0.0, DRAG)
                };
                drive(&mut self.world, unit.motor, speed, [gain, f64::INFINITY])?;
            }
            self.world.step(h)?;
            self.time += h;
            for (unit, hoist) in self.units.iter_mut().zip(&HOISTS) {
                unit.worm.follow(&self.world)?;
                unit.wheel.follow(&self.world)?;
                unit.totals.worm = unit.worm.angle;
                unit.totals.wheel = unit.wheel.angle;
                unit.totals.pushed += effort(&self.world, unit.motor)? * h;
                let off = unit.wheel.angle - unit.worm.angle / hoist.ratio();
                unit.off = unit.off.max(off.abs());
                unit.fall.follow(-DRUM * unit.wheel.rate(&self.world), h);
                for (window, times) in [(&mut unit.lifting, LIFTING), (&mut unit.let_go, LET_GO)] {
                    if (times[0]..=times[1]).contains(&self.time) {
                        let first = window.map_or(unit.totals, |w| w[0]);
                        *window = Some([first, unit.totals]);
                    }
                }
            }
        }
        for unit in &mut self.units {
            unit.recent.push_back((self.time, unit.totals));
            if unit.recent.len() > SHOWN + 1 {
                unit.recent.pop_front();
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (unit, hoist) in self.units.iter().zip(&HOISTS) {
            self.draw_hoist(canvas, unit, hoist);
        }
        let word = if self.time < OFF {
            "motors lift"
        } else {
            "motors off, they only drag a little"
        };
        canvas.text(format!("{word:<36}"));
        for (unit, hoist) in self.units.iter().zip(&HOISTS) {
            let (from, before) = unit.recent[0];
            let span = (self.time - from).max(f64::MIN_POSITIVE);
            let turned = unit.totals.wheel - before.wheel;
            let rise = 100.0 * DRUM * turned / span;
            let torque = (unit.totals.pushed - before.pushed) / span;
            let holds = rise.abs() < 0.05;
            let state = if holds {
                "holds".into()
            } else {
                let way = if rise > 0.0 { "up  " } else { "down" };
                format!("{way} {:3.1} cm/s", rise.abs())
            };
            let ratio = if holds {
                "-".into()
            } else {
                format!("{:.1}", (unit.totals.worm - before.worm) / turned)
            };
            canvas.text(format!(
                "{}  ratio {ratio:>4}   motor {torque:4.2} Nm   {state:<13}",
                hoist.name
            ));
        }
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(self.units.iter().fold(f64::INFINITY, |low, unit| {
                let pose = self.world.scene.body_pose(unit.weight);
                low.min(pose.map_or(f64::NAN, |p| p.position.y - 0.06))
            })),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks = Vec::new();
        for (unit, hoist) in self.units.iter().zip(&HOISTS) {
            let name = hoist.name.trim_end();
            let change = |window: Option<[Totals; 2]>, times: [f64; 2]| {
                let [a, b] = window.unwrap_or([Totals::default(); 2]);
                let seconds = times[1] - times[0];
                (
                    b.worm - a.worm,
                    b.wheel - a.wheel,
                    (b.pushed - a.pushed) / seconds,
                )
            };
            let (worm, wheel, torque) = change(unit.lifting, LIFTING);
            let slack = 2.0 * hoist.lag() / (SPEED * (LIFTING[1] - LIFTING[0]));
            checks.push(Check::within(
                format!("{name}: worm / wheel speed off {:.1}", hoist.ratio()),
                100.0 * (worm / wheel / hoist.ratio() - 1.0),
                100.0 * slack,
                "%",
            ));
            let lift = hoist.torque(1.0);
            checks.push(Check::within(
                format!("{name}: lifting torque off {:.3} Nm", lift.value),
                100.0 * (torque / lift.value - 1.0),
                100.0 * (lift.spread + slack),
                "%",
            ));
            let (worm, wheel, _) = change(unit.let_go, LET_GO);
            let back = hoist.torque(-1.0);
            if back.value < 0.0 {
                checks.push(Check::at_most(
                    format!("{name}: wheel slips once let go"),
                    360.0 / TAU * wheel.abs(),
                    360.0 / TAU * hoist.lag(),
                    "deg",
                ));
            } else {
                let speed = -worm / (LET_GO[1] - LET_GO[0]);
                checks.push(Check::within(
                    format!("{name}: worm runs back off {:.2} rad/s", hoist.runaway()),
                    100.0 * (speed / hoist.runaway() - 1.0),
                    100.0 * (back.spread + slack),
                    "%",
                ));
            }
            checks.push(Check::at_most(
                format!("{name}: wheel off its worm"),
                360.0 / TAU * unit.off,
                360.0 / TAU * hoist.lag(),
                "deg",
            ));
            checks.push(unit.fall.check(&format!("{name}: ")));
        }
        checks
    }
}

const FRAME: Color32 = palette::STEEL;

impl WormHoist {
    fn draw_hoist(&self, canvas: &mut Canvas, unit: &Unit, hoist: &Hoist) {
        let pose = |body: BodyHandle| {
            let pose = self.world.scene.body_pose(body);
            pose.unwrap_or(Transform::IDENTITY)
        };
        let (worm, wheel) = (pose(unit.worm.body), pose(unit.wheel.body));
        for part in &unit.parts[0] {
            thread_piece(canvas, worm, part, hoist.worm);
        }
        let core = WORM - 1.2 * CUT.module;
        let along = |x: f64| hoist.worm_axis() + Vec3::X * x;
        canvas.cylinder(along(-0.115), along(0.115), core, hoist.worm);
        canvas.cylinder(along(-0.24), along(0.16), 0.016, palette::IVORY);
        canvas.cylinder(along(-0.34), along(-0.2), 0.055, palette::GRAPHITE);
        // Pale mark on the end of the worm, off its axis.
        let mark = worm.transform_point(Vec3::new(0.0, 0.03, 0.115));
        canvas.cylinder(
            mark - Vec3::X * 0.004,
            mark + Vec3::X * 0.004,
            0.01,
            palette::IVORY,
        );
        for (k, part) in unit.parts[1].iter().enumerate() {
            let color = if k < hoist.slices {
                palette::IVORY
            } else {
                hoist.wheel
            };
            prism(canvas, wheel, part, color);
        }
        let root = CUT.pitch(WHEEL) - 1.2 * CUT.module;
        band(
            canvas,
            wheel,
            [root - 0.03, root],
            [0.0, CUT.face],
            hoist.wheel,
        );
        let marked = Quat::from_rotation_z(-0.5 * PI + PI / WHEEL as f64);
        spokes(
            canvas,
            wheel.compose(&Transform::new(Vec3::ZERO, marked)),
            5,
            [0.05, root - 0.025],
            [0.0, 0.014, 0.012],
            [hoist.wheel, palette::IVORY],
        );
        // Drum in front of the wheel, its rope and the weight.
        let drum = [[DRUM - 0.012, 0.012], [DRUM + 0.008, 0.006]];
        band(
            canvas,
            wheel,
            [0.016, drum[0][0]],
            [0.1, 0.024],
            hoist.wheel,
        );
        for z in [0.074, 0.126] {
            band(canvas, wheel, [0.016, drum[1][0]], [z, 0.004], hoist.wheel);
        }
        // Pale mark on the front of the drum.
        let mark = |z: f64| wheel.transform_point(Vec3::new(0.0, 0.07, z));
        canvas.cylinder(mark(0.12), mark(0.133), 0.012, palette::IVORY);
        band(canvas, wheel, [0.016, 0.05], [0.05, 0.03], hoist.wheel);
        let axis = |z: f64| hoist.axis() + Vec3::Z * z;
        canvas.cylinder(axis(-0.12), axis(0.14), 0.0155, palette::IVORY);
        let load = pose(unit.weight).position;
        let rope = load.with_x(hoist.x - DRUM + 0.005);
        canvas.cylinder(rope, rope.with_y(HEIGHT), 0.005, palette::GRAPHITE);
        canvas.cuboid(
            Transform::from_translation(load),
            Vec3::splat(0.06),
            palette::ROSE,
        );
        canvas.cylinder(load, load + Vec3::Y * 0.085, 0.014, palette::GRAPHITE);
        // Stand behind the wheel, with a foot and the shelf of motor and worm.
        let block = |canvas: &mut Canvas, at: Vec3, half: Vec3| {
            canvas.cuboid(Transform::from_translation(at), half, FRAME);
        };
        let x = hoist.x;
        block(
            canvas,
            Vec3::new(x, 0.5 * (HEIGHT + 0.04), -0.12),
            Vec3::new(0.035, 0.5 * (HEIGHT + 0.04), 0.02),
        );
        block(
            canvas,
            Vec3::new(x, 0.012, -0.06),
            Vec3::new(0.14, 0.012, 0.12),
        );
        let shelf = hoist.worm_axis().y - WORM - CUT.module - 0.03;
        block(
            canvas,
            Vec3::new(x - 0.07, shelf, -0.05),
            Vec3::new(0.27, 0.01, 0.06),
        );
        for (at, half) in [(-0.27, 0.05), (0.135, 0.012), (-0.145, 0.012)] {
            let low = shelf + 0.01;
            let top = hoist.worm_axis().y - 0.012;
            block(
                canvas,
                Vec3::new(x + at, 0.5 * (low + top), 0.0),
                Vec3::new(half, 0.5 * (top - low), 0.03),
            );
        }
    }
}

/// One piece of thread between two sections of four corners.
pub fn thread_piece(canvas: &mut Canvas, pose: Transform, points: &[Vec3], color: Color32) {
    let p: Vec<Vec3> = points.iter().map(|&p| pose.transform_point(p)).collect();
    let inside = p.iter().copied().sum::<Vec3>() / p.len() as f64;
    for i in 1..4 {
        let j = (i + 1) % 4;
        canvas.quad([p[i], p[j], p[4 + j], p[4 + i]], inside, color);
    }
    canvas.quad([p[0], p[1], p[2], p[3]], inside, color);
    canvas.quad([p[4], p[5], p[6], p[7]], inside, color);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The power-screw formula on the pitch circle.
    #[test]
    fn torque_follows_the_power_screw_formula() {
        for hoist in &HOISTS {
            let push = LOAD.load() / CUT.pitch(WHEEL);
            let lead = (hoist.advance() / WORM).atan();
            let normal = (CUT.pressure.tan() * lead.cos()).atan().cos();
            for sign in [1.0, -1.0] {
                let mu = sign * FRICTION;
                let wanted = push * WORM * (normal * lead.sin() + mu * lead.cos())
                    / (normal * lead.cos() - mu * lead.sin());
                let got = hoist.torque(sign).value;
                assert!((got - wanted).abs() < 1e-9, "{got} {wanted}");
            }
        }
    }

    #[test]
    fn only_the_steep_worm_lies_above_the_friction_angle() {
        for (hoist, holds) in HOISTS.iter().zip([true, false]) {
            let lead = (hoist.advance() / WORM).atan();
            let normal = (CUT.pressure.tan() * lead.cos()).atan().cos();
            assert_eq!(lead.tan() < FRICTION / normal, holds);
            assert_eq!(hoist.torque(-1.0).value < 0.0, holds);
        }
    }

    #[test]
    fn a_ridge_of_the_thread_faces_a_gap_of_the_wheel() {
        for hoist in &HOISTS {
            let pitch = PI * CUT.module;
            // Along the +Y side, ridges repeat every pitch.
            let tops: Vec<f64> = hoist
                .thread()
                .iter()
                .filter(|p| p[2].x.abs() < 1e-9 && p[2].y > 0.0)
                .map(|p| 0.5 * (p[2].z + p[3].z))
                .collect();
            assert!(tops.len() >= 3, "{tops:?}");
            for z in tops {
                let off = z / pitch;
                assert!((off - off.round()).abs() < 1e-9, "{z}");
            }
            assert!((CUT.pitch(WHEEL) * TAU / WHEEL as f64 - pitch).abs() < 1e-12);
        }
    }

    #[test]
    fn flat_pieces_stay_inside_the_true_flanks() {
        assert!((gears::along(Vec3::X) * Vec3::Y - Vec3::Y).length() < 1e-12);
        for hoist in &HOISTS {
            let quarter = 0.25 * PI * CUT.module;
            let mut nearest = f64::INFINITY;
            for part in hoist.thread() {
                // Corners 1 and 2 end the upper flank at one end, 5 and 6 at the other.
                for (a, b) in [(1, 6), (2, 5)] {
                    let p = part[a].midpoint(part[b]);
                    let rho = p.x.hypot(p.y);
                    let axis = part[0]
                        .midpoint(part[6])
                        .midpoint(part[1].midpoint(part[7]));
                    let middle = part[0]
                        .midpoint(part[1])
                        .z
                        .midpoint(part[4].midpoint(part[5]).z);
                    let phi = axis.x * p.y - axis.y * p.x;
                    let phi = (phi / (rho * axis.x.hypot(axis.y))).asin();
                    let flank = quarter - (rho - WORM) * CUT.pressure.tan();
                    let room = middle + hoist.advance() * phi + flank - p.z;
                    nearest = nearest.min(room);
                }
            }
            assert!(nearest > 0.0, "{nearest}");
            assert!(nearest < 1.2 * CUT.slack, "{nearest}");
            assert!(hoist.lag() < 0.1 * TAU / WHEEL as f64, "{}", hoist.lag());
        }
    }

    #[test]
    fn thread_rolls_along_the_whole_cut_flank() {
        let r = CUT.pitch(WHEEL);
        for hoist in &HOISTS {
            for i in 0..=hoist.slices {
                let z = hoist.layer(i);
                for (side, v) in [-1.0, 1.0]
                    .into_iter()
                    .flat_map(|s| [-8.0, 0.0, 8.0].map(|v| (s, 1e-3 * v)))
                {
                    let [rho, angle] = hoist.hobbed(z, side, v);
                    let mut nearest = f64::INFINITY;
                    for k in -400..=400 {
                        let turn = 1e-3 * f64::from(k);
                        let (sin, cos) = (angle + turn).sin_cos();
                        let [place, _] = hoist.gap_side(z, side, r - rho * cos);
                        nearest = nearest.min(side * (place + r * turn - rho * sin));
                    }
                    assert!(
                        nearest > -1e-6 && nearest < 1e-6,
                        "{z} {side} {v}: {nearest}"
                    );
                }
            }
            assert!(hoist.tooth_bulge() < CUT.slack, "{}", hoist.tooth_bulge());
        }
    }

    #[test]
    fn the_steep_weight_stays_off_the_floor() {
        let up = DRUM * SPEED * (OFF - 0.5 * RAMP);
        let back = DRUM * HOISTS[1].runaway() / HOISTS[1].ratio() * (SPEC.seconds - OFF);
        assert!(LOW - 0.06 + up - back > 0.02, "{up} {back}");
        assert!(LOW + up + 0.085 < HEIGHT - DRUM);
        let spreads = HOISTS.iter().map(|h| h.torque(1.0).spread);
        assert!(spreads.fold(0.0, f64::max) < 0.05);
    }
}
