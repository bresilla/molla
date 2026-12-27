use super::craft;
use crate::harness::follow::Follow;
use crate::harness::prelude::*;
use crate::render::studio::Grain;
use crate::robots::kit;
use molla_granular::{Dust, ErodibleSoil, Exhaust, GasLayer, Jet, LightGrain};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use molla_sim::{Heightfield, JointTargetMode};
use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, TAU};

pub const SPEC: Spec = Spec {
    name: "moon_landing",
    about: "A lander's engine blows the Moon's dust away in a flat sheet, then its springs take the landing.",
    look_for: "the sheet starts while the lander is still high; each colour is a deeper layer, and fine dust leaves faster than coarse dust.",
    view: View::Orbit {
        start: camera([0.0, 3.2, 0.0], 17.0, 0.45, 0.14),
        rate: 0.0,
    },
    seconds: 25.0,
    limits: Limits {
        budget: 600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const GRAVITY: f64 = 1.62;
/// Longest step (s).
const STEP: f64 = 1.0 / 480.0;
/// Lander: mass, moments of inertia, mass of a foot, and its nozzle.
const MASS: f64 = 1960.0;
const INERTIA: Vec3 = Vec3::new(1100.0, 1300.0, 1100.0);
const FOOT_MASS: f64 = 10.0;
const EXIT_RADIUS: f64 = 0.41;
const EXIT_MACH: f64 = 5.0;
/// Feet: distance from the axis, radius, half thickness, and depth of the soles under the
/// centre of the body with the legs out.
const FEET: f64 = 2.1;
const FOOT_RADIUS: f64 = 0.34;
const FOOT_HALF: f64 = 0.05;
const LEGS: f64 = 1.9;
/// Nozzle exit under the centre of the body.
const NOZZLE: f64 = 1.3;
/// Springs and dampers of one leg, and the way they have.
const SPRING: f64 = 13_500.0;
const DAMPER: f64 = 2_600.0;
const STROKE: f64 = 0.55;
/// Height of the nozzle at the start, and the height of the soles at which the engine stops.
const START: f64 = 17.0;
const CUT: f64 = 0.5;
/// Slow motion: height of the nozzle at which it begins, how long it lasts and how slow it is.
const SLOW_AT: f64 = 5.5;
const SLOW_FOR: f64 = 0.45;
const SLOW: f64 = 10.0;
/// Ground: cells on a side, their size, and its thickness in the picture.
const CELLS: usize = 240;
const CELL: f64 = 0.10;
const HALF: f64 = 0.5 * CELLS as f64 * CELL;
const THICK: f64 = 0.5;
/// Mass of the dust that one drawn grain stands for (kg), and its size in the picture.
const SHARE: f64 = 0.006;
const DRAWN: f64 = 0.016;
/// Middle grain size by mass (m), and the usual spread and angle of the sheet (rad).
const GRAIN: f64 = 9.0e-5;
const SPREAD: f64 = 0.6;
const RISE: f64 = 0.040;
/// Dust farther out than this has left the picture.
const REACH: f64 = 14.0;
/// Layers of the ground: depth of each top (m) and colour.
const LAYERS: [(f64, Color32); 5] = [
    (0.0, palette::TEAL),
    (0.004, palette::LIME),
    (0.012, palette::AMBER),
    (0.024, palette::CORAL),
    (0.040, palette::VIOLET),
];

/// Repeatable numbers in 0..1.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) as f64 / u64::MAX as f64
    }

    /// Normal number of mean zero and deviation one.
    fn normal(&mut self) -> f64 {
        (-2.0 * self.roll().max(1e-12).ln()).sqrt() * (TAU * self.roll()).cos()
    }
}

/// Smooth random surface of deviation one, with features about `size` wide.
fn rough(dice: &mut Dice, size: f64) -> impl Fn(f64, f64) -> f64 + use<> {
    let waves: [[f64; 3]; 24] = std::array::from_fn(|_| {
        let (turn, k) = (TAU * dice.roll(), TAU / size * (0.6 + 0.8 * dice.roll()));
        [k * turn.cos(), k * turn.sin(), TAU * dice.roll()]
    });
    move |x, z| {
        let sum: f64 = waves
            .iter()
            .map(|[a, b, c]| (a * x + b * z + c).sin())
            .sum();
        sum / 12f64.sqrt()
    }
}

/// One square of the ground.
struct Patch {
    /// Height before the landing.
    level: f64,
    soil: ErodibleSoil,
    /// Depth dug so far, and dust that came down again (kg).
    dug: f64,
    fallen: f64,
    /// Dust that is loose but fills no grain yet (kg).
    loose: f64,
    radius: f64,
}

impl Patch {
    fn height(&self) -> f64 {
        self.level - self.dug + self.fallen / (self.soil.surface_density * CELL * CELL)
    }
}

/// A grain in flight and the layer it came from.
struct Flying {
    dust: Vec<Dust>,
    layer: Vec<usize>,
}

struct Landing {
    world: RigidWorld,
    body: BodyHandle,
    feet: [BodyHandle; 4],
    ground: Vec<Patch>,
    gas: GasLayer,
    flying: Flying,
    dice: Dice,
    time: f64,
    /// Thrust of the engine (N), zero once it has stopped.
    thrust: f64,
    stopped: Option<f64>,
    slow_from: Option<f64>,
    /// Dust dug, come down again and gone out of the picture (kg).
    blown: f64,
    fallen: f64,
    gone: f64,
    /// Loose dust at the start (kg).
    ready: f64,
    /// Largest share of the jet's outward push that the dust took.
    burden: f64,
    /// Speed of every grain that left the picture (m/s).
    leaving: Vec<f64>,
    /// Speed that half of them had or more (m/s).
    usual: Option<f64>,
    /// Deepest stroke of a leg.
    stroke: f64,
    /// Load of the ground on the feet in every step of the last second (N).
    loads: VecDeque<f64>,
    seen: Follow,
    aim: f64,
}

fn foot(k: usize) -> Vec3 {
    let a = FRAC_PI_4 + FRAC_PI_2 * k as f64;
    Vec3::new(a.cos(), 0.0, a.sin()) * FEET
}

/// Descent speed that the engine aims for with the nozzle at `height`.
fn descent(height: f64) -> f64 {
    (height / 5.0).clamp(0.7, 1.7)
}

fn jet(thrust: f64, height: f64) -> Jet {
    Jet {
        exhaust: Exhaust::STORABLE,
        exit_radius: EXIT_RADIUS,
        exit_mach: EXIT_MACH,
        thrust,
        height,
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut dice = Dice(7);
    let (level, firm, fine) = (
        rough(&mut dice, 5.0),
        rough(&mut dice, 1.6),
        rough(&mut dice, 0.6),
    );
    let ground = (0..CELLS * CELLS)
        .map(|c| {
            let (x, z) = middle(c);
            let firmer = (0.35 * firm(x, z) + 0.25 * fine(x, z)).exp();
            let soil = ErodibleSoil {
                cohesion: ErodibleSoil::LUNAR.cohesion * firmer,
                ..ErodibleSoil::LUNAR
            };
            Patch {
                level: THICK + 0.03 * level(x, z),
                soil,
                dug: 0.0,
                fallen: 0.0,
                loose: SHARE * dice.roll(),
                radius: x.hypot(z),
            }
        })
        .collect::<Vec<_>>();
    let mut world = RigidWorld::new()?;
    world.scene.set_gravity(Vec3::NEG_Y * GRAVITY)?;
    world.solver.substeps = 1;
    let start = Vec3::Y * (THICK + START + NOZZLE);
    let body = rigid::body(
        &mut world,
        Transform::from_translation(start),
        MASS,
        INERTIA,
    )?;
    let falling = SpatialVector::new(Vec3::NEG_Y * descent(START), Vec3::ZERO);
    world.scene.set_body_velocity(body, falling)?;
    let mut feet = Vec::new();
    for k in 0..4 {
        let at = start + foot(k) - Vec3::Y * (LEGS - FOOT_HALF);
        let foot = rigid::body(
            &mut world,
            Transform::from_translation(at),
            FOOT_MASS,
            Vec3::splat(0.35),
        )?;
        world.scene.set_body_velocity(foot, falling)?;
        let mut sole = ColliderDesc::new(ColliderGeometry::Cylinder {
            half_height: FOOT_HALF,
            radius: FOOT_RADIUS,
        });
        sole.parent = Some(foot);
        sole.friction = 0.8;
        world.scene.insert_collider(sole)?;
        let leg = rigid::joint(
            &mut world,
            Some(body),
            foot,
            JointType::Prismatic,
            at,
            Vec3::Y,
        )?;
        let motor = JointMotor {
            mode: JointTargetMode::Position,
            stiffness: SPRING,
            damping: DAMPER,
            ..Default::default()
        };
        world.scene.set_joint_motor(leg, JointAxis::LinX, motor)?;
        world
            .scene
            .set_joint_limits(leg, JointAxis::LinX, Some([0.0, STROKE]))?;
        feet.push(foot);
    }
    let ready = ground.iter().map(|p| p.loose).sum();
    Ok(Box::new(Landing {
        world,
        body,
        feet: feet.try_into().map_err(|_| "four feet")?,
        ground,
        gas: GasLayer::new(48, 40, REACH),
        flying: Flying {
            dust: Vec::new(),
            layer: Vec::new(),
        },
        dice,
        time: 0.0,
        thrust: (MASS + 4.0 * FOOT_MASS) * GRAVITY,
        stopped: None,
        slow_from: None,
        blown: 0.0,
        fallen: 0.0,
        gone: 0.0,
        ready,
        burden: 0.0,
        leaving: Vec::new(),
        usual: None,
        stroke: 0.0,
        loads: VecDeque::new(),
        seen: Follow::default(),
        aim: START,
    }))
}

/// Middle of ground square `c`.
fn middle(c: usize) -> (f64, f64) {
    let at = |i: usize| (i as f64 + 0.5) * CELL - HALF;
    (at(c % CELLS), at(c / CELLS))
}

/// Ground square under a place, if it lies on the piece of ground.
fn square(x: f64, z: f64) -> Option<usize> {
    let cell = |v: f64| {
        let i = ((v + HALF) / CELL).floor();
        (i >= 0.0 && i < CELLS as f64).then_some(i as usize)
    };
    Some(cell(z)? * CELLS + cell(x)?)
}

fn layer(depth: f64) -> usize {
    LAYERS
        .iter()
        .rposition(|(top, _)| depth >= *top)
        .unwrap_or(0)
}

/// Mass that the same rule and jet blow away under a lander of 7.5 t coming down from 40 m (kg).
fn crewed_landing() -> f64 {
    let soil = ErodibleSoil::LUNAR;
    let (width, dt) = (0.1, 0.05);
    let mut depth = vec![0.0; 1200];
    let (mut mass, mut height) = (0.0, 40.0);
    while height > 1.0 {
        let jet = Jet {
            exit_radius: 0.8,
            ..jet(7500.0 * GRAVITY, height)
        };
        for (i, depth) in depth.iter_mut().enumerate() {
            let radius = (i as f64 + 0.5) * width;
            let rate = soil.rate(jet.energy_flux(radius, soil.lift), *depth, GRAVITY);
            mass += rate * TAU * radius * width * dt;
            *depth += rate / soil.density(*depth) * dt;
        }
        height -= (height / 12.0).clamp(0.5, 1.0) * dt;
    }
    mass
}

impl Landing {
    fn pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.body)
            .unwrap_or(Transform::IDENTITY)
    }

    fn velocity(&self) -> SpatialVector {
        self.world
            .scene
            .body_velocity(self.body)
            .unwrap_or(SpatialVector::ZERO)
    }

    fn foot_pose(&self, k: usize) -> Transform {
        self.world
            .scene
            .body_pose(self.feet[k])
            .unwrap_or(Transform::IDENTITY)
    }

    fn strokes(&self) -> [f64; 4] {
        let pose = self.pose();
        std::array::from_fn(|k| {
            let at = pose.inverse_transform_point(self.foot_pose(k).position);
            at.y + LEGS - FOOT_HALF
        })
    }

    /// Height of the nozzle exit over the ground as it was.
    fn height(&self) -> f64 {
        self.pose().position.y - NOZZLE - THICK
    }

    /// Set the engine for the next step; at the height of the cut it stops for good and the ground
    /// that it leaves becomes solid.
    fn steer(&mut self) -> Result<()> {
        if self.stopped.is_some() {
            return Ok(());
        }
        if self.height() < CUT + LEGS - NOZZLE {
            self.stopped = Some(self.time);
            self.thrust = 0.0;
            self.world.scene.reset_body_forces(self.body)?;
            let solid = rigid::fixed(&mut self.world, Transform::IDENTITY)?;
            let field = Heightfield {
                nx: CELLS as u32,
                nz: CELLS as u32,
                cell_size: CELL,
                cell_size_z: CELL,
                origin: Vec3::new(0.5 * CELL - HALF, 0.0, 0.5 * CELL - HALF),
                heights: self.ground.iter().map(Patch::height).collect(),
            };
            rigid::collider(
                &mut self.world,
                solid,
                ColliderGeometry::Heightfield(field),
                0.8,
                0.0,
            )?;
            return Ok(());
        }
        let late = -self.velocity().linear.y - descent(self.height());
        let mass = MASS + 4.0 * FOOT_MASS;
        self.thrust = mass * (GRAVITY + 1.5 * late).clamp(0.3 * GRAVITY, 2.0 * GRAVITY);
        self.world.scene.reset_body_forces(self.body)?;
        let up = SpatialVector::new(Vec3::Y * self.thrust, Vec3::ZERO);
        self.world.scene.add_body_wrench(self.body, up)?;
        Ok(())
    }

    /// Loosen the ground under the jet for `dt` and send its grains off.
    fn erode(&mut self, jet: &Jet, dt: f64) {
        let soil = ErodibleSoil::LUNAR;
        let table: Vec<f64> = (0..=(1.5 * HALF / 0.05) as usize)
            .map(|i| jet.energy_flux((i as f64).max(0.01) * 0.05, soil.lift))
            .collect();
        for c in 0..self.ground.len() {
            let patch = &mut self.ground[c];
            let at = patch.radius / 0.05;
            let i = at as usize;
            let energy = table[i] + (table[i + 1] - table[i]) * (at - i as f64);
            let rate = patch.soil.rate(energy, patch.dug, GRAVITY);
            if rate <= 0.0 {
                continue;
            }
            let mass = rate * CELL * CELL * dt;
            patch.dug += rate / patch.soil.density(patch.dug) * dt;
            patch.loose += mass;
            self.blown += mass;
            while self.ground[c].loose >= SHARE {
                self.ground[c].loose -= SHARE;
                self.launch(c);
            }
        }
    }

    /// Put a grain of a random size on ground square `c`.
    fn launch(&mut self, c: usize) {
        let (x, z) = middle(c);
        let mut shift = || CELL * (self.dice.roll() - 0.5);
        let (x, z) = (x + shift(), z + shift());
        let patch = &self.ground[c];
        let size = GRAIN * (SPREAD * self.dice.normal()).clamp(-1.5, 1.2).exp();
        self.flying.layer.push(layer(patch.dug));
        self.flying.dust.push(Dust {
            position: Vec3::new(x, patch.height() - THICK, z),
            velocity: Vec3::ZERO,
            grain: LightGrain {
                diameter: size,
                density: 3100.0,
            },
            mass: SHARE,
            rise: RISE * (0.3 * self.dice.normal()).exp(),
        });
    }

    /// Take out the grains that came down again or left the picture.
    fn sort(&mut self) {
        let mut i = 0;
        while i < self.flying.dust.len() {
            let d = self.flying.dust[i];
            let far = d.position.x.hypot(d.position.z) > REACH;
            let below = square(d.position.x, d.position.z)
                .filter(|c| d.velocity.y < 0.0 && d.position.y + THICK < self.ground[*c].height());
            if far {
                self.gone += d.mass;
                self.leaving.push(d.velocity.length());
            } else if let Some(c) = below {
                self.ground[c].fallen += d.mass;
                self.fallen += d.mass;
            } else {
                i += 1;
                continue;
            }
            self.flying.dust.swap_remove(i);
            self.flying.layer.swap_remove(i);
        }
    }
}

impl Scene for Landing {
    fn step(&mut self, dt: f64) -> Result<()> {
        let shown = dt * self.slowdown();
        let count = (dt / STEP).ceil().max(1.0);
        let h = dt / count;
        for _ in 0..count as usize {
            self.steer()?;
            let jet = jet(self.thrust, self.height().max(0.1));
            if self.thrust > 0.0 {
                self.erode(&jet, h);
            }
            let left = self
                .gas
                .blow(&jet, Vec3::NEG_Y * GRAVITY, &mut self.flying.dust, h);
            if self.thrust > 0.0 {
                self.burden = self.burden.max(1.0 - left / jet.push_through(REACH));
            }
            self.sort();
            self.world.step(h)?;
            self.time += h;
            if self.stopped.is_some() {
                self.stroke = self.strokes().into_iter().fold(self.stroke, f64::max);
                let load = self.feet.map(|f| kit::contact_load(&self.world, f).0.y);
                self.loads.push_back(load.iter().sum());
                if self.loads.len() as f64 * h > 1.0 {
                    self.loads.pop_front();
                }
            }
        }
        if !self.leaving.is_empty() {
            let half = self.leaving.len() / 2;
            self.usual = Some(*self.leaving.select_nth_unstable_by(half, f64::total_cmp).1);
        }
        if self.slow_from.is_none() && self.height() < SLOW_AT {
            self.slow_from = Some(self.time);
        }
        let height = self.height().max(0.0);
        self.aim = self.seen.step(0, Vec3::Y * height, 0.5, shown).y;
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        match self.slow_from {
            Some(from) if self.time < from + SLOW_FOR => SLOW,
            _ => 1.0,
        }
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.ground(|canvas| self.draw_ground(canvas));
        let first = canvas.grains.len();
        for (d, layer) in self.flying.dust.iter().zip(&self.flying.layer) {
            let size = DRAWN * (d.grain.diameter / GRAIN).cbrt();
            let [r, g, b, _] = LAYERS[*layer].1.to_array();
            canvas.grains.push(Grain {
                position: (d.position + Vec3::Y * (THICK + size)).as_vec3().to_array(),
                radius: size as f32,
                color: [r, g, b, 0],
                sides: 10,
            });
        }
        canvas.grain_heroes.push(first..canvas.grains.len());
        canvas.hero(|canvas| self.draw_lander(canvas));
        let mut view = SPEC.view.at(0.0);
        view.distance = 11.5 + 1.1 * self.aim;
        canvas.camera = Some(view);
        let (sin, cos) = view.yaw.sin_cos();
        let left = Vec3::new(-cos, 0.0, sin) * (0.09 * view.distance);
        canvas.focus = Some(left + Vec3::Y * (THICK + 1.6 + 0.55 * self.aim));
        let slow = if self.slowdown() > 1.0 {
            format!("   slow motion x{SLOW:.0}")
        } else {
            String::new()
        };
        canvas.reserve([format!(
            "engine height {:6.1} m   slow motion x{SLOW:.0}",
            START
        )]);
        canvas.text(format!("engine height {:6.1} m{slow}", self.height()));
        canvas.text(format!("dust dug up   {:6.0} kg", self.blown));
        canvas.text(format!("usual speed   {} m/s", reading(self.usual, 6, 0)));
        let pit = self.ground.iter().map(|p| p.dug).fold(0.0, f64::max);
        canvas.text(format!("deepest pit   {:6.1} cm", 100.0 * pit));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world)
                && self.flying.dust.iter().all(|d| d.position.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let flying: f64 = self.flying.dust.iter().map(|d| d.mass).sum();
        let loose = self.ground.iter().map(|p| p.loose).sum::<f64>() - self.ready;
        let found = flying + loose + self.fallen + self.gone;
        let load = self.loads.iter().sum::<f64>() / self.loads.len().max(1) as f64;
        let sag = self.strokes().iter().sum::<f64>() / 4.0;
        let weight = (MASS + 4.0 * FOOT_MASS) * GRAVITY;
        let tilt = (self.pose().rotation * Vec3::Y).y.clamp(-1.0, 1.0).acos();
        let speed = self.velocity().linear.length() + self.velocity().angular.length();
        vec![
            Check::within(
                "blown away by a 7.5 t lander, from the published 11 to 26 t",
                crewed_landing() / 1e3 - 18.5,
                7.5,
                "t",
            ),
            Check::within(
                "dust found again off the dust dug",
                100.0 * (found / self.blown - 1.0),
                1e-6,
                "%",
            ),
            Check::at_most(
                "most of the jet's push that the dust took",
                100.0 * self.burden,
                100.0,
                "%",
            ),
            Check::within(
                "legs at rest off the stroke that carries the body",
                100.0 * (sag / (MASS * GRAVITY / (4.0 * SPRING)) - 1.0),
                1.0,
                "%",
            ),
            Check::at_most(
                "deepest leg stroke",
                1e3 * self.stroke,
                0.9e3 * STROKE,
                "mm",
            ),
            Check::within(
                "load on the feet in the last second off the weight",
                100.0 * (load / weight - 1.0),
                0.5,
                "%",
            ),
            Check::at_most("tilt at rest", tilt.to_degrees(), 2.0, "deg"),
            Check::at_most("speed at the end", 1e3 * speed, 5.0, "mm/s"),
        ]
    }
}

impl Landing {
    /// The piece of ground with a colour for every layer that lies open.
    fn draw_ground(&self, canvas: &mut Canvas) {
        let side = CELLS + 1;
        let mean = |c: usize, of: fn(&Patch) -> f64| {
            let near = |a: usize| [a.saturating_sub(1), a.min(CELLS - 1)];
            let rows =
                near(c / side).map(|b| near(c % side).map(|a| of(&self.ground[b * CELLS + a])));
            0.25 * rows.iter().flatten().sum::<f64>()
        };
        let dug: Vec<f64> = (0..side * side).map(|c| mean(c, |p| p.dug)).collect();
        let points: Vec<Vec3> = (0..side * side)
            .map(|c| {
                let at = |i: usize| i as f64 * CELL - HALF;
                Vec3::new(at(c % side), mean(c, Patch::height), at(c / side))
            })
            .collect();
        let mut cells: [Vec<[usize; 3]>; LAYERS.len()] = Default::default();
        for c in 0..self.ground.len() {
            let a = c / CELLS * side + c % CELLS;
            let b = a + side;
            for t in [[a, b, a + 1], [a + 1, b, b + 1]] {
                let deep = t.iter().map(|i| dug[*i]).sum::<f64>() / 3.0;
                cells[layer(deep)].push(t);
            }
        }
        for (cells, (_, colour)) in cells.iter().zip(LAYERS) {
            if !cells.is_empty() {
                let pale = palette::mix(colour, palette::IVORY, 0.25);
                canvas.surface(&points, cells, pale);
            }
        }
        let inside = Vec3::Y * 0.5 * THICK;
        for i in 0..CELLS {
            for [a, b] in [
                [i, i + 1],
                [CELLS * side + i, CELLS * side + i + 1],
                [i * side, (i + 1) * side],
                [i * side + CELLS, (i + 1) * side + CELLS],
            ] {
                let (a, b) = (points[a], points[b]);
                canvas.quad([a, b, b.with_y(0.0), a.with_y(0.0)], inside, palette::STEEL);
            }
        }
    }

    fn draw_lander(&self, canvas: &mut Canvas) {
        let pose = self.pose();
        let at = |p: Vec3| pose.transform_point(p);
        let up = |y: f64| at(Vec3::Y * y);
        let axis = pose.rotation * Vec3::Y;
        let frame = kit::along(up(-0.35), up(1.0), pose.rotation * Vec3::X);
        let shell = [(0.0, 0.95), (0.06, 1.05), (0.55, 1.05), (0.61, 0.95)]
            .map(|(x, r)| kit::ring(x, r, r));
        kit::loft(canvas, frame, &shell, 2.0, kit::PAINT, palette::VIOLET);
        for k in 0..4 {
            let a = FRAC_PI_2 * k as f64;
            let side = Vec3::new(a.cos(), 0.0, a.sin());
            canvas.ball(at(side * 0.62 + Vec3::Y * 0.52), 0.40, palette::AMBER);
        }
        kit::hub(
            canvas,
            up(0.62),
            axis,
            0.32,
            0.30,
            kit::PAINT,
            palette::IVORY,
        );
        craft::dish(
            canvas,
            up(0.94),
            pose.rotation * Vec3::new(0.35, 1.0, 0.2),
            0.38,
        );
        let bell = kit::along(up(-0.35), up(-NOZZLE), pose.rotation * Vec3::X);
        let rings = [
            (0.0, 0.10),
            (0.18, 0.13),
            (0.45, 0.27),
            (0.75, 0.36),
            (0.95, 0.41),
        ]
        .map(|(x, r)| kit::ring(x, r, r));
        kit::loft(canvas, bell, &rings, 2.0, kit::METAL, palette::GRAPHITE);
        if self.thrust > 0.0 {
            let tail = kit::along(up(-NOZZLE), up(-NOZZLE - 1.0), pose.rotation * Vec3::X);
            let length = 0.9 * self.thrust / (MASS * GRAVITY);
            let flame =
                [(0.0, 0.30), (0.4, 0.22), (1.0, 0.02)].map(|(x, r)| kit::ring(x * length, r, r));
            kit::loft(canvas, tail, &flame, 2.0, kit::PAINT, palette::SKY);
        }
        for (k, stroke) in self.strokes().into_iter().enumerate() {
            let sole = self.foot_pose(k);
            let out = foot(k);
            let knee = |y: f64| at(out + Vec3::Y * y);
            canvas.cylinder(knee(-0.95), knee(0.05), 0.11, palette::CORAL);
            canvas.cylinder(sole.position, knee(-0.9), 0.065, palette::STEEL);
            let coils = 9;
            let foot = sole.position + axis * 0.08;
            let turns: Vec<Vec3> = (0..=12 * coils)
                .map(|i| {
                    let s = f64::from(i) / f64::from(12 * coils);
                    let a = TAU * f64::from(coils) * s;
                    let round = pose.rotation * Vec3::new(a.cos(), 0.0, a.sin());
                    foot.lerp(knee(-0.95), s) + round * 0.12
                })
                .collect();
            let squeezed = palette::mix(palette::LIME, palette::ROSE, stroke / 0.3);
            canvas.polyline(&turns, 0.018, squeezed);
            let swing = out.cross(Vec3::Y).normalize() * 0.45;
            for (y, end) in [(-0.3, -0.8), (0.2, 0.0)] {
                for side in [-1.0, 1.0] {
                    let root = out.normalize() * 0.95 + swing * side + Vec3::Y * y;
                    canvas.capsule(at(root), knee(end), 0.032, palette::IVORY);
                }
            }
            let half = sole.rotation * Vec3::Y * FOOT_HALF;
            canvas.cylinder(
                sole.position - half,
                sole.position + half,
                FOOT_RADIUS,
                palette::TEAL,
            );
        }
    }
}
