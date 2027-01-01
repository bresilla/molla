use crate::harness::field::{FieldSkin, Soil, chance, steepest};
use crate::harness::glide::glide;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::sprung_tractor::{self as tractor, SprungTractor, TRACK};
use crate::render::draw::Camera;
use molla_solvers::soil::{Reshape, SoilForces};
use molla_solvers::suspension::Linkage;
use molla_terrain::soil::BekkerSoil;
use molla_terrain::{Column, Field, Ground, Layer, Slope, Surface, UNIT_MASS};
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "tractor_old_rut",
    about: "A tractor with a sprung front axle drives across soft ridges with one wheel in an old rut.",
    look_for: "the front wheels rise and fall on their own arms and springs: the right one drops into an old rut and climbs out again, then ridges lift the two in turn while the body stays nearly level. The rear wheels are bolted to the body and roll in the ruts of the front ones, which get deeper. The panel shows the travel of both springs, and the same cut before, behind the front and behind the rear wheel.",
    view: View::Fixed(camera([0.0, BED, 0.0], 7.5, 1.0, 0.3)),
    seconds: 24.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const STEP: f64 = 1.0 / 240.0;
/// Height of the soil over the studio floor (m).
const BED: f64 = 0.45;
const SPACING: f64 = 0.05;
const ORIGIN: [f64; 2] = [-4.0, -3.5];
const COLUMNS: [usize; 2] = [880, 141];
const SPEED: f64 = 1.6;
/// Time the tractor stands before the film, to sink in and come to rest (s).
const SETTLE: f64 = 3.0;
/// Film time over which it takes up speed.
const START: [f64; 2] = [0.6, 2.6];
/// Even stretch over which the ruts are averaged.
const EVEN: [f64; 2] = [4.0, 6.4];
/// Stretch of the old rut along x, its depth and half its width.
const OLD: [f64; 2] = [6.5, 21.0];
const OLD_DEPTH: f64 = 0.21;
const OLD_HALF: f64 = 0.36;
/// Share of the old rut that lies beside it; the rest has gone into denser soil.
const OLD_PUSHED: f64 = 0.3;
/// Stretch of the ridges, their height, and their distance along x.
const RIDGES: [f64; 2] = [20.0, 34.0];
const RIDGE: f64 = 0.24;
const APART: f64 = 2.6;
/// Half the width of a cut, and how far behind a wheel's centre it is taken.
const CUT: f64 = 0.8;
const BEHIND: [f64; 2] = [0.8, 1.0];
/// Seconds of spring travel in the panel.
const TRACE: f64 = 6.0;
/// Film time (s), yaw, pitch, distance, and the viewed point ahead of the body's centre, to its
/// right and above the ground.
const SHOTS: [[f64; 7]; 8] = [
    [0.0, 0.95, 0.26, 8.0, 0.4, 0.0, 1.15],
    [2.6, 1.2, 0.15, 5.4, 1.4, 0.2, 0.98],
    [6.0, 1.28, 0.12, 4.8, 1.6, 0.25, 0.95],
    [10.5, 1.2, 0.13, 4.8, 1.6, 0.2, 0.95],
    [14.0, 1.5, 0.12, 5.1, 1.6, 0.0, 0.97],
    [17.2, 1.35, 0.14, 5.3, 1.5, 0.0, 0.97],
    [20.5, 0.74, 0.25, 7.0, 0.3, 0.2, 1.05],
    [23.9, 0.0, 0.38, 8.5, -1.0, 0.3, 0.85],
];
const SOIL: Soil = Soil {
    given: Color32::from_rgb(158, 104, 70),
    loose: Color32::from_rgb(222, 164, 104),
    pressed: Color32::from_rgb(88, 54, 44),
};
const RIGHT: Color32 = palette::CORAL;
const LEFT: Color32 = palette::TEAL;

const LOAM: Slope = Slope {
    angle: PI / 6.0,
    wall: 0.5,
};

struct OldRut {
    world: RigidWorld,
    tractor: SprungTractor,
    soil: SoilForces,
    skin: FieldSkin,
    time: f64,
    given: u64,
    /// Cuts across the right lane for every column along x: before, behind the front wheel and
    /// behind the rear one.
    cuts: [Vec<Vec<f64>>; 3],
    /// Film time and travel of both front wheels.
    trace: Vec<[f64; 3]>,
    rest: [f64; 2],
    /// Soil force on all wheels at rest over the tractor's weight.
    standing: f64,
    range: [[f64; 2]; 2],
    widest: f64,
    /// Largest miss of the spring force from travel times stiffness (N).
    miss: f64,
    lean: f64,
    stopped: f64,
    gap: f64,
    drift: f64,
    /// Sums over the even stretch: pressure force on the right front wheel, speed, count.
    even: [f64; 3],
}

/// Soil that has settled since it was tilled: 37.5 kPa press it 40 mm deep. This depth is
/// assumed; right after tilling it is about 77 mm (Tolon-Becerra et al. 2012).
fn settled() -> BekkerSoil {
    BekkerSoil {
        k_c: 0.0,
        k_phi: 37.5e3 / 0.04_f64.powf(0.8),
        ..BekkerSoil::loam()
    }
}

fn ease(x: f64, ends: [f64; 2]) -> f64 {
    let s = ((x - ends[0]) / (ends[1] - ends[0])).clamp(0.0, 1.0);
    s * s * (3.0 - 2.0 * s)
}

/// Ridges that cross the lane at an angle, so that they meet one wheel half a ridge before the
/// other. No two are equally high.
fn ridges(x: f64, z: f64) -> f64 {
    let s = x / APART + z / (4.0 * TRACK) + 0.05 * (1.9 * z).sin();
    let n = s.floor();
    let high = 0.75 + 0.5 * chance(n as i64, 91);
    let there = ease(x, [RIDGES[0], RIDGES[0] + 1.5]) - ease(x, [RIDGES[1], RIDGES[1] + 1.5]);
    there * high * (PI * (s - n)).sin().powi(4)
}

/// Gentle waves, ridges and the clods of the tiller.
fn surface() -> Surface {
    let spacing = 0.1;
    let size = [441, 72];
    let heights = (0..size[0] * size[1])
        .map(|c| {
            let (i, k) = (c % size[0], c / size[0]);
            let x = ORIGIN[0] + spacing * i as f64;
            let z = ORIGIN[1] + spacing * k as f64;
            let wave = 0.008 * (0.5 * x + 0.9).sin() * (0.8 * z).cos();
            let clod = 0.02 * chance(i as i64, k as i64).powi(2);
            BED + wave + clod + RIDGE * ridges(x, z)
        })
        .collect();
    Surface::Coarse {
        origin: ORIGIN,
        spacing,
        size,
        heights,
    }
}

/// Middle of the old rut at `x`: it comes in from the side, runs in the lane of the right wheels
/// and leaves it on the other side.
fn old_middle(x: f64) -> f64 {
    let come = 0.9 * (1.0 - ease(x, [OLD[0], 9.5]));
    let go = 0.75 * ease(x, [17.5, OLD[1]]);
    TRACK + come - go + 0.04 * (1.3 * x).sin()
}

/// Presses the old rut into the field as a wheel before the film would have: firm at its
/// bottom, with the pushed share as loose soil beside it.
fn press_old_rut(field: &mut Field) -> Result<()> {
    let [nx, nz] = field.size();
    let area = SPACING * SPACING;
    for i in 0..nx {
        let x = ORIGIN[0] + i as f64 * SPACING;
        let ends = ease(x, [OLD[0], OLD[0] + 1.2]) - ease(x, [OLD[1] - 1.2, OLD[1]]);
        if ends <= 0.0 {
            continue;
        }
        let uneven = 1.0 + 0.12 * (2.3 * x).sin() + 0.08 * (5.1 * x + 1.0).sin();
        let middle = old_middle(x);
        let off = |k: usize| ORIGIN[1] + k as f64 * SPACING - middle;
        let sides: Vec<(Column, u32)> = (0..nz)
            .filter(|&k| (OLD_HALF..OLD_HALF + 0.3).contains(&off(k).abs()))
            .filter_map(|k| Some((field.column(i, k)?, 1)))
            .collect();
        for k in (0..nz).filter(|&k| off(k).abs() < OLD_HALF) {
            let Some(c) = field.column(i, k) else {
                continue;
            };
            let round = (1.0 - (off(k) / OLD_HALF).powi(6)).max(0.0);
            let depth = OLD_DEPTH * ends * uneven * round;
            let units = OLD_PUSHED * depth * area * field.density(c) / UNIT_MASS;
            field.press(c, depth)?;
            field.push(c, units as u32, &sides)?;
        }
    }
    while !field.at_rest() {
        field.settle(&LOAM, &[], 64)?;
    }
    Ok(())
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(old_rut(0.6)?))
}

/// The scene with the share `pushed` of every rut going to its sides.
fn old_rut(pushed: f64) -> Result<OldRut> {
    let mut world = RigidWorld::new()?;
    let ground = Ground {
        surface: surface(),
        layers: vec![Layer {
            thickness: 1.0,
            density: 1250.0,
            loose_density: 1000.0,
            kind: 0,
        }],
    };
    let mut field = Field::new(ORIGIN, SPACING, COLUMNS, ground)?;
    let given = field.total();
    let reshape = Reshape {
        pushed,
        slope: Some(LOAM),
        passes: Some(5.6),
    };
    press_old_rut(&mut field)?;
    let mut soil = SoilForces::on(settled(), field)?;
    soil.set_reshape(reshape)?;
    let tractor = tractor::build(&mut world, &mut soil, Vec3::Y * (BED + 0.03))?;
    let mut scene = OldRut {
        world,
        tractor,
        soil,
        skin: FieldSkin::default(),
        time: 0.0,
        given,
        cuts: std::array::from_fn(|_| vec![Vec::new(); COLUMNS[0]]),
        trace: Vec::new(),
        rest: [0.0; 2],
        standing: 0.0,
        range: [[0.0; 2]; 2],
        widest: 0.0,
        miss: 0.0,
        lean: 0.0,
        stopped: 0.0,
        gap: 0.0,
        drift: 0.0,
        even: [0.0; 3],
    };
    for i in 0..COLUMNS[0] {
        scene.cuts[0][i] = scene.cut(i);
    }
    for _ in 0..(SETTLE / STEP) as usize {
        scene
            .tractor
            .step(&mut scene.world, &mut scene.soil, STEP)?;
    }
    scene.rest = scene.travels()?;
    let held: f64 = (0..4).map(|n| scene.force(n)).sum();
    scene.standing = held / tractor::weight(&scene.world)?;
    Ok(scene)
}

/// Values of [`SHOTS`] at a film time; the distance changes by its share per second.
fn shot(t: f64) -> [f64; 7] {
    let rows = SHOTS.map(|mut row| {
        row[3] = row[3].ln();
        row
    });
    let mut out = glide(&rows, t);
    out[3] = out[3].exp();
    out
}

impl OldRut {
    fn force(&self, wheel: usize) -> f64 {
        let sample = self.soil.sample(self.tractor.treads[wheel]);
        sample.map_or(0.0, |s| s.force.y)
    }

    fn travels(&self) -> Result<[f64; 2]> {
        let [right, left] = &self.tractor.front;
        Ok([
            right.reading(&self.world)?.travel,
            left.reading(&self.world)?.travel,
        ])
    }

    /// Heights across the right lane at column `i` along x, from the ground as it was given.
    fn cut(&self, i: usize) -> Vec<f64> {
        let field = self.soil.field();
        let middle = ((TRACK - ORIGIN[1]) / SPACING).round() as usize;
        let half = (CUT / SPACING).round() as usize;
        (middle - half..=middle + half)
            .filter_map(|k| field.column(i, k))
            .map(|c| field.surface(c) - field.given(c))
            .collect()
    }

    /// Column that lies behind the right wheel of an axle.
    fn behind(&self, axle: usize) -> Option<usize> {
        let hub = self.world.scene.body_pose(self.tractor.wheels[2 * axle]);
        let x = hub.ok()?.position.x - BEHIND[axle];
        let i = ((x - ORIGIN[0]) / SPACING).floor();
        (i >= 0.0 && i < COLUMNS[0] as f64).then_some(i as usize)
    }

    fn drive(&mut self) -> Result<()> {
        let pose = self.tractor.pose(&self.world);
        let twist = self.tractor.velocity(&self.world);
        let heading = pose.rotation * Vec3::X;
        let yaw = (-heading.z).atan2(heading.x);
        let wanted = SPEED * ease(self.time, START);
        let torque = if self.time < START[0] {
            0.0
        } else {
            9000.0 * wanted / SPEED + 14_000.0 * (wanted - twist.linear.x)
        };
        self.tractor.torque = torque.clamp(-8000.0, 20_000.0);
        let steer = 0.7 * pose.position.z - 1.5 * yaw - 0.25 * twist.angular.y;
        self.tractor
            .steer(&mut self.world, steer.clamp(-0.35, 0.35))
    }

    /// Takes in the last step, before which the wheels had the travel `before`.
    fn measure(&mut self, before: [f64; 2]) -> Result<()> {
        let travels = self.travels()?;
        // The spring force is the mean of a step, and so is the length of the spring here. The
        // geometry of the arms gives it from the travel.
        let bones = self.tractor.bones;
        for ((corner, a), b) in self.tractor.front.iter().zip(before).zip(travels) {
            let length = bones.at(0.5 * (a + b))?.spring_length;
            let force = bones.coil.rate * (bones.coil.free_length - length);
            let given = corner.reading(&self.world)?.spring_force;
            self.miss = self.miss.max((given - force).abs());
        }
        for (range, travel) in self.range.iter_mut().zip(travels) {
            *range = [range[0].min(travel), range[1].max(travel)];
        }
        self.widest = self.widest.max((travels[0] - travels[1]).abs());
        let mut stopped = false;
        for corner in &self.tractor.front {
            let r = corner.reading(&self.world)?;
            stopped |= r.stop_force != 0.0;
            self.gap = self.gap.max(r.gap);
        }
        if stopped {
            self.stopped += STEP;
        }
        let pose = self.tractor.pose(&self.world);
        self.drift = self.drift.max(pose.position.z.abs());
        let right = pose.rotation * Vec3::Z;
        self.lean = self.lean.max(right.y.abs().asin().to_degrees());
        for axle in 0..2 {
            if let Some(i) = self.behind(axle)
                && self.cuts[axle + 1][i].is_empty()
            {
                self.cuts[axle + 1][i] = self.cut(i);
            }
        }
        let x = pose.position.x + tractor::FRONT[0];
        if (EVEN[0]..EVEN[1]).contains(&x) {
            let sample = self.soil.sample(self.tractor.treads[0]).unwrap_or_default();
            let speed = self.tractor.velocity(&self.world).linear.x;
            for (sum, v) in self
                .even
                .iter_mut()
                .zip([sample.force.y - sample.shear.y, speed, 1.0])
            {
                *sum += v;
            }
        }
        Ok(())
    }

    /// Mean depth of the right rut over the even stretch, before the old rut begins.
    fn even_rut(&self, cuts: &[Vec<f64>]) -> f64 {
        let column = |x: f64| ((x - ORIGIN[0]) / SPACING) as usize;
        let middle = (CUT / SPACING).round() as usize;
        let depths: Vec<f64> = cuts[column(EVEN[0])..column(EVEN[1] - 0.6)]
            .iter()
            .filter_map(|cut| cut.get(middle - 1..=middle + 1))
            .map(|cut| -cut.iter().sum::<f64>() / 3.0)
            .collect();
        depths.iter().sum::<f64>() / depths.len() as f64
    }

    fn camera(&self) -> Camera {
        let [_, yaw, pitch, distance, ahead, right, high] = shot(self.time);
        let at = self.tractor.pose(&self.world).position;
        Camera {
            yaw,
            pitch,
            distance,
            target: Vec3::new(at.x + ahead, BED + high, right),
        }
    }

    fn draw_tray(&self, canvas: &mut Canvas) {
        let far = COLUMNS.map(|n| (n - 1) as f64 * SPACING);
        let middle = [0, 1].map(|a| ORIGIN[a] + 0.5 * far[a]);
        for side in [-1.0, 1.0] {
            let z = middle[1] + side * (0.5 * far[1] + 0.05);
            canvas.cuboid(
                Transform::from_translation(Vec3::new(middle[0], 0.5 * BED, z)),
                Vec3::new(0.5 * far[0] + 0.1, 0.5 * BED + 0.03, 0.05),
                palette::STEEL,
            );
            let x = middle[0] + side * (0.5 * far[0] + 0.05);
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.5 * BED, middle[1])),
                Vec3::new(0.05, 0.5 * BED + 0.03, 0.5 * far[1]),
                palette::STEEL,
            );
        }
    }

    fn panel(&self) -> Panel {
        let mut sheet = Sheet::default().with_letters(24.0);
        let area = Area(120, 100, 760, 270);
        let axes = Axes {
            x: (-TRACE, 0.0),
            y: (-150.0, 150.0),
            x_ticks: &[-6.0, -4.0, -2.0, 0.0],
            y_ticks: &[-100.0, 0.0, 100.0],
        };
        let map = sheet.axes(area, &axes);
        sheet.text(120, 30, "Front springs: wheel up, mm", palette::GRAPHITE);
        for (n, colour) in [RIGHT, LEFT].into_iter().enumerate() {
            let points = self
                .trace
                .iter()
                .filter(|p| p[0] > self.time - TRACE)
                .map(|p| (p[0] - self.time, 1e3 * p[n + 1]));
            sheet.curve(area, &map, points, 4.0, colour);
        }
        sheet.text(130, 415, "right wheel", RIGHT);
        sheet.text(400, 415, "left wheel", LEFT);
        sheet.text(740, 415, "seconds", palette::GRAPHITE);

        let area = Area(120, 535, 760, 270);
        let axes = Axes {
            x: (-CUT, CUT),
            y: (-250.0, 150.0),
            x_ticks: &[-0.5, 0.0, 0.5],
            y_ticks: &[-200.0, -100.0, 0.0, 100.0],
        };
        let map = sheet.axes(area, &axes);
        sheet.text(
            120,
            470,
            "Right lane, mm above the first ground",
            palette::GRAPHITE,
        );
        let place = self.behind(1);
        let names = ["before", "front wheel", "rear wheel"];
        let colours = [palette::STEEL, palette::AMBER, palette::VIOLET];
        for (n, (cuts, colour)) in self.cuts.iter().zip(colours).enumerate() {
            let cut = place.map_or(&[][..], |i| &cuts[i]);
            let points = cut
                .iter()
                .enumerate()
                .map(|(j, y)| (-CUT + j as f64 * SPACING, 1e3 * y));
            sheet.curve(area, &map, points, 4.0, colour);
            let deep = 0.0 - 1e3 * cut.iter().copied().fold(-0.0, f64::min);
            let x = [130, 385, 650][n];
            sheet.text(x, 850, names[n], colour);
            sheet.text(x, 890, format!("{deep:3.0} mm deep"), colour);
        }
        sheet.into_panel("Springs and soil")
    }
}

impl Scene for OldRut {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP).round().max(1.0);
        let h = dt / steps;
        for _ in 0..steps as usize {
            self.drive()?;
            let before = self.travels()?;
            self.tractor.step(&mut self.world, &mut self.soil, h)?;
            self.time += h;
            self.measure(before)?;
        }
        let [right, left] = self.travels()?;
        self.trace.push([self.time, right, left]);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let view = self.camera();
        canvas.camera = Some(view);
        let field = self.soil.field();
        canvas.ground(|canvas| {
            self.skin.draw(field, canvas, view.target, SOIL);
            self.draw_tray(canvas);
        });
        canvas.hero(|canvas| self.tractor.draw(&self.world, canvas, palette::SKY));
        canvas.side = Some(0.38);
        canvas.panel_with(|| self.panel());
        let speed = self.tractor.velocity(&self.world).linear.x.max(0.0);
        canvas.text(format!("{speed:4.2} m/s   real time"));
        let load = [0, 1, 2, 3].map(|n| 1e-3 * self.force(n));
        canvas.text(format!(
            "front wheels {:4.1} and {:4.1} kN",
            load[0], load[1]
        ));
        canvas.text(format!(
            "rear wheels  {:4.1} and {:4.1} kN",
            load[2], load[3]
        ));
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
        let mm = |v: f64| 1e3 * v;
        let lost = self.given.abs_diff(self.soil.field().total()) as f64;
        let [front, rear] = [1, 2].map(|n| self.even_rut(&self.cuts[n]));
        let coil = self.tractor.bones.coil;
        let rest_length = self
            .tractor
            .bones
            .at(0.0)
            .map_or(f64::NAN, |s| s.spring_length);
        let rest_force = coil.rate * (coil.free_length - rest_length);
        let (field, at) = (self.soil.field(), self.tractor.pose(&self.world).position);
        let span = |r: [f64; 2]| mm(r[1] - r[0]);
        let rest = self.rest[0].abs().max(self.rest[1].abs());
        vec![
            Check::at_most("units of soil lost", lost, 0.0, ""),
            Check::at_most(
                "four wheel loads at rest off the weight",
                100.0 * (self.standing - 1.0).abs(),
                0.5,
                "%",
            ),
            Check::at_most("spring travel at rest", mm(rest), 6.0, "mm"),
            Check::at_most(
                "spring force off travel times stiffness",
                100.0 * self.miss / rest_force,
                1.0,
                "% of rest",
            ),
            Check::at_most("steepest loose soil", steepest(field, at), 30.5, "degrees"),
            Check::at_least("rut behind the rear / front wheel", rear / front, 1.02, ""),
            Check::at_least("travel of the right wheel", span(self.range[0]), 60.0, "mm"),
            Check::at_least("travel of the left wheel", span(self.range[1]), 60.0, "mm"),
            Check::at_least("one wheel over the other", mm(self.widest), 60.0, "mm"),
            Check::at_most("time on a hard stop", self.stopped, 0.0, "s"),
            Check::at_most("closing gap of the linkages", mm(self.gap), 0.05, "mm"),
            Check::at_most("lean of the body", self.lean, 12.0, "degrees"),
            Check::at_most("way off the lane", self.drift, 0.25, "m"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::run::rehearse;

    /// Sinkage at which a rigid wheel that rolls on fresh soil at `speed` carries `load`:
    /// pressure and its damping under the front half of the contact, by midpoint quadrature.
    fn rolling_rut(soil: &BekkerSoil, size: [f64; 2], load: f64, speed: f64) -> f64 {
        const PARTS: usize = 2000;
        let [radius, width] = size;
        let carried = |z: f64| {
            let dx = (2.0 * radius * z - z * z).sqrt() / PARTS as f64;
            let sum: f64 = (0..PARTS)
                .map(|n| {
                    let x = (n as f64 + 0.5) * dx;
                    let y = (radius * radius - x * x).sqrt();
                    soil.pressure(z - radius + y, width) + soil.damping * speed * x / y
                })
                .sum();
            width * dx * sum
        };
        let (mut low, mut high) = (0.0, 0.5 * radius);
        for _ in 0..50 {
            let middle = 0.5 * (low + high);
            if carried(middle) < load {
                low = middle;
            } else {
                high = middle;
            }
        }
        low
    }

    /// With nothing pushed aside the front wheel leaves the rut worked out by hand. With pushing
    /// it rolls over the soil that it shoves ahead, and the rut gets shallower.
    #[test]
    fn a_front_wheel_sinks_as_worked_out_by_hand() {
        let mut ruts = [0.0; 2];
        for (rut, pushed) in ruts.iter_mut().zip([0.0, 0.6]) {
            let mut scene = old_rut(pushed).unwrap();
            while scene.tractor.pose(&scene.world).position.x < EVEN[1] {
                scene.step(1.0 / 30.0).unwrap();
            }
            let [load, speed] = [0, 1].map(|n| scene.even[n] / scene.even[2]);
            *rut = scene.even_rut(&scene.cuts[1]);
            // Nine columns lie under the tread.
            let size = [tractor::FRONT_RADIUS, 9.0 * SPACING];
            let hand = rolling_rut(&scene.soil.soil, size, load, speed);
            println!(
                "pushed {pushed}: {load:.0} N, {speed:.3} m/s, rut {rut:.4}, by hand {hand:.4}"
            );
            assert!(pushed > 0.0 || (*rut / hand - 1.0).abs() < 0.1);
        }
        assert!(ruts[1] < ruts[0]);
    }

    #[test]
    fn the_camera_glides() {
        let mut scene = old_rut(0.6).unwrap();
        let path = rehearse(&SPEC, &mut scene, |_, _, _, _| {});
        println!("{}", path.report());
        assert!(!path.report().contains("WARNING"), "{}", path.report());
    }
}
