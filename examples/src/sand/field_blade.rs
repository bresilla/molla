use std::collections::HashMap;

use crate::harness::field::chance;
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand};
use crate::harness::sheet::{Area, Axes, Sheet};
use molla_granular::ground::{Disturber, Worked, WorkedConfig};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId, Particle,
};
use molla_terrain::{Column, Field, Ground, Layer, Surface};

pub const SPEC: Spec = Spec {
    name: "field_blade",
    about: "A blade goes through a field of soil columns. Only the soil around it is made of grains.",
    look_for: "the square tops are soil columns at rest. Ahead of the blade blocks of columns turn into red grains, behind it the settled grains turn back into columns that keep the furrow and its banks. Halfway the blade stops and the same moment is drawn as plain soil, so that one can look for the border.",
    view: View::Orbit {
        start: camera([START, TOP, 0.0], 3.0, 2.45, 0.75),
        rate: 0.0,
    },
    seconds: 9.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const CELL: f32 = 0.025;
const SPACING: f32 = 0.0125;
const WIDE: f64 = 0.05;
const COLUMNS: [usize; 2] = [84, 40];
/// Height of the soil's surface and of the floor of the grains (m).
const TOP: f64 = 0.28;
const FLOOR: f64 = 0.08;
const DEPTH: f64 = 0.08;
/// Five cells thick: grains go through thinner ones.
const BLADE: Vec3 = Vec3::new(0.0625, 0.15, 0.2);
/// Turn of the blade, so that it casts the soil to one side.
const TURN: f64 = 0.4;
const START: f64 = 0.62;
const SPEED: f64 = 0.4;
/// Time over which the blade goes down (s).
const DOWN: f64 = 0.5;
/// Time at which the film holds still (s), how long it does, and when in that time everything turns
/// from columns and red grains to soil, from one end of the field to the other.
const HOLD: f64 = 3.5;
const HELD: f64 = 2.0;
const SWEEP: [f64; 2] = [0.2, 1.7];
/// How much slower the clock runs while the film holds still.
const SLOW: f64 = 1e4;
const COLUMN: Color32 = Color32::from_rgb(214, 166, 112);
/// Shades of the soil's grains.
const SOIL: [Color32; 4] = [
    Color32::from_rgb(150, 98, 66),
    Color32::from_rgb(134, 86, 58),
    Color32::from_rgb(166, 112, 76),
    Color32::from_rgb(118, 76, 54),
];
const LIVE: Color32 = Color32::from_rgb(226, 74, 58);

/// Shade of a grain by two numbers of its own.
fn shade(a: u32, b: u32) -> u32 {
    (4.0 * chance(i64::from(a), i64::from(b))) as u32 % 4
}

/// Counts grains that go through a blade from its front to its back.
#[derive(Default)]
pub(super) struct Through {
    /// Whether a grain within the outline of the blade was last before it.
    before: HashMap<u32, bool>,
    pub count: usize,
}

impl Through {
    /// The grid rounds the edges off by a cell, so grains that near to one do not count.
    pub fn look(&mut self, blade: &Collider, half: Vec3, cell: f64, grains: &[Particle]) {
        let double = |v: [f32; 3]| Vec3::from_array(v.map(f64::from));
        let [x, y, z, w] = blade.rotation.map(f64::from);
        let back = Quat::from_xyzw(x, y, z, w).inverse();
        for g in grains {
            let at = back * (double(g.position) - double(blade.position));
            if at.y < cell - half.y || at.y > half.y || at.z.abs() > half.z - cell {
                self.before.remove(&g.id);
            } else if at.x.abs() > half.x {
                let was = self.before.insert(g.id, at.x > 0.0);
                self.count += usize::from(was == Some(true) && at.x < 0.0);
            }
        }
    }
}

/// The field, its grains and the blade in it.
struct Bed {
    sand: Sand,
    field: Field,
    worked: Worked,
    total: u64,
    /// Most units that columns and grains together were off at any step.
    off: u64,
    /// Way of the blade (m) and push on it against its way (N) after every step.
    push: Vec<(f64, f64)>,
    through: Through,
}

struct FieldBlade {
    bed: Bed,
    /// The same field as grains everywhere, to compare with.
    all: Bed,
    time: f64,
    /// How long the film has held still (s).
    held: f64,
}

fn length(axis: usize) -> f64 {
    COLUMNS[axis] as f64 * WIDE
}

/// Centre and velocity of the blade.
fn drive(t: f64) -> (Vec3, Vec3) {
    let down = (t / DOWN).min(1.0);
    let high = TOP + BLADE.y + 0.03 - (DEPTH + 0.03) * down;
    let fall = if t < DOWN { (DEPTH + 0.03) / DOWN } else { 0.0 };
    (
        Vec3::new(START + SPEED * t, high, 0.0),
        Vec3::new(SPEED, -fall, 0.0),
    )
}

fn turned() -> Quat {
    Quat::from_rotation_y(TURN)
}

fn blade(t: f64) -> Collider {
    let (centre, v) = drive(t);
    let float = |v: Vec3| v.to_array().map(|x| x as f32);
    let shape = ColliderShape::Box {
        half_extents: float(BLADE),
    };
    Collider::new(shape, float(centre))
        .with_rotation(turned().to_array().map(|x| x as f32))
        .with_velocity(float(v), [0.0; 3])
        .with_friction(0.4)
}

/// A field with a raked surface, uneven by a few millimetres.
pub(super) fn raked(size: [usize; 2], top: f64, wide: f64) -> Result<Field> {
    let layer = Layer {
        thickness: top,
        density: 1600.0,
        loose_density: 1450.0,
        kind: 0,
    };
    let wave = |x: f64, z: f64| {
        0.004 * (7.0 * x + 2.0 * (3.0 * z).sin()).sin() + 0.003 * (11.0 * z - 4.0 * x).cos()
    };
    let every = (0..size[0] * size[1]).map(|n| {
        let (i, k) = (n % size[0], n / size[0]);
        let rough = 0.003 * (chance(i as i64, k as i64) - 0.5);
        top + wave(i as f64 * wide, k as f64 * wide) + rough
    });
    let ground = Ground {
        surface: Surface::Every(every.collect()),
        layers: vec![layer],
    };
    let origin = [0.5 * wide, 0.5 * wide * (1.0 - size[1] as f64)];
    Ok(Field::new(origin, wide, size, ground)?)
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(FieldBlade {
        bed: Bed::new(None)?,
        all: Bed::new(Some(10.0))?,
        time: 0.0,
        held: 0.0,
    }))
}

fn tools(t: f64) -> Result<[Disturber; 1]> {
    let blade = blade(t);
    let (min, max) = blade.bounds(&[]).ok_or("a blade without an end")?;
    Ok([Disturber {
        min: min.to_array(),
        max: max.to_array(),
        velocity: blade.linear_velocity,
        load: 0.0,
        load_rate: 0.0,
    }])
}

impl Bed {
    /// Soil is grains within `margin` metres of the blade.
    fn new(margin: Option<f32>) -> Result<Self> {
        let half = 0.5 * length(1) as f32;
        let mut cfg = GranularConfig::new([0.0, 0.0, -half], [length(0) as f32, 0.8, half])
            .with_grain_spacing(SPACING);
        cfg.cell_size = CELL;
        cfg.max_particles = if margin.is_some() { 1 << 20 } else { 1 << 19 };
        let material = GranularMaterial::dry_sand();
        let mut config = WorkedConfig::new(CELL, SPACING, FLOOR);
        config.block = 4;
        config.walls = [true; 2];
        config.seed = 7;
        config.margin = margin.unwrap_or(config.margin);
        let field = raked(COLUMNS, TOP, WIDE)?;
        let worked = Worked::new(&field, config, &material)?;
        Ok(Self {
            sand: Sand::new(cfg, material)?,
            total: worked.total(&field),
            worked,
            field,
            off: 0,
            push: Vec::new(),
            through: Through::default(),
        })
    }

    fn book(&mut self) {
        self.off = self
            .off
            .max(self.worked.total(&self.field).abs_diff(self.total));
    }

    fn step(&mut self, t: f64, dt: f64) -> Result<()> {
        let near = tools(t)?;
        self.worked
            .wake(&mut self.field, &mut self.sand.world, &near)?;
        self.book();
        self.sand.world.set_colliders(&[blade(t)])?;
        self.sand.world.step(dt as f32)?;
        let push = -f64::from(self.sand.world.read_wrenches()?[0].force[0]);
        self.push.push((SPEED * (t + dt), push));
        let near = tools(t + dt)?;
        self.worked
            .rest(&mut self.field, &mut self.sand.world, &near, dt as f32)?;
        self.book();
        self.sand.read_after(dt)?;
        let cell = f64::from(CELL);
        self.through
            .look(&blade(t + dt), BLADE, cell, &self.sand.grains);
        Ok(())
    }

    /// Mean push over the way of the blade in `way`.
    fn mean_push(&self, way: std::ops::Range<f64>) -> f64 {
        let used = self.push.iter().filter(|p| way.contains(&p.0));
        let (sum, n) = used.fold((0.0, 0), |(s, n), p| (s + p.1, n + 1));
        sum / f64::from(n)
    }
}

fn all(field: &Field) -> impl Iterator<Item = Column> + use<> {
    (0..(field.size()[0] * field.size()[1]) as u32).map(Column)
}

fn is_awake(field: &Field, worked: &Worked, c: Column) -> bool {
    let [x, z] = field.position(c);
    worked.is_awake(x, z)
}

/// Tops of the columns at rest, and their sides where the next one is lower.
pub(super) fn draw_columns(canvas: &mut Canvas, field: &Field, worked: &Worked, from: f64) {
    let half = 0.5 * field.spacing();
    for c in all(field) {
        let [x, z] = field.position(c);
        if x < from || worked.is_awake(x, z) {
            continue;
        }
        let [i, k] = field.steps(c);
        let y = field.surface(c);
        // Soil that was pressed looks darker.
        let pressed = (field.footing(c).plastic / 0.08).clamp(0.0, 1.0);
        let shade = 0.05 + 0.13 * chance(i as i64 + 31, k as i64) + 0.2 * pressed;
        let colour = palette::mix(COLUMN, palette::GRAPHITE, shade);
        let p = |dx: f64, dz: f64, y: f64| Vec3::new(x + dx * half, y, z + dz * half);
        let inside = p(0.0, 0.0, y - 0.1);
        let top = [(-0.96, -0.96), (0.96, -0.96), (0.96, 0.96), (-0.96, 0.96)];
        canvas.quad(top.map(|(a, b)| p(a, b, y)), inside, colour);
        let gap = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        let dark = palette::mix(colour, palette::GRAPHITE, 0.55);
        canvas.quad(gap.map(|(a, b)| p(a, b, y - 0.012)), inside, dark);
        let side = palette::mix(colour, palette::GRAPHITE, 0.25);
        for (di, dk) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
            let next = (i as i64 + di, k as i64 + dk);
            let next = (next.0 >= 0 && next.1 >= 0)
                .then(|| field.column(next.0 as usize, next.1 as usize))
                .flatten();
            let low = match next {
                Some(n) if !is_awake(field, worked, n) => field.surface(n).min(y) - 0.004,
                _ => y - 0.06,
            };
            let (a, b) = (0.96 * di as f64, 0.96 * dk as f64);
            let (u, v) = (0.96 * dk as f64, 0.96 * di as f64);
            let wall = [
                p(a - u, b - v, y),
                p(a + u, b + v, y),
                p(a + u, b + v, low),
                p(a - u, b - v, low),
            ];
            canvas.quad(wall, inside, side);
        }
    }
}

/// Grains that the columns at rest up to `to` would wake with, near their surface.
fn resting(field: &Field, worked: &Worked, to: f64) -> Vec<Particle> {
    let material = GranularMaterial::dry_sand();
    all(field)
        .filter(|c| field.position(*c)[0] < to && !is_awake(field, worked, *c))
        .flat_map(|c| {
            let grains = worked.resting_grains(field, c, 3.0 * CELL, &material);
            let numbered = grains.into_iter().enumerate();
            numbered.map(move |(n, g)| Particle {
                position: g.position.to_array(),
                velocity: [0.0; 3],
                material: MaterialId(0),
                tag: shade(c.0, n as u32),
                id: u32::MAX - 4096 * c.0 - n as u32,
                variation: 0,
            })
        })
        .collect()
}

impl FieldBlade {
    fn holds(&self) -> bool {
        self.time >= HOLD && self.held < HELD
    }

    /// Place along the field up to which everything is drawn as sand.
    fn front(&self) -> f64 {
        length(0) * (self.held - SWEEP[0]) / (SWEEP[1] - SWEEP[0])
    }

    fn panel(&self) -> Panel {
        let mut sheet = Sheet::default().with_letters(24.0);
        let area = Area(110, 130, 760, 560);
        let axes = Axes {
            x: (0.0, 2.8),
            y: (0.0, 800.0),
            x_ticks: &[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
            y_ticks: &[0.0, 200.0, 400.0, 600.0, 800.0],
        };
        let map = sheet.axes(area, &axes);
        sheet.text(110, 40, "Push against its way, N", palette::GRAPHITE);
        sheet.text(400, 735, "way of the blade, m", palette::GRAPHITE);
        let curves = [
            (&self.all, "grains everywhere", palette::STEEL),
            (&self.bed, "grains near the blade", palette::CORAL),
        ];
        for (n, (bed, name, colour)) in curves.into_iter().enumerate() {
            let points = bed.push.windows(3).map(|w| {
                let mean = w.iter().map(|p| p.1).sum::<f64>() / 3.0;
                (w[1].0, mean)
            });
            sheet.curve(area, &map, points, 4.0, colour);
            sheet.text(130, 790 + 42 * n, name, colour);
            let words = format!("{:7} grains", bed.sand.grains.len());
            sheet.text(560, 790 + 42 * n, words, colour);
        }
        sheet.into_panel("Push on the blade")
    }

    fn height(&self, x: std::ops::Range<f64>, z: std::ops::Range<f64>) -> f64 {
        let field = &self.bed.field;
        let (mut sum, mut n) = (0.0, 0);
        for c in all(field) {
            let at = field.position(c);
            if x.contains(&at[0]) && z.contains(&at[1]) && !is_awake(field, &self.bed.worked, c) {
                sum += field.surface(c) - field.given(c);
                n += 1;
            }
        }
        sum / f64::from(n)
    }
}

impl Scene for FieldBlade {
    fn slowdown(&self) -> f64 {
        if self.holds() { SLOW } else { 1.0 }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        if self.holds() {
            self.held += SLOW * dt;
            return Ok(());
        }
        self.bed.step(self.time, dt)?;
        self.all.step(self.time, dt)?;
        self.time += dt;
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (centre, _) = drive(self.time);
        canvas.focus = Some(Vec3::new(centre.x - 0.2, TOP, 0.0));
        canvas.side = Some(0.38);
        canvas.cuboid(Transform::new(centre, turned()), BLADE, palette::SKY);
        let half = 0.5 * length(1);
        let beam = TOP + 0.36;
        let middle = 0.5 * (centre.y + beam);
        canvas.cuboid(
            Transform::from_translation(Vec3::new(centre.x, middle, 0.0)),
            Vec3::new(0.03, beam - middle + 0.02, 0.03),
            palette::AMBER,
        );
        // The arm comes from the far side, so that nothing stands before the furrow.
        let far = half + 0.06;
        canvas.cuboid(
            Transform::from_translation(Vec3::new(centre.x, beam, 0.5 * far - 0.015)),
            Vec3::new(0.035, 0.03, 0.5 * far + 0.015),
            palette::AMBER,
        );
        canvas.cuboid(
            Transform::from_translation(Vec3::new(centre.x, 0.5 * (beam + TOP) + 0.01, far)),
            Vec3::new(0.05, 0.5 * (beam - TOP), 0.025),
            palette::AMBER,
        );
        let wall = palette::mix(palette::STEEL, palette::IVORY, 0.4);
        for side in [-1.0, 1.0] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(
                    0.5 * length(0),
                    0.5 * TOP,
                    side * (half + 0.05),
                )),
                Vec3::new(0.5 * length(0) + 0.1, 0.5 * TOP + 0.01, 0.05),
                wall,
            );
            let x = 0.5 * length(0) + side * (0.5 * length(0) + 0.05);
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.5 * TOP, 0.0)),
                Vec3::new(0.05, 0.5 * TOP + 0.01, half),
                wall,
            );
        }
        let front = self.front();
        draw_columns(canvas, &self.bed.field, &self.bed.worked, front);
        let view = GrainView {
            colors: &[SOIL[0], SOIL[1], SOIL[2], SOIL[3], LIVE],
            hidden: &[[0, 0], [0, 1], [1, 0], [2, 0], [2, 1]],
            ..Default::default()
        };
        let mut all = resting(&self.bed.field, &self.bed.worked, front);
        all.extend(self.bed.sand.grains.iter().map(|g| Particle {
            tag: if f64::from(g.position[0]) < front {
                shade(g.id, 0)
            } else {
                4
            },
            ..*g
        }));
        self.bed.sand.draw_as(&all, canvas, view);
        canvas.panel_with(|| self.panel());
        let all = COLUMNS[0] * COLUMNS[1];
        let awake = self.bed.worked.awake().count() * 16;
        canvas.text(format!(
            "columns at rest {:5.1} %",
            100.0 * (1.0 - awake as f64 / all as f64)
        ));
        canvas.text(format!("moving grains  {:6}", self.bed.sand.grains.len()));
        canvas.text(format!("soil lost      {:6} units", self.bed.off));
        canvas.text(format!(
            "push on blade  {:6.0} N",
            self.bed.push.last().map_or(0.0, |p| p.1).round() + 0.0
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.bed.sand.finite(),
            energy: None,
            clearance: self.bed.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let counts = self.bed.worked.counts();
        let lane = self.height(1.2..2.2, -0.1..0.1);
        vec![
            Check::at_most("soil off at any step", self.bed.off as f64, 0.0, "units"),
            Check::at_least("blocks that became grains", counts.woken as f64, 40.0, ""),
            Check::at_least(
                "blocks that became columns again",
                counts.packed as f64,
                20.0,
                "",
            ),
            Check::at_most("blocks beyond the box", counts.outside as f64, 0.0, ""),
            Check::at_most(
                "push against grains everywhere, off by",
                100.0 * (self.bed.mean_push(0.6..2.6) / self.all.mean_push(0.6..2.6) - 1.0).abs(),
                3.0,
                "%",
            ),
            Check::at_most(
                "grains through the blade",
                (self.bed.through.count + self.all.through.count) as f64,
                0.0,
                "",
            ),
            Check::at_least("furrow kept by the columns", -1e3 * lane, 20.0, "mm"),
        ]
    }
}
