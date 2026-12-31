use crate::harness::prelude::*;
use crate::harness::sand::{DAMP, DRY, GrainView, Sand, draw_tray};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId, Particle, SdfGrid,
};

pub const SPEC: Spec = Spec {
    name: "sand_stamp",
    about: "A waffle stamp presses into dry and damp sand and lifts away, cut open to show the pits.",
    look_for: "both beds take the pit imprint, cut through the pit centres by the mirror faces; after the lift the dry pit walls stand near 36 deg and the damp walls far steeper. The dry walls stand above the 31 deg heap because a wall about three times as long as its depth arches between the pit corners: a 1 mm punch shows mid-side walls fall from 37 to 31 deg as the wall grows from 1.5 to 4.7 times its depth, and to 27 deg for an endless trench.",
    view: View::Orbit {
        start: camera([0.0, 0.02, 0.05], 0.31, 3.17, 0.85),
        rate: 0.03,
    },
    seconds: 5.3,
    limits: Limits {
        budget: 1200.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const CELL: f32 = 0.002;
/// Bed reach from a stamp centre on its mirror face, along x to the divider and along z (m).
const SIDE: f32 = 0.1;
const GAP: f32 = 0.004;
const XMAX: f32 = SIDE + GAP;
const BED: f32 = 0.05;
const BANDS: u32 = 5;
const PEG: f32 = 0.016;
const PITCH: f32 = 0.056;
const PEG_HEIGHT: f32 = 0.025;
const PLATE: f32 = 0.006;
const PLATE_HALF: f32 = 0.092;
const HOVER: f32 = 0.008;
const PRESS: f32 = 0.014;
const SPEED: f32 = 0.05;
const HOLD: f64 = 0.3;
const LIFT: f32 = 0.03;
const CLEAR_SPEED: f32 = 0.6;
const CLEAR: f64 = 0.1;
/// Video time the stamps hover before the press (s).
const STILL: f64 = 0.5;
/// The press, hold and lift are shown slowed by this factor.
const SLOW: f64 = 2.0;
/// Stamp phases last whole frames of this length (s).
const FRAME: f64 = 1.0 / 60.0;
/// Half width of the pit floor averaged at a pit centre (m).
const FLOOR: f32 = 0.004;
const COLORS: [Color32; 4] = [DRY[0], DRY[1], DAMP[0], DAMP[1]];

/// Box `(centre, half extents)` parts of the whole stamp, peg tips at y = 0.
fn parts() -> Vec<([f32; 3], [f32; 3])> {
    let mut out = vec![(
        [0.0, PEG_HEIGHT + PLATE, 0.0],
        [PLATE_HALF, PLATE, PLATE_HALF],
    )];
    for i in -1..=1 {
        for k in -1..=1 {
            out.push((
                [i as f32 * PITCH, 0.5 * PEG_HEIGHT, k as f32 * PITCH],
                [PEG, 0.5 * PEG_HEIGHT, PEG],
            ));
        }
    }
    out
}

fn box_sdf(p: [f32; 3], c: [f32; 3], h: [f32; 3]) -> f32 {
    let q: [f32; 3] = std::array::from_fn(|a| (p[a] - c[a]).abs() - h[a]);
    let outside = q.iter().map(|x| x.max(0.0).powi(2)).sum::<f32>().sqrt();
    outside + q[0].max(q[1]).max(q[2]).min(0.0)
}

fn stamp_sdf() -> SdfGrid {
    let parts = parts();
    let reach = PLATE_HALF + 0.006;
    SdfGrid::from_fn(
        [-reach, -0.006, -reach],
        [reach, PEG_HEIGHT + 2.0 * PLATE + 0.006, reach],
        0.5 * CELL,
        |p| {
            parts
                .iter()
                .map(|&(c, h)| box_sdf(p.to_array(), c, h))
                .fold(f32::INFINITY, f32::min)
        },
    )
}

/// Phase ends in simulated time, each phase whole frames: press, hold, lift, clearing (s).
fn phases() -> [f64; 4] {
    let frames = |s: f64| (s / FRAME).round() * FRAME;
    let press = frames(f64::from((HOVER + PRESS) / SPEED));
    let hold = press + frames(HOLD);
    let lift = hold + frames(f64::from(LIFT / SPEED));
    [press, hold, lift, lift + frames(CLEAR)]
}

struct Stamps {
    sand: Sand,
    divider: Collider,
    surface: f32,
    deepest: f32,
    clock: f64,
    time: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([-XMAX, 0.0, 0.0], [XMAX, 0.16, SIDE])
        .with_mirror(0, 0)
        .with_mirror(0, 1)
        .with_mirror(2, 0);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    let spacing = cfg.particle_spacing();
    cfg.max_particles = (2.0 * SIDE * SIDE * BED / spacing.powi(3) * 1.1) as u32 + 4096;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    let damp = sand.world.add_material(GranularMaterial::damp_sand())?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        for (x0, x1, material, base) in [(-XMAX, -GAP, MaterialId(0), 0), (GAP, XMAX, damp, 2)] {
            sand.world.spawn_box(
                [x0, y, 0.0],
                [x1, y + band, SIDE],
                material,
                base + b % 2,
                [0.0; 3],
            )?;
        }
    }
    let divider = Collider::new(
        ColliderShape::Box {
            half_extents: [GAP, 0.04, SIDE + 0.02],
        },
        [0.0, 0.04, 0.0],
    );
    sand.world.set_colliders(&[divider])?;
    for _ in 0..20 {
        sand.world.step(FRAME as f32)?;
    }
    sand.read()?;
    let surface = sand
        .grains
        .iter()
        .map(|g| g.position[1])
        .fold(0.0, f32::max);
    let sdf = sand.world.add_sdf(stamp_sdf())?;
    let mut colliders = vec![divider];
    for x in [-XMAX, XMAX] {
        colliders.push(
            Collider::new(ColliderShape::Grid { sdf }, [x, surface + HOVER, 0.0])
                .with_friction(0.4),
        );
    }
    sand.world.set_colliders(&colliders)?;
    Ok(Box::new(Stamps {
        sand,
        divider,
        surface,
        deepest: f32::INFINITY,
        clock: 0.0,
        time: 0.0,
    }))
}

/// Top grain height in one-`bin` bins along a line from the stamp centre at x = `centre`:
/// into the bed along x (`along_x`, `dir` pointing inward) or along z, `w` across it, from
/// the grains within one bin of the line; empty bins take the height before them.
fn profile(
    grains: &[Particle],
    centre: f32,
    dir: f32,
    along_x: bool,
    w: f32,
    bin: f32,
) -> Vec<f32> {
    let n = (SIDE / bin) as usize;
    let mut h = vec![f32::NAN; n];
    for g in grains {
        let p = g.position;
        let (u, v) = if along_x {
            (dir * (p[0] - centre), p[2])
        } else {
            (p[2], dir * (p[0] - centre))
        };
        if u < 0.0 || (v - w).abs() > bin {
            continue;
        }
        let b = (u / bin) as usize;
        if b < n && (h[b].is_nan() || h[b] < p[1]) {
            h[b] = p[1];
        }
    }
    let mut last = 0.0;
    for x in &mut h {
        if x.is_nan() {
            *x = last;
        }
        last = *x;
    }
    h
}

/// Slope of the wall rising from the pit centre at `c` towards `toward` on profile `h` (deg):
/// rise from the mean floor within [`FLOOR`] of the centre to the highest bin, over the run
/// between the first bins at 10 % and 90 % of that rise.
fn edge_slope(h: &[f32], bin: f32, c: f32, toward: f32) -> f32 {
    let at = |s: f32| ((s / bin) as usize).min(h.len() - 1);
    let floor: Vec<f32> = (0..h.len())
        .filter(|&b| ((b as f32 + 0.5) * bin - c).abs() <= FLOOR)
        .map(|b| h[b])
        .collect();
    let floor = floor.iter().sum::<f32>() / floor.len().max(1) as f32;
    let (a, z) = (at(c), at(toward));
    let range: Vec<usize> = if z >= a {
        (a..=z).collect()
    } else {
        (z..=a).rev().collect()
    };
    let rise = range.iter().map(|&b| h[b]).fold(f32::MIN, f32::max) - floor;
    if rise < 0.001 {
        return 0.0;
    }
    let first = |f: f32| range.iter().position(|&b| h[b] >= floor + f * rise);
    match (first(0.1), first(0.9)) {
        (Some(s10), Some(s90)) => {
            let run = ((s90 - s10) as f32 * bin).max(bin);
            (0.8 * rise / run).atan().to_degrees()
        }
        _ => f32::NAN,
    }
}

/// Pit-wall slopes over the twelve pit edges of one bed (deg) and its mean pit depth (m).
struct Imprint {
    mean: f64,
    lo: f64,
    hi: f64,
    depth: f64,
}

impl Stamps {
    fn stamps(&self) -> [Collider; 2] {
        let c = self.sand.world.colliders();
        [c[1], c[2]]
    }

    /// Bed `k` (0 dry, 1 damp): the three pit edges on each of four profiles, along x and z
    /// through the pit centres at 0 and one pitch from the stamp centre.
    fn imprint(&self, k: usize) -> Imprint {
        let (centre, dir) = [(-XMAX, 1.0), (XMAX, -1.0)][k];
        let bin = self.sand.world.config().particle_spacing();
        let edges = [
            (0.0, 0.5 * PITCH),
            (PITCH, 0.5 * PITCH),
            (PITCH, PITCH + 2.0 * PEG),
        ];
        let (mut slopes, mut depths) = (Vec::new(), Vec::new());
        for along_x in [true, false] {
            for w in [0.0, PITCH] {
                let h = profile(&self.sand.grains, centre, dir, along_x, w, bin);
                for (c, toward) in edges {
                    slopes.push(f64::from(edge_slope(&h, bin, c, toward)));
                }
                for c in [0.0, PITCH] {
                    let b = ((c / bin) as usize).min(h.len() - 1);
                    depths.push(f64::from(self.surface - h[b]));
                }
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        Imprint {
            mean: mean(&slopes),
            lo: slopes.iter().copied().fold(f64::INFINITY, f64::min),
            hi: slopes.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            depth: mean(&depths),
        }
    }
}

/// Draw the part of box `(centre, half)` inside the domain.
fn clipped(canvas: &mut Canvas, centre: [f32; 3], half: [f32; 3], color: Color32) {
    let lo = [-XMAX, f32::NEG_INFINITY, 0.0];
    let hi = [XMAX, f32::INFINITY, SIDE];
    let a: [f32; 3] = std::array::from_fn(|i| (centre[i] - half[i]).max(lo[i]));
    let b: [f32; 3] = std::array::from_fn(|i| (centre[i] + half[i]).min(hi[i]));
    if (0..3).any(|i| a[i] >= b[i]) {
        return;
    }
    let at: [f64; 3] = std::array::from_fn(|i| f64::from(0.5 * (a[i] + b[i])));
    let h: [f64; 3] = std::array::from_fn(|i| f64::from(0.5 * (b[i] - a[i])));
    canvas.cuboid(
        Transform::from_translation(Vec3::from(at)),
        Vec3::from(h),
        color,
    );
}

impl Scene for Stamps {
    fn slowdown(&self) -> f64 {
        if self.clock >= STILL && self.time + 1e-9 < phases()[2] {
            SLOW
        } else {
            1.0
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let still = self.clock < STILL;
        self.clock += dt * self.slowdown();
        if still {
            return Ok(());
        }
        let [press, hold, lift, clear] = phases();
        let t = self.time + 1e-9;
        let speed = match t {
            t if t < press => -SPEED,
            t if t < hold => 0.0,
            t if t < lift => SPEED,
            t if t < clear => CLEAR_SPEED,
            _ => 0.0,
        };
        let mut colliders = vec![self.divider];
        for mut s in self.stamps() {
            s.linear_velocity = [0.0, speed, 0.0];
            colliders.push(s);
        }
        self.sand.world.set_colliders(&colliders)?;
        self.sand.step(dt)?;
        self.time += dt;
        for s in self.stamps() {
            self.deepest = self.deepest.min(s.position[1]);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (x, z) = (f64::from(XMAX), f64::from(SIDE));
        draw_tray(
            canvas,
            (-x, x),
            (0.0, z),
            f64::from(BED),
            true,
            palette::TEAL,
        );
        let d = self.divider;
        let mut solid = Vec::new();
        if let ColliderShape::Box { half_extents } = d.shape {
            let at = Transform::from_translation(Vec3::from(d.position.map(f64::from)));
            solid.push((at, Vec3::from(half_extents.map(f64::from))));
        }
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &COLORS,
                hidden: &[[1, 0]],
                solid: &solid,
                ..Default::default()
            },
        );
        if let ColliderShape::Box { half_extents } = d.shape {
            clipped(canvas, d.position, half_extents, palette::IVORY);
        }
        // Once clear of the sand the drawn stamps go on up, out of the picture.
        let away = CLEAR_SPEED * (self.time - phases()[3]).max(0.0) as f32;
        for s in self.stamps() {
            let from = [s.position[0], s.position[1] + away, s.position[2]];
            for (c, h) in parts() {
                let at = std::array::from_fn(|a| from[a] + c[a]);
                clipped(canvas, at, h, palette::VIOLET);
            }
        }
        let pressed = (self.surface - self.deepest).max(0.0);
        let slow = if self.slowdown() > 1.0 {
            format!("slow motion x{SLOW}")
        } else {
            String::new()
        };
        canvas.text(format!("pressed {:4.1} mm   {slow}", 1e3 * pressed));
        for (k, name) in ["dry ", "damp"].iter().enumerate() {
            let m = self.imprint(k);
            canvas.text(format!(
                "{name} pits {:5.1} mm deep  pit walls {:4.1} deg ({:4.1} to {:4.1})",
                1e3 * m.depth,
                m.mean,
                m.lo,
                m.hi
            ));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let pressed = f64::from(self.surface - self.deepest);
        let press = f64::from(PRESS);
        let (dry, damp) = (self.imprint(0), self.imprint(1));
        let mean = format!("dry pit wall mean, edges {:.1} to {:.1}", dry.lo, dry.hi);
        vec![
            Check::at_most(
                "press depth error",
                100.0 * (pressed / press - 1.0).abs(),
                10.0,
                "%",
            ),
            Check::at_least(mean.clone(), dry.mean, 31.0, "deg"),
            Check::at_most(mean, dry.mean, 38.0, "deg"),
            Check::at_least(
                "damp pit wall mean over the dry",
                damp.mean - dry.mean,
                25.0,
                "deg",
            ),
            Check::at_most("fastest grain at the end", self.sand.fastest(), 0.05, "m/s"),
        ]
    }
}
