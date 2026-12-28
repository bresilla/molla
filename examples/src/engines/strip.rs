//! A long strip of soil that is grains around the machine and rests everywhere else. Slices that
//! rest are drawn from pictures kept until their distance from the eye asks for another fineness.

use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, draw_bed, in_parts};
use crate::render::studio::Grain as Dot;
use molla_granular::ground::{
    GivenGround, GivenSurface, Grain, GroundLayer, LivingConfig, LivingGround, TileKey,
};
use molla_granular::{
    GranularConfig, GranularMaterial, GranularWorld, MaterialId, Particle, Variation,
};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Side of a tile, m.
pub const TILE: f64 = 0.24;

/// Grains along one side of a tile; `SIDE` sets another number.
pub fn columns() -> u32 {
    static COLUMNS: OnceLock<u32> = OnceLock::new();
    *COLUMNS.get_or_init(|| {
        let set = std::env::var("SIDE").ok();
        set.and_then(|v| v.parse().ok()).unwrap_or(24)
    })
}

/// Distance between the grains, m.
pub fn spacing() -> f64 {
    TILE / f64::from(columns())
}

/// Small grains drawn for each one, as a mean, `far` from the eye, m: 8 when near, and from there on
/// fewer in small steps down to 1, for moving ground as for ground at rest. The older ways are for
/// comparison: in `step` it falls at two lines, in `old` for ground at rest only.
fn small_grains(far: f64, rests: bool, mode: &str) -> f32 {
    const NEAR: f64 = 7.0;
    const FAR: f64 = 20.0;
    const STEPS: f64 = 32.0;
    match mode {
        "old" if !rests => 8.0,
        "old" | "step" if far < 9.0 => 8.0,
        "old" | "step" if far < 22.0 => 2.0,
        "old" | "step" => 1.0,
        _ => {
            let share = ((far - NEAR) / (FAR - NEAR)).clamp(0.0, 1.0);
            8.0f64.powf(1.0 - (STEPS * share).round() / STEPS) as f32
        }
    }
}
/// Room for grains around the strip: soil wakes there too, m.
const BESIDE: f64 = 4.08;

/// A strip of soil along x, as long and as wide to each side as given.
pub struct Strip {
    pub ground: LivingGround,
    /// Grains that move, inside the strip.
    pub grains: Vec<Particle>,
    half: f64,
    side: f64,
    /// Slices of one tile along the strip.
    slices: Vec<Slice>,
    /// Stretch whose grains are followed from where they lay, and those places by number.
    watched: Range<f64>,
    home: HashMap<u32, [f32; 3]>,
    newest: u32,
    /// Most tiles awake at once, and how many are now.
    pub awake: [usize; 2],
    /// Speed of the fastest grain in the last picture and ever, m/s.
    pub fastest: [f64; 2],
}

#[derive(Default)]
struct Slice {
    /// Whether it rests, and what is seen of it then with so many small grains for each one.
    fresh: bool,
    picture: Mutex<(f32, Vec<Dot>)>,
}

impl Slice {
    fn seen(&self) -> MutexGuard<'_, (f32, Vec<Dot>)> {
        self.picture.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn particle(g: &Grain) -> Particle {
    Particle {
        position: g.position.to_array(),
        velocity: [0.0; 3],
        material: MaterialId(g.material),
        tag: g.tag,
        id: g.id,
        variation: g.variation,
    }
}

impl Strip {
    /// Soil up to the height `top`, its first `pale` metres in the other colour; the grains that
    /// start within `watched` are followed.
    pub fn new(
        material: GranularMaterial,
        cell: f64,
        size: [f64; 3],
        pale: f64,
        watched: Range<f64>,
    ) -> Result<Self> {
        let [long, top, half] = size;
        let margin = 4.0 * cell;
        let mut cfg = GranularConfig::new(
            [-BESIDE, -margin, -half - BESIDE].map(|v| v as f32),
            [long + BESIDE, top + 1.4, half + BESIDE].map(|v| v as f32),
        );
        cfg.cell_size = cell as f32;
        cfg = cfg.with_grain_spacing(spacing() as f32);
        cfg.floor_friction = 0.6;
        let room = std::env::var("GRAINS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok());
        cfg.max_particles = (1e6 * room.unwrap_or(8.4)) as u32;
        // no copy to go back to: with too few blocks for a step the run is over
        cfg.redo_steps = false;
        // blocks of the grid from the start, so that it need not grow on the way
        if let Some(blocks) = std::env::var("BLOCKS").ok().and_then(|v| v.parse().ok()) {
            cfg.block_capacity = blocks;
        }
        let layer = |thickness: f64, tag| GroundLayer {
            thickness: thickness as f32,
            material: MaterialId(0),
            tag,
        };
        let given = GivenGround {
            surface: GivenSurface::Flat(top),
            layers: vec![layer(pale, 0), layer(top - pale, 1)],
            spacing: spacing() as f32,
            columns: columns(),
            grains: (top / spacing()).round() as u32,
            seed: 3,
        };
        let material = GranularMaterial {
            variation: material.variation.or(Some(Variation::natural(0))),
            ..material
        };
        let side = given.side();
        let mut living = LivingConfig::new(given, cell as f32);
        let margin = std::env::var("MARGIN").ok().and_then(|v| v.parse().ok());
        living.wake_margin = margin.unwrap_or(0.6);
        let beyond = std::env::var("REST_BEYOND").ok();
        living.rest_beyond = beyond.and_then(|v| v.parse().ok());
        let engine = crate::harness::gpu::cached(molla_granular::engine()?)?;
        let ground = LivingGround::new(&engine, cfg, living, &[material])?;
        let count = (long / side).round() as usize;
        let mut strip = Self {
            ground,
            grains: Vec::new(),
            half,
            side,
            slices: (0..count).map(|_| Slice::default()).collect(),
            watched,
            home: HashMap::new(),
            newest: 0,
            awake: [0; 2],
            fastest: [0.0; 2],
        };
        strip.read()?;
        Ok(strip)
    }

    pub fn world(&self) -> &GranularWorld {
        self.ground.world()
    }

    pub fn world_mut(&mut self) -> &mut GranularWorld {
        self.ground.world_mut()
    }

    /// Number of slices of the strip.
    pub fn count(&self) -> usize {
        self.slices.len()
    }

    fn keys(&self, i: usize) -> impl Iterator<Item = TileKey> + use<> {
        let wide = (self.half / self.side - 1e-3).ceil() as i32;
        (-wide..wide).map(move |z| TileKey { z, x: i as i32 })
    }

    fn rests(&self, i: usize) -> bool {
        self.keys(i).all(|k| !self.ground.living().is_awake(k))
    }

    /// Grains of the tiles at rest in slice `i`, inside the strip.
    fn resting(&self, i: usize) -> Vec<Grain> {
        let living = self.ground.living();
        self.keys(i)
            .filter(|k| !living.is_awake(*k))
            .flat_map(|k| living.resting_grains(k, self.world().materials()))
            .filter(|g| f64::from(g.position.z).abs() < self.half)
            .collect()
    }

    /// Reads the moving grains back and draws the slices that came to rest since.
    pub fn read(&mut self) -> Result<()> {
        self.grains = self.world().read_particles()?;
        let newest = self.newest;
        for g in self.grains.iter().filter(|g| g.id >= newest) {
            self.newest = self.newest.max(g.id + 1);
            if self.watched.contains(&f64::from(g.position[0])) {
                self.home.insert(g.id, g.position);
            }
        }
        let half = self.half as f32;
        self.grains.retain(|g| g.position[2].abs() < half);
        let awake = self.ground.living().awake().count();
        self.awake = [self.awake[0].max(awake), awake];
        let speed = |g: &Particle| Vec3::from_array(g.velocity.map(f64::from)).length();
        let fast = self.grains.iter().map(speed).fold(0.0, f64::max);
        self.fastest = [fast, self.fastest[1].max(fast)];
        for i in 0..self.slices.len() {
            let fresh = self.rests(i);
            if fresh != self.slices[i].fresh {
                self.slices[i] = Slice {
                    fresh,
                    ..Slice::default()
                };
            }
        }
        Ok(())
    }

    /// What is seen of some slices with `means` small grains for each one, with the soil beside
    /// them taken into account.
    fn picture(&self, slices: Range<usize>, means: &[f32]) -> Vec<Dot> {
        let around = slices.start.saturating_sub(1)..(slices.end + 1).min(self.slices.len());
        let edge = |i: usize| (i as f64 * self.side) as f32;
        let mut cfg = *self.world().config();
        let (low, high) = (edge(around.start), edge(around.end));
        cfg.domain_min = [low, 0.0, -self.half as f32];
        cfg.domain_max = [high, cfg.domain_max[1], self.half as f32];
        let mut grains: Vec<Particle> = Vec::new();
        if around.clone().any(|i| !self.slices[i].fresh) {
            let near = |g: &&Particle| (low..high).contains(&g.position[0]);
            grains.extend(self.grains.iter().filter(near));
        }
        for i in around.clone() {
            grains.extend(self.resting(i).iter().map(particle));
        }
        // the number of a grain changes when its ground first wakes, its variation never does
        for g in &mut grains {
            g.id = u32::from(g.variation);
        }
        let own = edge(slices.start)..edge(slices.end);
        let mut canvas = Canvas::default();
        let view = GrainView {
            colors: &LAYERS,
            hidden: &[[1, 0], [0, 0], [0, 1], [2, 0]],
            means: Some((&means[around.clone()], self.side as f32)),
            ..Default::default()
        };
        draw_bed(&cfg, &grains, &mut canvas, view);
        canvas.grains.retain(|g| own.contains(&g.position[0]));
        canvas.grains
    }

    /// The two slices on each side of the front end of moving ground: mean height of the highest
    /// grains in squares of 3 cm, its spread, and the grains drawn for each square decimetre with
    /// all their small ones.
    pub fn front(&self) -> String {
        const SQUARE: f32 = 0.03;
        let Some(last) = (0..self.slices.len()).rfind(|&i| !self.slices[i].fresh) else {
            return "all at rest".into();
        };
        let means = vec![8.0; self.slices.len()];
        let slices = last.saturating_sub(1)..(last + 3).min(self.slices.len());
        let told = slices.map(|i| {
            let (from, to) = (
                i as f32 * self.side as f32,
                (i + 1) as f32 * self.side as f32,
            );
            let mut tops: HashMap<[i32; 2], f32> = HashMap::new();
            let resting: Vec<Particle> = self.resting(i).iter().map(particle).collect();
            let moving = self.grains.iter();
            for g in moving
                .chain(&resting)
                .filter(|g| (from..to).contains(&g.position[0]))
            {
                let [x, y, z] = g.position;
                let top = tops.entry([x, z].map(|v| (v / SQUARE) as i32)).or_insert(y);
                *top = top.max(y);
            }
            let n = tops.len() as f32;
            let mean = tops.values().sum::<f32>() / n;
            let spread = tops.values().map(|y| (y - mean).powi(2)).sum::<f32>() / n;
            let area = 200.0 * self.half * self.side;
            let dots = self.picture(i..i + 1, &means).len() as f64 / area;
            let state = if self.slices[i].fresh {
                "rests"
            } else {
                "moves"
            };
            format!(
                "{state} {:.2} +- {:.2} mm {dots:.0}",
                1e3 * mean,
                1e3 * spread.sqrt()
            )
        });
        told.collect::<Vec<_>>().join(" | ")
    }

    /// Draws the strip as seen from `eye`.
    pub fn draw(&self, canvas: &mut Canvas, eye: Vec3) {
        let clock = std::time::Instant::now();
        let mode = std::env::var("EDGE").unwrap_or_default();
        let mean = |i: usize, rests: bool| {
            let middle = Vec3::new((i as f64 + 0.5) * self.side, 0.0, 0.0);
            let across = Vec3::Z * eye.z.clamp(-self.half, self.half);
            small_grains((eye - middle - across).length(), rests, &mode)
        };
        let means: Vec<f32> = (0..self.slices.len())
            .map(|i| mean(i, self.slices[i].fresh))
            .collect();
        let missing: Vec<usize> = (0..self.slices.len())
            .filter(|&i| self.slices[i].fresh && self.slices[i].seen().0 != means[i])
            .collect();
        let made: Vec<(usize, Vec<Dot>)> = in_parts(&missing, 1, |part, out| {
            out.extend(part.iter().map(|&i| (i, self.picture(i..i + 1, &means))));
        });
        for (i, picture) in made {
            *self.slices[i].seen() = (means[i], picture);
        }
        let count = missing.len();
        let took = clock.elapsed();
        let mut i = 0;
        while i < self.slices.len() {
            if self.slices[i].fresh {
                canvas.grains.extend(&self.slices[i].seen().1);
                i += 1;
                continue;
            }
            let start = i;
            while i < self.slices.len() && !self.slices[i].fresh {
                i += 1;
            }
            canvas.grains.extend(self.picture(start..i, &means));
        }
        eprintln!(
            "TIME draw: {count} slices in {took:.1?}, all in {:.1?}, {} dots",
            clock.elapsed(),
            canvas.grains.len()
        );
    }

    /// All grains of a stretch, moving and at rest, with what they went through.
    pub fn stretch(&self, x: [f64; 2]) -> Result<Vec<Grain>> {
        let mut out: Vec<Grain> = self.world().read_grain_states()?;
        let slice = |x: f64| (x / self.side).floor().max(0.0) as usize;
        for i in slice(x[0])..=slice(x[1]).min(self.slices.len() - 1) {
            out.extend(self.resting(i));
        }
        out.retain(|g| {
            (x[0]..x[1]).contains(&f64::from(g.position.x))
                && f64::from(g.position.z).abs() < self.half
        });
        Ok(out)
    }

    /// Where a grain lay before anything moved it, if it was followed.
    pub fn home(&self, id: u32) -> Option<Vec3> {
        let at = self.home.get(&id)?;
        Some(Vec3::from_array(at.map(f64::from)))
    }

    pub fn finite(&self) -> bool {
        let ok = |g: &Particle| g.position.iter().chain(&g.velocity).all(|v| v.is_finite());
        self.grains.iter().all(ok)
    }
}
