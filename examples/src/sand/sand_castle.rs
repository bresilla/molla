use crate::harness::prelude::*;
use crate::harness::sand::{Sand, draw_tray};
use molla_granular::{GranularConfig, GranularMaterial, MaterialId};
use std::collections::VecDeque;

pub const SPEC: Spec = Spec {
    name: "sand_castle",
    about: "Two identical sand castles are released at once: dry sand on the left, damp sand on the right.",
    look_for: "the dry castle slumps into a low heap while the damp castle keeps its keep, towers and crenels standing.",
    view: View::Orbit {
        start: camera([0.0, 0.035, 0.0], 0.7, 0.1, 0.38),
        rate: 0.04,
    },
    seconds: 8.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.004;
const CENTRES: [f32; 2] = [-0.17, 0.17];
const KEEP: f32 = 0.06;
const KEEP_TOP: f32 = 0.07;
const TOWER: f32 = 0.014;
const TOWER_TOP: f32 = 0.1;
const SPIRE: f32 = 0.024;
const SPIRE_TOP: f32 = 0.12;
/// Scene time held still before release, then shown slowed by `SLOW` (s).
const STILL: f64 = 0.8;
const SLOW_FOR: f64 = 4.0;
const SLOW: f64 = 8.0;
/// Time at the end over which the damp castle's creep is read (s).
const CREEP: f64 = 1.0;
const COLORS: [Color32; 4] = [
    Color32::from_rgb(230, 201, 148),
    Color32::from_rgb(214, 181, 128),
    Color32::from_rgb(143, 110, 74),
    Color32::from_rgb(125, 94, 61),
];

/// Non-overlapping boxes `(min, max, tag)` of a castle centred on `cx`.
fn castle(cx: f32) -> Vec<([f32; 3], [f32; 3], u32)> {
    let mut parts = vec![([cx - KEEP, 0.0, -KEEP], [cx + KEEP, KEEP_TOP, KEEP], 0)];
    let corner = KEEP - TOWER;
    for sx in [-1.0, 1.0] {
        for sz in [-1.0, 1.0] {
            let (tx, tz) = (cx + sx * corner, sz * corner);
            parts.push((
                [tx - TOWER, KEEP_TOP, tz - TOWER],
                [tx + TOWER, TOWER_TOP, tz + TOWER],
                1,
            ));
            for (ox, oz) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                let (bx, bz) = (tx + ox * 0.01, tz + oz * 0.01);
                parts.push((
                    [bx - 0.004, TOWER_TOP, bz - 0.004],
                    [bx + 0.004, TOWER_TOP + 0.01, bz + 0.004],
                    1,
                ));
            }
        }
    }
    parts.push((
        [cx - SPIRE, KEEP_TOP, -SPIRE],
        [cx + SPIRE, SPIRE_TOP, SPIRE],
        1,
    ));
    for a in [-0.026f32, -0.006, 0.014] {
        for s in [-1.0f32, 1.0] {
            let edge = s * (KEEP - 0.006);
            parts.push((
                [cx + a, KEEP_TOP, edge - 0.006],
                [cx + a + 0.01, KEEP_TOP + 0.012, edge + 0.006],
                0,
            ));
            parts.push((
                [cx + edge - 0.006, KEEP_TOP, a],
                [cx + edge + 0.006, KEEP_TOP + 0.012, a + 0.01],
                0,
            ));
        }
    }
    parts
}

struct Castles {
    sand: Sand,
    damp: MaterialId,
    clock: f64,
    /// Initial top height and footprint radius of the dry and the damp castle (m).
    top0: [f64; 2],
    reach0: [f64; 2],
    energy0: f64,
    /// Time and top height of the damp castle over the last [`CREEP`] seconds (s, m).
    tops: VecDeque<(f64, f64)>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([-0.36, 0.0, -0.16], [0.36, 0.2, 0.16]);
    cfg.cell_size = CELL;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 20;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    let damp = sand.world.add_material(GranularMaterial::damp_sand())?;
    for (cx, material, base) in [(CENTRES[0], MaterialId(0), 0), (CENTRES[1], damp, 2)] {
        for (min, max, tag) in castle(cx) {
            sand.world
                .spawn_box(min, max, material, base + tag, [0.0; 3])?;
        }
    }
    sand.read()?;
    let mut scene = Castles {
        sand,
        damp,
        clock: 0.0,
        top0: [0.0; 2],
        reach0: [0.0; 2],
        energy0: 0.0,
        tops: VecDeque::new(),
    };
    scene.top0 = [0, 1].map(|k| scene.top(k));
    scene.reach0 = [0, 1].map(|k| scene.reach(k));
    scene.energy0 = scene.sand.energy();
    Ok(Box::new(scene))
}

impl Castles {
    /// Grains of castle `k` (0 dry, 1 damp) as offsets from its centre.
    fn grains(&self, k: usize) -> impl Iterator<Item = [f64; 3]> + '_ {
        let material = [MaterialId(0), self.damp][k];
        self.sand
            .grains
            .iter()
            .filter(move |g| g.material.0 == material.0)
            .map(move |g| {
                [
                    f64::from(g.position[0] - CENTRES[k]),
                    f64::from(g.position[1]),
                    f64::from(g.position[2]),
                ]
            })
    }

    /// Height below which 99.5% of the grains of castle `k` lie (m).
    fn top(&self, k: usize) -> f64 {
        quantile(self.grains(k).map(|p| p[1]).collect(), 0.995)
    }

    /// Height the damp castle loses per second at the end (m/s).
    fn creep(&self) -> f64 {
        match (self.tops.front(), self.tops.back()) {
            (Some(a), Some(b)) if b.0 - a.0 > 0.9 * CREEP => (a.1 - b.1) / (b.0 - a.0),
            _ => f64::NAN,
        }
    }

    /// Radius around its centre holding 99.5% of the grains of castle `k` (m).
    fn reach(&self, k: usize) -> f64 {
        quantile(
            self.grains(k).map(|p| p[0].abs().max(p[2].abs())).collect(),
            0.995,
        )
    }
}

fn quantile(mut values: Vec<f64>, q: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * q).round() as usize]
}

impl Scene for Castles {
    fn slowdown(&self) -> f64 {
        if (STILL..STILL + SLOW_FOR).contains(&(self.clock + 1e-9)) {
            SLOW
        } else {
            1.0
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let held = self.clock < STILL;
        self.clock += dt * self.slowdown();
        if held {
            return Ok(());
        }
        self.sand.step(dt)?;
        self.tops.push_back((self.clock, self.top(1)));
        while self.tops.len() > 1 && self.clock - self.tops[1].0 > CREEP - 1e-6 {
            self.tops.pop_front();
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        draw_tray(
            canvas,
            (-0.31, 0.31),
            (-0.145, 0.145),
            0.012,
            false,
            palette::TEAL,
        );
        self.sand.draw(canvas, f64::from(CELL), &COLORS);
        for (k, name) in ["dry ", "damp"].iter().enumerate() {
            canvas.text(format!(
                "{name} top {:5.1} mm of {:5.1}  footprint {:5.1} mm of {:5.1}",
                1e3 * self.top(k),
                1e3 * self.top0[k],
                1e3 * self.reach(k),
                1e3 * self.reach0[k]
            ));
        }
        if self.slowdown() > 1.0 {
            canvas.text(format!("slow motion x{SLOW}"));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: Some(Energy {
                total: self.sand.energy(),
                scale: self.energy0,
            }),
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let height = |k: usize| 100.0 * self.top(k) / self.top0[k];
        let spread = |k: usize| 100.0 * (self.reach(k) / self.reach0[k] - 1.0);
        vec![
            Check::at_most("dry castle height left", height(0), 70.0, "%"),
            Check::at_least("dry castle footprint growth", spread(0), 15.0, "%"),
            Check::at_least("damp castle height left", height(1), 90.0, "%"),
            Check::at_most("damp castle footprint growth", spread(1), 8.0, "%"),
            Check::at_most(
                "damp castle creep over the last second",
                1e3 * self.creep(),
                0.1,
                "mm/s",
            ),
            Check::at_most("fastest grain at the end", self.sand.fastest(), 0.05, "m/s"),
        ]
    }
}
