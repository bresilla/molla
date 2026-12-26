use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand, UMBER, cone_slope, seeds};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial};

pub const SPEC: Spec = Spec {
    name: "sand_plough",
    about: "A driven blade 30 cm wide cuts a 10 cm deep furrow through dry sand.",
    look_for: "a wedge of sand breaks loose ahead of the blade and spills to both sides as berms, bending the coloured stripes; the draught climbs with the pile of sand the blade pushes along, in step with the McKyes-Ali formula for a blade loaded with that pile.",
    view: View::Orbit {
        start: camera([0.95, 0.18, 0.0], 2.25, 0.75, 0.42),
        rate: 0.03,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.018;
const LENGTH: f64 = 2.304;
const HALF_BED: f64 = 0.594;
const BED: f64 = 0.24;
const DEPTH: f64 = 0.1;
const BLADE: Vec3 = Vec3::new(0.025, 0.22, 0.15);
const STEEL_FRICTION: f64 = 0.4;
const START: f64 = 0.16;
const SPEED: f64 = 0.17;
/// Time over which the blade runs up to speed (s).
const RAMP: f64 = 0.5;
/// Stretches of blade travel over each of which the draught is averaged (m).
const CUTS: [(f64, f64); 4] = [(0.3, 0.6), (0.6, 0.9), (0.9, 1.2), (1.2, 1.5)];
/// Width of the rings the pile ahead of the blade is weighed in (m).
const RING: f64 = 0.01;

struct Plough {
    sand: Sand,
    surface: f64,
    time: f64,
    /// One entry per frame.
    draught: Vec<Draught>,
}

/// Draught of the whole blade, and what the formula says under the pile it pushes (N).
#[derive(Clone, Copy)]
struct Draught {
    travel: f64,
    force: f64,
    /// A wide blade at the friction angle.
    least: f64,
    /// The narrow blade at the friction angle and at its cone's plane-strain angle.
    narrow: [f64; 2],
}

fn material() -> GranularMaterial {
    GranularMaterial::dry_sand()
}

/// Blade travel and speed at time `t`.
fn travel(t: f64) -> (f64, f64) {
    if t < RAMP {
        (0.5 * SPEED * t * t / RAMP, SPEED * t / RAMP)
    } else {
        (SPEED * (t - 0.5 * RAMP), SPEED)
    }
}

/// Horizontal force of dry soil of friction angle `phi` on an upright blade: the
/// `N_gamma` term of Reece's earthmoving equation over the weakest failure plane, with the
/// two side crescents of McKyes and Ali (1977) when `crescents` is set. `pile` is the weight of
/// loose sand (N) lying on the wedge that reaches a given distance ahead of the blade.
fn blade_formula(phi: f64, crescents: bool, pile: impl Fn(f64) -> f64) -> f64 {
    let weight = f64::from(material().density) * 9.81;
    let delta = STEEL_FRICTION.atan();
    let width = 2.0 * BLADE.z;
    let force = |beta: f64| {
        let cot = 1.0 / beta.tan();
        let side = if crescents {
            2.0 * DEPTH * cot / (3.0 * width)
        } else {
            0.0
        };
        let wedge = 0.5 * weight * DEPTH * DEPTH * width * cot * (1.0 + side);
        (wedge + pile(DEPTH * cot)) * delta.cos() / (delta.cos() / (beta + phi).tan() - delta.sin())
    };
    (100..600)
        .map(|i| f64::from(i) * 1e-3 * std::f64::consts::FRAC_PI_2)
        .map(force)
        .filter(|n| *n > 0.0)
        .fold(f64::INFINITY, f64::min)
}

/// Blade collider at `centre` moving forwards at `speed`.
fn blade(centre: Vec3, speed: f64) -> Collider {
    Collider::new(
        ColliderShape::Box {
            half_extents: BLADE.to_array().map(|x| x as f32),
        },
        centre.to_array().map(|x| x as f32),
    )
    .with_velocity([speed as f32, 0.0, 0.0], [0.0; 3])
    .with_friction(STEEL_FRICTION as f32)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new(
        [0.0, 0.0, -HALF_BED as f32],
        [LENGTH as f32, (BED + 0.3) as f32, 0.0],
    )
    .with_mirror(2, 1);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 20;
    let spacing = cfg.particle_spacing();
    let mut sand = Sand::new(cfg, material())?;
    let grains = seeds(
        [0.0, 0.0, -HALF_BED as f32],
        [LENGTH as f32, BED as f32, 0.0],
        spacing,
        |p| {
            let blade = (p.x - START).abs() < BLADE.x && p.y > BED - DEPTH && p.z > -BLADE.z;
            (!blade).then(|| (p.x / 0.12) as u32 % 2)
        },
    );
    sand.world.spawn_particles(&grains)?;
    let start = Vec3::new(START, BED - DEPTH + BLADE.y, 0.0);
    sand.world.set_colliders(&[blade(start, 0.0)])?;
    for _ in 0..12 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let mut top: Vec<f32> = sand.grains.iter().map(|g| g.position[1]).collect();
    let k = top.len() - top.len() / 60;
    let surface = f64::from(*top.select_nth_unstable_by(k, f32::total_cmp).1);
    Ok(Box::new(Plough {
        sand,
        surface,
        time: 0.0,
        draught: Vec::new(),
    }))
}

impl Plough {
    fn blade(&self) -> (Vec3, f64) {
        let (x, v) = travel(self.time);
        (Vec3::new(START + x, self.surface - DEPTH + BLADE.y, 0.0), v)
    }

    /// Mean draught over the travel `cut`, against the wide and the narrow blade of the formula.
    fn ratios(&self, cut: (f64, f64)) -> [f64; 2] {
        let used = || {
            self.draught
                .iter()
                .filter(|d| (cut.0..cut.1).contains(&d.travel))
        };
        let sum = |f: fn(&Draught) -> f64| used().map(f).sum::<f64>();
        if used().count() < 10 {
            return [f64::NAN; 2];
        }
        [sum(|d| d.least), sum(|d| d.narrow[1])].map(|theory| sum(|d| d.force) / theory)
    }

    /// How much the ratio of draught to formula wanders over the [`CUTS`], as a part of what the
    /// pile adds to the formula over the last of them, both as logarithms.
    fn unexplained(&self) -> f64 {
        let ratio = CUTS.map(|cut| self.ratios(cut)[1]);
        let phi = cone_slope(f64::from(material().friction_angle)).to_radians();
        let last = CUTS[CUTS.len() - 1];
        let loaded: Vec<f64> = self
            .draught
            .iter()
            .filter(|d| (last.0..last.1).contains(&d.travel))
            .map(|d| d.narrow[1])
            .collect();
        let mean = loaded.iter().sum::<f64>() / loaded.len() as f64;
        let added = (mean / blade_formula(phi, true, |_| 0.0)).ln();
        let (low, high) = ratio
            .iter()
            .fold((f64::INFINITY, 0.0f64), |(l, h), r| (l.min(*r), h.max(*r)));
        if added > 0.0 && ratio.iter().all(|r| r.is_finite()) {
            (high / low).ln() / added
        } else {
            f64::NAN
        }
    }

    /// Weight (N) of the sand above the bed's surface within each [`RING`] of distance ahead of
    /// the blade: straight ahead of its face, and with the crescents beside it.
    fn pile(&self) -> [Vec<f64>; 2] {
        let (blade, _) = self.blade();
        let weight = 2.0 * 9.81 * self.sand.grain_mass();
        let mut rings = [vec![0.0; 80], vec![0.0; 80]];
        for g in &self.sand.grains {
            let p = crate::harness::water::point(g.position);
            let ahead = p.x - blade.x - BLADE.x;
            if p.y < self.surface || ahead < 0.0 {
                continue;
            }
            let beside = (p.z.abs() - BLADE.z).max(0.0);
            let ring = (ahead.hypot(beside) / RING) as usize;
            if ring < 80 {
                rings[1][ring] += weight;
                if beside == 0.0 {
                    rings[0][ring] += weight;
                }
            }
        }
        rings
    }

    /// Mean surface height of the strip `|z|` in `z` at `x` in the cut behind the blade.
    fn strip(&self, z: (f64, f64)) -> f64 {
        let (blade, _) = self.blade();
        let bin = 2.0 * f64::from(CELL);
        let n = ((blade.x - 0.75) / bin).max(1.0) as usize;
        let mut top = vec![0.0f64; n];
        for g in &self.sand.grains {
            let p = crate::harness::water::point(g.position);
            let i = (p.x - 0.5) / bin;
            if i >= 0.0 && (i as usize) < n && (z.0..z.1).contains(&-p.z) {
                top[i as usize] = top[i as usize].max(p.y);
            }
        }
        top.iter().sum::<f64>() / n as f64
    }
}

impl Scene for Plough {
    fn step(&mut self, dt: f64) -> Result<()> {
        let (centre, v) = self.blade();
        self.sand.world.set_colliders(&[blade(centre, v)])?;
        self.sand.step(dt)?;
        self.time += dt;
        let force = f64::from(self.sand.world.read_wrenches()?[0].force[0]);
        let [ahead, around] = self.pile();
        let within = |rings: &[f64], reach: f64| {
            let n = ((reach / RING) as usize).min(rings.len());
            rings[..n].iter().sum::<f64>()
        };
        let phi = f64::from(material().friction_angle);
        self.draught.push(Draught {
            travel: travel(self.time).0,
            force: -2.0 * force,
            least: blade_formula(phi.to_radians(), false, |r| within(&ahead, r)),
            narrow: [phi, cone_slope(phi)]
                .map(|a| blade_formula(a.to_radians(), true, |r| within(&around, r))),
        });
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (centre, _) = self.blade();
        canvas.cuboid(Transform::from_translation(centre), BLADE, palette::CORAL);
        let beam = BED + 0.42;
        canvas.cuboid(
            Transform::from_translation(Vec3::new(centre.x - 0.06, 0.5 * (centre.y + beam), 0.0)),
            Vec3::new(0.035, 0.5 * (beam - centre.y) + 0.05, 0.04),
            palette::AMBER,
        );
        canvas.cuboid(
            Transform::from_translation(Vec3::new(centre.x - 0.06, beam, 0.0)),
            Vec3::new(0.05, 0.04, HALF_BED + 0.12),
            palette::AMBER,
        );
        for side in [-1.0, 1.0] {
            let z = side * (HALF_BED + 0.08);
            canvas.cuboid(
                Transform::from_translation(Vec3::new(centre.x - 0.06, 0.5 * (beam + 0.3), z)),
                Vec3::new(0.04, 0.5 * (beam - 0.3), 0.03),
                palette::AMBER,
            );
            canvas.cuboid(
                Transform::from_translation(Vec3::new(
                    0.5 * LENGTH,
                    0.14,
                    side * (HALF_BED + 0.03),
                )),
                Vec3::new(0.5 * LENGTH + 0.04, 0.14, 0.02),
                palette::mix(palette::STEEL, palette::SKY, 0.35),
            );
            canvas.cuboid(
                Transform::from_translation(Vec3::new(0.5 * LENGTH, 0.29, z)),
                Vec3::new(0.5 * LENGTH + 0.04, 0.012, 0.03),
                palette::STEEL,
            );
        }
        for x in [-0.02, LENGTH + 0.02] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.14, 0.0)),
                Vec3::new(0.02, 0.14, HALF_BED + 0.05),
                palette::mix(palette::STEEL, palette::SKY, 0.35),
            );
        }
        self.sand.draw_grains(
            canvas,
            GrainView {
                eye: SPEC.view.eye(self.time),
                colors: &[palette::SAND, UMBER],
                hidden: &[[0, 0], [0, 1], [1, 0], [2, 0], [2, 1]],
                solid: &[],
                mirror: true,
            },
        );
        if let Some(d) = self.draught.last() {
            let (low, high) = (d.least, d.narrow[1]);
            canvas.text(format!("travel          {:5.2} m", d.travel));
            canvas.text(format!("draught         {:5.0} N", d.force.round() + 0.0));
            canvas.text(format!("theory with pile{low:5.0} to {high:.0} N"));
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
        let furrow = self.surface - self.strip((0.0, 0.6 * BLADE.z));
        let berm = self.strip((1.2 * BLADE.z, 2.0 * BLADE.z)) - self.surface;
        let mut checks = Vec::new();
        for cut in CUTS {
            let [wide, narrow] = self.ratios(cut);
            let at = format!("{} to {} m", cut.0, cut.1);
            checks.push(Check::at_least(
                format!("draught over the wide wedge and its pile, {at}"),
                wide,
                1.0,
                "",
            ));
            checks.push(Check::at_most(
                format!("draught over McKyes-Ali at plane strain and its pile, {at}"),
                narrow,
                1.25,
                "",
            ));
        }
        checks.extend([
            Check::at_most(
                "draught over formula wanders, of the pile's part",
                100.0 * self.unexplained(),
                25.0,
                "%",
            ),
            Check::at_least("furrow left behind the blade", 1e3 * furrow, 20.0, "mm"),
            Check::at_least("berm beside it", 1e3 * berm, 10.0, "mm"),
        ]);
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frictionless_wall_gives_rankine_passive_pressure() {
        let phi = 33f64.to_radians();
        let factor = |beta: f64| 0.5 * (beta + phi).tan() / beta.tan();
        let beta = std::f64::consts::FRAC_PI_4 - 0.5 * phi;
        let rankine = 0.5 * (std::f64::consts::FRAC_PI_4 + 0.5 * phi).tan().powi(2);
        assert!((factor(beta) - rankine).abs() < 1e-12);
        let bare = |crescents| blade_formula(phi, crescents, |_| 0.0);
        assert!(bare(true) > bare(false));
        let weight = f64::from(material().density) * 9.81 * DEPTH * DEPTH * 2.0 * BLADE.z;
        assert!(bare(false) > rankine * weight);
    }

    #[test]
    fn an_even_pile_adds_twice_its_height_over_the_depth() {
        let phi = 33f64.to_radians();
        let height = 0.03;
        let load = f64::from(material().density) * 9.81 * height * 2.0 * BLADE.z;
        let bare = blade_formula(phi, false, |_| 0.0);
        let loaded = blade_formula(phi, false, |reach| load * reach);
        assert!((loaded / bare - (1.0 + 2.0 * height / DEPTH)).abs() < 1e-9);
    }
}
