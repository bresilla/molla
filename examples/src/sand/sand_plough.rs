use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand, UMBER, cone_slope, seeds};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial};

pub const SPEC: Spec = Spec {
    name: "sand_plough",
    about: "A driven blade 30 cm wide cuts a 10 cm deep furrow through dry sand.",
    look_for: "a wedge of sand breaks loose ahead of the blade and spills to both sides as berms, bending the coloured stripes; the draught settles near the McKyes-Ali narrow-blade formula.",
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
/// Blade travel over which the draught is averaged (m).
const CUT: (f64, f64) = (0.4, 1.2);

struct Plough {
    sand: Sand,
    surface: f64,
    time: f64,
    /// Blade travel (m) and draught of the whole blade (N).
    draught: Vec<(f64, f64)>,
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
/// two side crescents of McKyes and Ali (1977) when `crescents` is set.
fn blade_formula(phi: f64, crescents: bool) -> f64 {
    let weight = f64::from(material().density) * 9.81;
    let delta = STEEL_FRICTION.atan();
    let width = 2.0 * BLADE.z;
    let factor = |beta: f64| {
        let cot = 1.0 / beta.tan();
        let side = if crescents {
            2.0 * DEPTH * cot / (3.0 * width)
        } else {
            0.0
        };
        0.5 * cot * (1.0 + side) / (delta.cos() / (beta + phi).tan() - delta.sin())
    };
    let least = (100..600)
        .map(|i| f64::from(i) * 1e-3 * std::f64::consts::FRAC_PI_2)
        .map(factor)
        .filter(|n| *n > 0.0)
        .fold(f64::INFINITY, f64::min);
    least * weight * DEPTH * DEPTH * width * delta.cos()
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

    /// Mean draught over the cut (N).
    fn mean(&self) -> Option<f64> {
        let cut: Vec<f64> = self
            .draught
            .iter()
            .filter(|(x, _)| (CUT.0..CUT.1).contains(x))
            .map(|(_, f)| *f)
            .collect();
        (cut.len() > 10).then(|| cut.iter().sum::<f64>() / cut.len() as f64)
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
        self.draught.push((travel(self.time).0, -2.0 * force));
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
                mirror: true,
            },
        );
        let phi = f64::from(material().friction_angle).to_radians();
        if let Some((x, f)) = self.draught.last() {
            canvas.text(format!("travel          {x:5.2} m"));
            canvas.text(format!("draught         {:5.0} N", f.round() + 0.0));
        }
        canvas.text(format!(
            "in theory       {:5.0} N",
            blade_formula(phi, true)
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let phi = f64::from(material().friction_angle);
        let mean = self.mean().unwrap_or(f64::NAN);
        let furrow = self.surface - self.strip((0.0, 0.6 * BLADE.z));
        let berm = self.strip((1.2 * BLADE.z, 2.0 * BLADE.z)) - self.surface;
        vec![
            Check::at_least(
                "draught over Reece's wide-blade wedge",
                mean,
                blade_formula(phi.to_radians(), false),
                "N",
            ),
            Check::at_most(
                "draught under McKyes-Ali on the cone's plane-strain angle",
                mean,
                1.25 * blade_formula(cone_slope(phi).to_radians(), true),
                "N",
            ),
            Check::at_least("furrow left behind the blade", 1e3 * furrow, 20.0, "mm"),
            Check::at_least("berm beside it", 1e3 * berm, 10.0, "mm"),
        ]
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
        assert!(blade_formula(phi, true) > blade_formula(phi, false));
        let weight = f64::from(material().density) * 9.81 * DEPTH * DEPTH * 2.0 * BLADE.z;
        assert!(blade_formula(phi, false) > rankine * weight);
    }
}
