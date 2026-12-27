use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand, seeds, slope};
use molla_granular::measure::radial_profile;
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, SdfGrid};
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "hourglass",
    about: "270 kg of banded dry sand runs through the 13 cm neck of a cut-open hourglass.",
    look_for: "the flow through the neck stays steady until the sand runs out, as Beverloo's law says and a liquid's would not; the bands draw down into a funnel and pile up again as a cone at the sand's friction angle.",
    view: View::Orbit {
        start: camera([-0.38, 0.85, 0.0], 2.5, -0.24, 0.1),
        rate: 0.034,
    },
    seconds: 11.5,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.0125;
const BASE: f64 = 0.06;
const BULB: f64 = 0.4;
const NECK: f64 = 0.065;
/// Wall angle of the funnel from the vertical (rad).
const FUNNEL: f64 = 35.0 * PI / 180.0;
/// Length over which the neck rounds into the funnel (m).
const ROUND: f64 = 0.03;
const HALF: f64 = 0.77;
const FILL: f64 = 0.66;
const BANDS: f64 = 9.0;
/// Shares of the sand that has run out between which the flow rate is fitted.
const EARLY: (f64, f64) = (0.1, 0.4);
const LATE: (f64, f64) = (0.5, 0.8);
/// Beverloo's coefficient for a flat-bottomed bin, 0.55 to 0.65.
const BEVERLOO: (f64, f64) = (0.55, 0.65);

struct Hourglass {
    sand: Sand,
    time: f64,
    /// Time and mass below the neck, both halves (kg).
    fallen: Vec<(f64, f64)>,
    total: f64,
}

/// Inner radius of the glass at height `y`.
fn profile(y: f64) -> f64 {
    funnel(y).min(BULB)
}

fn funnel(y: f64) -> f64 {
    let s = y - BASE - HALF;
    NECK + ((s * s + ROUND * ROUND).sqrt() - ROUND) * FUNNEL.tan()
}

fn material() -> GranularMaterial {
    GranularMaterial::dry_sand()
}

fn build() -> Result<Box<dyn Scene>> {
    let top = BASE + 2.0 * HALF;
    let reach = ((BULB as f32 + 0.02) / CELL).ceil() * CELL;
    let mut cfg = GranularConfig::new([-reach, BASE as f32, -reach], [reach, top as f32, 0.0])
        .with_mirror(2, 1);
    cfg.cell_size = CELL;
    cfg.max_particles = 1 << 19;
    let spacing = cfg.particle_spacing();
    let mut sand = Sand::new(cfg, material())?;
    let glass = SdfGrid::from_fn(
        [-reach - 0.05, BASE as f32 - 0.03, -reach - 0.05],
        [reach + 0.05, top as f32 + 0.03, 0.05],
        CELL,
        |p| {
            let r = f64::from(p.x).hypot(f64::from(p.z));
            let y = f64::from(p.y);
            ((BULB - r).min((funnel(y) - r) * FUNNEL.cos())) as f32
        },
    );
    let sdf = sand.world.add_sdf(glass)?;
    sand.world.set_colliders(&[
        Collider::new(ColliderShape::Grid { sdf }, [0.0; 3]).with_friction(0.3)
    ])?;
    let neck = BASE + HALF;
    let margin = 0.5 * f64::from(spacing);
    let grains = seeds(
        [-reach, neck as f32, -reach],
        [reach, (neck + FILL) as f32, 0.0],
        spacing,
        |p| {
            let inside = p.x.hypot(p.z) < profile(p.y) - margin;
            inside.then(|| (BANDS * (p.y - neck) / FILL) as u32 % 2)
        },
    );
    sand.world.spawn_particles(&grains)?;
    sand.read()?;
    let total = 2.0 * sand.grains.len() as f64 * sand.grain_mass();
    Ok(Box::new(Hourglass {
        sand,
        time: 0.0,
        fallen: vec![(0.0, 0.0)],
        total,
    }))
}

impl Hourglass {
    fn below(&self) -> f64 {
        let neck = (BASE + HALF) as f32;
        let n = self
            .sand
            .grains
            .iter()
            .filter(|g| g.position[1] < neck)
            .count();
        2.0 * n as f64 * self.sand.grain_mass()
    }

    /// Flow rate while the share of the sand below the neck is within `share` (kg/s).
    fn rate(&self, share: (f64, f64)) -> Option<f64> {
        let (t, m): (Vec<f64>, Vec<f64>) = self
            .fallen
            .iter()
            .filter(|(_, m)| (share.0..=share.1).contains(&(m / self.total)))
            .copied()
            .unzip();
        let done = self
            .fallen
            .last()
            .is_some_and(|l| l.1 / self.total > share.1);
        (done && t.len() > 3).then(|| slope(&t, &m))
    }

    /// `W / (rho sqrt(g) D^2.5)` of a flow rate `w`.
    fn coefficient(w: f64) -> f64 {
        let rho = f64::from(material().density);
        w / (rho * 9.81f64.sqrt() * (2.0 * NECK).powf(2.5))
    }

    /// Slope of the heap's flank (deg), fitted from one width of the falling jet off the axis,
    /// inside which the impact rounds the top, to a ring short of the foot or of the glass.
    fn heap_angle(&self) -> Option<f64> {
        let ring = 2.0 * f64::from(CELL);
        let low: Vec<[f32; 3]> = self
            .sand
            .grains
            .iter()
            .map(|g| g.position)
            .filter(|p| f64::from(p[1]) < BASE + HALF)
            .collect();
        let rings = (BULB / ring) as usize + 2;
        let profile = radial_profile(&low, [0.0, 0.0], BASE as f32, ring as f32, rings);
        let foot = profile.iter().position(|&h| h < 0.01).unwrap_or(rings) as f64 * ring;
        let (r, h): (Vec<f64>, Vec<f64>) = profile
            .iter()
            .enumerate()
            .map(|(i, &h)| ((i as f64 + 0.5) * ring, f64::from(h)))
            .filter(|(r, _)| *r > 2.0 * NECK && *r < foot.min(BULB) - ring)
            .unzip();
        (r.len() > 2).then(|| -slope(&r, &h).atan().to_degrees())
    }

    fn draw_glass(&self, canvas: &mut Canvas) {
        let glass = palette::mix(palette::STEEL, palette::SKY, 0.35);
        let rim = palette::mix(palette::SKY, Color32::WHITE, 0.55);
        let (rows, columns) = (72, 40);
        let top = BASE + 2.0 * HALF;
        let height = |j: usize| BASE + (top - BASE) * j as f64 / rows as f64;
        let mut points = Vec::new();
        for j in 0..=rows {
            for i in 0..=columns {
                let a = PI + PI * i as f64 / columns as f64;
                let r = profile(height(j)) + 0.006;
                points.push(Vec3::new(r * a.cos(), height(j), r * a.sin()));
            }
        }
        let mut faces = Vec::new();
        for j in 0..rows {
            for i in 0..columns {
                let k = j * (columns + 1) + i;
                faces.push([k, k + 1, k + columns + 2]);
                faces.push([k, k + columns + 2, k + columns + 1]);
            }
        }
        canvas.surface(&points, &faces, glass);
        for side in [-1.0, 1.0] {
            let edge: Vec<Vec3> = (0..=rows)
                .map(|j| Vec3::new(side * (profile(height(j)) + 0.008), height(j), 0.0))
                .collect();
            canvas.polyline(&edge, 0.008, rim);
        }
        let frame = palette::VIOLET;
        for y in [0.0, top] {
            canvas.cylinder(
                Vec3::new(0.0, y, 0.0),
                Vec3::new(0.0, y + BASE, 0.0),
                BULB + 0.1,
                frame,
            );
        }
        for a in [0.0, 0.5 * PI, PI] {
            let foot = Vec3::new(a.cos(), 0.0, -a.sin()) * (BULB + 0.05);
            canvas.cylinder(foot + Vec3::Y * BASE, foot + Vec3::Y * top, 0.018, frame);
        }
    }
}

impl Scene for Hourglass {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.sand.step(dt)?;
        self.time += dt;
        self.fallen.push((self.time, self.below()));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.draw_glass(canvas);
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                ..Default::default()
            },
        );
        let (_, m) = self.fallen[self.fallen.len() - 1];
        canvas.text(format!("through the neck {m:6.1} of {:.1} kg", self.total));
        if let Some(w) = self.rate(EARLY) {
            canvas.text(format!("flow, early      {w:6.2} kg/s"));
        }
        if let Some(w) = self.rate(LATE) {
            canvas.text(format!("flow, late       {w:6.2} kg/s"));
        }
        if self.time > 2.0
            && let Some(a) = self.heap_angle()
        {
            canvas.text(format!(
                "heap slope       {a:6.1} deg (friction angle {:.0})",
                material().friction_angle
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
        let early = self.rate(EARLY).unwrap_or(f64::NAN);
        let late = self.rate(LATE).unwrap_or(f64::NAN);
        let c = Self::coefficient(early);
        let phi = f64::from(material().friction_angle).to_radians();
        let funnel = (FUNNEL.tan() * phi.tan()).powf(-0.35);
        let angle = self.heap_angle().unwrap_or(f64::NAN);
        vec![
            Check::within(
                "late flow off the early flow",
                100.0 * (late / early - 1.0),
                10.0,
                "%",
            ),
            Check::at_least("Beverloo coefficient", c, BEVERLOO.0, ""),
            Check::at_most(
                "coefficient under Rose-Tanaka's cone",
                c,
                BEVERLOO.1 * funnel,
                "",
            ),
            Check::within(
                "flank, without the rounded top, off the friction angle",
                angle - f64::from(material().friction_angle),
                6.0,
                "deg",
            ),
        ]
    }
}
