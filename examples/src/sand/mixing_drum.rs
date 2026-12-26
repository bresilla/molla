use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand, UMBER, about_z, cone_slope, seeds, slope};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, SdfGrid};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "mixing_drum",
    about: "A driven 1 m drum folds two halves of coloured sand into each other, simulated on the GPU.",
    look_for: "the bed climbs the wall, then a thin layer keeps sliding down a straight surface at the sand's friction angle; the two colours wind into stripes and the Lacey mixing index climbs.",
    view: View::Orbit {
        start: camera([-0.2, 0.62, 0.12], 1.8, 0.3, 0.1),
        rate: -0.03,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.0125;
const RADIUS: f64 = 0.5;
const DEPTH: f32 = 0.2;
const CENTRE: Vec3 = Vec3::new(0.0, 0.64, 0.0);
const SPIN: f64 = 1.0;
/// Height of the level bed over the drum's lowest point.
const FILL: f64 = 0.46;
/// Edge of the square cells the mixing index is taken over (m).
const PATCH: f64 = 0.05;
/// Time after which the slope and the torque are averaged (s).
const STEADY: f64 = 5.0;

/// One frame's surface slope (deg), drum torque and sand weight moment (N m).
struct Reading {
    slope: f64,
    torque: f64,
    moment: f64,
}

struct Drum {
    sand: Sand,
    shape: ColliderShape,
    time: f64,
    start_index: f64,
    index: f64,
    readings: Vec<Reading>,
}

fn material() -> GranularMaterial {
    GranularMaterial::dry_sand()
}

impl Drum {
    /// The drum at `time`, turning clockwise as seen from the front.
    fn collider(&self) -> Collider {
        Collider::new(self.shape, CENTRE.to_array().map(|x| x as f32))
            .with_rotation(about_z(-SPIN * self.time))
            .with_velocity([0.0; 3], [0.0, 0.0, -SPIN as f32])
            .with_friction(0.9)
    }

    /// Lacey's mixing index of the two tags over square patches: 0 apart, 1 as random.
    fn lacey(&self) -> f64 {
        let n = (2.0 * RADIUS / PATCH).ceil() as usize + 1;
        let mut cells = vec![[0.0f64; 2]; n * n];
        for g in &self.sand.grains {
            let x = (f64::from(g.position[0]) - CENTRE.x + RADIUS) / PATCH;
            let y = (f64::from(g.position[1]) - CENTRE.y + RADIUS) / PATCH;
            if x >= 0.0 && y >= 0.0 && (x as usize) < n && (y as usize) < n {
                cells[y as usize * n + x as usize][g.tag as usize] += 1.0;
            }
        }
        let total: f64 = cells.iter().map(|c| c[0] + c[1]).sum();
        let p = cells.iter().map(|c| c[1]).sum::<f64>() / total;
        let used: Vec<_> = cells.iter().filter(|c| c[0] + c[1] > 200.0).collect();
        let weight: f64 = used.iter().map(|c| c[0] + c[1]).sum();
        let variance = used
            .iter()
            .map(|c| {
                let m = c[0] + c[1];
                m * (c[1] / m - p).powi(2)
            })
            .sum::<f64>()
            / weight;
        let apart = p * (1.0 - p);
        let random = apart * used.len() as f64 / weight;
        (apart - variance) / (apart - random)
    }

    /// Slope of the free surface over the middle half of its chord (deg).
    fn surface(&self) -> f64 {
        let bin = 2.0 * f64::from(CELL);
        let n = (RADIUS / bin) as usize;
        let mut top = vec![f64::NEG_INFINITY; n];
        for g in &self.sand.grains {
            let i = (f64::from(g.position[0]) - CENTRE.x + 0.5 * RADIUS) / bin;
            if i >= 0.0 && (i as usize) < n {
                top[i as usize] = top[i as usize].max(f64::from(g.position[1]));
            }
        }
        let x: Vec<f64> = (0..n).map(|i| i as f64 * bin).collect();
        slope(&x, &top).abs().atan().to_degrees()
    }

    fn mean(&self, f: impl Fn(&Reading) -> f64) -> f64 {
        let skip = (STEADY * 30.0) as usize;
        let tail = self.readings.get(skip..).unwrap_or(&[]);
        tail.iter().map(f).sum::<f64>() / tail.len() as f64
    }

    fn draw_drum(&self, canvas: &mut Canvas) {
        let turn = -SPIN * self.time;
        let depth = f64::from(DEPTH);
        let segments = 72;
        let at = |i: usize, r: f64, z: f64| {
            let a = turn + TAU * i as f64 / segments as f64;
            CENTRE + Vec3::new(r * a.cos(), r * a.sin(), z)
        };
        let (inner, outer) = (RADIUS + 0.004, RADIUS + 0.035);
        for i in 0..segments {
            let shell = if i % 12 < 6 {
                palette::TEAL
            } else {
                palette::IVORY
            };
            let (z0, z1) = (-0.02, depth + 0.004);
            let mid = at(i, 0.5 * (inner + outer), 0.5 * depth);
            for (a, b) in [
                ((inner, z0), (inner, z1)),
                ((outer, z0), (outer, z1)),
                ((inner, z1), (outer, z1)),
                ((inner, z0), (outer, z0)),
            ] {
                canvas.quad(
                    [
                        at(i, a.0, a.1),
                        at(i, b.0, b.1),
                        at(i + 1, b.0, b.1),
                        at(i + 1, a.0, a.1),
                    ],
                    mid,
                    shell,
                );
            }
        }
        let plate = palette::mix(palette::STEEL, palette::SKY, 0.35);
        canvas.cylinder(
            CENTRE - Vec3::Z * 0.03,
            CENTRE - Vec3::Z * 0.006,
            RADIUS + 0.03,
            plate,
        );
        for k in 0..6 {
            let a = turn + TAU * k as f64 / 6.0;
            let arm = Vec3::new(a.cos(), a.sin(), 0.0);
            canvas.cuboid(
                Transform::new(
                    CENTRE + arm * (0.55 * RADIUS) - Vec3::Z * 0.005,
                    Quat::from_rotation_z(a),
                ),
                Vec3::new(0.42 * RADIUS, 0.007, 0.003),
                palette::mix(plate, Color32::WHITE, 0.25),
            );
        }
        for side in [-1.0, 1.0] {
            let a: f64 = side * 0.6;
            let r = 0.055;
            let axle = CENTRE + Vec3::new(a.sin(), -a.cos(), 0.0) * (outer + r);
            canvas.cylinder(
                axle - Vec3::Z * 0.03,
                axle + Vec3::Z * (depth + 0.03),
                r,
                palette::AMBER,
            );
            canvas.cuboid(
                Transform::from_translation(Vec3::new(axle.x, 0.5 * axle.y, -0.05)),
                Vec3::new(0.03, 0.5 * axle.y, 0.015),
                palette::GRAPHITE,
            );
        }
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, 0.015, 0.5 * depth)),
            Vec3::new(0.55, 0.015, 0.5 * depth + 0.08),
            palette::VIOLET,
        );
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let reach = (RADIUS + 0.02) as f32;
    let (cx, cy) = (CENTRE.x as f32, CENTRE.y as f32);
    let mut cfg = GranularConfig::new(
        [cx - reach, cy - reach, 0.0],
        [cx + reach, cy + reach, DEPTH],
    );
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.0;
    cfg.max_particles = 1 << 19;
    let spacing = cfg.particle_spacing();
    let mut sand = Sand::new(cfg, material())?;
    let box_half = 1.6 * RADIUS as f32;
    let drum = SdfGrid::from_fn(
        [-box_half, -box_half, -0.06],
        [box_half, box_half, DEPTH + 0.06],
        CELL,
        |p| RADIUS as f32 - p.x.hypot(p.y),
    );
    let sdf = sand.world.add_sdf(drum)?;
    let margin = 0.5 * f64::from(spacing);
    let grains = seeds(
        [cx - reach, cy - reach, 0.0],
        [cx + reach, cy + reach, DEPTH],
        spacing,
        |p| {
            let r = p - CENTRE;
            let inside = r.x.hypot(r.y) < RADIUS - margin && r.y < FILL - RADIUS;
            inside.then_some(u32::from(r.x > 0.0))
        },
    );
    sand.world.spawn_particles(&grains)?;
    sand.read()?;
    let mut scene = Drum {
        sand,
        shape: ColliderShape::Grid { sdf },
        time: 0.0,
        start_index: 0.0,
        index: 0.0,
        readings: Vec::new(),
    };
    scene.start_index = scene.lacey();
    scene.index = scene.start_index;
    Ok(Box::new(scene))
}

impl Scene for Drum {
    fn step(&mut self, dt: f64) -> Result<()> {
        let collider = self.collider();
        self.sand.world.set_colliders(&[collider])?;
        self.sand.step(dt)?;
        self.time += dt;
        self.index = self.lacey();
        let torque = f64::from(self.sand.world.read_wrenches()?[0].torque[2]);
        let lever: f64 = self
            .sand
            .grains
            .iter()
            .map(|g| f64::from(g.position[0]) - CENTRE.x)
            .sum();
        self.readings.push(Reading {
            slope: self.surface(),
            torque,
            moment: -lever * self.sand.grain_mass() * 9.81,
        });
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.draw_drum(canvas);
        self.sand.draw_grains(
            canvas,
            GrainView {
                eye: SPEC.view.eye(self.time),
                colors: &[palette::SAND, UMBER],
                hidden: &[[2, 0]],
                mirror: false,
            },
        );
        canvas.text(format!("turns         {:5.2}", SPIN * self.time / TAU));
        canvas.text(format!("mixing index  {:5.2}", self.index));
        if let Some(r) = self.readings.last() {
            canvas.text(format!("surface slope {:5.1} deg", r.slope));
            canvas.text(format!("drum torque   {:5.0} N m", r.torque.abs()));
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
        let phi = f64::from(material().friction_angle);
        let slope = self.mean(|r| r.slope);
        let torque = self.mean(|r| r.torque);
        let moment = self.mean(|r| r.moment);
        vec![
            Check::at_least("mean surface slope", slope, phi - 3.0, "deg"),
            Check::at_most("mean surface slope", slope, cone_slope(phi) + 3.0, "deg"),
            Check::at_most(
                "drum torque off the bed's weight moment",
                100.0 * (torque.abs() / moment.abs() - 1.0).abs(),
                5.0,
                "%",
            ),
            Check::at_most("mixing index at the start", self.start_index, 0.1, ""),
            Check::at_least("mixing index at the end", self.index, 0.6, ""),
        ]
    }
}
