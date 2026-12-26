use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand, UMBER, about_z, cone_slope, heights, seeds};
use molla_granular::measure::heap_slope;
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial};

pub const SPEC: Spec = Spec {
    name: "sand_avalanche",
    about: "A tray of dry sand tilts at 3 deg/s until the top layer slides off over the board at its lower end.",
    look_for: "the coloured columns stand still while the tray rises; once the slope passes the sand's friction angle the top layer slides off over the board and builds a heap at its own angle.",
    view: View::Orbit {
        start: camera([-0.75, 0.88, 0.2], 2.9, 0.1, 0.12),
        rate: -0.025,
    },
    seconds: 13.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.0165;
const WIDTH: f32 = 0.4;
const LENGTH: f64 = 1.6;
const LAYER: f64 = 0.12;
/// Lower edge of the tray's top face, about which it turns.
const PIVOT: Vec3 = Vec3::new(0.0, 0.5, 0.0);
const START: f64 = 16.0;
const RATE: f64 = 3.0;
const STOP: f64 = 41.0;
const PLATE: f64 = 0.04;
/// Half thickness of the board that holds the layer at the lower edge (m).
const TOE: f64 = 0.025;
/// Mean downhill speed of the upper layer that counts as an avalanche (m/s).
const LET_GO: f64 = 0.05;

struct Avalanche {
    sand: Sand,
    time: f64,
    /// Tilt (deg) at which the layer let go.
    onset: Option<f64>,
    speed: f64,
}

fn material() -> GranularMaterial {
    GranularMaterial::dry_sand()
}

/// Tilt (rad) and tilt rate (rad/s) at time `t`.
fn tilt(t: f64) -> (f64, f64) {
    let angle = START + RATE * t;
    if angle < STOP {
        (angle.to_radians(), RATE.to_radians())
    } else {
        (STOP.to_radians(), 0.0)
    }
}

/// Uphill and outward unit vectors of the tray's top face.
fn axes(angle: f64) -> (Vec3, Vec3) {
    let (s, c) = angle.sin_cos();
    (Vec3::new(-c, s, 0.0), Vec3::new(s, c, 0.0))
}

/// Centre and half extents of the tray's bed, head board and toe board.
fn boards(angle: f64) -> [(Vec3, Vec3); 3] {
    let (up, out) = axes(angle);
    [
        (
            PIVOT + up * (0.5 * LENGTH + PLATE) - out * PLATE,
            Vec3::new(0.5 * LENGTH + PLATE, PLATE, 0.6),
        ),
        (
            PIVOT + up * (LENGTH + PLATE) + out * (0.75 * LAYER),
            Vec3::new(PLATE, 0.75 * LAYER, 0.6),
        ),
        (
            PIVOT - up * TOE + out * (0.5 * LAYER - PLATE),
            Vec3::new(TOE, 0.5 * LAYER + PLATE, 0.6),
        ),
    ]
}

fn colliders(t: f64) -> [Collider; 3] {
    let (angle, rate) = tilt(t);
    boards(angle).map(|(centre, half)| {
        let v = Vec3::new(0.0, 0.0, -rate).cross(centre - PIVOT);
        Collider::new(
            ColliderShape::Box {
                half_extents: half.to_array().map(|x| x as f32),
            },
            centre.to_array().map(|x| x as f32),
        )
        .with_rotation(about_z(-angle))
        .with_velocity(v.to_array().map(|x| x as f32), [0.0, 0.0, -rate as f32])
        .with_friction(1.0)
    })
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([-1.7, 0.0, 0.0], [1.0, 1.9, WIDTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.8;
    cfg.max_particles = 1 << 18;
    let spacing = cfg.particle_spacing();
    let mut sand = Sand::new(cfg, material())?;
    let (up, out) = axes(tilt(0.0).0);
    let grains = seeds([-1.7, 0.0, 0.0], [0.2, 1.9, WIDTH], spacing, |p| {
        let r = p - PIVOT;
        let (s, n) = (r.dot(up), r.dot(out));
        (n > 0.0 && n < LAYER && s > 0.0 && s < LENGTH).then(|| (8.0 * s / LENGTH) as u32 % 2)
    });
    sand.world.spawn_particles(&grains)?;
    let held = colliders(0.0).map(|c| c.with_velocity([0.0; 3], [0.0; 3]));
    sand.world.set_colliders(&held)?;
    for _ in 0..30 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    Ok(Box::new(Avalanche {
        sand,
        time: 0.0,
        onset: None,
        speed: 0.0,
    }))
}

impl Avalanche {
    /// Mean downhill speed of the top fifth of the layer over the upper half of the tray.
    fn downhill(&self) -> f64 {
        let (up, out) = axes(tilt(self.time).0);
        let (mut sum, mut n) = (0.0, 0usize);
        for g in &self.sand.grains {
            let r = crate::harness::water::point(g.position) - PIVOT;
            let (s, h) = (r.dot(up) / LENGTH, r.dot(out) / LAYER);
            if (0.45..0.85).contains(&s) && (0.75..1.2).contains(&h) {
                sum -= crate::harness::water::point(g.velocity).dot(up);
                n += 1;
            }
        }
        sum / n.max(1) as f64
    }

    /// Slope of the outer flank of the heap on the floor (deg).
    fn heap_angle(&self) -> Option<f64> {
        let low: Vec<[f32; 3]> = self
            .sand
            .grains
            .iter()
            .map(|g| g.position)
            .filter(|p| p[0] > 0.05 && f64::from(p[1]) < PIVOT.y)
            .collect();
        let bin = 2.0 * CELL;
        let all = heights(&low, 0.05, 1.0, bin, 40);
        let peak = (0..all.len()).max_by(|&a, &b| all[a].total_cmp(&all[b]))?;
        heap_slope(&all[peak..], bin, bin, 0.2, 0.8).map(|h| f64::from(h.angle_deg))
    }
}

impl Scene for Avalanche {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.sand.world.set_colliders(&colliders(self.time))?;
        self.sand.step(dt)?;
        self.time += dt;
        let before = self.speed;
        self.speed = self.downhill();
        if self.onset.is_none() && self.speed > LET_GO {
            let part = (LET_GO - before) / (self.speed - before);
            let t = self.time - dt * (1.0 - part.clamp(0.0, 1.0));
            self.onset = Some(tilt(t).0.to_degrees());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let angle = tilt(self.time).0;
        let z = f64::from(WIDTH);
        let turn = Quat::from_rotation_z(-angle);
        for (centre, half) in boards(angle) {
            canvas.cuboid(
                Transform::new(centre + Vec3::Z * (0.5 * z), turn),
                Vec3::new(half.x, half.y, 0.5 * z),
                palette::TEAL,
            );
        }
        let glass = palette::mix(palette::STEEL, palette::SKY, 0.35);
        canvas.cuboid(
            Transform::from_translation(Vec3::new(-0.35, 0.93, -0.015)),
            Vec3::new(1.4, 0.93, 0.012),
            glass,
        );
        canvas.cylinder(
            PIVOT + Vec3::new(0.0, -PLATE, -0.03),
            PIVOT + Vec3::new(0.0, -PLATE, z + 0.03),
            0.025,
            palette::STEEL,
        );
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, 0.5 * PIVOT.y - 0.02, z + 0.03)),
            Vec3::new(0.018, 0.5 * PIVOT.y - 0.02, 0.012),
            palette::STEEL,
        );
        self.sand.draw_grains(
            canvas,
            GrainView {
                eye: SPEC.view.eye(self.time),
                colors: &[palette::SAND, UMBER],
                hidden: &[[1, 0], [2, 0]],
                mirror: false,
            },
        );
        canvas.text(format!("tilt        {:5.1} deg", angle.to_degrees()));
        canvas.text(format!("layer speed {:5.2} m/s", self.speed));
        if let Some(a) = self.onset {
            canvas.text(format!(
                "slides off at {a:3.1} deg ({:.0} to {:.1} in theory)",
                material().friction_angle,
                cone_slope(f64::from(material().friction_angle))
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
        let phi = f64::from(material().friction_angle);
        let onset = self.onset.unwrap_or(f64::NAN);
        let heap = self.heap_angle().unwrap_or(f64::NAN);
        vec![
            Check::at_least("layer lets go above the friction angle", onset, phi, "deg"),
            Check::at_most(
                "and by the cone's plane-strain slope",
                onset,
                cone_slope(phi) + 2.0,
                "deg",
            ),
            Check::at_most(
                "heap slope off the friction angle",
                (heap - phi).abs(),
                6.0,
                "deg",
            ),
        ]
    }
}
