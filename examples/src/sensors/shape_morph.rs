use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, FULL, Sheet};
use molla_geometry::mass_properties::collider_mass_properties;
use molla_geometry::{SdfGrid, marching_cubes};
use molla_sim::runtime::ColliderDesc;
use molla_sim::{ColliderMass, TriMesh};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "shape_morph",
    about: "A distance field morphs through seven solids while a moving plane cuts it in two.",
    look_for: "the solid twists, rounds into a ball, opens into a ring and stretches into a chain link; the plane slides through it, the upper half lifts off, and the bands on the cut follow the distance to the surface; the measured volume stays on the closed-form curve.",
    view: View::Orbit {
        start: camera([0.0, 0.9, 0.0], 5.0, 0.6, 0.34),
        rate: 0.05,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Centre of the floating solid.
const CENTRE: Vec3 = Vec3::new(0.0, 0.98, 0.0);
/// Half size of the sampled box, sample spacing and gap opened between the two halves (m).
const HALF: Vec3 = Vec3::new(0.95, 0.72, 0.72);
const CELL: f64 = 0.02;
/// Sample spacing of the drawn section.
const FINE: f64 = 0.0125;
const LIFT: f64 = 0.34;
/// Spacing of the drawn distance bands (m).
const BAND: f64 = 0.05;
const IMAGE: (usize, usize) = (FULL.0, 560);

/// A solid whose volume is known in closed form.
#[derive(Clone, Copy)]
enum Solid {
    /// Box `core` (half extents) grown by `round` and twisted `twist` rad/m about y.
    Block { core: Vec3, round: f64, twist: f64 },
    /// Tube of radius `tube` around an oval of end radius `ring` and straight sides `length`.
    Link { ring: f64, tube: f64, length: f64 },
}

fn mix(a: f64, b: f64, s: f64) -> f64 {
    a + (b - a) * s
}

/// Area of the union of two discs of radius `r` whose centres are `gap` apart.
fn two_discs(r: f64, gap: f64) -> f64 {
    if gap >= 2.0 * r {
        return 2.0 * PI * r * r;
    }
    let lens = 2.0 * r * r * (0.5 * gap / r).acos() - 0.5 * gap * (4.0 * r * r - gap * gap).sqrt();
    2.0 * PI * r * r - lens
}

impl Solid {
    /// Morph sequence: keyframes joined by eased interpolation inside one family; the ball is
    /// in both families.
    fn at(t: f64) -> Self {
        let ball = 0.42;
        let core = Vec3::new(0.30, 0.38, 0.22);
        let blocks = [
            (0.0, core, 0.06, 0.0),
            (2.2, core, 0.06, 2.6),
            (4.4, Vec3::ZERO, ball, 0.0),
        ];
        let links = [
            (4.6, 0.0, ball, 0.0),
            (7.2, 0.44, 0.17, 0.0),
            (9.6, 0.36, 0.17, 0.62),
            (12.0, 0.0, 0.24, 0.8),
            (14.0, 0.0, ball, 0.0),
        ];
        let ease = |a: f64, b: f64| {
            let s = ((t - a) / (b - a)).clamp(0.0, 1.0);
            s * s * (3.0 - 2.0 * s)
        };
        if !(4.5..=14.0).contains(&t) {
            let t = if t > 14.0 { 4.4 - (t - 14.0) * 2.1 } else { t };
            let k = usize::from(t > blocks[1].0);
            let (a, b) = (blocks[k], blocks[k + 1]);
            let s = ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
            let s = s * s * (3.0 - 2.0 * s);
            return Self::Block {
                core: a.1.lerp(b.1, s),
                round: mix(a.2, b.2, s),
                twist: mix(a.3, b.3, s),
            };
        }
        let k = (0..links.len() - 1)
            .rev()
            .find(|&k| t >= links[k].0)
            .unwrap_or(0);
        let (a, b) = (links[k], links[k + 1]);
        let s = ease(a.0, b.0);
        Self::Link {
            ring: mix(a.1, b.1, s),
            tube: mix(a.2, b.2, s),
            length: mix(a.3, b.3, s),
        }
    }

    /// Signed field with the solid as its negative set: the exact distance outside of an
    /// untwisted solid.
    fn field(&self, p: Vec3) -> f64 {
        match *self {
            Self::Block { core, round, twist } => {
                let (s, c) = (-twist * p.y).sin_cos();
                let q = Vec3::new(c * p.x + s * p.z, p.y, c * p.z - s * p.x).abs() - core;
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - round
            }
            Self::Link { ring, tube, length } => {
                let x = (p.x.abs() - 0.5 * length).max(0.0);
                (x.hypot(p.y) - ring).hypot(p.z) - tube
            }
        }
    }

    /// Closed-form volume; a twist preserves it.
    fn volume(&self) -> f64 {
        match *self {
            Self::Block { core, round: r, .. } => {
                let (a, b, c) = (2.0 * core.x, 2.0 * core.y, 2.0 * core.z);
                a * b * c
                    + 2.0 * (a * b + b * c + c * a) * r
                    + PI * (a + b + c) * r * r
                    + 4.0 / 3.0 * PI * r.powi(3)
            }
            Self::Link { ring, tube, length } => {
                let ends = if ring >= tube {
                    2.0 * PI * PI * ring * tube * tube
                } else {
                    let h = (tube * tube - ring * ring).sqrt();
                    2.0 / 3.0 * PI * (2.0 * tube * tube + ring * ring) * h
                        + PI * tube * tube * ring * (PI + 2.0 * (ring / h).atan())
                };
                ends + length * two_discs(tube, 2.0 * ring)
            }
        }
    }

    /// Radius while the solid is a plain ball.
    fn ball(&self) -> Option<f64> {
        match *self {
            Self::Block { core, round, .. } if core == Vec3::ZERO => Some(round),
            Self::Link { ring, tube, length } if ring == 0.0 && length == 0.0 => Some(tube),
            _ => None,
        }
    }

    fn name(&self) -> &'static str {
        match *self {
            Self::Block { core, .. } if core.length() < 0.02 => "ball",
            Self::Block { twist, .. } if twist > 0.05 => "twisted rounded box",
            Self::Block { .. } => "rounded box",
            Self::Link { ring, length, .. } if ring < 0.01 && length < 0.01 => "ball",
            Self::Link { ring, .. } if ring < 0.01 => "capsule",
            Self::Link { ring, tube, .. } if ring < tube => "closed ring",
            Self::Link { length, .. } if length > 0.01 => "chain link",
            Self::Link { .. } => "ring",
        }
    }
}

/// Height of the cutting plane above the solid's centre.
fn plane(t: f64) -> f64 {
    0.30 * (TAU * t / 5.3 + 0.4).sin()
}

/// Triangles with smooth normals and colours.
struct Half {
    faces: Vec<([Vec3; 3], [Vec3; 3], Color32)>,
    volume: f64,
}

struct Morph {
    time: f64,
    solid: Solid,
    halves: [Half; 2],
    whole: f64,
    engine: f64,
    history: Vec<(f64, f64, f64)>,
    worst_volume: f64,
    worst_engine: f64,
    worst_split: f64,
    worst_cap: f64,
    balls: usize,
    seen: std::collections::BTreeSet<&'static str>,
}

/// Marching cubes of `field` over the sampled box around the origin.
fn extract(field: impl Fn(Vec3) -> f64) -> TriMesh {
    let count = |half: f64| (2.0 * half / CELL).round() as u32 + 1;
    let (nx, ny, nz) = (count(HALF.x), count(HALF.y), count(HALF.z));
    let mut data = Vec::with_capacity((nx * ny * nz) as usize);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                data.push(field(Vec3::new(x.into(), y.into(), z.into()) * CELL - HALF));
            }
        }
    }
    marching_cubes(
        &SdfGrid {
            nx,
            ny,
            nz,
            origin: -HALF,
            cell_size: CELL,
            data,
        },
        0.0,
    )
}

fn corners(mesh: &TriMesh) -> impl Iterator<Item = [Vec3; 3]> {
    mesh.indices
        .iter()
        .map(|t| t.map(|i| mesh.vertices[i as usize]))
}

/// Volume enclosed by a closed surface, by the divergence theorem.
fn enclosed(triangles: impl Iterator<Item = [Vec3; 3]>) -> f64 {
    triangles
        .map(|[a, b, c]| a.dot(b.cross(c)) / 6.0)
        .sum::<f64>()
        .abs()
}

/// Part of a triangle where `values`, linear between its corners, is negative.
fn clip(p: [Vec3; 3], values: [f64; 3]) -> Vec<[Vec3; 3]> {
    let mut rim: Vec<Vec3> = Vec::with_capacity(4);
    for i in 0..3 {
        let j = (i + 1) % 3;
        if values[i] < 0.0 {
            rim.push(p[i]);
        }
        if (values[i] < 0.0) != (values[j] < 0.0) {
            rim.push(p[i].lerp(p[j], values[i] / (values[i] - values[j])));
        }
    }
    (2..rim.len())
        .map(|k| [rim[0], rim[k - 1], rim[k]])
        .collect()
}

/// Triangles covering the section of `solid` at height `cut`.
fn section(solid: &Solid, cut: f64) -> Vec<[Vec3; 3]> {
    let (nx, nz) = (
        (2.0 * HALF.x / FINE) as usize,
        (2.0 * HALF.z / FINE) as usize,
    );
    let at =
        |i: usize, k: usize| Vec3::new(i as f64 * FINE - HALF.x, cut, k as f64 * FINE - HALF.z);
    let values: Vec<f64> = (0..=nz)
        .flat_map(|k| (0..=nx).map(move |i| (i, k)))
        .map(|(i, k)| solid.field(at(i, k)))
        .collect();
    let value = |i: usize, k: usize| values[k * (nx + 1) + i];
    let mut cap = Vec::new();
    for (i, k) in (0..nz).flat_map(|k| (0..nx).map(move |i| (i, k))) {
        for t in [
            [(i, k), (i, k + 1), (i + 1, k)],
            [(i + 1, k), (i, k + 1), (i + 1, k + 1)],
        ] {
            cap.extend(clip(t.map(|(i, k)| at(i, k)), t.map(|(i, k)| value(i, k))));
        }
    }
    cap
}

/// Volume of the part of a ball of radius `r` below height `cut` over its centre.
fn ball_below(r: f64, cut: f64) -> f64 {
    let h = (cut + r).clamp(0.0, 2.0 * r);
    PI * h * h * (3.0 * r - h) / 3.0
}

/// Bands of equal distance to the surface in two alternating tones.
fn bands(distance: f64) -> Color32 {
    let base = if distance < 0.0 {
        palette::mix(palette::AMBER, palette::CORAL, -distance / 0.25)
    } else {
        palette::mix(
            Color32::from_rgb(52, 112, 146),
            Color32::from_rgb(20, 30, 46),
            distance / 0.45,
        )
    };
    if (distance / BAND).rem_euclid(2.0) < 1.0 {
        base
    } else {
        palette::mix(base, panel::EMPTY, 0.3)
    }
}

impl Morph {
    fn at(time: f64) -> Result<Self> {
        let mut morph = Self {
            time,
            solid: Solid::at(time),
            halves: [(); 2].map(|()| Half {
                faces: Vec::new(),
                volume: 0.0,
            }),
            whole: 0.0,
            engine: 0.0,
            history: Vec::new(),
            worst_volume: 0.0,
            worst_engine: 0.0,
            worst_split: 0.0,
            worst_cap: 0.0,
            balls: 0,
            seen: Default::default(),
        };
        morph.sculpt()?;
        Ok(morph)
    }

    /// Mesh the whole solid and its two halves, and measure them.
    fn sculpt(&mut self) -> Result<()> {
        let solid = Solid::at(self.time);
        let cut = plane(self.time);
        self.solid = solid;
        self.seen.insert(solid.name());
        let mesh = extract(|p| solid.field(p));
        self.whole = enclosed(corners(&mesh));
        let cap = section(&solid, cut);
        let origin = Vec3::Y * cut;
        for (side, half) in [1.0, -1.0].into_iter().zip(&mut self.halves) {
            let outer: Vec<[Vec3; 3]> = corners(&mesh)
                .flat_map(|t| clip(t, t.map(|p| side * (p.y - cut))))
                .collect();
            half.volume = enclosed(outer.iter().map(|t| t.map(|p| p - origin)));
            half.faces = outer
                .into_iter()
                .map(|p| paint(&solid, p, side))
                .chain(cap.iter().map(|&p| {
                    let depth = solid.field((p[0] + p[1] + p[2]) / 3.0);
                    (p, [Vec3::Y * side; 3], bands(depth.min(-1e-9)))
                }))
                .collect();
        }
        if let Some(radius) = solid.ball() {
            let below = ball_below(radius, cut);
            self.worst_cap = self
                .worst_cap
                .max((self.halves[0].volume / below - 1.0).abs());
            self.balls += 1;
        }
        let mut desc = ColliderDesc::new(ColliderGeometry::TriMesh(mesh));
        desc.mass = ColliderMass::Density(1000.0);
        self.engine = collider_mass_properties(&desc)?.mass;
        let truth = solid.volume();
        let off = |v: f64| (v / truth - 1.0).abs();
        self.worst_volume = self.worst_volume.max(off(self.whole));
        self.worst_engine = self.worst_engine.max(off(self.engine / 1000.0));
        self.worst_split = self
            .worst_split
            .max(off(self.halves[0].volume + self.halves[1].volume));
        self.history.push((self.time, truth, self.whole));
        Ok(())
    }

    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(196, 206, 222);
        let mut sheet = Sheet::default();

        // Distance field on the cutting plane
        let (w, h) = IMAGE;
        let cut = plane(self.time);
        let scale = 2.0 * HALF.x / w as f64;
        let distance: Vec<f64> = (0..w * h)
            .map(|i| {
                let x = ((i % w) as f64 + 0.5) * scale - HALF.x;
                let z = ((i / w) as f64 + 0.5 - 0.5 * h as f64) * scale;
                self.solid.field(Vec3::new(x, cut, z))
            })
            .collect();
        let inside = |i: usize| distance[i] < 0.0;
        let pixels: Vec<Color32> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let outline = (x > 0 && inside(i) != inside(i - 1))
                    || (x + 1 < w && inside(i) != inside(i + 1))
                    || (y > 0 && inside(i) != inside(i - w))
                    || (y + 1 < h && inside(i) != inside(i + w));
                if outline {
                    Color32::WHITE
                } else {
                    bands(distance[i])
                }
            })
            .collect();
        sheet.image(Area(0, 0, w, h), (w, h), &pixels);
        sheet.text(
            12,
            10,
            format!("{}, cut at {:+.2} m", self.solid.name(), cut),
            Color32::WHITE,
        );
        sheet.text(12, h - 28, "one band = 5 cm of distance", ink);

        // Volume over time
        let area = Area(70, 640, 828, 270);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 0.5),
            x_ticks: &[0.0, 4.0, 8.0, 12.0, 16.0],
            y_ticks: &[0.0, 0.1, 0.2, 0.3, 0.4],
        };
        let map = sheet.axes(area, &axes);
        let grey = Color32::from_rgb(92, 104, 124);
        sheet.curve(
            area,
            &map,
            self.history.iter().map(|h| (h.0, h.1)),
            7.0,
            grey,
        );
        sheet.curve(
            area,
            &map,
            self.history.iter().map(|h| (h.0, h.2)),
            2.0,
            palette::AMBER,
        );
        sheet.text(70, 606, "volume of the mesh (m3)", palette::AMBER);
        sheet.text(330, 606, "closed form", Color32::from_rgb(140, 152, 172));
        sheet.into_panel("distance field on the cutting plane")
    }
}

/// Outer triangle with the field's normals and the colour of its half.
fn paint(solid: &Solid, p: [Vec3; 3], side: f64) -> ([Vec3; 3], [Vec3; 3], Color32) {
    let normal = |q: Vec3| {
        let h = 1e-4;
        let d = |e: Vec3| solid.field(q + e * h) - solid.field(q - e * h);
        Vec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize_or(Vec3::Y)
    };
    let colour = if side > 0.0 {
        palette::TEAL
    } else {
        palette::SKY
    };
    (p, p.map(normal), colour)
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(Morph::at(0.0)?))
}

impl Scene for Morph {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        self.sculpt()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.cylinder(Vec3::ZERO, Vec3::Y * 0.05, 0.75, palette::GRAPHITE);
        canvas.cylinder(Vec3::Y * 0.05, Vec3::Y * 0.08, 0.6, palette::STEEL);
        let gap = LIFT * (0.5 * self.time).min(1.0);
        for (half, lift) in self.halves.iter().zip([0.0, gap]) {
            let at = CENTRE + Vec3::Y * lift;
            for (p, n, colour) in &half.faces {
                canvas.smooth(p.map(|p| p + at), *n, *colour);
            }
        }

        // Frame of the cutting plane
        let y = CENTRE.y + plane(self.time) + 0.5 * gap;
        let ring: Vec<Vec3> = [
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
        ]
        .map(|(x, z)| Vec3::new(1.05 * x, y, 0.8 * z))
        .to_vec();
        for pair in ring.windows(2) {
            canvas.beam(pair[0], pair[1], 0.008, palette::CORAL);
        }
        let truth = self.solid.volume();
        canvas.reserve(["solid        twisted rounded box"]);
        canvas.text(format!("solid        {}", self.solid.name()));
        canvas.text(format!("closed form  {:8.5} m3", truth));
        canvas.text(format!("mesh         {:8.5} m3", self.whole));
        let sum = self.halves[0].volume + self.halves[1].volume;
        canvas.text(format!("two halves   {sum:8.5} m3"));
        canvas.panel(self.sheet());
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.whole.is_finite() && self.engine.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most(
                "worst mesh volume off the closed form",
                100.0 * self.worst_volume,
                0.5,
                "%",
            ),
            Check::at_most(
                "worst engine mass off density x volume",
                100.0 * self.worst_engine,
                0.5,
                "%",
            ),
            Check::at_most(
                "worst sum of the two halves off the closed form",
                100.0 * self.worst_split,
                0.5,
                "%",
            ),
            Check::at_most(
                "worst ball segment off its closed form",
                100.0 * self.worst_cap,
                1.0,
                "%",
            ),
            Check::at_least("cuts through the ball compared", self.balls as f64, 5.0, ""),
            Check::at_least("solids passed through", self.seen.len() as f64, 7.0, ""),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Midpoint-rule volume of the negative set on a grid tilted against its flat faces.
    fn counted(solid: Solid) -> f64 {
        let n = 160;
        let cell = 2.0 / f64::from(n);
        let at = |i: i32| (f64::from(i) + 0.5) * cell - 1.0;
        let tilt = Quat::from_rotation_y(0.7) * Quat::from_rotation_x(0.4);
        let mut inside = 0_u32;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let p = tilt * Vec3::new(at(i), at(j), at(k));
                    inside += u32::from(solid.field(p) < 0.0);
                }
            }
        }
        f64::from(inside) * cell.powi(3)
    }

    #[test]
    fn closed_form_volumes_match_a_voxel_count() {
        for t in [
            0.0, 1.5, 3.3, 4.4, 5.2, 6.0, 7.2, 8.5, 10.5, 11.5, 13.0, 15.0,
        ] {
            let solid = Solid::at(t);
            let (truth, count) = (solid.volume(), counted(solid));
            assert!(
                (count / truth - 1.0).abs() < 5e-3,
                "{t}: {count} vs {truth}"
            );
        }
    }

    #[test]
    fn the_morph_is_continuous() {
        let mut last = Solid::at(0.0).volume();
        for i in 1..=1600 {
            let v = Solid::at(f64::from(i) * 0.01).volume();
            assert!((v - last).abs() < 6e-3, "jump at {}", f64::from(i) * 0.01);
            last = v;
        }
    }
}
