use crate::harness::cloud::CloudImage;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, FULL, Sheet};
use molla_geometry::{SdfGrid, bake_mesh_to_sdf, marching_cubes};
use molla_sensors::{CameraModel, CpuRaycaster, NearestHit, RayQuery, RigidRays, SensorRng};
use molla_sim::TriMesh;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "depth_to_mesh",
    about: "A depth camera circles a stone snail; its noisy images are fused into a mesh.",
    look_for: "the camera spirals around the snail on the left while the mesh on the right grows out of its depth images; the first views are rough and incomplete, and more views fill the holes and average the noise away, so the colour turns from red to teal.",
    view: View::Orbit {
        start: camera([0.0, 0.62, 0.0], 5.2, 0.35, 0.42),
        rate: 0.05,
    },
    seconds: 15.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Top of the plinth the snail stands on (m).
const PLINTH: f64 = 0.5;
const PLINTH_RADIUS: f64 = 0.72;
const IMAGE: (u32, u32) = (208, 156);
const FOV: f64 = 0.72;
/// Depth noise of one image (m).
const NOISE: f64 = 0.004;
const RADIUS: f64 = 1.75;
/// Video frames between fused images, and turns of the camera over the run.
const EVERY: usize = 2;
const TURNS: f64 = 2.0;
/// Fusion grid: samples per axis, spacing, first sample and truncation distance.
const GRID: [u32; 3] = [104, 72, 64];
const VOXEL: f64 = 0.0115;
const CORNER: Vec3 = Vec3::new(-0.58, PLINTH + 0.02, -0.36);
const TRUNCATION: f64 = 2.5 * VOXEL;
/// Error shown in the warmest colour (m).
const ERROR_SCALE: f64 = 0.006;

/// Volume of running mean signed distances to the seen surface.
struct Volume {
    sum: Vec<f32>,
    weight: Vec<f32>,
}

struct Fused {
    triangles: Vec<[Vec3; 3]>,
    /// Outward normal and distance to the true surface at each triangle's centre.
    centres: Vec<(Vec3, f64)>,
    rms: f64,
}

#[derive(Clone, Copy)]
struct Moment {
    time: f64,
    rms: f64,
    covered: f64,
}

struct Scanner {
    world: RigidWorld,
    caster: CpuRaycaster,
    model: CameraModel,
    statue: Vec<([Vec3; 3], [Vec3; 3], Color32)>,
    probes: Vec<Vec3>,
    volume: Volume,
    fused: Fused,
    depth: Vec<f64>,
    rng: SensorRng,
    time: f64,
    frame: usize,
    images: usize,
    history: Vec<Moment>,
    baked_error: f64,
    noise: (f64, f64),
}

/// Polynomial smooth minimum over a blend width `k`.
fn blend(a: f64, b: f64, k: f64) -> f64 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - 0.25 * h * h * k
}

fn capsule(p: Vec3, a: Vec3, b: Vec3, r: f64) -> f64 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared()).clamp(0.0, 1.0);
    (p - a - d * t).length() - r
}

/// Shell and body fields of the snail at a world point, negative inside.
fn parts(point: Vec3) -> (f64, f64) {
    let p = point - Vec3::Y * PLINTH;
    let at = |x: f64, y: f64, z: f64| Vec3::new(x, y, z);

    // Shell: a flattened ball with one spiral groove on each side
    let q = p - at(-0.09, 0.34, 0.0);
    let squash = Vec3::new(q.x, q.y, q.z * 1.45);
    let r = q.x.hypot(q.y);
    let spiral = (TAU * r / 0.095 - q.y.atan2(q.x)).cos();
    let fade = (r / 0.05).min(1.0).powi(2) * (1.0 - (r / 0.27).min(1.0).powi(4));
    let shell = (squash.length() - 0.27) / 1.2 + 0.011 * spiral * fade;

    // Foot, neck and head
    let mut body = capsule(p, at(-0.46, 0.035, 0.0), at(0.28, 0.07, 0.0), 0.07);
    body = blend(
        body,
        capsule(p, at(0.24, 0.09, 0.0), at(0.40, 0.36, 0.0), 0.072),
        0.12,
    );
    body = blend(body, (p - at(0.43, 0.39, 0.0)).length() - 0.095, 0.06);

    // Eye stalks, mirrored in z
    let m = Vec3::new(p.x, p.y, p.z.abs());
    let tip = at(0.51, 0.62, 0.095);
    body = blend(body, capsule(m, at(0.45, 0.45, 0.04), tip, 0.02), 0.04);
    body = blend(body, (m - tip).length() - 0.036, 0.02);
    (shell, body)
}

fn field(p: Vec3) -> f64 {
    let (shell, body) = parts(p);
    blend(shell, body, 0.05)
}

fn gradient(p: Vec3) -> Vec3 {
    let h = 1e-5;
    let d = |e: Vec3| (field(p + e * h) - field(p - e * h)) / (2.0 * h);
    Vec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z))
}

/// Signed distance from a point near the snail to its closest surface point.
fn surface_distance(p: Vec3) -> f64 {
    let onto = |q: Vec3, g: Vec3| q - g * (field(q) / g.length_squared().max(1e-12));
    let mut q = p;
    for _ in 0..12 {
        let g = gradient(q);
        q = onto(q, g);
        let n = g.normalize_or(Vec3::Y);
        let r = p - q;
        q += (r - n * r.dot(n)) * 0.7;
    }
    p.distance(onto(q, gradient(q))) * field(p).signum()
}

/// The snail as a mesh from marching cubes on its field with samples `cell` apart.
fn snail(cell: f64) -> TriMesh {
    let origin = Vec3::new(-0.6, PLINTH - 0.06, -0.3);
    let size = Vec3::new(1.24, 0.80, 0.6);
    let count = |s: f64| (s / cell).ceil() as u32 + 1;
    let mut grid = SdfGrid {
        nx: count(size.x),
        ny: count(size.y),
        nz: count(size.z),
        origin,
        cell_size: cell,
        data: Vec::new(),
    };
    grid.data = (0..grid.nz)
        .flat_map(|z| (0..grid.ny).flat_map(move |y| (0..count(size.x)).map(move |x| (x, y, z))))
        .map(|(x, y, z)| field(origin + Vec3::new(x.into(), y.into(), z.into()) * cell))
        .collect();
    marching_cubes(&grid, 0.0)
}

fn corners(mesh: &TriMesh) -> impl Iterator<Item = [Vec3; 3]> {
    mesh.indices
        .iter()
        .map(|t| t.map(|i| mesh.vertices[i as usize]))
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.8)?;
    let fine = snail(0.006);
    let probes = fine.vertices.iter().step_by(97).copied().collect();

    // Engine distance bake of the mesh against the field it came from
    let baked = bake_mesh_to_sdf(&snail(0.012), 40, 0.03);
    let mut baked_error = 0.0_f64;
    for z in 0..baked.nz {
        for y in 0..baked.ny {
            for x in 0..baked.nx {
                let truth = surface_distance(baked.voxel_pos(x, y, z));
                if truth.abs() < 0.012 {
                    baked_error = baked_error.max((baked.at(x, y, z) - truth).abs());
                }
            }
        }
    }

    let body = rigid::fixed(&mut world, Transform::IDENTITY)?;
    rigid::collider(&mut world, body, ColliderGeometry::TriMesh(fine), 0.8, 0.0)?;
    let plinth = rigid::fixed(
        &mut world,
        Transform::from_translation(Vec3::Y * 0.5 * PLINTH),
    )?;
    let geometry = ColliderGeometry::Cylinder {
        half_height: 0.5 * PLINTH,
        radius: PLINTH_RADIUS,
    };
    rigid::collider(&mut world, plinth, geometry, 0.8, 0.0)?;
    let statue = corners(&snail(0.0125))
        .map(|t| {
            let (shell, body) = parts((t[0] + t[1] + t[2]) / 3.0);
            let colour = if shell < body {
                palette::AMBER
            } else {
                Color32::from_rgb(120, 170, 160)
            };
            (t, t.map(|p| gradient(p).normalize_or(Vec3::Y)), colour)
        })
        .collect();
    let samples = GRID.iter().map(|&n| n as usize).product();
    let mut scene = Scanner {
        world,
        caster: CpuRaycaster::default(),
        model: CameraModel::pinhole(IMAGE.0, IMAGE.1, FOV),
        statue,
        probes,
        volume: Volume {
            sum: vec![0.0; samples],
            weight: vec![0.0; samples],
        },
        fused: Fused {
            triangles: Vec::new(),
            centres: Vec::new(),
            rms: f64::NAN,
        },
        depth: Vec::new(),
        rng: SensorRng::new(99),
        time: 0.0,
        frame: 0,
        images: 0,
        history: Vec::new(),
        baked_error,
        noise: (0.0, 0.0),
    };
    scene.shoot()?;
    Ok(Box::new(scene))
}

/// Camera on a spiral around the plinth, looking at the snail; local -Z is forward.
fn camera_pose(t: f64) -> Transform {
    let a = 0.9 + TAU * TURNS * t / SPEC.seconds;
    let lift = 0.62 - 0.58 * (TAU * t / SPEC.seconds).cos();
    let target = Vec3::new(0.0, PLINTH + 0.3, 0.0);
    let level = lift.clamp(0.02, 1.25);
    let eye =
        target + Vec3::new(level.cos() * a.cos(), level.sin(), level.cos() * a.sin()) * RADIUS;
    let back = (eye - target).normalize();
    let right = Vec3::Y.cross(back).normalize();
    Transform::new(
        eye,
        Quat::from_mat3(&Mat3::from_cols(right, back.cross(right), back)),
    )
}

/// Range at fractional pixel coordinates, `None` across a depth step or a miss.
fn sample(depth: &[f64], pixel: [f64; 2]) -> Option<f64> {
    let (u, v) = (pixel[0] - 0.5, pixel[1] - 0.5);
    let (w, h) = (IMAGE.0 as usize, IMAGE.1 as usize);
    if u < 0.0 || v < 0.0 || u >= (w - 1) as f64 || v >= (h - 1) as f64 {
        return None;
    }
    let (x, y) = (u as usize, v as usize);
    let i = y * w + x;
    let c = [depth[i], depth[i + 1], depth[i + w], depth[i + w + 1]];
    let (lo, hi) = c
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &d| {
            (lo.min(d), hi.max(d))
        });
    if !hi.is_finite() || hi - lo > 0.045 {
        return None;
    }
    let (fx, fy) = (u - x as f64, v - y as f64);
    let top = c[0] + (c[1] - c[0]) * fx;
    let bottom = c[2] + (c[3] - c[2]) * fx;
    Some(top + (bottom - top) * fy)
}

impl Volume {
    /// Blend one range image into the running mean of truncated distances along its rays;
    /// samples behind the seen surface count less the deeper they are.
    fn fuse(&mut self, model: &CameraModel, pose: Transform, depth: &[f64]) {
        let mut i = 0;
        for z in 0..GRID[2] {
            for y in 0..GRID[1] {
                for x in 0..GRID[0] {
                    let p = CORNER + Vec3::new(x.into(), y.into(), z.into()) * VOXEL;
                    let local = pose.inverse_transform_point(p);
                    let range = model.project(local).and_then(|pixel| sample(depth, pixel));
                    if let Some(range) = range {
                        let distance = range - local.length();
                        if distance > -TRUNCATION {
                            let weight = (1.0 + distance / TRUNCATION).min(1.0);
                            self.sum[i] += (weight * distance.min(TRUNCATION)) as f32;
                            self.weight[i] += weight as f32;
                        }
                    }
                    i += 1;
                }
            }
        }
    }

    /// Mean distances; samples no image has reached hold NaN.
    fn grid(&self) -> SdfGrid {
        SdfGrid {
            nx: GRID[0],
            ny: GRID[1],
            nz: GRID[2],
            origin: CORNER,
            cell_size: VOXEL,
            data: self
                .sum
                .iter()
                .zip(&self.weight)
                .map(|(&s, &w)| if w > 0.0 { f64::from(s / w) } else { f64::NAN })
                .collect(),
        }
    }
}

/// Trilinear value of the grid, `None` outside it or next to an unseen sample.
fn lookup(grid: &SdfGrid, p: Vec3) -> Option<f64> {
    let g = (p - grid.origin) / grid.cell_size;
    let size = Vec3::new(grid.nx.into(), grid.ny.into(), grid.nz.into()) - Vec3::splat(1.0);
    if g.min_element() < 0.0 || (size - g).min_element() <= 0.0 {
        return None;
    }
    let (x, y, z) = (g.x as u32, g.y as u32, g.z as u32);
    let f = Vec3::new(g.x.fract(), g.y.fract(), g.z.fract());
    let mut value = 0.0;
    for c in 0..8 {
        let (i, j, k) = (c & 1, (c >> 1) & 1, c >> 2);
        let w = |bit: u32, f: f64| if bit == 1 { f } else { 1.0 - f };
        value += grid.at(x + i, y + j, z + k) * w(i, f.x) * w(j, f.y) * w(k, f.z);
    }
    value.is_finite().then_some(value)
}

impl Scanner {
    /// Take one depth image, fuse it and extract the surface seen so far.
    fn shoot(&mut self) -> Result<()> {
        let pose = camera_pose(self.time);
        let rays = (0..IMAGE.1).flat_map(|y| (0..IMAGE.0).map(move |x| (x, y)));
        let directions: Vec<Vec3> = rays
            .map(|(x, y)| pose.rotation * self.model.pixel_ray(x, y).1)
            .collect();
        let origins = vec![pose.position; directions.len()];
        let hits: Vec<NearestHit> = RigidRays {
            scene: &self.world.scene,
            caster: &mut self.caster,
        }
        .cast(&origins, &directions, 6.0)?;
        self.depth = hits
            .iter()
            .map(|hit| {
                let e = NOISE * self.rng.normal();
                self.noise.0 += e * e;
                self.noise.1 += 1.0;
                hit.t + e
            })
            .collect();
        self.volume.fuse(&self.model, pose, &self.depth);
        self.images += 1;

        let grid = self.volume.grid();
        let mesh = marching_cubes(&grid, 0.0);
        let triangles: Vec<[Vec3; 3]> = corners(&mesh)
            .filter(|t| t.iter().all(|p| p.is_finite()))
            .collect();
        let centres: Vec<(Vec3, f64)> = triangles
            .iter()
            .map(|t| {
                let p = (t[0] + t[1] + t[2]) / 3.0;
                let g = gradient(p);
                (g.normalize_or(Vec3::Y), field(p) / g.length().max(1e-9))
            })
            .collect();
        let square: f64 = centres.iter().map(|(_, d)| d * d).sum();
        let rms = (square / centres.len().max(1) as f64).sqrt();
        self.fused = Fused {
            triangles,
            centres,
            rms,
        };
        let covered = self
            .probes
            .iter()
            .filter(|p| p.y > CORNER.y + VOXEL)
            .map(|&p| lookup(&grid, p).is_some_and(|d| d.abs() < VOXEL));
        let (total, seen) = covered.fold((0, 0), |(n, s), c| (n + 1, s + usize::from(c)));
        self.history.push(Moment {
            time: self.time,
            rms,
            covered: seen as f64 / total.max(1) as f64,
        });
        Ok(())
    }

    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(196, 206, 222);
        let mut sheet = Sheet::default();
        let yaw = 0.35 + 0.05 * self.time;
        let view = camera([0.0, PLINTH + 0.31, 0.0], 3.1, yaw, 0.42);
        let mut image = CloudImage::new(FULL.0, 600, &view, 1.35);
        let light = Vec3::new(-0.45, 0.8, 0.5).normalize();
        let eye = Vec3::new(yaw.sin(), 0.45, yaw.cos()).normalize();
        for (t, (n, d)) in self.fused.triangles.iter().zip(&self.fused.centres) {
            let shade = 0.30 + 0.55 * n.dot(light).max(0.0) + 0.25 * n.dot(eye).max(0.0);
            let base = palette::mix(palette::TEAL, palette::CORAL, d.abs() / ERROR_SCALE);
            image.triangle(*t, palette::mix(panel::EMPTY, base, shade));
        }
        sheet.image(Area(0, 0, FULL.0, 600), (FULL.0, 600), &image.finish(8.0));
        sheet.text(10, 10, "teal: on the true surface    red: 6 mm off", ink);
        sheet.text(
            10,
            34,
            format!("{} triangles", self.fused.triangles.len()),
            ink,
        );

        // Latest range image
        let pose = camera_pose(self.time);
        let near = RADIUS - 0.55;
        let ranges: Vec<Color32> = self
            .depth
            .iter()
            .map(|&d| match d < 3.2 {
                true => panel::turbo(0.92 - 0.8 * ((d - near) / 1.4).clamp(0.0, 1.0)),
                false => panel::EMPTY,
            })
            .collect();
        let area = Area(0, 640, 418, 314);
        sheet.image(area, (IMAGE.0 as usize, IMAGE.1 as usize), &ranges);
        sheet.outline(area, Color32::from_rgb(52, 62, 78));
        let title = format!("depth image {} from {:.1} m", self.images, pose.position.y);
        sheet.text(0, 612, title, ink);

        // Error and coverage over time
        let area = Area(500, 640, 398, 284);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 6.0),
            x_ticks: &[0.0, 5.0, 10.0, 15.0],
            y_ticks: &[0.0, 2.0, 4.0, 6.0],
        };
        let map = sheet.axes(area, &axes);
        let covered = self.history.iter().map(|m| (m.time, 6.0 * m.covered));
        sheet.curve(area, &map, covered, 2.5, palette::TEAL);
        let rms = self.history.iter().map(|m| (m.time, 1000.0 * m.rms));
        sheet.curve(area, &map, rms, 2.5, palette::CORAL);
        sheet.text(500, 612, "rms error (mm)", palette::CORAL);
        sheet.text(680, 612, "covered (top = 100 %)", palette::TEAL);
        sheet.into_panel("surface fused from every depth image so far")
    }
}

impl Scene for Scanner {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        self.frame += 1;
        if self.frame.is_multiple_of(EVERY) {
            self.shoot()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.cylinder(Vec3::ZERO, Vec3::Y * PLINTH, PLINTH_RADIUS, palette::STEEL);
        canvas.cylinder(
            Vec3::ZERO,
            Vec3::Y * 0.08,
            PLINTH_RADIUS + 0.08,
            palette::GRAPHITE,
        );
        for (p, n, colour) in &self.statue {
            canvas.smooth(*p, *n, *colour);
        }

        // Camera, its path and the view cone
        let path: Vec<Vec3> = (0..=(self.time * 15.0) as usize)
            .map(|i| camera_pose(i as f64 / 15.0).position)
            .collect();
        canvas.polyline(&path, 0.006, palette::SKY);
        let pose = camera_pose(self.time);
        let body = pose.transform_point(Vec3::Z * 0.09);
        canvas.cuboid(
            Transform::new(body, pose.rotation),
            Vec3::new(0.09, 0.065, 0.09),
            palette::GRAPHITE,
        );
        let lens = pose.rotation * Vec3::Z;
        canvas.cylinder(
            pose.position - lens * 0.03,
            pose.position + lens * 0.02,
            0.045,
            palette::SKY,
        );
        let (w, h) = (IMAGE.0 - 1, IMAGE.1 - 1);
        let rim = [(0, 0), (w, 0), (w, h), (0, h)]
            .map(|(x, y)| pose.position + pose.rotation * self.model.pixel_ray(x, y).1 * 1.15);
        for i in 0..4 {
            canvas.beam(pose.position, rim[i], 0.004, palette::SKY);
            canvas.beam(rim[i], rim[(i + 1) % 4], 0.004, palette::SKY);
        }
        canvas.panel(self.sheet());
        if let Some(m) = self.history.last() {
            canvas.text(format!("depth images     {:6}", self.images));
            canvas.text(format!("noise per image  {:6.1} mm", 1000.0 * NOISE));
            canvas.text(format!("fused rms error  {:6.2} mm", 1000.0 * m.rms));
            canvas.text(format!("surface covered  {:6.1} %", 100.0 * m.covered));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.fused.rms.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let last = self.history.last();
        let centre = |t: &[Vec3; 3]| (t[0] + t[1] + t[2]) / 3.0;
        let mut errors: Vec<f64> = self
            .fused
            .triangles
            .iter()
            .map(|t| surface_distance(centre(t)).abs())
            .collect();
        let square: f64 = errors.iter().map(|e| e * e).sum();
        let rms = (square / errors.len().max(1) as f64).sqrt();
        errors.sort_by(f64::total_cmp);
        let high = errors
            .get(errors.len() * 99 / 100)
            .copied()
            .unwrap_or(f64::NAN);
        vec![
            Check::at_most(
                "fused surface rms off the true shape",
                1000.0 * rms,
                0.5 * 1000.0 * NOISE,
                "mm",
            ),
            Check::at_most(
                "99th percentile of the fused error",
                1000.0 * high,
                0.5 * 1000.0 * VOXEL,
                "mm",
            ),
            Check::at_least(
                "true surface covered",
                100.0 * last.map_or(0.0, |m| m.covered),
                97.0,
                "%",
            ),
            Check::at_most(
                "baked mesh distance off the true field",
                1000.0 * self.baked_error,
                1.5,
                "mm",
            ),
            Check::at_most(
                "image noise std off 4 mm",
                100.0 * ((self.noise.0 / self.noise.1).sqrt() / NOISE - 1.0).abs(),
                1.0,
                "%",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_looks_at_the_snail_with_the_horizon_level() {
        for t in [0.0, 3.0, 7.5, 12.0] {
            let pose = camera_pose(t);
            let forward = pose.rotation * -Vec3::Z;
            let to = (Vec3::new(0.0, PLINTH + 0.3, 0.0) - pose.position).normalize();
            assert!((forward - to).length() < 1e-9);
            assert!((pose.rotation * Vec3::X).y.abs() < 1e-9);
        }
    }
}
