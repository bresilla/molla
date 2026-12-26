//! Particle worlds stepped by the VBD solver, and smooth drawing of cloth, rope and solids.

use super::Result;
use super::look::Canvas;
use crate::render::draw::{Surface, Triangle};
use eframe::egui::Color32;
use molla_core::WorldId;
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::{
    ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State, TetMaterial,
    TetMeshId, soft_crossings,
};
use molla_solvers::{Solver, VbdSolver};
use std::collections::HashSet;
use std::ops::Range;

/// Air density at sea level (kg/m^3).
pub const AIR_DENSITY: f64 = 1.225;

/// A model of particles and bodies with its two state buffers and its VBD solver.
pub struct SoftWorld {
    pub model: Model,
    pub solver: VbdSolver,
    pub time: f64,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    collision: Option<CollisionPipeline>,
}

impl SoftWorld {
    pub fn new(model: Model, solver: VbdSolver) -> Result<Self> {
        let collision = (model.body_count > 0).then(CollisionPipeline::new);
        Ok(Self {
            state: model.state()?,
            next: model.state()?,
            control: model.control(),
            contacts: Contacts::with_capacity(if collision.is_some() { 1024 } else { 1 }),
            collision,
            model,
            solver,
            time: 0.0,
        })
    }

    pub fn step(&mut self, h: f64) -> Result<()> {
        if let Some(collision) = &mut self.collision {
            collision.collide(&self.model, &self.state, &mut self.contacts)?;
        }
        Solver::step(
            &mut self.solver,
            &self.model,
            &self.state,
            &self.control,
            &self.contacts,
            h,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        self.time += h;
        Ok(())
    }

    pub fn points(&self) -> &[Vec3] {
        self.state.particle_q.host().unwrap_or_default()
    }

    pub fn velocities(&self) -> &[Vec3] {
        self.state.particle_qd.host().unwrap_or_default()
    }

    pub fn points_mut(&mut self) -> Result<&mut [Vec3]> {
        Ok(self.state.particle_q.host_mut()?)
    }

    pub fn velocities_mut(&mut self) -> Result<&mut [Vec3]> {
        Ok(self.state.particle_qd.host_mut()?)
    }

    pub fn pose(&self, body: usize) -> Transform {
        self.state
            .body_q
            .host()
            .map_or(Transform::IDENTITY, |q| q[body])
    }

    pub fn body_velocity(&self, body: usize) -> SpatialVector {
        self.state
            .body_qd
            .host()
            .map_or(SpatialVector::ZERO, |v| v[body])
    }

    pub fn finite(&self) -> bool {
        self.points().iter().all(|p| p.is_finite())
            && self.velocities().iter().all(|v| v.is_finite())
            && self
                .state
                .body_q
                .host()
                .is_ok_and(|q| q.iter().all(|q| q.position.is_finite()))
    }

    pub fn fastest(&self) -> f64 {
        self.velocities()
            .iter()
            .map(|v| v.length())
            .fold(0.0, f64::max)
    }

    pub fn lowest(&self) -> f64 {
        self.points()
            .iter()
            .map(|p| p.y)
            .fold(f64::INFINITY, f64::min)
    }

    /// Kinetic plus gravitational energy of the free particles (J).
    pub fn mechanical_energy(&self) -> f64 {
        let Ok(inverse) = self.model.particle_inv_mass.host() else {
            return f64::NAN;
        };
        self.points()
            .iter()
            .zip(self.velocities())
            .zip(inverse)
            .filter(|(_, w)| **w > 0.0)
            .map(|((p, v), w)| (0.5 * v.length_squared() + molla_math::GRAVITY * p.y) / w)
            .sum()
    }

    /// Apply the pressure drag of `wind` on `triangles` over `dt` as particle impulses and
    /// return its total force on the sheet.
    pub fn blow(
        &mut self,
        triangles: &[[usize; 3]],
        coefficient: f64,
        wind: impl Fn(Vec3) -> Vec3,
        dt: f64,
    ) -> Result<Vec3> {
        let inverse = self.model.particle_inv_mass.host()?.to_vec();
        let q = self.state.particle_q.host()?.to_vec();
        let qd = self.state.particle_qd.host_mut()?;
        let before = qd.to_vec();
        let mut total = Vec3::ZERO;
        for t in triangles {
            let [a, b, c] = t.map(|i| q[i]);
            let normal = (b - a).cross(c - a);
            let velocity = t.map(|i| before[i]).into_iter().sum::<Vec3>() / 3.0;
            let slip = wind((a + b + c) / 3.0) - velocity;
            let weight = t.iter().map(|&i| inverse[i]).sum::<f64>() / 9.0;
            let force = plate_drag(normal * 0.5, slip, coefficient, dt * weight);
            total += force;
            for &i in t {
                qd[i] += force * (dt * inverse[i] / 3.0);
            }
        }
        Ok(total)
    }
}

/// Quadratic pressure drag `½ ρ C A |s_n| s_n` on a plate of area vector `area` in the slip
/// `s`, solved implicitly over a step whose length times the plate's inverse mass is `gain`.
fn plate_drag(area: Vec3, slip: Vec3, coefficient: f64, gain: f64) -> Vec3 {
    let size = area.length();
    if size <= 0.0 {
        return Vec3::ZERO;
    }
    let normal = area / size;
    let across = slip.dot(normal);
    let rate = 0.5 * AIR_DENSITY * coefficient * size * across.abs();
    normal * (rate * across / (1.0 + rate * gain))
}

/// Rectangular solid of `cells` hexahedra, each split into six tetrahedra.
pub struct SolidBlock {
    pub first: u32,
    pub cells: [u32; 3],
    pub material: TetMaterial,
    pub mesh: TetMeshId,
}

impl SolidBlock {
    /// Add a block centred at `pose`, with its mass lumped to the nodes by tetrahedron volume.
    pub fn add(
        b: &mut ModelBuilder,
        pose: Transform,
        size: Vec3,
        cells: [u32; 3],
        density: f64,
        material: TetMaterial,
        radius: f64,
    ) -> Result<Self> {
        let [nx, ny, nz] = cells.map(|c| c + 1);
        let id = |i: u32, j: u32, k: u32| (k * ny + j) * nx + i;
        let mut tets = Vec::new();
        for k in 0..cells[2] {
            for j in 0..cells[1] {
                for i in 0..cells[0] {
                    let c = |a: u32, b: u32, c: u32| id(i + a, j + b, k + c);
                    let (from, to) = (c(0, 0, 0), c(1, 1, 1));
                    tets.extend([
                        [from, c(1, 0, 0), c(1, 1, 0), to],
                        [from, c(1, 1, 0), c(0, 1, 0), to],
                        [from, c(0, 1, 0), c(0, 1, 1), to],
                        [from, c(0, 1, 1), c(0, 0, 1), to],
                        [from, c(0, 0, 1), c(1, 0, 1), to],
                        [from, c(1, 0, 1), c(1, 0, 0), to],
                    ]);
                }
            }
        }
        let share = density * size.x * size.y * size.z / tets.len() as f64 / 4.0;
        let mut masses = vec![0.0; (nx * ny * nz) as usize];
        for &v in tets.iter().flatten() {
            masses[v as usize] += share;
        }
        let mut first = None;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let share = |n: u32, cells: u32| f64::from(n) / f64::from(cells) - 0.5;
                    let local =
                        Vec3::new(share(i, cells[0]), share(j, cells[1]), share(k, cells[2]))
                            * size;
                    let particle = b.add_particle(
                        pose.transform_point(local),
                        masses[id(i, j, k) as usize],
                        radius,
                        WorldId(0),
                    );
                    first.get_or_insert(particle);
                }
            }
        }
        let first = first.ok_or("block without nodes")?;
        for v in tets.iter_mut().flatten() {
            *v += first;
        }
        let mesh = b.add_tet_mesh_with_material(&tets, material, None)?;
        Ok(Self {
            first,
            cells,
            material,
            mesh,
        })
    }

    pub fn node(&self, i: u32, j: u32, k: u32) -> usize {
        let [nx, ny, _] = self.cells.map(|c| c + 1);
        (self.first + (k * ny + j) * nx + i) as usize
    }

    pub fn nodes(&self) -> Range<usize> {
        let [nx, ny, nz] = self.cells.map(|c| c + 1);
        self.first as usize..(self.first + nx * ny * nz) as usize
    }

    /// Deformation gradient of every tetrahedron with its rest volume.
    fn strains<'a>(
        &self,
        model: &'a Model,
        q: &'a [Vec3],
    ) -> Result<impl Iterator<Item = (Mat3, f64)> + 'a> {
        let (ids, inverse, volume) = (
            model.tet_indices.host()?,
            model.tet_dm_inv.host()?,
            model.tet_rest_volume.host()?,
        );
        let offsets = model.tet_mesh_offsets.host()?;
        let m = self.mesh.index();
        let tets = offsets[m] as usize..offsets[m + 1] as usize;
        Ok(tets.map(move |t| {
            let [a, b, c, d] = std::array::from_fn(|i| q[ids[4 * t + i] as usize]);
            (Mat3::from_cols(b - a, c - a, d - a) * inverse[t], volume[t])
        }))
    }

    /// Total elastic force of the block on `nodes` (N) and its moment about the origin (N m).
    pub fn elastic_load(
        &self,
        model: &Model,
        q: &[Vec3],
        nodes: &[usize],
    ) -> Result<SpatialVector> {
        let (ids, inverse) = (model.tet_indices.host()?, model.tet_dm_inv.host()?);
        let start = model.tet_mesh_offsets.host()?[self.mesh.index()] as usize;
        let nodes: HashSet<usize> = nodes.iter().copied().collect();
        let mut total = SpatialVector::ZERO;
        for (t, (f, volume)) in self.strains(model, q)?.enumerate() {
            let t = start + t;
            let on: [bool; 4] = std::array::from_fn(|i| nodes.contains(&(ids[4 * t + i] as usize)));
            if on == [false; 4] {
                continue;
            }
            let stress = self.material.elastic.evaluate(f, 3, false)?.gradient;
            let rows = inverse[t].transpose();
            let gradients = [
                -(rows.x_axis + rows.y_axis + rows.z_axis),
                rows.x_axis,
                rows.y_axis,
                rows.z_axis,
            ];
            for i in (0..4).filter(|&i| on[i]) {
                let force = -(stress * gradients[i] * volume);
                let at = q[ids[4 * t + i] as usize];
                total = total + SpatialVector::new(force, at.cross(force));
            }
        }
        Ok(total)
    }

    /// Elastic energy (J), volume over rest volume, and the smallest element volume ratio.
    pub fn elastic(&self, model: &Model, q: &[Vec3]) -> Result<(f64, f64, f64)> {
        let (mut energy, mut volume, mut rest, mut worst) = (0.0, 0.0, 0.0, f64::INFINITY);
        for (f, v) in self.strains(model, q)? {
            let j = f.determinant();
            energy += v * self.material.elastic.energy(f, 3)?;
            volume += v * j;
            rest += v;
            worst = worst.min(j);
        }
        Ok((energy, volume / rest, worst))
    }
}

/// Stretch along the axis of a bar under nominal axial stress `stress` with free sides.
pub fn uniaxial_stretch(material: &TetMaterial, stress: f64) -> Result<f64> {
    let nominal = |axial: f64| -> Result<f64> {
        let side = |a: f64| -> Result<(f64, f64)> {
            let f = Mat3::from_diagonal(Vec3::new(a, axial, a));
            let p = material.elastic.evaluate(f, 3, false)?.gradient;
            Ok((p.x_axis.x, p.y_axis.y))
        };
        let (mut lo, mut hi) = (0.2, 5.0);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if side(mid)?.0 > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Ok(side(0.5 * (lo + hi))?.1)
    };
    let (mut lo, mut hi) = (0.05, 5.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if nominal(mid)? > stress {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}
/// Elastic energy of the membranes of `model`, all of `material` (J).
pub fn membrane_energy(model: &Model, q: &[Vec3], material: &ClothMaterial) -> Result<f64> {
    let (ids, inverse, measure) = (
        model.membrane_indices.host()?,
        model.membrane_inverse_rest.host()?,
        model.membrane_measure.host()?,
    );
    let mut energy = 0.0;
    for (t, measure) in measure.iter().enumerate() {
        let [a, b, c] = std::array::from_fn(|i| q[ids[3 * t + i] as usize]);
        let f = Mat3::from_cols(b - a, c - a, Vec3::ZERO) * inverse[t];
        energy += measure * material.membrane.energy(f, 2)?;
    }
    Ok(energy)
}

/// Triangles of a cloth grid.
pub fn sheet_triangles(grid: &ClothGrid) -> Vec<[usize; 3]> {
    let mut triangles = Vec::new();
    for j in 0..grid.ny - 1 {
        for i in 0..grid.nx - 1 {
            let [a, b, c, d] = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                .map(|(x, y)| grid.particle(x, y) as usize);
            triangles.extend([[a, b, c], [a, c, d]]);
        }
    }
    triangles
}

/// Cloth edges and triangles that pass through each other, leaving out neighbours within the
/// rings that never make a contact pair.
pub fn crossings(model: &Model, q: &[Vec3]) -> usize {
    soft_crossings(
        q,
        &model.soft_surfaces,
        &model.soft_surface_tris,
        &model.soft_surface_edges,
    )
    .into_iter()
    .filter(|&(e, t)| {
        let (edge, triangle) = (model.soft_surface_edges[e], model.soft_surface_tris[t]);
        !edge
            .iter()
            .any(|&v| triangle.iter().any(|&u| model.soft_ring_contains(v, u)))
    })
    .count()
}

/// Edges of `triangles`, each once.
pub fn edges(triangles: &[[usize; 3]]) -> Vec<[usize; 2]> {
    let mut edges: Vec<[usize; 2]> = triangles
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
        .map(|[a, b]| [a.min(b), a.max(b)])
        .collect();
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// Catmull-Rom weights of the four samples around parameter `t` in 0..1.
fn spline(t: f64) -> [f64; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        0.5 * (-t + 2.0 * t2 - t3),
        0.5 * (2.0 - 5.0 * t2 + 3.0 * t3),
        0.5 * (t + 4.0 * t2 - 3.0 * t3),
        0.5 * (t3 - t2),
    ]
}

/// Heavy-cantilever elastica `D θ'' = -q (L - s) cos θ`, `θ(0) = 0`, `θ'(L) = 0`: points along the
/// clamped strip as distance out and drop below the clamp.
pub fn elastica(q: f64, rigidity: f64, length: f64) -> Vec<[f64; 2]> {
    let rate = |s: f64, theta: f64| -q / rigidity * (length - s) * theta.cos();
    let shoot = |curvature: f64| {
        let n = 2000;
        let h = length / f64::from(n);
        let (mut theta, mut bend) = (0.0_f64, curvature);
        let mut line = vec![[0.0, 0.0]];
        for i in 0..n {
            let s = f64::from(i) * h;
            let (a1, b1) = (bend, rate(s, theta));
            let (a2, b2) = (bend + 0.5 * h * b1, rate(s + 0.5 * h, theta + 0.5 * h * a1));
            let (a3, b3) = (bend + 0.5 * h * b2, rate(s + 0.5 * h, theta + 0.5 * h * a2));
            let (a4, b4) = (bend + h * b3, rate(s + h, theta + h * a3));
            let next = theta + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
            let [out, drop] = line[line.len() - 1];
            line.push([
                out + 0.5 * h * (theta.cos() + next.cos()),
                drop + 0.5 * h * (theta.sin() + next.sin()),
            ]);
            bend += h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
            theta = next;
        }
        (bend, line)
    };
    let (mut lo, mut hi) = (0.0, q * length * length / (2.0 * rigidity));
    while shoot(hi).0 < 0.0 {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if shoot(mid).0 < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    shoot(0.5 * (lo + hi)).1
}

/// Insert `refine - 1` spline points between every two samples of a curve.
pub fn refined(points: &[Vec3], refine: usize) -> Vec<Vec3> {
    let n = points.len();
    if n < 2 || refine < 2 {
        return points.to_vec();
    }
    let at = |i: isize| -> Vec3 {
        if i < 0 {
            points[0] * 2.0 - points[1]
        } else if i as usize >= n {
            points[n - 1] * 2.0 - points[n - 2]
        } else {
            points[i as usize]
        }
    };
    let mut out = Vec::with_capacity((n - 1) * refine + 1);
    for i in 0..n - 1 {
        for k in 0..refine {
            let w = spline(k as f64 / refine as f64);
            out.push((0..4).map(|j| at(i as isize + j as isize - 1) * w[j]).sum());
        }
    }
    out.push(points[n - 1]);
    out
}

/// Spline surface through a grid of points, with its vertex normals.
struct Patch {
    points: Vec<Vec<Vec3>>,
    normals: Vec<Vec<Vec3>>,
}

impl Patch {
    fn new(nx: usize, ny: usize, refine: usize, node: impl Fn(usize, usize) -> Vec3) -> Self {
        let rows: Vec<Vec<Vec3>> = (0..ny)
            .map(|j| refined(&(0..nx).map(|i| node(i, j)).collect::<Vec<_>>(), refine))
            .collect();
        let w = rows[0].len();
        let points: Vec<Vec<Vec3>> = (0..w)
            .map(|i| refined(&rows.iter().map(|r| r[i]).collect::<Vec<_>>(), refine))
            .collect();
        let h = points[0].len();
        let normal = |i: usize, j: usize| {
            let du = points[(i + 1).min(w - 1)][j] - points[i.saturating_sub(1)][j];
            let dv = points[i][(j + 1).min(h - 1)] - points[i][j.saturating_sub(1)];
            du.cross(dv).normalize_or(Vec3::Y)
        };
        let normals = (0..w)
            .map(|i| (0..h).map(|j| normal(i, j)).collect())
            .collect();
        Self { points, normals }
    }

    /// Visit every triangle: its corners, their normals and its cell centre in 0..1.
    fn each(&self, mut visit: impl FnMut([Vec3; 3], [Vec3; 3], [f64; 2])) {
        let (w, h) = (self.points.len(), self.points[0].len());
        for i in 0..w - 1 {
            for j in 0..h - 1 {
                let at = [
                    (i as f64 + 0.5) / (w - 1) as f64,
                    (j as f64 + 0.5) / (h - 1) as f64,
                ];
                let q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
                for t in [[0, 1, 2], [0, 2, 3]] {
                    visit(
                        t.map(|k| self.points[q[k].0][q[k].1]),
                        t.map(|k| self.normals[q[k].0][q[k].1]),
                        at,
                    );
                }
            }
        }
    }
}

/// How a cloth grid is drawn.
pub struct Fabric<'a> {
    /// Spline points per cell side; 1 draws the bare mesh.
    pub refine: usize,
    /// Distance between the two drawn faces (m).
    pub thickness: f64,
    /// Colour of the front and back face at grid coordinates in 0..1.
    pub colour: &'a dyn Fn(f64, f64, bool) -> Color32,
}

impl Canvas {
    /// Triangle with vertex normals, wound to face along them.
    pub fn smooth(&mut self, mut p: [Vec3; 3], mut normals: [Vec3; 3], color: Color32) {
        let face = (p[1] - p[0]).cross(p[2] - p[0]);
        if face.dot(normals[0] + normals[1] + normals[2]) < 0.0 {
            p.swap(1, 2);
            normals.swap(1, 2);
        }
        self.triangles.push(Triangle {
            p,
            color,
            material: 0.0,
            surface: Some(Surface {
                normals,
                uv: [[0.0; 2]; 3],
            }),
        });
    }

    /// Cloth grid drawn as a spline surface through its particles.
    pub fn fabric(&mut self, grid: &ClothGrid, points: &[Vec3], look: &Fabric) {
        let patch = Patch::new(grid.nx as usize, grid.ny as usize, look.refine, |i, j| {
            points[grid.particle(i as u32, j as u32) as usize]
        });
        patch.each(|p, n, [u, v]| {
            for (side, front) in [(1.0, true), (-1.0, false)] {
                let n = n.map(|n| n * side);
                let p = std::array::from_fn(|k| p[k] + n[k] * (0.5 * look.thickness));
                self.smooth(p, n, (look.colour)(u, v, front));
            }
        });
    }

    /// Solid block drawn as six spline faces with sharp edges; `colour` gets the axis the
    /// face is normal to and the block coordinates of the patch in 0..1.
    pub fn block(
        &mut self,
        block: &SolidBlock,
        points: &[Vec3],
        refine: usize,
        colour: impl Fn(usize, [f64; 3]) -> Color32,
    ) {
        let cells = block.cells;
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for (end, outward) in [(0, -1.0), (cells[axis], 1.0)] {
                let node = |a: usize, b: usize| {
                    let mut at = [end; 3];
                    (at[u], at[v]) = (a as u32, b as u32);
                    points[block.node(at[0], at[1], at[2])]
                };
                let patch = Patch::new(cells[u] as usize + 1, cells[v] as usize + 1, refine, node);
                patch.each(|p, n, [s, t]| {
                    let mut at = [f64::from(end) / f64::from(cells[axis]); 3];
                    (at[u], at[v]) = (s, t);
                    self.smooth(p, n.map(|n| n * outward), colour(axis, at));
                });
            }
        }
    }

    /// Beam of `section` depth and width swept along `points`; `side` is its width direction and
    /// `colour` gets the place along it in 0..1.
    pub fn beam(
        &mut self,
        points: &[Vec3],
        section: [f64; 2],
        side: Vec3,
        colour: impl Fn(f64) -> Color32,
    ) {
        let line = refined(points, 3);
        let n = line.len();
        let rings: Vec<(Vec3, Vec3)> = (0..n)
            .map(|i| {
                let along = line[(i + 1).min(n - 1)] - line[i.saturating_sub(1)];
                (line[i], side.cross(along).normalize_or(Vec3::Y))
            })
            .collect();
        let half = [0.5 * section[0], 0.5 * section[1]];
        for i in 0..n - 1 {
            let shade = colour((i as f64 + 0.5) / (n - 1) as f64);
            for sign in [-1.0, 1.0] {
                for deep in [true, false] {
                    let corner = |k: usize, s: f64| {
                        let (at, up) = rings[k];
                        if deep {
                            (at + up * (sign * half[0]) + side * (s * half[1]), up * sign)
                        } else {
                            (
                                at + side * (sign * half[1]) + up * (s * half[0]),
                                side * sign,
                            )
                        }
                    };
                    let q = [
                        corner(i, -1.0),
                        corner(i + 1, -1.0),
                        corner(i + 1, 1.0),
                        corner(i, 1.0),
                    ];
                    for t in [[0, 1, 2], [0, 2, 3]] {
                        self.smooth(t.map(|k| q[k].0), t.map(|k| q[k].1), shade);
                    }
                }
            }
        }
        for (k, sign) in [(0, -1.0), (n - 1, 1.0)] {
            let (at, up) = rings[k];
            let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .map(|(a, b)| at + up * (a * half[0]) + side * (b * half[1]));
            let out = up.cross(side) * sign;
            for t in [[0, 1, 2], [0, 2, 3]] {
                self.smooth(
                    t.map(|c| corners[c]),
                    [out; 3],
                    colour(k as f64 / (n - 1) as f64),
                );
            }
        }
    }

    /// Ball with a band around its local equator and two caps, so its spin can be seen.
    pub fn striped_ball(&mut self, pose: Transform, radius: f64, base: Color32, stripe: Color32) {
        let (rings, segments) = (24, 40);
        let point = |r: usize, s: usize| {
            let polar = std::f64::consts::PI * r as f64 / rings as f64;
            let around = std::f64::consts::TAU * s as f64 / segments as f64;
            pose.rotation
                * Vec3::new(
                    polar.sin() * around.cos(),
                    polar.cos(),
                    polar.sin() * around.sin(),
                )
        };
        for r in 0..rings {
            let band = (r as i32 - 11).abs() < 2 || !(3..rings - 3).contains(&r);
            for s in 0..segments {
                let n = [(r, s), (r + 1, s), (r + 1, s + 1), (r, s + 1)].map(|(r, s)| point(r, s));
                for t in [[0, 1, 2], [0, 2, 3]] {
                    let n = t.map(|k| n[k]);
                    let p = n.map(|n| pose.position + n * radius);
                    self.smooth(p, n, if band { stripe } else { base });
                }
            }
        }
    }

    /// Round rope through `points`, drawn as one smooth tube of `sides` facets.
    pub fn rope(&mut self, points: &[Vec3], radius: f64, refine: usize, sides: usize, c: Color32) {
        let line = refined(points, refine);
        let n = line.len();
        if n < 2 {
            return;
        }
        let tangent =
            |i: usize| (line[(i + 1).min(n - 1)] - line[i.saturating_sub(1)]).normalize_or(Vec3::Y);
        let first = tangent(0);
        let helper = if first.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let mut u = first.cross(helper).normalize_or(Vec3::X);
        let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(n);
        for i in 0..n {
            let t = tangent(i);
            u = (u - t * u.dot(t)).normalize_or(Vec3::X);
            let v = t.cross(u);
            rings.push(
                (0..=sides)
                    .map(|k| {
                        let a = std::f64::consts::TAU * k as f64 / sides as f64;
                        u * a.cos() + v * a.sin()
                    })
                    .collect(),
            );
        }
        for i in 0..n - 1 {
            for k in 0..sides {
                let q = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
                    .map(|(a, b)| (line[a] + rings[a][b] * radius, rings[a][b]));
                for t in [[0, 1, 2], [0, 2, 3]] {
                    self.smooth(t.map(|k| q[k].0), t.map(|k| q[k].1), c);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plate_drag_is_quadratic_and_never_reverses_the_slip() {
        let area = Vec3::new(0.0, 0.0, 0.5);
        let force = |speed: f64| plate_drag(area, Vec3::Z * speed, 2.0, 0.0).z;
        assert!((force(4.0) - 0.5 * AIR_DENSITY * 2.0 * 0.5 * 16.0).abs() < 1e-12);
        assert!((force(8.0) / force(4.0) - 4.0).abs() < 1e-12);
        assert_eq!(plate_drag(area, Vec3::X * 9.0, 2.0, 0.0), Vec3::ZERO);
        let gain = 1.0e6;
        let kick = plate_drag(area, Vec3::Z * 5.0, 2.0, gain).z * gain;
        assert!(kick > 0.0 && kick < 5.0);
    }

    #[test]
    fn stiff_elastica_droops_by_the_linear_beam_formula() {
        let line = elastica(2.0, 500.0, 1.0);
        let [out, drop] = line[line.len() - 1];
        assert!((drop / (2.0 / (8.0 * 500.0)) - 1.0).abs() < 1e-4);
        assert!((out - 1.0).abs() < 1e-6);
    }

    #[test]
    fn refined_curves_pass_through_their_samples_and_keep_lines_straight() {
        let samples: Vec<Vec3> = (0..5)
            .map(|i| Vec3::new(f64::from(i), f64::from(i * i), 0.0))
            .collect();
        let fine = refined(&samples, 4);
        assert_eq!(fine.len(), 17);
        for (i, p) in samples.iter().enumerate() {
            assert!((fine[4 * i] - *p).length() < 1e-12);
        }
        let line: Vec<Vec3> = (0..4).map(|i| Vec3::X * f64::from(i)).collect();
        for (i, p) in refined(&line, 3).iter().enumerate() {
            assert!((*p - Vec3::X * (i as f64 / 3.0)).length() < 1e-12);
        }
    }
}
