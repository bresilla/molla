//! Finite-element cloth: membrane triangles, plate bending over dihedral hinges and edge
//! stretch limits.

use std::collections::BTreeMap;

use molla_core::{Error, Result, WorldId};
use molla_math::constitutive::dihedral_angle;
use molla_math::{Real, Vec3};

use super::ModelBuilder;
use crate::{ClothMaterial, ClothMeshId, ElasticElement};

/// Thread directions of a cloth mesh, which set the rest frame of its membranes.
#[derive(Clone, Copy, Debug)]
pub enum ClothThreads<'a> {
    /// None: each membrane's frame follows its first edge, which only isotropic membranes allow.
    Unset,
    /// One warp direction for the whole mesh, projected onto every rest triangle.
    Warp(Vec3),
    /// Material coordinates `(u, v)` of each triangle's corners; the warp runs along `u`.
    Corners(&'a [[[Real; 2]; 3]]),
}

impl ClothThreads<'_> {
    /// Warp direction of triangle `t` at rest, if any.
    fn warp(&self, t: usize, corners: [Vec3; 3]) -> Result<Option<Vec3>> {
        Ok(match self {
            ClothThreads::Unset => None,
            ClothThreads::Warp(w) => Some(*w),
            ClothThreads::Corners(uv) => {
                let c = uv[t];
                let (du1, dv1) = (c[1][0] - c[0][0], c[1][1] - c[0][1]);
                let (du2, dv2) = (c[2][0] - c[0][0], c[2][1] - c[0][1]);
                let det = du1 * dv2 - du2 * dv1;
                if !det.is_finite() || det == 0.0 {
                    return Err(Error::Build(format!(
                        "add_cloth_mesh: degenerate corner coordinates of triangle {t}"
                    )));
                }
                let (a, b) = (corners[1] - corners[0], corners[2] - corners[0]);
                Some((a * dv2 - b * dv1) / det)
            }
        })
    }
}

/// Particle layout of a cloth grid: particle `first + iy * nx + ix`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ClothGrid {
    pub mesh: ClothMeshId,
    pub first: u32,
    pub nx: u32,
    pub ny: u32,
}

impl ClothGrid {
    #[must_use]
    pub fn particle(&self, ix: u32, iy: u32) -> u32 {
        self.first + iy * self.nx + ix
    }
}

impl ModelBuilder {
    /// Add a cloth mesh with membrane triangles, Kirchhoff plate bending over the dihedral
    /// hinges of interior edges (curvature fitted per triangle, so the hinges of one
    /// triangle are coupled) and, when the material sets `max_stretch`, edge stretch limits.
    ///
    /// Creates one particle per vertex with mass `areal_density * area / 3` per
    /// incident triangle. Triangles index into `vertices`. The membranes' rest frames follow
    /// each triangle's first edge; see [`Self::add_cloth_mesh_with_threads`].
    pub fn add_cloth_mesh(
        &mut self,
        vertices: &[Vec3],
        triangles: &[[u32; 3]],
        material: ClothMaterial,
        particle_radius: Real,
        world: WorldId,
    ) -> Result<ClothMeshId> {
        self.add_cloth_mesh_with_threads(
            vertices,
            triangles,
            material,
            ClothThreads::Unset,
            particle_radius,
            world,
        )
    }

    /// [`Self::add_cloth_mesh`] with the membranes' rest frames along the `threads`.
    pub fn add_cloth_mesh_with_threads(
        &mut self,
        vertices: &[Vec3],
        triangles: &[[u32; 3]],
        material: ClothMaterial,
        threads: ClothThreads<'_>,
        particle_radius: Real,
        world: WorldId,
    ) -> Result<ClothMeshId> {
        material.validate()?;
        if let ClothThreads::Corners(uv) = threads
            && uv.len() != triangles.len()
        {
            return Err(Error::Build(
                "add_cloth_mesh: one set of corner coordinates per triangle".into(),
            ));
        }
        if vertices.is_empty() || triangles.is_empty() {
            return Err(Error::Build("add_cloth_mesh: empty mesh".into()));
        }
        if !particle_radius.is_finite() || particle_radius < 0.0 {
            return Err(Error::Build(
                "add_cloth_mesh: invalid particle radius".into(),
            ));
        }
        let mut mass = vec![0.0; vertices.len()];
        let mut elements = Vec::with_capacity(triangles.len());
        for (i, t) in triangles.iter().enumerate() {
            if t.iter().any(|&v| v as usize >= vertices.len())
                || t[0] == t[1]
                || t[1] == t[2]
                || t[0] == t[2]
            {
                return Err(Error::Build(format!(
                    "add_cloth_mesh: invalid triangle {t:?}"
                )));
            }
            let element = match threads.warp(i, t.map(|v| vertices[v as usize]))? {
                Some(warp) => ElasticElement::membrane_along(
                    vertices,
                    *t,
                    material.thickness,
                    material.membrane,
                    warp,
                )?,
                None => {
                    ElasticElement::membrane(vertices, *t, material.thickness, material.membrane)?
                }
            };
            let area = element.measure() / material.thickness;
            for &v in t {
                mass[v as usize] += material.areal_density * area / 3.0;
            }
            elements.push(element);
        }
        if mass.iter().any(|&m| m <= 0.0) {
            return Err(Error::Build(
                "add_cloth_mesh: every vertex must belong to a triangle".into(),
            ));
        }

        let mut edges: BTreeMap<(u32, u32), Vec<(usize, u32)>> = BTreeMap::new();
        for (i, t) in triangles.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                edges
                    .entry((a.min(b), a.max(b)))
                    .or_default()
                    .push((i, t[(k + 2) % 3]));
            }
        }
        let mut hinges: Vec<([u32; 4], Real)> = Vec::new();
        let mut edge_hinge = BTreeMap::new();
        for (&(a, b), faces) in &edges {
            if faces.len() > 2 {
                return Err(Error::Build(format!(
                    "add_cloth_mesh: edge ({a}, {b}) is non-manifold"
                )));
            }
            if faces.len() != 2 || material.bending.rigidity == 0.0 {
                continue;
            }
            let ids = [faces[0].1, faces[1].1, a, b];
            let Some(rest_angle) = dihedral_angle(ids.map(|v| vertices[v as usize])) else {
                return Err(Error::Build(format!(
                    "add_cloth_mesh: degenerate hinge on edge ({a}, {b})"
                )));
            };
            edge_hinge.insert((a, b), hinges.len());
            hinges.push((ids, rest_angle));
        }
        let mut hinge_stiffness = vec![0.0; hinges.len()];
        let mut couplings = BTreeMap::new();
        for t in triangles {
            let own: Vec<usize> = (0..3)
                .filter_map(|k| {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    edge_hinge.get(&(a.min(b), a.max(b))).copied()
                })
                .collect();
            let stencils: Vec<[Vec3; 4]> = own
                .iter()
                .map(|&h| hinges[h].0.map(|v| vertices[v as usize]))
                .collect();
            let stiffness = material
                .bending
                .triangle_stiffness(t.map(|v| vertices[v as usize]), &stencils)?;
            for (i, &hi) in own.iter().enumerate() {
                hinge_stiffness[hi] += stiffness[i][i];
                for (j, &hj) in own.iter().enumerate().skip(i + 1) {
                    *couplings.entry((hi.min(hj), hi.max(hj))).or_insert(0.0) += stiffness[i][j];
                }
            }
        }

        let first = self.particle_mass.len() as u32;
        let tri_start = (self.tri_indices.len() / 3) as u32;
        if let Some(&last) = self.cloth_mesh_tri_offsets.last()
            && last != tri_start
        {
            return Err(Error::Build(
                "add_cloth_mesh: triangles were added between cloth meshes".into(),
            ));
        }
        for (p, m) in vertices.iter().zip(&mass) {
            self.add_particle(*p, *m, particle_radius, world);
        }
        for (t, element) in triangles.iter().zip(&elements) {
            let ids = t.map(|v| v + first);
            self.add_triangle(ids[0], ids[1], ids[2]);
            self.membrane_indices.extend_from_slice(&ids);
            self.membrane_inverse_rest.push(element.inverse_rest());
            self.membrane_measure.push(element.measure());
            let (selector, coefficients) = material.membrane.encode();
            self.membrane_model.push(selector);
            self.membrane_mu.push(coefficients[0]);
            self.membrane_lambda.push(coefficients[1]);
            self.membrane_weft.push(coefficients[2]);
            self.membrane_viscosity.push(material.viscosity);
        }
        let hinge_base = self.hinge_stiffness.len() as u32;
        for ((ids, rest_angle), stiffness) in hinges.into_iter().zip(hinge_stiffness) {
            self.hinge_indices.extend(ids.map(|v| v + first));
            self.hinge_stiffness.push(stiffness);
            self.hinge_rest_angle.push(rest_angle);
        }
        for ((a, b), k) in couplings {
            self.hinge_coupling
                .push((a as u32 + hinge_base, b as u32 + hinge_base, k));
        }
        if let Some(max_stretch) = material.max_stretch {
            for &(a, b) in edges.keys() {
                let rest = (vertices[b as usize] - vertices[a as usize]).length();
                self.stretch_limit_indices.extend([a + first, b + first]);
                self.stretch_limit_rest.push(rest);
                self.stretch_limit_max.push(max_stretch);
            }
        }

        let id = ClothMeshId(self.cloth_mesh_first_particle.len() as u32);
        if self.cloth_mesh_tri_offsets.is_empty() {
            self.cloth_mesh_tri_offsets.push(tri_start);
        }
        self.cloth_mesh_tri_offsets
            .push((self.tri_indices.len() / 3) as u32);
        self.cloth_mesh_first_particle.push(first);
        self.cloth_mesh_particle_count.push(vertices.len() as u32);
        self.cloth_mesh_self_collision.push(false);
        Ok(id)
    }

    /// Add a rectangular cloth of `nx * ny` vertices spanning `u_axis` and `v_axis`
    /// from `origin`, every quad split along the same diagonal so all vertices are alike. The
    /// warp runs along `u_axis`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_cloth_sheet(
        &mut self,
        origin: Vec3,
        u_axis: Vec3,
        v_axis: Vec3,
        nx: u32,
        ny: u32,
        material: ClothMaterial,
        particle_radius: Real,
        world: WorldId,
    ) -> Result<ClothGrid> {
        if nx < 2 || ny < 2 {
            return Err(Error::Build(
                "add_cloth_sheet: needs at least 2 x 2 vertices".into(),
            ));
        }
        let du = u_axis / (nx - 1) as Real;
        let dv = v_axis / (ny - 1) as Real;
        let vertices: Vec<Vec3> = (0..ny)
            .flat_map(|iy| (0..nx).map(move |ix| origin + du * ix as Real + dv * iy as Real))
            .collect();
        let id = |ix: u32, iy: u32| iy * nx + ix;
        let mut triangles = Vec::with_capacity(2 * ((nx - 1) * (ny - 1)) as usize);
        for iy in 0..ny - 1 {
            for ix in 0..nx - 1 {
                let (a, b, c, d) = (
                    id(ix, iy),
                    id(ix + 1, iy),
                    id(ix + 1, iy + 1),
                    id(ix, iy + 1),
                );
                triangles.extend([[a, b, c], [a, c, d]]);
            }
        }
        let first = self.particle_mass.len() as u32;
        let mesh = self.add_cloth_mesh_with_threads(
            &vertices,
            &triangles,
            material,
            ClothThreads::Warp(u_axis),
            particle_radius,
            world,
        )?;
        Ok(ClothGrid {
            mesh,
            first,
            nx,
            ny,
        })
    }
}

/// Per-vertex CSR of `(element, order)` pairs over elements of `arity` vertices.
pub(super) fn element_adjacency(
    particle_count: usize,
    indices: &[u32],
    arity: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut count = vec![0u32; particle_count + 1];
    for &v in indices {
        count[v as usize + 1] += 2;
    }
    for v in 0..particle_count {
        count[v + 1] += count[v];
    }
    let mut cursor = count.clone();
    let mut pairs = vec![0u32; indices.len() * 2];
    for (k, &v) in indices.iter().enumerate() {
        let slot = cursor[v as usize] as usize;
        pairs[slot] = (k / arity) as u32;
        pairs[slot + 1] = (k % arity) as u32;
        cursor[v as usize] += 2;
    }
    (count, pairs)
}

/// Mutual colouring neighbours of every pair of vertices within an element.
pub(super) fn element_pairs(indices: &[u32], arity: usize) -> Vec<(u32, u32)> {
    indices
        .chunks_exact(arity)
        .flat_map(|e| (0..arity).flat_map(move |i| (i + 1..arity).map(move |j| (e[i], e[j]))))
        .collect()
}

/// Colouring pairs between the vertices of every two coupled hinges.
pub(super) fn coupled_hinge_pairs(
    hinge_indices: &[u32],
    couplings: &[(u32, u32, Real)],
) -> Vec<(u32, u32)> {
    let hinge = |h: u32| &hinge_indices[4 * h as usize..4 * h as usize + 4];
    couplings
        .iter()
        .flat_map(|&(a, b, _)| {
            hinge(a)
                .iter()
                .flat_map(move |&u| hinge(b).iter().map(move |&v| (u, v)))
        })
        .filter(|(u, v)| u != v)
        .collect()
}

/// Symmetric per-hinge CSR `(offsets, other hinge, stiffness)` of hinge couplings.
pub(super) fn hinge_coupling_csr(
    hinge_count: usize,
    couplings: &[(u32, u32, Real)],
) -> (Vec<u32>, Vec<u32>, Vec<Real>) {
    let mut offsets = vec![0u32; hinge_count + 1];
    for &(a, b, _) in couplings {
        offsets[a as usize + 1] += 1;
        offsets[b as usize + 1] += 1;
    }
    for h in 0..hinge_count {
        offsets[h + 1] += offsets[h];
    }
    let mut cursor = offsets.clone();
    let mut other = vec![0u32; 2 * couplings.len()];
    let mut stiffness = vec![0.0; 2 * couplings.len()];
    for &(a, b, k) in couplings {
        for (from, to) in [(a, b), (b, a)] {
            let slot = cursor[from as usize] as usize;
            other[slot] = to;
            stiffness[slot] = k;
            cursor[from as usize] += 1;
        }
    }
    (offsets, other, stiffness)
}

/// Edge stretch limits of springs with `max_stretch < 1` and of cloth edges.
pub(super) struct StretchLimits {
    pub indices: Vec<u32>,
    pub rest: Vec<Real>,
    pub max: Vec<Real>,
    pub upstream: Vec<u32>,
    pub batch_offsets: Vec<u32>,
}

/// Orders limits by graph distance from pinned particles (zero inverse mass), so one
/// sweep pulls chains taut from their anchors, then colours each distance level into
/// batches whose limits share no particle. `upstream` is 1 when the first endpoint is
/// nearer an anchor (only the second moves), 2 for the reverse and 0 for mass weighting.
pub(super) fn stretch_limits(
    inv_mass: &[Real],
    spring_a: &[u32],
    spring_b: &[u32],
    spring_rest: &[Real],
    spring_max_stretch: &[Real],
    cloth_indices: &[u32],
    cloth_rest: &[Real],
    cloth_max: &[Real],
) -> StretchLimits {
    let mut limits: Vec<([u32; 2], Real, Real)> = (0..spring_a.len())
        .filter(|&s| (0.0..1.0).contains(&spring_max_stretch[s]))
        .map(|s| {
            (
                [spring_a[s], spring_b[s]],
                spring_rest[s],
                spring_max_stretch[s],
            )
        })
        .collect();
    limits.extend(
        cloth_indices
            .chunks_exact(2)
            .zip(cloth_rest.iter().zip(cloth_max))
            .map(|(e, (&r, &m))| ([e[0], e[1]], r, m)),
    );
    let mut neighbours = vec![Vec::new(); inv_mass.len()];
    for (e, _, _) in &limits {
        neighbours[e[0] as usize].push(e[1]);
        neighbours[e[1] as usize].push(e[0]);
    }
    let mut depth = vec![u32::MAX; inv_mass.len()];
    let mut queue = std::collections::VecDeque::new();
    for (p, &w) in inv_mass.iter().enumerate() {
        if w <= 0.0 && !neighbours[p].is_empty() {
            depth[p] = 0;
            queue.push_back(p);
        }
    }
    while let Some(p) = queue.pop_front() {
        for &q in &neighbours[p] {
            if depth[q as usize] == u32::MAX {
                depth[q as usize] = depth[p] + 1;
                queue.push_back(q as usize);
            }
        }
    }
    let level = |e: [u32; 2]| depth[e[0] as usize].min(depth[e[1] as usize]);
    let mut order: Vec<usize> = (0..limits.len()).collect();
    order.sort_by_key(|&i| level(limits[i].0));
    let mut out = StretchLimits {
        indices: Vec::new(),
        rest: Vec::new(),
        max: Vec::new(),
        upstream: Vec::new(),
        batch_offsets: vec![0],
    };
    for group in order.chunk_by(|&i, &j| level(limits[i].0) == level(limits[j].0)) {
        let verts: Vec<Vec<u32>> = group.iter().map(|&i| limits[i].0.to_vec()).collect();
        for color in molla_math::group_by_color(&molla_math::color_constraints(&verts)) {
            for k in color {
                let (e, rest, max) = limits[group[k]];
                let (da, db) = (depth[e[0] as usize], depth[e[1] as usize]);
                out.indices.extend(e);
                out.rest.push(rest);
                out.max.push(max);
                out.upstream.push(if da < db {
                    1
                } else if db < da {
                    2
                } else {
                    0
                });
            }
            out.batch_offsets.push(out.rest.len() as u32);
        }
    }
    out
}
