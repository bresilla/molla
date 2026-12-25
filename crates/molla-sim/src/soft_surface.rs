//! Raw soft-surface descriptors shared by simulation and geometry.
//!
//! `sim` owns the registry shape because these descriptors are model data:
//! contiguous particle ranges plus flat triangle/edge slices. Geometry owns the
//! acceleration structures and contact queries derived from this raw data.

use molla_math::Real;

use super::TetMeshId;

/// Sentinel for the "no third vertex" slot used when a surface extractor returns
/// boundary edges encoded as degenerate triangles `[a, b, INVALID_VERT]`.
pub const INVALID_VERT: u32 = u32::MAX;

/// Whether a soft surface comes from a tet mesh (boundary tris) or a cloth mesh
/// (tessellation tris).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SoftSurfaceKind {
    /// Boundary triangulation of a volumetric tet mesh.
    TetMesh,
    /// Cloth tessellation tris (already in `Model.tri_indices`).
    Cloth,
}

/// Stable identifier for a cloth surface added through the cloth builder.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ClothMeshId(pub u32);

impl ClothMeshId {
    /// Raw 0-based index.
    #[must_use]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// One soft-surface registry entry. References slices of two flat arrays:
/// - `vertex_offset..vertex_offset + vertex_count` indexes the model's shared
///   `particle_q` and `particle_inv_mass` buffers.
/// - `tri_offset..tri_offset + tri_count` indexes `Model.soft_surface_tris`.
#[derive(Copy, Clone, Debug)]
pub struct SoftSurface {
    /// Tet boundary tris vs cloth tris.
    pub kind: SoftSurfaceKind,
    /// First vertex (particle) belonging to this surface — index into
    /// `Model.particle_q`.
    pub vertex_offset: u32,
    /// Number of vertices owned by this surface.
    pub vertex_count: u32,
    /// First triangle in `Model.soft_surface_tris`.
    pub tri_offset: u32,
    /// Number of triangles in `Model.soft_surface_tris` belonging to this
    /// surface.
    pub tri_count: u32,
    /// First edge in `Model.soft_surface_edges`.
    pub edge_offset: u32,
    /// Number of edges in `Model.soft_surface_edges` belonging to this surface.
    pub edge_count: u32,
    /// Source tet mesh identifier when `kind == TetMesh`; `None` for cloth
    /// surfaces.
    pub tet_mesh_id: Option<TetMeshId>,
    /// Source cloth mesh identifier when `kind == Cloth`; `None` for tet
    /// surfaces.
    pub cloth_mesh_id: Option<ClothMeshId>,
    /// Whether this surface participates in self-collision.
    pub self_collision: bool,
    /// Coulomb friction coefficient at contacts on this surface.
    pub friction: Real,
    /// Restitution coefficient at contacts on this surface.
    pub restitution: Real,
}

/// Compute the boundary (outer-surface) triangles of a tet soup via the standard
/// "tris that belong to exactly one tet" pass.
#[must_use]
pub fn compute_tet_surface_triangles(tets: &[[u32; 4]]) -> Vec<[u32; 3]> {
    use std::collections::HashMap;

    if tets.is_empty() {
        return Vec::new();
    }

    let mut faces: HashMap<[u32; 3], (u32, [u32; 3])> = HashMap::new();
    for t in tets {
        let v0 = t[0];
        let v1 = t[1];
        let v2 = t[2];
        let v3 = t[3];
        let raw_faces: [[u32; 3]; 4] = [[v1, v2, v3], [v0, v3, v2], [v0, v1, v3], [v0, v2, v1]];
        for raw in raw_faces {
            let mut key = raw;
            key.sort_unstable();
            let entry = faces.entry(key).or_insert((0, raw));
            entry.0 += 1;
        }
    }

    let mut out: Vec<[u32; 3]> = faces
        .into_iter()
        .filter_map(|(_, (count, tri))| if count == 1 { Some(tri) } else { None })
        .collect();
    out.sort_unstable_by_key(|tri| {
        let mut k = *tri;
        k.sort_unstable();
        k
    });
    out
}

/// Compute the unique undirected edges from a triangle set.
#[must_use]
pub fn compute_surface_edges(tris: &[[u32; 3]]) -> Vec<[u32; 2]> {
    use std::collections::HashSet;
    if tris.is_empty() {
        return Vec::new();
    }
    let mut seen: HashSet<(u32, u32)> = HashSet::with_capacity(tris.len() * 3);
    let mut out: Vec<[u32; 2]> = Vec::with_capacity(tris.len() * 3);
    for tri in tris {
        let pairs = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (a, b) in pairs {
            if a == b {
                continue;
            }
            let key = if a < b { (a, b) } else { (b, a) };
            if seen.insert(key) {
                out.push([key.0, key.1]);
            }
        }
    }
    out
}

/// Per-particle CSR `(offsets, vertices)` of the other particles fewer than `rings` soft edges
/// away, each row sorted. `rings` of 1 leaves every row empty.
#[must_use]
pub fn soft_vertex_rings(
    particle_count: usize,
    edges: &[[u32; 2]],
    rings: u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut start = vec![0u32; particle_count + 1];
    for e in edges {
        start[e[0] as usize + 1] += 1;
        start[e[1] as usize + 1] += 1;
    }
    for i in 0..particle_count {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut next = vec![0u32; start[particle_count] as usize];
    for e in edges {
        for (a, b) in [(e[0], e[1]), (e[1], e[0])] {
            next[fill[a as usize] as usize] = b;
            fill[a as usize] += 1;
        }
    }
    let mut offsets = Vec::with_capacity(particle_count + 1);
    offsets.push(0u32);
    let mut out = Vec::new();
    let mut row = Vec::new();
    for v in 0..particle_count as u32 {
        row.clear();
        row.push(v);
        let mut frontier = 0;
        for _ in 1..rings {
            let end = row.len();
            for k in frontier..end {
                let u = row[k] as usize;
                for &w in &next[start[u] as usize..start[u + 1] as usize] {
                    if !row.contains(&w) {
                        row.push(w);
                    }
                }
            }
            frontier = end;
        }
        let mut ring = row[1..].to_vec();
        ring.sort_unstable();
        out.extend(ring);
        offsets.push(out.len() as u32);
    }
    (offsets, out)
}

/// First soft edge and soft triangle, by edge then triangle index, that cross at positions
/// `q`, as in [`soft_crossings`].
#[must_use]
pub fn first_soft_crossing(
    q: &[molla_math::Vec3],
    surfaces: &[SoftSurface],
    tris: &[[u32; 3]],
    edges: &[[u32; 2]],
) -> Option<(usize, usize)> {
    crossings(q, surfaces, tris, edges, true).first().copied()
}

/// Soft edges and soft triangles, by edge then triangle index, that cross at positions `q`.
/// Only pairs that can come into contact count: an edge and a triangle of different surfaces,
/// or of one self-colliding surface when they share no vertex.
#[must_use]
pub fn soft_crossings(
    q: &[molla_math::Vec3],
    surfaces: &[SoftSurface],
    tris: &[[u32; 3]],
    edges: &[[u32; 2]],
) -> Vec<(usize, usize)> {
    crossings(q, surfaces, tris, edges, false)
}

/// Crossing edge-triangle pairs in order, those of the first crossing edge only when `first`.
fn crossings(
    q: &[molla_math::Vec3],
    surfaces: &[SoftSurface],
    tris: &[[u32; 3]],
    edges: &[[u32; 2]],
    first: bool,
) -> Vec<(usize, usize)> {
    use molla_math::Vec3;
    let owner = |count: fn(&SoftSurface) -> (u32, u32), len: usize| {
        let mut of = vec![0usize; len];
        for (s, surface) in surfaces.iter().enumerate() {
            let (lo, n) = count(surface);
            of[lo as usize..(lo + n) as usize].fill(s);
        }
        of
    };
    let tri_surface = owner(|s| (s.tri_offset, s.tri_count), tris.len());
    let edge_surface = owner(|s| (s.edge_offset, s.edge_count), edges.len());
    let at = |i: u32| q[i as usize];
    let mut order: Vec<(Real, Real, usize)> = tris
        .iter()
        .enumerate()
        .map(|(t, tri)| {
            let xs = tri.map(|i| at(i).x);
            (xs[0].min(xs[1]).min(xs[2]), xs[0].max(xs[1]).max(xs[2]), t)
        })
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let widest = order.iter().map(|o| o.1 - o.0).fold(0.0, Real::max);
    let crosses = |p0: Vec3, p1: Vec3, [a, b, c]: [Vec3; 3]| {
        let (d, e1, e2) = (p1 - p0, b - a, c - a);
        let h = d.cross(e2);
        let det = e1.dot(h);
        if det.abs() <= 1.0e-12 * d.length() * e1.length() * e2.length() {
            return false;
        }
        let s = p0 - a;
        let u = s.dot(h) / det;
        let k = s.cross(e1);
        let v = d.dot(k) / det;
        let t = e2.dot(k) / det;
        (0.0..=1.0).contains(&u) && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&t)
    };
    let mut found = Vec::new();
    for (e, edge) in edges.iter().enumerate() {
        let (p0, p1) = (at(edge[0]), at(edge[1]));
        let (lo, hi) = (p0.x.min(p1.x), p0.x.max(p1.x));
        let begin = order.partition_point(|o| o.0 < lo - widest);
        let end = order.partition_point(|o| o.0 <= hi);
        let mut hits = Vec::new();
        for &(min_x, max_x, t) in &order[begin..end] {
            if max_x < lo {
                continue;
            }
            let (se, st) = (edge_surface[e], tri_surface[t]);
            if se == st && !surfaces[se].self_collision {
                continue;
            }
            let tri = tris[t];
            if tri.contains(&edge[0]) || tri.contains(&edge[1]) || min_x > hi {
                continue;
            }
            if crosses(p0, p1, tri.map(at)) {
                hits.push(t);
            }
        }
        hits.sort_unstable();
        found.extend(hits.into_iter().map(|t| (e, t)));
        if first && !found.is_empty() {
            break;
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_math::Vec3;

    /// A triangle in z = 0 pierced by one in x = 0.25: the second's edge `3 4` passes through
    /// the first at (0.25, 0.25, 0), and the first's edge `1 2` through the second at
    /// (0.25, 0.75, 0); the other edges miss.
    #[test]
    fn every_crossing_is_listed_and_the_first_one_leads() {
        let q = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::new(0.25, 0.25, -1.0),
            Vec3::new(0.25, 0.25, 1.0),
            Vec3::new(0.25, 2.0, 0.0),
        ];
        let tris = [[0, 1, 2], [3, 4, 5]];
        let edges = [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]];
        let surface = |k: u32| SoftSurface {
            kind: SoftSurfaceKind::Cloth,
            vertex_offset: 3 * k,
            vertex_count: 3,
            tri_offset: k,
            tri_count: 1,
            edge_offset: 3 * k,
            edge_count: 3,
            tet_mesh_id: None,
            cloth_mesh_id: None,
            self_collision: false,
            friction: 0.0,
            restitution: 0.0,
        };
        let surfaces = [surface(0), surface(1)];
        assert_eq!(
            soft_crossings(&q, &surfaces, &tris, &edges),
            vec![(1, 1), (3, 0)]
        );
        assert_eq!(
            first_soft_crossing(&q, &surfaces, &tris, &edges),
            Some((1, 1))
        );
    }
}
