use super::*;
use molla_geometry::MeshBvh;

/// Primitives per BVH leaf.
const LEAF: usize = 4;

/// Bounding-volume hierarchies over a shell's triangles and its collision edges at one
/// configuration; an edge is a triangle with its second corner repeated.
pub(super) struct ShellBvh {
    triangles: MeshBvh,
    edges: MeshBvh,
}

/// Distance (in d̂) a search reaches beyond what it was asked for.
const SKIN: Real = 2.0;

/// The pairs of one search, used again while the points have moved little against each other.
#[derive(Default)]
pub(super) struct PairSearch {
    reach: Real,
    at: Vec<Vec3>,
    pairs: Vec<SelfPair>,
}

impl PairSearch {
    /// Bound on how much the distance between two points of the surface has changed since the
    /// search: the diagonal of the box around the displacements of the vertices.
    fn drift(&self, x: &[Vec3]) -> Real {
        if self.at.len() != x.len() || x.is_empty() {
            return Real::INFINITY;
        }
        let first = x[0] - self.at[0];
        let (lo, hi) = x
            .iter()
            .zip(&self.at)
            .map(|(x, at)| *x - *at)
            .fold((first, first), |(lo, hi), d| (lo.min(d), hi.max(d)));
        (hi - lo).length()
    }
}

impl BarrierShell {
    pub(super) fn shell_bvh(&self, x: &[Vec3]) -> ShellBvh {
        let segments: Vec<[u32; 3]> = self
            .collision_edges
            .iter()
            .map(|e| [e[0], e[1], e[1]])
            .collect();
        ShellBvh {
            triangles: MeshBvh::build(x, &self.triangles, LEAF),
            edges: MeshBvh::build(x, &segments, LEAF),
        }
    }

    /// Triangles whose boxes come within `reach` of the box `lo..hi`.
    fn triangles_near(bvh: &ShellBvh, lo: Vec3, hi: Vec3, reach: Real, out: &mut Vec<u32>) {
        out.clear();
        let pad = Vec3::splat(reach);
        bvh.triangles
            .triangles_overlapping_aabb(lo - pad, hi + pad, out);
    }

    /// Collision edges whose boxes come within `reach` of the box `lo..hi`.
    fn edges_near(bvh: &ShellBvh, lo: Vec3, hi: Vec3, reach: Real, out: &mut Vec<u32>) {
        out.clear();
        let pad = Vec3::splat(reach);
        bvh.edges
            .triangles_overlapping_aabb(lo - pad, hi + pad, out);
    }

    /// Every non-adjacent vertex-triangle and edge-edge pair closer than `reach` at `x`, with
    /// its distance: vertex-triangle pairs by triangle then vertex, then edge pairs in order.
    pub(super) fn self_pairs_within(
        &self,
        x: &[Vec3],
        bvh: &ShellBvh,
        reach: Real,
    ) -> Vec<(SelfPair, Real)> {
        let mut hits = Vec::new();
        let mut vertex_triangles = Vec::new();
        for (v, &p) in x.iter().enumerate() {
            let v = v as u32;
            Self::triangles_near(bvh, p, p, reach, &mut hits);
            for &t in &hits {
                let tri = self.triangles[t as usize];
                if !tri.contains(&v) && !self.same_body(v, tri[0]) {
                    vertex_triangles.push((t, v));
                }
            }
        }
        vertex_triangles.sort_unstable();
        let mut out = Vec::new();
        for (t, v) in vertex_triangles {
            let pair = self.vertex_triangle(x, v, t);
            if pair.1 < reach {
                out.push(pair);
            }
        }
        let mut edge_pairs = Vec::new();
        for (i, e1) in self.collision_edges.iter().enumerate() {
            let (p, q) = (x[e1[0] as usize], x[e1[1] as usize]);
            Self::edges_near(bvh, p.min(q), p.max(q), reach, &mut hits);
            for &j in &hits {
                let j = j as usize;
                let e2 = self.collision_edges[j];
                if j <= i
                    || e1[0] == e2[0]
                    || e1[0] == e2[1]
                    || e1[1] == e2[0]
                    || e1[1] == e2[1]
                    || self.same_body(e1[0], e2[0])
                    || self.chain_neighbors(i, j)
                {
                    continue;
                }
                edge_pairs.push((i as u32, j as u32));
            }
        }
        edge_pairs.sort_unstable();
        for (i, j) in edge_pairs {
            let pair = self.edge_edge(x, i, j);
            if pair.1 < reach {
                out.push(pair);
            }
        }
        out
    }

    /// Vertex `v` and the closest point of triangle `t` at `x`, with their distance.
    fn vertex_triangle(&self, x: &[Vec3], v: u32, t: u32) -> (SelfPair, Real) {
        let [a, b, c] = self.triangles[t as usize].map(|i| x[i as usize]);
        let w = Self::tri_closest_weights(x[v as usize], a, b, c);
        let gap = (x[v as usize] - (a * w[0] + b * w[1] + c * w[2])).length();
        (SelfPair::VertTri(v, t, w), gap)
    }

    /// The closest points of collision edges `i` and `j` at `x`, with their distance.
    fn edge_edge(&self, x: &[Vec3], i: u32, j: u32) -> (SelfPair, Real) {
        let [a0, a1] = self.collision_edges[i as usize].map(|i| x[i as usize]);
        let [b0, b1] = self.collision_edges[j as usize].map(|i| x[i as usize]);
        let (s, t) = Self::seg_closest_params(a0, a1, b0, b1);
        let gap = ((a0 * (1.0 - s) + a1 * s) - (b0 * (1.0 - t) + b1 * t)).length();
        (SelfPair::EdgeEdge(i, j, s, t), gap)
    }

    /// The pairs closer than `reach` at `x` with their gaps, in the order of
    /// [`Self::self_pairs_within`], from the last search as long as it covers them.
    pub(super) fn pairs_within(
        &self,
        x: &[Vec3],
        reach: Real,
        search: &mut PairSearch,
    ) -> Vec<(SelfPair, Real)> {
        // The margin covers the rounding of the gaps.
        let covered = (reach + search.drift(x)) * (1.0 + 1.0e-9) <= search.reach;
        if !covered {
            search.reach = reach + SKIN * self.params.dhat;
            search.at = x.to_vec();
            let found = self.self_pairs_within(x, &self.shell_bvh(x), search.reach);
            search.pairs = found.into_iter().map(|(pair, _)| pair).collect();
        }
        let now = search.pairs.iter().map(|pair| match *pair {
            SelfPair::VertTri(v, t, _) => self.vertex_triangle(x, v, t),
            SelfPair::EdgeEdge(i, j, _, _) => self.edge_edge(x, i, j),
        });
        now.filter(|(_, gap)| *gap < reach).collect()
    }

    /// Smallest non-adjacent vertex-triangle or edge-edge distance at `x`: pairs within a
    /// reach that grows fourfold from 3·d̂ until one is found or it spans every vertex.
    pub fn min_self_gap(&self, x: &[Vec3]) -> Real {
        if x.is_empty() {
            return Real::INFINITY;
        }
        let lo = x.iter().fold(x[0], |m, p| m.min(*p));
        let hi = x.iter().fold(x[0], |m, p| m.max(*p));
        let span = (hi - lo).length();
        let bvh = self.shell_bvh(x);
        let mut reach = (3.0 * self.params.dhat).max(Real::MIN_POSITIVE);
        loop {
            let gap = self
                .self_pairs_within(x, &bvh, reach)
                .iter()
                .map(|&(_, gap)| gap)
                .fold(Real::INFINITY, Real::min);
            if gap < reach || reach > span || !reach.is_finite() {
                return gap;
            }
            reach *= 4.0;
        }
    }

    /// First collision edge that crosses a triangle at `x`, or vertex that lies on one, given as
    /// an edge with equal ends.
    pub(super) fn crossing_at(&self, x: &[Vec3]) -> Option<([u32; 2], [u32; 3])> {
        let bvh = self.shell_bvh(x);
        let scale = x
            .iter()
            .fold(0.0, |m: Real, p| m.max(p.abs().max_element()));
        let pad = 32.0 * Real::EPSILON * scale.max(1.0e-12);
        let mut hits = Vec::new();
        for t in &self.triangles {
            let [a, b, c] = t.map(|i| x[i as usize]);
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            let eps = 32.0 * Real::EPSILON * lo.abs().max(hi.abs()).max_element().max(1.0e-12);
            let overlaps = |p: Vec3, q: Vec3| {
                p.min(q).cmple(hi + Vec3::splat(eps)).all()
                    && p.max(q).cmpge(lo - Vec3::splat(eps)).all()
            };
            Self::edges_near(&bvh, lo, hi, pad, &mut hits);
            for &e in &hits {
                let e = self.collision_edges[e as usize];
                if self.same_body(e[0], t[0]) {
                    continue;
                }
                let p = x[e[0] as usize];
                let q = x[e[1] as usize];
                if overlaps(p, q)
                    && validation::segment_triangle(
                        p,
                        q,
                        a,
                        b,
                        c,
                        [t.contains(&e[0]), t.contains(&e[1])],
                    )
                {
                    return Some((e, *t));
                }
            }
        }
        for (i, &p) in x.iter().enumerate() {
            Self::triangles_near(&bvh, p, p, pad, &mut hits);
            for &t in &hits {
                let t = self.triangles[t as usize];
                if t.contains(&(i as u32)) || self.same_body(i as u32, t[0]) {
                    continue;
                }
                let [a, b, c] = t.map(|k| x[k as usize]);
                let lo = a.min(b).min(c);
                let hi = a.max(b).max(c);
                let eps = 32.0 * Real::EPSILON * lo.abs().max(hi.abs()).max_element().max(1.0e-12);
                let inside =
                    p.cmple(hi + Vec3::splat(eps)).all() && p.cmpge(lo - Vec3::splat(eps)).all();
                if inside && validation::segment_triangle(p, p, a, b, c, [false; 2]) {
                    return Some(([i as u32; 2], t));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 12 x 12 sheet folded over itself with jitter, plus an arc of yarn of explicit edges
    /// threaded between the layers, and a lone particle above them.
    fn folded_shell() -> BarrierShell {
        let n = 12;
        let mut seed = 0x2545_f491_u64;
        let mut jitter = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as Real / (1u64 << 31) as Real - 0.5) * 4.0e-3
        };
        let mut positions = Vec::new();
        for j in 0..n {
            for i in 0..n {
                let s = i as Real * 0.02;
                let (x, y) = if s < 0.11 {
                    (s, 0.0)
                } else {
                    let angle = (s - 0.11) / 0.008;
                    if angle < std::f64::consts::PI {
                        (0.11 + 0.008 * angle.sin(), 0.008 * (1.0 - angle.cos()))
                    } else {
                        (0.11 - (s - 0.11 - 0.008 * std::f64::consts::PI), 0.016)
                    }
                };
                positions.push(Vec3::new(
                    x + jitter(),
                    y + jitter(),
                    j as Real * 0.02 + jitter(),
                ));
            }
        }
        let idx = |i: usize, j: usize| (j * n + i) as u32;
        let mut triangles = Vec::new();
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                triangles.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                triangles.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
            }
        }
        let start = positions.len() as u32;
        for k in 0..17 {
            let a = k as Real * 0.35;
            positions.push(Vec3::new(
                0.06 + 0.03 * a.cos(),
                0.008 + 0.002 * a.sin(),
                0.11 + 0.03 * a.sin(),
            ));
        }
        let yarn: Vec<[u32; 2]> = (0..16).map(|k| [start + k, start + k + 1]).collect();
        positions.push(Vec3::new(0.05, 0.03, 0.05));
        let masses = vec![1.0e-3; positions.len()];
        BarrierShell::new(
            positions,
            masses,
            Vec::new(),
            Vec::new(),
            BarrierParams::default(),
        )
        .unwrap()
        .with_triangles(triangles)
        .with_collision_edges(yarn)
    }

    /// The vertex-triangle and edge-edge pairs closer than `reach`, from every pair.
    fn every_pair_within(shell: &BarrierShell, x: &[Vec3], reach: Real) -> Vec<(SelfPair, Real)> {
        let mut out = Vec::new();
        for (t, tri) in shell.triangles.iter().enumerate() {
            let (a, b, c) = (x[tri[0] as usize], x[tri[1] as usize], x[tri[2] as usize]);
            for v in 0..x.len() as u32 {
                if tri.contains(&v) || shell.same_body(v, tri[0]) {
                    continue;
                }
                let w = BarrierShell::tri_closest_weights(x[v as usize], a, b, c);
                let gap = (x[v as usize] - (a * w[0] + b * w[1] + c * w[2])).length();
                if gap < reach {
                    out.push((SelfPair::VertTri(v, t as u32, w), gap));
                }
            }
        }
        for i in 0..shell.collision_edges.len() {
            let e1 = shell.collision_edges[i];
            for j in i + 1..shell.collision_edges.len() {
                let e2 = shell.collision_edges[j];
                if e1.iter().any(|v| e2.contains(v))
                    || shell.same_body(e1[0], e2[0])
                    || shell.chain_neighbors(i, j)
                {
                    continue;
                }
                let (a0, a1) = (x[e1[0] as usize], x[e1[1] as usize]);
                let (b0, b1) = (x[e2[0] as usize], x[e2[1] as usize]);
                let (s, t) = BarrierShell::seg_closest_params(a0, a1, b0, b1);
                let gap = ((a0 * (1.0 - s) + a1 * s) - (b0 * (1.0 - t) + b1 * t)).length();
                if gap < reach {
                    out.push((SelfPair::EdgeEdge(i as u32, j as u32, s, t), gap));
                }
            }
        }
        out
    }

    fn key(pair: &(SelfPair, Real)) -> String {
        format!("{:?}", pair)
    }

    #[test]
    fn bvh_pairs_match_every_pair_in_order() {
        let shell = folded_shell();
        let x = shell.positions.clone();
        let bvh = shell.shell_bvh(&x);
        for reach in [8.0e-3, 2.0e-2, 5.0e-2, 1.0] {
            let fast: Vec<_> = shell
                .self_pairs_within(&x, &bvh, reach)
                .iter()
                .map(key)
                .collect();
            let every: Vec<_> = every_pair_within(&shell, &x, reach)
                .iter()
                .map(key)
                .collect();
            assert!(!fast.is_empty(), "no pair within {reach}");
            assert_eq!(fast, every, "pairs within {reach}");
        }
    }

    /// A drifting, shaking shell whose upper layer sinks onto the lower one: every reused search
    /// gives the pairs of a fresh one, bit for bit and in the same order, and most calls reuse one.
    #[test]
    fn reused_searches_match_fresh_ones() {
        let shell = folded_shell();
        let reach = 8.0e-3;
        let mut search = PairSearch::default();
        let mut x = shell.positions.clone();
        let (mut searches, mut found) = (0, 0);
        for step in 0..60 {
            for (i, p) in x.iter_mut().enumerate() {
                let turn = (i * 7 + step * 13) as Real;
                *p += Vec3::new(5.0e-3, 0.0, 0.0);
                *p += Vec3::new(turn.sin(), turn.cos(), (1.7 * turn).sin()) * 1.5e-4;
                if i < 144 && i % 12 > 7 {
                    p.y -= 1.5e-4;
                }
            }
            let before = search.at.clone();
            let reused = shell.pairs_within(&x, reach, &mut search);
            searches += usize::from(search.at != before);
            found += reused.len();
            let fresh = shell.self_pairs_within(&x, &shell.shell_bvh(&x), reach);
            let text = |pairs: &[(SelfPair, Real)]| pairs.iter().map(key).collect::<Vec<_>>();
            assert_eq!(text(&reused), text(&fresh), "step {step}");
        }
        assert!(found > 1000, "only {found} pairs");
        assert!((2..=30).contains(&searches), "{searches} searches");
    }

    #[test]
    fn the_smallest_gap_is_the_smallest_of_every_pair() {
        let shell = folded_shell();
        let mut x = shell.positions.clone();
        for scale in [1.0, 3.0, 40.0] {
            for p in &mut x {
                *p *= scale;
            }
            let every = every_pair_within(&shell, &x, Real::INFINITY)
                .iter()
                .map(|&(_, gap)| gap)
                .fold(Real::INFINITY, Real::min);
            assert!(every > 3.0 * shell.params.dhat || scale == 1.0);
            assert_eq!(shell.min_self_gap(&x), every, "scale {scale}");
        }
    }

    #[test]
    fn crossings_are_found_through_the_bvh() {
        let shell = folded_shell();
        let x = shell.positions.clone();
        assert!(shell.crossing_at(&x).is_none());
        let mut crossed = x.clone();
        let tip = shell.positions.len() - 10;
        let lone = shell.positions.len() - 1;
        crossed[tip].y = -0.01;
        assert!(
            shell.crossing_at(&crossed).is_some(),
            "yarn through the sheet"
        );
        let mut touching = x.clone();
        let target = shell.triangles[30];
        touching[lone] =
            (x[target[0] as usize] + x[target[1] as usize] + x[target[2] as usize]) / 3.0;
        assert!(
            shell.crossing_at(&touching).is_some(),
            "a lone particle on a triangle"
        );
    }
}
