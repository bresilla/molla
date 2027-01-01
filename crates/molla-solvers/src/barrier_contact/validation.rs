use super::broad_phase::PairSearch;
use super::{BarrierObstacle, BarrierShell, Error, Real, Result, Vec3};
use glam::DVec2 as Vec2;
use std::collections::{BTreeMap, BTreeSet};

fn invalid(name: &str) -> Error {
    Error::Solver(format!("barrier: invalid {name}"))
}

pub(super) fn finite_scalars(values: &[Real], stage: &str) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid(stage));
    }
    Ok(())
}

pub(super) fn finite_vectors(values: &[Vec3], stage: &str) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid(stage));
    }
    Ok(())
}

/// The last surface found free of crossings and touching pairs.
#[derive(Clone, Default)]
pub(super) struct ClearMesh {
    positions: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    edges: Vec<[u32; 2]>,
    owners: Vec<Option<u32>>,
}

impl ClearMesh {
    pub(super) fn of(x: &[Vec3], shell: &BarrierShell) -> Self {
        Self {
            positions: x.to_vec(),
            triangles: shell.triangles.clone(),
            edges: shell.collision_edges.clone(),
            owners: shell.proxy_of.clone(),
        }
    }

    /// Whether this is the surface of `shell` at `x`.
    fn holds(&self, x: &[Vec3], shell: &BarrierShell) -> bool {
        self.positions == x
            && self.triangles == shell.triangles
            && self.edges == shell.collision_edges
            && self.owners == shell.proxy_of
    }
}

impl BarrierShell {
    pub(super) fn validate_inputs(&self) -> Result<Vec<Real>> {
        let n = self.positions.len();
        if self.velocities.len() != n
            || self.masses.len() != n
            || self.pinned.len() != n
            || self.proxy_of.len() != n
            || self.vertex_ksum.len() != n
            || self.tets.len() != self.tet_v0.len()
            || self.edge_run.len() != self.collision_edges.len()
            || self.edge_rest.len() != self.collision_edges.len()
        {
            return Err(invalid("state or topology lengths"));
        }
        if self
            .positions
            .iter()
            .chain(&self.velocities)
            .any(|v| !v.is_finite())
            || self.masses.iter().any(|m| !m.is_finite() || *m <= 0.0)
        {
            return Err(invalid("particle state"));
        }
        if !self.gravity.is_finite() || !self.air.is_valid() {
            return Err(invalid("gravity or air"));
        }
        if self.forces.len() != n
            || self.forces.iter().any(|f| !f.is_finite())
            || self
                .forces
                .iter()
                .zip(&self.proxy_of)
                .any(|(f, proxy)| proxy.is_some() && *f != Vec3::ZERO)
        {
            return Err(invalid("external forces"));
        }
        let ids_valid = |ids: &[u32]| {
            ids.iter()
                .enumerate()
                .all(|(i, &v)| (v as usize) < n && !ids[..i].contains(&v))
        };
        if !self.air_triangles.iter().all(|t| ids_valid(t)) {
            return Err(invalid("air triangles"));
        }
        let mut stiffness = vec![0.0; n];
        for s in &self.springs {
            if !ids_valid(&[s.a, s.b])
                || !s.rest.is_finite()
                || s.rest < 0.0
                || !s.k.is_finite()
                || s.k < 0.0
                || (self.params.strain_limit.is_some() && s.rest == 0.0)
            {
                return Err(invalid("spring or strain limit"));
            }
            stiffness[s.a as usize] += s.k;
            stiffness[s.b as usize] += s.k;
        }
        if stiffness.iter().any(|v: &Real| !v.is_finite()) {
            return Err(invalid("incident stiffness"));
        }
        let mut expected_edges = BTreeSet::new();
        for t in &self.triangles {
            if !ids_valid(t) {
                return Err(invalid("triangle indices"));
            }
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                expected_edges.insert((a.min(b), a.max(b)));
            }
        }
        let mut actual_edges = BTreeSet::new();
        let mut runs = BTreeMap::new();
        for (e, provenance) in self.collision_edges.iter().zip(&self.edge_run) {
            if !ids_valid(e) {
                return Err(invalid("collision edge"));
            }
            if let Some((run, index)) = provenance {
                if runs.insert((*run, *index), *e).is_some() {
                    return Err(invalid("edge run"));
                }
            } else {
                actual_edges.insert((e[0].min(e[1]), e[0].max(e[1])));
            }
        }
        if actual_edges != expected_edges {
            return Err(invalid("derived triangle edges; use with_triangles"));
        }
        for ((run, index), e) in &runs {
            if *index > 0
                && !runs
                    .get(&(*run, index - 1))
                    .is_some_and(|prev| e.iter().any(|i| prev.contains(i)))
            {
                return Err(invalid("edge run adjacency"));
            }
        }
        for (tet, rest) in self.tets.iter().zip(&self.tet_v0) {
            if !ids_valid(&tet.ids)
                || !tet.kv.is_finite()
                || tet.kv < 0.0
                || !rest.is_finite()
                || *rest == 0.0
            {
                return Err(invalid("tet or rest volume"));
            }
        }
        for o in &self.obstacles {
            let valid = match *o {
                BarrierObstacle::HalfSpace { n, offset } => {
                    n.is_finite()
                        && (n.length_squared() - 1.0).abs() <= 1.0e-8
                        && offset.is_finite()
                }
                BarrierObstacle::Sphere { center, radius } => {
                    center.is_finite() && radius.is_finite() && radius > 0.0
                }
            };
            if !valid {
                return Err(invalid("obstacle"));
            }
        }
        let mut expected_proxy = vec![None; n];
        for (i, body) in self.affine_bodies.iter().enumerate() {
            let end = body
                .proxy_start
                .checked_add(body.proxy_count)
                .filter(|&end| end <= n)
                .ok_or_else(|| invalid("affine proxy range"))?;
            if body.proxy_count == 0
                || body.rest.len() != body.proxy_count
                || body.rest.iter().any(|p| !p.is_finite())
                || !body.p.is_finite()
                || !body.a_mat.is_finite()
                || !body.v_p.is_finite()
                || !body.v_a.is_finite()
                || !body.mass.is_finite()
                || body.mass <= 0.0
                || !body.kappa_ortho.is_finite()
                || body.kappa_ortho < 0.0
                || !body.j_mat.is_finite()
                || !body.j_mat.determinant().is_finite()
                || body.j_mat.determinant() <= 0.0
            {
                return Err(invalid("affine state or inertia"));
            }
            let j = body.j_mat;
            let scale = j
                .to_cols_array()
                .iter()
                .map(|v| v.abs())
                .fold(0.0, Real::max);
            let asymmetry = (j - j.transpose())
                .to_cols_array()
                .iter()
                .map(|v| v.abs())
                .fold(0.0, Real::max);
            let minor = j.x_axis.x * j.y_axis.y - j.x_axis.y * j.y_axis.x;
            if asymmetry > 64.0 * Real::EPSILON * scale
                || j.x_axis.x <= 0.0
                || !minor.is_finite()
                || minor <= 0.0
                || !j.inverse().is_finite()
            {
                return Err(invalid("affine positive-definite inertia"));
            }
            for owner in &mut expected_proxy[body.proxy_start..end] {
                if owner.replace(i as u32).is_some() {
                    return Err(invalid("overlapping affine proxies"));
                }
            }
        }
        if expected_proxy != self.proxy_of {
            return Err(invalid("affine proxy ownership"));
        }
        Ok(stiffness)
    }

    pub(super) fn validate_geometry(&self, x: &[Vec3], stage: &str, contacts: bool) -> Result<()> {
        let fail =
            |what: &str| Error::Solver(format!("barrier: {stage} geometry rejected: {what}"));
        if x.len() != self.positions.len() || x.iter().any(|p| !p.is_finite()) {
            return Err(fail("nonfinite state"));
        }
        for element in &self.elastic_elements {
            element.validate(x)?;
        }
        for t in &self.triangles {
            let area2 = (x[t[1] as usize] - x[t[0] as usize])
                .cross(x[t[2] as usize] - x[t[0] as usize])
                .length_squared();
            if !area2.is_finite() || area2 <= 0.0 {
                return Err(fail("degenerate triangle"));
            }
        }
        for (t, &rest) in self.tets.iter().zip(&self.tet_v0) {
            let volume = Self::tet_volume(x, t.ids);
            if !volume.is_finite() || volume == 0.0 || (volume < 0.0) != (rest < 0.0) {
                return Err(fail("degenerate or inverted tet"));
            }
        }
        if let Some(limit) = self.params.strain_limit {
            for s in &self.springs {
                let ratio = (x[s.a as usize] - x[s.b as usize]).length() / s.rest;
                if !ratio.is_finite() || ratio >= limit {
                    return Err(fail("strain limit"));
                }
            }
        }
        if contacts {
            for (i, &p) in x.iter().enumerate() {
                if self.pinned[i] {
                    continue;
                }
                for o in &self.obstacles {
                    let gap = o.distance(p).0;
                    if !gap.is_finite() || gap <= 0.0 {
                        return Err(fail("obstacle INTERSECTS or nonfinite distance"));
                    }
                }
            }
            if self.clear_mesh.holds(x, self) {
                return Ok(());
            }
            if let Some((e, t)) = self.crossing_at(x) {
                return Err(fail(&format!(
                    "mesh INTERSECTS, edge {e:?} and triangle {t:?}"
                )));
            }
            let (_, gap) = self.near_pairs(x, &mut PairSearch::default());
            if gap <= 0.0 {
                return Err(fail("self-contact INTERSECTS"));
            }
        }
        Ok(())
    }

    pub(super) fn candidate_velocities(&self, x: &[Vec3], h: Real) -> Result<Vec<Vec3>> {
        let velocities: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                if self.pinned[i] {
                    Vec3::ZERO
                } else {
                    (p - self.positions[i]) / h
                }
            })
            .collect();
        if velocities.iter().any(|v| !v.is_finite()) {
            return Err(invalid("accepted velocity"));
        }
        Ok(velocities)
    }
}

pub(super) fn segment_triangle(
    p0: Vec3,
    q0: Vec3,
    a: Vec3,
    b0: Vec3,
    c0: Vec3,
    shared: [bool; 2],
) -> bool {
    if shared[0] && shared[1] {
        return false;
    }
    let scale = [p0 - a, q0 - a, b0 - a, c0 - a]
        .iter()
        .map(|v| v.abs().max_element())
        .fold(0.0, Real::max);
    if !scale.is_finite() || scale <= 0.0 {
        return true;
    }
    let [p, q, b, c] = [p0 - a, q0 - a, b0 - a, c0 - a].map(|v| v / scale);
    let normal = b.cross(c);
    if !normal.is_finite() || normal.length_squared() == 0.0 {
        return true;
    }
    let magnitude = [p0, q0, a, b0, c0]
        .iter()
        .map(|v| v.abs().max_element())
        .fold(scale, Real::max);
    let eps = 32.0 * Real::EPSILON * (magnitude / scale).max(1.0);
    let plane_eps = eps * normal.abs().element_sum();
    let d0 = normal.dot(p);
    let d1 = normal.dot(q);
    let far = if shared[0] { d1 } else { d0 };
    if shared[0] != shared[1] && far.abs() > plane_eps {
        return false;
    }
    if (d0 > plane_eps && d1 > plane_eps) || (d0 < -plane_eps && d1 < -plane_eps) {
        return false;
    }
    let abs = normal.abs();
    let axis = if abs.x >= abs.y && abs.x >= abs.z {
        0
    } else if abs.y >= abs.z {
        1
    } else {
        2
    };
    let project = |p: Vec3| match axis {
        0 => Vec2::new(p.y, p.z),
        1 => Vec2::new(p.x, p.z),
        _ => Vec2::new(p.x, p.y),
    };
    let corners = [Vec2::ZERO, project(b), project(c)];
    let cross = |a: Vec2, b: Vec2| a.x * b.y - a.y * b.x;
    let orientation = cross(corners[1], corners[2]).signum();
    let inside = |p: Vec2| {
        (0..3).all(|i| {
            let e = corners[(i + 1) % 3] - corners[i];
            orientation * cross(e, p - corners[i]) >= -eps * e.length()
        })
    };
    let retained = |t: Real| (0.0..=1.0).contains(&t);
    if d0.abs() > plane_eps || d1.abs() > plane_eps {
        let t = d0 / (d0 - d1);
        return !t.is_finite() || (retained(t) && inside(project(p + (q - p) * t)));
    }
    if shared[0] != shared[1] {
        // One end at a corner: the segment enters the triangle only inside that corner's angle.
        let (apex, far) = if shared[0] { (p0, q) } else { (q0, p) };
        let Some(k) = [a, b0, c0].iter().position(|&corner| corner == apex) else {
            return true;
        };
        let w = project(far) - corners[k];
        let u = corners[(k + 1) % 3] - corners[k];
        let v = corners[(k + 2) % 3] - corners[k];
        let tol = eps * w.length();
        return orientation * cross(u, w) >= -tol * u.length()
            && orientation * cross(w, v) >= -tol * v.length();
    }
    let p = project(p);
    let q = project(q);
    if inside(p) || inside(q) {
        return true;
    }
    let d = q - p;
    for i in 0..3 {
        let start = corners[i];
        let e = corners[(i + 1) % 3] - start;
        let denominator = cross(d, e);
        if denominator.abs() > eps * d.length() * e.length() {
            let t = cross(start - p, e) / denominator;
            let s = cross(start - p, d) / denominator;
            if retained(t) && (-eps..=1.0 + eps).contains(&s) {
                return true;
            }
        } else if d.length_squared() > 0.0 && cross(start - p, d).abs() <= eps * d.length() {
            let t0 = (start - p).dot(d) / d.length_squared();
            let t1 = (start + e - p).dot(d) / d.length_squared();
            let lo = t0.min(t1).max(0.0);
            let hi = t0.max(t1).min(1.0);
            if lo <= hi {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::BarrierParams;
    use super::*;

    /// An edge that leaves a triangle's corner beside the triangle, almost in its plane.
    #[test]
    fn an_edge_beside_its_neighbour_does_not_cross_it() {
        let shared = Vec3::new(0.22704058741485755, 0.2505355234707808, 0.40959371473376566);
        let far = Vec3::new(0.21078452375312418, 0.2389528439168967, 0.32398408108272647);
        let a = Vec3::new(0.2580645448728781, 0.3337478219231083, 0.3959607217914227);
        let b = Vec3::new(0.21283931726389804, 0.2459292537916014, 0.3191066673996328);
        assert!(!segment_triangle(shared, far, a, b, shared, [true, false]));
        assert!(!segment_triangle(far, shared, a, b, shared, [false, true]));
    }

    /// An edge in the triangle's plane that runs from its corner into it crosses it.
    #[test]
    fn an_edge_flat_on_its_neighbour_crosses_it() {
        let [a, b, c] = [Vec3::ZERO, Vec3::X, Vec3::Z];
        for far in [Vec3::new(0.3, 0.0, 0.3), Vec3::new(2.0, 0.0, 1.0)] {
            assert!(segment_triangle(a, far, a, b, c, [true, false]));
            assert!(segment_triangle(far, a, a, b, c, [false, true]));
        }
        assert!(!segment_triangle(a, -Vec3::X, a, b, c, [true, false]));
    }

    /// An edge from a corner of a triangle, folded back to `height` over it, at many poses.
    #[test]
    fn an_edge_folded_over_its_neighbour_does_not_cross_it() {
        for height in [1.0e-3, 1.0e-5, 1.0e-7] {
            for k in 0..400 {
                let turn = molla_math::Quat::from_euler(
                    glam::EulerRot::XYZ,
                    k as Real * 0.71,
                    k as Real * 1.37,
                    k as Real * 0.29,
                );
                let origin = Vec3::new(0.3, 0.7, -0.2) + turn * Vec3::splat(0.1);
                let at = |x: Real, y: Real, z: Real| origin + turn * Vec3::new(x, y, z);
                let far = at(0.05, 0.04, height);
                let mut corners = [at(0.0, 0.0, 0.0), at(0.09, 0.0, 0.0), at(0.0, 0.09, 0.0)];
                let shared = corners[0];
                corners.rotate_left(k % 3);
                let [a, b, c] = corners;
                assert!(
                    !segment_triangle(shared, far, a, b, c, [true, false]),
                    "height {height}, pose {k}"
                );
            }
        }
    }

    /// Two triangles 1 cm apart and a lone vertex below them.
    fn layers() -> BarrierShell {
        let corners = [(0.0, 0.0), (0.1, 0.0), (0.0, 0.1)];
        let mut positions = Vec::new();
        for y in [0.0, 0.01] {
            positions.extend(corners.map(|(x, z)| Vec3::new(x, y, z)));
        }
        positions.push(Vec3::new(0.03, -0.05, 0.3));
        let masses = vec![1.0e-3; positions.len()];
        BarrierShell::new(
            positions,
            masses,
            Vec::new(),
            Vec::new(),
            BarrierParams::default(),
        )
        .unwrap()
        .with_triangles(vec![[0, 1, 2], [3, 4, 5]])
    }

    fn checked(shell: &BarrierShell) -> Result<()> {
        shell.validate_geometry(&shell.positions, "initial", true)
    }

    /// A surface marked clear is not searched again; one that differs from it in positions,
    /// triangles, edges or bodies is.
    #[test]
    fn only_the_same_surface_skips_the_crossing_check() {
        let changes: [fn(&mut BarrierShell); 4] = [
            |shell| shell.positions[3] = Vec3::new(0.03, -0.02, 0.03),
            |shell| shell.triangles[1] = [3, 4, 6],
            |shell| shell.collision_edges.push([3, 6]),
            |shell| shell.proxy_of = vec![None; shell.positions.len()],
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut shell = layers();
            if i == 3 {
                shell.positions[3] = Vec3::new(0.03, -0.02, 0.03);
                shell.proxy_of = vec![Some(0); shell.positions.len()];
            }
            checked(&shell).unwrap();
            shell.clear_mesh = ClearMesh::of(&shell.positions, &shell);
            checked(&shell).unwrap();
            change(&mut shell);
            let error = checked(&shell).unwrap_err().to_string();
            assert!(error.contains("INTERSECTS"), "change {i}: {error}");
            shell.clear_mesh = ClearMesh::of(&shell.positions, &shell);
            checked(&shell).unwrap();
        }
    }

    /// Two yarns that meet in one point, without a triangle, are rejected.
    #[test]
    fn touching_edges_are_rejected() {
        let ends = [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z];
        let shell = |lift: Real| {
            let mut positions = ends.to_vec();
            positions[2].y += lift;
            positions[3].y += lift;
            BarrierShell::new(
                positions,
                vec![1.0; 4],
                Vec::new(),
                Vec::new(),
                BarrierParams::default(),
            )
            .unwrap()
            .with_collision_edges(vec![[0, 1], [2, 3]])
        };
        checked(&shell(1.0e-4)).unwrap();
        let error = checked(&shell(0.0)).unwrap_err().to_string();
        assert!(error.contains("self-contact INTERSECTS"), "{error}");
    }
}
