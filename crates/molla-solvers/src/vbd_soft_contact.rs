//! Cross-mesh soft-vs-soft contact (VT + EE) — Stages 33 / 33.1.
//!
//! ### Stage 33 — Vertex-Triangle (VT) contact
//!
//! Walks every soft-surface vertex through the cross-mesh
//! [`crate::geometry::SoftBvh`] and emits one [`VtContact`] per
//! penetrating (or near-touching) vertex/triangle pair. The VBD
//! per-color solver consumes these contacts and adds a Hookean
//! penalty energy on the vertex side + an opposing barycentric-
//! weighted force distribution on the triangle's three vertices
//! (Newton's third law).
//!
//! ### Stage 33.1 — Edge-Edge (EE) contact
//!
//! VT alone misses cloth folds passing sideways through a tet —
//! e.g. a rope sliding edge-first through a triangle gap, where no
//! single vertex pierces a tri but two edges cross. EE catches the
//! case where two soft edges (one from each mesh) come within
//! `margin` of each other and applies a position projection that
//! pushes them apart along the edge-cross normal.
//!
//! Same-surface pairs are filtered out at this stage (self-collision
//! lands in Stage 33.3 with proper adjacency exclusion).

use crate::core::Result;
use crate::geometry::{SoftBvh, closest_point_on_triangle, vt_ccd, vt_ccd_normal};
use crate::math::{Real, Vec3};
use crate::sim::{Model, State};
use std::collections::HashMap;

/// One VT contact emitted by [`gather_vt_contacts`]. Both `vertex_*`
/// and `tri_*` references are global indices (into the flat
/// soft-surface arrays + `Model.particle_q`).
#[derive(Copy, Clone, Debug)]
pub struct VtContact {
    pub vertex_global_id: u32,
    pub vertex_surface: u32,
    pub tri_global_id: u32,
    pub tri_surface: u32,
    pub bary: [Real; 3],
    pub normal: [Real; 3],
    pub depth: Real,
    /// Stage 33.5 — Coulomb friction coefficient at the contact,
    /// `μ = sqrt(μ_a · μ_b)` (geometric mean).
    pub friction: Real,
    /// Stage 33.5 — restitution coefficient at the contact,
    /// `min(e_a, e_b)`.
    pub restitution: Real,
}

/// One EE (edge-edge) contact emitted by [`gather_ee_contacts`].
/// Both edges are referenced by their global edge index (into
/// `Model.soft_surface_edges`) plus the surface they belong to so the
/// projection sweep can apply the right per-vertex inverse mass.
#[derive(Copy, Clone, Debug)]
pub struct EeContact {
    /// Global edge index for the first edge (into
    /// `Model.soft_surface_edges`).
    pub edge_a_global_id: u32,
    /// Surface owning edge A (index into `Model.soft_surfaces`).
    pub edge_a_surface: u32,
    /// Global edge index for the second edge.
    pub edge_b_global_id: u32,
    /// Surface owning edge B.
    pub edge_b_surface: u32,
    /// Barycentric coordinate on edge A, `0 ≤ t_a ≤ 1`. The closest
    /// point on edge A is `(1 - t_a) · A0 + t_a · A1`.
    pub t_a: Real,
    /// Barycentric coordinate on edge B, `0 ≤ t_b ≤ 1`.
    pub t_b: Real,
    /// Unit-length contact normal pointing from edge B toward
    /// edge A. The penalty pushes edge-A's verts along `+normal`
    /// and edge-B's verts along `-normal`.
    pub normal: [Real; 3],
    /// Penetration depth: `(margin - segment_distance)` if positive,
    /// 0 otherwise.
    pub depth: Real,
}

/// Tagged union over the two cross-mesh soft contact flavours. The
/// single [`gather_soft_contacts`] / [`project_soft_contacts`] entry
/// points operate on `Vec<SoftContact>` so future contact kinds (e.g.
/// hybrid VE) can be threaded through the same pipeline without yet
/// another parallel type.
#[derive(Copy, Clone, Debug)]
pub enum SoftContact {
    Vt(VtContact),
    Ee(EeContact),
}

/// Gather both VT and EE contacts for the current state. Internally
/// concatenates the VT + EE narrow-phase results. Callers consume
/// `Vec<SoftContact>` directly via [`project_soft_contacts`].
pub fn gather_soft_contacts(
    model: &Model,
    state: &State,
    bvh: &SoftBvh,
    margin: Real,
) -> Vec<SoftContact> {
    let mut out: Vec<SoftContact> = Vec::new();
    for c in gather_vt_contacts(model, state, bvh, margin) {
        out.push(SoftContact::Vt(c));
    }
    for c in gather_ee_contacts(model, state, bvh, margin) {
        out.push(SoftContact::Ee(c));
    }
    out
}

/// Walk every soft-surface vertex; for each, BVH-query for nearby
/// triangles within `margin`; for each candidate tri (skipping
/// same-surface), compute the closest point on the triangle, the
/// signed distance, and the contact normal; emit a [`VtContact`] when
/// the depth is positive.
///
/// Per-vertex deduplication: only the **deepest** contact per
/// `(vertex, other_surface)` pair is emitted. Multiple candidate tris
/// near one vertex would otherwise stack penalty forces and over-
/// correct the position. This matches Newton's `vbd_self_contact`
/// strategy of "one contact per vertex per other-surface".
///
/// `margin` is the contact buffer (typically `particle_radius +
/// contact_slop`). A vertex `margin` beyond the tri still triggers
/// a contact so the penalty can engage *before* full interpenetration.
pub fn gather_vt_contacts(
    model: &Model,
    state: &State,
    bvh: &SoftBvh,
    margin: Real,
) -> Vec<VtContact> {
    let mut out = Vec::new();
    if model.soft_surfaces.is_empty() {
        return out;
    }
    let q = match state.particle_q.host() {
        Ok(q) => q,
        Err(_) => return out,
    };
    let tris: &[[u32; 3]] = &model.soft_surface_tris;
    if tris.is_empty() {
        return out;
    }
    // For each soft surface, walk its vertex range. Pinned vertices
    // still produce contacts (the *other* surface's tri verts get a
    // force from the projection sweep) but their own block solve
    // skips the displacement; the inverse-mass weighting in the
    // projection step picks up the pin via `w_v = 0`.
    for (s_idx, s) in model.soft_surfaces.iter().enumerate() {
        let v_lo = s.vertex_offset as usize;
        let v_hi = v_lo + s.vertex_count as usize;
        for v_global in v_lo..v_hi {
            let p = q[v_global];
            let candidates = bvh.query_point(p, margin);
            if candidates.is_empty() {
                continue;
            }
            // Best contact per `(vertex, other_surface)`: only the
            // deepest penetration survives. Stacking multiple tris
            // near one vertex would compound the penalty and over-
            // correct.
            let mut best_per_surface: Vec<Option<VtContact>> =
                vec![None; model.soft_surfaces.len()];
            for tri_global in candidates {
                // Stage 33.3 — same-surface filter:
                //   * cross-mesh   → emit
                //   * same surface AND self_collision OFF → skip
                //   * same surface AND self_collision ON  → skip only
                //     incident triangles (vertex IS one of the corners)
                //     so non-adjacent same-surface tris (folded layers)
                //     do produce contacts.
                let tri_surface = bvh.tri_to_surface[tri_global as usize];
                if tri_surface == s_idx as u32 {
                    if !s.self_collision {
                        continue;
                    }
                    // self-collision ON: filter out incident tris.
                    let off = model.soft_vertex_incident_tris_offsets[v_global] as usize;
                    let off_next = model.soft_vertex_incident_tris_offsets[v_global + 1] as usize;
                    if model.soft_vertex_incident_tris[off..off_next].contains(&tri_global) {
                        continue;
                    }
                }
                let tri = tris[tri_global as usize];
                let v0 = q[tri[0] as usize];
                let v1 = q[tri[1] as usize];
                let v2 = q[tri[2] as usize];
                // Topological filter: skip when the vertex IS one of
                // the triangle's own corners. This can happen when
                // two surfaces accidentally share a particle (the
                // builder allows particle reuse across meshes); the
                // contact would be vacuous + numerically dangerous.
                if tri[0] as usize == v_global
                    || tri[1] as usize == v_global
                    || tri[2] as usize == v_global
                {
                    continue;
                }

                // Closest point + barycentric weights.
                let (q_close, bary) = closest_point_on_triangle_bary(p, v0, v1, v2);
                let diff = p - q_close;
                let dist = diff.length();
                if !dist.is_finite() {
                    continue;
                }
                if dist >= margin {
                    continue;
                }
                let depth = margin - dist;
                // Normal direction: from the triangle's surface to
                // the vertex side. When the vertex is exactly on the
                // tri, fall back to the triangle's geometric normal.
                let normal = if dist > 1.0e-9 {
                    diff / dist
                } else {
                    let geo = (v1 - v0).cross(v2 - v0);
                    let len = geo.length();
                    if len > 1.0e-9 { geo / len } else { Vec3::Y }
                };

                // Stage 33.5 — friction/restitution combination.
                let s_v = &model.soft_surfaces[s_idx];
                let s_t = &model.soft_surfaces[tri_surface as usize];
                let mu = (s_v.friction.max(0.0) * s_t.friction.max(0.0)).sqrt();
                let restitution = s_v.restitution.min(s_t.restitution).clamp(0.0, 1.0);
                let new_contact = VtContact {
                    vertex_global_id: v_global as u32,
                    vertex_surface: s_idx as u32,
                    tri_global_id: tri_global,
                    tri_surface,
                    bary: [bary.x, bary.y, bary.z],
                    normal: [normal.x, normal.y, normal.z],
                    depth,
                    friction: mu,
                    restitution,
                };
                let slot = &mut best_per_surface[tri_surface as usize];
                match slot {
                    Some(existing) if existing.depth >= depth => {}
                    _ => *slot = Some(new_contact),
                }
            }
            for c in best_per_surface.into_iter().flatten() {
                out.push(c);
            }
        }
    }
    out
}

/// EE narrow-phase — Stage 33.1.
///
/// Walks every soft-surface edge; broad-phases against the cross-mesh
/// BVH via [`SoftBvh::query_segment`], then derives candidate edges
/// from the returned tris. For each candidate cross-surface edge,
/// runs a segment-segment closest-point computation; emits an
/// [`EeContact`] when the distance falls within `margin`.
///
/// Same-surface pairs are skipped (self-collision is Stage 33.3);
/// edge pairs sharing a vertex are skipped (they meet at a single
/// point — that's a VT contact, not an edge crossing); near-parallel
/// pairs are skipped (the segment-segment minimization is ill-
/// conditioned and the resulting contact is already covered by VT
/// at the endpoints).
///
/// Per-edge deduplication: only the deepest contact per
/// `(edge, other_surface)` pair is emitted. This mirrors VT's
/// `(vertex, other_surface)` dedup — multiple candidate partners
/// near one edge would otherwise stack penalty forces and over-
/// correct the position.
pub fn gather_ee_contacts(
    model: &Model,
    state: &State,
    bvh: &SoftBvh,
    margin: Real,
) -> Vec<EeContact> {
    let mut out = Vec::new();
    if model.soft_surfaces.is_empty() {
        return out;
    }
    let edges: &[[u32; 2]] = &model.soft_surface_edges;
    if edges.is_empty() {
        return out;
    }
    let tris: &[[u32; 3]] = &model.soft_surface_tris;
    let q = match state.particle_q.host() {
        Ok(q) => q,
        Err(_) => return out,
    };

    // Map (min_vert, max_vert) → global edge index. Each tri-AABB
    // hit fans out into 3 candidate edges; we look them up here
    // rather than searching `edges` linearly.
    use std::collections::HashMap;
    let mut edge_lookup: HashMap<(u32, u32), u32> = HashMap::with_capacity(edges.len());
    for (i, e) in edges.iter().enumerate() {
        let key = if e[0] <= e[1] {
            (e[0], e[1])
        } else {
            (e[1], e[0])
        };
        edge_lookup.entry(key).or_insert(i as u32);
    }
    let edge_of = |a: u32, b: u32| -> Option<u32> {
        let k = if a <= b { (a, b) } else { (b, a) };
        edge_lookup.get(&k).copied()
    };

    // Per-edge surface ownership: edges are extracted per-surface
    // sequentially in the builder, so we can resolve via the
    // SoftSurface.edge_offset/edge_count window.
    let mut edge_to_surface = vec![0u32; edges.len()];
    for (s_idx, s) in model.soft_surfaces.iter().enumerate() {
        let lo = s.edge_offset as usize;
        let hi = lo + s.edge_count as usize;
        for e in lo..hi {
            edge_to_surface[e] = s_idx as u32;
        }
    }

    for (s_idx, s) in model.soft_surfaces.iter().enumerate() {
        let e_lo = s.edge_offset as usize;
        let e_hi = e_lo + s.edge_count as usize;
        for e_a_idx in e_lo..e_hi {
            let ea = edges[e_a_idx];
            let a0_id = ea[0] as usize;
            let a1_id = ea[1] as usize;
            let a0 = q[a0_id];
            let a1 = q[a1_id];

            let tri_hits = bvh.query_segment(a0, a1, margin);
            if tri_hits.is_empty() {
                continue;
            }

            let mut best_per_surface: Vec<Option<EeContact>> =
                vec![None; model.soft_surfaces.len()];

            // Dedup candidate edges so we don't run the segment
            // computation twice when two adjacent tris share an edge.
            let mut seen_edges: Vec<u32> = Vec::with_capacity(tri_hits.len() * 3);
            for tri_global in tri_hits {
                let tri_surface = bvh.tri_to_surface[tri_global as usize];
                if tri_surface == s_idx as u32 {
                    continue; // same-surface — defer to Stage 33.3.
                }
                let tri = tris[tri_global as usize];
                for &(va, vb) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    if let Some(eid) = edge_of(va, vb)
                        && !seen_edges.contains(&eid)
                    {
                        seen_edges.push(eid);
                    }
                }
            }

            for &e_b_idx in &seen_edges {
                let s_b = edge_to_surface[e_b_idx as usize];
                if s_b == s_idx as u32 {
                    continue;
                }
                let eb = edges[e_b_idx as usize];
                let b0_id = eb[0] as usize;
                let b1_id = eb[1] as usize;
                if a0_id == b0_id || a0_id == b1_id || a1_id == b0_id || a1_id == b1_id {
                    continue;
                }
                let b0 = q[b0_id];
                let b1 = q[b1_id];

                let res = match closest_point_segment_segment(a0, a1, b0, b1) {
                    Some(r) => r,
                    None => continue, // near-parallel: defer to VT.
                };
                if !res.dist.is_finite() {
                    continue;
                }
                if res.dist >= margin {
                    continue;
                }
                // Endpoint filter: when the segment-segment minimum
                // sits at an endpoint of either edge, the contact is
                // really vertex-edge (or vertex-vertex), which the VT
                // narrow-phase already covers. Limiting EE to interior
                // (t ∈ (eps, 1-eps)) closest points stops the EE pass
                // from double-counting alongside VT.
                const EE_INTERIOR_EPS: Real = 0.05;
                if res.t_a < EE_INTERIOR_EPS
                    || res.t_a > 1.0 - EE_INTERIOR_EPS
                    || res.t_b < EE_INTERIOR_EPS
                    || res.t_b > 1.0 - EE_INTERIOR_EPS
                {
                    continue;
                }
                let depth = margin - res.dist;

                // Normal: cross-product of the two edge directions
                // (the natural "edge plane" perpendicular). This is
                // the standard EE penalty normal — using
                // `(point_a - point_b) / dist` instead picks up any
                // local geometry artefact and can flip sign once the
                // edges cross, which would PULL them through one
                // another instead of pushing them apart.
                //
                // Sign convention: we want the normal to point from
                // edge B toward edge A. Aligning it with
                // `(point_a - point_b)` does this whenever the edges
                // are on opposite sides of their shared perpendicular
                // (the "haven't crossed yet" regime that EE penalty
                // handles correctly).
                let da = a1 - a0;
                let db = b1 - b0;
                let cross = da.cross(db);
                let cross_len2 = cross.length_squared();
                // Near-parallel gate: skip when the edges are
                // close to colinear / coplanar in their projection
                // (sin angle below `EE_PARALLEL_SIN`). For two
                // perfectly perpendicular edges
                // |cross|² = |da|² · |db|²; for parallel edges it
                // is zero. The threshold below corresponds to
                // ~5.7° between the edges. Below that the EE cross
                // normal is unstable and the contact is degenerate
                // (the same penetration is captured by VT contacts
                // at one of the segment endpoints — see the
                // EE_INTERIOR_EPS endpoint gate above).
                const EE_PARALLEL_SIN: Real = 0.1;
                let parallel_thresh =
                    EE_PARALLEL_SIN * EE_PARALLEL_SIN * da.length_squared() * db.length_squared();
                if cross_len2 < parallel_thresh {
                    continue;
                }
                let cross_len = cross_len2.sqrt();
                let mut n = cross / cross_len;
                // Sign-align with `(p_a - p_b)` so the penalty
                // pushes apart along the same direction the
                // closest-point displacement implies.
                let pa_pb = res.point_a - res.point_b;
                if pa_pb.dot(n) < 0.0 {
                    n = -n;
                }
                let normal = n;

                let c = EeContact {
                    edge_a_global_id: e_a_idx as u32,
                    edge_a_surface: s_idx as u32,
                    edge_b_global_id: e_b_idx,
                    edge_b_surface: s_b,
                    t_a: res.t_a,
                    t_b: res.t_b,
                    normal: [normal.x, normal.y, normal.z],
                    depth,
                };
                let slot = &mut best_per_surface[s_b as usize];
                match slot {
                    Some(existing) if existing.depth >= depth => {}
                    _ => *slot = Some(c),
                }
            }

            for c in best_per_surface.into_iter().flatten() {
                out.push(c);
            }
        }
    }
    out
}

/// Multi-sweep position projection for `Vec<SoftContact>`. Refits the
/// BVH each sweep, re-gathers contacts, and applies the per-variant
/// projection. Returns the active contact count from the final sweep.
pub fn project_soft_contacts(
    model: &Model,
    state: &mut State,
    bvh: &mut SoftBvh,
    margin: Real,
    sweeps: usize,
) -> Result<usize> {
    if model.soft_surfaces.is_empty() {
        return Ok(0);
    }
    let inv_mass = model.particle_inv_mass.host()?.to_vec();
    let mut last_active: usize = 0;
    let n_sweeps = sweeps.max(1);

    // Per-vertex accumulated normal direction (for velocity damping
    // at the end). VT and EE contacts both contribute. The end-of-
    // routine pass projects out any inward-facing velocity component.
    let mut contact_normal_sum: Vec<Vec3> = vec![Vec3::ZERO; model.particle_count];

    for _ in 0..n_sweeps {
        // Refit the BVH from the current positions. Cheap when the
        // tri count hasn't changed (just AABB recompute + bottom-up
        // refit); falls back to a full rebuild on a topology change.
        bvh.refit(model, state);
        let contacts = gather_soft_contacts(model, state, bvh, margin);
        last_active = contacts.len();
        if contacts.is_empty() {
            break;
        }
        // Apply position projection. Read q via host_mut() once per
        // sweep so the Jacobi update sees a consistent snapshot.
        let q = state.particle_q.host_mut()?;
        let tris: &[[u32; 3]] = &model.soft_surface_tris;
        let edges: &[[u32; 2]] = &model.soft_surface_edges;
        for c in &contacts {
            match c {
                SoftContact::Vt(vt) => {
                    project_one_vt(vt, q, tris, &inv_mass, &mut contact_normal_sum);
                }
                SoftContact::Ee(ee) => {
                    project_one_ee(ee, q, edges, &inv_mass, &mut contact_normal_sum);
                }
            }
        }
    }

    // Velocity damping along the contact normal. For each particle
    // that participated in a contact at any sweep this substep,
    // compute the dominant normal direction and zero out the
    // velocity component pointing INTO the contact. Same logic
    // shared by VT + EE so we do it once at the end.
    let any_contact = contact_normal_sum
        .iter()
        .any(|n| n.length_squared() > 1.0e-12);
    if any_contact {
        let qd = state.particle_qd.host_mut()?;
        for i in 0..model.particle_count {
            let n_sum = contact_normal_sum[i];
            let n_len2 = n_sum.length_squared();
            if n_len2 < 1.0e-12 {
                continue;
            }
            if inv_mass[i] <= 0.0 {
                continue;
            }
            let n = n_sum / n_len2.sqrt();
            let v = qd[i];
            let vn = v.dot(n);
            if vn < 0.0 {
                qd[i] = v - n * vn;
            }
        }
    }

    Ok(last_active)
}

// project_vt_contacts (Stage 33.5 friction-aware version) is appended
// below after the helpers it depends on.

fn project_one_vt(
    c: &VtContact,
    q: &mut [Vec3],
    tris: &[[u32; 3]],
    inv_mass: &[Real],
    contact_normal_sum: &mut [Vec3],
) {
    let v = c.vertex_global_id as usize;
    let tri = tris[c.tri_global_id as usize];
    let i0 = tri[0] as usize;
    let i1 = tri[1] as usize;
    let i2 = tri[2] as usize;
    let n_vec = Vec3::new(c.normal[0], c.normal[1], c.normal[2]);
    contact_normal_sum[v] += n_vec;
    contact_normal_sum[i0] -= n_vec;
    contact_normal_sum[i1] -= n_vec;
    contact_normal_sum[i2] -= n_vec;

    let w_v = inv_mass[v];
    let w0 = inv_mass[i0];
    let w1 = inv_mass[i1];
    let w2 = inv_mass[i2];
    let b0 = c.bary[0];
    let b1 = c.bary[1];
    let b2 = c.bary[2];
    let w_tri_eff = b0 * b0 * w0 + b1 * b1 * w1 + b2 * b2 * w2;
    let total = w_v + w_tri_eff;
    if total <= 1.0e-20 {
        return;
    }
    let push = c.depth * 0.5;
    let alpha = w_v / total;
    if w_v > 0.0 {
        q[v] += n_vec * (alpha * push);
    }
    if w0 > 0.0 {
        let f0 = b0 * b0 * w0 / total;
        q[i0] -= n_vec * (f0 * push);
    }
    if w1 > 0.0 {
        let f1 = b1 * b1 * w1 / total;
        q[i1] -= n_vec * (f1 * push);
    }
    if w2 > 0.0 {
        let f2 = b2 * b2 * w2 / total;
        q[i2] -= n_vec * (f2 * push);
    }
}

/// EE projection — Stage 33.1.
///
/// For an EE contact the per-vertex Hessian contribution is
/// `+k · w_i² · n n^T` with `w_i ∈ {1-t_a, t_a, 1-t_b, t_b}` for the
/// four edge endpoints. Distribute the depth across the four verts
/// via the same inverse-mass weighted barycentric partitioning the
/// VT path uses, signed `+n` on edge A and `-n` on edge B.
fn project_one_ee(
    c: &EeContact,
    q: &mut [Vec3],
    edges: &[[u32; 2]],
    inv_mass: &[Real],
    contact_normal_sum: &mut [Vec3],
) {
    let ea = edges[c.edge_a_global_id as usize];
    let eb = edges[c.edge_b_global_id as usize];
    let ia0 = ea[0] as usize;
    let ia1 = ea[1] as usize;
    let ib0 = eb[0] as usize;
    let ib1 = eb[1] as usize;
    let n_vec = Vec3::new(c.normal[0], c.normal[1], c.normal[2]);
    let ta = c.t_a;
    let tb = c.t_b;
    let wa0 = 1.0 - ta;
    let wa1 = ta;
    let wb0 = 1.0 - tb;
    let wb1 = tb;

    // EE intentionally skips the `contact_normal_sum` accumulator.
    // The EE cross-product normal points along the edge-perpendicular
    // axis, which for floor-aligned edge pairs is often skewed away
    // from the true contact-vertical direction. Mixing those into the
    // per-vertex velocity-damping average tilts the friction direction
    // off the VT normal and breaks `coulomb_stick_below_threshold`
    // (the cube creeps sideways under sub-μ·g lateral force).
    // The position-form EE penalty above is enough to stop the
    // rope-through-tet tunneling case without polluting the
    // velocity-recovery normal direction.
    let _ = contact_normal_sum;

    let m_a0 = inv_mass[ia0];
    let m_a1 = inv_mass[ia1];
    let m_b0 = inv_mass[ib0];
    let m_b1 = inv_mass[ib1];
    let w_eff = wa0 * wa0 * m_a0 + wa1 * wa1 * m_a1 + wb0 * wb0 * m_b0 + wb1 * wb1 * m_b1;
    if w_eff <= 1.0e-20 {
        return;
    }
    // Same underrelaxation factor VT uses; the multi-sweep Jacobi
    // settles for the v1 cloth-fold workload at this rate.
    let push = c.depth * 0.5;
    if m_a0 > 0.0 {
        let f = wa0 * wa0 * m_a0 / w_eff;
        q[ia0] += n_vec * (f * push);
    }
    if m_a1 > 0.0 {
        let f = wa1 * wa1 * m_a1 / w_eff;
        q[ia1] += n_vec * (f * push);
    }
    if m_b0 > 0.0 {
        let f = wb0 * wb0 * m_b0 / w_eff;
        q[ib0] -= n_vec * (f * push);
    }
    if m_b1 > 0.0 {
        let f = wb1 * wb1 * m_b1 / w_eff;
        q[ib1] -= n_vec * (f * push);
    }
}

/// Result of [`closest_point_segment_segment`].
struct ClosestSegResult {
    /// Barycentric on segment A: `0 = a0`, `1 = a1`.
    t_a: Real,
    /// Barycentric on segment B.
    t_b: Real,
    /// Closest point on segment A.
    point_a: Vec3,
    /// Closest point on segment B.
    point_b: Vec3,
    /// Distance between `point_a` and `point_b`.
    dist: Real,
}

/// Closest-point computation between two finite segments
/// `(a0, a1)` and `(b0, b1)`. Returns `None` for near-parallel
/// configurations (`|a·e − b·b|` below `1e-12`); near-parallel
/// pairs are handled by VT contacts at the endpoints — the
/// segment-segment minimum is degenerate (any point along the
/// overlap is a minimum).
///
/// Reference: Real-Time Collision Detection §5.1.9 (Ericson 2005).
fn closest_point_segment_segment(
    a0: Vec3,
    a1: Vec3,
    b0: Vec3,
    b1: Vec3,
) -> Option<ClosestSegResult> {
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let r = a0 - b0;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    if a <= 1.0e-20 && e <= 1.0e-20 {
        // Both segments degenerate to points.
        let dist = (a0 - b0).length();
        return Some(ClosestSegResult {
            t_a: 0.0,
            t_b: 0.0,
            point_a: a0,
            point_b: b0,
            dist,
        });
    }
    let (t_a, t_b);
    if a <= 1.0e-20 {
        t_a = 0.0;
        t_b = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= 1.0e-20 {
            t_b = 0.0;
            t_a = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            if denom.abs() < 1.0e-12 {
                return None; // parallel; defer to VT.
            }
            let mut s = (b * f - c * e) / denom;
            s = s.clamp(0.0, 1.0);
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            t_a = s;
            t_b = t;
        }
    }
    let point_a = a0 + d1 * t_a;
    let point_b = b0 + d2 * t_b;
    let dist = (point_a - point_b).length();
    Some(ClosestSegResult {
        t_a,
        t_b,
        point_a,
        point_b,
        dist,
    })
}

/// Closest-point + barycentric weights wrapper. Wraps
/// [`crate::geometry::closest_point_on_triangle`] which only returns
/// the closest point + squared distance — we recompute the
/// barycentric coordinates on the closest point so the VT penalty
/// can distribute the reaction force across the triangle's verts
/// proportionally.
fn closest_point_on_triangle_bary(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, Vec3) {
    let (_, q) = closest_point_on_triangle(p, a, b, c);
    let v0 = b - a;
    let v1 = c - a;
    let v2 = q - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1.0e-20 {
        return (q, Vec3::splat(1.0 / 3.0));
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    let bary = Vec3::new(u.max(0.0), v.max(0.0), w.max(0.0));
    let sum = bary.x + bary.y + bary.z;
    if sum > 1.0e-12 {
        (q, bary / sum)
    } else {
        (q, Vec3::splat(1.0 / 3.0))
    }
}

/// Stage 33.4 — pre-substep continuous collision detection sweep.
///
/// Operates on raw `(particle_q, particle_qd)` arrays so the VBD CPU
/// substep loop can call us BEFORE building the implicit-Euler
/// predictor. Steps:
///
/// 1. Build the t1-predicted position `q_predict[i] = q[i] + v[i] * dt`
///    for every particle.
/// 2. Refit the cross-mesh BVH using SWEPT AABBs (union of t0 + t1
///    tri AABBs).
/// 3. For every fast-moving vertex (`‖v · dt‖ > velocity_threshold ·
///    dt`):
///    - Query the swept BVH for candidate tris.
///    - For each candidate (skipping same-surface + own-vertex tris),
///      run [`vt_ccd`] to find the earliest TOI.
///    - If a vertex has TOI < 1, snap its position to `TOI - eps`
///      along its trajectory and zero its velocity component diving
///      INTO the contact (along `-normal`). Tangential motion is
///      preserved.
///
/// Returns `(invocations, snaps)`:
/// - `invocations` = total number of `vt_ccd` calls (used by perf
///   tests to verify the velocity threshold gate is working).
/// - `snaps` = number of vertices whose TOI fell strictly inside
///   `[0, 1)` (i.e. were snapped back).
///
/// Same-surface contacts are skipped (self-collision is Stage 33.3).
/// Own-vertex contacts (the vertex IS one of the tri's corners) are
/// skipped — these arise when two soft surfaces share a particle.
#[allow(clippy::too_many_arguments)]
pub fn ccd_pass(
    model: &Model,
    bvh: &mut SoftBvh,
    q_in: &mut [Vec3],
    qd_in: &mut [Vec3],
    margin: Real,
    velocity_threshold: Real,
    dt: Real,
) -> (usize, usize) {
    let mut invocations: usize = 0;
    let mut snaps: usize = 0;

    if model.soft_surfaces.is_empty() {
        return (invocations, snaps);
    }
    let tris: &[[u32; 3]] = &model.soft_surface_tris;
    if tris.is_empty() {
        return (invocations, snaps);
    }

    let n = q_in.len();
    let mut q_t1: Vec<Vec3> = Vec::with_capacity(n);
    for i in 0..n {
        q_t1.push(q_in[i] + qd_in[i] * dt);
    }
    bvh.refit_swept_arrays(q_in, &q_t1, tris);

    let v_threshold_sq = velocity_threshold * velocity_threshold;
    const SNAP_EPS: Real = 1.0e-4;
    let dt2 = dt * dt;

    // Stage 33.4 — per-soft-surface "shock-stop" accumulator. When any
    // vertex of a soft surface is snapped by CCD, we also dampen the
    // contact-normal velocity component of EVERY vertex of that
    // surface in the same direction. This treats the mesh as a
    // quasi-rigid body for impact-arrest purposes, which prevents the
    // common failure mode where an unsnapped top-of-mesh vertex (whose
    // own swept envelope didn't reach the contact tri) re-launches the
    // snapped bottom vertices via tet elastic restoration in the very
    // same substep. v1's per-vertex CCD without this shock-stop loses
    // soft tet bodies entirely on hard impacts; with it the body
    // arrests within 1-2 substeps.
    let mut surface_shock_normal: Vec<Vec3> = vec![Vec3::ZERO; model.soft_surfaces.len()];

    for (s_idx, s) in model.soft_surfaces.iter().enumerate() {
        let v_lo = s.vertex_offset as usize;
        let v_hi = v_lo + s.vertex_count as usize;
        for v_global in v_lo..v_hi {
            let v_t0 = q_in[v_global];
            let v_t1 = q_t1[v_global];
            let dv = v_t1 - v_t0;
            // Velocity gate: a vertex moving slower than threshold
            // can't tunnel meaningfully. The check is in displacement
            // form so the threshold has m/s units regardless of dt.
            if dv.length_squared() < v_threshold_sq * dt2 {
                continue;
            }
            let candidates = bvh.query_point_swept(v_t0, v_t1, margin);
            if candidates.is_empty() {
                continue;
            }
            let mut best_toi: Option<Real> = None;
            let mut best_tri_idx: u32 = 0;
            for tri_global in candidates {
                let tri_surface = bvh.tri_to_surface[tri_global as usize];
                if tri_surface == s_idx as u32 {
                    continue;
                }
                let tri = tris[tri_global as usize];
                if tri[0] as usize == v_global
                    || tri[1] as usize == v_global
                    || tri[2] as usize == v_global
                {
                    continue;
                }
                let a0 = q_in[tri[0] as usize];
                let b0 = q_in[tri[1] as usize];
                let c0 = q_in[tri[2] as usize];
                let a1 = q_t1[tri[0] as usize];
                let b1 = q_t1[tri[1] as usize];
                let c1 = q_t1[tri[2] as usize];
                invocations += 1;
                if let Some(toi) = vt_ccd(v_t0, v_t1, [a0, b0, c0], [a1, b1, c1])
                    && (0.0..1.0).contains(&toi)
                {
                    match best_toi {
                        Some(t) if t <= toi => {}
                        _ => {
                            best_toi = Some(toi);
                            best_tri_idx = tri_global;
                        }
                    }
                }
            }
            if let Some(toi) = best_toi {
                let tri = tris[best_tri_idx as usize];
                let a0 = q_in[tri[0] as usize];
                let b0 = q_in[tri[1] as usize];
                let c0 = q_in[tri[2] as usize];
                let a1 = q_t1[tri[0] as usize];
                let b1 = q_t1[tri[1] as usize];
                let c1 = q_t1[tri[2] as usize];
                let normal = vt_ccd_normal(toi, dv, [a0, b0, c0], [a1, b1, c1]);
                // Snap to where the vertex reaches the contact margin.
                let approach = -dv.dot(normal);
                let offset = if approach > 0.0 {
                    margin / approach
                } else {
                    0.0
                };
                let t_safe = (toi - offset.max(SNAP_EPS)).max(0.0);
                q_in[v_global] = v_t0 + dv * t_safe;
                // Zero the velocity component diving INTO the contact
                // (along `-normal`). Tangential motion is preserved.
                let v_now = qd_in[v_global];
                let vn = v_now.dot(normal);
                if vn < 0.0 {
                    qd_in[v_global] = v_now - normal * vn;
                }
                // Accumulate a shock-stop normal for the whole soft
                // surface. We add the snap normal weighted by the
                // depth of the dive (how fast the vert was moving INTO
                // the contact); the post-pass averages and applies it
                // to every vert of the surface.
                surface_shock_normal[s_idx] += normal * vn.abs();
                snaps += 1;
            }
        }
    }

    // Stage 33.4 — apply the per-surface shock-stop. For each surface
    // that had at least one snapped vertex, kill the contact-normal
    // velocity component of EVERY vertex of the surface (so the
    // unsnapped top of the mesh doesn't re-launch the snapped bottom
    // via tet elastic restoration in the same substep). This is the
    // quasi-rigid impact-arrest approximation.
    for (s_idx, s) in model.soft_surfaces.iter().enumerate() {
        let shock = surface_shock_normal[s_idx];
        let shock_len = shock.length();
        if shock_len < 1.0e-9 {
            continue;
        }
        let n = shock / shock_len;
        let v_lo = s.vertex_offset as usize;
        let v_hi = v_lo + s.vertex_count as usize;
        for v_global in v_lo..v_hi {
            let v_now = qd_in[v_global];
            let vn = v_now.dot(n);
            // Kill the dive component (the vertex moving into the
            // contact normal direction). Tangential motion preserved.
            if vn < 0.0 {
                qd_in[v_global] = v_now - n * vn;
            }
        }
    }
    (invocations, snaps)
}

/// Cross-surface vertex-triangle pair of one substep. It adds the penalty energy
/// `½ k (margin - distance)²` and IPC friction to the vertex and the triangle corners.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VtPair {
    pub vertex: u32,
    pub tri: u32,
    pub corners: [u32; 3],
    /// Unit direction from the triangle's closest point to the vertex at the substep start.
    pub normal: Vec3,
    /// Distance each corner (0..3) and the vertex (3) may move toward the division plane
    /// halfway between them at the substep start.
    pub room: [Real; 4],
    pub friction: Real,
    pub restitution: Real,
    /// Normal force of the pair at the end of the previous substep.
    pub load: Option<Real>,
}

/// Share of its distance to a pair's division plane a particle may cover in one substep.
const TRUNCATION: Real = 0.85;

/// Penetration, normal, relative slip and closest-point weights of a [`VtPair`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct VtGap {
    pub depth: Real,
    pub normal: Vec3,
    pub slip: Vec3,
    pub bary: Vec3,
}

/// Vertex-triangle pairs of one substep. `entries[offsets[v]..offsets[v + 1]]` lists the
/// pairs particle `v` takes part in with its role: 3 for the vertex, 0..3 for a corner.
#[derive(Debug, Default)]
pub(crate) struct VtPairs {
    pub pairs: Vec<VtPair>,
    pub offsets: Vec<u32>,
    pub entries: Vec<(u32, u8)>,
    pub margin: Real,
}

impl VtPairs {
    pub(crate) fn of(&self, v: usize) -> &[(u32, u8)] {
        match (self.offsets.get(v), self.offsets.get(v + 1)) {
            (Some(&lo), Some(&hi)) => &self.entries[lo as usize..hi as usize],
            _ => &[],
        }
    }

    /// Gap of `pair` at positions `x`, the slip measured from the substep start `x0`;
    /// `None` while the vertex is outside the margin.
    pub(crate) fn gap(&self, pair: &VtPair, x: &[Vec3], x0: &[Vec3]) -> Option<VtGap> {
        let v = pair.vertex as usize;
        let [i0, i1, i2] = pair.corners.map(|i| i as usize);
        let (q, bary) = closest_point_on_triangle_bary(x[v], x[i0], x[i1], x[i2]);
        let diff = x[v] - q;
        let dist = diff.length();
        if dist <= 1.0e-12 || dist >= self.margin {
            return None;
        }
        let (depth, normal) = (self.margin - dist, diff / dist);
        let moved = |i: usize| x[i] - x0[i];
        let slip = moved(v) - (moved(i0) * bary.x + moved(i1) * bary.y + moved(i2) * bary.z);
        Some(VtGap {
            depth,
            normal,
            slip,
            bary,
        })
    }

    /// Largest fraction of the displacement `step` of particle `p` over the substep that
    /// keeps it within its room toward every division plane of its pairs.
    pub(crate) fn fraction(&self, p: usize, step: Vec3) -> Real {
        let mut t: Real = 1.0;
        for &(k, role) in self.of(p) {
            let pair = &self.pairs[k as usize];
            let toward = pair.normal.dot(step);
            let approach = if role == 3 { -toward } else { toward };
            let room = pair.room[role as usize];
            if approach > room {
                t = t.min(room / approach);
            }
        }
        t
    }

    /// Raises the closing normal velocity of each restitutive pair in contact at `x` to
    /// `-e` times its value at the substep start, sharing the impulse by inverse mass.
    pub(crate) fn restitute(
        &self,
        x: &[Vec3],
        x0: &[Vec3],
        v0: &[Vec3],
        v: &mut [Vec3],
        inv_mass: &[Real],
    ) {
        for pair in self.pairs.iter().filter(|p| p.restitution > 0.0) {
            let Some(gap) = self.gap(pair, x, x0) else {
                continue;
            };
            let ids = [
                pair.corners[0],
                pair.corners[1],
                pair.corners[2],
                pair.vertex,
            ];
            let ids = ids.map(|i| i as usize);
            let w = [-gap.bary.x, -gap.bary.y, -gap.bary.z, 1.0];
            let closing = |vel: &[Vec3]| {
                let rel: Vec3 = ids.iter().zip(w).map(|(&i, b)| vel[i] * b).sum();
                rel.dot(gap.normal)
            };
            let before = closing(v0);
            if before >= 0.0 {
                continue;
            }
            let deficit = -pair.restitution * before - closing(v);
            let weight: Real = ids.iter().zip(w).map(|(&i, b)| inv_mass[i] * b * b).sum();
            if deficit <= 0.0 || weight <= 0.0 {
                continue;
            }
            for (&i, b) in ids.iter().zip(w) {
                v[i] += gap.normal * (deficit * b * inv_mass[i] / weight);
            }
        }
    }
}

/// Pairs each soft-surface vertex with every triangle of the other surfaces (and of its own
/// surface with self-collision on, incident triangles excluded) that the motion from `start`
/// to `predicted` can bring within twice the margin. `loads` holds the normal forces of the
/// previous substep's pairs.
pub(crate) fn gather_vt_pairs(
    model: &Model,
    bvh: &mut SoftBvh,
    start: &[Vec3],
    predicted: &[Vec3],
    inv_mass: &[Real],
    margin: Real,
    loads: &HashMap<(u32, u32), Real>,
) -> VtPairs {
    let tris: &[[u32; 3]] = &model.soft_surface_tris;
    let mut pairs = Vec::new();
    if !tris.is_empty() {
        bvh.refit_swept_arrays(start, predicted, tris);
        let reach: Vec<Real> = start
            .iter()
            .zip(predicted)
            .map(|(a, b)| (*b - *a).length())
            .collect();
        for (s_idx, s) in model.soft_surfaces.iter().enumerate() {
            let lo = s.vertex_offset as usize;
            for v in lo..lo + s.vertex_count as usize {
                for tri in bvh.query_point_swept(start[v], predicted[v], 2.0 * margin) {
                    let other = bvh.tri_to_surface[tri as usize] as usize;
                    let corners = tris[tri as usize];
                    if corners.contains(&(v as u32)) {
                        continue;
                    }
                    if other == s_idx {
                        let off = model.soft_vertex_incident_tris_offsets[v] as usize;
                        let end = model.soft_vertex_incident_tris_offsets[v + 1] as usize;
                        if !s.self_collision
                            || model.soft_vertex_incident_tris[off..end].contains(&tri)
                        {
                            continue;
                        }
                    }
                    if inv_mass[v] <= 0.0 && corners.iter().all(|&i| inv_mass[i as usize] <= 0.0) {
                        continue;
                    }
                    let [a, b, c] = corners.map(|i| start[i as usize]);
                    let (q, _) = closest_point_on_triangle_bary(start[v], a, b, c);
                    let diff = start[v] - q;
                    let dist = diff.length();
                    let corner_reach = corners
                        .iter()
                        .map(|&i| reach[i as usize])
                        .fold(0.0, Real::max);
                    if !dist.is_finite() || dist >= 2.0 * margin + reach[v] + corner_reach {
                        continue;
                    }
                    let normal = if dist > 1.0e-12 {
                        diff / dist
                    } else {
                        (b - a).cross(c - a).normalize_or(Vec3::Y)
                    };
                    let mid = (start[v] + q) * 0.5;
                    let behind = |i: u32| TRUNCATION * normal.dot(mid - start[i as usize]);
                    let t = &model.soft_surfaces[other];
                    pairs.push(VtPair {
                        vertex: v as u32,
                        tri,
                        corners,
                        normal,
                        room: [
                            behind(corners[0]),
                            behind(corners[1]),
                            behind(corners[2]),
                            TRUNCATION * 0.5 * dist,
                        ],
                        friction: (s.friction.max(0.0) * t.friction.max(0.0)).sqrt(),
                        restitution: s.restitution.min(t.restitution).clamp(0.0, 1.0),
                        load: loads.get(&(v as u32, tri)).copied(),
                    });
                }
            }
        }
    }
    let n = start.len();
    let mut offsets = vec![0u32; n + 1];
    for p in &pairs {
        offsets[p.vertex as usize + 1] += 1;
        for &c in &p.corners {
            offsets[c as usize + 1] += 1;
        }
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut cursor = offsets.clone();
    let mut entries = vec![(0u32, 0u8); offsets[n] as usize];
    for (k, p) in pairs.iter().enumerate() {
        let roles = [
            (p.vertex, 3u8),
            (p.corners[0], 0),
            (p.corners[1], 1),
            (p.corners[2], 2),
        ];
        for (particle, role) in roles {
            let slot = &mut cursor[particle as usize];
            entries[*slot as usize] = (k as u32, role);
            *slot += 1;
        }
    }
    VtPairs {
        pairs,
        offsets,
        entries,
        margin,
    }
}

/// Frictionless edge-edge projection over `sweeps` Jacobi sweeps. Edge pairs whose four
/// endpoints all take part in a vertex-triangle contact (`vt_contact`) are left to it.
pub(crate) fn project_ee_contacts(
    model: &Model,
    state: &mut State,
    bvh: &mut SoftBvh,
    margin: Real,
    sweeps: usize,
    vt_contact: &[bool],
) -> Result<()> {
    let inv_mass = model.particle_inv_mass.host()?.to_vec();
    let edges: &[[u32; 2]] = &model.soft_surface_edges;
    let mut normal_sum = vec![Vec3::ZERO; model.particle_count];
    for _ in 0..sweeps.max(1) {
        bvh.refit(model, state);
        let contacts = gather_ee_contacts(model, state, bvh, margin);
        if contacts.is_empty() {
            break;
        }
        let q = state.particle_q.host_mut()?;
        for ee in &contacts {
            let ea = edges[ee.edge_a_global_id as usize];
            let eb = edges[ee.edge_b_global_id as usize];
            let touching = |i: u32| vt_contact.get(i as usize).copied().unwrap_or(false);
            if ea.iter().chain(&eb).all(|&i| touching(i)) {
                continue;
            }
            project_one_ee(ee, q, edges, &inv_mass, &mut normal_sum);
        }
    }
    Ok(())
}
