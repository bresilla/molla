// GPU EPA — Expanding Polytope Algorithm in WGSL.
//
// Per-pair: read the 4-vertex GJK simplex from gjk_simplex_in,
// expand it iteratively into a polytope, and write the contact
// (normal, depth, point_a, point_b, status) into epa_out.
//
// Bounded-polytope variant: per-thread fixed arrays cap vertex /
// face counts. Pairs that overflow or fail to converge emit a
// `status = STATUS_FALLBACK` flag so the host can re-run them on
// CPU EPA.
//
// Reference: crates/molla/src/geometry/epa.rs (CPU port that this
// kernel mirrors).

struct Transform {
    position: vec4<f32>,
    rotation: vec4<f32>,
};

const KIND_SPHERE:    u32 = 0u;
const KIND_PLANE:     u32 = 1u;
const KIND_BOX:       u32 = 2u;
const KIND_CAPSULE:   u32 = 3u;
const KIND_CYLINDER:  u32 = 4u;
const KIND_CONE:      u32 = 5u;
const KIND_ELLIPSOID: u32 = 6u;
const KIND_SKIP:      u32 = 0xffu;
const STATIC_BODY:   i32 = -1;

const MAX_VERTICES: u32 = 32u;
const MAX_FACES:    u32 = 64u;
const MAX_ITERS:    u32 = 32u;

const STATUS_OK:       u32 = 1u;  // contact valid
const STATUS_FALLBACK: u32 = 2u;  // host EPA on CPU
const STATUS_NONE:     u32 = 0u;  // pair was disjoint or skipped
const STATUS_UNCONVERGED: u32 = 3u;  // polytope degenerated before converging

// Stride matches GjkKernel::GJK_SIMPLEX_STRIDE — 12 vec4 per pair
// (4 vertices × 3 vec3 (w, a, b)).
const SIMPLEX_STRIDE: u32 = 12u;

struct Uniforms {
    pair_count:  u32,
    shape_count: u32,
    _pad0:       u32,
    _pad1:       u32,
};

@group(0) @binding(0) var<storage, read>  shape_geom_kind:  array<u32>;
@group(0) @binding(1) var<storage, read>  shape_geom_data:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>  shape_body:       array<i32>;
@group(0) @binding(3) var<storage, read>  shape_transform:  array<Transform>;
@group(0) @binding(4) var<storage, read>  body_q:           array<Transform>;

@group(1) @binding(0) var<storage, read>  pair_a:           array<u32>;
@group(1) @binding(1) var<storage, read>  pair_b:           array<u32>;
@group(1) @binding(2) var<storage, read>  overlap_in:       array<u32>;
@group(1) @binding(3) var<storage, read>  gjk_simplex_in:   array<vec4<f32>>;

// Output stride: 16 f32 per pair. Layout per pair `i`
// (base = i*16):
//   [0..3]   normal.xyz, depth
//   [4..7]   point_a.xyz, _
//   [8..11]  point_b.xyz, _
//   [12..15] status_bits_as_f32, _, _, _
@group(2) @binding(0) var<storage, read_write> epa_out: array<f32>;
const EPA_OUT_STRIDE: u32 = 16u;

@group(3) @binding(0) var<uniform> u: Uniforms;

// ── Quat / transform helpers (mirror gjk.wgsl). ─────────────────
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = q.xyz;
    let t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}
fn quat_conj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.x, -q.y, -q.z, q.w);
}
fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    );
}
fn xf_compose(parent: Transform, local: Transform) -> Transform {
    var out: Transform;
    out.position = vec4<f32>(parent.position.xyz + quat_rotate(parent.rotation, local.position.xyz), 0.0);
    out.rotation = quat_mul(parent.rotation, local.rotation);
    return out;
}
fn world_xf_of(shape: u32) -> Transform {
    let body = shape_body[shape];
    let local = shape_transform[shape];
    if (body == STATIC_BODY) { return local; }
    return xf_compose(body_q[u32(body)], local);
}

// ── Inline support functions in shape-local frame. ──────────────
fn local_support(kind: u32, data: vec3<f32>, dir_local: vec3<f32>) -> vec3<f32> {
    if (kind == KIND_SPHERE) {
        let r = data.x;
        let len_sq = dot(dir_local, dir_local);
        if (len_sq < 1e-24) { return vec3<f32>(0.0); }
        return dir_local * (r / sqrt(len_sq));
    }
    if (kind == KIND_BOX) {
        return vec3<f32>(
            select(-data.x, data.x, dir_local.x >= 0.0),
            select(-data.y, data.y, dir_local.y >= 0.0),
            select(-data.z, data.z, dir_local.z >= 0.0),
        );
    }
    if (kind == KIND_CAPSULE) {
        let half_h = data.x;
        let r = data.y;
        let cap_y = select(-half_h, half_h, dir_local.y >= 0.0);
        let len_sq = dot(dir_local, dir_local);
        var sphere = vec3<f32>(0.0);
        if (len_sq > 1e-24) {
            sphere = dir_local * (r / sqrt(len_sq));
        }
        return vec3<f32>(sphere.x, cap_y + sphere.y, sphere.z);
    }
    if (kind == KIND_CYLINDER) {
        let half_h = data.x;
        let r = data.y;
        let cap_y = select(-half_h, half_h, dir_local.y >= 0.0);
        let xz = vec2<f32>(dir_local.x, dir_local.z);
        let xz_len = length(xz);
        var edge = vec2<f32>(r, 0.0);
        if (xz_len > 1e-12) {
            edge = xz * (r / xz_len);
        }
        return vec3<f32>(edge.x, cap_y, edge.y);
    }
    if (kind == KIND_CONE) {
        let half_h = data.x;
        let r = data.y;
        let apex_dot = half_h * dir_local.y;
        let xz = vec2<f32>(dir_local.x, dir_local.z);
        let xz_len = length(xz);
        var edge = vec2<f32>(r, 0.0);
        if (xz_len > 1e-12) {
            edge = xz * (r / xz_len);
        }
        let base_dot = edge.x * dir_local.x + edge.y * dir_local.z - half_h * dir_local.y;
        if (apex_dot >= base_dot) {
            return vec3<f32>(0.0, half_h, 0.0);
        }
        return vec3<f32>(edge.x, -half_h, edge.y);
    }
    if (kind == KIND_ELLIPSOID) {
        // Mirror of CPU `support_ellipsoid` (per-axis scale → norm →
        // rescale). Stage 30.
        let scaled = vec3<f32>(
            data.x * dir_local.x,
            data.y * dir_local.y,
            data.z * dir_local.z,
        );
        let len_sq = dot(scaled, scaled);
        if (len_sq < 1e-24) {
            return vec3<f32>(data.x, 0.0, 0.0);
        }
        let inv_len = inverseSqrt(len_sq);
        return vec3<f32>(
            data.x * scaled.x * inv_len,
            data.y * scaled.y * inv_len,
            data.z * scaled.z * inv_len,
        );
    }
    return vec3<f32>(0.0);
}
fn world_support(shape: u32, dir_world: vec3<f32>) -> vec3<f32> {
    let xf = world_xf_of(shape);
    let inv_rot = quat_conj(xf.rotation);
    let dir_local = quat_rotate(inv_rot, dir_world);
    let kind = shape_geom_kind[shape];
    let data = shape_geom_data[shape].xyz;
    let local_p = local_support(kind, data, dir_local);
    return xf.position.xyz + quat_rotate(xf.rotation, local_p);
}

struct SupportPair { w: vec3<f32>, a: vec3<f32>, b: vec3<f32>, };
// Radius added around shape A's support, zero unless a caller sets it.
var<private> support_inflation: f32;

fn inflation_along(dir: vec3<f32>) -> vec3<f32> {
    let scale = max(abs(dir.x), max(abs(dir.y), abs(dir.z)));
    if (!(support_inflation > 0.0) || !(scale > 0.0)) { return vec3<f32>(0.0); }
    let unit = dir / scale;
    return unit * (support_inflation / length(unit));
}

fn minkowski_support_pair(sa: u32, sb: u32, dir: vec3<f32>) -> SupportPair {
    var out: SupportPair;
    out.a = world_support(sa, dir) + inflation_along(dir);
    out.b = world_support(sb, -dir);
    out.w = out.a - out.b;
    return out;
}

// ── Per-thread polytope storage. WGSL doesn't allow per-thread
// dynamic-size arrays, so we cap and store in `var` private. ────
var<private> v_w: array<vec3<f32>, MAX_VERTICES>;
var<private> v_a: array<vec3<f32>, MAX_VERTICES>;
var<private> v_b: array<vec3<f32>, MAX_VERTICES>;
var<private> v_count: u32;

// Faces: 3 vertex indices + outward unit normal + signed distance.
var<private> f_i0: array<u32, MAX_FACES>;
var<private> f_i1: array<u32, MAX_FACES>;
var<private> f_i2: array<u32, MAX_FACES>;
var<private> f_normal: array<vec3<f32>, MAX_FACES>;
var<private> f_dist:   array<f32, MAX_FACES>;
var<private> f_alive:  array<u32, MAX_FACES>;
var<private> f_count: u32;

fn add_vertex(w: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> i32 {
    if (v_count >= MAX_VERTICES) { return -1; }
    let idx = v_count;
    v_w[idx] = w;
    v_a[idx] = a;
    v_b[idx] = b;
    v_count = v_count + 1u;
    return i32(idx);
}

// Relative tolerances of the polytope, scaled by its largest vertex.
const EPA_TOLERANCE: f32 = 1e-6;
const EPA_SLIVER: f32 = 7.6293945e-6;
var<private> v_scale: f32;

fn polytope_scale() -> f32 {
    var scale = 0.0;
    for (var k = 0u; k < v_count; k += 1u) { scale = max(scale, length(v_w[k])); }
    return scale;
}

// Store a face over a dead slot or at the end. Returns the slot, -1
// when full, -2 for a sliver, -3 when the origin lies outside it.
fn add_face(i0: u32, i1: u32, i2: u32) -> i32 {
    let v0 = v_w[i0];
    let n_raw = cross(v_w[i1] - v0, v_w[i2] - v0);
    let len = length(n_raw);
    if (!(len > EPA_SLIVER * v_scale * v_scale)) { return -2; }
    let n = n_raw / len;
    let d = dot(v0, n);
    if (d < -EPA_TOLERANCE * v_scale) { return -3; }
    var idx = f_count;
    for (var k = 0u; k < f_count; k += 1u) {
        if (f_alive[k] == 0u) { idx = k; break; }
    }
    if (idx >= MAX_FACES) { return -1; }
    f_i0[idx] = i0;
    f_i1[idx] = i1;
    f_i2[idx] = i2;
    f_normal[idx] = n;
    f_dist[idx] = max(d, 0.0);
    f_alive[idx] = 1u;
    if (idx == f_count) { f_count = f_count + 1u; }
    return i32(idx);
}

// The four outward faces of the tetrahedron in vertices 0..3; false
// when it is flat or, with `enclose`, when the origin lies outside.
fn build_initial_tetra(enclose: bool) -> bool {
    if (v_count < 4u) { return false; }
    f_count = 0u;
    v_scale = polytope_scale();
    var i0a = array<u32, 4>(0u, 0u, 0u, 1u);
    var i1a = array<u32, 4>(1u, 2u, 3u, 3u);
    var i2a = array<u32, 4>(2u, 3u, 1u, 2u);
    var oppa = array<u32, 4>(3u, 1u, 2u, 0u);
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        var i0 = i0a[k]; var i1 = i1a[k]; var i2 = i2a[k];
        let v0 = v_w[i0];
        let n_raw = cross(v_w[i1] - v0, v_w[i2] - v0);
        let len = length(n_raw);
        if (!(len > 0.0)) { return false; }
        var n = n_raw / len;
        if (dot(n, v_w[oppa[k]] - v0) > 0.0) {
            let tmp = i1; i1 = i2; i2 = tmp;
            n = -n;
        }
        let d = dot(v0, n);
        if (enclose && d < -EPA_TOLERANCE * v_scale) { return false; }
        f_i0[k] = i0; f_i1[k] = i1; f_i2[k] = i2;
        f_normal[k] = n; f_dist[k] = max(d, 0.0); f_alive[k] = 1u;
        f_count = f_count + 1u;
    }
    return true;
}

fn add_support(sa: u32, sb: u32, dir: vec3<f32>) {
    let p = minkowski_support_pair(sa, sb, dir);
    _ = add_vertex(p.w, p.a, p.b);
}

fn orthonormal_to(v: vec3<f32>) -> vec3<f32> {
    let sign = select(-1.0, 1.0, v.z >= 0.0);
    let a = -1.0 / (sign + v.z);
    return vec3<f32>(v.x * v.y * a, sign + v.y * v.y * a, -v.y);
}

// Pad a 1-, 2- or 3-point simplex to a tetrahedron with supports
// along directions orthogonal to its span.
fn pad_to_tetra(sa: u32, sb: u32) -> bool {
    if (v_count == 0u) { return false; }
    if (v_count == 1u) {
        var axes = array<vec3<f32>, 6>(
            vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0),
            vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0),
        );
        for (var k = 0u; k < 6u; k += 1u) {
            let p = minkowski_support_pair(sa, sb, axes[k]);
            if (any(p.w != v_w[0])) { _ = add_vertex(p.w, p.a, p.b); break; }
        }
        if (v_count < 2u) { return false; }
    }
    if (v_count == 2u) {
        let seg = v_w[1] - v_w[0];
        let seg_scale = max(abs(seg.x), max(abs(seg.y), abs(seg.z)));
        if (!(seg_scale > 0.0)) { return false; }
        let perp = orthonormal_to(normalize(seg / seg_scale));
        let pos = minkowski_support_pair(sa, sb, perp);
        let neg = minkowski_support_pair(sa, sb, -perp);
        var pick = neg;
        if (dot(pos.w - v_w[0], perp) >= dot(neg.w - v_w[0], -perp)) { pick = pos; }
        if (!(length(cross(pick.w - v_w[0], seg)) > 0.0)) { return false; }
        _ = add_vertex(pick.w, pick.a, pick.b);
    }
    if (v_count == 3u) {
        let raw = cross(v_w[1] - v_w[0], v_w[2] - v_w[0]);
        let len = length(raw);
        if (!(len > 0.0)) { return false; }
        let n = raw / len;
        let toward = select(n, -n, dot(v_w[0], n) < 0.0);
        var p = minkowski_support_pair(sa, sb, toward);
        if (dot(p.w - v_w[0], toward) <= 0.0) {
            p = minkowski_support_pair(sa, sb, -toward);
            if (abs(dot(p.w - v_w[0], n)) <= 0.0) { return false; }
        }
        _ = add_vertex(p.w, p.a, p.b);
    }
    return v_count >= 4u;
}

// Find the live face nearest the origin. Returns -1 if none.
fn nearest_face() -> i32 {
    var best: i32 = -1;
    var best_d: f32 = 1e30;
    for (var i: u32 = 0u; i < f_count; i = i + 1u) {
        if (f_alive[i] == 0u) { continue; }
        if (f_dist[i] < best_d) {
            best_d = f_dist[i];
            best = i32(i);
        }
    }
    return best;
}

// Weights of the ends of the segment from `s` to `e` for its point nearest `p`.
fn segment_weights(s: vec3<f32>, e: vec3<f32>, p: vec3<f32>) -> vec2<f32> {
    let way = e - s;
    let square = dot(way, way);
    if (!(square > 0.0)) { return vec2<f32>(1.0, 0.0); }
    let t = clamp(dot(p - s, way) / square, 0.0, 1.0);
    return vec2<f32>(1.0 - t, t);
}

// Height over length below which a triangle counts as thin.
const THIN: f32 = 1e-2;
// How far a weight may lie below zero and still count as rounded.
const WEIGHT_ROUNDING: f32 = 1e-3;

// Weights, none negative, of the point of triangle (a, b, c) nearest `p`: from its plane, or
// from its edges when the foot of `p` lies outside or the triangle is thin and an edge
// passes nearer.
fn nearest_weights(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let foot = barycentric(a, b, c, p);
    let inside = all(foot >= vec3<f32>(0.0));
    let ab = b - a;
    let ac = c - a;
    let long = max(dot(ab, ab), max(dot(ac, ac), dot(c - b, c - b)));
    if (inside && length(cross(ab, ac)) > THIN * long) { return foot; }
    let on_ab = segment_weights(a, b, p);
    let on_ac = segment_weights(a, c, p);
    let on_bc = segment_weights(b, c, p);
    var choices = array<vec3<f32>, 4>(vec3<f32>(on_ab, 0.0), vec3<f32>(on_ac.x, 0.0, on_ac.y),
        vec3<f32>(0.0, on_bc), foot);
    var best = choices[0];
    var least = 3.4028234e38;
    for (var k = 0u; k < 4u; k += 1u) {
        if (k == 3u && !inside) { break; }
        let w = choices[k];
        let off = a * w.x + b * w.y + c * w.z - p;
        if (dot(off, off) < least) {
            best = w;
            least = dot(off, off);
        }
    }
    return best;
}

// Compute barycentric (u, v, w) of `p` projected onto triangle (a,b,c).
fn barycentric(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = dot(v0, v0);
    let d01 = dot(v0, v1);
    let d11 = dot(v1, v1);
    let d20 = dot(v2, v0);
    let d21 = dot(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if (abs(denom) < 1e-24) { return vec3<f32>(1.0, 0.0, 0.0); }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let uu = 1.0 - v - w;
    return vec3<f32>(uu, v, w);
}

fn write_contact(i: u32, normal: vec3<f32>, depth: f32, pa: vec3<f32>, pb: vec3<f32>, status: u32) {
    let base = i * EPA_OUT_STRIDE;
    epa_out[base + 0u]  = normal.x;
    epa_out[base + 1u]  = normal.y;
    epa_out[base + 2u]  = normal.z;
    epa_out[base + 3u]  = depth;
    epa_out[base + 4u]  = pa.x;
    epa_out[base + 5u]  = pa.y;
    epa_out[base + 6u]  = pa.z;
    epa_out[base + 7u]  = 0.0;
    epa_out[base + 8u]  = pb.x;
    epa_out[base + 9u]  = pb.y;
    epa_out[base + 10u] = pb.z;
    epa_out[base + 11u] = 0.0;
    epa_out[base + 12u] = bitcast<f32>(status);
    epa_out[base + 13u] = 0.0;
    epa_out[base + 14u] = 0.0;
    epa_out[base + 15u] = 0.0;
}

// Edge silhouette tracking. We push directed edges (a→b) from each
// visible face; for a pair (b, a) already in the list, we cancel
// (the edge was interior, not silhouette).
const MAX_EDGES: u32 = 192u; // 3 * MAX_FACES is the worst-case
var<private> e_a: array<u32, MAX_EDGES>;
var<private> e_b: array<u32, MAX_EDGES>;
var<private> e_count: u32;

fn push_edge(a: u32, b: u32) -> u32 {
    // Cancel a matching reverse edge if present.
    for (var i: u32 = 0u; i < e_count; i = i + 1u) {
        if (e_a[i] == b && e_b[i] == a) {
            // Swap-remove with last edge.
            let last = e_count - 1u;
            e_a[i] = e_a[last];
            e_b[i] = e_b[last];
            e_count = last;
            return 1u;
        }
    }
    if (e_count >= MAX_EDGES) { return 0u; }
    e_a[e_count] = a;
    e_b[e_count] = b;
    e_count = e_count + 1u;
    return 1u;
}

@compute @workgroup_size(64)
fn epa_solve(@builtin(global_invocation_id) gid: vec3<u32>) {
    epa_pair(gid.x);
}

fn epa_pair(i: u32) {
    if (i >= u.pair_count) { return; }
    // Default: write a zero status so callers see "no contact" for
    // pairs we skipped.
    write_contact(i, vec3<f32>(0.0, 1.0, 0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0), STATUS_NONE);

    // Only run on pairs the GJK pass marked as overlapping.
    if (overlap_in[i] != 1u) { return; }

    let sa = pair_a[i];
    let sb = pair_b[i];
    if (sa >= u.shape_count || sb >= u.shape_count) { return; }
    let ka = shape_geom_kind[sa];
    let kb = shape_geom_kind[sb];
    if (ka == KIND_PLANE || kb == KIND_PLANE
        || ka == KIND_SKIP || kb == KIND_SKIP) {
        write_contact(i, vec3<f32>(0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0), STATUS_FALLBACK);
        return;
    }

    // Seed polytope: the GJK simplex padded to a tetrahedron, or four
    // diagonal supports when that cannot enclose the origin.
    v_count = 0u;
    f_count = 0u;
    let base = i * SIMPLEX_STRIDE;
    let n_seed = u32(gjk_simplex_in[base + 2u].w);
    for (var k: u32 = 0u; k < n_seed && k < 4u; k = k + 1u) {
        let off = base + k * 3u;
        _ = add_vertex(gjk_simplex_in[off].xyz, gjk_simplex_in[off + 1u].xyz, gjk_simplex_in[off + 2u].xyz);
    }
    if (!(pad_to_tetra(sa, sb) && build_initial_tetra(true))) {
        v_count = 0u;
        add_support(sa, sb, vec3<f32>(1.0, 1.0, 1.0));
        add_support(sa, sb, vec3<f32>(-1.0, -1.0, 1.0));
        add_support(sa, sb, vec3<f32>(-1.0, 1.0, -1.0));
        add_support(sa, sb, vec3<f32>(1.0, -1.0, -1.0));
        if (!build_initial_tetra(false)) {
            write_contact(i, vec3<f32>(0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0), STATUS_FALLBACK);
            return;
        }
    }
    let tolerance = EPA_TOLERANCE * v_scale;

    // Expand towards the nearest face until the support stops gaining; a
    // full polytope keeps that face, and a sliver, a non-convex step or an
    // empty horizon leaves the pair unconverged.
    var converged_face: i32 = -1;
    for (var iter: u32 = 0u; iter < MAX_ITERS; iter = iter + 1u) {
        let face_idx = nearest_face();
        if (face_idx < 0) {
            write_contact(i, vec3<f32>(0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0), STATUS_FALLBACK);
            return;
        }
        converged_face = face_idx;
        let fi = u32(face_idx);
        let n = f_normal[fi];
        let support = minkowski_support_pair(sa, sb, n);
        if (dot(support.w, n) - f_dist[fi] <= tolerance) { break; }
        let v_new = add_vertex(support.w, support.a, support.b);
        if (v_new < 0) { break; }
        let new_idx = u32(v_new);

        e_count = 0u;
        var free = MAX_FACES - f_count;
        for (var k: u32 = 0u; k < f_count; k = k + 1u) {
            if (f_alive[k] == 0u) { free += 1u; continue; }
            if (dot(f_normal[k], v_w[new_idx] - v_w[f_i0[k]]) > -tolerance) {
                f_alive[k] = 2u;
                free += 1u;
                _ = push_edge(f_i0[k], f_i1[k]);
                _ = push_edge(f_i1[k], f_i2[k]);
                _ = push_edge(f_i2[k], f_i0[k]);
            }
        }
        var degenerate = e_count == 0u;
        for (var k: u32 = 0u; k < e_count; k = k + 1u) {
            let v0 = v_w[e_a[k]];
            let raw = cross(v_w[e_b[k]] - v0, v_w[new_idx] - v0);
            let len = length(raw);
            if (!(len > EPA_SLIVER * v_scale * v_scale) || dot(v0, raw / len) < -tolerance) {
                degenerate = true;
            }
        }
        if (degenerate) {
            write_contact(i, vec3<f32>(0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0), STATUS_UNCONVERGED);
            return;
        }
        let stitchable = free >= e_count;
        for (var k: u32 = 0u; k < f_count; k = k + 1u) {
            if (f_alive[k] == 2u) { f_alive[k] = select(1u, 0u, stitchable); }
        }
        if (!stitchable) { break; }
        for (var k: u32 = 0u; k < e_count; k = k + 1u) {
            _ = add_face(e_a[k], e_b[k], new_idx);
        }
        converged_face = -1;
    }
    if (converged_face < 0) {
        converged_face = nearest_face();
        if (converged_face < 0) {
            write_contact(i, vec3<f32>(0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0), STATUS_FALLBACK);
            return;
        }
    }

    let fi = u32(converged_face);
    let n = f_normal[fi];
    let d = f_dist[fi];
    var bc = barycentric(v_w[f_i0[fi]], v_w[f_i1[fi]], v_w[f_i2[fi]], n * d);
    if (!all(bc >= vec3<f32>(-WEIGHT_ROUNDING))) {
        bc = nearest_weights(v_w[f_i0[fi]], v_w[f_i1[fi]], v_w[f_i2[fi]], n * d);
    }
    let pa = v_a[f_i0[fi]] * bc.x + v_a[f_i1[fi]] * bc.y + v_a[f_i2[fi]] * bc.z;
    let pb = v_b[f_i0[fi]] * bc.x + v_b[f_i1[fi]] * bc.y + v_b[f_i2[fi]] * bc.z;
    write_contact(i, n, max(d, 0.0), pa, pb, STATUS_OK);
}
