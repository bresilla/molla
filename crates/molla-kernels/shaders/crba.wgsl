// Composite Rigid Body Algorithm — joint-space mass matrix M(q).
//
// Mirrors `crates/molla/src/solvers/crba.rs::mass_matrix`. One workgroup
// invocation per articulation; per-thread scratch sized to
// MAX_JOINTS_PER_ART = 64 (matches `featherstone.wgsl`).
//
// Output: dense `N×N` row-major mass matrix per articulation, packed
// into a flat `f32` buffer with per-articulation offsets given by
// `mass_offsets[a..a+1]`. `N` is the articulation's local DOF total
// (including multi-DOF joints and zero columns for locked axes).
//
// Spatial-vector convention: `[linear; angular]`. Spatial inertia is
// expressed about the world origin via `smat6_world_origin` — the
// CRBA-style helper used by the CPU port.

struct Transform {
    position: vec4<f32>,
    rotation: vec4<f32>,
};

struct Mat3Cols {
    col0: vec4<f32>,
    col1: vec4<f32>,
    col2: vec4<f32>,
};

struct Uniforms {
    articulation_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

const JOINT_PRISMATIC: u32 = 0u;
const JOINT_REVOLUTE:  u32 = 1u;
const JOINT_FIXED:     u32 = 3u;

const MAX_JOINTS_PER_ART: u32 = 128u;

// Group 0 — Model
@group(0) @binding(0)  var<storage, read> joint_type:         array<u32>;
@group(0) @binding(1)  var<storage, read> joint_parent:       array<i32>;
@group(0) @binding(2)  var<storage, read> joint_child:        array<i32>;
@group(0) @binding(3)  var<storage, read> joint_x_p:          array<Transform>;
@group(0) @binding(4)  var<storage, read> joint_axis:         array<vec4<f32>>;
@group(0) @binding(5)  var<storage, read> joint_dof_offset:   array<u32>;
@group(0) @binding(6)  var<storage, read> body_mass:          array<f32>;
@group(0) @binding(7)  var<storage, read> body_inertia:       array<Mat3Cols>;
@group(0) @binding(8)  var<storage, read> body_com:           array<vec4<f32>>;
@group(0) @binding(9)  var<storage, read> body_q:             array<Transform>;
@group(0) @binding(10) var<storage, read> joint_x_c: array<Transform>;
@group(0) @binding(11) var<storage, read> joint_reversed: array<u32>;
@group(0) @binding(12) var<storage, read> joint_enabled: array<u32>;
@group(0) @binding(13) var<storage, read> body_flags: array<u32>;
@group(0) @binding(14) var<storage, read> joint_limit_lower: array<f32>;
@group(0) @binding(15) var<storage, read> joint_limit_upper: array<f32>;
@group(0) @binding(16) var<storage, read> joint_armature: array<f32>;

// Group 1 — Articulation CSR + output
@group(1) @binding(0) var<storage, read>       art_offsets:  array<u32>;
@group(1) @binding(1) var<storage, read>       mass_offsets: array<u32>;
@group(1) @binding(2) var<storage, read_write> mass_matrix:  array<f32>;

// Group 2 — Uniforms
@group(2) @binding(0) var<uniform> uniforms: Uniforms;

// ─── Quaternion / transform helpers ────────────────────────────────

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
        a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
        a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,
        a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z,
    );
}
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    let s = q.w;
    return 2.0 * dot(u, v) * u + (s*s - dot(u,u)) * v + 2.0 * s * cross(u, v);
}
fn transform_compose(a: Transform, b: Transform) -> Transform {
    var r: Transform;
    r.rotation = normalize(quat_mul(a.rotation, b.rotation));
    r.position = vec4<f32>(a.position.xyz + quat_rotate(a.rotation, b.position.xyz), 0.0);
    return r;
}
fn mat3_from_cols(m: Mat3Cols) -> mat3x3<f32> {
    return mat3x3<f32>(m.col0.xyz, m.col1.xyz, m.col2.xyz);
}
fn rotate_inertia(q: vec4<f32>, i_local: mat3x3<f32>) -> mat3x3<f32> {
    let r0 = quat_rotate(q, vec3<f32>(1.0, 0.0, 0.0));
    let r1 = quat_rotate(q, vec3<f32>(0.0, 1.0, 0.0));
    let r2 = quat_rotate(q, vec3<f32>(0.0, 0.0, 1.0));
    let r = mat3x3<f32>(r0, r1, r2);
    let rt = transpose(r);
    return r * i_local * rt;
}

// ─── Spatial Jacobian column at world origin ──────────────────────
// Matches `solvers/crba.rs`: `body_point_world = ZERO`, so the linear
// component reduces to `axis × (-origin)` for revolute, `axis` for
// prismatic. Returned as (lin, ang).

struct SpatialV {
    lin: vec3<f32>,
    ang: vec3<f32>,
};

fn jacobian_col_world_origin(jt: u32, axis_w: vec3<f32>, origin_w: vec3<f32>) -> SpatialV {
    var s: SpatialV;
    s.lin = vec3<f32>(0.0);
    s.ang = vec3<f32>(0.0);
    if (jt == JOINT_REVOLUTE) {
        s.lin = cross(axis_w, -origin_w);
        s.ang = axis_w;
    } else if (jt == JOINT_PRISMATIC) {
        s.lin = axis_w;
    }
    return s;
}

// Compact 10-float spatial inertia at origin:
//   [0]      = mass
//   [1..4]   = h = mass * com_world
//   [4..10]  = symmetric 3x3 I_0 = I_C + m * (|c|^2 I - c c^T)
//              ordered (xx, xy, xz, yy, yz, zz)
var<workgroup> wg_parent:   array<i32, MAX_JOINTS_PER_ART>;
var<workgroup> wg_dof_off:  array<u32, MAX_JOINTS_PER_ART>;
var<workgroup> wg_dof_w:    array<u32, MAX_JOINTS_PER_ART>;
var<workgroup> wg_slin:     array<f32, 2304>; // 128 * 6 * 3
var<workgroup> wg_sang:     array<f32, 2304>; // 128 * 6 * 3
var<workgroup> wg_ia:       array<f32, 1280>; // 128 * 10

fn wg_load_slin(k: u32, d: u32) -> vec3<f32> {
    let idx = (k * 6u + d) * 3u;
    return vec3<f32>(wg_slin[idx], wg_slin[idx + 1u], wg_slin[idx + 2u]);
}
fn wg_load_sang(k: u32, d: u32) -> vec3<f32> {
    let idx = (k * 6u + d) * 3u;
    return vec3<f32>(wg_sang[idx], wg_sang[idx + 1u], wg_sang[idx + 2u]);
}

// ─── Kernel ────────────────────────────────────────────────────────

@compute @workgroup_size(32)
fn crba_step(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let art = wid.x;
    if (art >= uniforms.articulation_count) { return; }
    let j_begin = art_offsets[art];
    let j_end   = art_offsets[art + 1u];
    let n = j_end - j_begin;
    if (n == 0u || n > MAX_JOINTS_PER_ART) { return; }

    let origin = body_q[u32(joint_child[j_begin])].position.xyz;
    let dof_base = joint_dof_offset[j_begin];
    let dof_total = joint_dof_offset[j_end] - dof_base;

    // Pass 1 — motion columns and compact body spatial inertia about articulation origin (warp-parallel).
    for (var k = lid; k < n; k = k + 32u) {
        let j = j_begin + k;
        let jt = joint_type[j];
        let parent_body = joint_parent[j];
        let child = u32(joint_child[j]);

        var pl: i32 = -1;
        if (parent_body >= 0) {
            for (var kk = 0u; kk < k; kk = kk + 1u) {
                if (joint_child[j_begin + kk] == parent_body) {
                    pl = i32(kk);
                    break;
                }
            }
        }
        wg_parent[k] = pl;

        let dw = response_width(jt);
        wg_dof_off[k] = joint_dof_offset[j] - dof_base;
        wg_dof_w[k]   = dw;
        let frame = response_frame(j, 0u);
        for (var d = 0u; d < dw; d += 1u) {
            let column = response_column(j, d, frame, origin);
            let idx = (k * 6u + d) * 3u;
            wg_slin[idx]      = column.linear.x;
            wg_slin[idx + 1u] = column.linear.y;
            wg_slin[idx + 2u] = column.linear.z;
            wg_sang[idx]      = column.angular.x;
            wg_sang[idx + 1u] = column.angular.y;
            wg_sang[idx + 2u] = column.angular.z;
        }

        let cw = body_q[child];
        let m = body_mass[child];
        let c = cw.position.xyz - origin + quat_rotate(cw.rotation, body_com[child].xyz);
        let i_world = rotate_inertia(cw.rotation, mat3_from_cols(body_inertia[child]));
        let ib = k * 10u;
        wg_ia[ib]      = m;
        wg_ia[ib + 1u] = m * c.x;
        wg_ia[ib + 2u] = m * c.y;
        wg_ia[ib + 3u] = m * c.z;
        wg_ia[ib + 4u] = i_world[0][0] + m * (c.y * c.y + c.z * c.z);
        wg_ia[ib + 5u] = i_world[1][0] - m * c.x * c.y;
        wg_ia[ib + 6u] = i_world[2][0] - m * c.x * c.z;
        wg_ia[ib + 7u] = i_world[1][1] + m * (c.x * c.x + c.z * c.z);
        wg_ia[ib + 8u] = i_world[2][1] - m * c.y * c.z;
        wg_ia[ib + 9u] = i_world[2][2] + m * (c.x * c.x + c.y * c.y);
    }
    workgroupBarrier();

    // Pass 2 — composite-inertia accumulation, leaf to root (in-place 10-float add on lane 0).
    let n_dof = dof_total;
    let m_off = mass_offsets[art];
    if (lid == 0u) {
        for (var ki = 0u; ki < n; ki = ki + 1u) {
            let k = n - 1u - ki;
            let pl = wg_parent[k];
            if (pl >= 0) {
                let pb = u32(pl) * 10u;
                let kb = k * 10u;
                for (var s = 0u; s < 10u; s = s + 1u) {
                    wg_ia[pb + s] += wg_ia[kb + s];
                }
            }
        }
    }
    // Zero mass_matrix in parallel (lanes 0..31 after lane 0 finishes, or all lanes in parallel before Pass 3).
    workgroupBarrier();
    let total_m = n_dof * n_dof;
    for (var i = lid; i < total_m; i = i + 32u) {
        mass_matrix[m_off + i] = 0.0;
    }
    workgroupBarrier();

    // Pass 3 — fill M in parallel across joints k (disjoint row/col pairs per k since ancestor p < k).
    for (var k = lid; k < n; k = k + 32u) {
        let dof_k = wg_dof_off[k];
        let dw_k = wg_dof_w[k];
        let kb = k * 10u;
        let m  = wg_ia[kb];
        let h  = vec3<f32>(wg_ia[kb + 1u], wg_ia[kb + 2u], wg_ia[kb + 3u]);
        let ix = vec3<f32>(wg_ia[kb + 4u], wg_ia[kb + 5u], wg_ia[kb + 6u]);
        let iy = vec3<f32>(wg_ia[kb + 5u], wg_ia[kb + 7u], wg_ia[kb + 8u]);
        let iz = vec3<f32>(wg_ia[kb + 6u], wg_ia[kb + 8u], wg_ia[kb + 9u]);
        let gbase = joint_dof_offset[j_begin + k];
        for (var a = 0u; a < dw_k; a += 1u) {
            let vl = wg_load_slin(k, a);
            let va = wg_load_sang(k, a);
            let active_a = dot(vl, vl) + dot(va, va) > 0.0;
            let linear = m * vl - cross(h, va);
            let angular = cross(h, vl) + vec3<f32>(dot(ix, va), dot(iy, va), dot(iz, va));
            for (var b = 0u; b <= a; b += 1u) {
                var value = dot(wg_load_slin(k, b), linear) + dot(wg_load_sang(k, b), angular);
                if (a == b && active_a) {
                    value += joint_armature[gbase + a];
                }
                mass_matrix[m_off + (dof_k + a) * n_dof + dof_k + b] = value;
                mass_matrix[m_off + (dof_k + b) * n_dof + dof_k + a] = value;
            }
            var cur = wg_parent[k];
            loop {
                if cur < 0 { break; }
                let p = u32(cur);
                let dof_p = wg_dof_off[p];
                let dw_p = wg_dof_w[p];
                for (var b = 0u; b < dw_p; b += 1u) {
                    let value = dot(wg_load_slin(p, b), linear) + dot(wg_load_sang(p, b), angular);
                    mass_matrix[m_off + (dof_k + a) * n_dof + dof_p + b] = value;
                    mass_matrix[m_off + (dof_p + b) * n_dof + dof_k + a] = value;
                }
                cur = wg_parent[p];
            }
        }
    }
}
