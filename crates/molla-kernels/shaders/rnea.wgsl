// Recursive Newton-Euler — joint-space inverse dynamics on the GPU.
//
// Mirrors `crates/molla-solvers/src/rnea.rs::inverse_dynamics`. One
// workgroup invocation per articulation; per-joint scratch sized to
// MAX_JOINTS_PER_ART = 64. Supports all 8 joint kinds (0..=7:
// prismatic, revolute, ball, fixed, free, distance, d6, cable),
// reversed joints, prescribed body motion (FIXED / KINEMATIC),
// disabled joints, and per-axis equality locks via `joint_motion_flags`.
//
// Concatenated with `articulated_response_common.wgsl` at shader build time.

struct Transform {
    position: vec4<f32>,
    rotation: vec4<f32>,
};

struct SpatialVecGpu {
    linear: vec4<f32>,
    angular: vec4<f32>,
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

const BODY_FLAG_KINEMATIC: u32 = 1u;
const BODY_FLAG_FIXED:     u32 = 2u;
const BODY_FLAG_IMMOVABLE: u32 = 3u;

const MAX_JOINTS_PER_ART: u32 = 64u;

// Group 0 — Model
@group(0) @binding(0)  var<storage, read> joint_type:       array<u32>;
@group(0) @binding(1)  var<storage, read> joint_parent:     array<i32>;
@group(0) @binding(2)  var<storage, read> joint_child:      array<i32>;
@group(0) @binding(3)  var<storage, read> joint_x_p:        array<Transform>;
@group(0) @binding(4)  var<storage, read> joint_axis:       array<vec4<f32>>;
@group(0) @binding(5)  var<storage, read> joint_dof_offset: array<u32>;
@group(0) @binding(6)  var<storage, read> body_mass:        array<f32>;
@group(0) @binding(7)  var<storage, read> body_inertia:     array<Mat3Cols>;
@group(0) @binding(8)  var<storage, read> body_com:         array<vec4<f32>>;
@group(0) @binding(9)  var<storage, read> body_world:       array<i32>;
@group(0) @binding(10) var<storage, read> gravity:          array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> joint_x_c:        array<Transform>;
@group(0) @binding(12) var<storage, read> joint_reversed:   array<u32>;
// Bound to `model.joint_motion_flags` (bit 0 = enabled, bit d+1 = equality-locked).
@group(0) @binding(13) var<storage, read> joint_enabled:    array<u32>;
@group(0) @binding(14) var<storage, read> body_flags:       array<u32>;
@group(0) @binding(15) var<storage, read> joint_armature:   array<f32>;

// Group 1 — State
@group(1) @binding(0) var<storage, read> body_q:   array<Transform>;
@group(1) @binding(1) var<storage, read> joint_qd: array<f32>;
@group(1) @binding(2) var<storage, read> body_qd:  array<SpatialVecGpu>;

// Group 2 — Articulation CSR + qdd input + tau output + dof offsets.
@group(2) @binding(0) var<storage, read>       art_offsets: array<u32>;
@group(2) @binding(1) var<storage, read>       dof_offsets: array<u32>;
@group(2) @binding(2) var<storage, read>       qdd_in:      array<f32>;
@group(2) @binding(3) var<storage, read_write> tau_out:     array<f32>;

// Group 3 — Uniforms
@group(3) @binding(0) var<uniform> uniforms: Uniforms;

// ─── Spatial primitives ────────────────────────────────────────────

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
    return r * i_local * transpose(r);
}

struct SpatialV {
    lin: vec3<f32>,
    ang: vec3<f32>,
};

// Apply spatial inertia at the translated recursion origin:
//   linear  = m * (v_lin + v_ang x c)
//   angular = I_world * v_ang + c x linear
fn spatial_inertia_mul(
    mass: f32,
    c: vec3<f32>,
    i_world: mat3x3<f32>,
    v_lin: vec3<f32>,
    v_ang: vec3<f32>,
) -> SpatialV {
    let lin = mass * (v_lin + cross(v_ang, c));
    let ang = i_world * v_ang + cross(c, lin);
    return SpatialV(lin, ang);
}

fn spatial_cross(a_lin: vec3<f32>, a_ang: vec3<f32>, b_lin: vec3<f32>, b_ang: vec3<f32>) -> SpatialV {
    return SpatialV(
        cross(a_ang, b_lin) + cross(a_lin, b_ang),
        cross(a_ang, b_ang),
    );
}

fn spatial_cross_dual(a_lin: vec3<f32>, a_ang: vec3<f32>, b_lin: vec3<f32>, b_ang: vec3<f32>) -> SpatialV {
    return SpatialV(
        cross(a_ang, b_lin),
        cross(a_ang, b_ang) + cross(a_lin, b_lin),
    );
}

// Mirrors CPU `inverse_dynamics` (`FILTER_LOCKED = true`): zero any equality-locked
// axis on Prismatic, Revolute, Ball, or D6 joints in addition to `response_column`.
fn rnea_column(j: u32, d: u32, frame: Transform, reference: vec3<f32>) -> ResponseColumn {
    let kind = joint_type[j];
    if ((kind <= 2u || kind == 6u) && (joint_enabled[j] & (1u << (d + 1u))) != 0u) {
        return ResponseColumn(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    return response_column(j, d, frame, reference);
}

// ─── Kernel ────────────────────────────────────────────────────────

@compute @workgroup_size(64)
fn rnea_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let art = gid.x;
    if (art >= uniforms.articulation_count) { return; }
    let j_begin = art_offsets[art];
    let j_end   = art_offsets[art + 1u];
    let n = j_end - j_begin;
    if (n == 0u) { return; }
    if (n > MAX_JOINTS_PER_ART) { return; }

    var parent_local:     array<i32, MAX_JOINTS_PER_ART>;
    var frames:           array<Transform, MAX_JOINTS_PER_ART>;
    var v_lin:            array<vec3<f32>, MAX_JOINTS_PER_ART>;
    var v_ang:            array<vec3<f32>, MAX_JOINTS_PER_ART>;
    var a_lin:            array<vec3<f32>, MAX_JOINTS_PER_ART>;
    var a_ang:            array<vec3<f32>, MAX_JOINTS_PER_ART>;
    var f_lin:            array<vec3<f32>, MAX_JOINTS_PER_ART>;
    var f_ang:            array<vec3<f32>, MAX_JOINTS_PER_ART>;
    var dof_local_offset: array<u32, MAX_JOINTS_PER_ART>;
    var dof_local_width:  array<u32, MAX_JOINTS_PER_ART>;

    let dof_base = dof_offsets[art];
    let qd_base = joint_dof_offset[j_begin];
    let origin = body_q[u32(joint_child[j_begin])].position.xyz;

    // Pass 1 — forward sweep.
    for (var k = 0u; k < n; k = k + 1u) {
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
        parent_local[k] = pl;

        let dw = response_width(jt);
        let gbase = joint_dof_offset[j];
        let lbase = gbase - qd_base;
        dof_local_offset[k] = lbase;
        dof_local_width[k]  = dw;

        let frame = response_frame(j, 0u);
        frames[k] = frame;

        var vp_l = vec3<f32>(0.0);
        var vp_a = vec3<f32>(0.0);
        var ap_l = vec3<f32>(0.0);
        var ap_a = vec3<f32>(0.0);
        if (pl >= 0) {
            vp_l = v_lin[u32(pl)];
            vp_a = v_ang[u32(pl)];
            ap_l = a_lin[u32(pl)];
            ap_a = a_ang[u32(pl)];
        } else {
            let world_idx = max(body_world[child], 0);
            let g = gravity[u32(world_idx)].xyz;
            ap_l = -g;
        }

        var v_j_l = vec3<f32>(0.0);
        var v_j_a = vec3<f32>(0.0);
        var a_j_l = vec3<f32>(0.0);
        var a_j_a = vec3<f32>(0.0);
        for (var d = 0u; d < dw; d = d + 1u) {
            let col = rnea_column(j, d, frame, origin);
            let qd_d = joint_qd[gbase + d];
            let qdd_d = qdd_in[dof_base + lbase + d];
            v_j_l = v_j_l + col.linear * qd_d;
            v_j_a = v_j_a + col.angular * qd_d;
            a_j_l = a_j_l + col.linear * qdd_d;
            a_j_a = a_j_a + col.angular * qdd_d;
        }

        var vi_l = vp_l + v_j_l;
        var vi_a = vp_a + v_j_a;
        let cor = spatial_cross(vi_l, vi_a, v_j_l, v_j_a);
        var ai_l = ap_l + a_j_l + cor.lin;
        var ai_a = ap_a + a_j_a + cor.ang;

        if (jt >= 4u && jt <= 6u) {
            let translation = quat_rotate(
                frame.rotation,
                vec3<f32>(joint_qd[gbase], joint_qd[gbase + 1u], joint_qd[gbase + 2u]),
            );
            ai_l = ai_l - cross(v_j_a, translation);
        }

        let cw = body_q[child];
        let com_world = (cw.position.xyz - origin) + quat_rotate(cw.rotation, body_com[child].xyz);
        let flags = body_flags[child];
        if ((flags & BODY_FLAG_IMMOVABLE) != 0u) {
            let world_idx = max(body_world[child], 0);
            let g = gravity[u32(world_idx)].xyz;
            vi_l = vec3<f32>(0.0);
            vi_a = vec3<f32>(0.0);
            ai_l = -g;
            ai_a = vec3<f32>(0.0);
            if ((flags & BODY_FLAG_FIXED) == 0u) {
                let vel = body_qd[child];
                vi_a = vel.angular.xyz;
                vi_l = vel.linear.xyz - cross(vi_a, com_world);
                ai_l = ai_l - cross(vi_a, vel.linear.xyz);
            }
        }
        v_lin[k] = vi_l;
        v_ang[k] = vi_a;
        a_lin[k] = ai_l;
        a_ang[k] = ai_a;

        let mass = body_mass[child];
        let i_local = mat3_from_cols(body_inertia[child]);
        let i_world = rotate_inertia(cw.rotation, i_local);
        let i_a_sv = spatial_inertia_mul(mass, com_world, i_world, ai_l, ai_a);
        let i_v_sv = spatial_inertia_mul(mass, com_world, i_world, vi_l, vi_a);
        let bias = spatial_cross_dual(vi_l, vi_a, i_v_sv.lin, i_v_sv.ang);
        f_lin[k] = i_a_sv.lin + bias.lin;
        f_ang[k] = i_a_sv.ang + bias.ang;
    }

    // Pass 2 — backward sweep. τ_k[d] = S_k[d]ᵀ · f_k; propagate f to parent.
    for (var ki = 0u; ki < n; ki = ki + 1u) {
        let k = n - 1u - ki;
        let j = j_begin + k;
        let dw = dof_local_width[k];
        let lbase = dof_local_offset[k];
        let gbase = joint_dof_offset[j];
        for (var d = 0u; d < dw; d = d + 1u) {
            let col = rnea_column(j, d, frames[k], origin);
            let active_d = dot(col.linear, col.linear) + dot(col.angular, col.angular) > 0.0;
            let arm = select(0.0, joint_armature[gbase + d] * qdd_in[dof_base + lbase + d], active_d);
            let tau_d = dot(col.linear, f_lin[k]) + dot(col.angular, f_ang[k]) + arm;
            tau_out[dof_base + lbase + d] = tau_d;
        }
        let pl = parent_local[k];
        if (pl >= 0) {
            let p = u32(pl);
            f_lin[p] = f_lin[p] + f_lin[k];
            f_ang[p] = f_ang[p] + f_ang[k];
        }
    }
}
