// Masked per-world GPU reset + forward kinematics for parallel RL environments.
//
// Pass 1 (`reset_bodies`):
//   Resets body_q, body_qd, and body_f for every body belonging to a world
//   with `reset_mask[w] != 0`. Bodies in unmasked worlds are untouched.
//
// Pass 2 (`reset_articulations`):
//   For every articulation whose world has `reset_mask[w] != 0`, copies
//   `reset_joint_q` / `reset_joint_qd` into `joint_q` / `joint_qd` and runs
//   forward kinematics to update `body_q` in place.

struct Transform {
    position: vec4<f32>,
    rotation: vec4<f32>,
};

struct SpatialVecGpu {
    linear:  vec4<f32>,
    angular: vec4<f32>,
};

struct Uniforms {
    body_count:         u32,
    articulation_count: u32,
    world_count:        u32,
    _pad0:              u32,
};

const JOINT_PRISMATIC: u32 = 0u;
const JOINT_REVOLUTE:  u32 = 1u;
const JOINT_BALL:      u32 = 2u;
const JOINT_FIXED:     u32 = 3u;
const JOINT_FREE:      u32 = 4u;
const JOINT_DISTANCE:  u32 = 5u;
const JOINT_D6:        u32 = 6u;
const JOINT_CABLE:     u32 = 7u;

const BODY_FLAG_IMMOVABLE: u32 = 3u;

// Group 0 — Model topology (read-only)
@group(0) @binding(0)  var<storage, read> joint_type:         array<u32>;
@group(0) @binding(1)  var<storage, read> joint_parent:       array<i32>;
@group(0) @binding(2)  var<storage, read> joint_child:        array<i32>;
@group(0) @binding(3)  var<storage, read> joint_x_p:          array<Transform>;
@group(0) @binding(4)  var<storage, read> joint_x_c:          array<Transform>;
@group(0) @binding(5)  var<storage, read> joint_axis:         array<vec4<f32>>;
@group(0) @binding(6)  var<storage, read> joint_coord_offset: array<u32>;
@group(0) @binding(7)  var<storage, read> joint_dof_offset:   array<u32>;
@group(0) @binding(8)  var<storage, read> joint_reversed:     array<u32>;
@group(0) @binding(9)  var<storage, read> body_world:         array<i32>;
@group(0) @binding(10) var<storage, read> body_flags:         array<u32>;
@group(0) @binding(11) var<storage, read> art_offsets:        array<u32>;

// Group 1 — Mutable state (read-write)
@group(1) @binding(0) var<storage, read_write> body_q:   array<Transform>;
@group(1) @binding(1) var<storage, read_write> body_qd:  array<SpatialVecGpu>;
@group(1) @binding(2) var<storage, read_write> body_f:   array<SpatialVecGpu>;
@group(1) @binding(3) var<storage, read_write> joint_q:  array<f32>;
@group(1) @binding(4) var<storage, read_write> joint_qd: array<f32>;

// Group 2 — Reset mask + template/target state (read-only) + Uniforms
@group(2) @binding(0) var<storage, read> reset_mask:     array<u32>;
@group(2) @binding(1) var<storage, read> reset_body_q:   array<Transform>;
@group(2) @binding(2) var<storage, read> reset_joint_q:  array<f32>;
@group(2) @binding(3) var<storage, read> reset_joint_qd: array<f32>;
@group(2) @binding(4) var<uniform>       uniforms:       Uniforms;

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    );
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.x, -q.y, -q.z, q.w);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    let s = q.w;
    return 2.0 * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0 * s * cross(u, v);
}

fn quat_from_axis_angle(axis: vec3<f32>, angle: f32) -> vec4<f32> {
    let half = 0.5 * angle;
    return vec4<f32>(axis * sin(half), cos(half));
}

fn xform_compose(a: Transform, b: Transform) -> Transform {
    var out: Transform;
    out.position = vec4<f32>(a.position.xyz + quat_rotate(a.rotation, b.position.xyz), 0.0);
    out.rotation = normalize(quat_mul(a.rotation, b.rotation));
    return out;
}

fn xform_inverse(t: Transform) -> Transform {
    let inv_r = quat_conj(t.rotation);
    var out: Transform;
    out.rotation = inv_r;
    out.position = vec4<f32>(-quat_rotate(inv_r, t.position.xyz), 0.0);
    return out;
}

fn world_is_masked(w: i32) -> bool {
    if (w < 0) { return false; }
    let wu = u32(w);
    if (wu >= uniforms.world_count) { return false; }
    return reset_mask[wu] != 0u;
}

@compute @workgroup_size(64)
fn reset_bodies(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= uniforms.body_count) { return; }
    if (!world_is_masked(body_world[b])) { return; }

    body_q[b] = reset_body_q[b];
    body_qd[b] = SpatialVecGpu(vec4<f32>(0.0), vec4<f32>(0.0));
    body_f[b] = SpatialVecGpu(vec4<f32>(0.0), vec4<f32>(0.0));
}

@compute @workgroup_size(64)
fn reset_articulations(@builtin(global_invocation_id) gid: vec3<u32>) {
    let art = gid.x;
    if (art >= uniforms.articulation_count) { return; }

    let j_begin = art_offsets[art];
    let j_end = art_offsets[art + 1u];
    if (j_begin >= j_end) { return; }

    let first_child = u32(joint_child[j_begin]);
    if (!world_is_masked(body_world[first_child])) { return; }

    // Copy reset coordinates and velocities for every joint in this articulation.
    let c_begin = joint_coord_offset[j_begin];
    let c_end = joint_coord_offset[j_end];
    for (var c = c_begin; c < c_end; c = c + 1u) {
        joint_q[c] = reset_joint_q[c];
    }
    let d_begin = joint_dof_offset[j_begin];
    let d_end = joint_dof_offset[j_end];
    for (var d = d_begin; d < d_end; d = d + 1u) {
        joint_qd[d] = reset_joint_qd[d];
    }

    // Forward kinematics matching `molla_sim::eval_fk`.
    for (var j = j_begin; j < j_end; j = j + 1u) {
        let child = u32(joint_child[j]);
        if ((body_flags[child] & BODY_FLAG_IMMOVABLE) != 0u) {
            continue;
        }
        let parent = joint_parent[j];
        var parent_world = Transform(vec4<f32>(0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        if (parent >= 0) {
            parent_world = body_q[u32(parent)];
        }

        let jt = joint_type[j];
        let cs = joint_coord_offset[j];
        let axis = joint_axis[j].xyz;
        var local = Transform(vec4<f32>(0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        if (jt == JOINT_REVOLUTE) {
            local.rotation = quat_from_axis_angle(axis, joint_q[cs]);
        } else if (jt == JOINT_PRISMATIC) {
            local.position = vec4<f32>(axis * joint_q[cs], 0.0);
        } else if (jt == JOINT_BALL) {
            local.rotation = normalize(vec4<f32>(
                joint_q[cs],
                joint_q[cs + 1u],
                joint_q[cs + 2u],
                joint_q[cs + 3u],
            ));
        } else if (jt == JOINT_FREE || jt == JOINT_DISTANCE || jt == JOINT_D6) {
            local.position = vec4<f32>(joint_q[cs], joint_q[cs + 1u], joint_q[cs + 2u], 0.0);
            local.rotation = normalize(vec4<f32>(
                joint_q[cs + 3u],
                joint_q[cs + 4u],
                joint_q[cs + 5u],
                joint_q[cs + 6u],
            ));
        } else if (jt == JOINT_CABLE) {
            local.position = vec4<f32>(0.0, 0.0, joint_q[cs], 0.0);
            local.rotation = quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), joint_q[cs + 1u]);
        }

        if (joint_reversed[j] != 0u) {
            local = xform_inverse(local);
        }

        let world = xform_compose(
            xform_compose(xform_compose(parent_world, joint_x_p[j]), local),
            xform_inverse(joint_x_c[j]),
        );
        body_q[child] = world;
    }
}
