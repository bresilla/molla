// Wide-articulation Featherstone ABA compute shader for 33..=64-joint chains.
//
// Stores all per-joint working arrays in a flat 1D storage buffer
// (`wide_scratch`, 192 f32s per joint) so SPIR-V backends never have to
// scalarize multi-kilobyte thread-local arrays, keeping pipeline compilation
// fast (<1s) and thread-stack usage small while supporting full 64-joint trees.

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
    dt:                      f32,
    joint_count:             u32,
    articulation_count:      u32,
    rigorous_distance:       u32,
    drift_only:              u32,
    stable_motor_feedback:   u32,
    external_scalar_bounds:  u32,
    compensated_coordinates: u32,
    control_body_wrenches:   u32,
    paired_rates:            u32,
};

struct Compliance {
    enabled: u32,
    padding: u32,
    lower: f32,
    upper: f32,
    natural_frequency: f32,
    damping_ratio: f32,
};

struct JointLimitReference {
    bounds: vec4<f32>,
    full: vec4<f32>,
    full_low: vec4<f32>,
    half: vec4<f32>,
    half_low: vec4<f32>,
};

struct JointFrameReference {
    parent_position: vec4<f32>,
    parent_rotation: vec4<f32>,
    child_position: vec4<f32>,
    child_rotation: vec4<f32>,
    axis: vec4<f32>,
};

struct SpatialVecGpu {
    linear:  vec4<f32>,
    angular: vec4<f32>,
};

const JOINT_PRISMATIC: u32 = 0u;
const JOINT_REVOLUTE:  u32 = 1u;
const JOINT_BALL:      u32 = 2u;
const JOINT_FIXED:     u32 = 3u;
const JOINT_FREE:      u32 = 4u;
const JOINT_DISTANCE:  u32 = 5u;
const JOINT_D6:        u32 = 6u;
const JOINT_CABLE:     u32 = 7u;

const TARGET_NONE: u32 = 0u;
const TARGET_POS:  u32 = 1u;
const TARGET_VEL:  u32 = 2u;
const TARGET_PV:   u32 = 3u;
const TARGET_EFF:  u32 = 4u;

const MAX_WIDE_JOINTS: u32 = 128u;
const SCRATCH_STRIDE: u32 = 192u;
const OFF_IA:    u32 = 0u;   // 36 floats
const OFF_DINV6: u32 = 36u;  // 36 floats
const OFF_SLIN:  u32 = 72u;  // 18 floats (6 * 3)
const OFF_SANG:  u32 = 90u;  // 18 floats (6 * 3)
const OFF_ULIN:  u32 = 108u; // 18 floats (6 * 3)
const OFF_UANG:  u32 = 126u; // 18 floats (6 * 3)
const OFF_VLIN:  u32 = 144u; // 3 floats
const OFF_VANG:  u32 = 147u; // 3 floats
const OFF_CLIN:  u32 = 150u; // 3 floats
const OFF_CANG:  u32 = 153u; // 3 floats
const OFF_PLIN:  u32 = 156u; // 3 floats
const OFF_PANG:  u32 = 159u; // 3 floats
const OFF_ALIN:  u32 = 162u; // 3 floats
const OFF_AANG:  u32 = 165u; // 3 floats
const OFF_DINV:  u32 = 168u; // 6 floats
const OFF_UTAU:  u32 = 174u; // 6 floats
const OFF_QDD:   u32 = 180u; // 6 floats
const OFF_META:  u32 = 186u; // [0]=active_mask, [1]=n_dof, [2]=parent_j_plus1

override local_position_rounding: bool = false;
override use_workgroup_scratch: bool = false;

@group(0) @binding(0)  var<storage, read> joint_type:             array<u32>;
@group(0) @binding(1)  var<storage, read> joint_parent:           array<i32>;
@group(0) @binding(2)  var<storage, read> joint_child:            array<i32>;
@group(0) @binding(3)  var<storage, read> joint_x_p:              array<Transform>;
@group(0) @binding(4)  var<storage, read> joint_x_c:              array<Transform>;
@group(0) @binding(5)  var<storage, read> joint_axis:             array<vec4<f32>>;
@group(0) @binding(6)  var<storage, read> joint_coord_offset:     array<u32>;
@group(0) @binding(7)  var<storage, read> joint_dof_offset:       array<u32>;
@group(0) @binding(8)  var<storage, read> joint_limit_lower:      array<f32>;
@group(0) @binding(9)  var<storage, read> joint_limit_upper:      array<f32>;
@group(0) @binding(10) var<storage, read> joint_friction:         array<f32>;
@group(0) @binding(11) var<storage, read> joint_effort_limit:     array<f32>;
@group(0) @binding(12) var<storage, read> joint_velocity_limit:   array<f32>;
@group(0) @binding(13) var<storage, read> joint_compliance:       array<Compliance>;
@group(0) @binding(14) var<storage, read> joint_reversed:         array<u32>;
@group(0) @binding(15) var<storage, read> joint_enabled:          array<u32>;
@group(0) @binding(16) var<storage, read> joint_limit_references: array<JointLimitReference>;
@group(0) @binding(17) var<storage, read> joint_frame_references: array<JointFrameReference>;

@group(1) @binding(0)  var<storage, read>       body_mass:             array<f32>;
@group(1) @binding(1)  var<storage, read>       body_inertia:          array<Mat3Cols>;
@group(1) @binding(2)  var<storage, read>       body_com:              array<vec4<f32>>;
@group(1) @binding(3)  var<storage, read>       body_world:            array<i32>;
@group(1) @binding(4)  var<storage, read>       gravity:               array<vec4<f32>>;
@group(1) @binding(5)  var<storage, read_write> body_q:                array<Transform>;
@group(1) @binding(6)  var<storage, read_write> joint_q:               array<f32>;
@group(1) @binding(7)  var<storage, read_write> joint_qd:              array<f32>;
@group(1) @binding(8)  var<storage, read>       body_f:                array<SpatialVecGpu>;
@group(1) @binding(9)  var<storage, read_write> body_qd:               array<SpatialVecGpu>;
@group(1) @binding(10) var<storage, read>       body_flags:            array<u32>;
@group(1) @binding(11) var<storage, read>       boundary_acceleration: array<SpatialVecGpu>;
@group(1) @binding(12) var<storage, read>       body_inverse_inertia:  array<Mat3Cols>;

@group(2) @binding(0) var<storage, read> joint_force:           array<f32>;
@group(2) @binding(1) var<storage, read> joint_target_mode:     array<u32>;
@group(2) @binding(2) var<storage, read> joint_target_pos:      array<f32>;
@group(2) @binding(3) var<storage, read> joint_target_vel:      array<f32>;
@group(2) @binding(4) var<storage, read> joint_target_kp:       array<f32>;
@group(2) @binding(5) var<storage, read> joint_target_kd:       array<f32>;
@group(2) @binding(6) var<storage, read> joint_motor_max_force: array<f32>;
@group(2) @binding(7) var<storage, read> control_body_forces:   array<SpatialVecGpu>;
@group(2) @binding(8) var<storage, read> joint_motor_model:     array<u32>;
@group(2) @binding(9) var<storage, read> joint_brake:           array<f32>;

@group(3) @binding(0) var<storage, read>       art_offsets:          array<u32>;
@group(3) @binding(1) var<storage, read_write> stop_status:          atomic<u32>;
@group(3) @binding(2) var<storage, read>       active_articulations: array<u32>;
@group(3) @binding(3) var<storage, read_write> velocity_delta:       array<f32>;
@group(3) @binding(4) var<storage, read_write> coordinate_error:     array<atomic<u32>>;
@group(3) @binding(5) var<storage, read_write> position_error:       array<atomic<u32>>;
@group(3) @binding(6) var<storage, read_write> paired_rates:         array<vec2<f32>>;
@group(3) @binding(7) var<storage, read_write> paired_rate_delta:    array<vec2<f32>>;
@group(3) @binding(8) var<storage, read_write> body_velocity_low:    array<SpatialVecGpu>;
@group(3) @binding(9) var<storage, read_write> wide_scratch:         array<f32>;

@group(4) @binding(0) var<uniform> uniforms: Uniforms;

@group(5) @binding(0) var<storage, read> joint_cable_k_lin:   array<f32>;
@group(5) @binding(1) var<storage, read> joint_cable_k_bend:  array<f32>;
@group(5) @binding(2) var<storage, read> joint_cable_c_lin:   array<f32>;
@group(5) @binding(3) var<storage, read> joint_cable_c_bend:  array<f32>;
@group(5) @binding(4) var<storage, read> joint_muscle_torque: array<f32>;
@group(5) @binding(5) var<storage, read> joint_armature:      array<f32>;

// ─── Scratch helpers ─────────────────────────────────────────────

const WG_MAX_JOINTS: u32 = 32u;
var<workgroup> wg_s: array<f32, 6784>;
var<workgroup> wg_fac: array<f32, 36>;
var<workgroup> wg_sol: array<f32, 6>;
var<private> wg_j_begin: u32 = 0u;

fn sc_base(j: u32) -> u32 {
    if (use_workgroup_scratch) {
        return (j - wg_j_begin) * SCRATCH_STRIDE;
    }
    return j * SCRATCH_STRIDE;
}
fn sc_get(idx: u32) -> f32 {
    if (use_workgroup_scratch) { return wg_s[idx]; }
    return wide_scratch[idx];
}
fn sc_set(idx: u32, val: f32) {
    if (use_workgroup_scratch) { wg_s[idx] = val; } else { wide_scratch[idx] = val; }
}

fn load_v3(base: u32, off: u32) -> vec3<f32> {
    let idx = base + off;
    if (use_workgroup_scratch) {
        return vec3<f32>(wg_s[idx], wg_s[idx + 1u], wg_s[idx + 2u]);
    }
    return vec3<f32>(wide_scratch[idx], wide_scratch[idx + 1u], wide_scratch[idx + 2u]);
}
fn store_v3(base: u32, off: u32, v: vec3<f32>) {
    let idx = base + off;
    if (use_workgroup_scratch) {
        wg_s[idx]      = v.x;
        wg_s[idx + 1u] = v.y;
        wg_s[idx + 2u] = v.z;
    } else {
        wide_scratch[idx]      = v.x;
        wide_scratch[idx + 1u] = v.y;
        wide_scratch[idx + 2u] = v.z;
    }
}
fn load_col(base: u32, off: u32, d: u32) -> vec3<f32> {
    return load_v3(base, off + d * 3u);
}
fn store_col(base: u32, off: u32, d: u32, v: vec3<f32>) {
    store_v3(base, off + d * 3u, v);
}
fn load_u32(base: u32, slot: u32) -> u32 {
    return bitcast<u32>(sc_get(base + OFF_META + slot));
}
fn store_u32(base: u32, slot: u32, val: u32) {
    sc_set(base + OFF_META + slot, bitcast<f32>(val));
}

// Register-resident symmetric 6x6 spatial inertia: [a, b; transpose(b), c]
struct SMat6 {
    a: mat3x3<f32>,
    b: mat3x3<f32>,
    c: mat3x3<f32>,
};

struct SpatialPair {
    lin: vec3<f32>,
    ang: vec3<f32>,
};

fn store_smat6(base: u32, m: SMat6) {
    store_v3(base, OFF_IA + 0u,  m.a[0]);
    store_v3(base, OFF_IA + 3u,  m.a[1]);
    store_v3(base, OFF_IA + 6u,  m.a[2]);
    store_v3(base, OFF_IA + 9u,  m.b[0]);
    store_v3(base, OFF_IA + 12u, m.b[1]);
    store_v3(base, OFF_IA + 15u, m.b[2]);
    store_v3(base, OFF_IA + 18u, m.c[0]);
    store_v3(base, OFF_IA + 21u, m.c[1]);
    store_v3(base, OFF_IA + 24u, m.c[2]);
}

fn load_smat6(base: u32) -> SMat6 {
    return SMat6(
        mat3x3<f32>(load_v3(base, OFF_IA + 0u),  load_v3(base, OFF_IA + 3u),  load_v3(base, OFF_IA + 6u)),
        mat3x3<f32>(load_v3(base, OFF_IA + 9u),  load_v3(base, OFF_IA + 12u), load_v3(base, OFF_IA + 15u)),
        mat3x3<f32>(load_v3(base, OFF_IA + 18u), load_v3(base, OFF_IA + 21u), load_v3(base, OFF_IA + 24u)),
    );
}

fn add_smat6(base: u32, m: SMat6) {
    store_v3(base, OFF_IA + 0u,  load_v3(base, OFF_IA + 0u)  + m.a[0]);
    store_v3(base, OFF_IA + 3u,  load_v3(base, OFF_IA + 3u)  + m.a[1]);
    store_v3(base, OFF_IA + 6u,  load_v3(base, OFF_IA + 6u)  + m.a[2]);
    store_v3(base, OFF_IA + 9u,  load_v3(base, OFF_IA + 9u)  + m.b[0]);
    store_v3(base, OFF_IA + 12u, load_v3(base, OFF_IA + 12u) + m.b[1]);
    store_v3(base, OFF_IA + 15u, load_v3(base, OFF_IA + 15u) + m.b[2]);
    store_v3(base, OFF_IA + 18u, load_v3(base, OFF_IA + 18u) + m.c[0]);
    store_v3(base, OFF_IA + 21u, load_v3(base, OFF_IA + 21u) + m.c[1]);
    store_v3(base, OFF_IA + 24u, load_v3(base, OFF_IA + 24u) + m.c[2]);
}

// ─── Math & kinematic helpers ────────────────────────────────────

fn clamp_or_passthrough(x: f32, limit: f32) -> f32 {
    if (limit != limit) || (limit > 1e30) { return x; }
    return clamp(x, -limit, limit);
}

fn rate_cap(dof: u32, v: f32) -> f32 {
    let lim = joint_velocity_limit[dof];
    if (lim != lim) || (lim > 1e30) { return v; }
    return clamp(v, -lim, lim);
}

fn drive_torque(mode: u32, q: f32, qd: f32, kp: f32, kd: f32, pos_t: f32, vel_t: f32) -> f32 {
    if (mode == TARGET_POS) { return kp * (pos_t - q) - kd * qd; }
    if (mode == TARGET_VEL) { return kd * (vel_t - qd); }
    if (mode == TARGET_PV)  { return kp * (pos_t - q) + kd * (vel_t - qd); }
    if (mode == TARGET_EFF) { return pos_t; }
    return 0.0;
}

fn motion_axis_point(j: u32, axis: u32) -> bool {
    return (joint_enabled[j] & (1u << (axis + 1u))) != 0u;
}

fn d6_angular_lock_count(j: u32) -> u32 {
    return countOneBits((joint_enabled[j] >> 4u) & 7u);
}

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
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
fn quat_from_axis_angle(axis: vec3<f32>, angle: f32) -> vec4<f32> {
    let h = 0.5 * angle;
    let s = sin(h);
    return vec4<f32>(axis * s, cos(h));
}
fn transform_compose(a: Transform, b: Transform) -> Transform {
    var r: Transform;
    r.rotation = normalize(quat_mul(a.rotation, b.rotation));
    r.position = vec4<f32>(a.position.xyz + quat_rotate(a.rotation, b.position.xyz), 0.0);
    return r;
}
fn transform_inverse(t: Transform) -> Transform {
    var r: Transform;
    r.rotation = quat_conj(t.rotation);
    r.position = vec4<f32>(-quat_rotate(r.rotation, t.position.xyz), 0.0);
    return r;
}
fn mat3_from_cols(m: Mat3Cols) -> mat3x3<f32> {
    return mat3x3<f32>(m.col0.xyz, m.col1.xyz, m.col2.xyz);
}
fn rotate_inertia(q: vec4<f32>, i_local: mat3x3<f32>) -> mat3x3<f32> {
    let r = mat3x3<f32>(
        quat_rotate(q, vec3<f32>(1.0, 0.0, 0.0)),
        quat_rotate(q, vec3<f32>(0.0, 1.0, 0.0)),
        quat_rotate(q, vec3<f32>(0.0, 0.0, 1.0)),
    );
    return r * i_local * transpose(r);
}

fn quat_to_euler_xyz(q: vec4<f32>) -> vec3<f32> {
    let xx = q.x * q.x; let yy = q.y * q.y; let zz = q.z * q.z; let ww = q.w * q.w;
    let xy = q.x * q.y; let xz = q.x * q.z; let yz = q.y * q.z;
    let wx = q.w * q.x; let wy = q.w * q.y; let wz = q.w * q.z;
    let m00 = ww + xx - yy - zz;
    let m01 = 2.0 * (xy - wz);
    let m02 = 2.0 * (xz + wy);
    let m12 = 2.0 * (yz - wx);
    let m22 = ww - xx - yy + zz;
    let cy = length(vec2<f32>(m00, m01));
    let ey = atan2(m02, cy);
    var ex = 0.0;
    var ez = 0.0;
    if (cy > 1.9073486328125e-6) {
        ex = atan2(-m12, m22);
        ez = atan2(-m01, m00);
    } else {
        ex = atan2(2.0 * (yz + wx), ww - xx + yy - zz);
        ez = 0.0;
    }
    return vec3<f32>(ex, ey, ez);
}

fn quat_from_euler_xyz(e: vec3<f32>) -> vec4<f32> {
    let rx = quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), e.x);
    let ry = quat_from_axis_angle(vec3<f32>(0.0, 1.0, 0.0), e.y);
    let rz = quat_from_axis_angle(vec3<f32>(0.0, 0.0, 1.0), e.z);
    return normalize(quat_mul(quat_mul(rx, ry), rz));
}

fn motor_coordinate(joint: u32, axis: u32) -> f32 {
    let kind = joint_type[joint];
    let coord = joint_coord_offset[joint];
    if (kind == JOINT_PRISMATIC || kind == JOINT_REVOLUTE || kind == JOINT_CABLE) {
        return joint_q[coord + axis];
    }
    var offset = coord;
    var angular_axis = axis;
    if (kind == JOINT_FREE || kind == JOINT_DISTANCE || kind == JOINT_D6) {
        if (axis < 3u) { return joint_q[coord + axis]; }
        offset += 3u;
        angular_axis -= 3u;
    } else if (kind != JOINT_BALL) {
        return 0.0;
    }
    let rot = vec4<f32>(joint_q[offset], joint_q[offset + 1u], joint_q[offset + 2u], joint_q[offset + 3u]);
    return quat_to_euler_xyz(rot)[angular_axis];
}

fn joint_local_transform(jt: u32, q_start: u32, axis: vec3<f32>) -> Transform {
    var t: Transform;
    t.position = vec4<f32>(0.0);
    t.rotation = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (jt == JOINT_REVOLUTE) {
        t.rotation = quat_from_axis_angle(axis, joint_q[q_start]);
    } else if (jt == JOINT_PRISMATIC) {
        t.position = vec4<f32>(axis * joint_q[q_start], 0.0);
    } else if (jt == JOINT_BALL) {
        t.rotation = normalize(vec4<f32>(joint_q[q_start], joint_q[q_start + 1u], joint_q[q_start + 2u], joint_q[q_start + 3u]));
    } else if (jt == JOINT_FREE || jt == JOINT_DISTANCE || jt == JOINT_D6) {
        t.position = vec4<f32>(joint_q[q_start], joint_q[q_start + 1u], joint_q[q_start + 2u], 0.0);
        t.rotation = normalize(vec4<f32>(joint_q[q_start + 3u], joint_q[q_start + 4u], joint_q[q_start + 5u], joint_q[q_start + 6u]));
    } else if (jt == JOINT_CABLE) {
        t.position = vec4<f32>(0.0, 0.0, joint_q[q_start], 0.0);
        t.rotation = quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), joint_q[q_start + 1u]);
    }
    return t;
}

fn tree_local_transform(j: u32) -> Transform {
    let authored = joint_local_transform(joint_type[j], joint_coord_offset[j], joint_axis[j].xyz);
    if (joint_reversed[j] != 0u) { return transform_inverse(authored); }
    return authored;
}

fn motion_frame(j: u32, parent_anchor: Transform, child_anchor: Transform) -> Transform {
    var frame = parent_anchor;
    if (joint_reversed[j] != 0u) { frame = child_anchor; }
    let kind = joint_type[j];
    if (kind == JOINT_FREE || kind == JOINT_DISTANCE || kind == JOINT_D6) {
        frame.position = child_anchor.position;
        if (joint_reversed[j] != 0u) { frame.position = parent_anchor.position; }
    }
    return frame;
}

fn spatial_cross_lin(va: vec3<f32>, wa: vec3<f32>, vb: vec3<f32>, wb: vec3<f32>) -> vec3<f32> {
    return cross(wa, vb) + cross(va, wb);
}
fn spatial_cross_ang(wa: vec3<f32>, wb: vec3<f32>) -> vec3<f32> {
    return cross(wa, wb);
}
fn spatial_cross_dual_lin(wa: vec3<f32>, vb: vec3<f32>) -> vec3<f32> {
    return cross(wa, vb);
}
fn spatial_cross_dual_ang(va: vec3<f32>, wa: vec3<f32>, vb: vec3<f32>, wb: vec3<f32>) -> vec3<f32> {
    return cross(wa, wb) + cross(va, vb);
}

fn smat6_mul_sv(m: SMat6, v_lin: vec3<f32>, v_ang: vec3<f32>) -> SpatialPair {
    return SpatialPair(
        m.a * v_lin + m.b * v_ang,
        transpose(m.b) * v_lin + m.c * v_ang,
    );
}

fn smat6_sub_outer(m: SMat6, ul: vec3<f32>, ua: vec3<f32>, vl: vec3<f32>, va: vec3<f32>) -> SMat6 {
    return SMat6(
        m.a - mat3x3<f32>(ul * vl.x, ul * vl.y, ul * vl.z),
        m.b - mat3x3<f32>(ul * va.x, ul * va.y, ul * va.z),
        m.c - mat3x3<f32>(ua * va.x, ua * va.y, ua * va.z),
    );
}

fn smat6_from_body(mass: f32, com: vec3<f32>, i_world: mat3x3<f32>) -> SMat6 {
    let a = mat3x3<f32>(
        vec3<f32>(mass, 0.0, 0.0),
        vec3<f32>(0.0, mass, 0.0),
        vec3<f32>(0.0, 0.0, mass),
    );
    let mc = mass * com;
    let b = mat3x3<f32>(
        vec3<f32>(0.0, -mc.z, mc.y),
        vec3<f32>(mc.z, 0.0, -mc.x),
        vec3<f32>(-mc.y, mc.x, 0.0),
    );
    let c2 = dot(com, com);
    let c = i_world + mass * mat3x3<f32>(
        vec3<f32>(c2 - com.x * com.x, -com.x * com.y, -com.x * com.z),
        vec3<f32>(-com.y * com.x, c2 - com.y * com.y, -com.y * com.z),
        vec3<f32>(-com.z * com.x, -com.z * com.y, c2 - com.z * com.z),
    );
    return SMat6(a, b, c);
}

fn advance_kinematic(child: u32) {
    let pose = body_q[child];
    let velocity = body_qd[child];
    let acceleration = boundary_acceleration[child];
    let dt = uniforms.dt;
    let angle = (velocity.angular.xyz + acceleration.angular.xyz * (0.5 * dt)) * dt;
    let magnitude = length(angle);
    var rotation = pose.rotation;
    if (magnitude > 0.0) {
        rotation = normalize(quat_mul(quat_from_axis_angle(angle / magnitude, magnitude), rotation));
    }
    let displacement = (velocity.linear.xyz + acceleration.linear.xyz * (0.5 * dt)) * dt;
    let local_com = body_com[child].xyz;
    body_q[child].position = vec4<f32>(
        pose.position.xyz + quat_rotate(pose.rotation, local_com) + displacement - quat_rotate(rotation, local_com),
        0.0
    );
    body_q[child].rotation = rotation;
    body_qd[child] = SpatialVecGpu(
        vec4<f32>(velocity.linear.xyz + acceleration.linear.xyz * dt, 0.0),
        vec4<f32>(velocity.angular.xyz + acceleration.angular.xyz * dt, 0.0),
    );
}

const MAX_WIDE_FEEDBACK: u32 = 16u;
const MAX_WIDE_PROBES:   u32 = 140u;
const ART_FB_STRIDE:     u32 = 640u;
const FB_OFF_MAT:        u32 = 0u;   // 16 * 16 = 256 floats
const FB_OFF_RHS:        u32 = 256u; // 16 floats
const FB_OFF_LIM:        u32 = 272u; // 16 floats
const FB_OFF_TRQ:        u32 = 288u; // 16 floats
const FB_OFF_PROBES:     u32 = 304u; // 140 u32s packed as (k << 3) | d
const FB_OFF_CHAIN:      u32 = 444u; // 64 u32s for ancestor chain walk
const OFF_RESP_FORCE:    u32 = 0u;   // inside OFF_IA[0..6]
const OFF_RESP_OUT:      u32 = 6u;   // inside OFF_IA[6..12]
const OFF_RESP_CORR:     u32 = 12u;  // inside OFF_IA[12..18]

// Exact diagonal effective inverse inertia M^{-1}[(cur_k, cur_d), (cur_k, cur_d)]
// computed by walking only the ancestor chain of `cur_k` (O(depth) instead of O(n)).
fn wide_unit_diag_response(fb_chain: u32, j_begin: u32, cur_k: u32, cur_d: u32) -> f32 {
    var depth = 0u;
    var cur_j = j_begin + cur_k;
    var pl = vec3<f32>(0.0);
    var pa = vec3<f32>(0.0);
    loop {
        let base = sc_base(cur_j);
        if ((body_flags[u32(joint_child[cur_j])] & 3u) != 0u) {
            break;
        }
        sc_set(fb_chain + depth, bitcast<f32>(cur_j));
        depth = depth + 1u;
        let active_mask = load_u32(base, 0u);
        let n_dof = load_u32(base, 1u);
        let parent_j_plus1 = load_u32(base, 2u);
        let is_leaf = depth == 1u;
        for (var d = 0u; d < n_dof; d = d + 1u) {
            if ((active_mask & (1u << d)) != 0u) {
                let f_d = select(0.0, 1.0, is_leaf && d == cur_d);
                sc_set(base + OFF_UTAU + d, f_d
                    - dot(load_col(base, OFF_SLIN, d), pl)
                    - dot(load_col(base, OFF_SANG, d), pa));
            } else {
                sc_set(base + OFF_UTAU + d, 0.0);
            }
        }
        var prop_l = pl;
        var prop_a = pa;
        for (var d = 0u; d < n_dof; d = d + 1u) {
            if ((active_mask & (1u << d)) == 0u) { continue; }
            var sc = 0.0;
            for (var c = 0u; c < n_dof; c = c + 1u) {
                sc += sc_get(base + OFF_DINV6 + d * 6u + c) * sc_get(base + OFF_UTAU + c);
            }
            prop_l += load_col(base, OFF_ULIN, d) * sc;
            prop_a += load_col(base, OFF_UANG, d) * sc;
        }
        pl = prop_l;
        pa = prop_a;
        if (parent_j_plus1 == 0u || depth >= MAX_WIDE_JOINTS) { break; }
        cur_j = parent_j_plus1 - 1u;
    }
    var par_l = vec3<f32>(0.0);
    var par_a = vec3<f32>(0.0);
    var out_diag = 0.0;
    for (var s = 0u; s < depth; s = s + 1u) {
        let idx = depth - 1u - s;
        let j = bitcast<u32>(sc_get(fb_chain + idx));
        let base = sc_base(j);
        let active_mask = load_u32(base, 0u);
        let n_dof = load_u32(base, 1u);
        var al_k = par_l;
        var aa_k = par_a;
        for (var d = 0u; d < n_dof; d = d + 1u) {
            var res_d = 0.0;
            if ((active_mask & (1u << d)) != 0u) {
                for (var c = 0u; c < n_dof; c = c + 1u) {
                    if ((active_mask & (1u << c)) != 0u) {
                        let val = sc_get(base + OFF_UTAU + c)
                            - dot(load_col(base, OFF_ULIN, c), par_l)
                            - dot(load_col(base, OFF_UANG, c), par_a);
                        res_d += sc_get(base + OFF_DINV6 + d * 6u + c) * val;
                    }
                }
                al_k += load_col(base, OFF_SLIN, d) * res_d;
                aa_k += load_col(base, OFF_SANG, d) * res_d;
            }
            if (idx == 0u && d == cur_d) {
                out_diag = res_d;
            }
        }
        par_l = al_k;
        par_a = aa_k;
    }
    return out_diag;
}

fn wide_clear_resp_force(j_begin: u32, n: u32) {
    for (var k = 0u; k < n; k = k + 1u) {
        let base = sc_base(j_begin + k);
        for (var d = 0u; d < 6u; d = d + 1u) {
            sc_set(base + OFF_IA + OFF_RESP_FORCE + d, 0.0);
        }
    }
}

fn wide_mass_response(j_begin: u32, n: u32) {
    for (var k = 0u; k < n; k = k + 1u) {
        let base = sc_base(j_begin + k);
        store_v3(base, OFF_PLIN, vec3<f32>(0.0));
        store_v3(base, OFF_PANG, vec3<f32>(0.0));
    }
    for (var ki = 0u; ki < n; ki = ki + 1u) {
        let k = n - 1u - ki;
        let j = j_begin + k;
        let base = sc_base(j);
        if ((body_flags[u32(joint_child[j])] & 3u) != 0u) {
            continue;
        }
        let active_mask = load_u32(base, 0u);
        let n_dof = load_u32(base, 1u);
        let parent_j_plus1 = load_u32(base, 2u);
        let pl = load_v3(base, OFF_PLIN);
        let pa = load_v3(base, OFF_PANG);
        var prop_l = pl;
        var prop_a = pa;
        if (n_dof == 1u) {
            if ((active_mask & 1u) != 0u) {
                let u0 = sc_get(base + OFF_IA + OFF_RESP_FORCE)
                    - dot(load_col(base, OFF_SLIN, 0u), pl)
                    - dot(load_col(base, OFF_SANG, 0u), pa);
                sc_set(base + OFF_UTAU, u0);
                let sc = sc_get(base + OFF_DINV6) * u0;
                prop_l += load_col(base, OFF_ULIN, 0u) * sc;
                prop_a += load_col(base, OFF_UANG, 0u) * sc;
            } else {
                sc_set(base + OFF_UTAU, 0.0);
            }
        } else {
            for (var d = 0u; d < n_dof; d = d + 1u) {
                if ((active_mask & (1u << d)) != 0u) {
                    sc_set(base + OFF_UTAU + d, sc_get(base + OFF_IA + OFF_RESP_FORCE + d)
                        - dot(load_col(base, OFF_SLIN, d), pl)
                        - dot(load_col(base, OFF_SANG, d), pa));
                } else {
                    sc_set(base + OFF_UTAU + d, 0.0);
                }
            }
            for (var d = 0u; d < n_dof; d = d + 1u) {
                if ((active_mask & (1u << d)) == 0u) { continue; }
                var sc = 0.0;
                for (var c = 0u; c < n_dof; c = c + 1u) {
                    sc += sc_get(base + OFF_DINV6 + d * 6u + c) * sc_get(base + OFF_UTAU + c);
                }
                prop_l += load_col(base, OFF_ULIN, d) * sc;
                prop_a += load_col(base, OFF_UANG, d) * sc;
            }
        }
        if (parent_j_plus1 > 0u) {
            let p_base = sc_base(parent_j_plus1 - 1u);
            store_v3(p_base, OFF_PLIN, load_v3(p_base, OFF_PLIN) + prop_l);
            store_v3(p_base, OFF_PANG, load_v3(p_base, OFF_PANG) + prop_a);
        }
    }
    for (var k = 0u; k < n; k = k + 1u) {
        let j = j_begin + k;
        let base = sc_base(j);
        if ((body_flags[u32(joint_child[j])] & 3u) != 0u) {
            store_v3(base, OFF_ALIN, vec3<f32>(0.0));
            store_v3(base, OFF_AANG, vec3<f32>(0.0));
            for (var d = 0u; d < 6u; d = d + 1u) {
                sc_set(base + OFF_IA + OFF_RESP_OUT + d, 0.0);
            }
            continue;
        }
        let active_mask = load_u32(base, 0u);
        let n_dof = load_u32(base, 1u);
        let parent_j_plus1 = load_u32(base, 2u);
        var par_l = vec3<f32>(0.0);
        var par_a = vec3<f32>(0.0);
        if (parent_j_plus1 > 0u) {
            let p_base = sc_base(parent_j_plus1 - 1u);
            par_l = load_v3(p_base, OFF_ALIN);
            par_a = load_v3(p_base, OFF_AANG);
        }
        var al_k = par_l;
        var aa_k = par_a;
        if (n_dof == 1u) {
            var res_0 = 0.0;
            if ((active_mask & 1u) != 0u) {
                let val = sc_get(base + OFF_UTAU)
                    - dot(load_col(base, OFF_ULIN, 0u), par_l)
                    - dot(load_col(base, OFF_UANG, 0u), par_a);
                res_0 = sc_get(base + OFF_DINV6) * val;
                al_k += load_col(base, OFF_SLIN, 0u) * res_0;
                aa_k += load_col(base, OFF_SANG, 0u) * res_0;
            }
            sc_set(base + OFF_IA + OFF_RESP_OUT, res_0);
        } else {
            for (var d = 0u; d < n_dof; d = d + 1u) {
                var res_d = 0.0;
                if ((active_mask & (1u << d)) != 0u) {
                    for (var c = 0u; c < n_dof; c = c + 1u) {
                        if ((active_mask & (1u << c)) != 0u) {
                            let val = sc_get(base + OFF_UTAU + c)
                                - dot(load_col(base, OFF_ULIN, c), par_l)
                                - dot(load_col(base, OFF_UANG, c), par_a);
                            res_d += sc_get(base + OFF_DINV6 + d * 6u + c) * val;
                        }
                    }
                    al_k += load_col(base, OFF_SLIN, d) * res_d;
                    aa_k += load_col(base, OFF_SANG, d) * res_d;
                }
                sc_set(base + OFF_IA + OFF_RESP_OUT + d, res_d);
            }
        }
        store_v3(base, OFF_ALIN, al_k);
        store_v3(base, OFF_AANG, aa_k);
    }
}

// Per articulation behind the feedback blocks: solves of the speed motors together, those that
// ran out of sweeps, and the largest speed error one ended with.
fn count_motor_solve(art: u32, settled: bool, error: f32) {
    let slot = uniforms.joint_count * SCRATCH_STRIDE + uniforms.articulation_count * ART_FB_STRIDE + 4u * art;
    wide_scratch[slot] += 1.0;
    if (!settled) { wide_scratch[slot + 1u] += 1.0; }
    wide_scratch[slot + 2u] = max(wide_scratch[slot + 2u], error);
}

fn wide_apply_all_feedback(art: u32, j_begin: u32, n: u32) -> bool {
    let fb_base = select(uniforms.joint_count * SCRATCH_STRIDE + art * ART_FB_STRIDE, WG_MAX_JOINTS * SCRATCH_STRIDE, use_workgroup_scratch);
    let fb_mat = fb_base + FB_OFF_MAT;
    let fb_rhs = fb_base + FB_OFF_RHS;
    let fb_lim = fb_base + FB_OFF_LIM;
    let fb_trq = fb_base + FB_OFF_TRQ;
    let fb_probes = fb_base + FB_OFF_PROBES;
    let fb_chain = fb_base + FB_OFF_CHAIN;

    let stage_count = select(2u, 3u, uniforms.stable_motor_feedback != 0u);
    for (var stage = 0u; stage < stage_count; stage = stage + 1u) {
        var probe_count = 0u;
        var changed = false;
        if (stage < 2u) {
            for (var k = 0u; k < n; k = k + 1u) {
                let base = sc_base(j_begin + k);
                for (var d = 0u; d < 6u; d = d + 1u) {
                    sc_set(base + OFF_IA + OFF_RESP_CORR + d, 0.0);
                }
            }
        }
        for (var k = 0u; k < n; k = k + 1u) {
            let j = j_begin + k;
            let base = sc_base(j);
            if ((body_flags[u32(joint_child[j])] & 3u) != 0u || joint_enabled[j] == 0u) { continue; }
            let active_mask = load_u32(base, 0u);
            let n_dof = load_u32(base, 1u);
            let dof0 = joint_dof_offset[j];
            for (var d = 0u; d < n_dof; d = d + 1u) {
                let dof = dof0 + d;
                var keep = false;
                if (stage == 0u) {
                    if ((active_mask & (1u << d)) == 0u) { continue; }
                    let mode = joint_target_mode[dof];
                    let pd = mode >= TARGET_POS && mode <= TARGET_PV;
                    let accel_model = joint_motor_model[dof] == 1u;
                    let deferred = pd && (uniforms.stable_motor_feedback != 0u || accel_model);
                    let damping = joint_brake[dof];
                    if (mode == TARGET_VEL && !accel_model && uniforms.stable_motor_feedback != 0u && damping == 0.0) {
                        continue;
                    }
                    if (!deferred && damping == 0.0) { continue; }
                    if (!(damping >= 0.0 && damping <= 3.402823e38)) { return false; }
                    if (abs(joint_limit_upper[dof] - joint_limit_lower[dof]) < 1e-12) { continue; }
                    let kp = joint_target_kp[dof];
                    let kd = joint_target_kd[dof];
                    if (!(kp >= 0.0 && kp <= 3.402823e38 && kd >= 0.0 && kd <= 3.402823e38)) { return false; }
                    if (!(joint_motor_max_force[dof] >= 0.0)) { return false; }
                    if (kp == 0.0 && kd == 0.0 && damping == 0.0) { continue; }
                    keep = true;
                } else if (stage == 1u) {
                    let c = joint_compliance[dof];
                    if (c.enabled == 0u) { continue; }
                    if (c.enabled != 1u || joint_type[j] != JOINT_D6 || n_dof != 6u
                        || !(c.lower <= c.upper) || !(c.lower <= 3.402823e38) || !(c.upper >= -3.402823e38)
                        || !(c.natural_frequency >= 0.0 && c.natural_frequency <= 3.402823e38)
                        || !(c.damping_ratio >= 0.0 && c.damping_ratio <= 3.402823e38)) { return false; }
                    if (c.natural_frequency == 0.0) { continue; }
                    let pos = motor_coordinate(j, d);
                    if (c.lower != c.upper && pos >= c.lower && pos <= c.upper) { continue; }
                    keep = true;
                } else {
                    if ((active_mask & (1u << d)) == 0u) { continue; }
                    if (joint_target_mode[dof] != TARGET_VEL || joint_target_kd[dof] <= 0.0
                        || joint_motor_model[dof] == 1u
                        || joint_brake[dof] > 0.0
                        || abs(joint_limit_upper[dof] - joint_limit_lower[dof]) < 1e-12) { continue; }
                    if (!(joint_target_kd[dof] > 0.0 && joint_target_kd[dof] <= 3.402823e38)) { return false; }
                    if (!(joint_motor_max_force[dof] >= 0.0)) { return false; }
                    keep = true;
                }
                if (keep) {
                    let cap_probes = select(MAX_WIDE_PROBES, MAX_WIDE_FEEDBACK, stage == 2u);
                    if (probe_count == cap_probes) { return false; }
                    sc_set(fb_probes + probe_count, bitcast<f32>((k << 3u) | d));
                    probe_count = probe_count + 1u;
                }
            }
        }
        if (probe_count == 0u) { continue; }

        if (stage == 2u) {
            wide_clear_resp_force(j_begin, n);
        }
        // Unified probe + apply loop with a single wide_mass_response call site.
        for (var step = 0u; step <= probe_count; step = step + 1u) {
            var cur_k = 0u;
            var cur_d = 0u;
            var diag_resp = 0.0;
            if (step < probe_count) {
                let packed = bitcast<u32>(sc_get(fb_probes + step));
                cur_k = packed >> 3u;
                cur_d = packed & 7u;
                if (stage < 2u) {
                    diag_resp = wide_unit_diag_response(fb_chain, j_begin, cur_k, cur_d);
                } else {
                    let base = sc_base(j_begin + cur_k);
                    sc_set(base + OFF_IA + OFF_RESP_FORCE + cur_d, 1.0);
                    wide_mass_response(j_begin, n);
                    sc_set(base + OFF_IA + OFF_RESP_FORCE + cur_d, 0.0);
                }
            } else {
                if (stage < 2u) {
                    wide_clear_resp_force(j_begin, n);
                }
                if (stage < 2u) {
                    if (!changed) { break; }
                    for (var k = 0u; k < n; k = k + 1u) {
                        let base = sc_base(j_begin + k);
                        for (var d = 0u; d < 6u; d = d + 1u) {
                            sc_set(base + OFF_IA + OFF_RESP_FORCE + d, sc_get(base + OFF_IA + OFF_RESP_CORR + d));
                        }
                    }
                } else {
                    // Symmetrize matrix, add 1/kd compliance diagonal, prepare RHS & limits.
                    for (var r = 0u; r < probe_count; r = r + 1u) {
                        for (var c = 0u; c < r; c = c + 1u) {
                            let v = 0.5 * (sc_get(fb_mat + r * probe_count + c) + sc_get(fb_mat + c * probe_count + r));
                            sc_set(fb_mat + r * probe_count + c, v);
                            sc_set(fb_mat + c * probe_count + r, v);
                        }
                        let packed = bitcast<u32>(sc_get(fb_probes + r));
                        let rk = packed >> 3u;
                        let rd = packed & 7u;
                        let j = j_begin + rk;
                        let base = sc_base(j);
                        let dof = joint_dof_offset[j] + rd;
                        let kd = joint_target_kd[dof];
                        sc_set(fb_lim + r, joint_motor_max_force[dof]);
                        let pred_rate = joint_qd[dof] + uniforms.dt * sc_get(base + OFF_QDD + rd);
                        sc_set(fb_rhs + r, joint_target_vel[dof] - pred_rate);
                        sc_set(fb_trq + r, 0.0);
                        let diag = sc_get(fb_mat + r * probe_count + r) + 1.0 / kd;
                        if (!(diag > 0.0 && diag <= 3.402823e38)) { return false; }
                        sc_set(fb_mat + r * probe_count + r, diag);
                    }
                    // Box-constrained Projected Gauss-Seidel on the strictly SPD velocity matrix.
                    var settled = false;
                    for (var iter = 0u; iter < 64u; iter = iter + 1u) {
                        var max_diff = 0.0;
                        var max_mag = 1.0;
                        for (var r = 0u; r < probe_count; r = r + 1u) {
                            let lim = sc_get(fb_lim + r);
                            if (lim == 0.0) { continue; }
                            let diag = sc_get(fb_mat + r * probe_count + r);
                            var sum = sc_get(fb_rhs + r);
                            for (var c = 0u; c < probe_count; c = c + 1u) {
                                if (c != r) {
                                    sum -= sc_get(fb_mat + r * probe_count + c) * sc_get(fb_trq + c);
                                }
                            }
                            let old_x = sc_get(fb_trq + r);
                            let new_x = clamp_or_passthrough(sum / diag, lim);
                            if (!(abs(new_x) <= 3.402823e38)) { return false; }
                            sc_set(fb_trq + r, new_x);
                            max_diff = max(max_diff, abs(new_x - old_x));
                            max_mag = max(max_mag, abs(new_x));
                        }
                        if (max_diff <= 1e-6 * max_mag) { settled = true; break; }
                    }
                    var error = 0.0;
                    for (var r = 0u; r < probe_count; r = r + 1u) {
                        let lim = sc_get(fb_lim + r);
                        if (lim == 0.0) { continue; }
                        let trq = sc_get(fb_trq + r);
                        var left = sc_get(fb_rhs + r);
                        for (var c = 0u; c < probe_count; c = c + 1u) {
                            left -= sc_get(fb_mat + r * probe_count + c) * sc_get(fb_trq + c);
                        }
                        if (trq == lim) { left = min(left, 0.0); }
                        if (trq == -lim) { left = max(left, 0.0); }
                        error = max(error, abs(left));
                    }
                    count_motor_solve(art, settled, error);
                    for (var r = 0u; r < probe_count; r = r + 1u) {
                        let trq = sc_get(fb_trq + r);
                        if (!(abs(trq) <= 3.402823e38)) { return false; }
                        let packed = bitcast<u32>(sc_get(fb_probes + r));
                        let r_base = sc_base(j_begin + (packed >> 3u));
                        sc_set(r_base + OFF_IA + OFF_RESP_FORCE + (packed & 7u), trq);
                    }
                }
                wide_mass_response(j_begin, n);
            }

            if (step < probe_count) {
                let j = j_begin + cur_k;
                let base = sc_base(j);
                let dof = joint_dof_offset[j] + cur_d;
                if (stage == 0u) {
                    let inv_inertia = diag_resp;
                    if (!(inv_inertia >= 0.0 && inv_inertia <= 3.402823e38)) { return false; }
                    if (inv_inertia == 0.0) { continue; }
                    let mode = joint_target_mode[dof];
                    let pd = mode >= TARGET_POS && mode <= TARGET_PV;
                    let accel_model = joint_motor_model[dof] == 1u;
                    let deferred = pd && (uniforms.stable_motor_feedback != 0u || accel_model);
                    let damping = joint_brake[dof];
                    let kp = joint_target_kp[dof];
                    let kd = joint_target_kd[dof];
                    let kind = joint_type[j];
                    var q = 0.0;
                    if (mode == TARGET_POS || mode == TARGET_PV || kind == JOINT_CABLE) { q = motor_coordinate(j, cur_d); }
                    let qd = joint_qd[dof];
                    let qdd_free = sc_get(base + OFF_QDD + cur_d);
                    let drive = drive_torque(mode, q, qd, kp, kd, joint_target_pos[dof], joint_target_vel[dof]);
                    var scale = 1.0;
                    if (accel_model && pd) { scale = 1.0 / inv_inertia; }
                    let stiffness = select(kp, 0.0, mode == TARGET_VEL);
                    var stabilized = drive * scale;
                    let drive_load = (kd + stiffness * uniforms.dt) * scale * uniforms.dt * inv_inertia;
                    let brake_load = damping * uniforms.dt * inv_inertia;
                    if (!(drive_load >= 0.0 && drive_load <= 3.402823e38 && brake_load >= 0.0 && brake_load <= 3.402823e38)) { return false; }
                    if (uniforms.stable_motor_feedback != 0u && pd) {
                        let denom = 1.0 + drive_load + brake_load;
                        if (!(denom >= 1.0 && denom <= 3.402823e38)) { return false; }
                        let load_term = ((kd + stiffness * uniforms.dt) * scale + damping) * uniforms.dt * qdd_free;
                        let total = ((drive - stiffness * uniforms.dt * qd) * scale - damping * qd - load_term) / denom;
                        stabilized = total + damping * (qd + uniforms.dt * (qdd_free + inv_inertia * total));
                    }
                    let cap = joint_motor_max_force[dof];
                    let motor = clamp_or_passthrough(stabilized, cap);
                    let brake = -damping * (qd + uniforms.dt * (qdd_free + inv_inertia * motor)) / (1.0 + brake_load);
                    var cable = 0.0;
                    if (kind == JOINT_CABLE) {
                        let spring = select(joint_cable_k_lin[j], joint_cable_k_bend[j], cur_d != 0u);
                        let damper = select(joint_cable_c_lin[j], joint_cable_c_bend[j], cur_d != 0u);
                        cable = -spring * q - damper * qd;
                    }
                    let before = joint_force[dof] + select(clamp_or_passthrough(drive, cap), 0.0, deferred)
                        - joint_friction[dof] * qd + cable + joint_muscle_torque[dof];
                    let after = joint_force[dof] + motor + brake
                        - joint_friction[dof] * qd + cable + joint_muscle_torque[dof];
                    let delta = clamp_or_passthrough(after, joint_effort_limit[dof])
                        - clamp_or_passthrough(before, joint_effort_limit[dof]);
                    if (!(abs(drive) <= 3.402823e38 && abs(stabilized) <= 3.402823e38
                        && abs(before) <= 3.402823e38 && abs(after) <= 3.402823e38 && abs(delta) <= 3.402823e38)) {
                        return false;
                    }
                    sc_set(base + OFF_IA + OFF_RESP_CORR + cur_d, delta);
                    changed = changed || delta != 0.0;
                } else if (stage == 1u) {
                    let mobility = diag_resp;
                    if (!(mobility >= 0.0 && mobility <= 3.402823e38)) { return false; }
                    if (mobility == 0.0) { continue; }
                    let c = joint_compliance[dof];
                    let pos = motor_coordinate(j, cur_d);
                    let rate = joint_qd[dof];
                    let omega = 6.283185307179586 * c.natural_frequency;
                    let stiffness = omega * omega;
                    let damping = 2.0 * c.damping_ratio * omega;
                    let denom = 1.0 + damping * uniforms.dt + stiffness * uniforms.dt * uniforms.dt;
                    let eq = clamp(pos, c.lower, c.upper);
                    var effort = ((-stiffness * (pos - eq) - (damping + stiffness * uniforms.dt) * rate) / denom) / mobility;
                    if (c.lower != c.upper) {
                        effort = select(min(effort, 0.0), max(effort, 0.0), pos < c.lower);
                    }
                    if (!(abs(effort) <= 3.402823e38)) { return false; }
                    sc_set(base + OFF_IA + OFF_RESP_CORR + cur_d, effort);
                    changed = changed || effort != 0.0;
                } else {
                    for (var r = 0u; r < probe_count; r = r + 1u) {
                        let packed = bitcast<u32>(sc_get(fb_probes + r));
                        let r_base = sc_base(j_begin + (packed >> 3u));
                        sc_set(fb_mat + r * probe_count + step, uniforms.dt * sc_get(r_base + OFF_IA + OFF_RESP_OUT + (packed & 7u)));
                    }
                }
            } else {
                for (var k = 0u; k < n; k = k + 1u) {
                    let base = sc_base(j_begin + k);
                    let n_dof = load_u32(base, 1u);
                    for (var d = 0u; d < n_dof; d = d + 1u) {
                        let next_qdd = sc_get(base + OFF_QDD + d) + sc_get(base + OFF_IA + OFF_RESP_OUT + d);
                        if (!(abs(next_qdd) <= 3.402823e38)) { return false; }
                        sc_set(base + OFF_QDD + d, next_qdd);
                    }
                }
            }
        }
    }
    return true;
}

// ─── Main compute kernel ─────────────────────────────────────────

@compute @workgroup_size(1)
fn featherstone_step(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) _lane: u32,
) {
    let _rounding = local_position_rounding;
    if (atomicLoad(&stop_status) != 0u) { return; }
    let art = wid.x;
    if (art >= uniforms.articulation_count) { return; }
    if (active_articulations[art] == 0u) { return; }

    let j_begin = art_offsets[art];
    let j_end   = art_offsets[art + 1u];
    let n = j_end - j_begin;
    if (n == 0u) { return; }
    if (n > MAX_WIDE_JOINTS) {
        atomicOr(&stop_status, 32u);
        return;
    }
    wg_j_begin = j_begin;

    let spatial_origin = body_q[u32(joint_child[j_begin])].position.xyz;
    let position_only = uniforms.drift_only == 2u;
    let refresh_only  = uniforms.drift_only == 3u;

    if (position_only) {
        var moved = false;
        for (var j = j_begin; j < j_end; j = j + 1u) {
            for (var d = joint_dof_offset[j]; d < joint_dof_offset[j + 1u]; d = d + 1u) {
                let delta = velocity_delta[d];
                if ((bitcast<u32>(delta) & 0x7f800000u) == 0x7f800000u) {
                    atomicOr(&stop_status, 0x80000000u);
                    return;
                }
                moved = moved || (delta != 0.0 && joint_enabled[j] != 0u && (body_flags[u32(joint_child[j])] & 3u) == 0u);
            }
        }
        if (!moved) { return; }
    }


    if (uniforms.drift_only == 0u) {
        // ── Pass 1: FK + body kinematics + motion subspace + spatial inertia ──
        for (var k = 0u; k < n; k = k + 1u) {
            let j = j_begin + k;
            let base = sc_base(j);
            let parent = joint_parent[j];
            let child  = u32(joint_child[j]);
            let dof    = joint_dof_offset[j];
            let jt     = joint_type[j];
            let axis_l = joint_axis[j].xyz;

            var parent_world: Transform;
            var parent_j_plus1 = 0u;
            if (parent < 0) {
                parent_world.position = vec4<f32>(0.0);
                parent_world.rotation = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            } else {
                parent_world = body_q[u32(parent)];
                for (var kk = 0u; kk < k; kk = kk + 1u) {
                    let jj = j_begin + kk;
                    if (joint_child[jj] == parent) {
                        parent_j_plus1 = jj + 1u;
                        break;
                    }
                }
            }
            store_u32(base, 2u, parent_j_plus1);

            let local = tree_local_transform(j);
            let xp = joint_x_p[j];
            let xc_inv = transform_inverse(joint_x_c[j]);
            let xpw = transform_compose(parent_world, xp);
            let after = transform_compose(xpw, local);
            if ((body_flags[child] & 3u) == 0u) {
                body_q[child] = transform_compose(after, xc_inv);
            }

            let frame = motion_frame(j, xpw, after);
            let r_jw = frame.rotation;
            let p_jw = frame.position.xyz - spatial_origin;
            let ex = quat_rotate(r_jw, vec3<f32>(1.0, 0.0, 0.0));
            let ey = quat_rotate(r_jw, vec3<f32>(0.0, 1.0, 0.0));
            let ez = quat_rotate(r_jw, vec3<f32>(0.0, 0.0, 1.0));

            for (var d = 0u; d < 6u; d = d + 1u) {
                store_col(base, OFF_SLIN, d, vec3<f32>(0.0));
                store_col(base, OFF_SANG, d, vec3<f32>(0.0));
                sc_set(base + OFF_QDD + d, 0.0);
            }

            var n_dof = 0u;
            var active_mask = 0u;
            if (jt == JOINT_REVOLUTE) {
                let axis_w = normalize(quat_rotate(r_jw, axis_l));
                if (!motion_axis_point(j, 0u)) {
                    store_col(base, OFF_SLIN, 0u, cross(axis_w, -p_jw));
                    store_col(base, OFF_SANG, 0u, axis_w);
                    active_mask = 1u;
                }
                n_dof = 1u;
            } else if (jt == JOINT_PRISMATIC) {
                let axis_w = normalize(quat_rotate(r_jw, axis_l));
                if (!motion_axis_point(j, 0u)) {
                    store_col(base, OFF_SLIN, 0u, axis_w);
                    active_mask = 1u;
                }
                n_dof = 1u;
            } else if (jt == JOINT_BALL) {
                let fixed = motion_axis_point(j, 0u) && motion_axis_point(j, 1u) && motion_axis_point(j, 2u);
                if (!fixed) {
                    store_col(base, OFF_SLIN, 0u, cross(ex, -p_jw)); store_col(base, OFF_SANG, 0u, ex);
                    store_col(base, OFF_SLIN, 1u, cross(ey, -p_jw)); store_col(base, OFF_SANG, 1u, ey);
                    store_col(base, OFF_SLIN, 2u, cross(ez, -p_jw)); store_col(base, OFF_SANG, 2u, ez);
                    active_mask = 7u;
                }
                n_dof = 3u;
            } else if (jt == JOINT_FREE || jt == JOINT_DISTANCE) {
                store_col(base, OFF_SLIN, 0u, ex);
                store_col(base, OFF_SLIN, 1u, ey);
                store_col(base, OFF_SLIN, 2u, ez);
                store_col(base, OFF_SLIN, 3u, cross(ex, -p_jw)); store_col(base, OFF_SANG, 3u, ex);
                store_col(base, OFF_SLIN, 4u, cross(ey, -p_jw)); store_col(base, OFF_SANG, 4u, ey);
                store_col(base, OFF_SLIN, 5u, cross(ez, -p_jw)); store_col(base, OFF_SANG, 5u, ez);
                active_mask = 63u;
                n_dof = 6u;
            } else if (jt == JOINT_D6) {
                let angular_locks = d6_angular_lock_count(j);
                for (var d = 0u; d < 6u; d = d + 1u) {
                    let locked = motion_axis_point(j, d) && (d < 3u || angular_locks == 3u);
                    var v_l = vec3<f32>(0.0);
                    var v_a = vec3<f32>(0.0);
                    if (d == 0u) { v_l = ex; }
                    else if (d == 1u) { v_l = ey; }
                    else if (d == 2u) { v_l = ez; }
                    else if (d == 3u) { v_a = ex; v_l = cross(ex, -p_jw); }
                    else if (d == 4u) { v_a = ey; v_l = cross(ey, -p_jw); }
                    else { v_a = ez; v_l = cross(ez, -p_jw); }
                    if (!locked) {
                        store_col(base, OFF_SLIN, d, v_l);
                        store_col(base, OFF_SANG, d, v_a);
                        active_mask |= (1u << d);
                    }
                }
                n_dof = 6u;
            } else if (jt == JOINT_CABLE) {
                store_col(base, OFF_SLIN, 0u, ez);
                store_col(base, OFF_SLIN, 1u, cross(ex, -p_jw));
                store_col(base, OFF_SANG, 1u, ex);
                active_mask = 3u;
                n_dof = 2u;
            }

            if (joint_reversed[j] != 0u) {
                for (var d = 0u; d < n_dof; d = d + 1u) {
                    store_col(base, OFF_SLIN, d, -load_col(base, OFF_SLIN, d));
                    store_col(base, OFF_SANG, d, -load_col(base, OFF_SANG, d));
                }
            }
            if (((body_flags[child] & 3u) != 0u) || joint_enabled[j] == 0u) {
                n_dof = 0u;
                active_mask = 0u;
            }
            store_u32(base, 0u, active_mask);
            store_u32(base, 1u, n_dof);

            var v_j_l = vec3<f32>(0.0);
            var v_j_a = vec3<f32>(0.0);
            for (var d = 0u; d < n_dof; d = d + 1u) {
                if ((active_mask & (1u << d)) != 0u) {
                    let qd_k = joint_qd[dof + d];
                    v_j_l += load_col(base, OFF_SLIN, d) * qd_k;
                    v_j_a += load_col(base, OFF_SANG, d) * qd_k;
                }
            }

            var vp_l = vec3<f32>(0.0);
            var vp_a = vec3<f32>(0.0);
            if (parent_j_plus1 > 0u) {
                let p_base = sc_base(parent_j_plus1 - 1u);
                vp_l = load_v3(p_base, OFF_VLIN);
                vp_a = load_v3(p_base, OFF_VANG);
            }
            var vi_l = vp_l + v_j_l;
            var vi_a = vp_a + v_j_a;
            if ((body_flags[child] & 2u) != 0u) {
                vi_l = vec3<f32>(0.0);
                vi_a = vec3<f32>(0.0);
            } else if ((body_flags[child] & 1u) != 0u) {
                let center = body_q[child].position.xyz - spatial_origin + quat_rotate(body_q[child].rotation, body_com[child].xyz);
                vi_a = body_qd[child].angular.xyz;
                vi_l = body_qd[child].linear.xyz - cross(vi_a, center);
            }
            store_v3(base, OFF_VLIN, vi_l);
            store_v3(base, OFF_VANG, vi_a);

            var c_l = spatial_cross_lin(vi_l, vi_a, v_j_l, v_j_a);
            let c_a = spatial_cross_ang(vi_a, v_j_a);
            if (joint_enabled[j] != 0u && (jt == JOINT_FREE || jt == JOINT_DISTANCE || jt == JOINT_D6)) {
                let translation = ex * joint_qd[dof] + ey * joint_qd[dof + 1u] + ez * joint_qd[dof + 2u];
                c_l -= cross(v_j_a, translation);
            }
            store_v3(base, OFF_CLIN, c_l);
            store_v3(base, OFF_CANG, c_a);

            let cw = body_q[child];
            let com_world = cw.position.xyz - spatial_origin + quat_rotate(cw.rotation, body_com[child].xyz);
            let i_local = mat3_from_cols(body_inertia[child]);
            let i_world = rotate_inertia(cw.rotation, i_local);
            let i_s = smat6_from_body(body_mass[child], com_world, i_world);
            store_smat6(base, i_s);
            if (n_dof > 1u) {
                for (var idx = 0u; idx < 36u; idx = idx + 1u) {
                    sc_set(base + OFF_DINV6 + idx, 0.0);
                }
            } else {
                sc_set(base + OFF_DINV6, 0.0);
            }

            let isv = smat6_mul_sv(i_s, vi_l, vi_a);
            let bias_l = spatial_cross_dual_lin(vi_a, isv.lin);
            let bias_a = spatial_cross_dual_ang(vi_l, vi_a, isv.lin, isv.ang);
            let world_idx = max(body_world[child], 0);
            let g = gravity[u32(world_idx)].xyz;
            let f_g_lin = g * body_mass[child];
            let f_g_ang = cross(com_world, f_g_lin);
            var ext = body_f[child];
            if (uniforms.control_body_wrenches != 0u) {
                ext.linear += control_body_forces[child].linear;
                ext.angular += control_body_forces[child].angular;
            }
            if (!(all(abs(ext.linear.xyz) <= vec3<f32>(3.402823e38)) && all(abs(ext.angular.xyz) <= vec3<f32>(3.402823e38)))) {
                atomicOr(&stop_status, 32u);
                return;
            }
            let f_ext_lin = ext.linear.xyz;
            let f_ext_ang = ext.angular.xyz + cross(com_world, ext.linear.xyz);
            store_v3(base, OFF_PLIN, bias_l - f_g_lin - f_ext_lin);
            store_v3(base, OFF_PANG, bias_a - f_g_ang - f_ext_ang);
        }

        // ── Pass 2: backward articulated inertia + bias elimination ──
        for (var ki = 0u; ki < n; ki = ki + 1u) {
            let k = n - 1u - ki;
            let j = j_begin + k;
            let base = sc_base(j);
            let jt = joint_type[j];
            let active_mask = load_u32(base, 0u);
            let n_dof = load_u32(base, 1u);
            let parent_j_plus1 = load_u32(base, 2u);
            let supported = (jt != JOINT_FIXED) && (n_dof > 0u);
            let dof = joint_dof_offset[j];

            let i_orig = load_smat6(base);
            var i_curr = i_orig;
            let p_l = load_v3(base, OFF_PLIN);
            let p_a = load_v3(base, OFF_PANG);

            for (var d = 0u; d < n_dof; d = d + 1u) {
                if ((active_mask & (1u << d)) == 0u) {
                    sc_set(base + OFF_DINV + d, 0.0);
                    sc_set(base + OFF_UTAU + d, 0.0);
                    continue;
                }
                let s_l = load_col(base, OFF_SLIN, d);
                let s_a = load_col(base, OFF_SANG, d);
                let u_pair = smat6_mul_sv(i_orig, s_l, s_a);
                let u_l = u_pair.lin;
                let u_a = u_pair.ang;
                let dval = dot(s_l, u_l) + dot(s_a, u_a) + joint_armature[dof + d];
                let d_i = select(0.0, 1.0 / dval, abs(dval) > 1e-12);
                store_col(base, OFF_ULIN, d, u_l);
                store_col(base, OFF_UANG, d, u_a);
                sc_set(base + OFF_DINV + d, d_i);
                sc_set(base + OFF_DINV6 + d * 6u + d, d_i);

                let dof_g = dof + d;
                let qd_now = joint_qd[dof_g];
                let mode = joint_target_mode[dof_g];
                if (joint_brake[dof_g] < 0.0 || !(joint_brake[dof_g] <= 3.402823e38)
                    || joint_motor_model[dof_g] > 1u) {
                    atomicOr(&stop_status, 32u);
                    return;
                }
                var q_now = 0.0;
                if (mode == TARGET_POS || mode == TARGET_PV || jt == JOINT_CABLE) {
                    q_now = motor_coordinate(j, d);
                }
                var drv = drive_torque(
                    mode, q_now, qd_now,
                    joint_target_kp[dof_g], joint_target_kd[dof_g],
                    joint_target_pos[dof_g], joint_target_vel[dof_g],
                );
                if (mode >= TARGET_POS && mode <= TARGET_PV
                    && (uniforms.stable_motor_feedback != 0u || joint_motor_model[dof_g] == 1u)) {
                    drv = 0.0;
                }
                let mu_jt = joint_friction[dof_g];
                var cable_tau = 0.0;
                if (jt == JOINT_CABLE) {
                    let k_stiff = select(joint_cable_k_lin[j], joint_cable_k_bend[j], d != 0u);
                    let c_damp  = select(joint_cable_c_lin[j], joint_cable_c_bend[j], d != 0u);
                    cable_tau = -k_stiff * q_now - c_damp * qd_now;
                }
                let muscle_tau = joint_muscle_torque[dof_g];
                let motor_cap = joint_motor_max_force[dof_g];
                let motor_torque = clamp(drv, -motor_cap, motor_cap);
                let tau_raw = joint_force[dof_g] + motor_torque - mu_jt * qd_now
                    + cable_tau + muscle_tau;
                let tau_app = clamp_or_passthrough(tau_raw, joint_effort_limit[dof_g]);
                sc_set(base + OFF_UTAU + d, tau_app - (dot(s_l, p_l) + dot(s_a, p_a)));

                if (n_dof == 1u) {
                    i_curr = smat6_sub_outer(i_curr, u_l, u_a, u_l * d_i, u_a * d_i);
                }
            }

            if (supported && n_dof > 1u) {
                for (var idx = 0u; idx < 36u; idx = idx + 1u) { wg_fac[idx] = 0.0; }
                var positive = true;
                for (var r = 0u; r < n_dof; r = r + 1u) {
                    let s_rl = load_col(base, OFF_SLIN, r);
                    let s_ra = load_col(base, OFF_SANG, r);
                    let r_act = (active_mask & (1u << r)) != 0u;
                    for (var c = 0u; c <= r; c = c + 1u) {
                        let c_act = (active_mask & (1u << c)) != 0u;
                        var value = 0.0;
                        if (r_act && c_act) {
                            value = dot(s_rl, load_col(base, OFF_ULIN, c))
                                + dot(s_ra, load_col(base, OFF_UANG, c));
                            if (r == c) { value += joint_armature[dof + r]; }
                        } else if (r == c) {
                            value = 1.0;
                        }
                        for (var dd = 0u; dd < c; dd = dd + 1u) {
                            value -= wg_fac[r * 6u + dd] * wg_fac[c * 6u + dd];
                        }
                        if (r == c) {
                            if (!(value > 0.0 && value <= 3.402823e38)) {
                                positive = false;
                                break;
                            }
                            wg_fac[r * 6u + c] = sqrt(value);
                        } else {
                            wg_fac[r * 6u + c] = value / wg_fac[c * 6u + c];
                        }
                    }
                    if (!positive) { break; }
                }
                if (!positive) {
                    atomicOr(&stop_status, 32u);
                    return;
                }
                for (var c = 0u; c < n_dof; c = c + 1u) {
                    for (var r = 0u; r < n_dof; r = r + 1u) {
                        var value = select(0.0, 1.0, r == c);
                        for (var dd = 0u; dd < r; dd = dd + 1u) {
                            value -= wg_fac[r * 6u + dd] * wg_sol[dd];
                        }
                        wg_sol[r] = value / wg_fac[r * 6u + r];
                    }
                    for (var back = 0u; back < n_dof; back = back + 1u) {
                        let r = n_dof - 1u - back;
                        var value = wg_sol[r];
                        for (var dd = r + 1u; dd < n_dof; dd = dd + 1u) {
                            value -= wg_fac[dd * 6u + r] * wg_sol[dd];
                        }
                        wg_sol[r] = value / wg_fac[r * 6u + r];
                        let entry = select(0.0, wg_sol[r], ((active_mask & (1u << r)) != 0u) && ((active_mask & (1u << c)) != 0u));
                        sc_set(base + OFF_DINV6 + r * 6u + c, entry);
                    }
                }
                for (var c = 0u; c < n_dof; c = c + 1u) {
                    var wl = vec3<f32>(0.0);
                    var wa = vec3<f32>(0.0);
                    for (var d = 0u; d < n_dof; d = d + 1u) {
                        let inv_dc = sc_get(base + OFF_DINV6 + d * 6u + c);
                        wl += load_col(base, OFF_ULIN, d) * inv_dc;
                        wa += load_col(base, OFF_UANG, d) * inv_dc;
                    }
                    i_curr = smat6_sub_outer(i_curr, load_col(base, OFF_ULIN, c), load_col(base, OFF_UANG, c), wl, wa);
                }
            }

            let c_l = load_v3(base, OFF_CLIN);
            let c_a = load_v3(base, OFF_CANG);
            let cv = smat6_mul_sv(i_curr, c_l, c_a);
            var p_art_l = p_l + cv.lin;
            var p_art_a = p_a + cv.ang;
            for (var d = 0u; d < n_dof; d = d + 1u) {
                if ((active_mask & (1u << d)) == 0u) { continue; }
                var scale_u = sc_get(base + OFF_UTAU + d) * sc_get(base + OFF_DINV + d);
                if (n_dof > 1u) {
                    scale_u = 0.0;
                    for (var c = 0u; c < n_dof; c = c + 1u) {
                        scale_u += sc_get(base + OFF_DINV6 + d * 6u + c) * sc_get(base + OFF_UTAU + c);
                    }
                }
                p_art_l += load_col(base, OFF_ULIN, d) * scale_u;
                p_art_a += load_col(base, OFF_UANG, d) * scale_u;
            }

            if (parent_j_plus1 > 0u && (body_flags[u32(joint_child[j])] & 3u) == 0u) {
                let p_base = sc_base(parent_j_plus1 - 1u);
                add_smat6(p_base, i_curr);
                store_v3(p_base, OFF_PLIN, load_v3(p_base, OFF_PLIN) + p_art_l);
                store_v3(p_base, OFF_PANG, load_v3(p_base, OFF_PANG) + p_art_a);
            }
        }

        // ── Pass 3: forward acceleration solve ───────────────────────
        for (var k = 0u; k < n; k = k + 1u) {
            let j = j_begin + k;
            let base = sc_base(j);
            let child = u32(joint_child[j]);
            if ((body_flags[child] & 3u) != 0u) {
                if ((body_flags[child] & 2u) == 0u) {
                    let acc = boundary_acceleration[child];
                    let center = body_q[child].position.xyz - spatial_origin + quat_rotate(body_q[child].rotation, body_com[child].xyz);
                    store_v3(base, OFF_ALIN, acc.linear.xyz - cross(acc.angular.xyz, center)
                        - cross(body_qd[child].angular.xyz, body_qd[child].linear.xyz));
                    store_v3(base, OFF_AANG, acc.angular.xyz);
                } else {
                    store_v3(base, OFF_ALIN, vec3<f32>(0.0));
                    store_v3(base, OFF_AANG, vec3<f32>(0.0));
                }
                continue;
            }
            let jt = joint_type[j];
            let active_mask = load_u32(base, 0u);
            let n_dof = load_u32(base, 1u);
            let parent_j_plus1 = load_u32(base, 2u);
            let supported = (jt != JOINT_FIXED) && (n_dof > 0u);

            var ap_l = vec3<f32>(0.0);
            var ap_a = vec3<f32>(0.0);
            if (parent_j_plus1 > 0u) {
                let p_base = sc_base(parent_j_plus1 - 1u);
                ap_l = load_v3(p_base, OFF_ALIN);
                ap_a = load_v3(p_base, OFF_AANG);
            }
            ap_l += load_v3(base, OFF_CLIN);
            ap_a += load_v3(base, OFF_CANG);

            var s_qdd_l = vec3<f32>(0.0);
            var s_qdd_a = vec3<f32>(0.0);
            if (supported) {
                for (var d = 0u; d < n_dof; d = d + 1u) {
                    if ((active_mask & (1u << d)) == 0u) {
                        sc_set(base + OFF_QDD + d, 0.0);
                        continue;
                    }
                    var q_dd_d = (sc_get(base + OFF_UTAU + d)
                        - (dot(load_col(base, OFF_ULIN, d), ap_l) + dot(load_col(base, OFF_UANG, d), ap_a)))
                        * sc_get(base + OFF_DINV + d);
                    if (n_dof > 1u) {
                        q_dd_d = 0.0;
                        for (var c = 0u; c < n_dof; c = c + 1u) {
                            let rhs = sc_get(base + OFF_UTAU + c)
                                - dot(load_col(base, OFF_ULIN, c), ap_l)
                                - dot(load_col(base, OFF_UANG, c), ap_a);
                            q_dd_d += sc_get(base + OFF_DINV6 + d * 6u + c) * rhs;
                        }
                    }
                    sc_set(base + OFF_QDD + d, q_dd_d);
                    s_qdd_l += load_col(base, OFF_SLIN, d) * q_dd_d;
                    s_qdd_a += load_col(base, OFF_SANG, d) * q_dd_d;
                }
            }
            store_v3(base, OFF_ALIN, ap_l + s_qdd_l);
            store_v3(base, OFF_AANG, ap_a + s_qdd_a);
        }

        // ── Post-ABA implicit motor feedback, joint compliance, and velocity drives ──
        if (!wide_apply_all_feedback(art, j_begin, n)) {
            atomicOr(&stop_status, 32u);
            return;
        }
    }

    // ── Integrate q, qd ──────────────────────────────────────────
    if (!refresh_only) {
        for (var k = 0u; k < n; k = k + 1u) {
            let j = j_begin + k;
            let base = sc_base(j);
            let jt = joint_type[j];
            let coord = joint_coord_offset[j];
            let dof = joint_dof_offset[j];
            let dof_count = joint_dof_offset[j + 1u] - dof;
            var previous: array<f32, 6>;
            for (var d = 0u; d < dof_count; d = d + 1u) {
                previous[d] = joint_qd[dof + d];
            }
            if (((body_flags[u32(joint_child[j])] & 3u) != 0u) || joint_enabled[j] == 0u) {
                if (position_only) { continue; }
                for (var d = dof; d < dof + dof_count; d = d + 1u) {
                    if (uniforms.drift_only == 0u) { velocity_delta[d] = -joint_qd[d]; }
                    joint_qd[d] = 0.0;
                }
                continue;
            }
            if (position_only) {
                var moved = false;
                for (var d = 0u; d < dof_count; d = d + 1u) {
                    moved = moved || velocity_delta[dof + d] != 0.0;
                }
                if (!moved) { continue; }
                for (var d = dof; d < dof + dof_count; d = d + 1u) {
                    joint_qd[d] = velocity_delta[d];
                }
            }

            if (jt == JOINT_REVOLUTE || jt == JOINT_PRISMATIC) {
                if (motion_axis_point(j, 0u)) {
                    joint_q[coord] = joint_limit_references[dof].bounds.x;
                    if (uniforms.drift_only == 0u) { velocity_delta[dof] = -joint_qd[dof]; }
                    joint_qd[dof] = select(0.0, previous[0u], position_only);
                    continue;
                }
                let qdd = select(0.0, sc_get(base + OFF_QDD), uniforms.drift_only == 0u);
                let qd_next = select(joint_qd[dof], joint_qd[dof] + qdd * uniforms.dt, !position_only);
                var qd_after = select(rate_cap(dof, qd_next), qd_next, position_only || uniforms.external_scalar_bounds != 0u);
                var q_next = joint_q[coord] + qd_after * uniforms.dt;
                if (!position_only && uniforms.external_scalar_bounds == 0u) {
                    let lo = joint_limit_lower[dof];
                    let hi = joint_limit_upper[dof];
                    if ((lo == lo) && q_next < lo) {
                        q_next = lo;
                        if (qd_after < 0.0) { qd_after = 0.0; }
                    }
                    if ((hi == hi) && q_next > hi) {
                        q_next = hi;
                        if (qd_after > 0.0) { qd_after = 0.0; }
                    }
                }
                joint_qd[dof] = qd_after;
                joint_q[coord] = q_next;
            } else if (jt == JOINT_CABLE) {
                for (var dd = 0u; dd < 2u; dd = dd + 1u) {
                    let qdd = select(0.0, sc_get(base + OFF_QDD + dd), uniforms.drift_only == 0u);
                    let qd_next = select(joint_qd[dof + dd], joint_qd[dof + dd] + qdd * uniforms.dt, !position_only);
                    var qd_after = select(rate_cap(dof + dd, qd_next), qd_next, position_only || uniforms.external_scalar_bounds != 0u);
                    var q_next = joint_q[coord + dd] + qd_after * uniforms.dt;
                    if (!position_only) {
                        let lo = joint_limit_lower[dof + dd];
                        let hi = joint_limit_upper[dof + dd];
                        if ((lo == lo) && q_next < lo) {
                            q_next = lo;
                            if (qd_after < 0.0) { qd_after = 0.0; }
                        }
                        if ((hi == hi) && q_next > hi) {
                            q_next = hi;
                            if (qd_after > 0.0) { qd_after = 0.0; }
                        }
                    }
                    joint_qd[dof + dd] = qd_after;
                    joint_q[coord + dd] = q_next;
                }
            } else if (jt == JOINT_BALL) {
                var omega = vec3<f32>(joint_qd[dof], joint_qd[dof + 1u], joint_qd[dof + 2u]);
                if (!position_only) {
                    for (var d = 0u; d < 3u; d = d + 1u) {
                        let qdd = select(0.0, sc_get(base + OFF_QDD + d), uniforms.drift_only == 0u);
                        omega[d] = omega[d] + qdd * uniforms.dt;
                        if (uniforms.external_scalar_bounds == 0u) {
                            omega[d] = rate_cap(dof + d, omega[d]);
                        }
                    }
                }
                let q_old = vec4<f32>(joint_q[coord], joint_q[coord + 1u], joint_q[coord + 2u], joint_q[coord + 3u]);
                let dq = vec4<f32>(omega * 0.5, 0.0);
                let q_new = normalize(q_old + quat_mul(dq, q_old) * uniforms.dt);
                joint_q[coord] = q_new.x; joint_q[coord + 1u] = q_new.y;
                joint_q[coord + 2u] = q_new.z; joint_q[coord + 3u] = q_new.w;
                joint_qd[dof] = omega.x; joint_qd[dof + 1u] = omega.y; joint_qd[dof + 2u] = omega.z;
            } else if (jt == JOINT_FREE || jt == JOINT_DISTANCE || jt == JOINT_D6) {
                var v = vec3<f32>(joint_qd[dof], joint_qd[dof + 1u], joint_qd[dof + 2u]);
                var omega = vec3<f32>(joint_qd[dof + 3u], joint_qd[dof + 4u], joint_qd[dof + 5u]);
                if (!position_only) {
                    for (var d = 0u; d < 3u; d = d + 1u) {
                        let qdd_v = select(0.0, sc_get(base + OFF_QDD + d), uniforms.drift_only == 0u);
                        let qdd_w = select(0.0, sc_get(base + OFF_QDD + d + 3u), uniforms.drift_only == 0u);
                        v[d] = v[d] + qdd_v * uniforms.dt;
                        omega[d] = omega[d] + qdd_w * uniforms.dt;
                        if (uniforms.external_scalar_bounds == 0u) {
                            v[d] = rate_cap(dof + d, v[d]);
                            omega[d] = rate_cap(dof + 3u + d, omega[d]);
                        }
                    }
                }
                let p_new = vec3<f32>(joint_q[coord], joint_q[coord + 1u], joint_q[coord + 2u]) + v * uniforms.dt;
                let r_old = vec4<f32>(joint_q[coord + 3u], joint_q[coord + 4u], joint_q[coord + 5u], joint_q[coord + 6u]);
                let dq = vec4<f32>(omega * 0.5, 0.0);
                let r_new = normalize(r_old + quat_mul(dq, r_old) * uniforms.dt);
                joint_q[coord] = p_new.x; joint_q[coord + 1u] = p_new.y; joint_q[coord + 2u] = p_new.z;
                joint_q[coord + 3u] = r_new.x; joint_q[coord + 4u] = r_new.y;
                joint_q[coord + 5u] = r_new.z; joint_q[coord + 6u] = r_new.w;
                joint_qd[dof] = v.x; joint_qd[dof + 1u] = v.y; joint_qd[dof + 2u] = v.z;
                joint_qd[dof + 3u] = omega.x; joint_qd[dof + 4u] = omega.y; joint_qd[dof + 5u] = omega.z;

                if (jt == JOINT_D6 && !position_only) {
                    for (var d = 0u; d < 3u; d = d + 1u) {
                        if (motion_axis_point(j, d)) {
                            joint_q[coord + d] = joint_limit_references[dof + d].bounds.x;
                            joint_qd[dof + d] = 0.0;
                            continue;
                        }
                        if (uniforms.external_scalar_bounds != 0u) { continue; }
                        let lo = joint_limit_lower[dof + d];
                        let hi = joint_limit_upper[dof + d];
                        var p_k = joint_q[coord + d];
                        var qd_k = joint_qd[dof + d];
                        if ((lo == lo) && p_k < lo) { p_k = lo; if (qd_k < 0.0) { qd_k = 0.0; } }
                        if ((hi == hi) && p_k > hi) { p_k = hi; if (qd_k > 0.0) { qd_k = 0.0; } }
                        joint_q[coord + d] = p_k;
                        joint_qd[dof + d] = qd_k;
                    }
                    if (uniforms.external_scalar_bounds == 0u) {
                        var ang = quat_to_euler_xyz(vec4<f32>(joint_q[coord + 3u], joint_q[coord + 4u], joint_q[coord + 5u], joint_q[coord + 6u]));
                        var om = vec3<f32>(joint_qd[dof + 3u], joint_qd[dof + 4u], joint_qd[dof + 5u]);
                        var clamped = false;
                        for (var d = 0u; d < 3u; d = d + 1u) {
                            let lo = joint_limit_lower[dof + 3u + d];
                            let hi = joint_limit_upper[dof + 3u + d];
                            if ((lo == lo) && ang[d] < lo) { ang[d] = lo; if (om[d] < 0.0) { om[d] = 0.0; } clamped = true; }
                            if ((hi == hi) && ang[d] > hi) { ang[d] = hi; if (om[d] > 0.0) { om[d] = 0.0; } clamped = true; }
                        }
                        if (clamped) {
                            let rp = quat_from_euler_xyz(ang);
                            joint_q[coord + 3u] = rp.x; joint_q[coord + 4u] = rp.y;
                            joint_q[coord + 5u] = rp.z; joint_q[coord + 6u] = rp.w;
                            joint_qd[dof + 3u] = om.x; joint_qd[dof + 4u] = om.y; joint_qd[dof + 5u] = om.z;
                        }
                    }
                }
            }

            if (position_only) {
                for (var d = 0u; d < dof_count; d = d + 1u) {
                    joint_qd[dof + d] = previous[d];
                }
            }
            if (uniforms.drift_only == 0u) {
                for (var d = 0u; d < dof_count; d = d + 1u) {
                    velocity_delta[dof + d] = joint_qd[dof + d] - previous[d];
                }
            }
        }
    }

    // ── Reconstruct body poses and world COM velocities ──────────
    for (var k = 0u; k < n; k = k + 1u) {
        let j = j_begin + k;
        let parent = joint_parent[j];
        let child  = u32(joint_child[j]);
        if ((body_flags[child] & 2u) != 0u) {
            body_qd[child] = SpatialVecGpu(vec4<f32>(0.0), vec4<f32>(0.0));
            continue;
        }
        if ((body_flags[child] & 1u) != 0u) {
            if (!position_only && !refresh_only && (body_flags[child] & 4u) != 0u) {
                advance_kinematic(child);
            }
            continue;
        }
        let coord = joint_coord_offset[j];
        let jt = select(JOINT_FIXED, joint_type[j], joint_enabled[j] != 0u);
        let axis = joint_axis[j].xyz;

        var parent_world: Transform;
        if (parent < 0) {
            parent_world.position = vec4<f32>(0.0);
            parent_world.rotation = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        } else {
            parent_world = body_q[u32(parent)];
        }

        let local = tree_local_transform(j);
        let xp = joint_x_p[j];
        let xc_inv = transform_inverse(joint_x_c[j]);
        let xpw = transform_compose(parent_world, xp);
        let after = transform_compose(xpw, local);
        let frame = motion_frame(j, xpw, after);
        let direction = select(1.0, -1.0, joint_reversed[j] != 0u);
        body_q[child] = transform_compose(after, xc_inv);

        let center = body_q[child].position.xyz + quat_rotate(body_q[child].rotation, body_com[child].xyz);
        var velocity = SpatialVecGpu(vec4<f32>(0.0), vec4<f32>(0.0));
        if (parent >= 0) {
            let p = u32(parent);
            let parent_center = body_q[p].position.xyz + quat_rotate(body_q[p].rotation, body_com[p].xyz);
            velocity = body_qd[p];
            velocity.linear = vec4<f32>(velocity.linear.xyz + cross(velocity.angular.xyz, center - parent_center), 0.0);
        }
        let dof = joint_dof_offset[j];
        var linear = vec3<f32>(0.0);
        var angular = vec3<f32>(0.0);
        var origin = frame.position.xyz;
        if (jt == JOINT_REVOLUTE) { angular = axis * joint_qd[dof]; }
        if (jt == JOINT_PRISMATIC) { linear = axis * joint_qd[dof]; }
        if (jt == JOINT_BALL) {
            angular = vec3<f32>(joint_qd[dof], joint_qd[dof + 1u], joint_qd[dof + 2u]);
        }
        if (jt == JOINT_FREE || jt == JOINT_DISTANCE || jt == JOINT_D6) {
            linear = vec3<f32>(joint_qd[dof], joint_qd[dof + 1u], joint_qd[dof + 2u]);
            angular = vec3<f32>(joint_qd[dof + 3u], joint_qd[dof + 4u], joint_qd[dof + 5u]);
        }
        if (jt == JOINT_CABLE) {
            linear.z = joint_qd[dof];
            angular.x = joint_qd[dof + 1u];
            origin += quat_rotate(frame.rotation, vec3<f32>(0.0, 0.0, joint_q[coord]));
        }
        for (var d = 0u; d < joint_dof_offset[j + 1u] - dof; d = d + 1u) {
            if (motion_axis_point(j, d)) {
                if (jt == JOINT_REVOLUTE) { angular = vec3<f32>(0.0); }
                if (jt == JOINT_PRISMATIC) { linear = vec3<f32>(0.0); }
                if (jt == JOINT_BALL && motion_axis_point(j, 0u) && motion_axis_point(j, 1u) && motion_axis_point(j, 2u)) {
                    angular = vec3<f32>(0.0);
                }
                if (jt == JOINT_D6) {
                    if (d < 3u) { linear[d] = 0.0; }
                    else if (d6_angular_lock_count(j) == 3u) { angular[d - 3u] = 0.0; }
                }
            }
        }
        angular = quat_rotate(frame.rotation, angular) * direction;
        velocity.linear = vec4<f32>(
            velocity.linear.xyz + quat_rotate(frame.rotation, linear) * direction + cross(angular, center - origin),
            0.0,
        );
        velocity.angular = vec4<f32>(velocity.angular.xyz + angular, 0.0);
        body_qd[child] = velocity;
    }
}
