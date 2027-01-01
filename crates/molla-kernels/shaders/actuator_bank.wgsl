// General actuator bank on 1-dof joints: the force law of molla_sim::GeneralActuator.
//
// `actuator_force` runs one thread per actuator: control check (a non-finite control zeroes
// every control), clamp and delay line, activation dynamics, affine gain and bias, PID
// integral, force range and state-dependent limit.
// `actuator_scatter` runs one thread per driven dof and adds `gear · force` of its
// actuators into `joint_force`.
//
// params (f32, per actuator, stride 20):
//   0 gear | 1..3 gain p | 4..6 bias p | 7 tau or ki | 8 imax | 9,10 ctrl range
//   11,12 force range | 13,14 act range | 15 stall | 16 no-load speed | 17 corner velocity
// followed by the limit tables (lengths then efforts per actuator).
// info (u32, per actuator, stride 10):
//   0 q index | 1 qd index | 2 dynamics | 3 flags | 4 limit | 5 delay | 6 history offset
//   7 table offset | 8 table length | 9 unused
// followed by one (dof, start, end) row per driven dof, then the actuator list.
// state (f32): activation[n] | force[n] | delay lines.
// ring (u32): head, count per actuator.

struct Uniforms {
    actuator_count: u32,
    dof_count:      u32,
    list_offset:    u32,
    dt:             f32,
};

const PARAMS: u32 = 20u;
const INFO: u32 = 10u;

const DYN_NONE: u32 = 0u;
const DYN_INTEGRATOR: u32 = 1u;
const DYN_FILTER: u32 = 2u;
const DYN_FILTER_EXACT: u32 = 3u;
const DYN_INTEGRAL_ERROR: u32 = 4u;

const HAS_CTRL_RANGE: u32 = 1u;
const HAS_FORCE_RANGE: u32 = 2u;
const HAS_ACT_RANGE: u32 = 4u;
const ACT_EARLY: u32 = 8u;

const LIMIT_DC_MOTOR: u32 = 1u;
const LIMIT_TABLE: u32 = 2u;

@group(0) @binding(0) var<storage, read>       joint_q:     array<f32>;
@group(0) @binding(1) var<storage, read>       joint_qd:    array<f32>;
@group(0) @binding(2) var<storage, read>       ctrl:        array<f32>;
@group(1) @binding(0) var<storage, read>       params:      array<f32>;
@group(1) @binding(1) var<storage, read>       info:        array<u32>;
@group(2) @binding(0) var<storage, read_write> state:       array<f32>;
@group(2) @binding(1) var<storage, read_write> ring:        array<u32>;
@group(2) @binding(2) var<storage, read_write> joint_force: array<f32>;
@group(3) @binding(0) var<uniform> uniforms: Uniforms;

fn param(i: u32, k: u32) -> f32 {
    return params[i * PARAMS + k];
}

fn info_at(i: u32, k: u32) -> u32 {
    return info[i * INFO + k];
}

// False for Inf and NaN (all-ones exponent bits).
fn finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

// Oldest sample of the delay line (the control itself when empty), then push `u`.
fn delayed(i: u32, u: f32) -> f32 {
    let d = info_at(i, 5u);
    if (d == 0u) {
        return u;
    }
    let base = 2u * uniforms.actuator_count + info_at(i, 6u);
    let head = ring[2u * i];
    let count = ring[2u * i + 1u];
    var out = u;
    if (count > 0u) {
        out = state[base + head];
    }
    if (count < d) {
        state[base + (head + count) % d] = u;
        ring[2u * i + 1u] = count + 1u;
    } else {
        state[base + head] = u;
        ring[2u * i] = (head + 1u) % d;
    }
    return out;
}

// Effort bound interpolated linearly in `x`, held at the ends.
fn table_bound(i: u32, x: f32) -> f32 {
    let off = uniforms.actuator_count * PARAMS + info_at(i, 7u);
    let n = info_at(i, 8u);
    if (x <= params[off]) {
        return params[off + n];
    }
    if (x >= params[off + n - 1u]) {
        return params[off + 2u * n - 1u];
    }
    var k = 1u;
    loop {
        if (k >= n - 1u || params[off + k] > x) {
            break;
        }
        k = k + 1u;
    }
    let l0 = params[off + k - 1u];
    let l1 = params[off + k];
    let e0 = params[off + n + k - 1u];
    let e1 = params[off + n + k];
    return e0 + (x - l0) / (l1 - l0) * (e1 - e0);
}

@compute @workgroup_size(64)
fn actuator_force(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = uniforms.actuator_count;
    if (i >= n) {
        return;
    }
    let flags = info_at(i, 3u);
    var u = ctrl[i];
    for (var k = 0u; k < n; k = k + 1u) {
        if (!finite(ctrl[k])) {
            u = 0.0;
            break;
        }
    }
    if ((flags & HAS_CTRL_RANGE) != 0u) {
        u = clamp(u, param(i, 9u), param(i, 10u));
    }
    u = delayed(i, u);

    let gear = param(i, 0u);
    let len = gear * joint_q[info_at(i, 0u)];
    let vel = gear * joint_qd[info_at(i, 1u)];
    let kind = info_at(i, 2u);
    let a = state[i];
    let tau = param(i, 7u);

    var rate = 0.0;
    switch kind {
        case DYN_INTEGRATOR: { rate = u; }
        case DYN_FILTER, DYN_FILTER_EXACT: { rate = (u - a) / max(tau, 1e-15); }
        case DYN_INTEGRAL_ERROR: { rate = u - len; }
        default: {}
    }
    var next = a;
    if (kind == DYN_FILTER_EXACT) {
        next = a + rate * tau * (1.0 - exp(-uniforms.dt / tau));
    } else if (kind != DYN_NONE) {
        next = a + rate * uniforms.dt;
    }
    if (kind != DYN_NONE) {
        if ((flags & HAS_ACT_RANGE) != 0u) {
            next = clamp(next, param(i, 13u), param(i, 14u));
        } else if (kind == DYN_INTEGRAL_ERROR) {
            next = clamp(next, -param(i, 8u), param(i, 8u));
        }
    }

    var act = a;
    if ((flags & ACT_EARLY) != 0u) {
        act = next;
    }
    var input = act;
    var integral = 0.0;
    if (kind == DYN_NONE) {
        input = u;
    } else if (kind == DYN_INTEGRAL_ERROR) {
        input = u;
        integral = tau * act;
    }
    let gain = param(i, 1u) + param(i, 2u) * len + param(i, 3u) * vel;
    let bias = param(i, 4u) + param(i, 5u) * len + param(i, 6u) * vel;
    var f = gain * input + bias + integral;
    if ((flags & HAS_FORCE_RANGE) != 0u) {
        f = clamp(f, param(i, 11u), param(i, 12u));
    }
    let limit = info_at(i, 4u);
    if (limit == LIMIT_DC_MOTOR) {
        let stall = param(i, 15u);
        let corner = param(i, 17u);
        let v = clamp(vel, -corner, corner) / param(i, 16u);
        f = clamp(f, stall * (-1.0 - v), stall * (1.0 - v));
    } else if (limit == LIMIT_TABLE) {
        let bound = table_bound(i, len);
        f = clamp(f, -bound, bound);
    }
    state[n + i] = f;
    state[i] = next;
}

@compute @workgroup_size(64)
fn actuator_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= uniforms.dof_count) {
        return;
    }
    let n = uniforms.actuator_count;
    let row = n * INFO + 3u * j;
    var sum = 0.0;
    for (var k = info[row + 1u]; k < info[row + 2u]; k = k + 1u) {
        let i = info[uniforms.list_offset + k];
        sum = sum + param(i, 0u) * state[n + i];
    }
    let dof = info[row];
    joint_force[dof] = joint_force[dof] + sum;
}
