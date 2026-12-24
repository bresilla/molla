// Fused GPU-resident batched Hybrid Jacobian Coordinate Descent + Projected
// Levenberg-Marquardt (HJCD-LM) inverse kinematics compute shader.
//
// Pass 1 (`ik_solve_candidates`):
//   One thread per (query, seed) executes the entire IK solve in registers with
//   zero CPU-GPU round-trips: optional Halton quasi-random seed generation,
//   orientation-aware Greedy Coordinate Descent (HJCD) warm-start sweeps, and
//   box-constrained Projected Levenberg-Marquardt with exact SE(3) pose error,
//   sphere obstacle avoidance, posture regularization, and in-register Cholesky.
//
// Pass 2 (`ik_select_best`):
//   One thread per query selects the lowest-cost candidate across all seeds in
//   the same command encoder, returning one winning solution per query.

const MAX_DOFS: u32 = 16u;
const MAX_TRI: u32 = 136u; // MAX_DOFS * (MAX_DOFS + 1) / 2
const MAX_SPHERES: u32 = 8u;

struct GpuIkJoint {
    // xyz = X_p translation, w = limit_lo
    x_p_pos:     vec4<f32>,
    // xyzw = X_p rotation quaternion
    x_p_rot:     vec4<f32>,
    // xyz = X_c^-1 translation, w = limit_hi
    x_c_inv_pos: vec4<f32>,
    // xyzw = X_c^-1 rotation quaternion
    x_c_inv_rot: vec4<f32>,
    // xyz = signed unit joint axis (reversed sign baked in), w = joint_type (0=prismatic, 1=revolute)
    axis_type:   vec4<f32>,
};

struct GpuIkQuery {
    // xyz = articulation root world pos, w = pos_weight
    base_pos:   vec4<f32>,
    // xyzw = articulation root world rot
    base_rot:   vec4<f32>,
    // xyz = target EE world pos, w = rot_weight (0 = position only)
    target_pos: vec4<f32>,
    // xyzw = target EE world rot
    target_rot: vec4<f32>,
    // xyz = EE point_local on final chain link, w = posture_weight
    ee_local:   vec4<f32>,
    // x = damping_init, y = damping_grow, z = damping_shrink, w = pos_tol
    params0:    vec4<f32>,
    // x = rot_tol, y = step_tol, z = enforce_limits (0/1), w = sphere_weight
    params1:    vec4<f32>,
    // x = chain_offset, y = n_dofs, z = sphere_offset, w = sphere_count
    counts:     vec4<u32>,
};

struct GpuIkSphere {
    // xyz = sphere world center, w = radius + margin
    center_rad: vec4<f32>,
    // xyz = local point on monitored link, w = link_index (0..n_dofs-1)
    point_link: vec4<f32>,
};

struct GpuIkResult {
    // Final joint coordinates (only 0..n_dofs are used).
    q:          array<f32, 16>,
    // x = pos_err (m), y = rot_err (rad), z = total_cost, w = pack(converged, iters)
    metrics:    vec4<f32>,
};

struct IkUniforms {
    query_count:     u32,
    seeds_per_query: u32,
    hjcd_sweeps:     u32,
    max_iter:        u32,
    use_halton:      u32,
    halton_offset:   u32,
    _pad0:           u32,
    _pad1:           u32,
};

@group(0) @binding(0) var<storage, read>       joints:      array<GpuIkJoint>;
@group(0) @binding(1) var<storage, read>       queries:     array<GpuIkQuery>;
@group(0) @binding(2) var<storage, read>       seed_q:      array<f32>;
@group(0) @binding(3) var<storage, read>       spheres:     array<GpuIkSphere>;
@group(0) @binding(4) var<storage, read_write> candidates:  array<GpuIkResult>;
@group(0) @binding(5) var<storage, read_write> best_out:    array<GpuIkResult>;
@group(0) @binding(6) var<uniform>             uniforms:    IkUniforms;

struct Xform {
    p: vec3<f32>,
    r: vec4<f32>,
};

struct FkState {
    ee_pos:    vec3<f32>,
    ee_rot:    vec4<f32>,
    joint_pos: array<vec3<f32>, 16>,
    joint_ax:  array<vec3<f32>, 16>,
    link_pos:  array<vec3<f32>, 16>,
    link_rot:  array<vec4<f32>, 16>,
};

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
    let s = sin(half);
    return vec4<f32>(axis * s, cos(half));
}

fn xform_compose(a: Xform, b: Xform) -> Xform {
    var out: Xform;
    out.p = a.p + quat_rotate(a.r, b.p);
    out.r = normalize(quat_mul(a.r, b.r));
    return out;
}

// Shortest-arc SO(3) log map of q_ee * conj(q_target) in radians.
fn rot_error_vec(q_ee: vec4<f32>, q_target: vec4<f32>) -> vec3<f32> {
    var q_err = quat_mul(q_ee, quat_conj(q_target));
    if (q_err.w < 0.0) {
        q_err = -q_err;
    }
    let v = q_err.xyz;
    let v_len = length(v);
    if (v_len < 1.0e-7) {
        return 2.0 * v;
    }
    let angle = 2.0 * atan2(v_len, max(q_err.w, 0.0));
    return v * (angle / v_len);
}

// Van der Corput / Halton radical inverse in integer base.
fn halton(index_in: u32, base: u32) -> f32 {
    var f = 1.0;
    var r = 0.0;
    var i = index_in;
    let bf = f32(base);
    loop {
        if (i == 0u) { break; }
        f = f / bf;
        r = r + f * f32(i % base);
        i = i / base;
    }
    return r;
}

fn halton_prime(dim: u32) -> u32 {
    switch (dim) {
        case 0u: { return 2u; }
        case 1u: { return 3u; }
        case 2u: { return 5u; }
        case 3u: { return 7u; }
        case 4u: { return 11u; }
        case 5u: { return 13u; }
        case 6u: { return 17u; }
        case 7u: { return 19u; }
        case 8u: { return 23u; }
        case 9u: { return 29u; }
        case 10u: { return 31u; }
        case 11u: { return 37u; }
        case 12u: { return 41u; }
        case 13u: { return 43u; }
        case 14u: { return 47u; }
        default: { return 53u; }
    }
}

fn tri_idx(r: u32, c: u32) -> u32 {
    return (r * (r + 1u)) / 2u + c;
}

fn eval_chain_fk(
    base_pos: vec3<f32>,
    base_rot: vec4<f32>,
    ee_local: vec3<f32>,
    chain_off: u32,
    n_dofs: u32,
    q: ptr<function, array<f32, 16>>,
) -> FkState {
    var st: FkState;
    var cur = Xform(base_pos, base_rot);
    for (var k = 0u; k < n_dofs; k = k + 1u) {
        let j = joints[chain_off + k];
        let xp = Xform(j.x_p_pos.xyz, j.x_p_rot);
        let jframe = xform_compose(cur, xp);
        let axis_local = j.axis_type.xyz;
        st.joint_pos[k] = jframe.p;
        st.joint_ax[k] = quat_rotate(jframe.r, axis_local);

        var loc: Xform;
        if (j.axis_type.w > 0.5) {
            loc = Xform(vec3<f32>(0.0), quat_from_axis_angle(axis_local, (*q)[k]));
        } else {
            loc = Xform(axis_local * (*q)[k], vec4<f32>(0.0, 0.0, 0.0, 1.0));
        }
        let after_j = xform_compose(jframe, loc);
        let xc_inv = Xform(j.x_c_inv_pos.xyz, j.x_c_inv_rot);
        cur = xform_compose(after_j, xc_inv);
        st.link_pos[k] = cur.p;
        st.link_rot[k] = cur.r;
    }
    st.ee_pos = cur.p + quat_rotate(cur.r, ee_local);
    st.ee_rot = cur.r;
    return st;
}

fn eval_cost(
    q_desc: GpuIkQuery,
    n_dofs: u32,
    fk: ptr<function, FkState>,
    q: ptr<function, array<f32, 16>>,
    q_nom: ptr<function, array<f32, 16>>,
) -> vec4<f32> {
    let w_p = q_desc.base_pos.w;
    let w_r = q_desc.target_pos.w;
    let w_post = q_desc.ee_local.w;
    let w_sph = q_desc.params1.w;

    let dp = (*fk).ee_pos - q_desc.target_pos.xyz;
    let pos_err = length(dp);
    var cost = 0.5 * w_p * w_p * dot(dp, dp);

    var rot_err = 0.0;
    if (w_r > 0.0) {
        let er = rot_error_vec((*fk).ee_rot, q_desc.target_rot);
        rot_err = length(er);
        cost = cost + 0.5 * w_r * w_r * dot(er, er);
    }

    if (w_post > 0.0) {
        let wp2 = 0.5 * w_post * w_post;
        for (var i = 0u; i < n_dofs; i = i + 1u) {
            let dq = (*q)[i] - (*q_nom)[i];
            cost = cost + wp2 * dq * dq;
        }
    }

    let s_off = q_desc.counts.z;
    let s_cnt = min(q_desc.counts.w, MAX_SPHERES);
    var max_viol = 0.0;
    if (w_sph > 0.0 && s_cnt > 0u) {
        let ws2 = 0.5 * w_sph * w_sph;
        for (var si = 0u; si < s_cnt; si = si + 1u) {
            let sp = spheres[s_off + si];
            let lidx = min(u32(sp.point_link.w + 0.5), n_dofs - 1u);
            let p_world = (*fk).link_pos[lidx] + quat_rotate((*fk).link_rot[lidx], sp.point_link.xyz);
            let dist = length(p_world - sp.center_rad.xyz);
            let viol = max(sp.center_rad.w - dist, 0.0);
            max_viol = max(max_viol, viol);
            cost = cost + ws2 * viol * viol;
        }
    }

    return vec4<f32>(pos_err, rot_err, cost, max_viol);
}

// In-place Cholesky factorization and solve on packed lower triangle L*L^T*x = b.
fn cholesky_solve(
    n: u32,
    h_in: ptr<function, array<f32, 136>>,
    b: ptr<function, array<f32, 16>>,
    x_out: ptr<function, array<f32, 16>>,
) -> bool {
    var l: array<f32, 136>;
    for (var i = 0u; i < n; i = i + 1u) {
        for (var j = 0u; j <= i; j = j + 1u) {
            var sum = (*h_in)[tri_idx(i, j)];
            for (var k = 0u; k < j; k = k + 1u) {
                sum = sum - l[tri_idx(i, k)] * l[tri_idx(j, k)];
            }
            if (i == j) {
                if (sum <= 1.0e-12 || !(sum == sum)) {
                    return false;
                }
                l[tri_idx(i, j)] = sqrt(sum);
            } else {
                l[tri_idx(i, j)] = sum / l[tri_idx(j, j)];
            }
        }
    }
    var y: array<f32, 16>;
    for (var i = 0u; i < n; i = i + 1u) {
        var sum = (*b)[i];
        for (var k = 0u; k < i; k = k + 1u) {
            sum = sum - l[tri_idx(i, k)] * y[k];
        }
        y[i] = sum / l[tri_idx(i, i)];
    }
    for (var ii = 0u; ii < n; ii = ii + 1u) {
        let i = n - 1u - ii;
        var sum = y[i];
        for (var k = i + 1u; k < n; k = k + 1u) {
            sum = sum - l[tri_idx(k, i)] * (*x_out)[k];
        }
        (*x_out)[i] = sum / l[tri_idx(i, i)];
    }
    return true;
}

@compute @workgroup_size(64)
fn ik_solve_candidates(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    let total = uniforms.query_count * uniforms.seeds_per_query;
    if (cid >= total) { return; }

    let qid = cid / uniforms.seeds_per_query;
    let sid = cid % uniforms.seeds_per_query;
    let qd = queries[qid];
    let chain_off = qd.counts.x;
    let n_dofs = min(qd.counts.y, MAX_DOFS);
    if (n_dofs == 0u) { return; }

    let enforce_lim = qd.params1.z > 0.5;
    let w_p = qd.base_pos.w;
    let w_r = qd.target_pos.w;
    let w_post = qd.ee_local.w;
    let w_sph = qd.params1.w;
    let pos_tol = qd.params0.w;
    let rot_tol = qd.params1.x;
    let step_tol = qd.params1.y;

    var lo: array<f32, 16>;
    var hi: array<f32, 16>;
    var q: array<f32, 16>;
    var q_nom: array<f32, 16>;

    let seed_base_q0 = qid * MAX_DOFS;
    let seed_base_cid = cid * MAX_DOFS;
    for (var i = 0u; i < n_dofs; i = i + 1u) {
        let j = joints[chain_off + i];
        lo[i] = j.x_p_pos.w;
        hi[i] = j.x_c_inv_pos.w;
        q_nom[i] = seed_q[seed_base_q0 + i];
        if (uniforms.use_halton != 0u && sid > 0u) {
            let h = halton(sid + uniforms.halton_offset, halton_prime(i));
            let span_lo = max(lo[i], -3.14159265);
            let span_hi = min(hi[i], 3.14159265);
            q[i] = span_lo + h * (span_hi - span_lo);
        } else {
            let idx = select(seed_base_cid + i, seed_base_q0 + i, uniforms.use_halton != 0u);
            q[i] = seed_q[idx];
        }
        if (enforce_lim) {
            q[i] = clamp(q[i], lo[i], hi[i]);
        }
    }

    var fk = eval_chain_fk(qd.base_pos.xyz, qd.base_rot, qd.ee_local.xyz, chain_off, n_dofs, &q);

    // Stage 1: Orientation-aware Greedy Coordinate Descent (HJCD) warm-start.
    for (var sweep = 0u; sweep < uniforms.hjcd_sweeps; sweep = sweep + 1u) {
        for (var kk = 0u; kk < n_dofs; kk = kk + 1u) {
            let k = n_dofs - 1u - kk;
            let j = joints[chain_off + k];
            let a = fk.joint_ax[k];
            if (j.axis_type.w > 0.5) {
                var c_acc = 0.0;
                var s_acc = 0.0;
                if (w_p > 0.0) {
                    let wp2 = w_p * w_p;
                    let r = fk.ee_pos - fk.joint_pos[k];
                    let t = qd.target_pos.xyz - fk.joint_pos[k];
                    let rp = r - dot(r, a) * a;
                    let tp = t - dot(t, a) * a;
                    c_acc = c_acc + wp2 * dot(rp, tp);
                    s_acc = s_acc + wp2 * dot(a, cross(rp, tp));
                }
                if (w_r > 0.0) {
                    let wr2 = w_r * w_r;
                    let q_delta = quat_mul(qd.target_rot, quat_conj(fk.ee_rot));
                    let wd = q_delta.w;
                    let sd = dot(a, q_delta.xyz);
                    c_acc = c_acc + 2.0 * wr2 * (wd * wd - sd * sd);
                    s_acc = s_acc + 4.0 * wr2 * (wd * sd);
                }
                if (abs(c_acc) + abs(s_acc) > 1.0e-10) {
                    let dtheta = atan2(s_acc, c_acc);
                    var q_new = q[k] + dtheta;
                    if (enforce_lim) {
                        q_new = clamp(q_new, lo[k], hi[k]);
                    }
                    q[k] = q_new;
                    fk = eval_chain_fk(qd.base_pos.xyz, qd.base_rot, qd.ee_local.xyz, chain_off, n_dofs, &q);
                }
            } else {
                if (w_p > 0.0) {
                    let dd = dot(qd.target_pos.xyz - fk.ee_pos, a);
                    var q_new = q[k] + dd;
                    if (enforce_lim) {
                        q_new = clamp(q_new, lo[k], hi[k]);
                    }
                    q[k] = q_new;
                    fk = eval_chain_fk(qd.base_pos.xyz, qd.base_rot, qd.ee_local.xyz, chain_off, n_dofs, &q);
                }
            }
        }
    }

    // Stage 2: Projected Levenberg-Marquardt polish.
    var metrics = eval_cost(qd, n_dofs, &fk, &q, &q_nom);
    var damping = qd.params0.x;
    var converged = (metrics.x <= pos_tol) && (w_r <= 0.0 || metrics.y <= rot_tol) && (metrics.w <= 1.0e-4);
    var iters_used = 0u;

    let tri_count = (n_dofs * (n_dofs + 1u)) / 2u;
    let s_off = qd.counts.z;
    let s_cnt = min(qd.counts.w, MAX_SPHERES);

    for (var it = 0u; it < uniforms.max_iter; it = it + 1u) {
        if (converged) { break; }
        iters_used = it + 1u;

        // Build per-DOF linear and angular Jacobian columns directly in registers.
        var j_lin: array<vec3<f32>, 16>;
        var j_ang: array<vec3<f32>, 16>;
        for (var k = 0u; k < n_dofs; k = k + 1u) {
            let a = fk.joint_ax[k];
            if (joints[chain_off + k].axis_type.w > 0.5) {
                j_lin[k] = cross(a, fk.ee_pos - fk.joint_pos[k]);
                j_ang[k] = a;
            } else {
                j_lin[k] = a;
                j_ang[k] = vec3<f32>(0.0);
            }
        }

        // Accumulate normal equations H = J^T J + lambda I, g = -J^T e.
        var h_mat: array<f32, 136>;
        var g_vec: array<f32, 16>;
        for (var i = 0u; i < tri_count; i = i + 1u) { h_mat[i] = 0.0; }
        for (var i = 0u; i < n_dofs; i = i + 1u) { g_vec[i] = 0.0; }

        let e_pos = fk.ee_pos - qd.target_pos.xyz;
        let wp2 = w_p * w_p;
        if (w_p > 0.0) {
            for (var i = 0u; i < n_dofs; i = i + 1u) {
                let ji = j_lin[i];
                g_vec[i] = g_vec[i] - wp2 * dot(ji, e_pos);
                for (var k = 0u; k <= i; k = k + 1u) {
                    let idx = tri_idx(i, k);
                    h_mat[idx] = h_mat[idx] + wp2 * dot(ji, j_lin[k]);
                }
            }
        }

        if (w_r > 0.0) {
            let e_rot = rot_error_vec(fk.ee_rot, qd.target_rot);
            let wr2 = w_r * w_r;
            for (var i = 0u; i < n_dofs; i = i + 1u) {
                let ji = j_ang[i];
                g_vec[i] = g_vec[i] - wr2 * dot(ji, e_rot);
                for (var k = 0u; k <= i; k = k + 1u) {
                    let idx = tri_idx(i, k);
                    h_mat[idx] = h_mat[idx] + wr2 * dot(ji, j_ang[k]);
                }
            }
        }

        if (w_sph > 0.0 && s_cnt > 0u) {
            let ws2 = w_sph * w_sph;
            for (var si = 0u; si < s_cnt; si = si + 1u) {
                let sp = spheres[s_off + si];
                let lidx = min(u32(sp.point_link.w + 0.5), n_dofs - 1u);
                let p_world = fk.link_pos[lidx] + quat_rotate(fk.link_rot[lidx], sp.point_link.xyz);
                let d_vec = p_world - sp.center_rad.xyz;
                let dist = length(d_vec);
                let viol = sp.center_rad.w - dist;
                if (dist > 1.0e-7 && viol > 0.0) {
                    let dir = d_vec / dist;
                    var row_j: array<f32, 16>;
                    for (var k = 0u; k < n_dofs; k = k + 1u) {
                        if (k <= lidx) {
                            let a = fk.joint_ax[k];
                            var jp: vec3<f32>;
                            if (joints[chain_off + k].axis_type.w > 0.5) {
                                jp = cross(a, p_world - fk.joint_pos[k]);
                            } else {
                                jp = a;
                            }
                            row_j[k] = -dot(dir, jp);
                        } else {
                            row_j[k] = 0.0;
                        }
                    }
                    for (var i = 0u; i <= lidx; i = i + 1u) {
                        g_vec[i] = g_vec[i] - ws2 * row_j[i] * viol;
                        for (var k = 0u; k <= i; k = k + 1u) {
                            let idx = tri_idx(i, k);
                            h_mat[idx] = h_mat[idx] + ws2 * row_j[i] * row_j[k];
                        }
                    }
                }
            }
        }

        let wpost2 = w_post * w_post;
        for (var i = 0u; i < n_dofs; i = i + 1u) {
            let d_idx = tri_idx(i, i);
            h_mat[d_idx] = h_mat[d_idx] + damping + wpost2;
            if (w_post > 0.0) {
                g_vec[i] = g_vec[i] - wpost2 * (q[i] - q_nom[i]);
            }
        }

        var dq: array<f32, 16>;
        if (!cholesky_solve(n_dofs, &h_mat, &g_vec, &dq)) {
            damping = damping * qd.params0.y;
            if (damping > 1.0e9) { break; }
            continue;
        }

        var dq_sq = 0.0;
        var q_trial: array<f32, 16>;
        for (var i = 0u; i < n_dofs; i = i + 1u) {
            var qt = q[i] + dq[i];
            if (enforce_lim) {
                qt = clamp(qt, lo[i], hi[i]);
            }
            let diff = qt - q[i];
            dq_sq = dq_sq + diff * diff;
            q_trial[i] = qt;
        }
        if (sqrt(dq_sq) < step_tol) {
            break;
        }

        var fk_trial = eval_chain_fk(qd.base_pos.xyz, qd.base_rot, qd.ee_local.xyz, chain_off, n_dofs, &q_trial);
        let m_trial = eval_cost(qd, n_dofs, &fk_trial, &q_trial, &q_nom);
        if (m_trial.z < metrics.z) {
            q = q_trial;
            fk = fk_trial;
            metrics = m_trial;
            damping = max(damping / qd.params0.z, 1.0e-9);
            converged = (metrics.x <= pos_tol) && (w_r <= 0.0 || metrics.y <= rot_tol) && (metrics.w <= 1.0e-4);
        } else {
            damping = damping * qd.params0.y;
            if (damping > 1.0e9) { break; }
        }
    }

    var res: GpuIkResult;
    for (var i = 0u; i < MAX_DOFS; i = i + 1u) {
        res.q[i] = select(0.0, q[i], i < n_dofs);
    }
    let conv_f = select(0.0, 1.0, converged);
    res.metrics = vec4<f32>(metrics.x, metrics.y, metrics.z, conv_f * 10000.0 + f32(iters_used));
    candidates[cid] = res;
}

@compute @workgroup_size(64)
fn ik_select_best(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qid = gid.x;
    if (qid >= uniforms.query_count) { return; }

    let base = qid * uniforms.seeds_per_query;
    var best = candidates[base];
    var best_cost = best.metrics.z;
    for (var s = 1u; s < uniforms.seeds_per_query; s = s + 1u) {
        let cand = candidates[base + s];
        if (cand.metrics.z < best_cost) {
            best = cand;
            best_cost = cand.metrics.z;
        }
    }
    best_out[qid] = best;
}
