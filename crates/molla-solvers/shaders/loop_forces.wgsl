struct Wrench { linear: vec4<f32>, angular: vec4<f32> }
struct Island { art_start: u32, art_count: u32, row_start: u32, row_count: u32, dofs: u32, scratch: u32, pad0: u32, pad1: u32 }
struct Art { local: u32, width: u32, mass: u32, pad: u32 }
struct Endpoint { local: u32, width: u32, jacobian: u32, pad: u32 }
struct Projection { parent: Endpoint, child: Endpoint }
struct Row { metadata: vec4<i32>, child_linear: vec4<f32>, child_angular: vec4<f32>,
    parent_linear: vec4<f32>, parent_angular: vec4<f32>, feedback: vec4<f32> }
struct Params { dt: f32, islands: u32, rows: u32, bodies: u32 }
@group(0) @binding(0) var<storage, read> islands: array<Island>;
@group(0) @binding(1) var<storage, read> arts: array<Art>;
@group(0) @binding(2) var<storage, read> projections: array<Projection>;
@group(0) @binding(3) var<storage, read> mass: array<f32>;
@group(0) @binding(4) var<storage, read> jacobians: array<f32>;
@group(0) @binding(5) var<storage, read> rows: array<Row>;
@group(0) @binding(6) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(7) var<storage, read_write> impulses: array<f32>;
@group(0) @binding(8) var<storage, read_write> row_wrenches: array<Wrench>;
@group(0) @binding(9) var<storage, read_write> body_forces: array<Wrench>;
@group(0) @binding(10) var<storage, read> incidence_offsets: array<u32>;
@group(0) @binding(11) var<storage, read> incidence_entries: array<vec2<u32>>;
@group(0) @binding(12) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(13) var<uniform> params: Params;
@group(0) @binding(14) var<storage, read> active_islands: array<u32>;
@group(0) @binding(15) var<storage, read_write> parent_wrenches: array<Wrench>;

fn finite(x: f32) -> bool { return abs(x) <= 3.402823e38; }
fn project(endpoint: Endpoint, column: u32, linear: vec3<f32>, angular: vec3<f32>) -> f32 {
    if column < endpoint.local || column >= endpoint.local+endpoint.width { return 0.0; }
    let offset = endpoint.jacobian+column-endpoint.local;
    let n = endpoint.width;
    return dot(linear,vec3<f32>(jacobians[offset],jacobians[offset+n],jacobians[offset+2u*n]))
        + dot(angular,vec3<f32>(jacobians[offset+3u*n],jacobians[offset+4u*n],jacobians[offset+5u*n]));
}
fn project_bound(endpoint: Endpoint, column: u32, linear: vec3<f32>, angular: vec3<f32>) -> f32 {
    if column < endpoint.local || column >= endpoint.local+endpoint.width { return 0.0; }
    let offset = endpoint.jacobian+column-endpoint.local;
    let n = endpoint.width;
    let j_lin = vec3<f32>(jacobians[offset],jacobians[offset+n],jacobians[offset+2u*n]);
    let j_ang = vec3<f32>(jacobians[offset+3u*n],jacobians[offset+4u*n],jacobians[offset+5u*n]);
    return length(linear)*length(j_lin) + length(angular)*length(j_ang);
}
fn assemble_mass(island: Island, offset: u32, scale: f32) {
    let n = island.dofs;
    for (var i = 0u; i < n*n; i++) { scratch[offset+i] = 0.0; }
    for (var a = 0u; a < island.art_count; a++) {
        let art = arts[island.art_start+a];
        for (var i = 0u; i < art.width; i++) {
            for (var j = 0u; j < art.width; j++) {
                scratch[offset+(art.local+i)*n+art.local+j] = mass[art.mass+i*art.width+j]/scale;
            }
        }
    }
}

fn project_pair(
    endpoint: Endpoint,
    column: u32,
    linear: vec3<f32>,
    angular: vec3<f32>,
    lin_len: f32,
    ang_len: f32,
) -> vec2<f32> {
    if column < endpoint.local || column >= endpoint.local+endpoint.width { return vec2<f32>(0.0, 0.0); }
    let offset = endpoint.jacobian+column-endpoint.local;
    let n = endpoint.width;
    let j_lin = vec3<f32>(jacobians[offset],jacobians[offset+n],jacobians[offset+2u*n]);
    let j_ang = vec3<f32>(jacobians[offset+3u*n],jacobians[offset+4u*n],jacobians[offset+5u*n]);
    return vec2<f32>(
        dot(linear, j_lin) + dot(angular, j_ang),
        lin_len * length(j_lin) + ang_len * length(j_ang),
    );
}

const WG_SOLVE_CAP: u32 = 3840u;
const WG_LANES: u32 = 32u;
var<workgroup> wg: array<f32, 3840>;
var<workgroup> wg_red: array<f32, 32>;
var<workgroup> wg_row_map: array<u32, 64>;
var<workgroup> wg_fail: u32;
var<workgroup> wg_scale_max: f32;
var<workgroup> wg_live_count: u32;
var<workgroup> wg_m_count: u32;

fn solve_loops_workgroup(island: Island, n: u32, r: u32, lane: u32) -> bool {
    let wg_factor = 0u;
    let wg_scale = wg_factor + n * n;
    let wg_tmp = wg_scale + n;
    if wg_tmp + 2u * n > WG_SOLVE_CAP { return false; }

    if lane == 0u {
        wg_fail = 0u;
        wg_scale_max = 0.0;
    }
    for (var i = lane; i < n * n; i += WG_LANES) {
        wg[wg_factor + i] = 0.0;
    }
    workgroupBarrier();

    for (var a = 0u; a < island.art_count; a++) {
        let art = arts[island.art_start + a];
        let ww = art.width * art.width;
        for (var idx = lane; idx < ww; idx += WG_LANES) {
            let i = idx / art.width;
            let j = idx - i * art.width;
            wg[wg_factor + (art.local + i) * n + art.local + j] = mass[art.mass + idx];
        }
    }
    workgroupBarrier();

    var local_max = 0.0;
    var local_bad = false;
    for (var i = lane; i < n * n; i += WG_LANES) {
        let value = wg[wg_factor + i];
        if !finite(value) { local_bad = true; }
        local_max = max(local_max, abs(value));
    }
    wg_red[lane] = local_max;
    if local_bad { wg_fail = 1u; }
    workgroupBarrier();
    if lane == 0u {
        var s = 0.0;
        for (var t = 0u; t < WG_LANES; t++) { s = max(s, wg_red[t]); }
        wg_scale_max = s;
    }
    workgroupBarrier();
    if wg_fail != 0u { return false; }
    let scale = wg_scale_max;

    if scale > 0.0 {
        var bad = false;
        for (var i = lane; i < n; i += WG_LANES) {
            let d = wg[wg_factor + i * n + i];
            if !finite(d) || d < 0.0 {
                bad = true;
            } else if d == 0.0 {
                for (var j = 0u; j < n; j++) {
                    if wg[wg_factor + i * n + j] != 0.0 || wg[wg_factor + j * n + i] != 0.0 {
                        bad = true;
                    }
                }
                wg[wg_scale + i] = 0.0;
            } else {
                wg[wg_scale + i] = sqrt(d);
            }
        }
        if bad { wg_fail = 1u; }
        workgroupBarrier();
        if wg_fail != 0u { return false; }

        // Normalize lower triangle A[i,j] /= si * sj in parallel across rows.
        for (var i = lane; i < n; i += WG_LANES) {
            let si = wg[wg_scale + i];
            if si == 0.0 {
                for (var j = 0u; j <= i; j++) { wg[wg_factor + i * n + j] = 0.0; }
            } else {
                let inv_si = 1.0 / si;
                for (var j = 0u; j <= i; j++) {
                    let sj = wg[wg_scale + j];
                    if sj == 0.0 {
                        wg[wg_factor + i * n + j] = 0.0;
                    } else {
                        wg[wg_factor + i * n + j] = wg[wg_factor + i * n + j] * inv_si / sj;
                    }
                }
            }
        }
        workgroupBarrier();

        // Warp-parallel right-looking Cholesky factorization of normalized M.
        for (var k = 0u; k < n; k++) {
            if lane == 0u {
                let sk = wg[wg_scale + k];
                if sk == 0.0 {
                    wg[wg_factor + k * n + k] = 0.0;
                } else {
                    let v = wg[wg_factor + k * n + k];
                    if v <= 1e-12 || !finite(v) {
                        wg_fail = 1u;
                    } else {
                        wg[wg_factor + k * n + k] = sqrt(v);
                    }
                }
            }
            workgroupBarrier();
            if wg_fail != 0u { return false; }
            let sk = wg[wg_scale + k];
            if sk > 0.0 {
                let inv_lkk = 1.0 / wg[wg_factor + k * n + k];
                for (var i = k + 1u + lane; i < n; i += WG_LANES) {
                    if wg[wg_scale + i] > 0.0 {
                        wg[wg_factor + i * n + k] *= inv_lkk;
                    } else {
                        wg[wg_factor + i * n + k] = 0.0;
                    }
                }
                workgroupBarrier();
                for (var i = k + 1u + lane; i < n; i += WG_LANES) {
                    if wg[wg_scale + i] > 0.0 {
                        let lik = wg[wg_factor + i * n + k];
                        for (var j = k + 1u; j <= i; j++) {
                            wg[wg_factor + i * n + j] = fma(-lik, wg[wg_factor + j * n + k], wg[wg_factor + i * n + j]);
                        }
                    }
                }
                workgroupBarrier();
            }
        }

        if lane == 0u {
            var row_bound = 0.0;
            var col_bound = 0.0;
            for (var i = 0u; i < n; i++) {
                if wg[wg_scale + i] == 0.0 { wg[wg_tmp + i] = 0.0; continue; }
                var bound = 1.0;
                for (var j = 0u; j < i; j++) { bound += abs(wg[wg_factor + i * n + j]) * wg[wg_tmp + j]; }
                wg[wg_tmp + i] = bound / wg[wg_factor + i * n + i];
                row_bound = max(row_bound, wg[wg_tmp + i]);
            }
            for (var k = n; k > 0u; k--) {
                let i = k - 1u;
                if wg[wg_scale + i] == 0.0 { wg[wg_tmp + n + i] = 0.0; continue; }
                var bound = 1.0;
                for (var j = i + 1u; j < n; j++) { bound += abs(wg[wg_factor + j * n + i]) * wg[wg_tmp + n + j]; }
                wg[wg_tmp + n + i] = bound / wg[wg_factor + i * n + i];
                col_bound = max(col_bound, wg[wg_tmp + n + i]);
            }
            if !finite(row_bound * col_bound) || row_bound * col_bound * f32(n) * 1e-12 >= 1.0 {
                wg_fail = 1u;
            }
        }
        workgroupBarrier();
        if wg_fail != 0u { return false; }
    }

    if lane == 0u {
        var lc = 0u;
        for (var i = 0u; i < r; i++) {
            if rows[island.row_start + i].metadata.w != 0 { lc += 1u; }
        }
        wg_live_count = lc;
    }
    workgroupBarrier();
    let live_count = wg_live_count;
    if live_count == 0u {
        for (var i = lane; i < r; i += WG_LANES) { impulses[island.row_start + i] = 0.0; }
        return true;
    }
    let wg_resp = wg_scale + n;
    let wg_gram = wg_resp + live_count * n;
    let wg_gf = wg_gram + live_count * live_count;
    let wg_rhs = wg_gf + live_count * live_count;
    let wg_lo = wg_rhs + live_count;
    let wg_hi = wg_lo + live_count;
    let wg_sol = wg_hi + live_count;
    let wg_ds = wg_sol + live_count;
    let wg_idx = wg_ds + live_count;
    let wg_work = wg_idx + live_count;
    if wg_work + live_count > WG_SOLVE_CAP || live_count > 64u { return false; }

    if lane == 0u {
        var p_fill = 0u;
        for (var i = 0u; i < r; i++) {
            let row_id = island.row_start + i;
            if rows[row_id].metadata.w == 0 {
                impulses[row_id] = 0.0;
            } else {
                wg[wg_idx + p_fill] = bitcast<f32>(i);
                p_fill += 1u;
            }
        }
    }
    workgroupBarrier();

    // All live rows project + forward-solve L^-1 D^-1/2 J_row in parallel across warp lanes!
    for (var p = lane; p < live_count; p += WG_LANES) {
        let i = bitcast<u32>(wg[wg_idx + p]);
        let row_id = island.row_start + i;
        let row = rows[row_id];
        let endpoints = projections[row_id];
        let cl_len = length(row.child_linear.xyz);
        let ca_len = length(row.child_angular.xyz);
        let pl_len = length(row.parent_linear.xyz);
        let pa_len = length(row.parent_angular.xyz);
        var inv_mass_scale = 0.0;
        let resp_base = wg_resp + p * n;
        for (var c = 0u; c < n; c++) {
            let pc = project_pair(endpoints.child, c, row.child_linear.xyz, row.child_angular.xyz, cl_len, ca_len);
            let pp = project_pair(endpoints.parent, c, row.parent_linear.xyz, row.parent_angular.xyz, pl_len, pa_len);
            var value = pc.x + pp.x;
            let bound = pc.y + pp.y;
            if scale > 0.0 {
                let sc = wg[wg_scale + c];
                if sc > 0.0 {
                    let diag_l = wg[wg_factor + c * n + c];
                    let ratio = bound / (sc * diag_l);
                    inv_mass_scale = fma(ratio, ratio, inv_mass_scale);
                    value = value / sc;
                    let fac_row = wg_factor + c * n;
                    for (var k = 0u; k < c; k++) { value = fma(-wg[fac_row + k], wg[resp_base + k], value); }
                    value /= diag_l;
                } else {
                    value = 0.0;
                }
            } else {
                value = 0.0;
            }
            wg[resp_base + c] = value;
        }
        wg[wg_work + p] = inv_mass_scale;
    }
    workgroupBarrier();

    // Parallel Gram matrix G = R * R^T (each lane computes its entire row p).
    for (var p = lane; p < live_count; p += WG_LANES) {
        let rp = wg_resp + p * n;
        let gp = wg_gram + p * live_count;
        for (var q = 0u; q < live_count; q++) {
            let rq = wg_resp + q * n;
            var value = 0.0;
            for (var c = 0u; c < n; c++) { value = fma(wg[rp + c], wg[rq + c], value); }
            wg[gp + q] = value;
        }
    }
    workgroupBarrier();

    // Parallel effective mass, compliance diagonal, RHS, and box bounds setup.
    var setup_bad = false;
    for (var p = lane; p < live_count; p += WG_LANES) {
        let i = bitcast<u32>(wg[wg_idx + p]);
        let row = rows[island.row_start + i];
        let inverse_mass = wg[wg_gram + p * live_count + p];
        let inverse_mass_floor = max(1e-14, 1e-9 * wg[wg_work + p]);
        var effective_mass = 0.0;
        if inverse_mass > inverse_mass_floor { effective_mass = 1.0 / inverse_mass; }
        var feedback_scale = 1.0;
        if row.feedback.w != 0.0 { feedback_scale = effective_mass; }
        let stiffness = row.feedback.x * feedback_scale;
        let damping = row.feedback.y * feedback_scale;
        let gain = params.dt * (damping + params.dt * stiffness);
        wg[wg_rhs + p] = 0.0;
        wg[wg_lo + p] = 0.0;
        wg[wg_hi + p] = 0.0;
        wg[wg_sol + p] = 0.0;
        if row.metadata.w == 2 {
            wg[wg_gram + p * live_count + p] += 1.0;
            wg[wg_lo + p] = row.parent_linear.w * params.dt;
            wg[wg_hi + p] = wg[wg_lo + p];
            wg[wg_sol + p] = wg[wg_lo + p];
        } else if gain > 0.0 && effective_mass > 0.0 {
            wg[wg_gram + p * live_count + p] += 1.0 / gain;
            wg[wg_rhs + p] = -row.child_angular.w
                + (damping * row.feedback.z - stiffness * row.child_linear.w) / (damping + params.dt * stiffness);
            wg[wg_lo + p] = row.parent_linear.w * params.dt;
            wg[wg_hi + p] = row.parent_angular.w * params.dt;
            if wg[wg_lo + p] == wg[wg_hi + p] {
                wg[wg_sol + p] = wg[wg_lo + p];
            }
        } else {
            wg[wg_gram + p * live_count + p] += 1.0;
        }
        if !finite(wg[wg_gram + p * live_count + p]) || !finite(wg[wg_rhs + p]) { setup_bad = true; }
    }
    if setup_bad { wg_fail = 1u; }
    workgroupBarrier();
    if wg_fail != 0u { return false; }

    if lane == 0u {
        var m = 0u;
        for (var p = 0u; p < live_count; p++) {
            if wg[wg_lo + p] != wg[wg_hi + p] {
                let sp = sqrt(max(wg[wg_gram + p * live_count + p], 0.0));
                if !(sp > 0.0) || !finite(sp) { wg_fail = 1u; }
                wg[wg_ds + m] = sp;
                wg_row_map[p] = m;
                m += 1u;
            } else {
                wg_row_map[p] = 0xffffffffu;
            }
        }
        wg_m_count = m;
    }
    workgroupBarrier();
    if wg_fail != 0u { return false; }
    let m = wg_m_count;

    if m > 0u {
        // Fill normalized free Gram submatrix in parallel across rows.
        for (var p = lane; p < live_count; p += WG_LANES) {
            let row_p = wg_row_map[p];
            if row_p == 0xffffffffu { continue; }
            let inv_sp = 1.0 / wg[wg_ds + row_p];
            for (var q = 0u; q <= p; q++) {
                let row_q = wg_row_map[q];
                if row_q == 0xffffffffu { continue; }
                wg[wg_gf + row_p * m + row_q] = wg[wg_gram + p * live_count + q] * inv_sp / wg[wg_ds + row_q];
            }
        }
        workgroupBarrier();

        // Warp-parallel right-looking Cholesky of m x m normalized Gram matrix.
        for (var k = 0u; k < m; k++) {
            if lane == 0u {
                let v = wg[wg_gf + k * m + k];
                if !(v > 1e-10) || !finite(v) {
                    wg_fail = 1u;
                } else {
                    wg[wg_gf + k * m + k] = sqrt(v);
                }
            }
            workgroupBarrier();
            if wg_fail != 0u { return false; }
            let inv_lkk = 1.0 / wg[wg_gf + k * m + k];
            for (var i = k + 1u + lane; i < m; i += WG_LANES) {
                wg[wg_gf + i * m + k] *= inv_lkk;
            }
            workgroupBarrier();
            for (var i = k + 1u + lane; i < m; i += WG_LANES) {
                let lik = wg[wg_gf + i * m + k];
                for (var j = k + 1u; j <= i; j++) {
                    wg[wg_gf + i * m + j] = fma(-lik, wg[wg_gf + j * m + k], wg[wg_gf + i * m + j]);
                }
            }
            workgroupBarrier();
        }

        // Parallel RHS assembly subtracting fixed rows.
        for (var p = lane; p < live_count; p += WG_LANES) {
            let row_p = wg_row_map[p];
            if row_p == 0xffffffffu { continue; }
            var b = wg[wg_rhs + p];
            for (var q = 0u; q < live_count; q++) {
                if wg_row_map[q] == 0xffffffffu { b = fma(-wg[wg_gram + p * live_count + q], wg[wg_sol + q], b); }
            }
            wg[wg_work + row_p] = b / wg[wg_ds + row_p];
        }
        workgroupBarrier();

        // Forward + backward triangular solve on small m x m factor (lane 0).
        if lane == 0u {
            for (var r0 = 0u; r0 < m; r0++) {
                var z = wg[wg_work + r0];
                for (var k = 0u; k < r0; k++) { z = fma(-wg[wg_gf + r0 * m + k], wg[wg_work + k], z); }
                wg[wg_work + r0] = z / wg[wg_gf + r0 * m + r0];
            }
            for (var step = 0u; step < m; step++) {
                let k = m - step - 1u;
                var y = wg[wg_work + k];
                for (var j = k + 1u; j < m; j++) { y = fma(-wg[wg_gf + j * m + k], wg[wg_work + j], y); }
                wg[wg_work + k] = y / wg[wg_gf + k * m + k];
            }
        }
        workgroupBarrier();

        var sol_bad = false;
        for (var p = lane; p < live_count; p += WG_LANES) {
            let row_p = wg_row_map[p];
            if row_p == 0xffffffffu { continue; }
            let x = wg[wg_work + row_p] / wg[wg_ds + row_p];
            if !finite(x) { sol_bad = true; }
            wg[wg_sol + p] = x;
        }
        if sol_bad { wg_fail = 1u; }
        workgroupBarrier();
        if wg_fail != 0u { return false; }

        // 1 iterative refinement pass: parallel residual computation.
        for (var p = lane; p < live_count; p += WG_LANES) {
            let row_p = wg_row_map[p];
            if row_p == 0xffffffffu { continue; }
            var res = wg[wg_rhs + p];
            let gp = wg_gram + p * live_count;
            for (var q = 0u; q < live_count; q++) { res = fma(-wg[gp + q], wg[wg_sol + q], res); }
            wg[wg_work + row_p] = res / wg[wg_ds + row_p];
        }
        workgroupBarrier();

        if lane == 0u {
            for (var r0 = 0u; r0 < m; r0++) {
                var z = wg[wg_work + r0];
                for (var k = 0u; k < r0; k++) { z = fma(-wg[wg_gf + r0 * m + k], wg[wg_work + k], z); }
                wg[wg_work + r0] = z / wg[wg_gf + r0 * m + r0];
            }
            for (var step = 0u; step < m; step++) {
                let k = m - step - 1u;
                var y = wg[wg_work + k];
                for (var j = k + 1u; j < m; j++) { y = fma(-wg[wg_gf + j * m + k], wg[wg_work + j], y); }
                wg[wg_work + k] = y / wg[wg_gf + k * m + k];
            }
        }
        workgroupBarrier();

        var ref_bad = false;
        for (var p = lane; p < live_count; p += WG_LANES) {
            let row_p = wg_row_map[p];
            if row_p == 0xffffffffu { continue; }
            let x = wg[wg_sol + p] + wg[wg_work + row_p] / wg[wg_ds + row_p];
            if !finite(x) || x < wg[wg_lo + p] || x > wg[wg_hi + p] { ref_bad = true; }
            wg[wg_sol + p] = x;
        }
        if ref_bad { wg_fail = 1u; }
        workgroupBarrier();
        if wg_fail != 0u { return false; }

        var check_bad = false;
        for (var p = lane; p < live_count; p += WG_LANES) {
            if wg_row_map[p] == 0xffffffffu { continue; }
            var residual = -wg[wg_rhs + p];
            var row_mag = abs(wg[wg_rhs + p]);
            let gp = wg_gram + p * live_count;
            for (var q = 0u; q < live_count; q++) {
                let term = wg[gp + q] * wg[wg_sol + q];
                residual += term;
                row_mag += abs(term);
            }
            let tol = max(2e-7 * (1.0 + abs(wg[wg_rhs + p])), 64.0 * 1.1920929e-7 * row_mag);
            if !finite(residual) || abs(residual) > tol { check_bad = true; }
        }
        if check_bad { wg_fail = 1u; }
        workgroupBarrier();
        if wg_fail != 0u { return false; }
    }

    for (var p = lane; p < live_count; p += WG_LANES) {
        let i = bitcast<u32>(wg[wg_idx + p]);
        impulses[island.row_start + i] = wg[wg_sol + p];
    }
    return true;
}

@compute @workgroup_size(32)
fn solve_loops_wg(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let island_id = wid.x;
    if island_id >= params.islands || atomicLoad(&status) != 0u || active_islands[island_id] == 0u { return; }
    let island = islands[island_id];
    let n = island.dofs;
    let r = island.row_count;
    let ok = solve_loops_workgroup(island, n, r, lane);
    if lane == 0u && (n > 0u || r > 0u) {
        scratch[island.scratch] = select(0.0, 1.0, ok);
    }
}

@compute @workgroup_size(64)
fn solve_loops(@builtin(global_invocation_id) id: vec3<u32>) {
    let island_id = id.x;
    if island_id >= params.islands || atomicLoad(&status) != 0u || active_islands[island_id] == 0u { return; }
    let island = islands[island_id];
    let n = island.dofs;
    let r = island.row_count;
    if (n > 0u || r > 0u) && scratch[island.scratch] == 1.0 { return; }
    let factor = island.scratch;
    let eigenvectors = factor+n*n;
    let projected = eigenvectors+n*n;
    let response = projected+r*n;
    let gram = response+r*n;
    let rhs = gram+r*r;
    let lower = rhs+r;
    let upper = lower+r;
    let solution = upper+r;
    let gram_factor = solution+r;
    let diag_scale = gram_factor+r*r;
    let active_idx = diag_scale+r;
    let work = active_idx+r;
    assemble_mass(island,factor,1.0);
    var scale = 0.0;
    for (var i = 0u; i < n*n; i++) {
        let value = scratch[factor+i];
        if !finite(value) { atomicOr(&status,32768u); return; }
        scale = max(scale,abs(value));
    }
    var spectral = false;
    var spectral_floor = 0.0;
    if scale > 0.0 {
        for (var i = 0u; i < n; i++) {
            let d = scratch[factor+i*n+i];
            if !finite(d) || d < 0.0 { spectral = true; break; }
            if d == 0.0 {
                // Locked DOF: verify row/col is zero so Cholesky can safely skip it
                // instead of falling back to 48-sweep Jacobi eigendecomposition.
                for (var j = 0u; j < n; j++) {
                    if scratch[factor+i*n+j] != 0.0 || scratch[factor+j*n+i] != 0.0 {
                        spectral = true;
                        break;
                    }
                }
                if spectral { break; }
                scratch[eigenvectors+i] = 0.0;
            } else {
                scratch[eigenvectors+i] = sqrt(d);
            }
        }
        if !spectral {
            for (var i = 0u; i < n; i++) {
                let si = scratch[eigenvectors+i];
                if si == 0.0 {
                    for (var j = 0u; j <= i; j++) { scratch[factor+i*n+j] = 0.0; }
                    continue;
                }
                for (var j = 0u; j <= i; j++) {
                    let sj = scratch[eigenvectors+j];
                    if sj == 0.0 {
                        scratch[factor+i*n+j] = 0.0;
                        continue;
                    }
                    var value = scratch[factor+i*n+j]/(si*sj);
                    for (var k = 0u; k < j; k++) { value -= scratch[factor+i*n+k]*scratch[factor+j*n+k]; }
                    if i == j {
                        if value <= 1e-12 || !finite(value) { spectral = true; break; }
                        scratch[factor+i*n+j] = sqrt(value);
                    } else { scratch[factor+i*n+j] = value/scratch[factor+j*n+j]; }
                }
                if spectral { break; }
            }
        }
        if !spectral {
            var row_bound = 0.0;
            var column_bound = 0.0;
            for (var i = 0u; i < n; i++) {
                if scratch[eigenvectors+i] == 0.0 {
                    scratch[projected+i] = 0.0;
                    continue;
                }
                var bound = 1.0;
                for (var j = 0u; j < i; j++) { bound += abs(scratch[factor+i*n+j])*scratch[projected+j]; }
                scratch[projected+i] = bound/scratch[factor+i*n+i];
                row_bound = max(row_bound,scratch[projected+i]);
            }
            for (var k = n; k > 0u; k--) {
                let i = k-1u;
                if scratch[eigenvectors+i] == 0.0 {
                    scratch[response+i] = 0.0;
                    continue;
                }
                var bound = 1.0;
                for (var j = i+1u; j < n; j++) { bound += abs(scratch[factor+j*n+i])*scratch[response+j]; }
                scratch[response+i] = bound/scratch[factor+i*n+i];
                column_bound = max(column_bound,scratch[response+i]);
            }
            spectral = !finite(row_bound*column_bound) || row_bound*column_bound*f32(n)*1e-12 >= 1.0;
        }
        if spectral {
            assemble_mass(island,factor,scale);
            for (var i = 0u; i < n; i++) {
                for (var j = 0u; j < n; j++) { scratch[eigenvectors+i*n+j] = select(0.0,1.0,i==j); }
            }
            let jacobi_sweeps = select(48u, 12u, n > 48u);
            for (var sweep = 0u; sweep < jacobi_sweeps; sweep++) {
                var changed = false;
                for (var p = 0u; p < n; p++) {
                    for (var q = p+1u; q < n; q++) {
                        let cross = scratch[factor+p*n+q];
                        if abs(cross) <= 1e-12 { continue; }
                        changed = true;
                        let tau = (scratch[factor+q*n+q]-scratch[factor+p*n+p])/(2.0*cross);
                        var tangent = 0.5/tau;
                        if abs(tau) < 1e10 { tangent = select(-1.0,1.0,tau>=0.0)/(abs(tau)+sqrt(1.0+tau*tau)); }
                        let cosine = inverseSqrt(1.0+tangent*tangent);
                        let sine = tangent*cosine;
                        scratch[factor+p*n+p] -= tangent*cross;
                        scratch[factor+q*n+q] += tangent*cross;
                        scratch[factor+p*n+q] = 0.0;
                        scratch[factor+q*n+p] = 0.0;
                        for (var k = 0u; k < n; k++) {
                            if k != p && k != q {
                                let kp = scratch[factor+k*n+p];
                                let kq = scratch[factor+k*n+q];
                                let vp = cosine*kp-sine*kq;
                                let vq = sine*kp+cosine*kq;
                                scratch[factor+k*n+p] = vp; scratch[factor+p*n+k] = vp;
                                scratch[factor+k*n+q] = vq; scratch[factor+q*n+k] = vq;
                            }
                            let kp = scratch[eigenvectors+k*n+p];
                            let kq = scratch[eigenvectors+k*n+q];
                            scratch[eigenvectors+k*n+p] = cosine*kp-sine*kq;
                            scratch[eigenvectors+k*n+q] = sine*kp+cosine*kq;
                        }
                    }
                }
                if !changed { break; }
            }
            var peak = 0.0;
            for (var i = 0u; i < n; i++) { peak = max(peak,scratch[factor+i*n+i]); }
            spectral_floor = peak*1e-12;
            for (var i = 0u; i < n; i++) {
                if scratch[factor+i*n+i] < -peak*1e-5 { atomicOr(&status,32768u); return; }
                for (var j = i+1u; j < n; j++) {
                    if abs(scratch[factor+i*n+j]) > peak*1e-6 { atomicOr(&status,32768u); return; }
                }
            }
        }
    }
    var live_count = 0u;
    for (var i = 0u; i < r; i++) {
        let row_id = island.row_start+i;
        let row = rows[row_id];
        if row.metadata.w == 0 {
            scratch[rhs+i] = 0.0;
            scratch[lower+i] = 0.0;
            scratch[upper+i] = 0.0;
            scratch[solution+i] = 0.0;
            continue;
        }
        scratch[active_idx+live_count] = bitcast<f32>(i);
        let endpoints = projections[row_id];
        var inv_mass_scale = 0.0;
        for (var c = 0u; c < n; c++) {
            let value = project(endpoints.child,c,row.child_linear.xyz,row.child_angular.xyz)
                + project(endpoints.parent,c,row.parent_linear.xyz,row.parent_angular.xyz);
            scratch[projected+i*n+c] = value;
            let bound = project_bound(endpoints.child,c,row.child_linear.xyz,row.child_angular.xyz)
                + project_bound(endpoints.parent,c,row.parent_linear.xyz,row.parent_angular.xyz);
            if scale > 0.0 {
                if spectral {
                    let eigenvalue = scratch[factor+c*n+c];
                    if eigenvalue > spectral_floor {
                        inv_mass_scale += (bound * bound) / (scale * eigenvalue);
                    }
                } else {
                    let sc = scratch[eigenvectors+c];
                    if sc > 0.0 {
                        let ratio = bound / (sc * scratch[factor+c*n+c]);
                        inv_mass_scale += ratio * ratio;
                    }
                }
            }
        }
        scratch[work+live_count] = inv_mass_scale;
        live_count += 1u;
        for (var c = 0u; c < n; c++) {
            var value = 0.0;
            if scale > 0.0 {
                if spectral {
                    let eigenvalue = scratch[factor+c*n+c];
                    if eigenvalue > spectral_floor {
                        for (var k = 0u; k < n; k++) { value += scratch[eigenvectors+k*n+c]*scratch[projected+i*n+k]; }
                        value /= sqrt(scale)*sqrt(eigenvalue);
                    }
                } else {
                    let sc = scratch[eigenvectors+c];
                    if sc > 0.0 {
                        value = scratch[projected+i*n+c]/sc;
                        for (var k = 0u; k < c; k++) { value -= scratch[factor+c*n+k]*scratch[response+i*n+k]; }
                        value /= scratch[factor+c*n+c];
                    }
                }
            }
            scratch[response+i*n+c] = value;
        }
    }
    for (var p = 0u; p < live_count; p++) {
        let ia = bitcast<u32>(scratch[active_idx+p]);
        for (var q = p; q < live_count; q++) {
            let ib = bitcast<u32>(scratch[active_idx+q]);
            var value = 0.0;
            for (var c = 0u; c < n; c++) { value += scratch[response+ia*n+c]*scratch[response+ib*n+c]; }
            scratch[gram+ia*r+ib] = value;
            scratch[gram+ib*r+ia] = value;
        }
    }
    var free_count = 0u;
    for (var p = 0u; p < live_count; p++) {
        let i = bitcast<u32>(scratch[active_idx+p]);
        let row = rows[island.row_start+i];
        let inverse_mass = scratch[gram+i*r+i];
        let inverse_mass_floor = max(1e-14, 1e-9 * scratch[work+p]);
        var effective_mass = 0.0;
        if inverse_mass > inverse_mass_floor { effective_mass = 1.0/inverse_mass; }
        var feedback_scale = 1.0;
        if row.feedback.w != 0.0 { feedback_scale = effective_mass; }
        let stiffness = row.feedback.x*feedback_scale;
        let damping = row.feedback.y*feedback_scale;
        let gain = params.dt*(damping+params.dt*stiffness);
        scratch[rhs+i] = 0.0;
        scratch[lower+i] = 0.0;
        scratch[upper+i] = 0.0;
        scratch[solution+i] = 0.0;
        if row.metadata.w == 2 {
            scratch[gram+i*r+i] += 1.0;
            scratch[lower+i] = row.parent_linear.w*params.dt;
            scratch[upper+i] = scratch[lower+i];
            scratch[solution+i] = scratch[lower+i];
        } else if gain > 0.0 && effective_mass > 0.0 {
            scratch[gram+i*r+i] += 1.0/gain;
            scratch[rhs+i] = -row.child_angular.w
                + (damping*row.feedback.z-stiffness*row.child_linear.w)/(damping+params.dt*stiffness);
            scratch[lower+i] = row.parent_linear.w*params.dt;
            scratch[upper+i] = row.parent_angular.w*params.dt;
            if scratch[lower+i] == scratch[upper+i] {
                scratch[solution+i] = scratch[lower+i];
            } else {
                free_count += 1u;
            }
        } else {
            scratch[gram+i*r+i] += 1.0;
        }
        if !finite(scratch[gram+i*r+i]) || !finite(scratch[rhs+i]) { atomicOr(&status,32768u); return; }
    }
    // Try direct diagonally-preconditioned Cholesky solve on free rows first.
    // Unconstrained compliant loop systems (e.g. closed kinematic linkages) are strictly
    // SPD and converge in a single direct solve to f32 machine precision instead of
    // spinning thousands of Gauss-Seidel sweeps.
    var chol_ok = false;
    var in_bounds = true;
    var gs_iters = 0u;
    var converged = free_count == 0u;
    if !converged {
        // Compact free row indices into work[0..free_count] temporarily, then build scaled Cholesky.
        var m = 0u;
        for (var p = 0u; p < live_count; p++) {
            let i = bitcast<u32>(scratch[active_idx+p]);
            if scratch[lower+i] != scratch[upper+i] {
                scratch[diag_scale+m] = sqrt(max(scratch[gram+i*r+i], 0.0));
                m += 1u;
            }
        }
        chol_ok = true;
        var row_p = 0u;
        for (var p = 0u; p < live_count; p++) {
            let ia = bitcast<u32>(scratch[active_idx+p]);
            if scratch[lower+ia] == scratch[upper+ia] { continue; }
            let sp = scratch[diag_scale+row_p];
            if !(sp > 0.0) || !finite(sp) { chol_ok = false; break; }
            var row_q = 0u;
            for (var q = 0u; q <= p; q++) {
                let ib = bitcast<u32>(scratch[active_idx+q]);
                if scratch[lower+ib] == scratch[upper+ib] { continue; }
                let sq = scratch[diag_scale+row_q];
                var v = scratch[gram+ia*r+ib]/(sp*sq);
                for (var k = 0u; k < row_q; k++) {
                    v -= scratch[gram_factor+row_p*m+k]*scratch[gram_factor+row_q*m+k];
                }
                if row_p == row_q {
                    if !(v > 1e-10) || !finite(v) { chol_ok = false; break; }
                    scratch[gram_factor+row_p*m+row_q] = sqrt(v);
                } else {
                    scratch[gram_factor+row_p*m+row_q] = v/scratch[gram_factor+row_q*m+row_q];
                }
                row_q += 1u;
            }
            if !chol_ok { break; }
            row_p += 1u;
        }
        if chol_ok {
            // Compute effective RHS on free rows subtracting any fixed (effort) rows.
            row_p = 0u;
            for (var p = 0u; p < live_count; p++) {
                let ia = bitcast<u32>(scratch[active_idx+p]);
                if scratch[lower+ia] == scratch[upper+ia] { continue; }
                var b = scratch[rhs+ia];
                for (var q = 0u; q < live_count; q++) {
                    let ib = bitcast<u32>(scratch[active_idx+q]);
                    if scratch[lower+ib] == scratch[upper+ib] {
                        b = fma(-scratch[gram+ia*r+ib], scratch[solution+ib], b);
                    }
                }
                var z = b/scratch[diag_scale+row_p];
                for (var k = 0u; k < row_p; k++) {
                    z -= scratch[gram_factor+row_p*m+k]*scratch[work+k];
                }
                scratch[work+row_p] = z/scratch[gram_factor+row_p*m+row_p];
                row_p += 1u;
            }
            for (var step = 0u; step < m; step++) {
                let k = m - step - 1u;
                var y = scratch[work+k];
                for (var j = k + 1u; j < m; j++) {
                    y -= scratch[gram_factor+j*m+k]*scratch[work+j];
                }
                scratch[work+k] = y/scratch[gram_factor+k*m+k];
            }
            // Write trial solution and run 1 iterative refinement step to eliminate f32 rounding drift.
            in_bounds = true;
            row_p = 0u;
            for (var p = 0u; p < live_count; p++) {
                let ia = bitcast<u32>(scratch[active_idx+p]);
                if scratch[lower+ia] == scratch[upper+ia] { continue; }
                let x = scratch[work+row_p]/scratch[diag_scale+row_p];
                if !finite(x) { chol_ok = false; break; }
                scratch[solution+ia] = x;
                row_p += 1u;
            }
            if chol_ok {
                row_p = 0u;
                for (var p = 0u; p < live_count; p++) {
                    let ia = bitcast<u32>(scratch[active_idx+p]);
                    if scratch[lower+ia] == scratch[upper+ia] { continue; }
                    var res = scratch[rhs+ia];
                    for (var q = 0u; q < live_count; q++) {
                        let ib = bitcast<u32>(scratch[active_idx+q]);
                        res = fma(-scratch[gram+ia*r+ib], scratch[solution+ib], res);
                    }
                    var z = res/scratch[diag_scale+row_p];
                    for (var k = 0u; k < row_p; k++) {
                        z -= scratch[gram_factor+row_p*m+k]*scratch[work+k];
                    }
                    scratch[work+row_p] = z/scratch[gram_factor+row_p*m+row_p];
                    row_p += 1u;
                }
                for (var step = 0u; step < m; step++) {
                    let k = m - step - 1u;
                    var y = scratch[work+k];
                    for (var j = k + 1u; j < m; j++) {
                        y -= scratch[gram_factor+j*m+k]*scratch[work+j];
                    }
                    scratch[work+k] = y/scratch[gram_factor+k*m+k];
                }
                row_p = 0u;
                for (var p = 0u; p < live_count; p++) {
                    let ia = bitcast<u32>(scratch[active_idx+p]);
                    if scratch[lower+ia] == scratch[upper+ia] { continue; }
                    let x = scratch[solution+ia] + scratch[work+row_p]/scratch[diag_scale+row_p];
                    if !finite(x) { chol_ok = false; break; }
                    if x < scratch[lower+ia] || x > scratch[upper+ia] { in_bounds = false; }
                    scratch[solution+ia] = clamp(x, scratch[lower+ia], scratch[upper+ia]);
                    row_p += 1u;
                }
            }
            if chol_ok && in_bounds {
                converged = true;
                for (var p = 0u; p < live_count; p++) {
                    let ia = bitcast<u32>(scratch[active_idx+p]);
                    if scratch[lower+ia] == scratch[upper+ia] { continue; }
                    var residual = -scratch[rhs+ia];
                    var row_mag = abs(scratch[rhs+ia]);
                    for (var q = 0u; q < live_count; q++) {
                        let ib = bitcast<u32>(scratch[active_idx+q]);
                        let term = scratch[gram+ia*r+ib]*scratch[solution+ib];
                        residual += term;
                        row_mag += abs(term);
                    }
                    let tolerance = max(2e-7*(1.0+abs(scratch[rhs+ia])), 64.0*1.1920929e-7*row_mag);
                    converged = converged && finite(residual) && abs(residual) <= tolerance;
                }
            } else if !chol_ok {
                for (var p = 0u; p < live_count; p++) {
                    let ia = bitcast<u32>(scratch[active_idx+p]);
                    if scratch[lower+ia] != scratch[upper+ia] { scratch[solution+ia] = 0.0; }
                }
            }
        }
    }
    if !converged {
        let max_gs = select(4096u, 512u, n > 48u);
        for (var iteration = 0u; iteration < max_gs; iteration++) {
            gs_iters = iteration + 1u;
            var settled = true;
            for (var p = 0u; p < live_count; p++) {
                let i = bitcast<u32>(scratch[active_idx+p]);
                if scratch[lower+i] == scratch[upper+i] { continue; }
                var residual = scratch[rhs+i];
                for (var q = 0u; q < live_count; q++) {
                    let j = bitcast<u32>(scratch[active_idx+q]);
                    residual = fma(-scratch[gram+i*r+j],scratch[solution+j],residual);
                }
                let previous = scratch[solution+i];
                let next = clamp(previous+residual/scratch[gram+i*r+i],scratch[lower+i],scratch[upper+i]);
                scratch[solution+i] = next;
                let update_scale = abs(next)+abs(scratch[rhs+i])/scratch[gram+i*r+i];
                settled = settled && abs(next-previous) <= 4e-7*update_scale+1e-30;
            }
            if settled && iteration >= 3u {
                converged = true;
                for (var p = 0u; p < live_count; p++) {
                    let i = bitcast<u32>(scratch[active_idx+p]);
                    if scratch[lower+i] == scratch[upper+i] { continue; }
                    var residual = -scratch[rhs+i];
                    var row_mag = abs(scratch[rhs+i]);
                    for (var q = 0u; q < live_count; q++) {
                        let j = bitcast<u32>(scratch[active_idx+q]);
                        let term = scratch[gram+i*r+j]*scratch[solution+j];
                        residual += term;
                        row_mag += abs(term);
                    }
                    let value = scratch[solution+i];
                    let tolerance = max(2e-7*(1.0+abs(scratch[rhs+i])), 64.0*1.1920929e-7*row_mag);
                    if value == scratch[lower+i] { residual = min(residual,0.0); }
                    else if value == scratch[upper+i] { residual = max(residual,0.0); }
                    converged = converged && finite(value) && finite(residual) && abs(residual) <= tolerance;
                }
                if converged { break; }
            }
        }
    }
    if !converged { atomicOr(&status,32768u); return; }
    for (var i = 0u; i < r; i++) { impulses[island.row_start+i] = scratch[solution+i]; }
}

@compute @workgroup_size(64)
fn publish_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.rows || atomicLoad(&status) != 0u { return; }
    let row = rows[id.x];
    let force = impulses[id.x]/params.dt;
    let linear = row.child_linear.xyz*force;
    let angular = row.child_angular.xyz*force;
    let parent_linear = row.parent_linear.xyz*force;
    let parent_angular = row.parent_angular.xyz*force;
    if !all(abs(linear) <= vec3<f32>(3.402823e38)) || !all(abs(angular) <= vec3<f32>(3.402823e38)) {
        atomicOr(&status,32768u); return;
    }
    row_wrenches[id.x] = Wrench(vec4<f32>(linear,0.0),vec4<f32>(angular,0.0));
    if !all(abs(parent_linear) <= vec3<f32>(3.402823e38)) || !all(abs(parent_angular) <= vec3<f32>(3.402823e38)) {
        atomicOr(&status,32768u); return;
    }
    parent_wrenches[id.x] = Wrench(vec4<f32>(parent_linear,0.0),vec4<f32>(parent_angular,0.0));
}

@compute @workgroup_size(64)
fn apply_loads(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.bodies || atomicLoad(&status) != 0u { return; }
    var load = body_forces[id.x];
    for (var entry = incidence_offsets[id.x]; entry < incidence_offsets[id.x+1u]; entry++) {
        let record = incidence_entries[entry];
        let row = rows[record.x];
        let force = impulses[record.x]/params.dt;
        if record.y == 0u {
            load.linear += vec4<f32>(row.parent_linear.xyz*force,0.0);
            load.angular += vec4<f32>(row.parent_angular.xyz*force,0.0);
        } else {
            load.linear += vec4<f32>(row.child_linear.xyz*force,0.0);
            load.angular += vec4<f32>(row.child_angular.xyz*force,0.0);
        }
    }
    if !all(abs(load.linear.xyz) <= vec3<f32>(3.402823e38)) || !all(abs(load.angular.xyz) <= vec3<f32>(3.402823e38)) {
        atomicOr(&status,32768u); return;
    }
    body_forces[id.x] = load;
}
