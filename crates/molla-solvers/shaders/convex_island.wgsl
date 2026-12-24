// Soft convex constraint solve, one workgroup per island:
// minimize 0.5 (a - a0)' M (a - a0) + sum s(J a - aref).
// M is block diagonal by dof tree; J is sparse (CSR plus a CSC index).
// Rows: vec4(aref, D, frictionloss, kind) with kind 0 equality, 1 friction
// loss, 2 unilateral, 3 elliptic cone row (evaluated per cone block).
// Method 0 is Newton with a dense Hessian, 1 is M^-1 preconditioned CG.

struct Params {
    islands: u32,
    iterations: u32,
    ls_iterations: u32,
    pad0: u32,
    tolerance: f32,
    ls_tolerance: f32,
    pad1: f32,
    pad2: f32,
}

struct Island {
    nv: u32,
    nefc: u32,
    ntree: u32,
    ncone: u32,
    mass: u32,
    jval: u32,
    qsmooth: u32,
    cone: u32,
    row_ptr: u32,
    cols: u32,
    csc_ptr: u32,
    csc: u32,
    dof_tree: u32,
    trees: u32,
    row_cone: u32,
    row: u32,
    qacc: u32,
    force: u32,
    scratch: u32,
    method: u32,
    scale: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

struct Work {
    h: u32,
    mfac: u32,
    grad: u32,
    dir: u32,
    mdir: u32,
    mad: u32,
    mgrad: u32,
    mold: u32,
    jar: u32,
    jd: u32,
    dq: u32,
    coneh: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> islands: array<Island>;
@group(0) @binding(2) var<storage, read> fdata: array<f32>;
@group(0) @binding(3) var<storage, read> udata: array<u32>;
@group(0) @binding(4) var<storage, read> rows: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> result: array<f32>;
@group(0) @binding(6) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(7) var<storage, read_write> stats: array<vec4<f32>>;

const LANES: u32 = 64u;
const TINY: f32 = 1e-30;
const KIND_CONE: f32 = 3.0;
const NOISE: f32 = 1e-6;

var<workgroup> red_a: array<f32, 64>;
var<workgroup> red_b: array<f32, 64>;
var<workgroup> wg_a: f32;
var<workgroup> wg_b: f32;
var<workgroup> wg_flag: u32;
var<workgroup> wg_island: Island;
var<workgroup> wg_col: array<f32, 512>;
var<workgroup> wg_idx: array<u32, 512>;
var<workgroup> wg_count: atomic<u32>;
var<private> isl: Island;
var<private> w: Work;

fn barrier_all() {
    storageBarrier();
    workgroupBarrier();
}

// Workgroup sums of `x` and `y`, uniform across the workgroup.
fn group_sum(lid: u32, x: f32, y: f32) -> vec2<f32> {
    red_a[lid] = x;
    red_b[lid] = y;
    workgroupBarrier();
    for (var s = LANES / 2u; s > 0u; s = s >> 1u) {
        if lid < s {
            red_a[lid] = red_a[lid] + red_a[lid + s];
            red_b[lid] = red_b[lid] + red_b[lid + s];
        }
        workgroupBarrier();
    }
    if lid == 0u {
        wg_a = red_a[0];
        wg_b = red_b[0];
    }
    let a = workgroupUniformLoad(&wg_a);
    let b = workgroupUniformLoad(&wg_b);
    return vec2<f32>(a, b);
}

// Workgroup OR of `flag`, uniform across the workgroup.
fn group_any(lid: u32, flag: bool) -> bool {
    if lid == 0u {
        wg_flag = 0u;
    }
    workgroupBarrier();
    if flag {
        wg_flag = 1u;
    }
    return workgroupUniformLoad(&wg_flag) != 0u;
}

// Force, curvature and cost of one scalar row at residual `x`.
fn row_eval(x: f32, d: f32, floss: f32, kind: f32) -> vec3<f32> {
    let quadratic = vec3<f32>(-d * x, d, 0.5 * d * x * x);
    if kind < 0.5 {
        return quadratic;
    }
    if kind < 1.5 {
        let r = 1.0 / d;
        let edge = r * floss;
        if x > edge {
            return vec3<f32>(-floss, 0.0, floss * x - 0.5 * r * floss * floss);
        }
        if x < -edge {
            return vec3<f32>(floss, 0.0, -floss * x - 0.5 * r * floss * floss);
        }
        return quadratic;
    }
    if x < 0.0 {
        return quadratic;
    }
    return vec3<f32>(0.0);
}

// Tree block of dof `i`: (first dof, size, mass offset).
fn tree_of(i: u32) -> vec3<u32> {
    let t = isl.trees + 3u * udata[isl.dof_tree + i];
    return vec3<u32>(udata[t], udata[t + 1u], udata[t + 2u]);
}

// Row `i` of M times qacc - qsmooth.
fn mass_row_acc(i: u32) -> f32 {
    let t = tree_of(i);
    let base = isl.mass + t.z + (i - t.x) * t.y;
    var s = 0.0;
    for (var k = 0u; k < t.y; k++) {
        s += fdata[base + k] * (result[isl.qacc + t.x + k] - fdata[isl.qsmooth + t.x + k]);
    }
    return s;
}

// Row `i` of M times the scratch vector at `x`.
fn mass_row(i: u32, x: u32) -> f32 {
    let t = tree_of(i);
    let base = isl.mass + t.z + (i - t.x) * t.y;
    var s = 0.0;
    for (var k = 0u; k < t.y; k++) {
        s += fdata[base + k] * scratch[x + t.x + k];
    }
    return s;
}

// Row `r` of J times the scratch vector at `x`.
fn jac_row(r: u32, x: u32) -> f32 {
    var s = 0.0;
    for (var e = udata[isl.row_ptr + r]; e < udata[isl.row_ptr + r + 1u]; e++) {
        s += fdata[isl.jval + e] * scratch[x + udata[isl.cols + e]];
    }
    return s;
}

// Elliptic cone block `b` at residuals jar + alpha jd. Optionally writes
// forces and the dim x dim cost Hessian; returns (cost, -f.jd, jd' H jd).
fn cone_eval(b: u32, alpha: f32, write_force: bool, hess: bool) -> vec3<f32> {
    let c = isl.cone + 8u * b;
    let r0 = u32(fdata[c]);
    let dim = u32(fdata[c + 1u]);
    let mu = fdata[c + 2u];
    var jar: array<f32, 6>;
    var jd: array<f32, 6>;
    var d: array<f32, 6>;
    var fr: array<f32, 5>;
    var u: array<f32, 6>;
    var f: array<f32, 6>;
    var g: array<f32, 6>;
    for (var j = 0u; j < dim; j++) {
        jd[j] = scratch[w.jd + r0 + j];
        jar[j] = scratch[w.jar + r0 + j] + alpha * jd[j];
        d[j] = rows[isl.row + r0 + j].y;
    }
    for (var j = 0u; j < 5u; j++) {
        fr[j] = fdata[c + 3u + j];
    }
    u[0] = jar[0] * mu;
    var t2 = 0.0;
    for (var j = 1u; j < dim; j++) {
        u[j] = jar[j] * fr[j - 1u];
        t2 += u[j] * u[j];
    }
    let n = u[0];
    let t = sqrt(t2);
    var zone = 2u;
    if n >= mu * t || (t <= 0.0 && n >= 0.0) {
        zone = 0u;
    } else if mu * n + t <= 0.0 || (t <= 0.0 && n < 0.0) {
        zone = 1u;
    }
    var cost = 0.0;
    var d2 = 0.0;
    let hb = w.coneh + 36u * b;
    if hess {
        for (var k = 0u; k < dim * dim; k++) {
            scratch[hb + k] = 0.0;
        }
    }
    if zone == 1u {
        for (var j = 0u; j < dim; j++) {
            f[j] = -d[j] * jar[j];
            cost += 0.5 * d[j] * jar[j] * jar[j];
            d2 += d[j] * jd[j] * jd[j];
            if hess {
                scratch[hb + j * dim + j] = d[j];
            }
        }
    } else if zone == 2u {
        let dm = d[0] / max(mu * mu * (1.0 + mu * mu), TINY);
        let nmt = n - mu * t;
        let f0 = -dm * nmt * mu;
        f[0] = f0;
        g[0] = mu;
        for (var j = 1u; j < dim; j++) {
            f[j] = -f0 / t * u[j] * fr[j - 1u];
            g[j] = -mu * fr[j - 1u] * u[j] / t;
        }
        cost = 0.5 * dm * nmt * nmt;
        let curv = -dm * nmt * mu / t;
        var gjd = 0.0;
        var ujd = 0.0;
        var zz = 0.0;
        for (var j = 0u; j < dim; j++) {
            gjd += g[j] * jd[j];
        }
        for (var j = 1u; j < dim; j++) {
            let z = fr[j - 1u] * jd[j];
            ujd += u[j] * z;
            zz += z * z;
        }
        d2 = dm * gjd * gjd + curv * (zz - ujd * ujd / t2);
        if hess {
            for (var r = 0u; r < dim; r++) {
                for (var q = 0u; q < dim; q++) {
                    var v = dm * g[r] * g[q];
                    if r > 0u && q > 0u {
                        let delta = select(0.0, 1.0, r == q);
                        v += curv * fr[r - 1u] * fr[q - 1u] * (delta - u[r] * u[q] / t2);
                    }
                    scratch[hb + r * dim + q] = v;
                }
            }
        }
    } else {
        for (var j = 0u; j < dim; j++) {
            f[j] = 0.0;
        }
    }
    var d1 = 0.0;
    for (var j = 0u; j < dim; j++) {
        d1 -= f[j] * jd[j];
        if write_force {
            result[isl.force + r0 + j] = f[j];
        }
    }
    return vec3<f32>(cost, d1, d2);
}

// Row residuals, forces, gradient; returns (cost, |gradient|).
fn evaluate(lid: u32, hess: bool) -> vec2<f32> {
    for (var r = lid; r < isl.nefc; r += LANES) {
        var s = -rows[isl.row + r].x;
        for (var e = udata[isl.row_ptr + r]; e < udata[isl.row_ptr + r + 1u]; e++) {
            s += fdata[isl.jval + e] * result[isl.qacc + udata[isl.cols + e]];
        }
        scratch[w.jar + r] = s;
        scratch[w.jd + r] = 0.0;
    }
    for (var i = lid; i < isl.nv; i += LANES) {
        scratch[w.mad + i] = mass_row_acc(i);
    }
    barrier_all();
    var cost = 0.0;
    for (var r = lid; r < isl.nefc; r += LANES) {
        let row = rows[isl.row + r];
        scratch[w.dq + r] = 0.0;
        if row.w < KIND_CONE - 0.5 {
            let e = row_eval(scratch[w.jar + r], row.y, row.z, row.w);
            result[isl.force + r] = e.x;
            scratch[w.dq + r] = e.y;
            cost += e.z;
        }
    }
    for (var b = lid; b < isl.ncone; b += LANES) {
        cost += cone_eval(b, 0.0, true, hess).x;
    }
    barrier_all();
    var gsq = 0.0;
    for (var i = lid; i < isl.nv; i += LANES) {
        var s = scratch[w.mad + i];
        for (var e = udata[isl.csc_ptr + i]; e < udata[isl.csc_ptr + i + 1u]; e++) {
            let r = udata[isl.csc + 2u * e];
            s -= fdata[isl.jval + udata[isl.csc + 2u * e + 1u]] * result[isl.force + r];
        }
        scratch[w.grad + i] = s;
        cost += 0.5 * (result[isl.qacc + i] - fdata[isl.qsmooth + i]) * scratch[w.mad + i];
        gsq += s * s;
    }
    let sums = group_sum(lid, cost, gsq);
    return vec2<f32>(sums.x, sqrt(sums.y));
}

// Add c * J(r, j) to Hessian row `hrow` for every j <= i of row r.
fn add_row(hrow: u32, i: u32, r: u32, c: f32) {
    for (var e = udata[isl.row_ptr + r]; e < udata[isl.row_ptr + r + 1u]; e++) {
        let j = udata[isl.cols + e];
        if j <= i {
            scratch[hrow + j] += c * fdata[isl.jval + e];
        }
    }
}

// Lower triangle of M + J' D J + J' Hcone J, one Hessian row per lane.
fn assemble(lid: u32) {
    let n = isl.nv;
    for (var i = lid; i < n; i += LANES) {
        let hrow = w.h + i * n;
        for (var j = 0u; j <= i; j++) {
            scratch[hrow + j] = 0.0;
        }
        let t = tree_of(i);
        let base = isl.mass + t.z + (i - t.x) * t.y;
        for (var k = 0u; t.x + k <= i; k++) {
            scratch[hrow + t.x + k] = fdata[base + k];
        }
        for (var e = udata[isl.csc_ptr + i]; e < udata[isl.csc_ptr + i + 1u]; e++) {
            let r = udata[isl.csc + 2u * e];
            let jri = fdata[isl.jval + udata[isl.csc + 2u * e + 1u]];
            if rows[isl.row + r].w < KIND_CONE - 0.5 {
                let c = scratch[w.dq + r] * jri;
                if c != 0.0 {
                    add_row(hrow, i, r, c);
                }
            } else {
                let b = udata[isl.row_cone + r];
                let cb = isl.cone + 8u * b;
                let r0 = u32(fdata[cb]);
                let dim = u32(fdata[cb + 1u]);
                let hb = w.coneh + 36u * b + (r - r0) * dim;
                for (var q = 0u; q < dim; q++) {
                    let c = scratch[hb + q] * jri;
                    if c != 0.0 {
                        add_row(hrow, i, r0 + q, c);
                    }
                }
            }
        }
    }
    barrier_all();
}

// In-place L D L' of the assembled lower triangle of order `n`; column k
// keeps the unscaled entries L(i, k) D(k). False on a nonpositive pivot.
// Column k is staged in workgroup memory with the list of its nonzero rows
// below the pivot; lanes stride over pairs of that list.
fn factor_hessian(lid: u32, n: u32) -> bool {
    var bad = false;
    for (var k = 0u; k < n; k++) {
        if lid == 0u {
            atomicStore(&wg_count, 0u);
        }
        workgroupBarrier();
        for (var i = k + lid; i < n; i += LANES) {
            let v = scratch[w.h + i * n + k];
            wg_col[i] = v;
            if i > k && v != 0.0 {
                wg_idx[atomicAdd(&wg_count, 1u)] = i;
            }
        }
        workgroupBarrier();
        let d = wg_col[k];
        bad = bad || !(d > 0.0);
        let dk = select(1.0, d, d > 0.0);
        let m = atomicLoad(&wg_count);
        var p = 0u;
        var q = lid;
        loop {
            while p < m && q > p {
                q -= p + 1u;
                p += 1u;
            }
            if p >= m {
                break;
            }
            let a = wg_idx[p];
            let b = wg_idx[q];
            let i = max(a, b);
            let j = min(a, b);
            scratch[w.h + i * n + j] -= wg_col[i] / dk * wg_col[j];
            q += LANES;
        }
        barrier_all();
    }
    return !group_any(lid, bad);
}

// dir = -H^{-1} grad from the L D L' factor of order `n`.
fn newton_direction(lid: u32, n: u32) {
    for (var i = lid; i < n; i += LANES) {
        scratch[w.dir + i] = -scratch[w.grad + i];
    }
    barrier_all();
    for (var k = 0u; k < n; k++) {
        let yk = scratch[w.dir + k] / scratch[w.h + k * n + k];
        for (var i = k + 1u + lid; i < n; i += LANES) {
            scratch[w.dir + i] -= scratch[w.h + i * n + k] * yk;
        }
        barrier_all();
    }
    for (var i = lid; i < n; i += LANES) {
        scratch[w.dir + i] /= scratch[w.h + i * n + i];
    }
    barrier_all();
    for (var t = 0u; t < n; t++) {
        let k = n - 1u - t;
        let xk = scratch[w.dir + k];
        for (var i = lid; i < k; i += LANES) {
            scratch[w.dir + i] -= scratch[w.h + k * n + i] / scratch[w.h + i * n + i] * xk;
        }
        barrier_all();
    }
}

// Dense Cholesky of every tree block of M, one tree per lane.
fn factor_mass(lid: u32) {
    for (var tr = lid; tr < isl.ntree; tr += LANES) {
        let t = isl.trees + 3u * tr;
        let s = udata[t + 1u];
        let src = isl.mass + udata[t + 2u];
        let dst = w.mfac + udata[t + 2u];
        for (var k = 0u; k < s; k++) {
            var d = fdata[src + k * s + k];
            for (var p = 0u; p < k; p++) {
                let l = scratch[dst + k * s + p];
                d -= l * l;
            }
            d = sqrt(max(d, TINY));
            scratch[dst + k * s + k] = d;
            for (var i = k + 1u; i < s; i++) {
                var v = fdata[src + i * s + k];
                for (var p = 0u; p < k; p++) {
                    v -= scratch[dst + i * s + p] * scratch[dst + k * s + p];
                }
                scratch[dst + i * s + k] = v / d;
            }
        }
    }
    barrier_all();
}

// Scratch vector `out` = M^{-1} times scratch vector `x`, per tree block.
fn mass_solve(lid: u32, x: u32, out: u32) {
    for (var tr = lid; tr < isl.ntree; tr += LANES) {
        let t = isl.trees + 3u * tr;
        let start = udata[t];
        let s = udata[t + 1u];
        let l = w.mfac + udata[t + 2u];
        for (var i = 0u; i < s; i++) {
            var v = scratch[x + start + i];
            for (var p = 0u; p < i; p++) {
                v -= scratch[l + i * s + p] * scratch[out + start + p];
            }
            scratch[out + start + i] = v / scratch[l + i * s + i];
        }
        for (var q = 0u; q < s; q++) {
            let i = s - 1u - q;
            var v = scratch[out + start + i];
            for (var p = i + 1u; p < s; p++) {
                v -= scratch[l + p * s + i] * scratch[out + start + p];
            }
            scratch[out + start + i] = v / scratch[l + i * s + i];
        }
    }
    barrier_all();
}

// First and second derivative of the cost along dir at step `alpha`.
fn slope_at(lid: u32, alpha: f32, gauss: vec2<f32>) -> vec2<f32> {
    var d1 = 0.0;
    var d2 = 0.0;
    for (var r = lid; r < isl.nefc; r += LANES) {
        let row = rows[isl.row + r];
        if row.w < KIND_CONE - 0.5 {
            let jd = scratch[w.jd + r];
            let e = row_eval(scratch[w.jar + r] + alpha * jd, row.y, row.z, row.w);
            d1 -= e.x * jd;
            d2 += e.y * jd * jd;
        }
    }
    for (var b = lid; b < isl.ncone; b += LANES) {
        let e = cone_eval(b, alpha, false, false);
        d1 += e.y;
        d2 += e.z;
    }
    let s = group_sum(lid, d1, d2);
    return vec2<f32>(gauss.x + alpha * gauss.y + s.x, gauss.y + s.y);
}

// Cost decrease from step 0 to `alpha` along dir, summed row by row.
fn decrease_at(lid: u32, alpha: f32, gauss: vec2<f32>) -> f32 {
    var gain = 0.0;
    for (var r = lid; r < isl.nefc; r += LANES) {
        let row = rows[isl.row + r];
        if row.w < KIND_CONE - 0.5 {
            let x = scratch[w.jar + r];
            let e0 = row_eval(x, row.y, row.z, row.w);
            let e1 = row_eval(x + alpha * scratch[w.jd + r], row.y, row.z, row.w);
            gain += e0.z - e1.z;
        }
    }
    for (var b = lid; b < isl.ncone; b += LANES) {
        gain += cone_eval(b, 0.0, false, false).x - cone_eval(b, alpha, false, false).x;
    }
    let s = group_sum(lid, gain, 0.0);
    return s.x - alpha * gauss.x - 0.5 * alpha * alpha * gauss.y;
}

// Exact line search by safeguarded Newton on the slope; returns (step,
// evaluations, cost decrease).
fn line_search(lid: u32) -> vec3<f32> {
    for (var i = lid; i < isl.nv; i += LANES) {
        scratch[w.mdir + i] = mass_row(i, w.dir);
    }
    for (var r = lid; r < isl.nefc; r += LANES) {
        scratch[w.jd + r] = jac_row(r, w.dir);
    }
    barrier_all();
    var g0 = 0.0;
    var g1 = 0.0;
    for (var i = lid; i < isl.nv; i += LANES) {
        g0 += scratch[w.dir + i] * scratch[w.mad + i];
        g1 += scratch[w.dir + i] * scratch[w.mdir + i];
    }
    let gauss = group_sum(lid, g0, g1);
    let start = slope_at(lid, 0.0, gauss);
    var evals = 1.0;
    if !(start.x < 0.0) {
        return vec3<f32>(0.0, evals, 0.0);
    }
    let gtol = params.ls_tolerance * abs(start.x);
    var lo = 0.0;
    var hi = -1.0;
    var alpha = -start.x / max(start.y, TINY);
    var best = 0.0;
    var best_slope = abs(start.x);
    for (var it = 0u; it < params.ls_iterations; it++) {
        let e = slope_at(lid, alpha, gauss);
        evals += 1.0;
        if abs(e.x) < best_slope {
            best = alpha;
            best_slope = abs(e.x);
        }
        if abs(e.x) < gtol {
            break;
        }
        if e.x < 0.0 {
            lo = alpha;
        } else {
            hi = alpha;
        }
        var next = alpha - e.x / max(e.y, TINY);
        let bounded = hi > 0.0;
        if !(next > lo) || (bounded && !(next < hi)) {
            next = select(2.0 * alpha, 0.5 * (lo + hi), bounded);
        }
        alpha = next;
    }
    if best == 0.0 {
        best = lo;
    }
    return vec3<f32>(best, evals, decrease_at(lid, best, gauss));
}

// mgrad = M^{-1} grad; returns (grad . (mgrad - previous mgrad), grad . mgrad).
fn precondition(lid: u32) -> vec2<f32> {
    for (var i = lid; i < isl.nv; i += LANES) {
        scratch[w.mold + i] = scratch[w.mgrad + i];
    }
    barrier_all();
    mass_solve(lid, w.grad, w.mgrad);
    var num = 0.0;
    var dot = 0.0;
    for (var i = lid; i < isl.nv; i += LANES) {
        let g = scratch[w.grad + i];
        num += g * (scratch[w.mgrad + i] - scratch[w.mold + i]);
        dot += g * scratch[w.mgrad + i];
    }
    return group_sum(lid, num, dot);
}

@compute @workgroup_size(64)
fn solve(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let index = wid.x;
    if index >= params.islands {
        return;
    }
    if lid == 0u {
        wg_island = islands[index];
    }
    let head = workgroupUniformLoad(&wg_island);
    isl = head;
    let nv = head.nv;
    let ne = head.nefc;
    if nv == 0u {
        if lid == 0u {
            stats[2u * index] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
            stats[2u * index + 1u] = vec4<f32>(0.0);
        }
        return;
    }
    let newton = head.method == 0u;
    w.h = head.scratch;
    w.mfac = w.h + select(0u, nv * nv, newton);
    w.grad = w.mfac + udata[head.trees + 3u * head.ntree];
    w.dir = w.grad + nv;
    w.mdir = w.dir + nv;
    w.mad = w.mdir + nv;
    w.mgrad = w.mad + nv;
    w.mold = w.mgrad + nv;
    w.jar = w.mold + nv;
    w.jd = w.jar + ne;
    w.dq = w.jd + ne;
    w.coneh = w.dq + ne;

    factor_mass(lid);
    var state = evaluate(lid, newton);
    var iterations = 0u;
    var status = 0u;
    var evals = 0.0;
    var fallback = 0.0;
    var improvement = 0.0;
    var old_dot = 0.0;
    if !newton {
        for (var i = lid; i < nv; i += LANES) {
            scratch[w.mgrad + i] = 0.0;
        }
        barrier_all();
        old_dot = precondition(lid).y;
        for (var i = lid; i < nv; i += LANES) {
            scratch[w.dir + i] = -scratch[w.mgrad + i];
        }
        barrier_all();
    }
    for (var it = 0u; it < params.iterations; it++) {
        if head.scale * state.y < params.tolerance {
            status = 1u;
            break;
        }
        if newton {
            assemble(lid);
            if factor_hessian(lid, nv) {
                newton_direction(lid, nv);
            } else {
                fallback += 1.0;
                mass_solve(lid, w.grad, w.dir);
                for (var i = lid; i < nv; i += LANES) {
                    scratch[w.dir + i] = -scratch[w.dir + i];
                }
                barrier_all();
            }
        }
        let ls = line_search(lid);
        evals += ls.y;
        iterations = it + 1u;
        if ls.x == 0.0 {
            status = 1u;
            break;
        }
        for (var i = lid; i < nv; i += LANES) {
            result[head.qacc + i] += ls.x * scratch[w.dir + i];
        }
        barrier_all();
        let next = evaluate(lid, newton);
        improvement = head.scale * ls.z;
        let floor = NOISE * max(abs(state.x), abs(next.x));
        state = next;
        if improvement < params.tolerance || head.scale * state.y < params.tolerance || (newton && ls.z <= floor) {
            status = 1u;
            break;
        }
        if !newton {
            let p = precondition(lid);
            let beta = max(p.x / max(old_dot, TINY), 0.0);
            old_dot = p.y;
            for (var i = lid; i < nv; i += LANES) {
                scratch[w.dir + i] = -scratch[w.mgrad + i] + beta * scratch[w.dir + i];
            }
            barrier_all();
        }
    }
    if lid == 0u {
        stats[2u * index] = vec4<f32>(f32(iterations), f32(status), state.x, head.scale * state.y);
        stats[2u * index + 1u] = vec4<f32>(evals, fallback, f32(head.method), improvement);
    }
}
