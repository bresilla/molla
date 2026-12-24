// Newton solve of the soft convex constraint problem, one workgroup per island:
// minimize 0.5 (a - a0)' M (a - a0) + sum_r s_r(J_r a - aref_r).
// Rows: vec4(aref, D, frictionloss, kind) with kind 0 equality, 1 friction
// loss, 2 unilateral (limits, frictionless contacts, pyramid edges).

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
    mass: u32,
    jac: u32,
    qsmooth: u32,
    row: u32,
    qacc: u32,
    force: u32,
    scratch: u32,
    pad0: u32,
    scale: f32,
    pad1: f32,
}

struct Ctx {
    nv: u32,
    ne: u32,
    mass: u32,
    jac: u32,
    qsmooth: u32,
    row: u32,
    qacc: u32,
    force: u32,
    h: u32,
    grad: u32,
    dir: u32,
    mdir: u32,
    mad: u32,
    jar: u32,
    jd: u32,
    dq: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> islands: array<Island>;
@group(0) @binding(2) var<storage, read> data: array<f32>;
@group(0) @binding(3) var<storage, read> rows: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> result: array<f32>;
@group(0) @binding(5) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(6) var<storage, read_write> stats: array<vec4<f32>>;

const LANES: u32 = 64u;
const TINY: f32 = 1e-30;

var<workgroup> red_a: array<f32, 64>;
var<workgroup> red_b: array<f32, 64>;
var<workgroup> wg_a: f32;
var<workgroup> wg_b: f32;
var<workgroup> wg_flag: u32;
var<workgroup> wg_island: Island;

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

// Force, curvature and cost of one row at constraint acceleration residual `x`.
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

// Row residuals, forces, gradient; returns (cost, |gradient|).
fn evaluate(c: Ctx, lid: u32) -> vec2<f32> {
    for (var r = lid; r < c.ne; r += LANES) {
        var s = -rows[c.row + r].x;
        for (var k = 0u; k < c.nv; k++) {
            s += data[c.jac + r * c.nv + k] * result[c.qacc + k];
        }
        scratch[c.jar + r] = s;
    }
    for (var i = lid; i < c.nv; i += LANES) {
        var s = 0.0;
        for (var k = 0u; k < c.nv; k++) {
            s += data[c.mass + i * c.nv + k] * (result[c.qacc + k] - data[c.qsmooth + k]);
        }
        scratch[c.mad + i] = s;
    }
    barrier_all();
    var cost = 0.0;
    for (var r = lid; r < c.ne; r += LANES) {
        let row = rows[c.row + r];
        let e = row_eval(scratch[c.jar + r], row.y, row.z, row.w);
        result[c.force + r] = e.x;
        scratch[c.dq + r] = e.y;
        cost += e.z;
    }
    barrier_all();
    var gsq = 0.0;
    for (var i = lid; i < c.nv; i += LANES) {
        var s = scratch[c.mad + i];
        for (var r = 0u; r < c.ne; r++) {
            s -= data[c.jac + r * c.nv + i] * result[c.force + r];
        }
        scratch[c.grad + i] = s;
        cost += 0.5 * (result[c.qacc + i] - data[c.qsmooth + i]) * scratch[c.mad + i];
        gsq += s * s;
    }
    let sums = group_sum(lid, cost, gsq);
    return vec2<f32>(sums.x, sqrt(sums.y));
}

// Lower triangle of M + J' D J over rows in their quadratic zone.
fn assemble(c: Ctx, lid: u32) {
    for (var i = lid; i < c.nv; i += LANES) {
        for (var j = 0u; j <= i; j++) {
            var s = data[c.mass + i * c.nv + j];
            for (var r = 0u; r < c.ne; r++) {
                let d = scratch[c.dq + r];
                if d != 0.0 {
                    s += d * data[c.jac + r * c.nv + i] * data[c.jac + r * c.nv + j];
                }
            }
            scratch[c.h + i * c.nv + j] = s;
        }
    }
    barrier_all();
}

// In-place Cholesky of the assembled lower triangle; false on a nonpositive pivot.
fn cholesky(c: Ctx, lid: u32) -> bool {
    let n = c.nv;
    if lid == 0u {
        wg_flag = 0u;
    }
    for (var k = 0u; k < n; k++) {
        if lid == 0u {
            let d = scratch[c.h + k * n + k];
            if !(d > 0.0) {
                wg_flag = 1u;
                scratch[c.h + k * n + k] = 1.0;
            } else {
                scratch[c.h + k * n + k] = sqrt(d);
            }
        }
        barrier_all();
        let pivot = scratch[c.h + k * n + k];
        for (var i = k + 1u + lid; i < n; i += LANES) {
            scratch[c.h + i * n + k] = scratch[c.h + i * n + k] / pivot;
        }
        barrier_all();
        for (var i = k + 1u + lid; i < n; i += LANES) {
            let lik = scratch[c.h + i * n + k];
            for (var j = k + 1u; j <= i; j++) {
                scratch[c.h + i * n + j] -= lik * scratch[c.h + j * n + k];
            }
        }
        barrier_all();
    }
    return workgroupUniformLoad(&wg_flag) == 0u;
}

// Newton direction -H^{-1} grad by forward and backward substitution.
fn newton_direction(c: Ctx, lid: u32) {
    let n = c.nv;
    if lid == 0u {
        for (var i = 0u; i < n; i++) {
            var s = -scratch[c.grad + i];
            for (var j = 0u; j < i; j++) {
                s -= scratch[c.h + i * n + j] * scratch[c.dir + j];
            }
            scratch[c.dir + i] = s / scratch[c.h + i * n + i];
        }
        for (var t = 0u; t < n; t++) {
            let i = n - 1u - t;
            var s = scratch[c.dir + i];
            for (var j = i + 1u; j < n; j++) {
                s -= scratch[c.h + j * n + i] * scratch[c.dir + j];
            }
            scratch[c.dir + i] = s / scratch[c.h + i * n + i];
        }
    }
    barrier_all();
}

// First and second derivative of the cost along the direction at step `alpha`.
fn slope_at(c: Ctx, lid: u32, alpha: f32, gauss: vec2<f32>) -> vec2<f32> {
    var d1 = 0.0;
    var d2 = 0.0;
    for (var r = lid; r < c.ne; r += LANES) {
        let row = rows[c.row + r];
        let jd = scratch[c.jd + r];
        let e = row_eval(scratch[c.jar + r] + alpha * jd, row.y, row.z, row.w);
        d1 -= e.x * jd;
        d2 += e.y * jd * jd;
    }
    let s = group_sum(lid, d1, d2);
    return vec2<f32>(gauss.x + alpha * gauss.y + s.x, gauss.y + s.y);
}

// Exact line search: safeguarded Newton on the derivative of the piecewise quadratic.
fn line_search(c: Ctx, lid: u32) -> f32 {
    for (var i = lid; i < c.nv; i += LANES) {
        var s = 0.0;
        for (var k = 0u; k < c.nv; k++) {
            s += data[c.mass + i * c.nv + k] * scratch[c.dir + k];
        }
        scratch[c.mdir + i] = s;
    }
    for (var r = lid; r < c.ne; r += LANES) {
        var s = 0.0;
        for (var k = 0u; k < c.nv; k++) {
            s += data[c.jac + r * c.nv + k] * scratch[c.dir + k];
        }
        scratch[c.jd + r] = s;
    }
    barrier_all();
    var g0 = 0.0;
    var g1 = 0.0;
    for (var i = lid; i < c.nv; i += LANES) {
        g0 += scratch[c.dir + i] * scratch[c.mad + i];
        g1 += scratch[c.dir + i] * scratch[c.mdir + i];
    }
    let gauss = group_sum(lid, g0, g1);
    let start = slope_at(c, lid, 0.0, gauss);
    if !(start.x < 0.0) {
        return 0.0;
    }
    let gtol = params.ls_tolerance * abs(start.x);
    var lo = 0.0;
    var hi = -1.0;
    var alpha = -start.x / max(start.y, TINY);
    var best = 0.0;
    var best_slope = abs(start.x);
    for (var it = 0u; it < params.ls_iterations; it++) {
        let e = slope_at(c, lid, alpha, gauss);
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
            if bounded {
                next = 0.5 * (lo + hi);
            } else {
                next = 2.0 * alpha;
            }
        }
        alpha = next;
    }
    return best;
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
    let isl = workgroupUniformLoad(&wg_island);
    let nv = isl.nv;
    let ne = isl.nefc;
    if nv == 0u {
        if lid == 0u {
            stats[index] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        }
        return;
    }
    var c: Ctx;
    c.nv = nv;
    c.ne = ne;
    c.mass = isl.mass;
    c.jac = isl.jac;
    c.qsmooth = isl.qsmooth;
    c.row = isl.row;
    c.qacc = isl.qacc;
    c.force = isl.force;
    c.h = isl.scratch;
    c.grad = c.h + nv * nv;
    c.dir = c.grad + nv;
    c.mdir = c.dir + nv;
    c.mad = c.mdir + nv;
    c.jar = c.mad + nv;
    c.jd = c.jar + ne;
    c.dq = c.jd + ne;

    var state = evaluate(c, lid);
    var iterations = 0u;
    var status = 0u;
    for (var it = 0u; it < params.iterations; it++) {
        if isl.scale * state.y < params.tolerance {
            status = 1u;
            break;
        }
        assemble(c, lid);
        if !cholesky(c, lid) {
            status = 2u;
            break;
        }
        newton_direction(c, lid);
        let alpha = line_search(c, lid);
        iterations = it + 1u;
        if alpha == 0.0 {
            status = 1u;
            break;
        }
        for (var i = lid; i < nv; i += LANES) {
            result[c.qacc + i] += alpha * scratch[c.dir + i];
        }
        barrier_all();
        let next = evaluate(c, lid);
        let improvement = isl.scale * (state.x - next.x);
        state = next;
        if improvement < params.tolerance {
            status = 1u;
            break;
        }
    }
    if lid == 0u {
        stats[index] = vec4<f32>(f32(iterations), f32(status), state.x, isl.scale * state.y);
    }
}
