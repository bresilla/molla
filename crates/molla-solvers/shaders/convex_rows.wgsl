// Convex constraint rows of loose rigid bodies built on the device, one
// workgroup per world, written in the layout read by convex_island.wgsl.
// Each body has dofs (COM linear velocity, world angular velocity). Each
// contact row keeps 12 Jacobian slots: body b (+) linear, angular, then
// body a (-) linear, angular.

struct Params {
    worlds: u32,
    bodies: u32,
    contacts: u32,
    elliptic: u32,
    newton: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    gravity: vec4<f32>,
    dt: f32,
    impratio: f32,
    pad3: f32,
    pad4: f32,
}

struct Body {
    com_mass: vec4<f32>,
    rotation: vec4<f32>,
    inertia_diag: vec4<f32>,
    inertia_off: vec4<f32>,
    linear: vec4<f32>,
    angular: vec4<f32>,
    force: vec4<f32>,
    torque: vec4<f32>,
}

struct Contact {
    bodies: vec4<u32>,
    point_depth: vec4<f32>,
    normal_mu: vec4<f32>,
    friction_solref: vec4<f32>,
    solimp: vec4<f32>,
    power: vec4<f32>,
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

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> contacts: array<Contact>;
@group(0) @binding(3) var<storage, read> contact_count: array<u32>;
@group(0) @binding(4) var<storage, read_write> islands: array<Island>;
@group(0) @binding(5) var<storage, read_write> fdata: array<f32>;
@group(0) @binding(6) var<storage, read_write> udata: array<u32>;
@group(0) @binding(7) var<storage, read_write> rows: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> result: array<f32>;

const LANES: u32 = 64u;
const MAX_CONTACTS: u32 = 1024u;
const MAX_BODIES: u32 = 256u;
const NONE: u32 = 0xffffffffu;
const MINVAL: f32 = 1e-15;
const MIN_MU: f32 = 1e-5;
const MIN_IMP: f32 = 1e-4;
const MAX_IMP: f32 = 0.9999;
const KIND_UNILATERAL: f32 = 2.0;
const KIND_CONE: f32 = 3.0;

var<workgroup> wg_rows: array<u32, 1024>;
var<workgroup> wg_cones: array<u32, 1024>;
var<workgroup> wg_count: array<u32, 256>;
var<workgroup> wg_start: array<u32, 256>;
var<workgroup> wg_total: vec2<u32>;
var<workgroup> wg_trace: array<f32, 64>;

// Offsets of world `w` in the shared island layout.
struct Layout {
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
}

fn world_layout(w: u32) -> Layout {
    let nb = params.bodies;
    let nv = 6u * nb;
    let rcap = 10u * params.contacts;
    let ecap = 12u * rcap;
    let fstride = 36u * nb + ecap + nv + 8u * params.contacts;
    let ustride = (rcap + 1u) + ecap + (nv + 1u) + 2u * ecap + nv + (3u * nb + 1u) + rcap;
    var l: Layout;
    l.mass = w * fstride;
    l.jval = l.mass + 36u * nb;
    l.qsmooth = l.jval + ecap;
    l.cone = l.qsmooth + nv;
    l.row_ptr = w * ustride;
    l.cols = l.row_ptr + rcap + 1u;
    l.csc_ptr = l.cols + ecap;
    l.csc = l.csc_ptr + nv + 1u;
    l.dof_tree = l.csc + 2u * ecap;
    l.trees = l.dof_tree + nv;
    l.row_cone = l.trees + 3u * nb + 1u;
    l.row = w * rcap;
    l.qacc = w * nv;
    l.force = params.worlds * nv + w * rcap;
    let newton_words = select(0u, nv * nv, params.newton != 0u);
    l.scratch = w * (newton_words + 36u * nb + 6u * nv + 3u * rcap + 36u * params.contacts);
    return l;
}

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// World inertia R I R' of body `b`.
fn world_inertia(b: Body) -> mat3x3<f32> {
    let q = b.rotation;
    let r = mat3x3<f32>(
        rotate(q, vec3<f32>(1.0, 0.0, 0.0)),
        rotate(q, vec3<f32>(0.0, 1.0, 0.0)),
        rotate(q, vec3<f32>(0.0, 0.0, 1.0)),
    );
    let d = b.inertia_diag;
    let o = b.inertia_off;
    let local = mat3x3<f32>(
        vec3<f32>(d.x, o.x, o.y),
        vec3<f32>(o.x, d.y, o.z),
        vec3<f32>(o.y, o.z, d.z),
    );
    return r * local * transpose(r);
}

fn inverse3(m: mat3x3<f32>) -> mat3x3<f32> {
    let a = m[0];
    let b = m[1];
    let c = m[2];
    let r0 = cross(b, c);
    let r1 = cross(c, a);
    let r2 = cross(a, b);
    let det = dot(a, r0);
    return transpose(mat3x3<f32>(r0, r1, r2)) * (1.0 / det);
}

fn impedance(x: f32, s: vec4<f32>, power: f32) -> f32 {
    let dmin = clamp(s.x, MIN_IMP, MAX_IMP);
    let dmax = clamp(s.y, MIN_IMP, MAX_IMP);
    let width = max(s.z, 0.0);
    if dmin == dmax || width <= MINVAL {
        return 0.5 * (dmin + dmax);
    }
    let u = abs(x) / width;
    if u >= 1.0 {
        return dmax;
    }
    let mid = clamp(s.w, MIN_IMP, MAX_IMP);
    let p = max(power, 1.0);
    var y = u;
    if p != 1.0 {
        if u <= mid {
            y = pow(u, p) / pow(mid, p - 1.0);
        } else {
            y = 1.0 - pow(1.0 - u, p) / pow(1.0 - mid, p - 1.0);
        }
    }
    return dmin + y * (dmax - dmin);
}

fn condim(c: Contact) -> u32 {
    if c.normal_mu.w <= 0.0 {
        return 1u;
    }
    return c.bodies.z;
}

fn row_count(c: Contact) -> u32 {
    let dim = condim(c);
    if dim == 1u || params.elliptic != 0u {
        return dim;
    }
    return 2u * (dim - 1u);
}

// Twelve Jacobian slots of contact frame row `r` (0..6), with J qdot in .w of `vel`.
fn frame_row(r: u32, dirs: array<vec3<f32>, 6>, p: vec3<f32>, a: u32, b: u32, base: u32,
             out: ptr<function, array<f32, 12>>) -> f32 {
    let dir = dirs[r];
    var v = 0.0;
    for (var k = 0u; k < 12u; k++) {
        (*out)[k] = 0.0;
    }
    for (var side = 0u; side < 2u; side++) {
        let body = select(a, b, side == 0u);
        if body == NONE {
            continue;
        }
        let s = select(-1.0, 1.0, side == 0u);
        let bd = bodies[base + body];
        var lin = vec3<f32>(0.0);
        var ang = s * dir;
        if r < 3u {
            lin = s * dir;
            ang = s * cross(p - bd.com_mass.xyz, dir);
        }
        let o = 6u * side;
        (*out)[o] = lin.x;
        (*out)[o + 1u] = lin.y;
        (*out)[o + 2u] = lin.z;
        (*out)[o + 3u] = ang.x;
        (*out)[o + 4u] = ang.y;
        (*out)[o + 5u] = ang.z;
        v += dot(lin, bd.linear.xyz) + dot(ang, bd.angular.xyz);
    }
    return v;
}

fn body_weights(a: u32, b: u32, base: u32) -> vec2<f32> {
    var w = vec2<f32>(0.0);
    for (var side = 0u; side < 2u; side++) {
        let body = select(a, b, side == 0u);
        if body == NONE {
            continue;
        }
        let bd = bodies[base + body];
        let inv = inverse3(world_inertia(bd));
        w += vec2<f32>(1.0 / bd.com_mass.w, (inv[0].x + inv[1].y + inv[2].z) / 3.0);
    }
    return w;
}

fn write_row(l: Layout, row: u32, slots: array<f32, 12>, a: u32, b: u32, v: vec4<f32>, cone: u32) {
    let e = 12u * row;
    let fallback = select(a, b, b != NONE);
    for (var side = 0u; side < 2u; side++) {
        let body = select(a, b, side == 0u);
        let dof0 = 6u * select(body, fallback, body == NONE);
        for (var k = 0u; k < 6u; k++) {
            udata[l.cols + e + 6u * side + k] = dof0 + k;
            fdata[l.jval + e + 6u * side + k] = slots[6u * side + k];
        }
    }
    udata[l.row_ptr + row + 1u] = e + 12u;
    udata[l.row_cone + row] = cone;
    rows[l.row + row] = v;
}

fn build_contact(l: Layout, base: u32, c: Contact, row0: u32, cone: u32) {
    let a = c.bodies.x;
    let b = c.bodies.y;
    let dim = condim(c);
    let n = normalize(c.normal_mu.xyz);
    let sgn = select(-1.0, 1.0, n.z >= 0.0);
    let ka = -1.0 / (sgn + n.z);
    let kb = n.x * n.y * ka;
    let t1 = vec3<f32>(1.0 + sgn * n.x * n.x * ka, sgn * kb, -sgn * n.x);
    let t2 = vec3<f32>(kb, sgn + n.y * n.y * ka, -n.y);
    let dirs = array<vec3<f32>, 6>(n, t1, t2, n, t1, t2);
    let p = c.point_depth.xyz;
    let pos = -c.point_depth.w;
    var mu = array<f32, 5>(c.normal_mu.w, c.normal_mu.w, c.friction_solref.x,
                           c.friction_solref.y, c.friction_solref.y);
    for (var j = 0u; j + 1u < dim; j++) {
        mu[j] = max(mu[j], MIN_MU);
    }
    let solimp = c.solimp;
    let dmax = clamp(solimp.y, MIN_IMP, MAX_IMP);
    let tc = c.friction_solref.z;
    let dr = c.friction_solref.w;
    var kk = 0.0;
    var bb = 0.0;
    if tc <= 0.0 {
        kk = -tc / max(dmax * dmax, MINVAL);
        bb = -dr / max(dmax, MINVAL);
    } else {
        let t = max(tc, 2.0 * params.dt);
        kk = 1.0 / max(dmax * dmax * t * t * dr * dr, MINVAL);
        bb = 2.0 / max(dmax * t, MINVAL);
    }
    let imp = impedance(pos, solimp, c.power.x);
    let factor = (1.0 - imp) / imp;
    let kpos = kk * imp * pos;
    let wt = body_weights(a, b, base);
    var f0: array<f32, 12>;
    let v0 = frame_row(0u, dirs, p, a, b, base, &f0);
    if dim == 1u {
        let r = max(factor * wt.x, MINVAL);
        write_row(l, row0, f0, a, b, vec4<f32>(-bb * v0 - kpos, 1.0 / r, 0.0, KIND_UNILATERAL), NONE);
        return;
    }
    let impratio = max(params.impratio, MINVAL);
    if params.elliptic == 0u {
        let pair = 0.5 * ((wt.x + mu[0] * mu[0] * wt.x) + (wt.x + mu[0] * mu[0] * wt.x));
        let r_edge = max(factor * pair, MINVAL);
        let mu_reg = mu[0] / sqrt(impratio);
        let rpy = max(2.0 * mu_reg * mu_reg * r_edge, MINVAL);
        for (var j = 1u; j < dim; j++) {
            var fj: array<f32, 12>;
            let vj = frame_row(j, dirs, p, a, b, base, &fj);
            for (var e = 0u; e < 2u; e++) {
                let s = select(-1.0, 1.0, e == 0u) * mu[j - 1u];
                var slots: array<f32, 12>;
                for (var k = 0u; k < 12u; k++) {
                    slots[k] = f0[k] + s * fj[k];
                }
                let v = v0 + s * vj;
                let row = row0 + 2u * (j - 1u) + e;
                write_row(l, row, slots, a, b, vec4<f32>(-bb * v - kpos, 1.0 / rpy, 0.0, KIND_UNILATERAL), NONE);
            }
        }
        return;
    }
    let rn = max(factor * wt.x, MINVAL);
    let r1 = rn / impratio;
    write_row(l, row0, f0, a, b, vec4<f32>(-bb * v0 - kpos, 1.0 / rn, 0.0, KIND_CONE), cone);
    for (var j = 1u; j < dim; j++) {
        var fj: array<f32, 12>;
        let vj = frame_row(j, dirs, p, a, b, base, &fj);
        let ratio = mu[0] / mu[j - 1u];
        let r = max(r1 * ratio * ratio, MINVAL);
        write_row(l, row0 + j, fj, a, b, vec4<f32>(-bb * vj, 1.0 / r, 0.0, KIND_CONE), cone);
    }
    let cb = l.cone + 8u * cone;
    fdata[cb] = f32(row0);
    fdata[cb + 1u] = f32(dim);
    fdata[cb + 2u] = mu[0] * sqrt(r1 / rn);
    for (var j = 0u; j < 5u; j++) {
        fdata[cb + 3u + j] = mu[j];
    }
}

@compute @workgroup_size(64)
fn build(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let w = wid.x;
    if w >= params.worlds {
        return;
    }
    let l = world_layout(w);
    let nb = params.bodies;
    let nv = 6u * nb;
    let base = w * nb;
    let cbase = w * params.contacts;
    let nc = min(contact_count[w], params.contacts);
    for (var c = lid; c < nc; c += LANES) {
        let ct = contacts[cbase + c];
        wg_rows[c] = row_count(ct);
        wg_cones[c] = select(0u, 1u, params.elliptic != 0u && condim(ct) > 1u);
    }
    for (var k = lid; k < nb; k += LANES) {
        wg_count[k] = 0u;
    }
    workgroupBarrier();
    if lid == 0u {
        var rsum = 0u;
        var csum = 0u;
        for (var c = 0u; c < nc; c++) {
            let r = wg_rows[c];
            let k = wg_cones[c];
            wg_rows[c] = rsum;
            wg_cones[c] = csum;
            rsum += r;
            csum += k;
        }
        wg_total = vec2<u32>(rsum, csum);
    }
    workgroupBarrier();
    let nefc = wg_total.x;
    if lid == 0u {
        udata[l.row_ptr] = 0u;
    }
    for (var c = lid; c < nc; c += LANES) {
        build_contact(l, base, contacts[cbase + c], wg_rows[c], wg_cones[c]);
    }
    var trace = 0.0;
    for (var k = lid; k < nb; k += LANES) {
        let bd = bodies[base + k];
        let m = bd.com_mass.w;
        let iw = world_inertia(bd);
        let mb = l.mass + 36u * k;
        for (var i = 0u; i < 36u; i++) {
            fdata[mb + i] = 0.0;
        }
        for (var i = 0u; i < 3u; i++) {
            fdata[mb + 7u * i] = m;
            for (var j = 0u; j < 3u; j++) {
                fdata[mb + (3u + i) * 6u + 3u + j] = iw[j][i];
            }
        }
        trace += 3.0 * m + iw[0].x + iw[1].y + iw[2].z;
        let w_ang = bd.angular.xyz;
        let lin = params.gravity.xyz + bd.force.xyz / m;
        let ang = inverse3(iw) * (bd.torque.xyz - cross(w_ang, iw * w_ang));
        for (var i = 0u; i < 3u; i++) {
            fdata[l.qsmooth + 6u * k + i] = lin[i];
            fdata[l.qsmooth + 6u * k + 3u + i] = ang[i];
            result[l.qacc + 6u * k + i] = lin[i];
            result[l.qacc + 6u * k + 3u + i] = ang[i];
        }
        for (var i = 0u; i < 6u; i++) {
            udata[l.dof_tree + 6u * k + i] = k;
        }
        udata[l.trees + 3u * k] = 6u * k;
        udata[l.trees + 3u * k + 1u] = 6u;
        udata[l.trees + 3u * k + 2u] = 36u * k;
        for (var c = 0u; c < nc; c++) {
            let pair = contacts[cbase + c].bodies;
            if pair.x == k || pair.y == k {
                wg_count[k] += row_count(contacts[cbase + c]);
            }
        }
    }
    wg_trace[lid] = trace;
    storageBarrier();
    workgroupBarrier();
    if lid == 0u {
        var sum = 0u;
        var tr = 0.0;
        for (var k = 0u; k < nb; k++) {
            wg_start[k] = sum;
            sum += wg_count[k];
        }
        for (var i = 0u; i < LANES; i++) {
            tr += wg_trace[i];
        }
        udata[l.trees + 3u * nb] = 36u * nb;
        udata[l.csc_ptr + nv] = 6u * sum;
        var isl: Island;
        isl.nv = nv;
        isl.nefc = nefc;
        isl.ntree = nb;
        isl.ncone = wg_total.y;
        isl.mass = l.mass;
        isl.jval = l.jval;
        isl.qsmooth = l.qsmooth;
        isl.cone = l.cone;
        isl.row_ptr = l.row_ptr;
        isl.cols = l.cols;
        isl.csc_ptr = l.csc_ptr;
        isl.csc = l.csc;
        isl.dof_tree = l.dof_tree;
        isl.trees = l.trees;
        isl.row_cone = l.row_cone;
        isl.row = l.row;
        isl.qacc = l.qacc;
        isl.force = l.force;
        isl.scratch = l.scratch;
        isl.method = select(1u, 0u, params.newton != 0u);
        isl.scale = 1.0 / max(tr, MINVAL);
        islands[w] = isl;
    }
    workgroupBarrier();
    for (var k = lid; k < nb; k += LANES) {
        let n = wg_count[k];
        let start = 6u * wg_start[k];
        for (var i = 0u; i < 6u; i++) {
            udata[l.csc_ptr + 6u * k + i] = start + i * n;
        }
        var at = 0u;
        for (var c = 0u; c < nc; c++) {
            let ct = contacts[cbase + c];
            let side = select(1u, 0u, ct.bodies.y == k);
            if ct.bodies.x != k && ct.bodies.y != k {
                continue;
            }
            let r0 = wg_rows[c];
            for (var r = r0; r < r0 + row_count(ct); r++) {
                for (var i = 0u; i < 6u; i++) {
                    let slot = l.csc + 2u * (start + i * n + at);
                    udata[slot] = r;
                    udata[slot + 1u] = 12u * r + 6u * side + i;
                }
                at += 1u;
            }
        }
    }
}
