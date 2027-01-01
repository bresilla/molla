// Soft contact pair of four particles, vertex-triangle (the corners, then the vertex) or
// edge-edge (both edges in turn). `key` holds the kind (0 vertex-triangle, 1 edge-edge), the
// owner of its load and the load key. `normal` is the unit direction at detection toward the
// vertex or the first edge, with the lagged normal force in w (-1 without one); `room` the
// distance each particle may move toward the division plane; `material` friction, restitution
// and the ramped stiffness.
struct SoftPair {
    ids: vec4<u32>,
    key: vec4<u32>,
    normal: vec4<f32>,
    room: vec4<f32>,
    material: vec4<f32>,
};

// Normal force and its stiffness for a soft pair of stiffness `k` at penetration `depth` into
// `margin`: the penalty down to half the margin, then a log barrier, then the barrier's
// second-order expansion below min(10 µm, margin / 4).
fn pair_barrier(depth: f32, margin: f32, k: f32) -> vec2<f32> {
    let distance = margin - depth;
    let half = 0.5 * margin;
    if distance >= half { return vec2<f32>(k * depth, k); }
    let scale = k * half * half;
    let floor = min(1.0e-5, 0.5 * half);
    if distance > floor { return vec2<f32>(scale / distance, scale / (distance * distance)); }
    let curvature = scale / (floor * floor);
    return vec2<f32>(curvature * (2.0 * floor - distance), curvature);
}

// Stiffness a penetrating pair gains per iteration per metre of penetration (N/m²), and the
// share of it carried to the next step.
const PAIR_RAMP: f32 = 1.0e4;
const PAIR_CARRY: f32 = 0.99;

// Stiffness of a pair with stored stiffness `k` and inverse effective mass `inv_weight`, the sum
// over its particles of inverse mass times weight squared: at least that mass over dt², at most
// `cap`.
fn pair_stiffness(k: f32, inv_weight: f32, dt: f32, cap: f32) -> f32 {
    var floor = cap;
    if inv_weight > 0.0 { floor = 1.0 / (inv_weight * dt * dt); }
    return min(max(k, floor), cap);
}

// Normal force and its derivative of a pair at penetration `depth` into `margin` with stiffness
// `k`: `k` times the depth, and past half the margin the excess of the barrier of stiffness
// `cap` over its linear part.
fn pair_force(depth: f32, margin: f32, k: f32, cap: f32) -> vec2<f32> {
    if depth <= 0.0 { return vec2<f32>(0.0); }
    var out = vec2<f32>(k * depth, k);
    if depth > 0.5 * margin {
        let barrier = pair_barrier(depth, margin, cap);
        out += vec2<f32>(barrier.x - cap * depth, barrier.y - cap);
    }
    return out;
}

// Stiffness of a pair after an iteration at penetration `depth`: raised by PAIR_RAMP times a
// positive depth.
fn pair_ramp(depth: f32, k: f32) -> f32 {
    return select(k, k + PAIR_RAMP * depth, depth > 0.0);
}

// Whether particle `role` of a pair of kind `kind` lies on the side its normal points to.
fn pair_ahead(kind: u32, role: u32) -> bool {
    return select(role == 3u, role < 2u, kind == 1u);
}

// Parameters of the closest points of segments a0 a1 and b0 b1.
fn segment_closest(a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>) -> vec2<f32> {
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let r = a0 - b0;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    if a <= 1.0e-24 && e <= 1.0e-24 { return vec2<f32>(0.0); }
    if a <= 1.0e-24 { return vec2<f32>(0.0, clamp(f / e, 0.0, 1.0)); }
    let c = dot(d1, r);
    if e <= 1.0e-24 { return vec2<f32>(clamp(-c / a, 0.0, 1.0), 0.0); }
    let b = dot(d1, d2);
    let denom = a * e - b * b;
    var s = select(0.0, clamp((b * f - c * e) / denom, 0.0, 1.0), denom > 1.0e-6 * a * e);
    var t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = clamp((b - c) / a, 0.0, 1.0);
    }
    return vec2<f32>(s, t);
}

// Offset between the closest points of a pair of kind `kind` over its points, and in `w` the
// weights with which it sums them.
fn pair_offset(kind: u32, p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, w: ptr<function, vec4<f32>>) -> vec3<f32> {
    if kind == 0u {
        let q = closest_point_on_triangle(p3, p0, p1, p2);
        *w = vec4<f32>(-barycentric(q, p0, p1, p2), 1.0);
        return p3 - q;
    }
    let st = segment_closest(p0, p1, p2, p3);
    *w = vec4<f32>(1.0 - st.x, st.x, st.y - 1.0, -st.y);
    return p0 + (p1 - p0) * st.x - (p2 + (p3 - p2) * st.y);
}

// Closest point of triangle (a, b, c) to `p` by Voronoi regions.
fn closest_point_on_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 { return a; }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 { return b; }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 { return c; }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

// Clamped, normalised barycentric weights of `q` in triangle (a, b, c).
fn barycentric(q: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = q - a;
    let d00 = dot(v0, v0);
    let d01 = dot(v0, v1);
    let d11 = dot(v1, v1);
    let d20 = dot(v2, v0);
    let d21 = dot(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if abs(denom) < 1.0e-20 { return vec3<f32>(1.0 / 3.0); }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let bary = vec3<f32>(max(1.0 - v - w, 0.0), max(v, 0.0), max(w, 0.0));
    let sum = bary.x + bary.y + bary.z;
    if sum > 1.0e-12 { return bary / sum; }
    return vec3<f32>(1.0 / 3.0);
}
