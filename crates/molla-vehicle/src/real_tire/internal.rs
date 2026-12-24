//! Scalar sanitisers and `[f64; 3]` helpers of the patch brush.

pub(crate) fn finite_or(value: f64, fallback: f64) -> f64 {
    if value.is_finite() { value } else { fallback }
}

pub(crate) fn finite_positive_or(value: f64, fallback: f64, floor: f64) -> f64 {
    let v = finite_or(value, fallback);
    if v > floor { v } else { fallback.max(floor) }
}

pub(crate) fn finite_nonnegative(value: f64) -> f64 {
    finite_or(value, 0.0).max(0.0)
}

pub(crate) fn finite_vec3(v: [f64; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

pub(crate) fn smoothstep01(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn scale(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

pub(crate) fn normalize(v: [f64; 3]) -> [f64; 3] {
    let length = dot(v, v).sqrt();
    if length > 1.0e-12 {
        scale(v, 1.0 / length)
    } else {
        [1.0, 0.0, 0.0]
    }
}

pub(crate) fn project_to_ground(v: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    sub(v, scale(normal, dot(v, normal)))
}
