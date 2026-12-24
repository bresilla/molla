//! Tendon wrapping around spheres and cylinders.
//!
//! Port of MuJoCo's `mju_wrap` (`engine_util_misc.c`): the two endpoints are
//! mapped into the wrap object's frame, projected onto a 2-D plane (the
//! cylinder cross-section, or the plane through the sphere centre and both
//! points), wrapped around the circle and lifted back to 3-D. A side point
//! picks the side of the wrap; a side point inside the object selects the
//! inside wrap, which pushes the path through a single tangent point.

use molla_math::{Mat3, Real, Vec3};

const MINVAL: Real = 1e-15;

/// Wrap object shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WrapKind {
    /// Sphere about the frame origin.
    Sphere,
    /// Infinite cylinder along the frame's local Z axis.
    Cylinder,
}

/// Result of wrapping one straight span around an object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wrap {
    /// World tangent point where the path meets the object.
    pub first: Vec3,
    /// World tangent point where the path leaves the object.
    pub second: Vec3,
    /// Length of the path on the object surface.
    pub length: Real,
}

fn det2(p: [Real; 2], q: [Real; 2]) -> Real {
    p[0] * q[1] - p[1] * q[0]
}

fn dot2(p: [Real; 2], q: [Real; 2]) -> Real {
    p[0] * q[0] + p[1] * q[1]
}

fn is_intersect(p1: [Real; 2], p2: [Real; 2], p3: [Real; 2], p4: [Real; 2]) -> bool {
    let u = [p2[0] - p1[0], p2[1] - p1[1]];
    let v = [p4[0] - p3[0], p4[1] - p3[1]];
    let det = v[1] * u[0] - v[0] * u[1];
    if det.abs() < MINVAL {
        return false;
    }
    let s = if det > 0.0 { 1.0 } else { -1.0 };
    let w = [p1[0] - p3[0], p1[1] - p3[1]];
    let d = [p2[0] - p4[0], p2[1] - p4[1]];
    let a0 = (v[0] * w[1] - v[1] * w[0]) * s;
    let a1 = (v[0] * d[1] - v[1] * d[0]) * s;
    let b0 = (u[0] * w[1] - u[1] * w[0]) * s;
    let b1 = (u[0] * d[1] - u[1] * d[0]) * s;
    a0 >= 0.0 && a1 < 0.0 && b0 >= 0.0 && b1 < 0.0
}

fn length_circle(p0: [Real; 2], p1: [Real; 2], ind: bool, radius: Real) -> Real {
    let cross = det2(p1, p0);
    let mut angle = cross.abs().atan2(dot2(p0, p1));
    if angle > 1e-6 && ((cross > 0.0 && ind) || (cross < 0.0 && !ind)) {
        angle = 2.0 * std::f64::consts::PI - angle;
    }
    radius * angle
}

fn winding_angle(p: [Real; 2], q: [Real; 2]) -> Real {
    det2(p, q).atan2(dot2(p, q))
}

fn winding_octant(y: Real, x: Real) -> Option<i32> {
    if y > 0.0 {
        if x >= 0.0 {
            return Some(if y <= x { 0 } else { 1 });
        } else if x < 0.0 {
            return Some(if y >= -x { 2 } else { 3 });
        }
    } else if y < 0.0 {
        if x >= 0.0 {
            return Some(if -y <= x { -1 } else { -2 });
        } else if x < 0.0 {
            return Some(if -y >= -x { -3 } else { -4 });
        }
    } else if y == 0.0 && x > 0.0 {
        return Some(0);
    }
    None
}

/// Winding of end0 -> side -> end1 when the side point forces a wrap.
fn wrap_side_winding(end: [Real; 4], side: [Real; 2], clear: bool) -> Option<Real> {
    let e0 = [end[0], end[1]];
    let e1 = [end[2], end[3]];
    let (y1, x1) = (det2(e0, side), dot2(e0, side));
    let (y2, x2) = (det2(side, e1), dot2(side, e1));
    if clear {
        let (y3, x3) = (det2(e0, e1), dot2(e0, e1));
        let octants = (
            winding_octant(y1, x1),
            winding_octant(y2, x2),
            winding_octant(y3, x3),
        );
        let mut diff = 0;
        let ok = if let (Some(o1), Some(o2), Some(o3)) = octants {
            diff = o1 + o2 - o3;
            if (-2..=1).contains(&diff) {
                return None;
            }
            true
        } else {
            false
        };
        let wside = y1.atan2(x1) + y2.atan2(x2);
        if (!ok || (diff < 6 && diff > -7)) && (wside - y3.atan2(x3)).abs() < std::f64::consts::PI {
            return None;
        }
        return Some(wside);
    }
    Some(y1.atan2(x1) + y2.atan2(x2))
}

fn tangent_pair(end: [Real; 4], radius: Real, sgn: Real) -> [Real; 4] {
    let sqrad = radius * radius;
    let sqlen0 = end[0] * end[0] + end[1] * end[1];
    let sqlen1 = end[2] * end[2] + end[3] * end[3];
    let sqrt0 = (sqlen0 - sqrad).sqrt();
    let sqrt1 = (sqlen1 - sqrad).sqrt();
    [
        (end[0] * sqrad + sgn * radius * end[1] * sqrt0) / sqlen0,
        (end[1] * sqrad - sgn * radius * end[0] * sqrt0) / sqlen0,
        (end[2] * sqrad - sgn * radius * end[3] * sqrt1) / sqlen1,
        (end[3] * sqrad + sgn * radius * end[2] * sqrt1) / sqlen1,
    ]
}

/// 2-D circle wrap of the span `end[0..2] -> end[2..4]`; tangent points and arc length.
fn wrap_circle(end: [Real; 4], side: Option<[Real; 2]>, radius: Real) -> Option<([Real; 4], Real)> {
    let sqlen0 = end[0] * end[0] + end[1] * end[1];
    let sqlen1 = end[2] * end[2] + end[3] * end[3];
    let sqrad = radius * radius;
    if sqlen0 < sqrad || sqlen1 < sqrad || radius < MINVAL {
        return None;
    }
    let dif = [end[2] - end[0], end[3] - end[1]];
    let dd = dif[0] * dif[0] + dif[1] * dif[1];
    if dd < MINVAL {
        return None;
    }
    let a = (-(dif[0] * end[0] + dif[1] * end[1]) / dd).clamp(0.0, 1.0);
    let tmp = [a * dif[0] + end[0], a * dif[1] + end[1]];
    let clear = tmp[0] * tmp[0] + tmp[1] * tmp[1] > sqrad;
    let e0 = [end[0], end[1]];
    let e1 = [end[2], end[3]];

    if let Some(side) = side {
        let wside = wrap_side_winding(end, side, clear)?;
        let sgn = if wside > 0.0 { -1.0 } else { 1.0 };
        let pnt = tangent_pair(end, radius, sgn);
        let (t0, t1) = ([pnt[0], pnt[1]], [pnt[2], pnt[3]]);
        if is_intersect(e0, t0, e1, t1) {
            return None;
        }
        let arc = wside - winding_angle(e0, t0) - winding_angle(t1, e1);
        return Some((pnt, radius * arc.abs()));
    }

    if clear {
        return None;
    }
    let mut sol = [[0.0; 4]; 2];
    let mut good = [0.0; 2];
    let mut isect = [false; 2];
    for i in 0..2 {
        let sgn = if i == 0 { 1.0 } else { -1.0 };
        sol[i] = tangent_pair(end, radius, sgn);
        let tx = sol[i][0] - sol[i][2];
        let ty = sol[i][1] - sol[i][3];
        good[i] = -(tx * tx + ty * ty);
        isect[i] = is_intersect(e0, [sol[i][0], sol[i][1]], e1, [sol[i][2], sol[i][3]]);
        if isect[i] {
            good[i] = -10000.0;
        }
    }
    let i = if good[0] > good[1] { 0 } else { 1 };
    if isect[i] {
        return None;
    }
    let pnt = sol[i];
    let len = length_circle([pnt[0], pnt[1]], [pnt[2], pnt[3]], i == 1, radius);
    Some((pnt, len))
}

/// 2-D inside wrap: single tangent point on the circle between both ends.
fn wrap_inside(end: [Real; 4], radius: Real) -> Option<[Real; 4]> {
    const MAXITER: usize = 20;
    const TOLERANCE: Real = 1e-6;
    let len0 = (end[0] * end[0] + end[1] * end[1]).sqrt();
    let len1 = (end[2] * end[2] + end[3] * end[3]).sqrt();
    let dif = [end[2] - end[0], end[3] - end[1]];
    let dd = dif[0] * dif[0] + dif[1] * dif[1];
    if len0 <= radius || len1 <= radius || radius < MINVAL || len0 < MINVAL || len1 < MINVAL {
        return None;
    }
    if dd > MINVAL {
        let a = -(dif[0] * end[0] + dif[1] * end[1]) / dd;
        if a > 0.0 && a < 1.0 {
            let t = [end[0] + a * dif[0], end[1] + a * dif[1]];
            if (t[0] * t[0] + t[1] * t[1]).sqrt() <= radius {
                return None;
            }
        }
    }
    let mut mid = [(end[0] + end[2]) / 2.0, (end[1] + end[3]) / 2.0];
    let n = (mid[0] * mid[0] + mid[1] * mid[1]).sqrt().max(MINVAL);
    mid = [mid[0] / n * radius, mid[1] / n * radius];
    let fallback = [mid[0], mid[1], mid[0], mid[1]];

    let a_ = radius / len0;
    let b_ = radius / len1;
    let cos_g = (len0 * len0 + len1 * len1 - dd) / (2.0 * len0 * len1);
    if cos_g < -1.0 + MINVAL {
        return None;
    } else if cos_g > 1.0 - MINVAL {
        return Some(fallback);
    }
    let g = cos_g.acos();
    let mut phi = std::f64::consts::FRAC_PI_2;
    let mut z = phi.sin();
    let mut f = (a_ * z).asin() + (b_ * z).asin() - 2.0 * phi + g;
    if f > 0.0 {
        return Some(fallback);
    }
    let mut iter = 0;
    while iter < MAXITER && f.abs() > TOLERANCE {
        let df = phi.cos()
            * (a_ / (1.0 - z * z * a_ * a_).sqrt().max(MINVAL)
                + b_ / (1.0 - z * z * b_ * b_).sqrt().max(MINVAL))
            - 2.0;
        if df > -MINVAL {
            return Some(fallback);
        }
        let phi1 = phi - f / df;
        if phi1 > phi {
            return Some(fallback);
        }
        phi = phi1;
        z = phi.sin();
        f = (a_ * z).asin() + (b_ * z).asin() - 2.0 * phi + g;
        if f > TOLERANCE {
            return Some(fallback);
        }
        iter += 1;
    }
    if iter >= MAXITER {
        return Some(fallback);
    }
    let (vec, ang) = if end[0] * end[3] - end[1] * end[2] > 0.0 {
        ([end[0], end[1]], phi - (a_ * z).asin())
    } else {
        ([end[2], end[3]], phi - (b_ * z).asin())
    };
    let n = (vec[0] * vec[0] + vec[1] * vec[1]).sqrt();
    let v = [vec[0] / n, vec[1] / n];
    let p = [
        radius * (ang.cos() * v[0] - ang.sin() * v[1]),
        radius * (ang.sin() * v[0] + ang.cos() * v[1]),
    ];
    Some([p[0], p[1], p[0], p[1]])
}

/// Wrap the span `x0 -> x1` around an object at `center` with orientation `frame`.
///
/// Returns `None` when the straight span does not touch the object (or the
/// geometry is degenerate); the caller then uses the straight segment.
#[must_use]
pub fn wrap_span(
    x0: Vec3,
    x1: Vec3,
    center: Vec3,
    frame: Mat3,
    radius: Real,
    kind: WrapKind,
    side: Option<Vec3>,
) -> Option<Wrap> {
    let ft = frame.transpose();
    let p0 = ft * (x0 - center);
    let p1 = ft * (x1 - center);
    let minsq = MINVAL * MINVAL;
    if p0.length_squared() < minsq || p1.length_squared() < minsq {
        return None;
    }
    let (ax0, ax1) = match kind {
        WrapKind::Sphere => {
            let a0 = p0.normalize();
            let mut normal = p0.cross(p1);
            if normal.length() < MINVAL {
                let mut i = 0;
                if a0.y.abs() > a0.x.abs() && a0.y.abs() > a0.z.abs() {
                    i = 1;
                }
                if a0.z.abs() > a0.x.abs() && a0.z.abs() > a0.y.abs() {
                    i = 2;
                }
                let mut a1 = Vec3::ONE;
                a1[i] = 0.0;
                normal = a0.cross(a1);
            }
            let normal = normal.normalize();
            (a0, normal.cross(a0).normalize())
        }
        WrapKind::Cylinder => (Vec3::X, Vec3::Y),
    };
    let d = [p0.dot(ax0), p0.dot(ax1), p1.dot(ax0), p1.dot(ax1)];

    let (pnt, mut wlen) = match side {
        Some(side) => {
            let s = ft * (side - center);
            if radius > 0.0 && s.length_squared() < radius * radius {
                (wrap_inside(d, radius)?, 0.0)
            } else {
                let sd = [s.dot(ax0), s.dot(ax1)];
                let n = (sd[0] * sd[0] + sd[1] * sd[1]).sqrt().max(MINVAL);
                wrap_circle(d, Some([sd[0] / n * radius, sd[1] / n * radius]), radius)?
            }
        }
        None => wrap_circle(d, None, radius)?,
    };

    let mut r0 = ax0 * pnt[0] + ax1 * pnt[1];
    let mut r1 = ax0 * pnt[2] + ax1 * pnt[3];
    if kind == WrapKind::Cylinder {
        let l0 = ((p0.x - r0.x).powi(2) + (p0.y - r0.y).powi(2)).sqrt();
        let l1 = ((p1.x - r1.x).powi(2) + (p1.y - r1.y).powi(2)).sqrt();
        let total = l0 + wlen + l1;
        r0.z = p0.z + (p1.z - p0.z) * l0 / total;
        r1.z = p0.z + (p1.z - p0.z) * (l0 + wlen) / total;
        let height = (r1.z - r0.z).abs();
        wlen = (wlen * wlen + height * height).sqrt();
    }
    Some(Wrap {
        first: frame * r0 + center,
        second: frame * r1 + center,
        length: wlen,
    })
}
