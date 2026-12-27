//! Woven sheet: stretch along the warp and weft threads and shear between them.

use super::{
    ElasticMaterial, MaterialHessian, MaterialResponse, VertexBlock, deformation, invalid,
};
use crate::{Mat3, Real, Vec3};
use molla_core::Result;

/// Woven sheet with stiffness per unit volume (Pa) along the warp, along the weft and in shear.
/// With `u`, `v` the deformed warp and weft, the columns of the membrane's deformation
/// gradient in a rest frame along the threads, its energy density is
/// `warp/2 (|u| - 1)² + weft/2 (|v| - 1)² + shear/2 (u · v)²`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Woven {
    pub warp: Real,
    pub weft: Real,
    pub shear: Real,
}

/// Selector of a woven membrane after the isotropic [`super::ElasticModel`]s.
pub const WOVEN_SELECTOR: u32 = 3;

/// Thread stretch `|f|` with its energy slope and projected tangent `k (t I + (1 - t) d dᵀ)`,
/// `t = max(1 - 1/|f|, 0)`, per unit stiffness.
fn thread(f: Vec3) -> (Vec3, Real, Vec3) {
    let length = f.length();
    (
        f * (1.0 - 1.0 / length),
        (1.0 - 1.0 / length).max(0.0),
        f / length,
    )
}

/// Positive part of the shear tangent `g gᵀ + I6 H` over `[u; v]`, `g = [v; u]` and `H` the
/// swap of the two columns: the eigenvalue `(I2 + √(I2² + 12 I6²)) / 2` with its vector `q`
/// in the span of the halves of `g` that `H` keeps and flips, and `|I6|` on the rest of the
/// half whose sign matches `I6`, given as its axis `e` and sign `s`.
struct ShearTangent {
    top: Real,
    q: [Vec3; 2],
    i6: Real,
    s: Real,
    e: Vec3,
}

fn shear_tangent(u: Vec3, v: Vec3) -> ShearTangent {
    let i6 = u.dot(v);
    let i2 = u.length_squared() + v.length_squared();
    let (sum, diff) = (u + v, v - u);
    let (a, b) = (0.5 * sum.length_squared(), 0.5 * diff.length_squared());
    let top = 0.5 * (i2 + (i2 * i2 + 12.0 * i6 * i6).sqrt());
    let c = (a * b).sqrt();
    let first = (c, top - a - i6);
    let second = (top - b + i6, c);
    let (y0, y1) = if first.0.hypot(first.1) >= second.0.hypot(second.1) {
        first
    } else {
        second
    };
    let half = |w: Vec3| {
        if w == Vec3::ZERO {
            Vec3::ZERO
        } else {
            w.normalize()
        }
    };
    let (plus, minus) = (half(sum), half(diff));
    let q = [plus * y0 + minus * y1, plus * y0 - minus * y1];
    let norm = (q[0].length_squared() + q[1].length_squared()).sqrt();
    let q = if norm > 0.0 {
        [q[0] / norm, q[1] / norm]
    } else {
        [Vec3::ZERO; 2]
    };
    let (s, e) = if i6 >= 0.0 {
        (1.0, plus)
    } else {
        (-1.0, minus)
    };
    ShearTangent { top, q, i6, s, e }
}

impl Woven {
    pub fn validate(&self) -> Result<()> {
        let fine = |k: Real| k.is_finite() && k >= 0.0;
        if !fine(self.warp) || !fine(self.weft) || !fine(self.shear) {
            return Err(invalid("woven coefficients"));
        }
        Ok(())
    }

    /// Energy density of a membrane deformation gradient; column 2 is ignored.
    pub fn energy(&self, f: Mat3) -> Result<Real> {
        self.validate()?;
        let (f, _) = deformation(f, 2)?;
        let (u, v) = (f.x_axis, f.y_axis);
        Ok(0.5 * self.warp * (u.length() - 1.0).powi(2)
            + 0.5 * self.weft * (v.length() - 1.0).powi(2)
            + 0.5 * self.shear * u.dot(v).powi(2))
    }

    /// Energy density, gradient and tangent; `project` keeps the tangent positive
    /// semi-definite by its eigensystem, thread by thread and for the shear.
    pub fn evaluate(&self, f: Mat3, project: bool) -> Result<MaterialResponse> {
        let energy = self.energy(f)?;
        let (u, v) = (f.x_axis, f.y_axis);
        let (gu, tu, du) = thread(u);
        let (gv, tv, dv) = thread(v);
        let i6 = u.dot(v);
        let mut gradient = Mat3::ZERO;
        gradient.x_axis = gu * self.warp + v * (self.shear * i6);
        gradient.y_axis = gv * self.weft + u * (self.shear * i6);
        let mut hessian: MaterialHessian = [[0.0; 9]; 9];
        let raw = |l: Real| 1.0 - 1.0 / l;
        for (c, k, t, d) in [
            (0, self.warp, if project { tu } else { raw(u.length()) }, du),
            (1, self.weft, if project { tv } else { raw(v.length()) }, dv),
        ] {
            for i in 0..3 {
                for j in 0..3 {
                    let identity = if i == j { 1.0 } else { 0.0 };
                    hessian[3 * c + i][3 * c + j] = k * (t * identity + (1.0 - t) * d[i] * d[j]);
                }
            }
        }
        let cols = [u, v];
        let mut shear = [[0.0; 6]; 6];
        if project {
            let st = shear_tangent(u, v);
            let p = [st.e, st.e * st.s];
            for (a, b) in (0..6).flat_map(|a| (0..6).map(move |b| (a, b))) {
                let (ca, ia, cb, ib) = (a / 3, a % 3, b / 3, b % 3);
                let swap = if ia == ib {
                    if ca == cb { 1.0 } else { st.s }
                } else {
                    0.0
                };
                shear[a][b] = st.top * st.q[ca][ia] * st.q[cb][ib]
                    + st.i6.abs() * (0.5 * swap - 0.5 * p[ca][ia] * p[cb][ib]);
            }
        } else {
            for (a, b) in (0..6).flat_map(|a| (0..6).map(move |b| (a, b))) {
                let (ca, ia, cb, ib) = (a / 3, a % 3, b / 3, b % 3);
                let swap = if ia == ib && ca != cb { i6 } else { 0.0 };
                shear[a][b] = cols[1 - ca][ia] * cols[1 - cb][ib] + swap;
            }
        }
        for a in 0..6 {
            for b in 0..6 {
                hessian[a][b] += self.shear * shear[a][b];
            }
        }
        Ok(MaterialResponse {
            energy,
            gradient,
            hessian,
        })
    }

    /// Force and projected tangent of `measure * psi(F)` at the vertex with gradient weights
    /// `m`, contracted from the eigensystems without forming the 6 x 6 tangent.
    pub fn vertex_block(&self, f: Mat3, m: Vec3, measure: Real) -> Result<VertexBlock> {
        self.validate()?;
        let (f, _) = deformation(f, 2)?;
        if !m.is_finite() || !measure.is_finite() || measure <= 0.0 {
            return Err(invalid("vertex block input"));
        }
        let (u, v) = (f.x_axis, f.y_axis);
        let (gu, tu, du) = thread(u);
        let (gv, tv, dv) = thread(v);
        let i6 = u.dot(v);
        let outer = |w: Vec3| Mat3::from_cols(w * w.x, w * w.y, w * w.z);
        let along = |k: Real, t: Real, d: Vec3, w: Real| {
            (Mat3::from_diagonal(Vec3::splat(t)) + outer(d) * (1.0 - t)) * (k * w * w)
        };
        let st = shear_tangent(u, v);
        let q = st.q[0] * m.x + st.q[1] * m.y;
        let twin = 0.5 * (m.x + st.s * m.y).powi(2);
        let shear = outer(q) * st.top + (Mat3::IDENTITY - outer(st.e)) * (st.i6.abs() * twin);
        let force = -((gu * self.warp + v * (self.shear * i6)) * m.x
            + (gv * self.weft + u * (self.shear * i6)) * m.y);
        let hessian =
            along(self.warp, tu, du, m.x) + along(self.weft, tv, dv, m.y) + shear * self.shear;
        let block = VertexBlock {
            force: force * measure,
            hessian: hessian * measure,
        };
        if !block.force.is_finite() || !block.hessian.is_finite() {
            return Err(invalid("nonfinite vertex block"));
        }
        Ok(block)
    }
}

/// Energy density law of an element: an isotropic elastic material, or a woven sheet.
#[derive(Clone, Copy, Debug)]
pub enum ElementLaw {
    Elastic(ElasticMaterial),
    Woven(Woven),
}

impl From<ElasticMaterial> for ElementLaw {
    fn from(material: ElasticMaterial) -> Self {
        Self::Elastic(material)
    }
}

impl From<Woven> for ElementLaw {
    fn from(woven: Woven) -> Self {
        Self::Woven(woven)
    }
}

impl ElementLaw {
    pub fn validate(&self, dimensions: usize) -> Result<()> {
        match self {
            Self::Elastic(m) => m.validate(dimensions),
            Self::Woven(w) if dimensions == 2 => w.validate(),
            Self::Woven(_) => Err(invalid("woven law on a solid")),
        }
    }

    pub fn energy(&self, f: Mat3, dimensions: usize) -> Result<Real> {
        self.validate(dimensions)?;
        match self {
            Self::Elastic(m) => m.energy(f, dimensions),
            Self::Woven(w) => w.energy(f),
        }
    }

    pub fn evaluate(&self, f: Mat3, dimensions: usize, project: bool) -> Result<MaterialResponse> {
        self.validate(dimensions)?;
        match self {
            Self::Elastic(m) => m.evaluate(f, dimensions, project),
            Self::Woven(w) => w.evaluate(f, project),
        }
    }

    pub fn vertex_block(
        &self,
        f: Mat3,
        m: Vec3,
        measure: Real,
        dimensions: usize,
    ) -> Result<VertexBlock> {
        self.validate(dimensions)?;
        match self {
            Self::Elastic(material) => material.vertex_block(f, m, measure, dimensions),
            Self::Woven(w) => w.vertex_block(f, m, measure),
        }
    }

    /// Selector and coefficients as solver buffers hold them: an elastic model's selector with
    /// `(mu, lambda, 0)`, or [`WOVEN_SELECTOR`] with `(warp, shear, weft)`.
    pub fn encode(&self) -> (u32, [Real; 3]) {
        match self {
            Self::Elastic(m) => (m.model as u32, [m.mu, m.lambda, 0.0]),
            Self::Woven(w) => (WOVEN_SELECTOR, [w.warp, w.shear, w.weft]),
        }
    }

    /// Inverse of [`Self::encode`].
    pub fn decode(selector: u32, c: [Real; 3]) -> Result<Self> {
        Ok(if selector == WOVEN_SELECTOR {
            Self::Woven(Woven {
                warp: c[0],
                weft: c[2],
                shear: c[1],
            })
        } else {
            Self::Elastic(ElasticMaterial {
                model: super::ElasticModel::try_from(selector)?,
                mu: c[0],
                lambda: c[1],
            })
        })
    }
}
