use super::*;

impl BarrierShell {
    /// Inverse 3x3 diagonal blocks of the Hessian at `x`, one per vertex; zero for
    /// affine-body proxies.
    pub(super) fn block_jacobi(&self, x: &[Vec3], h: Real, lin: &Linearization) -> Vec<Mat3> {
        self.invert_blocks(&self.vertex_blocks(x, h, lin))
    }

    /// Inverses of `blocks`: a pinned vertex's mass, zero for a proxy.
    pub(super) fn invert_blocks(&self, blocks: &[Mat3]) -> Vec<Mat3> {
        blocks
            .iter()
            .enumerate()
            .map(|(i, block)| {
                if self.pinned[i] {
                    Mat3::IDENTITY / self.masses[i]
                } else if self.proxy_of[i].is_some() {
                    Mat3::ZERO
                } else {
                    block.inverse()
                }
            })
            .collect()
    }

    /// Cholesky factors of each affine body's 12x12 Hessian block over (p, A by columns) at
    /// pose `a`: mass, affine inertia, the orthogonality Gauss term and Jᵀ B J over the
    /// proxies' vertex blocks `blocks`; `None` where the block is not positive definite.
    pub(super) fn body_blocks(
        &self,
        blocks: &[Mat3],
        poses: &[(Vec3, Mat3)],
        h: Real,
    ) -> Vec<Option<BodyFactor>> {
        self.affine_bodies
            .iter()
            .zip(poses)
            .map(|(body, &(_, a))| {
                let mut m = [[0.0; 12]; 12];
                for r in 0..3 {
                    m[r][r] = body.mass;
                    for c in 0..3 {
                        for d in 0..3 {
                            m[3 + 3 * c + r][3 + 3 * d + r] += body.j_mat.col(c)[d];
                        }
                    }
                }
                for d in 0..3 {
                    for s in 0..3 {
                        let mut unit = Mat3::ZERO;
                        unit.col_mut(d)[s] = 1.0;
                        let column = Self::ortho_hess_mul(a, unit, body.kappa_ortho) * (h * h);
                        for c in 0..3 {
                            for r in 0..3 {
                                m[3 + 3 * c + r][3 + 3 * d + s] += column.col(c)[r];
                            }
                        }
                    }
                }
                for (k, rest) in body.rest.iter().enumerate() {
                    let block = blocks[body.proxy_start + k];
                    let w = [1.0, rest.x, rest.y, rest.z];
                    for (i, wi) in w.iter().enumerate() {
                        for (j, wj) in w.iter().enumerate() {
                            for r in 0..3 {
                                for c in 0..3 {
                                    m[3 * i + r][3 * j + c] += wi * wj * block.col(c)[r];
                                }
                            }
                        }
                    }
                }
                BodyFactor::new(m)
            })
            .collect()
    }
}

/// Lower Cholesky factor of a 12x12 symmetric positive definite matrix.
pub(super) struct BodyFactor([[Real; 12]; 12]);

impl BodyFactor {
    fn new(m: [[Real; 12]; 12]) -> Option<Self> {
        let mut l = [[0.0; 12]; 12];
        for i in 0..12 {
            for j in 0..=i {
                let sum = m[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<Real>();
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        return None;
                    }
                    l[i][i] = sum.sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
        Some(Self(l))
    }

    /// The (p, A) solving the factored block against the residual (`p`, `a`).
    pub(super) fn solve(&self, p: Vec3, a: Mat3) -> (Vec3, Mat3) {
        let l = &self.0;
        let mut z = [0.0; 12];
        for r in 0..3 {
            z[r] = p[r];
            for c in 0..3 {
                z[3 + 3 * c + r] = a.col(c)[r];
            }
        }
        for i in 0..12 {
            z[i] = (z[i] - (0..i).map(|k| l[i][k] * z[k]).sum::<Real>()) / l[i][i];
        }
        for i in (0..12).rev() {
            z[i] = (z[i] - (i + 1..12).map(|k| l[k][i] * z[k]).sum::<Real>()) / l[i][i];
        }
        let mut dp = Vec3::ZERO;
        let mut da = Mat3::ZERO;
        for r in 0..3 {
            dp[r] = z[r];
            for c in 0..3 {
                da.col_mut(c)[r] = z[3 + 3 * c + r];
            }
        }
        (dp, da)
    }
}
