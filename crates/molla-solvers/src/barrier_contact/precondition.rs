use super::*;

/// `a bᵀ`.
fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

impl BarrierShell {
    /// Inverse 3x3 diagonal blocks of the projected Hessian [`Self::hessian_mul_materials`]
    /// applies at `x`, one per vertex; zero for affine-body proxies.
    pub(super) fn block_jacobi(
        &self,
        x: &[Vec3],
        h: Real,
        pairs: &[SelfPair],
        tangents: &[MaterialResponse],
    ) -> Vec<Mat3> {
        let h2 = h * h;
        let mut d: Vec<Mat3> = (0..x.len())
            .map(|i| match self.proxy_of[i] {
                None => Mat3::IDENTITY * self.masses[i],
                Some(_) => Mat3::ZERO,
            })
            .collect();
        for s in &self.springs {
            let span = x[s.b as usize] - x[s.a as usize];
            let len = span.length().max(1.0e-12);
            let along = outer(span / len, span / len);
            let t = (1.0 - s.rest / len).max(0.0);
            let mut block = (Mat3::IDENTITY - along) * (h2 * s.k * t) + along * (h2 * s.k);
            if self.params.strain_limit.is_some() {
                let (_, _, ddb) = self.strain_barrier_terms(s, len / s.rest);
                if ddb > 0.0 {
                    block += along * (h2 * ddb / (s.rest * s.rest));
                }
            }
            d[s.a as usize] += block;
            d[s.b as usize] += block;
        }
        for t in &self.tets {
            let g = Self::tet_volume_grads(x, t.ids);
            for (k, gk) in g.iter().enumerate() {
                d[t.ids[k] as usize] += outer(*gk, *gk) * (h2 * t.kv);
            }
        }
        for (index, element) in self.elastic_elements.iter().enumerate() {
            let weights = element.shape_gradients();
            for (i, &id) in element.vertices().iter().enumerate() {
                if self.pinned[id as usize] {
                    continue;
                }
                let w = weights[i];
                let column = |e: Vec3| tangents[index].hessian_mul(outer(e, w)) * w * h2;
                d[id as usize] +=
                    Mat3::from_cols(column(Vec3::X), column(Vec3::Y), column(Vec3::Z));
            }
        }
        for (i, xi) in x.iter().enumerate() {
            if self.pinned[i] {
                continue;
            }
            let kappa = self.barrier_kappa(i, h);
            for ob in &self.obstacles {
                let (dist, grad_d) = ob.distance(*xi);
                let (_, _, ddb) = self.barrier(dist, kappa);
                if ddb > 0.0 {
                    d[i] += outer(grad_d, grad_d) * (h2 * ddb);
                }
            }
        }
        for pair in pairs {
            let (diff, stencil) = self.pair_geometry(pair, x);
            let n = diff / diff.length().max(1.0e-12);
            let (_, _, ddb) = self.barrier(diff.length().max(1.0e-12), self.pair_kappa(pair, h));
            if ddb > 0.0 {
                for (idx, w) in stencil {
                    d[idx as usize] += outer(n, n) * (h2 * ddb * w * w);
                }
            }
        }
        let ew = self.params.friction_epsv * h;
        let mu_s = self.params.friction_mu * self.params.friction_mu_s_scale.max(1.0);
        let slip_block = |lambda: Real, n: Vec3, ut: Vec3| {
            let plane = Mat3::IDENTITY - outer(n, n);
            let s = ut.length();
            if s > 1.0e-15 {
                let (g, gp) = self.friction_g(lambda, s, ew);
                let along = outer(ut / s, ut / s);
                along * gp + (plane - along) * (g / s)
            } else {
                plane * (mu_s * lambda / ew)
            }
        };
        for fc in &self.lagged_friction {
            let i = fc.vertex as usize;
            let u = x[i] - fc.anchor;
            d[i] += slip_block(fc.lambda, fc.n, u - fc.n * fc.n.dot(u));
        }
        for pf in &self.lagged_pair_friction {
            let block = slip_block(pf.lambda, pf.n, self.pair_slip(pf, x));
            for (idx, w) in pf.stencil {
                d[idx as usize] += block * (w * w);
            }
        }
        d.iter()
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
}
