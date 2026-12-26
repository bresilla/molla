//! Rounding floor of the Newton gradient, measured where a solve stops.

use super::*;

impl BarrierShell {
    /// Accepts a stopped Newton solve as converged when its residual lies within
    /// `FLOOR_MARGIN` times the rounding floor of the gradient at `x` and `poses`, and the
    /// projected Newton step left, at most `‖∇E‖₂` over the smallest inertia, is within
    /// `FLOOR_REACH` of d̂.
    pub(super) fn judge_stop(
        &mut self,
        stats: &mut BarrierStepStats,
        (x, x_tilde): (&[Vec3], &[Vec3]),
        (poses, body_tilde): (&[(Vec3, Mat3)], &[(Vec3, Mat3)]),
        h: Real,
        scale: Real,
    ) -> Result<()> {
        let (floor, gradient) = self.gradient_floor(x, x_tilde, poses, body_tilde, h)?;
        let floor = floor / scale;
        let inertia = self.inertia_floor();
        let reach = if inertia > 0.0 {
            gradient / inertia
        } else {
            Real::INFINITY
        };
        stats.floor = stats.floor.max(floor);
        stats.floor_reach = stats.floor_reach.max(reach);
        if stats.residual <= FLOOR_MARGIN * floor && reach <= FLOOR_REACH * self.params.dhat {
            stats.hit_iter_cap = false;
            stats.stalled = false;
            stats.at_floor += 1;
        }
        Ok(())
    }

    /// Smallest eigenvalue bound of the inertia: the free vertex masses, the body masses and
    /// the Gershgorin bounds of the bodies' affine inertia.
    fn inertia_floor(&self) -> Real {
        let vertices = self
            .masses
            .iter()
            .zip(&self.pinned)
            .zip(&self.proxy_of)
            .filter(|((_, pinned), proxy)| !**pinned && proxy.is_none())
            .map(|((m, _), _)| *m)
            .fold(Real::INFINITY, Real::min);
        self.affine_bodies.iter().fold(vertices, |lowest, body| {
            let j = body.j_mat.to_cols_array_2d();
            (0..3)
                .map(|i| {
                    j[i][i]
                        - (0..3)
                            .filter(|&k| k != i)
                            .map(|k| j[k][i].abs())
                            .sum::<Real>()
                })
                .fold(lowest.min(body.mass), Real::min)
        })
    }

    /// Largest change of the reduced gradient when every free coordinate and every body pose
    /// entry moves by one unit in the last place, over four sign patterns, and the reduced
    /// gradient's 2-norm.
    fn gradient_floor(
        &mut self,
        x: &[Vec3],
        x_tilde: &[Vec3],
        poses: &[(Vec3, Mat3)],
        body_tilde: &[(Vec3, Mat3)],
        h: Real,
    ) -> Result<(Real, Real)> {
        let pairs = self.self_candidates(x);
        let base = self.reduced_gradient(x, x_tilde, poses, body_tilde, h, &pairs)?;
        let mut seed: u64 = 0x9E37_79B9;
        let mut nudge = |v: Real| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if seed >> 63 == 1 {
                v.next_up()
            } else {
                v.next_down()
            }
        };
        let mut floor: Real = 0.0;
        for _ in 0..4 {
            let mut moved = |v: Vec3| Vec3::new(nudge(v.x), nudge(v.y), nudge(v.z));
            let moved_poses: Vec<(Vec3, Mat3)> = poses
                .iter()
                .map(|&(p, a)| {
                    let p = moved(p);
                    (
                        p,
                        Mat3::from_cols(moved(a.x_axis), moved(a.y_axis), moved(a.z_axis)),
                    )
                })
                .collect();
            let mut xs = x.to_vec();
            for (i, xi) in xs.iter_mut().enumerate() {
                if !self.pinned[i] && self.proxy_of[i].is_none() {
                    *xi = moved(*xi);
                }
            }
            for (body, &(p, a)) in self.affine_bodies.iter().zip(&moved_poses) {
                for k in 0..body.proxy_count {
                    xs[body.proxy_start + k] = a * body.rest[k] + p;
                }
            }
            let g = self.reduced_gradient(&xs, x_tilde, &moved_poses, body_tilde, h, &pairs)?;
            floor = g
                .iter()
                .zip(&base)
                .map(|(a, b)| (a - b).abs())
                .fold(floor, Real::max);
        }
        self.prepare_strain(x)?;
        self.prepare_hinges(x);
        Ok((floor, base.iter().map(|g| g * g).sum::<Real>().sqrt()))
    }

    /// Gradient over the vertices that are not body proxies, then over the body poses.
    fn reduced_gradient(
        &mut self,
        x: &[Vec3],
        x_tilde: &[Vec3],
        poses: &[(Vec3, Mat3)],
        body_tilde: &[(Vec3, Mat3)],
        h: Real,
        pairs: &[SelfPair],
    ) -> Result<Vec<Real>> {
        self.prepare_strain(x)?;
        self.prepare_hinges(x);
        let mut g = vec![Vec3::ZERO; x.len()];
        self.gradient(x, x_tilde, h, pairs, &mut g);
        let mut out = Vec::with_capacity(3 * g.len());
        for (gi, proxy) in g.iter().zip(&self.proxy_of) {
            if proxy.is_none() {
                out.extend(gi.to_array());
            }
        }
        for (gp, ga) in self.abd_body_gradient(&g, poses, body_tilde, h) {
            out.extend(gp.to_array());
            out.extend(ga.to_cols_array());
        }
        Ok(out)
    }
}
