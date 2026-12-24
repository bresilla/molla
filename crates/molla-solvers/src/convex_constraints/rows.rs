//! Constraint rows: sparse Jacobian, reference acceleration and regularizer.

use molla_core::{Error, Result};
use molla_math::Real;
use molla_sim::{SolImp, SolRef};

use super::FrictionCone;
use super::tree::{TreeMass, TreeWork};

pub(crate) const MINVAL: Real = 1.0e-15;
const MIN_MU: Real = 1.0e-5;

/// Kind of a constraint block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConstraintKind {
    /// Bilateral rows (welds, connects, joint equalities, locked joints).
    Equality,
    /// One row whose force is bounded by `|f| <= frictionloss`.
    FrictionLoss,
    /// One unilateral row (joint limit, compliance bound).
    Limit,
    /// Contact without friction (condim 1).
    ContactFrictionless,
    /// Contact with a pyramidal cone: `2 (condim - 1)` unilateral edge rows.
    ContactPyramidal,
    /// Contact with an elliptic cone: normal row then `condim - 1` friction rows.
    ContactElliptic,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Block {
    pub kind: ConstraintKind,
    pub row: usize,
    pub len: usize,
    pub dim: usize,
    pub mu: [Real; 5],
    pub mu_reg: Real,
    pub solref: SolRef,
    pub solimp: SolImp,
    pub tag: u64,
}

/// Constraint rows of one step, in MuJoCo's soft convex formulation.
///
/// Rows are added in blocks; [`Self::prepare`] then computes the row
/// velocities, the diagonal of `J M^{-1} J'`, the regularizer `R` and the
/// reference acceleration `aref` from `solref`/`solimp`.
#[derive(Clone, Debug)]
pub struct ConstraintRows {
    nv: usize,
    cone: FrictionCone,
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) col: Vec<u32>,
    pub(crate) val: Vec<Real>,
    pub(crate) pos: Vec<Real>,
    pub(crate) margin: Vec<Real>,
    pub(crate) vel_offset: Vec<Real>,
    pub(crate) acc_bias: Vec<Real>,
    pub(crate) weight: Vec<Real>,
    pub(crate) floss: Vec<Real>,
    pub(crate) blocks: Vec<Block>,
    pub(crate) vel: Vec<Real>,
    pub(crate) diag_a: Vec<Real>,
    pub(crate) r: Vec<Real>,
    pub(crate) d: Vec<Real>,
    pub(crate) aref: Vec<Real>,
    merge: Vec<(u32, Real)>,
}

impl ConstraintRows {
    #[must_use]
    pub fn new(nv: usize, cone: FrictionCone) -> Self {
        Self {
            nv,
            cone,
            row_ptr: vec![0],
            col: Vec::new(),
            val: Vec::new(),
            pos: Vec::new(),
            margin: Vec::new(),
            vel_offset: Vec::new(),
            acc_bias: Vec::new(),
            weight: Vec::new(),
            floss: Vec::new(),
            blocks: Vec::new(),
            vel: Vec::new(),
            diag_a: Vec::new(),
            r: Vec::new(),
            d: Vec::new(),
            aref: Vec::new(),
            merge: Vec::new(),
        }
    }

    /// Drop every row and resize for `nv` dofs.
    pub fn reset(&mut self, nv: usize, cone: FrictionCone) {
        self.nv = nv;
        self.cone = cone;
        self.row_ptr.clear();
        self.row_ptr.push(0);
        for v in [
            &mut self.val,
            &mut self.pos,
            &mut self.margin,
            &mut self.vel_offset,
            &mut self.acc_bias,
            &mut self.weight,
            &mut self.floss,
            &mut self.vel,
            &mut self.diag_a,
            &mut self.r,
            &mut self.d,
            &mut self.aref,
        ] {
            v.clear();
        }
        self.col.clear();
        self.blocks.clear();
    }

    #[must_use]
    pub fn nv(&self) -> usize {
        self.nv
    }

    #[must_use]
    pub fn cone(&self) -> FrictionCone {
        self.cone
    }

    /// Number of rows.
    #[must_use]
    pub fn nefc(&self) -> usize {
        self.row_ptr.len() - 1
    }

    #[must_use]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    #[must_use]
    pub fn block_kind(&self, block: usize) -> ConstraintKind {
        self.blocks[block].kind
    }

    /// Rows of `block`.
    #[must_use]
    pub fn block_rows(&self, block: usize) -> std::ops::Range<usize> {
        let b = &self.blocks[block];
        b.row..b.row + b.len
    }

    /// Caller tag of `block`.
    #[must_use]
    pub fn block_tag(&self, block: usize) -> u64 {
        self.blocks[block].tag
    }

    /// Contact dimensionality of `block` (rows for non-contacts).
    #[must_use]
    pub fn block_dim(&self, block: usize) -> usize {
        self.blocks[block].dim
    }

    /// Friction coefficients of a contact block.
    #[must_use]
    pub fn block_friction(&self, block: usize) -> [Real; 5] {
        self.blocks[block].mu
    }

    /// Sparse Jacobian row.
    #[must_use]
    pub fn jacobian_row(&self, row: usize) -> (&[u32], &[Real]) {
        let range = self.row_ptr[row]..self.row_ptr[row + 1];
        (&self.col[range.clone()], &self.val[range])
    }

    /// Regularizer `R` of each row (after [`Self::prepare`]).
    #[must_use]
    pub fn regularizer(&self) -> &[Real] {
        &self.r
    }

    /// Reference acceleration of each row (after [`Self::prepare`]).
    #[must_use]
    pub fn reference_acceleration(&self) -> &[Real] {
        &self.aref
    }

    fn push_row(&mut self, terms: &[(usize, Real)], scale_terms: Option<(&[(usize, Real)], Real)>) {
        self.merge.clear();
        self.merge.extend(terms.iter().map(|&(i, v)| (i as u32, v)));
        if let Some((extra, s)) = scale_terms {
            self.merge
                .extend(extra.iter().map(|&(i, v)| (i as u32, v * s)));
        }
        self.merge.sort_unstable_by_key(|e| e.0);
        let mut last: Option<u32> = None;
        for &(i, v) in &self.merge {
            if last == Some(i) {
                *self.val.last_mut().unwrap() += v;
            } else {
                self.col.push(i);
                self.val.push(v);
                last = Some(i);
            }
        }
        self.row_ptr.push(self.col.len());
    }

    fn check_terms(&self, terms: &[(usize, Real)]) -> Result<()> {
        if terms.iter().any(|&(i, v)| i >= self.nv || !v.is_finite()) {
            return Err(Error::Solver(
                "constraint row has an out-of-range dof or a non-finite entry".into(),
            ));
        }
        Ok(())
    }

    fn push_meta(&mut self, pos: Real, margin: Real, vel_offset: Real, floss: Real) {
        self.pos.push(pos);
        self.margin.push(margin);
        self.vel_offset.push(vel_offset);
        self.acc_bias.push(0.0);
        self.weight.push(0.0);
        self.floss.push(floss);
    }

    /// Replace the exact `diag(J M^{-1} J')` of `block` by body inverse
    /// weights: `tran` and `rot` are the summed translational and rotational
    /// weights of the bodies it acts on. Rows 0..3 take `tran`, later rows
    /// `rot`; pyramidal edges take `tran + mu^2 (tran or rot)`.
    pub fn set_body_weights(&mut self, block: usize, tran: Real, rot: Real) -> Result<()> {
        if !(tran.is_finite() && rot.is_finite() && tran >= 0.0 && rot >= 0.0) {
            return Err(Error::Solver(
                "body weights must be finite and nonnegative".into(),
            ));
        }
        let b = self.blocks[block];
        for r in 0..b.len {
            self.weight[b.row + r] = match b.kind {
                ConstraintKind::ContactPyramidal => {
                    let j = r / 2;
                    tran + b.mu[j] * b.mu[j] * if j < 2 { tran } else { rot }
                }
                _ if r < 3 => tran,
                _ => rot,
            };
        }
        Ok(())
    }

    /// Velocity-product acceleration `Jdot qdot` of each row of `block`,
    /// removed from the reference acceleration in [`Self::prepare`].
    pub fn set_bias_acceleration(&mut self, block: usize, values: &[Real]) -> Result<()> {
        let b = self.blocks[block];
        if values.len() != b.len || values.iter().any(|v| !v.is_finite()) {
            return Err(Error::Solver(
                "bias accelerations need one finite value per block row".into(),
            ));
        }
        self.acc_bias[b.row..b.row + b.len].copy_from_slice(values);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_block(
        &mut self,
        kind: ConstraintKind,
        row: usize,
        dim: usize,
        mu: [Real; 5],
        solref: SolRef,
        solimp: SolImp,
        tag: u64,
    ) -> usize {
        self.blocks.push(Block {
            kind,
            row,
            len: self.nefc() - row,
            dim,
            mu,
            mu_reg: mu[0],
            solref,
            solimp,
            tag,
        });
        self.blocks.len() - 1
    }

    /// Bilateral rows with violations `pos` (zero when satisfied).
    pub fn add_equality(
        &mut self,
        rows: &[&[(usize, Real)]],
        pos: &[Real],
        vel_offset: &[Real],
        solref: SolRef,
        solimp: SolImp,
        tag: u64,
    ) -> Result<usize> {
        if rows.is_empty() || pos.len() != rows.len() || vel_offset.len() != rows.len() {
            return Err(Error::Solver(
                "equality rows need one pos and velocity per row".into(),
            ));
        }
        let start = self.nefc();
        for ((terms, &p), &v) in rows.iter().zip(pos).zip(vel_offset) {
            self.check_terms(terms)?;
            self.push_row(terms, None);
            self.push_meta(p, 0.0, v, 0.0);
        }
        Ok(self.push_block(
            ConstraintKind::Equality,
            start,
            rows.len(),
            [0.0; 5],
            solref,
            solimp,
            tag,
        ))
    }

    /// One row whose force magnitude is at most `frictionloss`.
    pub fn add_friction_loss(
        &mut self,
        row: &[(usize, Real)],
        frictionloss: Real,
        vel_offset: Real,
        solref: SolRef,
        solimp: SolImp,
        tag: u64,
    ) -> Result<usize> {
        self.check_terms(row)?;
        if !(frictionloss.is_finite() && frictionloss >= 0.0) {
            return Err(Error::Solver(
                "friction loss must be finite and nonnegative".into(),
            ));
        }
        let start = self.nefc();
        self.push_row(row, None);
        self.push_meta(0.0, 0.0, vel_offset, frictionloss);
        Ok(self.push_block(
            ConstraintKind::FrictionLoss,
            start,
            1,
            [0.0; 5],
            solref,
            solimp,
            tag,
        ))
    }

    /// One unilateral row `j q >= 0` at signed distance `dist` (negative = violated).
    #[allow(clippy::too_many_arguments)]
    pub fn add_limit(
        &mut self,
        row: &[(usize, Real)],
        dist: Real,
        margin: Real,
        vel_offset: Real,
        solref: SolRef,
        solimp: SolImp,
        tag: u64,
    ) -> Result<usize> {
        self.check_terms(row)?;
        let start = self.nefc();
        self.push_row(row, None);
        self.push_meta(dist, margin, vel_offset, 0.0);
        Ok(self.push_block(
            ConstraintKind::Limit,
            start,
            1,
            [0.0; 5],
            solref,
            solimp,
            tag,
        ))
    }

    /// A contact from its frame rows: normal, then two sliding directions,
    /// torsion and two rolling directions, as many as its condim (1, 3, 4 or 6).
    ///
    /// `mu` holds the sliding, sliding, torsional, rolling and rolling coefficients.
    #[allow(clippy::too_many_arguments)]
    pub fn add_contact(
        &mut self,
        frame: &[&[(usize, Real)]],
        vel_offset: &[Real],
        dist: Real,
        margin: Real,
        mu: [Real; 5],
        solref: SolRef,
        solimp: SolImp,
        tag: u64,
    ) -> Result<usize> {
        let dim = frame.len();
        if !matches!(dim, 1 | 3 | 4 | 6) || vel_offset.len() != dim {
            return Err(Error::Solver(
                "contact frames have 1, 3, 4 or 6 rows with one velocity each".into(),
            ));
        }
        if mu.iter().any(|m| !m.is_finite() || *m < 0.0) || !dist.is_finite() {
            return Err(Error::Solver(
                "contact friction and distance must be finite".into(),
            ));
        }
        for terms in frame {
            self.check_terms(terms)?;
        }
        let start = self.nefc();
        let mut mu = mu;
        for m in mu.iter_mut().take(dim.saturating_sub(1)) {
            *m = m.max(MIN_MU);
        }
        if dim == 1 {
            self.push_row(frame[0], None);
            self.push_meta(dist, margin, vel_offset[0], 0.0);
            return Ok(self.push_block(
                ConstraintKind::ContactFrictionless,
                start,
                1,
                mu,
                solref,
                solimp,
                tag,
            ));
        }
        let kind = match self.cone {
            FrictionCone::Pyramidal => {
                for j in 1..dim {
                    for sign in [1.0, -1.0] {
                        let s = sign * mu[j - 1];
                        self.push_row(frame[0], Some((frame[j], s)));
                        self.push_meta(dist, margin, vel_offset[0] + s * vel_offset[j], 0.0);
                    }
                }
                ConstraintKind::ContactPyramidal
            }
            FrictionCone::Elliptic => {
                for (j, terms) in frame.iter().enumerate() {
                    self.push_row(terms, None);
                    self.push_meta(dist, margin, vel_offset[j], 0.0);
                }
                ConstraintKind::ContactElliptic
            }
        };
        Ok(self.push_block(kind, start, dim, mu, solref, solimp, tag))
    }

    /// Row velocities, `diag(J M^{-1} J')` (exact unless body weights are set),
    /// `R`, `D` and `aref` for a
    /// factored `mass`, velocities `qvel`, step `dt` and friction-to-normal
    /// impedance ratio `impratio`.
    pub fn prepare(
        &mut self,
        mass: &TreeMass,
        qvel: &[Real],
        dt: Real,
        impratio: Real,
        work: &mut TreeWork,
    ) -> Result<()> {
        if mass.nv() != self.nv || qvel.len() != self.nv {
            return Err(Error::Solver(
                "constraint rows and mass matrix disagree on nv".into(),
            ));
        }
        let n = self.nefc();
        self.vel.resize(n, 0.0);
        self.diag_a.resize(n, 0.0);
        self.r.resize(n, 0.0);
        self.d.resize(n, 0.0);
        self.aref.resize(n, 0.0);
        for i in 0..n {
            let range = self.row_ptr[i]..self.row_ptr[i + 1];
            let idx = &self.col[range.clone()];
            let val = &self.val[range];
            let mut v = self.vel_offset[i];
            for (&c, &x) in idx.iter().zip(val) {
                v += x * qvel[c as usize];
            }
            self.vel[i] = v;
            self.diag_a[i] = if self.weight[i] > 0.0 {
                self.weight[i]
            } else {
                mass.inv_quadratic(idx, val, work)
            };
        }
        let impratio = impratio.max(MINVAL);
        for b in 0..self.blocks.len() {
            let blk = self.blocks[b];
            let dmax = blk.solimp.dmax_clamped();
            let (k, bd) = stiffness_damping(blk.solref, dmax, dt);
            let r0 = blk.row;
            let set_row = |rows: &mut Self, i: usize, r: Real, imp: Real, with_k: bool| {
                let r = r.max(MINVAL);
                rows.r[i] = r;
                rows.d[i] = 1.0 / r;
                let kpos = if with_k {
                    k * imp * (rows.pos[i] - rows.margin[i])
                } else {
                    0.0
                };
                rows.aref[i] = -bd * rows.vel[i] - kpos - rows.acc_bias[i];
            };
            let imp0 = blk.solimp.impedance(self.pos[r0] - self.margin[r0]);
            let factor0 = (1.0 - imp0) / imp0;
            match blk.kind {
                ConstraintKind::Equality
                | ConstraintKind::Limit
                | ConstraintKind::ContactFrictionless => {
                    for i in r0..r0 + blk.len {
                        let imp = blk.solimp.impedance(self.pos[i] - self.margin[i]);
                        let r = (1.0 - imp) / imp * self.diag_a[i];
                        set_row(self, i, r, imp, true);
                    }
                }
                ConstraintKind::FrictionLoss => {
                    let r = factor0 * self.diag_a[r0];
                    set_row(self, r0, r, imp0, false);
                }
                ConstraintKind::ContactPyramidal => {
                    let pair_a = 0.5 * (self.diag_a[r0] + self.diag_a[r0 + 1]);
                    let r_edge = (factor0 * pair_a).max(MINVAL);
                    let mu_reg = blk.mu[0] / impratio.sqrt();
                    let rpy = 2.0 * mu_reg * mu_reg * r_edge;
                    self.blocks[b].mu_reg = mu_reg;
                    for i in r0..r0 + blk.len {
                        set_row(self, i, rpy, imp0, true);
                    }
                }
                ConstraintKind::ContactElliptic => {
                    let rn = (factor0 * self.diag_a[r0]).max(MINVAL);
                    let r1 = rn / impratio;
                    self.blocks[b].mu_reg = blk.mu[0] * (r1 / rn).sqrt();
                    set_row(self, r0, rn, imp0, true);
                    for j in 1..blk.dim {
                        let ratio = blk.mu[0] / blk.mu[j - 1];
                        set_row(self, r0 + j, r1 * ratio * ratio, imp0, false);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Constraint-space stiffness `K` and damping `B` of a soft constraint.
pub(crate) fn stiffness_damping(solref: SolRef, dmax: Real, dt: Real) -> (Real, Real) {
    if solref.is_direct() {
        (
            -solref.timeconst / (dmax * dmax).max(MINVAL),
            -solref.dampratio / dmax.max(MINVAL),
        )
    } else {
        let timeconst = solref.timeconst.max(2.0 * dt);
        let dampratio = solref.dampratio;
        (
            1.0 / (dmax * dmax * timeconst * timeconst * dampratio * dampratio).max(MINVAL),
            2.0 / (dmax * timeconst).max(MINVAL),
        )
    }
}
