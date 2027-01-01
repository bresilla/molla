//! Joint, stop and Coulomb-disk rows of one rigid substep solved as one convex
//! problem over joint-rate changes, exact on every row without feedback softness.

use molla_core::{Error, Result};
use molla_math::Real;
use molla_sim::{SolImp, SolRef};

use crate::articulated_response::ArticulatedResponse;
use crate::convex_constraints::{
    ConstraintRows, ConstraintSolution, ConstraintSolverKind, ConvexSolverConfig, FrictionCone,
    Scratch, TreeMass, TreeWork, solve_exact, solve_with_scratch,
};

const HARDNESS: Real = 1e-6;
const DISK_HARDNESS: Real = 1e-6;
const PASSES: usize = 128;
/// Most iterations of one inner Newton solve.
const NEWTON_ITERATIONS: usize = 64;
/// Residual at which the proximal passes of an exact solve stop.
pub(crate) const TOLERANCE: Real = 1e-10;
/// Cost-relative half Newton decrement at which an inner solve stops. A pass
/// moves a hard row's target by `R df`, which adds `R df^2 / 2` to the
/// decrement; reaching `TOLERANCE` on a row carrying a fraction `1e-3` of the
/// largest of about `1e3` rows' forces, with `R = HARDNESS` times its mass
/// response, takes a decrement of `TOLERANCE^2 1e-6 / (HARDNESS 1e3)`, which
/// is `1e-23`; one decade below it.
const NEWTON_TOLERANCE: Real = 1e-24;
pub(crate) const CAPTURE_SPEED: Real = 1e-4;
const STICK_SPEED: Real = 1e-9;
const INERT: Real = 1e-12;

/// One Coulomb disk occupies two rows; each scalar domain occupies one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Domain {
    Disk {
        static_cap: Real,
        dynamic_cap: Real,
        moving: bool,
    },
    Bilateral,
    Nonnegative,
    Interval {
        lower: Real,
        upper: Real,
    },
}

impl Domain {
    pub(crate) fn width(self) -> usize {
        if matches!(self, Self::Disk { .. }) {
            2
        } else {
            1
        }
    }
}

/// Diagnostics of the row solves of one step; a residual never fails a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowSolveStats {
    pub solves: usize,
    pub passes: usize,
    pub newton_iterations: usize,
    /// Solves that had an exact row, which `residual` measures.
    pub exact: usize,
    /// Estimated distance of the rates from the solution of all rows, soft ones included, in the
    /// norm of the kinetic energy and over the size of the solve's cost.
    pub newton_error: Real,
    /// Largest target violation of an exact row over that row's own scale.
    pub residual: Real,
    /// The exact rows of every solve met the tolerance or stalled within the accepted residual.
    pub rows_converged: bool,
    /// The last inner Newton solve of every solve met its tolerance, or stopped at rounding error
    /// with a `newton_error` of at most [`RowTotals::NEWTON_ACCEPTED`].
    pub newton_converged: bool,
    /// Solves whose passes stopped on a stalled residual.
    pub stalled: usize,
    /// Steps of angularly limited Ball and D6 joints whose end rate turns
    /// more than half a turn over the step.
    pub aliased: usize,
    /// Contact groups whose last round of friction caps still moved a binding cap by more than
    /// 0.1 % of the largest.
    pub unsettled_caps: usize,
    /// Substeps in which an impact was left to the resting rows because its velocity response
    /// did not converge.
    pub stalled_impacts: usize,
    /// Substeps in which an impact stands but its position projection moved nothing, because it
    /// did not converge.
    pub stalled_moves: usize,
    /// Mixed stop solves whose rates gave way to a feasible scaling.
    pub scaled_stops: usize,
    /// Those scalings that kept less than a thousandth of the scaled rates.
    pub drastic_stop_scalings: usize,
    /// Smallest fraction of their prepared regularization the hard disk rows
    /// of any solve were scaled to, 1 without sharpening.
    pub sharpest: Real,
}

impl Default for RowSolveStats {
    fn default() -> Self {
        Self {
            solves: 0,
            passes: 0,
            newton_iterations: 0,
            exact: 0,
            newton_error: 0.0,
            residual: 0.0,
            rows_converged: true,
            newton_converged: true,
            stalled: 0,
            aliased: 0,
            unsettled_caps: 0,
            stalled_impacts: 0,
            stalled_moves: 0,
            scaled_stops: 0,
            drastic_stop_scalings: 0,
            sharpest: 1.0,
        }
    }
}

/// Sums of [`RowSolveStats`] over the CPU steps since the last reset.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RowTotals {
    pub steps: u64,
    /// Steps that did not converge: in exact rows, in a Newton solve or in an impact.
    pub unconverged: u64,
    pub rows_unconverged: u64,
    pub newton_unconverged: u64,
    pub impacts_unconverged: u64,
    /// Substeps whose impact kept its velocities but whose position projection moved nothing.
    pub stalled_moves: u64,
    /// Contact groups whose friction caps did not settle, as in [`RowSolveStats::unsettled_caps`].
    pub unsettled_caps: u64,
    pub solves: u64,
    /// Solves that had an exact row; `residual` says nothing when there are none.
    pub exact: u64,
    /// Largest residual of an exact row.
    pub residual: Real,
    /// Largest `newton_error` of a solve.
    pub newton_error: Real,
}

impl RowTotals {
    /// Softening of the exact rows over their mass response: about the residual after one round.
    pub const SOFTENING: Real = if HARDNESS < DISK_HARDNESS {
        HARDNESS
    } else {
        DISK_HARDNESS
    };
    /// Largest Newton error of a solve that stopped at rounding error and counts as converged.
    pub const NEWTON_ACCEPTED: Real = 1e-8;

    pub(crate) fn add(&mut self, step: RowSolveStats) {
        self.steps += 1;
        self.unconverged += u64::from(!step.converged());
        self.rows_unconverged += u64::from(!step.rows_converged);
        self.newton_unconverged += u64::from(!step.newton_converged);
        self.impacts_unconverged += u64::from(step.stalled_impacts > 0);
        self.stalled_moves += step.stalled_moves as u64;
        self.unsettled_caps += step.unsettled_caps as u64;
        self.solves += step.solves as u64;
        self.exact += step.exact as u64;
        self.residual = self.residual.max(step.residual);
        self.newton_error = self.newton_error.max(step.newton_error);
    }
}

impl RowSolveStats {
    /// Every solve met its exact rows and finished its Newton iterations, and no impact was left
    /// to the resting rows.
    pub fn converged(&self) -> bool {
        self.rows_converged && self.newton_converged && self.stalled_impacts == 0
    }

    pub(crate) fn absorb(&mut self, other: Self) {
        self.solves += other.solves;
        self.passes += other.passes;
        self.newton_iterations += other.newton_iterations;
        self.exact += other.exact;
        self.newton_error = self.newton_error.max(other.newton_error);
        self.residual = self.residual.max(other.residual);
        self.rows_converged &= other.rows_converged;
        self.newton_converged &= other.newton_converged;
        self.stalled += other.stalled;
        self.aliased += other.aliased;
        self.unsettled_caps += other.unsettled_caps;
        self.stalled_impacts += other.stalled_impacts;
        self.stalled_moves += other.stalled_moves;
        self.scaled_stops += other.scaled_stops;
        self.drastic_stop_scalings += other.drastic_stop_scalings;
        self.sharpest = self.sharpest.min(other.sharpest);
    }
}

#[derive(Debug)]
pub(crate) struct Solution {
    pub impulses: Vec<Real>,
    /// Mode flags are indexed by domain; scalar flags remain false.
    pub dynamic: Vec<bool>,
    /// Disk slip is below the stick speed; scalar flags remain false.
    pub sticking: Vec<bool>,
    /// Rate change `M^-1 J' impulses` of each projected articulation, solved
    /// with the impulses; empty from [`solve_gram`].
    pub rates: Vec<Vec<Real>>,
    pub stats: RowSolveStats,
}

/// The rows touching one articulation, each as `(row, coefficients over its
/// dofs)` in increasing row order.
#[derive(Debug)]
pub(crate) struct Projection {
    pub art: usize,
    pub first: usize,
    pub dofs: usize,
    pub rows: Vec<(usize, Vec<Real>)>,
}

impl Projection {
    pub(crate) fn new(art: usize, first: usize, dofs: usize) -> Self {
        Self {
            art,
            first,
            dofs,
            rows: Vec::new(),
        }
    }

    /// Coefficients of `row`, appended as zeros when it is not the last row held.
    pub(crate) fn row_mut(&mut self, row: usize) -> &mut [Real] {
        if self.rows.last().is_none_or(|(r, _)| *r != row) {
            self.rows.push((row, vec![0.0; self.dofs]));
        }
        &mut self.rows.last_mut().unwrap().1
    }

    /// Adds each row's velocity `J (rates - start)` over this articulation to `free`.
    pub(crate) fn add_velocity(&self, rates: &[Real], start: &[Real], free: &mut [Real]) {
        let span = self.first..self.first + self.dofs;
        for (r, coef) in &self.rows {
            free[*r] += coef
                .iter()
                .zip(&rates[span.clone()])
                .zip(&start[span.clone()])
                .map(|((j, v), s)| j * (v - s))
                .sum::<Real>();
        }
    }
}

/// Rows projected on articulation rates; `free` is each row's velocity minus
/// its target and `softness` its compliance (0 for exact rows).
///
/// Articulations joined by rows form islands, each solved as its own problem;
/// rows touching no articulation keep a zero impulse unless soft. An island whose mass
/// matrix is singular is solved through the response's row-space matrix.
pub(crate) fn solve(
    response: &mut ArticulatedResponse<'_>,
    arts: &[Projection],
    free: &[Real],
    domains: &[Domain],
    softness: &[Real],
) -> Result<Solution> {
    Rounds::new(response, arts, free, domains, softness)?.solve(response, arts, domains, TOLERANCE)
}

/// The problem of [`solve`] kept for solves that change only disk caps: its
/// islands, mass factors and rows are prepared once, and every solve after the
/// first starts each island from the rates and forces the previous solve
/// ended at.
pub(crate) struct Rounds {
    free: Vec<Real>,
    softness: Vec<Real>,
    offsets: Vec<usize>,
    owned: Vec<bool>,
    /// Row index within its island of every row an island holds.
    local: Vec<usize>,
    islands: Vec<Island>,
}

/// Articulations joined by rows, with the problem of their rows.
struct Island {
    members: Vec<usize>,
    bases: Vec<usize>,
    rows: Vec<usize>,
    blocks: Vec<usize>,
    mass: TreeMass,
    problem: Prepared,
    /// Solved through the row-space matrix, with rates from the response.
    gram: bool,
}

impl Rounds {
    pub(crate) fn new(
        response: &mut ArticulatedResponse<'_>,
        arts: &[Projection],
        free: &[Real],
        domains: &[Domain],
        softness: &[Real],
    ) -> Result<Self> {
        let count = free.len();
        if domains.iter().map(|d| d.width()).sum::<usize>() != count || softness.len() != count {
            return Err(Error::Solver("invalid common constraint problem".into()));
        }
        if arts.iter().any(|art| {
            art.rows
                .iter()
                .any(|(r, c)| *r >= count || c.len() != art.dofs)
        }) {
            return Err(Error::Solver(
                "projected rows disagree with the row count".into(),
            ));
        }
        let mut domain_of = Vec::with_capacity(count);
        let mut offsets = Vec::with_capacity(domains.len());
        for (b, domain) in domains.iter().enumerate() {
            offsets.push(domain_of.len());
            domain_of.extend(std::iter::repeat_n(b, domain.width()));
        }
        let mut root: Vec<usize> = (0..arts.len()).collect();
        let find = |root: &mut [usize], mut a: usize| {
            while root[a] != a {
                root[a] = root[root[a]];
                a = root[a];
            }
            a
        };
        let mut owner = vec![None; domains.len()];
        for (p, art) in arts.iter().enumerate() {
            for (r, _) in &art.rows {
                let b = domain_of[*r];
                match owner[b] {
                    None => owner[b] = Some(p),
                    Some(q) => {
                        let (x, y) = (find(&mut root, p), find(&mut root, q));
                        root[x] = y;
                    }
                }
            }
        }
        let mut island = vec![usize::MAX; arts.len()];
        let mut groups: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        for p in 0..arts.len() {
            let r = find(&mut root, p);
            if island[r] == usize::MAX {
                island[r] = groups.len();
                groups.push((Vec::new(), Vec::new()));
            }
            island[p] = island[r];
            groups[island[p]].0.push(p);
        }
        for (b, &art) in owner.iter().enumerate() {
            if let Some(p) = art {
                groups[island[p]].1.push(b);
            }
        }
        let mut local = vec![usize::MAX; count];
        let mut islands = Vec::new();
        for (members, blocks) in groups {
            if blocks.is_empty() {
                continue;
            }
            let mut rows = Vec::new();
            for &b in &blocks {
                for r in offsets[b]..offsets[b] + domains[b].width() {
                    local[r] = rows.len();
                    rows.push(r);
                }
            }
            let mut parent = Vec::new();
            let mut bases = Vec::with_capacity(members.len());
            for &p in &members {
                bases.push(parent.len());
                for k in 0..arts[p].dofs {
                    parent.push(if k == 0 { -1 } else { parent.len() as i32 - 1 });
                }
            }
            let mut mass = TreeMass::new(&parent)?;
            let mut terms = vec![Vec::new(); rows.len()];
            let mut full = true;
            for (&p, &base) in members.iter().zip(&bases) {
                let (art, n) = (&arts[p], arts[p].dofs);
                if n == 0 {
                    continue;
                }
                match response.matrix(art.art, n)? {
                    Some(m) => {
                        for i in 0..n {
                            for j in 0..=i {
                                mass.add(base + i, base + j, 0.5 * (m[i * n + j] + m[j * n + i]));
                            }
                        }
                    }
                    None => full = false,
                }
                for (r, row) in &art.rows {
                    terms[local[*r]].extend(
                        row.iter()
                            .enumerate()
                            .filter(|(_, v)| **v != 0.0)
                            .map(|(k, &v)| (base + k, v)),
                    );
                }
            }
            let pick = |values: &[Real]| rows.iter().map(|&r| values[r]).collect::<Vec<_>>();
            let part: Vec<_> = blocks.iter().map(|&b| domains[b]).collect();
            let gram = !(full && mass.factor().is_ok());
            if gram {
                let mut matrix = vec![0.0; rows.len() * rows.len()];
                for &p in &members {
                    let art = &arts[p];
                    let mut dense = vec![vec![0.0; art.dofs]; rows.len()];
                    for (r, row) in &art.rows {
                        dense[local[*r]].copy_from_slice(row);
                    }
                    response.add_gram(art.art, art.dofs, &dense, &mut matrix)?;
                }
                (mass, terms) = row_space(&matrix, rows.len())?;
            }
            let problem = Prepared::new(&mass, &terms, &pick(free), &part, &pick(softness))?;
            islands.push(Island {
                members,
                bases,
                rows,
                blocks,
                mass,
                problem,
                gram,
            });
        }
        Ok(Self {
            free: free.to_vec(),
            softness: softness.to_vec(),
            offsets,
            owned: owner.iter().map(Option::is_some).collect(),
            local,
            islands,
        })
    }

    /// Solves the prepared problem for `domains`, which may differ from the
    /// prepared ones only in disk caps, to the proximal `tolerance`; `arts` are
    /// the prepared projections.
    pub(crate) fn solve(
        &mut self,
        response: &mut ArticulatedResponse<'_>,
        arts: &[Projection],
        domains: &[Domain],
        tolerance: Real,
    ) -> Result<Solution> {
        let (free, softness, offsets) = (&self.free, &self.softness, &self.offsets);
        if domains.len() != offsets.len()
            || domains.iter().map(|d| d.width()).sum::<usize>() != free.len()
        {
            return Err(Error::Solver("invalid common constraint problem".into()));
        }
        let mut solution = Solution {
            impulses: vec![0.0; free.len()],
            dynamic: domains
                .iter()
                .map(|d| matches!(d, Domain::Disk { moving: true, .. }))
                .collect(),
            sticking: domains
                .iter()
                .zip(offsets)
                .map(|(d, &r)| {
                    matches!(d, Domain::Disk { .. }) && free[r].hypot(free[r + 1]) <= STICK_SPEED
                })
                .collect(),
            rates: arts.iter().map(|art| vec![0.0; art.dofs]).collect(),
            stats: RowSolveStats::default(),
        };
        for (b, &domain) in domains.iter().enumerate() {
            if !self.owned[b] && softness[offsets[b]] > 0.0 {
                solution.impulses[offsets[b]] =
                    compliant(domain, free[offsets[b]], softness[offsets[b]]);
            }
        }
        for island in &mut self.islands {
            let part: Vec<_> = island.blocks.iter().map(|&b| domains[b]).collect();
            let solved = island.problem.solve(&island.mass, &part, tolerance)?;
            if island.gram {
                for &p in &island.members {
                    let art = &arts[p];
                    let mut load = vec![0.0; art.dofs];
                    for (r, row) in &art.rows {
                        for (l, j) in load.iter_mut().zip(row) {
                            *l += j * solved.impulses[self.local[*r]];
                        }
                    }
                    solution.rates[p] = response.solve(art.art, &load)?;
                }
            } else {
                for (&p, &base) in island.members.iter().zip(&island.bases) {
                    solution.rates[p].copy_from_slice(&solved.rates[0][base..base + arts[p].dofs]);
                }
            }
            for (&r, impulse) in island.rows.iter().zip(solved.impulses) {
                solution.impulses[r] = impulse;
            }
            for (k, &b) in island.blocks.iter().enumerate() {
                solution.dynamic[b] = solved.dynamic[k];
                solution.sticking[b] = solved.sticking[k];
            }
            solution.stats.absorb(solved.stats);
        }
        Ok(solution)
    }
}

/// The same problem given by its row-space matrix `gram = J M^{-1} J'`.
pub(crate) fn solve_gram(
    gram: &[Real],
    free: &[Real],
    domains: &[Domain],
    softness: &[Real],
) -> Result<Solution> {
    let (mass, terms) = row_space(gram, free.len())?;
    let mut solution =
        Prepared::new(&mass, &terms, free, domains, softness)?.solve(&mass, domains, TOLERANCE)?;
    solution.rates.clear();
    Ok(solution)
}

/// Unit mass and rows `L` of the factor `gram = L L'` of an `n x n` row-space matrix.
fn row_space(gram: &[Real], n: usize) -> Result<(TreeMass, Vec<Vec<(usize, Real)>>)> {
    if n.checked_mul(n) != Some(gram.len()) || gram.iter().any(|v| !v.is_finite()) {
        return Err(Error::Solver("invalid row-space matrix".into()));
    }
    let shift = 1e-14
        * (0..n)
            .fold(0.0, |m: Real, i| m.max(gram[i * n + i]))
            .max(Real::MIN_POSITIVE);
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let mut d = gram[j * n + j] + shift;
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        let d = d.max(shift).sqrt();
        l[j * n + j] = d;
        for i in j + 1..n {
            let mut s = 0.5 * (gram[i * n + j] + gram[j * n + i]);
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = s / d;
        }
    }
    let mut mass = TreeMass::new(&vec![-1; n])?;
    for k in 0..n {
        mass.add(k, k, 1.0);
    }
    mass.factor()?;
    let terms = (0..n)
        .map(|i| {
            (0..=i)
                .filter(|&k| l[i * n + k] != 0.0)
                .map(|k| (k, l[i * n + k]))
                .collect()
        })
        .collect();
    Ok((mass, terms))
}

/// Rows of one problem prepared for solves that change only disk caps.
enum Prepared {
    /// Every domain is moved by some rate change.
    Rows(Box<Rows>),
    /// The domains no rate change can move are set aside, and the rest
    /// prepared on their own.
    Live {
        domains: Vec<Domain>,
        live: Vec<bool>,
        kept: Vec<usize>,
        free: Vec<Real>,
        softness: Vec<Real>,
        nv: usize,
        rest: Option<Box<Prepared>>,
    },
}

/// Prepared rows, their scale, and the rates and forces the previous solve
/// ended at.
struct Rows {
    rows: ConstraintRows,
    domains: Vec<Domain>,
    blocks: Vec<usize>,
    offsets: Vec<usize>,
    terms: Vec<Vec<(usize, Real)>>,
    free: Vec<Real>,
    unit: Real,
    hard: Vec<bool>,
    start: Option<Vec<Real>>,
    force: Option<Vec<Real>>,
    iterations: usize,
}

/// Whether `domain` may replace the prepared `domain` of a block: the same
/// scalar domain, or a disk in place of a disk.
fn same_block(prepared: Domain, domain: Domain) -> bool {
    match (prepared, domain) {
        (Domain::Disk { .. }, Domain::Disk { .. }) => true,
        (Domain::Disk { .. }, _) | (_, Domain::Disk { .. }) => false,
        (a, b) => a == b,
    }
}

impl Prepared {
    fn new(
        mass: &TreeMass,
        terms: &[Vec<(usize, Real)>],
        free: &[Real],
        domains: &[Domain],
        softness: &[Real],
    ) -> Result<Self> {
        let invalid = || Error::Solver("invalid common constraint problem".into());
        let count = free.len();
        if domains.iter().map(|d| d.width()).sum::<usize>() != count
            || softness.len() != count
            || terms.len() != count
            || free.iter().chain(softness).any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        let mut work = TreeWork::default();
        let quadratic: Vec<Real> = terms
            .iter()
            .map(|t| {
                let (idx, val): (Vec<u32>, Vec<Real>) =
                    t.iter().map(|&(k, v)| (k as u32, v)).unzip();
                mass.inv_quadratic(&idx, &val, &mut work)
            })
            .collect();
        let floor = INERT * quadratic.iter().fold(0.0, |m: Real, &q| m.max(q));
        let mut first = 0;
        let live: Vec<bool> = domains
            .iter()
            .map(|d| {
                let range = first..first + d.width();
                first = range.end;
                range.into_iter().any(|r| quadratic[r] > floor)
            })
            .collect();
        if live.contains(&false) {
            let mut kept = Vec::new();
            let mut first = 0;
            for (b, domain) in domains.iter().enumerate() {
                if live[b] {
                    kept.extend(first..first + domain.width());
                }
                first += domain.width();
            }
            let pick = |values: &[Real]| kept.iter().map(|&r| values[r]).collect::<Vec<_>>();
            let part: Vec<_> = (0..domains.len())
                .filter(|&b| live[b])
                .map(|b| domains[b])
                .collect();
            let rest = if kept.is_empty() {
                None
            } else {
                let part_terms: Vec<_> = kept.iter().map(|&r| terms[r].clone()).collect();
                Some(Box::new(Self::new(
                    mass,
                    &part_terms,
                    &pick(free),
                    &part,
                    &pick(softness),
                )?))
            };
            return Ok(Self::Live {
                domains: domains.to_vec(),
                live,
                kept,
                free: free.to_vec(),
                softness: softness.to_vec(),
                nv: mass.nv(),
                rest,
            });
        }
        let nv = mass.nv();
        let mut rows = ConstraintRows::new(nv, FrictionCone::Elliptic);
        let mut blocks = Vec::with_capacity(domains.len());
        let mut offsets = Vec::with_capacity(domains.len());
        let (solref, solimp) = (SolRef::default(), SolImp::default());
        let mut first = 0;
        let unit = domains.iter().fold(0.0, |m: Real, d| {
            let range = first..first + d.width();
            first = range.end;
            let slack = matches!(d, Domain::Nonnegative) && free[range.start] >= 0.0;
            free[range]
                .iter()
                .filter(|_| !slack)
                .fold(m, |m, v| m.max(v.abs()))
        });
        let unit = if unit > 0.0 { unit } else { 1.0 };
        let mut row = 0;
        for (b, &domain) in domains.iter().enumerate() {
            let tag = b as u64;
            offsets.push(row);
            blocks.push(match domain {
                Domain::Bilateral => {
                    rows.add_equality(&[&terms[row]], &[0.0], &[0.0], solref, solimp, tag)?
                }
                Domain::Nonnegative => {
                    rows.add_limit(&terms[row], 0.0, 0.0, 0.0, solref, solimp, tag)?
                }
                Domain::Interval { lower, upper } => {
                    rows.add_interval(&terms[row], lower / unit, upper / unit, tag)?
                }
                Domain::Disk { .. } => rows.add_disk([&terms[row], &terms[row + 1]], 0.0, tag)?,
            });
            row += domain.width();
        }
        let aref: Vec<_> = free.iter().map(|v| -v / unit).collect();
        let hard: Vec<_> = softness.iter().map(|&s| s <= 0.0).collect();
        let mut hardness = Vec::with_capacity(count);
        for domain in domains {
            let h = if matches!(domain, Domain::Disk { .. }) {
                DISK_HARDNESS
            } else {
                HARDNESS
            };
            hardness.extend(std::iter::repeat_n(h, domain.width()));
        }
        rows.prepare_direct(mass, &aref, softness, &hardness, &mut TreeWork::default())?;
        Ok(Self::Rows(Box::new(Rows {
            rows,
            domains: domains.to_vec(),
            blocks,
            offsets,
            terms: terms.to_vec(),
            free: free.to_vec(),
            unit,
            hard,
            start: None,
            force: None,
            iterations: NEWTON_ITERATIONS,
        })))
    }

    /// Solves the prepared rows for `domains`, which may differ from the
    /// prepared ones only in disk caps, to the proximal `tolerance`.
    fn solve(&mut self, mass: &TreeMass, domains: &[Domain], tolerance: Real) -> Result<Solution> {
        let invalid = || Error::Solver("invalid common constraint problem".into());
        let prepared = match self {
            Self::Rows(rows) => &rows.domains,
            Self::Live { domains, .. } => domains,
        };
        if prepared.len() != domains.len()
            || prepared
                .iter()
                .zip(domains)
                .any(|(&p, &d)| !same_block(p, d))
        {
            return Err(invalid());
        }
        let (live, kept, free, softness, nv, rest) = match self {
            Self::Rows(rows) => return rows.solve(mass, domains, tolerance),
            Self::Live {
                live,
                kept,
                free,
                softness,
                nv,
                rest,
                ..
            } => (live, kept, free, softness, *nv, rest),
        };
        let part: Vec<_> = (0..domains.len())
            .filter(|&b| live[b])
            .map(|b| domains[b])
            .collect();
        let solved = match rest {
            None => Solution {
                impulses: Vec::new(),
                dynamic: Vec::new(),
                sticking: Vec::new(),
                rates: vec![vec![0.0; nv]],
                stats: RowSolveStats::default(),
            },
            Some(rest) => rest.solve(mass, &part, tolerance)?,
        };
        let mut impulses = vec![0.0; free.len()];
        for (&r, impulse) in kept.iter().zip(&solved.impulses) {
            impulses[r] = *impulse;
        }
        let mut first = 0;
        for (b, domain) in domains.iter().enumerate() {
            let r = first;
            first += domain.width();
            if live[b] || softness[r] <= 0.0 {
                continue;
            }
            impulses[r] = compliant(*domain, free[r], softness[r]);
        }
        let mut dynamic = Vec::with_capacity(domains.len());
        let mut sticking = Vec::with_capacity(domains.len());
        let (mut k, mut first) = (0, 0);
        for (b, domain) in domains.iter().enumerate() {
            if live[b] {
                dynamic.push(solved.dynamic[k]);
                sticking.push(solved.sticking[k]);
                k += 1;
            } else {
                dynamic.push(matches!(domain, Domain::Disk { moving: true, .. }));
                sticking.push(
                    matches!(domain, Domain::Disk { .. })
                        && free[first].hypot(free[first + 1]) <= STICK_SPEED,
                );
            }
            first += domain.width();
        }
        Ok(Solution {
            impulses,
            dynamic,
            sticking,
            rates: solved.rates,
            stats: solved.stats,
        })
    }
}

impl Rows {
    /// Solves with the caps of `domains` until the proximal residual is within
    /// `tolerance`. Starts from the rates and forces the previous solve ended
    /// at or, on the first solve, from the rates with unbounded disks and zero
    /// force; a re-solve after promoting disks starts from the rates of the
    /// solve before it and the force that solve started from.
    fn solve(&mut self, mass: &TreeMass, domains: &[Domain], tolerance: Real) -> Result<Solution> {
        let invalid = || Error::Solver("invalid common constraint problem".into());
        let (rows, blocks, offsets, unit) =
            (&mut self.rows, &self.blocks, &self.offsets, self.unit);
        let (terms, free, hard) = (&self.terms, &self.free, &self.hard);
        let count = free.len();
        let mut dynamic = vec![false; domains.len()];
        for (b, &domain) in domains.iter().enumerate() {
            if let Domain::Disk {
                static_cap,
                dynamic_cap,
                moving,
            } = domain
            {
                if !(static_cap.is_finite() && dynamic_cap >= 0.0 && static_cap >= dynamic_cap) {
                    return Err(invalid());
                }
                dynamic[b] = moving;
            }
        }
        let nv = mass.nv();
        let config = ConvexSolverConfig {
            solver: ConstraintSolverKind::Newton,
            iterations: self.iterations,
            tolerance: NEWTON_TOLERANCE,
            ls_tolerance: 1e-10,
            ..ConvexSolverConfig::default()
        };
        let zero = vec![0.0; nv];
        let mut out = ConstraintSolution::default();
        let mut scratch = Scratch::default();
        let mut stats = RowSolveStats::default();
        let mut velocity = vec![0.0; count];
        let slip = |velocity: &[Real], r: usize| velocity[r].hypot(velocity[r + 1]);
        let disks: Vec<_> = (0..domains.len())
            .filter(|&b| matches!(domains[b], Domain::Disk { .. }))
            .collect();
        let mut start = self.start.take();
        let centre = self.force.take();
        if start.is_none() && !disks.is_empty() {
            for &b in &disks {
                rows.unbound_disk(blocks[b]);
            }
            solve_with_scratch(
                &config,
                mass,
                rows,
                &zero,
                &zero,
                None,
                &mut out,
                &mut scratch,
            )?;
            stats.newton_iterations += out.stats.iterations;
            start = Some(out.qacc.clone());
        }
        for &b in &disks {
            if let Domain::Disk {
                static_cap,
                dynamic_cap,
                ..
            } = domains[b]
            {
                let cap = if dynamic[b] { dynamic_cap } else { static_cap };
                rows.set_disk_radius(blocks[b], cap / unit)?;
            }
        }
        for _ in 0..=domains.len() {
            let exact = solve_exact(
                &config,
                mass,
                rows,
                hard,
                &zero,
                &zero,
                start.as_deref(),
                centre.as_deref(),
                PASSES,
                tolerance,
                &mut out,
                &mut scratch,
            )?;
            let newton_error = (out.stats.decrement / out.stats.cost.abs().max(1.0)).sqrt();
            stats.absorb(RowSolveStats {
                solves: 1,
                passes: exact.passes,
                newton_iterations: exact.newton_iterations,
                exact: usize::from(hard.contains(&true)),
                newton_error,
                residual: exact.residual,
                rows_converged: exact.converged,
                newton_converged: out.stats.converged
                    || out.stats.rounded && newton_error <= RowTotals::NEWTON_ACCEPTED,
                stalled: usize::from(exact.stalled),
                sharpest: exact.sharpest,
                ..RowSolveStats::default()
            });
            for (r, v) in velocity.iter_mut().enumerate() {
                *v = free[r] + unit * terms[r].iter().map(|&(k, j)| j * out.qacc[k]).sum::<Real>();
            }
            let mut promoted = false;
            for (b, &domain) in domains.iter().enumerate() {
                if let Domain::Disk { dynamic_cap, .. } = domain
                    && !dynamic[b]
                    && slip(&velocity, offsets[b]) > CAPTURE_SPEED
                {
                    dynamic[b] = true;
                    rows.set_disk_radius(blocks[b], dynamic_cap / unit)?;
                    promoted = true;
                }
            }
            if !promoted {
                break;
            }
            start = Some(out.qacc.clone());
        }
        if out.force.iter().chain(&out.qacc).any(|v| !v.is_finite()) {
            return Err(Error::Solver("nonfinite common constraint impulse".into()));
        }
        self.start = Some(out.qacc.clone());
        self.force = Some(out.force.clone());
        let sticking = domains
            .iter()
            .zip(offsets)
            .map(|(d, &r)| matches!(d, Domain::Disk { .. }) && slip(&velocity, r) <= STICK_SPEED)
            .collect();
        Ok(Solution {
            impulses: out.force.iter().map(|f| f * unit).collect(),
            dynamic,
            sticking,
            rates: vec![out.qacc.iter().map(|v| v * unit).collect()],
            stats,
        })
    }
}

/// Impulse of a soft scalar row whose velocity no impulse changes.
fn compliant(domain: Domain, free: Real, softness: Real) -> Real {
    let impulse = -free / softness;
    match domain {
        Domain::Bilateral => impulse,
        Domain::Nonnegative => impulse.max(0.0),
        Domain::Interval { lower, upper } => impulse.clamp(lower, upper),
        Domain::Disk { .. } => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn velocity(gram: &[Real], free: &[Real], impulses: &[Real]) -> Vec<Real> {
        let n = free.len();
        (0..n)
            .map(|r| free[r] + (0..n).map(|k| gram[r * n + k] * impulses[k]).sum::<Real>())
            .collect()
    }

    fn sticking(cap: Real) -> Domain {
        Domain::Disk {
            static_cap: cap,
            dynamic_cap: cap,
            moving: false,
        }
    }

    /// `B B'` for a random `rows x rank` matrix `B`, and `B w` for a random `w`.
    fn problem(rows: usize, rank: usize, seed: u64) -> (Vec<Real>, Vec<Real>) {
        let mut state = seed.wrapping_add(17);
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as Real / (1u64 << 53) as Real) * 2.0 - 1.0
        };
        let b: Vec<Real> = (0..rows * rank).map(|_| next()).collect();
        let w: Vec<Real> = (0..rank).map(|_| 0.3 * next()).collect();
        let mut g = vec![0.0; rows * rows];
        for i in 0..rows {
            for j in 0..rows {
                g[i * rows + j] = (0..rank).map(|k| b[i * rank + k] * b[j * rank + k]).sum();
            }
        }
        let free = (0..rows)
            .map(|i| (0..rank).map(|k| b[i * rank + k] * w[k]).sum())
            .collect();
        (g, free)
    }

    #[test]
    fn rows_no_rate_can_move_keep_zero_impulse_beside_exact_rows() {
        let gram = [2.0, 0.0, 0.0, 0.0];
        for stray in [1e-15, -3e-9, 0.4] {
            let domains = [Domain::Bilateral; 2];
            let solution = solve_gram(&gram, &[1.0, stray], &domains, &[0.0; 2]).unwrap();
            assert_eq!(solution.impulses[1], 0.0, "stray={stray:e}");
            assert!(
                (solution.impulses[0] + 0.5).abs() <= 1e-9,
                "{:?}",
                solution.impulses
            );
        }
    }

    #[test]
    fn far_slack_rows_leave_the_exact_rows_unchanged() {
        let gram = [1.0, 0.3, 0.3, 1.0];
        for slack in [1.0, 1e12, 1e35] {
            let domains = [Domain::Bilateral, Domain::Nonnegative];
            let solution = solve_gram(&gram, &[1.0, slack], &domains, &[0.0; 2]).unwrap();
            assert_eq!(solution.impulses[1], 0.0, "slack={slack:e}");
            assert!(
                (solution.impulses[0] + 1.0).abs() <= 1e-9,
                "slack={slack:e} {:?}",
                solution.impulses
            );
        }
    }

    #[test]
    fn nearly_loaded_static_disks_cancel_slip_across_scales_and_directions() {
        for scale in [1e-6, 1.0, 1e6] {
            let gram: Vec<_> = [
                1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
            ]
            .into_iter()
            .map(|g| g / scale)
            .collect();
            for angle in [0.0_f64, 0.37, 1.2] {
                for load in [0.8, 0.99, 0.999, 0.9999] {
                    let free: Vec<_> = [0.005 * load * angle.cos(), 0.005 * load * angle.sin()]
                        .into_iter()
                        .cycle()
                        .take(4)
                        .collect();
                    let domains = [sticking(0.001 * scale), sticking(0.004 * scale)];
                    let solution = solve_gram(&gram, &free, &domains, &[0.0; 4]).unwrap();
                    let v = velocity(&gram, &free, &solution.impulses);
                    for c in 0..2 {
                        let slip = v[2 * c].hypot(v[2 * c + 1]);
                        assert!(
                            slip <= 1e-7,
                            "scale={scale} angle={angle} load={load} slip={slip:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn disks_respect_their_caps_and_dissipate_predicted_slip_energy() {
        for (gram, free, caps) in [
            (vec![1.0, 0.2, 0.2, 10.0], vec![1.0, -0.6], vec![0.1]),
            (
                vec![
                    1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
                ],
                vec![0.3, 0.4, 0.3, 0.4],
                vec![0.3, 0.1],
            ),
            (vec![0.0; 4], vec![1.0, 2.0], vec![0.2]),
        ] {
            let domains: Vec<_> = caps.iter().map(|&c| sticking(c)).collect();
            let impulses = solve_gram(&gram, &free, &domains, &vec![0.0; free.len()])
                .unwrap()
                .impulses;
            for (c, cap) in caps.iter().enumerate() {
                assert!(impulses[2 * c].hypot(impulses[2 * c + 1]) <= cap * (1.0 + 1e-12));
            }
            let v = velocity(&gram, &free, &impulses);
            let energy: Real = (0..free.len())
                .map(|i| impulses[i] * 0.5 * (free[i] + v[i]))
                .sum();
            assert!(energy <= 1e-12, "energy={energy:e}");
        }
    }

    #[test]
    fn mixed_rows_meet_their_optimality_conditions() {
        let domains = [
            Domain::Bilateral,
            sticking(0.05),
            Domain::Nonnegative,
            Domain::Interval {
                lower: -0.02,
                upper: 0.03,
            },
            Domain::Disk {
                static_cap: 0.4,
                dynamic_cap: 0.3,
                moving: true,
            },
            Domain::Nonnegative,
        ];
        for seed in 0..12 {
            let (g, free) = problem(8, if seed % 3 == 0 { 5 } else { 8 }, seed);
            let solution = solve_gram(&g, &free, &domains, &[0.0; 8]).unwrap();
            let (f, v) = (&solution.impulses, velocity(&g, &free, &solution.impulses));
            let tol = 1e-7;
            let mut r = 0;
            for (b, domain) in domains.into_iter().enumerate() {
                match domain {
                    Domain::Bilateral => {
                        assert!(v[r].abs() <= tol, "seed {seed} row {r}: {}", v[r])
                    }
                    Domain::Nonnegative => {
                        assert!(f[r] >= 0.0 && v[r] >= -tol, "seed {seed} row {r}");
                        assert!(
                            f[r] * v[r].abs() <= tol,
                            "seed {seed} row {r} complementarity"
                        );
                    }
                    Domain::Interval { lower, upper } => {
                        assert!((lower - 1e-12..=upper + 1e-12).contains(&f[r]));
                        if f[r] < upper - 1e-9 {
                            assert!(v[r] >= -tol, "seed {seed} row {r} {}", v[r]);
                        }
                        if f[r] > lower + 1e-9 {
                            assert!(v[r] <= tol, "seed {seed} row {r} {}", v[r]);
                        }
                    }
                    Domain::Disk {
                        static_cap,
                        dynamic_cap,
                        ..
                    } => {
                        let cap = if solution.dynamic[b] {
                            dynamic_cap
                        } else {
                            static_cap
                        };
                        let force = f[r].hypot(f[r + 1]);
                        let slip = v[r].hypot(v[r + 1]);
                        assert!(
                            force <= cap * (1.0 + 1e-9),
                            "seed {seed} row {r} force {force}"
                        );
                        if force < cap * (1.0 - 1e-6) {
                            assert!(slip <= tol, "seed {seed} row {r} slip {slip:e}");
                        } else {
                            let along = (v[r] * f[r] + v[r + 1] * f[r + 1]) / cap;
                            assert!(along <= tol - slip * (1.0 - 1e-6), "seed {seed} row {r}");
                        }
                    }
                }
                r += domain.width();
            }
            assert!(
                solution.stats.converged(),
                "seed {seed} {:?}",
                solution.stats
            );
        }
    }

    #[test]
    fn redundant_rows_meet_their_targets_with_an_even_split() {
        let a = [1.0, 0.5, 0.0];
        let b = [0.0, 1.0, 2.0];
        let rows = [a, a, [a[0] + b[0], a[1] + b[1], a[2] + b[2]], b];
        let n = rows.len();
        let g: Vec<_> = (0..n * n)
            .map(|k| {
                (0..3)
                    .map(|d| rows[k / n][d] * rows[k % n][d])
                    .sum::<Real>()
            })
            .collect();
        let free = [0.2, 0.2, -0.1, -0.3];
        let solution = solve_gram(&g, &free, &[Domain::Bilateral; 4], &[0.0; 4]).unwrap();
        let v = velocity(&g, &free, &solution.impulses);
        assert!(v.iter().all(|v| v.abs() <= 1e-10), "{v:?}");
        let f = &solution.impulses;
        assert!((f[0] - f[1]).abs() <= 1e-9 * f[0].abs().max(1.0), "{f:?}");
        assert!(solution.stats.converged() && solution.stats.residual <= TOLERANCE);
    }

    #[test]
    fn a_newton_solve_cut_short_is_not_converged_although_its_rows_are() {
        let gram = [2.0, 0.6, 0.3, 0.6, 1.5, -0.4, 0.3, -0.4, 1.0];
        let free = [-1.0, 0.9, -0.7];
        let domains = capped(&[0.4], true);
        let (mass, terms) = row_space(&gram, 3).unwrap();
        for (iterations, finished) in [(1, false), (NEWTON_ITERATIONS, true)] {
            let mut prepared = Prepared::new(&mass, &terms, &free, &domains, &[0.05; 3]).unwrap();
            let Prepared::Rows(rows) = &mut prepared else {
                panic!("all rows can move");
            };
            rows.iterations = iterations;
            let stats = prepared.solve(&mass, &domains, TOLERANCE).unwrap().stats;
            assert!(stats.rows_converged, "{stats:?}");
            assert_eq!(stats.newton_converged, finished, "{stats:?}");
            assert_eq!(stats.converged(), finished, "{stats:?}");
            assert_eq!(
                stats.newton_error <= RowTotals::NEWTON_ACCEPTED,
                finished,
                "{stats:?}"
            );
        }
    }

    #[test]
    fn inconsistent_redundant_rows_report_their_residual_without_failing() {
        let g = [1.0, 1.0, 1.0, 1.0];
        let solution = solve_gram(&g, &[0.1, -0.1], &[Domain::Bilateral; 2], &[0.0; 2]).unwrap();
        assert!(solution.impulses.iter().all(|f| f.is_finite()));
        assert!(!solution.stats.converged());
        assert!(solution.stats.residual > TOLERANCE);
        assert_eq!(solution.stats.passes, PASSES);
    }

    /// A normal row and a Coulomb disk per contact, capped by `normals`.
    fn capped(normals: &[Real], moving: bool) -> Vec<Domain> {
        normals
            .iter()
            .flat_map(|&n| {
                [
                    Domain::Nonnegative,
                    Domain::Disk {
                        static_cap: 0.7 * n.max(0.0),
                        dynamic_cap: 0.5 * n.max(0.0),
                        moving,
                    },
                ]
            })
            .collect()
    }

    fn largest_gap(a: &[Real], b: &[Real]) -> Real {
        a.iter()
            .zip(b)
            .fold(0.0, |m: Real, (x, y)| m.max((x - y).abs()))
    }

    /// A `capped` problem of `contacts` pressed contacts on rank-18 rows whose
    /// normal rows couple to the tangent rows by `coupling`.
    fn pressed(contacts: usize, coupling: Real, seed: u64) -> (Vec<Real>, Vec<Real>) {
        let n = 3 * contacts;
        let (mut gram, mut free) = problem(n, 18, seed);
        for i in 0..n {
            for j in 0..n {
                if (i % 3 == 0) != (j % 3 == 0) {
                    gram[i * n + j] *= coupling;
                }
            }
        }
        for c in 0..contacts {
            free[3 * c] -= 0.2;
        }
        (gram, free)
    }

    /// Normal impulses of the contacts of a `capped` solution.
    fn loads(solution: &Solution) -> Vec<Real> {
        solution.impulses.iter().step_by(3).copied().collect()
    }

    const SEEDS: [(u64, bool); 5] = [(0, false), (1, false), (2, false), (3, false), (4, true)];

    /// Rounding of each row's force law `D (aref' - J a)` at the `D` of its
    /// last pass, `aref' = aref + R f`, as an impulse per row and as the
    /// velocity per row it moves through `gram`.
    fn force_floor(prepared: &Prepared, solution: &Solution, gram: &[Real]) -> [Vec<Real>; 2] {
        let Prepared::Rows(p) = prepared else {
            panic!("inert rows");
        };
        let n = p.free.len();
        let u = Real::EPSILON / 2.0;
        let mut disk = vec![false; n];
        for (b, domain) in p.domains.iter().enumerate() {
            if matches!(domain, Domain::Disk { .. }) {
                disk[p.offsets[b]] = true;
                disk[p.offsets[b] + 1] = true;
            }
        }
        let a: Vec<Real> = solution.rates[0].iter().map(|v| v / p.unit).collect();
        let noise: Vec<Real> = (0..n)
            .map(|j| {
                let f = solution.impulses[j] / p.unit;
                if f == 0.0 {
                    return 0.0;
                }
                let d = if p.hard[j] && disk[j] {
                    p.rows.d[j] / solution.stats.sharpest
                } else {
                    p.rows.d[j]
                };
                let terms = (p.terms[j].len() + 2) as Real;
                let gamma = terms * u / (1.0 - terms * u);
                let rates: Real = p.terms[j].iter().map(|&(k, v)| (v * a[k]).abs()).sum();
                p.unit
                    * (d * gamma * (p.rows.aref[j].abs() + 2.0 * f.abs() / d + rates) + u * f.abs())
            })
            .collect();
        let speeds = (0..n)
            .map(|r| (0..n).map(|j| gram[r * n + j].abs() * noise[j]).sum())
            .collect();
        [noise, speeds]
    }

    /// Raises `peak` to `ratio`, kept with its description.
    fn note(peak: &mut (Real, String), ratio: Real, what: impl FnOnce() -> String) {
        if ratio > peak.0 {
            *peak = (ratio, what());
        }
    }

    /// Two contacts sticking with opposite x tangent impulses on rows that
    /// differ by `spread`, so the gram has an eigenvalue near `spread² / 2`.
    fn parallel(spread: Real) -> (Vec<Real>, Vec<Real>) {
        let mut rows = [[0.0; 6]; 6];
        for (r, row) in rows.iter_mut().enumerate() {
            row[r] = 1.0;
        }
        rows[4] = [0.0, 1.0, 0.0, 0.0, spread, 0.0];
        let gram: Vec<Real> = (0..36)
            .map(|k| (0..6).map(|d| rows[k / 6][d] * rows[k % 6][d]).sum())
            .collect();
        let force = [0.2, 0.05, 0.0, 0.2, -0.05, 0.0];
        let free = (0..6)
            .map(|i| -(0..6).map(|j| gram[i * 6 + j] * force[j]).sum::<Real>())
            .collect();
        (gram, free)
    }

    #[test]
    fn cap_rounds_from_the_last_rates_and_forces_match_cold_solves_with_less_work() {
        let (mut warm_work, mut rates_work, mut cold_work) = (0, 0, 0);
        let mut peaks = vec![(0.0, String::new()); 4];
        let (mut flags, mut sharpened) = (Vec::new(), Vec::new());
        let mut cases = Vec::new();
        for coupling in [0.3, 0.1] {
            for (seed, moving) in SEEDS {
                let (gram, free) = pressed(10, coupling, seed);
                cases.push((
                    format!("coupling {coupling} seed {seed}"),
                    gram,
                    free,
                    moving,
                ));
            }
        }
        let (gram, free) = parallel(6e-4);
        let built = String::from("near parallel tangents");
        cases.push((built.clone(), gram, free, false));
        for (case, gram, free, moving) in &cases {
            let n = free.len();
            let softness = vec![0.0; n];
            let (mass, terms) = row_space(gram, n).unwrap();
            let frictionless = capped(&vec![0.0; n / 3], *moving);
            let mut normals = loads(&solve_gram(gram, free, &frictionless, &softness).unwrap());
            let first = capped(&normals, *moving);
            let mut warm = Prepared::new(&mass, &terms, free, &first, &softness).unwrap();
            let mut rates = Prepared::new(&mass, &terms, free, &first, &softness).unwrap();
            let speed = free.iter().fold(0.0, |m: Real, v| m.max(v.abs()));
            let rated = |s: &Solution| -> Vec<Real> {
                (0..n)
                    .map(|r| {
                        free[r]
                            + terms[r]
                                .iter()
                                .map(|&(k, j)| j * s.rates[0][k])
                                .sum::<Real>()
                    })
                    .collect()
            };
            for round in 0..8 {
                let at = format!("{case} round {round}");
                let domains = capped(&normals, *moving);
                let mut fresh = Prepared::new(&mass, &terms, free, &domains, &softness).unwrap();
                let cold = fresh.solve(&mass, &domains, TOLERANCE).unwrap();
                let solved = warm.solve(&mass, &domains, TOLERANCE).unwrap();
                let sharp = solved.stats.sharpest < 1.0 || cold.stats.sharpest < 1.0;
                if sharp && !sharpened.contains(case) {
                    sharpened.push(case.clone());
                }
                let [warm_noise, warm_floor] = force_floor(&warm, &solved, gram);
                let [cold_noise, cold_floor] = force_floor(&fresh, &cold, gram);
                let Prepared::Rows(rows) = &fresh else {
                    panic!("{at} has inert rows");
                };
                let scale = (0..n).fold(speed, |m: Real, r| {
                    m.max(rows.rows.diag_a[r] * cold.impulses[r].abs())
                });
                let residuals =
                    solved.stats.residual.max(TOLERANCE) + cold.stats.residual.max(TOLERANCE);
                let rate_bound = residuals * scale;
                let rate_gap = largest_gap(&rated(&solved), &rated(&cold));
                note(&mut peaks[0], rate_gap / rate_bound, || {
                    format!("{at} rate gap {rate_gap:e} bound {rate_bound:e}")
                });
                let warm_speed = velocity(gram, free, &solved.impulses);
                let cold_speed = velocity(gram, free, &cold.impulses);
                for r in 0..n {
                    let bound = rate_bound + warm_floor[r] + cold_floor[r];
                    let gap = (warm_speed[r] - cold_speed[r]).abs();
                    note(&mut peaks[1 + usize::from(sharp)], gap / bound, || {
                        format!("{at} row {r} velocity gap {gap:e} bound {bound:e}")
                    });
                }
                for r in (0..n).step_by(3) {
                    let bound = warm_noise[r] + cold_noise[r] + residuals * cold.impulses[r].abs();
                    let gap = (solved.impulses[r] - cold.impulses[r]).abs();
                    note(&mut peaks[3], gap / bound, || {
                        format!("{at} row {r} normal gap {gap:e} bound {bound:e}")
                    });
                }
                if (&solved.dynamic, &solved.sticking) != (&cold.dynamic, &cold.sticking) {
                    flags.push(at.clone());
                }
                let Prepared::Rows(kept) = &warm else {
                    panic!("{at} has inert rows");
                };
                assert_eq!(
                    (&kept.rows.r, &kept.rows.d, &kept.rows.aref),
                    (&rows.rows.r, &rows.rows.d, &rows.rows.aref),
                    "{at}"
                );
                let Prepared::Rows(kept) = &mut rates else {
                    panic!("{at} has inert rows");
                };
                kept.force = None;
                let from_rates = rates.solve(&mass, &domains, TOLERANCE).unwrap();
                if round > 0 {
                    warm_work += solved.stats.newton_iterations;
                    rates_work += from_rates.stats.newton_iterations;
                    cold_work += cold.stats.newton_iterations;
                }
                normals = loads(&cold);
            }
        }
        eprintln!("newton warm {warm_work} from rates {rates_work} cold {cold_work}");
        eprintln!("sharpened in {sharpened:?}; flag mismatches {flags:?}");
        for (name, (peak, worst)) in ["rates", "forces", "sharpened forces", "normals"]
            .iter()
            .zip(&peaks)
        {
            eprintln!("{name}: {peak:e} of the bound at {worst}");
        }
        assert!(sharpened.contains(&built), "no round of {built} sharpened");
        assert!(flags.is_empty(), "flags differ at {flags:?}");
        for (peak, worst) in &peaks {
            assert!(*peak <= 1.0, "{worst}");
        }
        assert!(
            5 * warm_work <= 4 * rates_work && 2 * warm_work <= cold_work,
            "newton warm {warm_work} from rates {rates_work} cold {cold_work}"
        );
    }

    /// Cap change of a `capped` solution, measured as `contact_friction` does.
    fn cap_change(solution: &Solution, normals: &[Real]) -> (Vec<Real>, Real) {
        let next = loads(solution);
        let (mut moved, mut scale): (Real, Real) = (0.0, 0.0);
        for (c, (&used, &now)) in normals.iter().zip(&next).enumerate() {
            let mu = if solution.dynamic[2 * c + 1] {
                0.5
            } else {
                0.7
            };
            let (used, cap) = (mu * used.max(0.0), mu * now.max(0.0));
            let tangent = solution.impulses[3 * c + 1].hypot(solution.impulses[3 * c + 2]);
            if tangent >= used * (1.0 - 1e-6) || tangent > cap {
                moved = moved.max((cap - used).abs());
                scale = scale.max(used.max(cap));
            }
        }
        (next, if moved > 0.0 { moved / scale } else { 0.0 })
    }

    #[test]
    fn loose_cap_rounds_end_where_exact_cold_rounds_end() {
        let contacts = 10;
        let n = 3 * contacts;
        let (mut loose_passes, mut exact_passes) = (0, 0);
        for coupling in [0.3, 0.1] {
            for (seed, moving) in SEEDS {
                let at = format!("coupling {coupling} seed {seed}");
                let (gram, free) = pressed(contacts, coupling, seed);
                let softness = vec![0.0; n];
                let (mass, terms) = row_space(&gram, n).unwrap();
                let frictionless = capped(&vec![0.0; contacts], moving);
                let normals = loads(&solve_gram(&gram, &free, &frictionless, &softness).unwrap());
                let first = capped(&normals, moving);
                let rounds = |exact: bool, passes: &mut usize| {
                    let mut prepared =
                        Prepared::new(&mass, &terms, &free, &first, &softness).unwrap();
                    let mut last = Vec::new();
                    let solution = crate::contact_friction::cap_rounds(
                        normals.clone(),
                        |normals, tolerance| {
                            let tolerance = if exact { TOLERANCE } else { tolerance };
                            let solved =
                                prepared.solve(&mass, &capped(normals, moving), tolerance)?;
                            *passes += solved.stats.passes;
                            last = normals.to_vec();
                            let (next, change) = cap_change(&solved, normals);
                            Ok((solved, next, change))
                        },
                    )
                    .unwrap();
                    (solution, last)
                };
                let (loose, caps) = rounds(false, &mut loose_passes);
                assert!(loose.stats.residual <= TOLERANCE, "{at}: {:?}", loose.stats);
                rounds(true, &mut exact_passes);
                let cold = crate::contact_friction::cap_rounds(normals, |normals, _| {
                    let solved = solve_gram(&gram, &free, &capped(normals, moving), &softness)?;
                    let (next, change) = cap_change(&solved, normals);
                    Ok((solved, next, change))
                })
                .unwrap();
                let last = solve_gram(&gram, &free, &capped(&caps, moving), &softness).unwrap();
                let speed = free.iter().fold(0.0, |m: Real, v| m.max(v.abs()));
                for (reference, name) in [(&last, "its last caps"), (&cold, "cold rounds")] {
                    let top = loads(reference)
                        .iter()
                        .fold(1e-12, |m: Real, v| m.max(v.abs()));
                    let gap = largest_gap(&loads(&loose), &loads(reference));
                    let speeds = largest_gap(
                        &velocity(&gram, &free, &loose.impulses),
                        &velocity(&gram, &free, &reference.impulses),
                    );
                    assert!(gap <= 1e-8 * top, "{at} against {name}: normal gap {gap:e}");
                    assert!(
                        speeds <= 1e-8 * speed,
                        "{at} against {name}: velocity gap {speeds:e}"
                    );
                    assert_eq!(
                        (&loose.dynamic, &loose.sticking),
                        (&reference.dynamic, &reference.sticking),
                        "{at} against {name}"
                    );
                }
            }
        }
        eprintln!("passes loose {loose_passes} exact {exact_passes}");
        assert!(
            5 * loose_passes <= 4 * exact_passes,
            "passes loose {loose_passes} exact {exact_passes}"
        );
    }

    #[test]
    fn a_proximal_centre_must_fit_the_rows() {
        let (gram, free) = problem(3, 3, 7);
        let (mass, terms) = row_space(&gram, 3).unwrap();
        let domains = capped(&[1.0], false);
        let mut prepared = Prepared::new(&mass, &terms, &free, &domains, &[0.0; 3]).unwrap();
        let centre = |prepared: &mut Prepared, force: Vec<Real>| {
            let Prepared::Rows(rows) = prepared else {
                panic!("inert rows");
            };
            rows.force = Some(force);
        };
        let solved = prepared.solve(&mass, &domains, TOLERANCE).unwrap();
        for misfit in [vec![0.0; 4], vec![Real::NAN; 3]] {
            centre(&mut prepared, misfit.clone());
            assert!(
                prepared.solve(&mass, &domains, TOLERANCE).is_err(),
                "{misfit:?}"
            );
        }
        centre(&mut prepared, vec![0.0; 3]);
        let again = prepared.solve(&mass, &domains, TOLERANCE).unwrap();
        assert!(largest_gap(&again.impulses, &solved.impulses) <= 1e-9);
    }

    #[test]
    fn caps_beyond_the_row_scale_are_rejected() {
        let (gram, free) = problem(3, 3, 5);
        let tiny: Vec<Real> = free.iter().map(|v| v * 1e-310).collect();
        let domains = capped(&[1.0], false);
        assert!(solve_gram(&gram, &free, &domains, &[0.0; 3]).is_ok());
        assert!(solve_gram(&gram, &tiny, &domains, &[0.0; 3]).is_err());
    }

    #[test]
    fn prepared_rows_take_new_caps_but_no_other_domain() {
        let (gram, free) = problem(4, 4, 3);
        let (mass, terms) = row_space(&gram, 4).unwrap();
        let domains = [
            Domain::Interval {
                lower: -0.1,
                upper: 0.1,
            },
            sticking(0.2),
            Domain::Bilateral,
        ];
        let mut prepared = Prepared::new(&mass, &terms, &free, &domains, &[0.0; 4]).unwrap();
        let wider = [
            Domain::Interval {
                lower: -0.2,
                upper: 0.1,
            },
            sticking(0.2),
            Domain::Bilateral,
        ];
        let swapped = [domains[0], sticking(0.2), Domain::Nonnegative];
        let scalar_disk = [domains[0], Domain::Nonnegative, Domain::Bilateral];
        let disk_scalar = [sticking(0.2), sticking(0.2), Domain::Bilateral];
        assert!(prepared.solve(&mass, &wider, TOLERANCE).is_err());
        assert!(prepared.solve(&mass, &swapped, TOLERANCE).is_err());
        assert!(prepared.solve(&mass, &scalar_disk, TOLERANCE).is_err());
        assert!(prepared.solve(&mass, &disk_scalar, TOLERANCE).is_err());
        assert!(prepared.solve(&mass, &domains[..2], TOLERANCE).is_err());
        let recapped = [domains[0], sticking(0.05), Domain::Bilateral];
        let solved = prepared.solve(&mass, &recapped, TOLERANCE).unwrap();
        let cold = solve_gram(&gram, &free, &recapped, &[0.0; 4]).unwrap();
        for (a, b) in solved.impulses.iter().zip(&cold.impulses) {
            assert!(
                (a - b).abs() <= 1e-9,
                "{:?} {:?}",
                solved.impulses,
                cold.impulses
            );
        }
    }
}
