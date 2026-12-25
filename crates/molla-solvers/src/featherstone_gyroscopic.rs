//! Implicit Euler step on the velocity-product bias `C(q, q̇)·q̇` of one articulation, for
//! [`Integrator::ImplicitGyroscopic`](super::Integrator::ImplicitGyroscopic).

use crate::math::{Real, SpatialMatrix6, SpatialVector, Vec3, spatial_cross, spatial_cross_dual};

const MAX_ITERATIONS: u32 = 16;
const MAX_HALVINGS: u32 = 3;
const TOLERANCE: Real = 1e-12;
const NEGLIGIBLE: Real = 1e-14;

/// Counters of [`Integrator::ImplicitGyroscopic`](super::Integrator::ImplicitGyroscopic)
/// articulation solves since the solver was built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImplicitStats {
    /// Newton solves run, halved retries included.
    pub solves: u64,
    /// Articulation substeps whose velocity-product bias was negligible at the start rates.
    pub skips: u64,
    /// Newton iterations over all solves.
    pub iterations: u64,
    /// Most iterations one solve used.
    pub max_iterations: u32,
    /// LU factorizations of the Newton matrix over all solves.
    pub factorizations: u64,
    /// Solves retried as two half steps.
    pub halvings: u64,
    /// Pieces of the deepest retry that failed and kept their starting rates without the bias.
    pub fallbacks: u64,
}

impl ImplicitStats {
    pub(crate) fn absorb(&mut self, other: Self) {
        self.solves += other.solves;
        self.skips += other.skips;
        self.iterations += other.iterations;
        self.max_iterations = self.max_iterations.max(other.max_iterations);
        self.factorizations += other.factorizations;
        self.halvings += other.halvings;
        self.fallbacks += other.fallbacks;
    }
}

/// One joint of an articulation in parent-first order: its parent's index, its active rates
/// with their world motion axes, the first of its three translation rates with their world
/// axes when it has them, its child's spatial inertia at `q_n`, and the child's velocity when
/// that is prescribed.
pub(crate) struct Joint {
    pub parent: Option<usize>,
    pub axes: Vec<(usize, SpatialVector)>,
    pub translation: Option<(usize, [Vec3; 3])>,
    pub inertia: SpatialMatrix6,
    pub prescribed: Option<SpatialVector>,
}

/// Body velocities, joint velocities and accelerations at zero joint accelerations.
struct Motion {
    body: Vec<SpatialVector>,
    joint: Vec<SpatialVector>,
    acceleration: Vec<SpatialVector>,
}

type M6 = [[Real; 6]; 6];

fn split(v: SpatialVector) -> [Real; 6] {
    [
        v.linear.x,
        v.linear.y,
        v.linear.z,
        v.angular.x,
        v.angular.y,
        v.angular.z,
    ]
}

fn dot6(a: &[Real; 6], b: &[Real; 6]) -> Real {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn apply(m: &M6, v: SpatialVector) -> SpatialVector {
    let s = split(v);
    let r: [Real; 6] = std::array::from_fn(|row| dot6(&m[row], &s));
    SpatialVector::new(Vec3::new(r[0], r[1], r[2]), Vec3::new(r[3], r[4], r[5]))
}

fn project(axis: SpatialVector, force: SpatialVector) -> Real {
    axis.linear.dot(force.linear) + axis.angular.dot(force.angular)
}

fn translation_rate(axes: &[Vec3; 3], first: usize, x: &[Real]) -> Vec3 {
    axes[0] * x[first] + axes[1] * x[first + 1] + axes[2] * x[first + 2]
}

fn add_skew(m: &mut M6, row: usize, col: usize, a: Vec3, sign: Real) {
    let s = [[0.0, -a.z, a.y], [a.z, 0.0, -a.x], [-a.y, a.x, 0.0]];
    for (r, line) in s.iter().enumerate() {
        for (c, value) in line.iter().enumerate() {
            m[row + r][col + c] += sign * value;
        }
    }
}

/// `∂(v ×* I·v)/∂v` as a row-major 6×6 matrix.
fn bias_jacobian(v: SpatialVector, inertia: &SpatialMatrix6) -> M6 {
    let f = inertia.mul_sv(v);
    let mut cross = [[0.0; 6]; 6];
    add_skew(&mut cross, 0, 0, v.angular, 1.0);
    add_skew(&mut cross, 3, 0, v.linear, 1.0);
    add_skew(&mut cross, 3, 3, v.angular, 1.0);
    let mut g: M6 = std::array::from_fn(|r| {
        std::array::from_fn(|c| (0..6).map(|k| cross[r][k] * inertia.m[k][c]).sum())
    });
    add_skew(&mut g, 0, 3, f.linear, -1.0);
    add_skew(&mut g, 3, 0, f.linear, -1.0);
    add_skew(&mut g, 3, 3, f.angular, -1.0);
    g
}

struct Problem<'a> {
    joints: &'a [Joint],
    mass: &'a [Real],
    n: usize,
    active: Vec<usize>,
}

type Factors = (Vec<Real>, Vec<usize>);

impl Problem<'_> {
    /// Recursive Newton–Euler kinematics at rates `x` and zero joint accelerations; prescribed
    /// bodies take zero acceleration.
    fn motion(&self, x: &[Real]) -> Motion {
        let count = self.joints.len();
        let mut motion = Motion {
            body: vec![SpatialVector::ZERO; count],
            joint: vec![SpatialVector::ZERO; count],
            acceleration: vec![SpatialVector::ZERO; count],
        };
        for (k, joint) in self.joints.iter().enumerate() {
            let rate = joint
                .axes
                .iter()
                .fold(SpatialVector::ZERO, |w, &(dof, axis)| {
                    w + axis.scale(x[dof])
                });
            motion.joint[k] = rate;
            if let Some(w) = joint.prescribed {
                motion.body[k] = w;
                continue;
            }
            let (base, parent_acceleration) = joint
                .parent
                .map_or((SpatialVector::ZERO, SpatialVector::ZERO), |p| {
                    (motion.body[p], motion.acceleration[p])
                });
            let v = base + rate;
            let mut c = spatial_cross(v, rate);
            if let Some((first, axes)) = &joint.translation {
                c.linear -= rate.angular.cross(translation_rate(axes, *first, x));
            }
            motion.body[k] = v;
            motion.acceleration[k] = parent_acceleration + c;
        }
        motion
    }

    /// `Iᵢ·aᵢ + vᵢ ×* Iᵢ·vᵢ` of every free body; zero for prescribed bodies.
    fn body_forces(&self, motion: &Motion) -> Vec<SpatialVector> {
        self.joints
            .iter()
            .enumerate()
            .map(|(k, joint)| match joint.prescribed {
                Some(_) => SpatialVector::ZERO,
                None => {
                    let v = motion.body[k];
                    joint.inertia.mul_sv(motion.acceleration[k])
                        + spatial_cross_dual(v, joint.inertia.mul_sv(v))
                }
            })
            .collect()
    }

    /// Adds every free body's entry into its parent's, leaves first; prescribed bodies keep theirs.
    fn subtree_sums<T: Copy>(&self, mut own: Vec<T>, add: impl Fn(&mut T, &T)) -> Vec<T> {
        for k in (0..self.joints.len()).rev() {
            if let (Some(p), None) = (self.joints[k].parent, self.joints[k].prescribed) {
                let child = own[k];
                add(&mut own[p], &child);
            }
        }
        own
    }

    fn residual(&self, x: &[Real], start: &[Real], h: Real) -> Vec<Real> {
        let own = self.body_forces(&self.motion(x));
        let forces = self.subtree_sums(own, |a, b| *a = *a + *b);
        let mut r = vec![0.0; self.n];
        for &a in &self.active {
            r[a] = self
                .active
                .iter()
                .map(|&b| self.mass[a * self.n + b] * (x[b] - start[b]))
                .sum();
        }
        for (joint, force) in self.joints.iter().zip(&forces) {
            for &(dof, axis) in &joint.axes {
                r[dof] += h * (axis.linear.dot(force.linear) + axis.angular.dot(force.angular));
            }
        }
        r
    }

    /// `M + h·∂(Σ Sᵀ·(I·a + v ×* I·v))/∂q̇`, one column per active rate by forward-mode
    /// differentiation of [`Self::motion`] and [`Self::body_forces`].
    fn jacobian(&self, x: &[Real], h: Real) -> Vec<Real> {
        let motion = self.motion(x);
        let count = self.joints.len();
        let bias: Vec<M6> = self
            .joints
            .iter()
            .enumerate()
            .map(|(k, joint)| match joint.prescribed {
                Some(_) => [[0.0; 6]; 6],
                None => bias_jacobian(motion.body[k], &joint.inertia),
            })
            .collect();
        let n = self.n;
        let mut a = vec![0.0; n * n];
        for &r in &self.active {
            for &c in &self.active {
                a[r * n + c] = self.mass[r * n + c];
            }
        }
        let mut dv = vec![SpatialVector::ZERO; count];
        let mut da = vec![SpatialVector::ZERO; count];
        for (owner, column_joint) in self.joints.iter().enumerate() {
            for &(dof, axis) in &column_joint.axes {
                dv.fill(SpatialVector::ZERO);
                da.fill(SpatialVector::ZERO);
                let mut own = vec![SpatialVector::ZERO; count];
                for k in owner..count {
                    let joint = &self.joints[k];
                    if joint.prescribed.is_some() {
                        continue;
                    }
                    let (base, parent_acceleration) = joint
                        .parent
                        .map_or((SpatialVector::ZERO, SpatialVector::ZERO), |p| {
                            (dv[p], da[p])
                        });
                    let d_rate = if k == owner {
                        axis
                    } else {
                        SpatialVector::ZERO
                    };
                    let rate = motion.joint[k];
                    dv[k] = base + d_rate;
                    let mut dc = spatial_cross(dv[k], rate) + spatial_cross(motion.body[k], d_rate);
                    if let Some((first, axes)) = &joint.translation {
                        let mut d_translation = Vec3::ZERO;
                        if k == owner && (*first..*first + 3).contains(&dof) {
                            d_translation = axes[dof - first];
                        }
                        dc.linear -= d_rate.angular.cross(translation_rate(axes, *first, x))
                            + rate.angular.cross(d_translation);
                    }
                    da[k] = parent_acceleration + dc;
                    own[k] = joint.inertia.mul_sv(da[k]) + apply(&bias[k], dv[k]);
                }
                let forces = self.subtree_sums(own, |p, q| *p = *p + *q);
                for (joint, force) in self.joints.iter().zip(&forces) {
                    for &(row, row_axis) in &joint.axes {
                        a[row * n + dof] += h * project(row_axis, *force);
                    }
                }
            }
        }
        a
    }

    fn norm(&self, v: &[Real]) -> Real {
        let n = self.n;
        let mut sum = 0.0;
        for &a in &self.active {
            for &b in &self.active {
                sum += v[a] * self.mass[a * n + b] * v[b];
            }
        }
        sum.max(0.0).sqrt()
    }

    /// LU factors with row pivots of `a` restricted to the active rates.
    fn factor(&self, a: &[Real]) -> Option<Factors> {
        let n = self.n;
        let m = self.active.len();
        let mut lu: Vec<Real> = (0..m * m)
            .map(|k| a[self.active[k / m] * n + self.active[k % m]])
            .collect();
        let mut pivots = vec![0; m];
        for col in 0..m {
            let pivot = (col..m)
                .max_by(|&p, &q| lu[p * m + col].abs().total_cmp(&lu[q * m + col].abs()))?;
            let size = lu[pivot * m + col].abs();
            if size == 0.0 || !size.is_finite() {
                return None;
            }
            pivots[col] = pivot;
            if pivot != col {
                for k in 0..m {
                    lu.swap(pivot * m + k, col * m + k);
                }
            }
            for row in col + 1..m {
                let f = lu[row * m + col] / lu[col * m + col];
                lu[row * m + col] = f;
                for k in col + 1..m {
                    lu[row * m + k] -= f * lu[col * m + k];
                }
            }
        }
        Some((lu, pivots))
    }

    fn back_solve(&self, (lu, pivots): &Factors, r: &[Real]) -> Option<Vec<Real>> {
        let m = self.active.len();
        let mut rhs: Vec<Real> = self.active.iter().map(|&i| r[i]).collect();
        for (col, &pivot) in pivots.iter().enumerate() {
            rhs.swap(pivot, col);
        }
        for col in 0..m {
            for row in col + 1..m {
                rhs[row] -= lu[row * m + col] * rhs[col];
            }
        }
        for row in (0..m).rev() {
            let tail: Real = (row + 1..m).map(|k| lu[row * m + k] * rhs[k]).sum();
            rhs[row] = (rhs[row] - tail) / lu[row * m + row];
        }
        let mut out = vec![0.0; self.n];
        for (&i, value) in self.active.iter().zip(rhs) {
            out[i] = value;
        }
        out.iter().all(|v| v.is_finite()).then_some(out)
    }

    /// Newton iterations from `start`, refactoring the Jacobian whenever a correction shrinks
    /// by less than half. Accepts the first iterate whose correction is at most
    /// [`TOLERANCE`] of its finite kinetic-energy norm; `None` after [`MAX_ITERATIONS`], on a
    /// singular Newton matrix or on a non-finite correction.
    fn solve(&self, start: &[Real], h: Real, stats: &mut ImplicitStats) -> Option<Vec<Real>> {
        stats.solves += 1;
        let mut x = start.to_vec();
        let mut lu = self.factor(&self.jacobian(&x, h))?;
        stats.factorizations += 1;
        let mut previous = Real::INFINITY;
        for iteration in 1..=MAX_ITERATIONS {
            let dx = self.back_solve(&lu, &self.residual(&x, start, h))?;
            for &a in &self.active {
                x[a] -= dx[a];
            }
            stats.iterations += 1;
            stats.max_iterations = stats.max_iterations.max(iteration);
            let size = self.norm(&dx);
            let scale = self.norm(&x);
            if scale.is_finite() && size <= TOLERANCE * scale {
                return Some(x);
            }
            if size > 0.5 * previous {
                lu = self.factor(&self.jacobian(&x, h))?;
                stats.factorizations += 1;
            }
            previous = size;
        }
        None
    }

    /// Solves over `h`, retrying as two half steps up to [`MAX_HALVINGS`] deep, and keeps
    /// `start` when the deepest retry fails.
    fn step(&self, start: &[Real], h: Real, depth: u32, stats: &mut ImplicitStats) -> Vec<Real> {
        if let Some(x) = self.solve(start, h, stats) {
            return x;
        }
        if depth == MAX_HALVINGS {
            stats.fallbacks += 1;
            return start.to_vec();
        }
        stats.halvings += 1;
        let half = self.step(start, 0.5 * h, depth + 1, stats);
        self.step(&half, 0.5 * h, depth + 1, stats)
    }
}

fn length6(v: SpatialVector) -> Real {
    (v.linear.length_squared() + v.angular.length_squared()).sqrt()
}

fn active_rates(joints: &[Joint]) -> Vec<usize> {
    let mut active: Vec<usize> = joints
        .iter()
        .flat_map(|joint| joint.axes.iter().map(|&(dof, _)| dof))
        .collect();
    active.sort_unstable();
    active.dedup();
    active
}

/// True, counting a skip, when every free body's `I·a + v ×* I·v` at `start` is at most
/// `1e-14·|v|·|I·v|`.
pub(crate) fn negligible(joints: &[Joint], start: &[Real], stats: &mut ImplicitStats) -> bool {
    let problem = Problem {
        joints,
        mass: &[],
        n: start.len(),
        active: Vec::new(),
    };
    let motion = problem.motion(start);
    let quiet = problem
        .body_forces(&motion)
        .into_iter()
        .zip(&motion.body)
        .zip(joints)
        .all(|((force, &v), joint)| {
            joint.prescribed.is_some()
                || length6(force) <= NEGLIGIBLE * length6(v) * length6(joint.inertia.mul_sv(v))
        });
    if quiet {
        stats.skips += 1;
    }
    quiet
}

/// Rates after an implicit Euler step of length `h` from `start` on the velocity-product bias
/// of the articulation, with `mass` the row-major joint-space inertia at `q_n`.
pub(crate) fn implicit_rates(
    joints: &[Joint],
    mass: &[Real],
    start: &[Real],
    h: Real,
    stats: &mut ImplicitStats,
) -> Vec<Real> {
    let problem = Problem {
        joints,
        mass,
        n: start.len(),
        active: active_rates(joints),
    };
    problem.step(start, h, 0, stats)
}
