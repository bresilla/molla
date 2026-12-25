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
    /// Articulation substeps that kept the rates without the bias after every retry failed.
    pub fallbacks: u64,
}
