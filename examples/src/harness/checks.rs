//! Pass/fail checks shared by every scene.

use molla_solvers::RowTotals;

/// Largest energy gain of a passive scene, as a fraction of its energy scale.
pub const ENERGY_GAIN: f64 = 0.01;
/// Deepest allowed point below the ground before a body counts as tunnelled (m).
pub const TUNNEL_DEPTH: f64 = 0.01;

/// Largest residual of an exact constraint row, over the row's own scale.
pub const ROW_RESIDUAL: f64 = 0.3 * RowTotals::SOFTENING;

/// Largest Newton error of a constraint solve.
pub const NEWTON_ERROR: f64 = RowTotals::NEWTON_ACCEPTED;

/// The checks of a scene's constraint solves and a line about them.
pub fn solves(rows: &RowTotals) -> (Vec<Check>, String) {
    let exact = rows.exact > 0;
    let mut checks = Vec::new();
    if exact {
        checks.push(Check::at_most(
            "worst residual of an exact row",
            rows.residual,
            ROW_RESIDUAL,
            "",
        ));
    }
    if rows.solves > 0 {
        checks.push(Check::at_most(
            "Newton error of the constraint solves",
            rows.newton_error,
            NEWTON_ERROR,
            "",
        ));
    }
    let work = if rows.solves == 0 {
        format!("no constraint rows in {} steps", rows.steps)
    } else {
        format!(
            "{} of {} steps unconverged ({} in rows, {} in Newton, {} in impacts), {}",
            rows.unconverged,
            rows.steps,
            rows.rows_unconverged,
            rows.newton_unconverged,
            rows.impacts_unconverged,
            if exact {
                "exact rows checked"
            } else {
                "no exact rows"
            }
        )
    };
    let note = format!(
        "{work}, {} position corrections of impacts left out, {} contact groups with unsettled friction",
        rows.stalled_moves, rows.unsettled_caps
    );
    (checks, note)
}

/// Total mechanical energy and the scale its drift is measured against (J).
#[derive(Clone, Copy, Debug)]
pub struct Energy {
    pub total: f64,
    pub scale: f64,
}

/// One frame of generic measurements.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub finite: bool,
    /// Set only by passive scenes, which must not gain energy.
    pub energy: Option<Energy>,
    /// Lowest point of any moving body above the ground (m); negative is penetration,
    /// and positive infinity says that no body is free to move.
    pub clearance: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Side {
    AtMost,
    AtLeast,
    Within,
    Free,
}

#[derive(Clone, Debug)]
pub struct Check {
    pub name: String,
    pub value: f64,
    pub limit: f64,
    pub unit: &'static str,
    side: Side,
}

impl Check {
    pub fn at_most(name: impl Into<String>, value: f64, limit: f64, unit: &'static str) -> Self {
        Self {
            name: name.into(),
            value,
            limit,
            unit,
            side: Side::AtMost,
        }
    }

    pub fn at_least(name: impl Into<String>, value: f64, limit: f64, unit: &'static str) -> Self {
        Self {
            name: name.into(),
            value,
            limit,
            unit,
            side: Side::AtLeast,
        }
    }

    /// A signed error that may be off by `limit` either way.
    pub fn within(name: impl Into<String>, value: f64, limit: f64, unit: &'static str) -> Self {
        Self {
            name: name.into(),
            value,
            limit,
            unit,
            side: Side::Within,
        }
    }

    /// A value that is reported without a limit.
    pub fn note(name: impl Into<String>, value: f64, unit: &'static str) -> Self {
        Self {
            name: name.into(),
            value,
            limit: f64::INFINITY,
            unit,
            side: Side::Free,
        }
    }

    pub fn pass(&self) -> bool {
        match self.side {
            Side::AtMost => self.value <= self.limit,
            Side::AtLeast => self.value >= self.limit,
            Side::Within => self.value.abs() <= self.limit,
            Side::Free => true,
        }
    }

    fn relation(&self) -> &'static str {
        match self.side {
            Side::AtMost => "<=",
            Side::AtLeast => ">=",
            Side::Within => "within +-",
            Side::Free => "without limit",
        }
    }

    /// The value, with a plus sign where its sign tells the side.
    fn shown(&self) -> String {
        let plus = self.side == Side::Within && self.value > 0.0;
        format!("{}{}", if plus { "+" } else { "" }, number(self.value))
    }

    pub fn line(&self) -> String {
        if self.side == Side::Free {
            return format!("NOTE {:<38} {:>12} {}", self.name, self.shown(), self.unit);
        }
        format!(
            "{} {:<38} {:>12} {:<3} {} {} {}",
            if self.pass() { "PASS" } else { "FAIL" },
            self.name,
            self.shown(),
            self.unit,
            self.relation(),
            bound(self.limit),
            self.unit
        )
    }

    pub fn short(&self) -> String {
        if self.side == Side::Free {
            return format!("{} {} {}", self.name, self.shown(), self.unit);
        }
        format!(
            "{} {} {} ({} {} {}, {})",
            self.name,
            self.shown(),
            self.unit,
            self.relation(),
            bound(self.limit),
            self.unit,
            if self.pass() { "pass" } else { "FAIL" }
        )
    }
}

/// Four significant decimals, or scientific notation for tiny non-zero values.
fn number(value: f64) -> String {
    if value != 0.0 && value.abs() < 1e-3 {
        format!("{value:.3e}")
    } else {
        format!("{value:.4}")
    }
}

/// Limit with at most four decimals and no trailing zeros.
fn bound(value: f64) -> String {
    if value != 0.0 && value.abs() < 1e-3 {
        return format!("{value:.0e}");
    }
    let text = format!("{value:.4}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Accumulates generic samples over a run.
#[derive(Default)]
pub struct Monitor {
    frames: usize,
    non_finite: usize,
    first_energy: Option<f64>,
    energy_scale: f64,
    max_gain: f64,
    min_clearance: Option<f64>,
}

impl Monitor {
    pub fn record(&mut self, sample: &Sample) {
        self.frames += 1;
        let energy_finite = sample
            .energy
            .is_none_or(|e| e.total.is_finite() && e.scale.is_finite());
        let clearance = sample.clearance.filter(|&low| low != f64::INFINITY);
        let clearance_finite = clearance.is_none_or(f64::is_finite);
        if !sample.finite || !energy_finite || !clearance_finite {
            self.non_finite += 1;
            return;
        }
        if let Some(energy) = sample.energy {
            let first = *self.first_energy.get_or_insert(energy.total);
            self.energy_scale = self.energy_scale.max(energy.scale);
            self.max_gain = self.max_gain.max(energy.total - first);
        }
        if let Some(clearance) = clearance {
            self.min_clearance = Some(self.min_clearance.map_or(clearance, |c| c.min(clearance)));
        }
    }

    pub fn checks(&self) -> Vec<Check> {
        let mut checks = vec![Check::at_most(
            "non-finite frames",
            self.non_finite as f64,
            0.0,
            "",
        )];
        if self.first_energy.is_some() {
            checks.push(Check::at_most(
                "energy gain / energy scale",
                100.0 * self.max_gain / self.energy_scale.max(f64::MIN_POSITIVE),
                100.0 * ENERGY_GAIN,
                "%",
            ));
        }
        if let Some(clearance) = self.min_clearance {
            checks.push(Check::at_least(
                "lowest point above ground",
                clearance,
                -TUNNEL_DEPTH,
                "m",
            ));
        }
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(total: f64, clearance: f64) -> Sample {
        Sample {
            finite: true,
            energy: Some(Energy { total, scale: 10.0 }),
            clearance: Some(clearance),
        }
    }

    #[test]
    fn a_signed_check_shows_its_side_and_fails_both_ways() {
        let check = |value| Check::within("period", value, 3.0, "%");
        for (value, pass, shown) in [
            (-9.22, false, "period -9.2200 % (within +- 3 %, FAIL)"),
            (3.5, false, "period +3.5000 % (within +- 3 %, FAIL)"),
            (-3.0, true, "period -3.0000 % (within +- 3 %, pass)"),
        ] {
            assert_eq!(
                (check(value).pass(), check(value).short().as_str()),
                (pass, shown)
            );
        }
        assert!(!check(f64::NAN).pass());
    }

    #[test]
    fn exact_rows_and_newton_solves_are_held_to_their_limits() {
        let rows = |solves, exact, residual, newton_error| RowTotals {
            steps: 9,
            unconverged: 1,
            rows_unconverged: 1,
            newton_unconverged: 0,
            impacts_unconverged: 0,
            stalled_moves: 3,
            unsettled_caps: 2,
            solves,
            exact,
            residual,
            newton_error,
        };
        let pass = |residual, newton| {
            let (checks, _) = solves(&rows(8, 2, residual, newton));
            assert_eq!(checks.len(), 2);
            checks.iter().all(Check::pass)
        };
        assert!(pass(1e-7, 9e-10));
        assert!(!pass(RowTotals::SOFTENING, 0.0) && !pass(f64::NAN, 0.0));
        assert!(!pass(0.0, 5e-8) && !pass(0.0, f64::NAN));
        let (checks, note) = solves(&rows(8, 0, 0.0, 1e-3));
        assert!(checks.len() == 1 && !checks[0].pass());
        assert!(note.contains("no exact rows"), "{note}");
        assert!(note.contains("1 of 9 steps unconverged"), "{note}");
        assert!(note.contains("3 position corrections"), "{note}");
        assert!(note.contains("2 contact groups with unsettled"), "{note}");
        let (checks, note) = solves(&rows(0, 0, 0.0, 0.0));
        assert!(
            checks.is_empty()
                && note.contains("no constraint rows")
                && note.contains("3 position corrections"),
            "{note}"
        );
    }

    #[test]
    fn monitor_flags_energy_gain_tunnelling_and_nan() {
        let mut calm = Monitor::default();
        for (e, c) in [(10.0, 0.2), (9.9, 0.1), (9.95, 0.0)] {
            calm.record(&sample(e, c));
        }
        assert!(calm.checks().iter().all(Check::pass));

        let mut gaining = Monitor::default();
        gaining.record(&sample(10.0, 0.1));
        gaining.record(&sample(10.2, 0.1));
        assert!(!gaining.checks()[1].pass());

        let mut sinking = Monitor::default();
        sinking.record(&sample(10.0, -0.05));
        assert!(!sinking.checks()[2].pass());

        let mut broken = Monitor::default();
        broken.record(&sample(f64::NAN, 0.1));
        assert!(!broken.checks()[0].pass());
    }

    #[test]
    fn a_scene_without_free_bodies_passes_and_a_broken_place_does_not() {
        let first = |samples: &[Sample]| {
            let mut monitor = Monitor::default();
            samples.iter().for_each(|s| monitor.record(s));
            monitor.checks()
        };
        let held = first(&[sample(1.0, f64::INFINITY), sample(1.0, 0.1)]);
        assert!(held.iter().all(Check::pass));
        for low in [f64::NAN, f64::NEG_INFINITY] {
            assert!(!first(&[sample(1.0, low)])[0].pass());
        }
        let far = Sample {
            finite: false,
            ..sample(1.0, f64::INFINITY)
        };
        assert!(!first(&[far])[0].pass());
    }
}
