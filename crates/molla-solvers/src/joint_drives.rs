//! Implicit joint drives and brakes solved together through the articulation's response.

use molla_core::{Error, Result};
use molla_math::Real;
use molla_sim::{Model, State};

use crate::featherstone::JointEffort;

/// One implicit row on `dof`: `τ = gain·(target − v⁺)` inside `bounds`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DriveRow {
    pub(crate) dof: usize,
    pub(crate) gain: Real,
    pub(crate) target: Real,
    /// The gain is per unit of the DOF's own inertia `1/W_ii`.
    pub(crate) acceleration: bool,
    pub(crate) brake: bool,
    pub(crate) bounds: [Real; 2],
}

/// Law of a solved implicit row, `τ = gain·(target − v⁺)` inside `bounds`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DriveLaw {
    pub(crate) gain: Real,
    pub(crate) target: Real,
    pub(crate) bounds: [Real; 2],
}

/// A drive and brake on one DOF whose sum the brake's bounds limit, as one
/// row of the sum, or as the brake's row while the drive holds an end of its box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pair {
    /// The drive's impulse is `share·λ + shift` for the row's impulse `λ`.
    pub(crate) share: Real,
    pub(crate) shift: Real,
    /// The drive's and brake's laws `law[0] − law[1]·v`, the drive's box and the sum's.
    pub(crate) drive: [Real; 2],
    pub(crate) brake: [Real; 2],
    pub(crate) bounds: [Real; 2],
    pub(crate) sum: [Real; 2],
    pub(crate) pinned: Option<Real>,
}

impl Pair {
    /// The end of its box the drive holds at the DOF rate `v`: the drive keeps
    /// its law inside its box, and with the sum bound both laws fall short alike.
    fn end(&self, v: Real) -> Option<Real> {
        let (drive, brake) = (
            self.drive[0] - self.drive[1] * v,
            self.brake[0] - self.brake[1] * v,
        );
        let held = drive.max(self.bounds[0]).min(self.bounds[1]);
        let sum = held + brake;
        let torque = if sum > self.sum[0] && sum < self.sum[1] {
            held
        } else {
            let bound = sum.max(self.sum[0]).min(self.sum[1]);
            drive - self.drive[1] * (drive + brake - bound) / (self.drive[1] + self.brake[1])
        };
        (torque >= self.bounds[1])
            .then_some(self.bounds[1])
            .or((torque <= self.bounds[0]).then_some(self.bounds[0]))
    }
}

/// What a coupling row's impulse moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Share {
    Drive,
    Brake,
    Pair(Pair),
}

/// A solved drive or brake as a soft row of a later impulse solve on the
/// same step; its impulse is `dt` times the change of its torque.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Coupling {
    pub(crate) dof: usize,
    pub(crate) share: Share,
    /// Row velocity minus the DOF rate.
    pub(crate) offset: Real,
    pub(crate) softness: Real,
    pub(crate) bounds: [Real; 2],
}

/// The end of its box each bounded-sum pair's drive holds, by DOF, or `None`
/// where it follows its law; unlisted pairs start from their solved drive.
pub(crate) type Pins = std::collections::BTreeMap<usize, Option<Real>>;

/// Solves of one island before its pairs keep their last drive ends.
pub(crate) const PAIR_PASSES: usize = 8;

/// Drive and brake laws on one DOF whose sum the brake's bounds limit.
fn pair_laws(effort: &JointEffort) -> Option<(DriveLaw, DriveLaw)> {
    let (Some(drive), Some(brake)) = (effort.drive_law, effort.brake_law) else {
        return None;
    };
    brake
        .bounds
        .iter()
        .all(|b| b.is_finite())
        .then_some((drive, brake))
}

/// The torque a row continues from: its own if held, else its law past `bounds`.
fn centre(law: DriveLaw, torque: Real, bounds: [Real; 2], rate: Real) -> Real {
    let free = law.gain * (law.target - rate);
    if torque >= bounds[1] {
        free.max(torque)
    } else if torque <= bounds[0] {
        free.min(torque)
    } else {
        torque
    }
}

/// The row of gain `gain` holding `torque` inside `bounds`, centred on `centre`.
fn row(
    dof: usize,
    share: Share,
    gain: Real,
    [torque, centre]: [Real; 2],
    bounds: [Real; 2],
    rate: Real,
    dt: Real,
) -> Coupling {
    Coupling {
        dof,
        share,
        offset: (torque - centre) / gain - rate,
        softness: 1.0 / (dt * gain),
        bounds: bounds.map(|bound| dt * (bound - torque)),
    }
}

/// The coupling rows of the solved drives and brakes on `dofs`, centred on
/// the torques they hold at the predicted `rates`.
pub(crate) fn couplings(
    efforts: &[JointEffort],
    dofs: std::ops::Range<usize>,
    rates: &[Real],
    dt: Real,
    pins: &Pins,
) -> Vec<Coupling> {
    let mut rows = Vec::new();
    for dof in dofs {
        let Some(effort) = efforts.get(dof) else {
            continue;
        };
        let rate = rates[dof];
        if let Some((drive, brake)) = pair_laws(effort) {
            // Both rows continue past a bound sum; the drive also past its own box.
            let sum = effort.drive + effort.brake;
            let past = |law: DriveLaw, torque: Real| {
                let free = law.gain * (law.target - rate);
                if sum >= brake.bounds[1] {
                    free.max(torque)
                } else if sum <= brake.bounds[0] {
                    free.min(torque)
                } else {
                    torque
                }
            };
            let braking = past(brake, effort.brake);
            let driving = if effort.drive > drive.bounds[0] && effort.drive < drive.bounds[1] {
                past(drive, effort.drive)
            } else {
                centre(drive, effort.drive, drive.bounds, rate)
            };
            let pinned = pins.get(&dof).copied().unwrap_or_else(|| {
                (effort.drive >= drive.bounds[1])
                    .then_some(drive.bounds[1])
                    .or((effort.drive <= drive.bounds[0]).then_some(drive.bounds[0]))
            });
            let mut pair = Pair {
                share: 0.0,
                shift: 0.0,
                drive: [driving + drive.gain * rate, drive.gain],
                brake: [braking + brake.gain * rate, brake.gain],
                bounds: drive.bounds,
                sum: brake.bounds,
                pinned,
            };
            if let Some(end) = pinned {
                let fixed = dt * (end - effort.drive);
                rows.push(Coupling {
                    dof,
                    share: Share::Drive,
                    offset: -rate,
                    softness: 1.0 / (dt * drive.gain),
                    bounds: [fixed; 2],
                });
                let bounds = brake.bounds.map(|bound| bound - end);
                rows.push(row(
                    dof,
                    Share::Pair(pair),
                    brake.gain,
                    [effort.brake, braking],
                    bounds,
                    rate,
                    dt,
                ));
            } else {
                let gain = drive.gain + brake.gain;
                let (d, b) = (driving - effort.drive, braking - effort.brake);
                pair.share = drive.gain / gain;
                pair.shift = dt * (brake.gain * d - drive.gain * b) / gain;
                rows.push(row(
                    dof,
                    Share::Pair(pair),
                    gain,
                    [sum, driving + braking],
                    brake.bounds,
                    rate,
                    dt,
                ));
            }
            continue;
        }
        for (share, law, torque) in [
            (Share::Drive, effort.drive_law, effort.drive),
            (Share::Brake, effort.brake_law, effort.brake),
        ] {
            if let Some(law) = law {
                let held = centre(law, torque, law.bounds, rate);
                rows.push(row(
                    dof,
                    share,
                    law.gain,
                    [torque, held],
                    law.bounds,
                    rate,
                    dt,
                ));
            }
        }
    }
    rows
}

/// True when a drive or brake, solved at the DOF rate `before`, does not keep its state at the
/// rate `after`: a held one passes an end of its bounds, or one at an end comes back inside.
pub(crate) fn crosses(effort: &JointEffort, before: Real, after: Real) -> bool {
    let change = after - before;
    let outside = |torque: Real, [low, high]: [Real; 2]| torque < low || torque > high;
    let returns = |law: DriveLaw, torque: Real| {
        let free = law.gain * (law.target - after);
        (torque >= law.bounds[1] && free < law.bounds[1])
            || (torque <= law.bounds[0] && free > law.bounds[0])
    };
    let drive = effort.drive - effort.drive_gain * change;
    let brake = effort.brake - effort.brake_gain * change;
    if let Some((law, sum)) = pair_laws(effort) {
        return outside(drive, law.bounds)
            || outside(drive + brake, sum.bounds)
            || (effort.drive_gain == 0.0 || effort.brake_gain == 0.0) && change != 0.0;
    }
    [
        (effort.drive_law, drive, effort.drive),
        (effort.brake_law, brake, effort.brake),
    ]
    .into_iter()
    .any(|(law, torque, solved)| {
        law.is_some_and(|law| outside(torque, law.bounds) || returns(law, solved))
    })
}

/// Moves each bounded-sum pair's drive between its law and the end of its box
/// it holds at the solved DOF rates `after`; true when any pair moved.
pub(crate) fn settle(
    rows: &[(Coupling, Real)],
    after: impl Fn(usize) -> Real,
    pins: &mut Pins,
) -> bool {
    let mut moved = false;
    for (row, _) in rows {
        if let Share::Pair(pair) = row.share {
            let end = pair.end(after(row.dof));
            if end != pair.pinned {
                pins.insert(row.dof, end);
                moved = true;
            }
        }
    }
    moved
}

/// Adds coupled impulses to their torques; a row keeps answering later rate
/// changes with its gain while its torque, and a pair's sum, stays inside its bounds.
pub(crate) fn absorb(efforts: &mut [JointEffort], rows: &[(Coupling, Real)], dt: Real) {
    let inside = |torque: Real, law: DriveLaw| {
        if torque > law.bounds[0] && torque < law.bounds[1] {
            law.gain
        } else {
            0.0
        }
    };
    for (row, impulse) in rows {
        let effort = &mut efforts[row.dof];
        match row.share {
            Share::Drive => effort.drive += impulse / dt,
            Share::Brake => effort.brake += impulse / dt,
            Share::Pair(pair) => {
                let drive = pair.share * impulse + pair.shift;
                effort.drive += drive / dt;
                effort.brake += (impulse - drive) / dt;
            }
        }
        if let Some((drive, brake)) = pair_laws(effort) {
            effort.brake_gain = inside(effort.drive + effort.brake, brake);
            effort.drive_gain = if effort.brake_gain > 0.0 {
                inside(effort.drive, drive)
            } else {
                0.0
            };
        } else if let (Share::Drive, Some(law)) = (row.share, effort.drive_law) {
            effort.drive_gain = inside(effort.drive, law);
        } else if let (Share::Brake, Some(law)) = (row.share, effort.brake_law) {
            effort.brake_gain = inside(effort.brake, law);
        }
    }
}

impl DriveRow {
    /// The drive row of a feedback target mode, or none when its gain is zero.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn drive(
        dof: usize,
        mode: molla_sim::JointTargetMode,
        q: Real,
        [kp, kd]: [Real; 2],
        [position, velocity]: [Real; 2],
        acceleration: bool,
        bounds: [Real; 2],
        dt: Real,
    ) -> Option<Self> {
        use molla_sim::JointTargetMode as Mode;
        let stiffness = if mode == Mode::Velocity { 0.0 } else { kp };
        let gain = kd + dt * stiffness;
        let target = match mode {
            Mode::Position => kp * (position - q) / gain,
            Mode::Velocity => velocity,
            Mode::PositionVelocity => (kp * (position - q) + kd * velocity) / gain,
            Mode::None | Mode::Effort => return None,
        };
        (gain > 0.0).then_some(Self {
            dof,
            gain,
            target,
            acceleration,
            brake: false,
            bounds,
        })
    }
}

/// Solve `(C⁻¹ + dt·W)·τ = v* − v − dt·a_load` under each row's box, with `W` the driven
/// block of the articulation's lock-projected inverse mass, then add `W·τ` to `acceleration`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve(
    model: &Model,
    state: &State,
    articulation: usize,
    rows: &[DriveRow],
    acceleration: &mut [Real],
    efforts: &mut [JointEffort],
    dt: Real,
    joint_mass: &mut crate::joint_mass::JointMass<'_>,
) -> Result<()> {
    if rows.is_empty() || dt <= 0.0 {
        return Ok(());
    }
    let _span = tracing::debug_span!("joint_drives", rows = rows.len()).entered();
    let starts = model.articulation_start.host()?;
    let (begin, end) = if model.articulation_count == 0 {
        (0, model.joint_count)
    } else {
        (
            starts[articulation] as usize,
            starts[articulation + 1] as usize,
        )
    };
    let offsets = model.joint_dof_offset.host()?;
    let first = offsets[begin] as usize;
    let count = (offsets[end] - offsets[begin]) as usize;
    let mut dofs: Vec<usize> = rows.iter().map(|row| row.dof).collect();
    dofs.sort_unstable();
    dofs.dedup();
    let units: Vec<_> = dofs
        .iter()
        .map(|&dof| {
            let mut unit = vec![0.0; count];
            unit[dof - first] = 1.0;
            unit
        })
        .collect();
    let responses = joint_mass.drive_responses(articulation, count, &units)?;
    let response = |dof: usize| &responses[dofs.binary_search(&dof).unwrap()];
    let qd = state.joint_qd.host()?;
    joint_mass.project_drive_acceleration(
        articulation,
        &qd[first..first + count],
        &mut acceleration[first..first + count],
        dt,
    )?;
    // Rows the articulation can move, with the gain of the acceleration model scaled by 1/W_ii.
    let active: Vec<(DriveRow, Real)> = rows
        .iter()
        .filter_map(|row| {
            let mobility = response(row.dof)[row.dof - first];
            let gain = if row.acceleration {
                row.gain / mobility
            } else {
                row.gain
            };
            (mobility > 0.0 && gain > 0.0 && gain.is_finite()).then_some((*row, gain))
        })
        .collect();
    let n = active.len();
    let mut matrix = vec![0.0; n * n];
    let mut rhs = vec![0.0; n];
    for (i, (row, gain)) in active.iter().enumerate() {
        for (j, (other, _)) in active.iter().enumerate() {
            matrix[i * n + j] = 0.5
                * dt
                * (response(other.dof)[row.dof - first] + response(row.dof)[other.dof - first]);
        }
        matrix[i * n + i] += 1.0 / gain;
        rhs[i] = row.target - qd[row.dof] - dt * acceleration[row.dof];
    }
    let bounds: Vec<_> = active.iter().map(|(row, _)| row.bounds).collect();
    // A drive and a brake on one DOF under finite brake bounds solve for the
    // drive and their sum, `τ = T·σ` with `Tᵀ·A·T` and `Tᵀ·b`.
    let pairs: Vec<(usize, usize)> = (0..n)
        .filter(|&i| !active[i].0.brake)
        .filter_map(|i| {
            (0..n)
                .find(|&j| {
                    active[j].0.brake
                        && active[j].0.dof == active[i].0.dof
                        && active[j].0.bounds.iter().all(|b| b.is_finite())
                })
                .map(|j| (i, j))
        })
        .collect();
    for &(i, j) in &pairs {
        for r in 0..n {
            matrix[r * n + i] -= matrix[r * n + j];
        }
        for c in 0..n {
            matrix[i * n + c] -= matrix[j * n + c];
        }
        rhs[i] -= rhs[j];
    }
    let mut torques = crate::loop_forces::bounded_feedback_solve(&matrix, &rhs, &bounds)?;
    for &(i, j) in &pairs {
        torques[j] -= torques[i];
    }
    for (index, ((row, gain), &torque)) in active.iter().zip(&torques).enumerate() {
        for (k, value) in response(row.dof).iter().enumerate() {
            acceleration[first + k] += torque * value;
        }
        // Rows inside their box, and a pair inside its sum's, keep answering
        // later rate changes with their gain.
        let mut held = torque > row.bounds[0] && torque < row.bounds[1];
        if let Some(&(i, j)) = pairs.iter().find(|&&(i, j)| index == i || index == j) {
            let sum = torques[i] + torques[j];
            let inside = sum > bounds[j][0] && sum < bounds[j][1];
            held = inside && (index == j || held);
        }
        let effort = &mut efforts[row.dof];
        let law = Some(DriveLaw {
            gain: *gain,
            target: row.target,
            bounds: row.bounds,
        });
        if row.brake {
            effort.brake = torque;
            effort.brake_gain = if held { *gain } else { 0.0 };
            effort.brake_law = law;
        } else {
            effort.drive = torque;
            effort.drive_gain = if held { *gain } else { 0.0 };
            effort.drive_law = law;
        }
    }
    if acceleration[first..first + count]
        .iter()
        .any(|a| !a.is_finite())
    {
        return Err(Error::Solver("non-finite joint drive reaction".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn law(gain: Real, target: Real, bound: Real) -> DriveLaw {
        DriveLaw {
            gain,
            target,
            bounds: [-bound, bound],
        }
    }

    #[test]
    fn a_single_drive_crosses_where_its_law_meets_its_bound() {
        let mut effort = JointEffort {
            drive: 4.0,
            drive_gain: 2.0,
            drive_law: Some(law(2.0, 3.0, 5.0)),
            ..JointEffort::default()
        };
        // The law is 4 at the rate 1 and meets the bound of 5 at 0.5.
        assert!(!crosses(&effort, 1.0, 0.6));
        assert!(crosses(&effort, 1.0, 0.4));
        effort.drive = 5.0;
        effort.drive_gain = 0.0;
        assert!(!crosses(&effort, 0.2, 0.4));
        assert!(crosses(&effort, 0.2, 0.6));
    }

    #[test]
    fn a_drive_and_brake_cross_where_their_sum_meets_its_bound() {
        let effort = JointEffort {
            drive: 4.0,
            brake: -1.0,
            drive_gain: 2.0,
            brake_gain: 1.0,
            drive_law: Some(law(2.0, 3.0, 50.0)),
            brake_law: Some(law(1.0, 0.0, 6.0)),
        };
        // The sum falls by 3 for each unit of rate, from 3 at the rate 1.
        assert!(!crosses(&effort, 1.0, 0.1));
        assert!(crosses(&effort, 1.0, -0.1));
    }
}
