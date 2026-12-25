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

/// A solved drive or brake as a soft row of a later impulse solve on the
/// same step; its impulse is `dt` times the change of its torque.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Coupling {
    pub(crate) dof: usize,
    pub(crate) brake: bool,
    /// Row velocity minus the DOF rate.
    pub(crate) offset: Real,
    pub(crate) softness: Real,
    pub(crate) bounds: [Real; 2],
}

/// The coupling rows of the solved drives and brakes on `dofs`, centred on
/// the torques they hold at the predicted `rates`.
pub(crate) fn couplings(
    efforts: &[JointEffort],
    dofs: std::ops::Range<usize>,
    rates: &[Real],
    dt: Real,
) -> Vec<Coupling> {
    let mut rows = Vec::new();
    for dof in dofs {
        let Some(effort) = efforts.get(dof) else {
            continue;
        };
        for (brake, law, torque) in [
            (false, effort.drive_law, effort.drive),
            (true, effort.brake_law, effort.brake),
        ] {
            if let Some(law) = law {
                // A held row continues its torque; a bound one its law past the bound.
                let rate = rates[dof];
                let free = law.gain * (law.target - rate);
                let centre = if torque >= law.bounds[1] {
                    free.max(torque)
                } else if torque <= law.bounds[0] {
                    free.min(torque)
                } else {
                    torque
                };
                rows.push(Coupling {
                    dof,
                    brake,
                    offset: (torque - centre) / law.gain - rate,
                    softness: 1.0 / (dt * law.gain),
                    bounds: law.bounds.map(|bound| dt * (bound - torque)),
                });
            }
        }
    }
    rows
}

/// Adds coupled impulses to their torques; a row keeps answering later rate
/// changes with its gain while its torque stays inside its bounds.
pub(crate) fn absorb(efforts: &mut [JointEffort], rows: &[(Coupling, Real)], dt: Real) {
    for (row, impulse) in rows {
        let effort = &mut efforts[row.dof];
        let (torque, gain, law) = if row.brake {
            (&mut effort.brake, &mut effort.brake_gain, effort.brake_law)
        } else {
            (&mut effort.drive, &mut effort.drive_gain, effort.drive_law)
        };
        let Some(law) = law else {
            continue;
        };
        *torque += impulse / dt;
        *gain = if *torque > law.bounds[0] && *torque < law.bounds[1] {
            law.gain
        } else {
            0.0
        };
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
    let torques = crate::loop_forces::bounded_feedback_solve(&matrix, &rhs, &bounds)?;
    for ((row, gain), torque) in active.iter().zip(torques) {
        for (k, value) in response(row.dof).iter().enumerate() {
            acceleration[first + k] += torque * value;
        }
        // Rows inside their box keep answering later rate changes with their gain.
        let held = torque > row.bounds[0] && torque < row.bounds[1];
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
