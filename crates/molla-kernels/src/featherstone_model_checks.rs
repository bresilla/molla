//! What the compiled kernel needs from a model, checked when the model has changed.

use super::*;
use molla_storage::PassedCheck;

/// Limits the kernel was compiled with.
#[derive(Clone, Copy)]
pub(super) struct Compiled {
    pub(super) shape: JointShape,
    pub(super) mixed_stop_rows: usize,
    /// Another solver holds the joint stops.
    pub(super) external_bounds: bool,
}

#[derive(Default)]
pub(super) struct ModelChecks(PassedCheck<10, 4>);

impl ModelChecks {
    pub(super) fn run(&mut self, model: &Model, kernel: Compiled) -> Result<()> {
        self.0.run(
            [
                model.articulation_start.revision(),
                model.joint_type.revision(),
                model.joint_enabled.revision(),
                model.joint_parent.revision(),
                model.joint_dof_offset.revision(),
                model.joint_limit_lower.revision(),
                model.joint_limit_upper.revision(),
                model.joint_velocity_limit.revision(),
                model.joint_compliance.revision(),
                model.joint_reversed.revision(),
            ],
            [
                model.articulation_count,
                model.joint_count,
                model.joint_dof_total,
                usize::from(kernel.external_bounds),
            ],
            || validate(model, kernel),
        )
    }
}

fn validate(model: &Model, kernel: Compiled) -> Result<()> {
    if !kernel.shape.covers(JointShape::of(model)) {
        return Err(Error::Gpu(
            "the model has joint kinds this kernel was compiled without; recreate the kernel"
                .into(),
        ));
    }
    if !kernel.external_bounds && mixed_stop_capacity(model)? > kernel.mixed_stop_rows {
        return Err(Error::Gpu(
            "mixed joint stops exceed retained row capacity; recreate the kernel".into(),
        ));
    }
    validate_compliance(model)?;
    let reversed = model.joint_reversed.host()?;
    if reversed.len() != model.joint_count || reversed.iter().any(|&value| value > 1) {
        return Err(Error::Gpu("invalid GPU joint traversal flags".into()));
    }
    Ok(())
}
