//! Checks of a step's model and drive settings, run when those have changed.

use crate::core::Result;
use crate::sim::{Contacts, Model};
use crate::{Consumes, require_consumable};
#[cfg(feature = "gpu")]
use crate::{core::Error, sim::Control};
use molla_storage::PassedCheck;

#[derive(Default)]
pub(super) struct StepChecks {
    consumable: PassedCheck<4, 3>,
    #[cfg(feature = "gpu")]
    motors: PassedCheck<2, 0>,
}

impl StepChecks {
    /// Refuses joints, equality rows and contacts the backend does not integrate.
    pub(super) fn consumable(
        &mut self,
        model: &Model,
        contacts: &Contacts,
        consumes: Consumes,
    ) -> Result<()> {
        self.consumable.run(
            [
                model.joint_type.revision(),
                model.joint_enabled.revision(),
                model.equality_type.revision(),
                model.equality_enabled.revision(),
            ],
            [
                model.joint_count,
                model.equality_count,
                contacts.count as usize,
            ],
            || require_consumable("FeatherstoneSolver", model, contacts, consumes),
        )
    }

    /// Refuses motor models and motor force caps the GPU backend does not know.
    #[cfg(feature = "gpu")]
    pub(super) fn motors(&mut self, control: &Control) -> Result<()> {
        let (models, caps) = (&control.joint_motor_model, &control.joint_motor_max_force);
        self.motors
            .run([models.revision(), caps.revision()], [], || {
                if models.host()?.iter().any(|&m| m > 1) {
                    return Err(Error::Solver("unknown GPU motor model".into()));
                }
                if caps.host()?.iter().any(|cap| cap.is_nan() || *cap < 0.0) {
                    return Err(Error::Solver(
                        "motor-only caps must be nonnegative and not NaN".into(),
                    ));
                }
                Ok(())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ALL_JOINT_TYPES;
    use crate::core::BodyId;
    use crate::math::{Transform, Vec3};
    use crate::sim::{BodyParams, EqualityType, ModelBuilder};

    const UNKNOWN: u32 = 99;

    /// Two joints and one equality row.
    fn model() -> Model {
        let mut b = ModelBuilder::new();
        b.begin_articulation();
        let mut parent = BodyId::NONE;
        let mut joints = Vec::new();
        for _ in 0..2 {
            let body = b.add_body(BodyParams::new());
            let at = Transform::IDENTITY;
            joints.push(b.add_joint_revolute(parent, body, at, at, Vec3::Z).unwrap());
            parent = body;
        }
        b.add_equality_joint(joints[1], joints[0], [0.0, 1.0, 0.0, 0.0, 0.0])
            .unwrap();
        b.build().unwrap()
    }

    fn consumes() -> Consumes {
        Consumes {
            joints: &ALL_JOINT_TYPES,
            equalities: &[EqualityType::Joint],
            contacts: false,
        }
    }

    type Edit = fn(&mut Model, &mut Contacts);

    #[test]
    fn a_change_of_every_input_is_checked_again() {
        let cases: [(&str, Edit, Edit); 7] = [
            (
                "joint type",
                |_, _| {},
                |m, _| m.joint_type.host_mut().unwrap()[1] = UNKNOWN,
            ),
            (
                "joint enabled",
                |m, _| {
                    m.joint_type.host_mut().unwrap()[1] = UNKNOWN;
                    m.joint_enabled.host_mut().unwrap()[1] = 0;
                },
                |m, _| m.joint_enabled.host_mut().unwrap()[1] = 1,
            ),
            (
                "joint count",
                |m, _| {
                    m.joint_type.host_mut().unwrap()[1] = UNKNOWN;
                    m.joint_count = 1;
                },
                |m, _| m.joint_count = 2,
            ),
            (
                "equality type",
                |_, _| {},
                |m, _| m.equality_type.host_mut().unwrap()[0] = EqualityType::Connect as u32,
            ),
            (
                "equality enabled",
                |m, _| {
                    m.equality_type.host_mut().unwrap()[0] = EqualityType::Connect as u32;
                    m.equality_enabled.host_mut().unwrap()[0] = 0;
                },
                |m, _| m.equality_enabled.host_mut().unwrap()[0] = 1,
            ),
            (
                "equality count",
                |m, _| {
                    m.equality_type.host_mut().unwrap()[0] = EqualityType::Connect as u32;
                    m.equality_count = 0;
                },
                |m, _| m.equality_count = 1,
            ),
            ("contacts", |_, _| {}, |_, c| c.count = 1),
        ];
        for (name, prepare, spoil) in cases {
            let (mut model, mut contacts) = (model(), Contacts::with_capacity(1));
            let mut checks = StepChecks::default();
            prepare(&mut model, &mut contacts);
            for _ in 0..2 {
                checks.consumable(&model, &contacts, consumes()).unwrap();
            }
            spoil(&mut model, &mut contacts);
            for _ in 0..2 {
                let again = checks.consumable(&model, &contacts, consumes());
                assert!(again.is_err(), "{name} passed");
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn a_change_of_the_motors_is_checked_again() {
        let model = model();
        for spoil in [
            (|c| c.joint_motor_model.host_mut().unwrap()[1] = 2) as fn(&mut Control),
            |c| c.joint_motor_max_force.host_mut().unwrap()[1] = -1.0,
            |c| c.joint_motor_max_force.host_mut().unwrap()[1] = f64::NAN,
        ] {
            let mut control = model.control();
            let mut checks = StepChecks::default();
            checks.motors(&control).unwrap();
            checks.motors(&control).unwrap();
            spoil(&mut control);
            assert!(checks.motors(&control).is_err());
        }
    }
}
