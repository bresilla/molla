use molla_core::{Error, Result};
use molla_math::Real;
use molla_sim::runtime::{ModelImport, RigidScene};
use molla_sim::{Contacts, Control, Model, State};

use super::RigidWorld;
use crate::Solver;

impl RigidWorld {
    /// A world over every row of `model`, keeping the row-to-handle map for [`Solver::step`].
    pub fn from_model(model: &Model) -> Result<Self> {
        let (scene, import) = RigidScene::from_model(model)?;
        let mut world = Self::from_scene(scene)?;
        world.model_import = Some(import);
        Ok(world)
    }

    pub fn model_import(&self) -> Option<&ModelImport> {
        self.model_import.as_ref()
    }

    fn check_model(&self, model: &Model) -> Result<()> {
        let scene = self.scene.model();
        let (bodies, shapes, joints) = match &self.model_import {
            Some(import) => (
                import.bodies.len(),
                import.colliders.len(),
                import.joints.len(),
            ),
            None => (scene.body_count, scene.shape_count, scene.joint_count),
        };
        if (model.body_count, model.shape_count, model.joint_count) != (bodies, shapes, joints) {
            return Err(Error::Solver(
                "RigidWorld steps only the model it was built from".into(),
            ));
        }
        Ok(())
    }
}

impl Solver for RigidWorld {
    /// Load `state_in` and `control`, run [`RigidWorld::step`] with its own collision
    /// pipeline, and write the result in the model's layout.
    fn step(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        if contacts.count > 0 {
            return Err(Error::Solver(
                "RigidWorld detects its own contacts; pass an empty contact set".into(),
            ));
        }
        self.check_model(model)?;
        let import = self.model_import.as_ref();
        self.scene.import_state(import, state_in, control)?;
        RigidWorld::step(self, dt)?;
        self.scene
            .export_state(self.model_import.as_ref(), state_out)
    }
}
