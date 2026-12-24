use super::*;

/// Initial scene authoring with one final compilation and no intermediate solver snapshots.
/// Geometry and topology are validated by `build`; returned handles belong to the built scene.
pub struct RigidSceneBuilder {
    description: Description,
    gravity: Gravity,
}

impl Default for RigidSceneBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl RigidSceneBuilder {
    pub fn new() -> Self {
        Self {
            description: Description::default(),
            gravity: Gravity::new(Vec3::new(0.0, -9.81, 0.0)),
        }
    }

    /// Set every world's gravity and drop per-world overrides.
    pub fn set_gravity(&mut self, gravity: Vec3) -> Result<()> {
        validate_gravity(WorldId(0), gravity)?;
        self.gravity = Gravity::new(gravity);
        Ok(())
    }

    pub fn set_world_gravity(&mut self, world: WorldId, gravity: Vec3) -> Result<()> {
        validate_gravity(world, gravity)?;
        self.gravity.worlds.insert(world, gravity);
        Ok(())
    }

    pub fn insert_body(&mut self, desc: BodyDesc) -> Result<BodyHandle> {
        self.description.insert_body(desc)
    }

    pub fn insert_collider(&mut self, desc: ColliderDesc) -> Result<ColliderHandle> {
        self.description.insert_collider(desc)
    }

    pub fn insert_joint(&mut self, desc: JointDesc) -> Result<JointHandle> {
        self.description.insert_joint(desc)
    }

    /// Insert a compliant force joint without merging or projecting either tree.
    pub fn insert_loop_joint(
        &mut self,
        desc: JointDesc,
        softness: JointSoftness,
    ) -> Result<JointHandle> {
        self.description.insert_loop_joint(desc, Some(softness))
    }

    /// Insert a rigid axis or ball constraint without merging the endpoint trees.
    pub fn insert_rigid_loop_joint(&mut self, desc: JointDesc) -> Result<JointHandle> {
        self.description.insert_loop_joint(desc, None)
    }

    pub fn set_joint_equality(
        &mut self,
        driven: JointHandle,
        equality: Option<JointEquality>,
    ) -> Result<()> {
        self.description.set_joint_equality(driven, equality)
    }

    pub fn set_joint_cable(&mut self, id: JointHandle, params: CableParams) -> Result<()> {
        self.description.set_joint_cable(id, params)
    }

    pub fn set_distance_limits(&mut self, id: JointHandle, limits: DistanceLimits) -> Result<()> {
        limits.validate()?;
        if self.joint(id)?.kind != JointType::Distance {
            return Err(Error::Build(
                "distance limits require a distance joint".into(),
            ));
        }
        self.description.distance_limits.insert(id, limits);
        Ok(())
    }

    pub fn set_cone_limits(&mut self, id: JointHandle, limits: SphericalConeLimits) -> Result<()> {
        limits.validate()?;
        let joint = self.joint(id)?;
        if joint.kind != JointType::Ball {
            return Err(Error::Build("cone limits require a ball joint".into()));
        }
        if !limits.is_unrestricted() {
            crate::spherical_cone::basis(joint.axis)?;
        }
        if limits == SphericalConeLimits::default() {
            self.description.cone_limits.remove(&id);
        } else {
            self.description.cone_limits.insert(id, limits);
        }
        Ok(())
    }

    pub fn set_joint_limits(
        &mut self,
        id: JointHandle,
        axis: JointAxis,
        limits: Option<[Real; 2]>,
    ) -> Result<()> {
        axis.dof(self.joint(id)?.kind)?;
        if limits.is_some_and(|[lo, hi]| !lo.is_finite() || !hi.is_finite() || lo > hi) {
            return Err(Error::Build("invalid joint axis limits".into()));
        }
        self.description.joint_axes.get_mut(&id).unwrap()[axis as usize].limits = limits;
        Ok(())
    }

    pub fn set_joint_motor(
        &mut self,
        id: JointHandle,
        axis: JointAxis,
        motor: JointMotor,
    ) -> Result<()> {
        motor.validate()?;
        axis.dof(self.joint(id)?.kind)?;
        self.description.joint_axes.get_mut(&id).unwrap()[axis as usize].motor = Some(motor);
        Ok(())
    }

    /// Compile all staged authoring; failure returns no partially usable scene.
    pub fn build(self) -> Result<RigidScene> {
        RigidScene::from_description(self.description, self.gravity)
    }

    fn joint(&self, id: JointHandle) -> Result<&JointDesc> {
        self.description
            .joints
            .get(&id)
            .ok_or_else(|| missing("joint"))
    }
}
