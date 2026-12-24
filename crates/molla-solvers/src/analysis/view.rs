use molla_core::{BodyId, Error, JointId, Result};
use molla_math::{Real, SpatialVector, Transform};
use molla_sim::kinematics::joint_type;
use molla_sim::tendon::Tendon;
use molla_sim::{Control, Model, State, TendonWaypoint, Transmission, glob_match};

use super::dynamics::articulations;

/// One articulation matched by an [`ArticulationView`].
#[derive(Clone, Debug, PartialEq)]
pub struct ViewRow {
    /// Articulation index.
    pub articulation: usize,
    /// World the articulation lives in.
    pub world: usize,
    /// Matched joints in id order.
    pub joints: Vec<JointId>,
    /// Matched bodies in id order.
    pub bodies: Vec<BodyId>,
    /// Matched actuators in id order.
    pub actuators: Vec<usize>,
    coords: Vec<usize>,
    dofs: Vec<usize>,
    body_slots: Vec<usize>,
}

/// Batched access to the same joints, bodies and actuators of every matching
/// articulation, one row per articulation ordered by world (Newton `ArticulationView`).
///
/// Values are row-major: row `r` holds the selection of the `r`-th articulation.
/// Writing coordinates does not refresh body poses; run `eval_fk` afterwards.
#[derive(Clone, Debug, PartialEq)]
pub struct ArticulationView {
    rows: Vec<ViewRow>,
}

fn articulation_of_joints(model: &Model) -> Result<Vec<usize>> {
    let mut out = vec![0; model.joint_count];
    for (a, ([j0, j1], _)) in articulations(model)?.into_iter().enumerate() {
        out[j0..j1].fill(a);
    }
    Ok(out)
}

fn articulation_of_body(model: &Model, owner: &[usize], body: BodyId) -> Result<Option<usize>> {
    if body == BodyId::NONE {
        return Ok(None);
    }
    let child = model.joint_child.host()?;
    Ok((0..model.joint_count)
        .find(|&j| child[j] == body.index() as i32)
        .map(|j| owner[j]))
}

fn actuator_bodies(model: &Model, transmission: &Transmission) -> Result<Vec<BodyId>> {
    let child = model.joint_child.host()?;
    let joint_body = |j: JointId| BodyId::from_index(child[j.index()] as usize);
    let site_body = |s| model.site(s).map(|s| s.body);
    Ok(match *transmission {
        Transmission::Joint(j) | Transmission::JointInParent(j) => vec![joint_body(j)],
        Transmission::SliderCrank { crank_site, .. } => vec![site_body(crank_site)?],
        Transmission::Site { site, .. } => vec![site_body(site)?],
        Transmission::Body(b) => vec![b],
        Transmission::Tendon(t) => match model.tendon(t)? {
            Tendon::Fixed(f) => f.joints.iter().map(|(j, _)| joint_body(*j)).collect(),
            Tendon::Spatial(s) => {
                let mut out = Vec::new();
                for w in &s.path {
                    if let TendonWaypoint::Site(site) = w {
                        out.push(site_body(*site)?);
                    }
                }
                out
            }
        },
    })
}

fn signature(model: &Model, row: &ViewRow) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for j in &row.joints {
        out.push(format!("{:?}", joint_type(model, j.index())?));
    }
    out.push(format!(
        "{} bodies {} actuators",
        row.bodies.len(),
        row.actuators.len()
    ));
    Ok(out)
}

impl ArticulationView {
    /// Rows of every articulation owning a joint whose name matches `joints`
    /// (`*` any run, `?` one character). Every row must match the same joint types.
    pub fn new(model: &Model, joints: &str) -> Result<Self> {
        let owner = articulation_of_joints(model)?;
        let world = model.joint_world.host()?;
        let coord = model.joint_coord_offset.host()?;
        let dof = model.joint_dof_offset.host()?;
        let mut rows: Vec<ViewRow> = Vec::new();
        for j in model.joints_matching(joints) {
            let a = owner[j.index()];
            let row = match rows.iter_mut().position(|r| r.articulation == a) {
                Some(i) => &mut rows[i],
                None => {
                    rows.push(ViewRow {
                        articulation: a,
                        world: world[j.index()].max(0) as usize,
                        joints: Vec::new(),
                        bodies: Vec::new(),
                        actuators: Vec::new(),
                        coords: Vec::new(),
                        dofs: Vec::new(),
                        body_slots: Vec::new(),
                    });
                    rows.last_mut().expect("row just pushed")
                }
            };
            row.joints.push(j);
            row.coords
                .extend(coord[j.index()] as usize..coord[j.index() + 1] as usize);
            row.dofs
                .extend(dof[j.index()] as usize..dof[j.index() + 1] as usize);
        }
        if rows.is_empty() {
            return Err(Error::Solver(format!(
                "ArticulationView: no joint matches '{joints}'"
            )));
        }
        rows.sort_by_key(|r| (r.world, r.articulation));
        let view = Self { rows };
        view.check(model)?;
        Ok(view)
    }

    /// Also select, in each row's articulation, the bodies whose names match `pattern`.
    pub fn with_bodies(mut self, model: &Model, pattern: &str) -> Result<Self> {
        let owner = articulation_of_joints(model)?;
        for b in model.bodies_matching(pattern) {
            let a = articulation_of_body(model, &owner, b)?;
            if let Some(row) = self.rows.iter_mut().find(|r| Some(r.articulation) == a) {
                row.bodies.push(b);
                row.body_slots.push(b.index());
            }
        }
        self.check(model)?;
        Ok(self)
    }

    /// Also select, in each row's articulation, the actuators whose names match `pattern`.
    /// An actuator belongs to the articulation of the bodies its transmission moves.
    pub fn with_actuators(mut self, model: &Model, pattern: &str) -> Result<Self> {
        let owner = articulation_of_joints(model)?;
        for (i, a) in model.actuators().iter().enumerate() {
            if a.name.is_empty() || !glob_match(pattern, &a.name) {
                continue;
            }
            let mut home = None;
            for b in actuator_bodies(model, &a.transmission)? {
                let Some(art) = articulation_of_body(model, &owner, b)? else {
                    continue;
                };
                if home.is_some_and(|h| h != art) {
                    return Err(Error::Solver(format!(
                        "ArticulationView: actuator '{}' spans articulations",
                        a.name
                    )));
                }
                home = Some(art);
            }
            if let Some(row) = self.rows.iter_mut().find(|r| Some(r.articulation) == home) {
                row.actuators.push(i);
            }
        }
        self.check(model)?;
        Ok(self)
    }

    fn check(&self, model: &Model) -> Result<()> {
        let first = signature(model, &self.rows[0])?;
        for r in &self.rows[1..] {
            if signature(model, r)? != first {
                return Err(Error::Solver(format!(
                    "ArticulationView: articulation {} differs from articulation {}",
                    r.articulation, self.rows[0].articulation
                )));
            }
        }
        Ok(())
    }

    /// Matched articulations in row order.
    #[must_use]
    pub fn rows(&self) -> &[ViewRow] {
        &self.rows
    }

    /// Number of rows.
    #[must_use]
    pub fn count(&self) -> usize {
        self.rows.len()
    }

    /// Joint coordinates per row.
    #[must_use]
    pub fn coord_count(&self) -> usize {
        self.rows[0].coords.len()
    }

    /// Joint dofs per row.
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.rows[0].dofs.len()
    }

    fn gather<T: Copy>(&self, pick: impl Fn(&ViewRow) -> &[usize], from: &[T]) -> Result<Vec<T>> {
        let mut out = Vec::new();
        for r in &self.rows {
            for &i in pick(r) {
                out.push(*from.get(i).ok_or_else(|| {
                    Error::Solver("ArticulationView: source buffer too short".into())
                })?);
            }
        }
        Ok(out)
    }

    fn scatter<T: Copy>(
        &self,
        pick: impl Fn(&ViewRow) -> &[usize],
        values: &[T],
        to: &mut [T],
    ) -> Result<()> {
        let width = pick(&self.rows[0]).len();
        if values.len() != width * self.rows.len() {
            return Err(Error::Solver(format!(
                "ArticulationView: expected {} values, got {}",
                width * self.rows.len(),
                values.len()
            )));
        }
        for (r, chunk) in self.rows.iter().zip(values.chunks(width.max(1))) {
            for (&i, &v) in pick(r).iter().zip(chunk) {
                *to.get_mut(i).ok_or_else(|| {
                    Error::Solver("ArticulationView: target buffer too short".into())
                })? = v;
            }
        }
        Ok(())
    }

    /// Selected entries of a per-coordinate array, such as `state.joint_q`.
    pub fn gather_coords(&self, from: &[Real]) -> Result<Vec<Real>> {
        self.gather(|r| &r.coords, from)
    }

    /// Write `values` into the selected entries of a per-coordinate array.
    pub fn scatter_coords(&self, values: &[Real], to: &mut [Real]) -> Result<()> {
        self.scatter(|r| &r.coords, values, to)
    }

    /// Selected entries of a per-dof array, such as `state.joint_qd` or `control.joint_force`.
    pub fn gather_dofs(&self, from: &[Real]) -> Result<Vec<Real>> {
        self.gather(|r| &r.dofs, from)
    }

    /// Write `values` into the selected entries of a per-dof array.
    pub fn scatter_dofs(&self, values: &[Real], to: &mut [Real]) -> Result<()> {
        self.scatter(|r| &r.dofs, values, to)
    }

    /// Selected joint coordinates of `state`.
    pub fn joint_q(&self, state: &State) -> Result<Vec<Real>> {
        self.gather_coords(state.joint_q.host()?)
    }

    /// Set the selected joint coordinates of `state`.
    pub fn set_joint_q(&self, state: &mut State, values: &[Real]) -> Result<()> {
        self.scatter_coords(values, state.joint_q.host_mut()?)
    }

    /// Selected joint velocities of `state`.
    pub fn joint_qd(&self, state: &State) -> Result<Vec<Real>> {
        self.gather_dofs(state.joint_qd.host()?)
    }

    /// Set the selected joint velocities of `state`.
    pub fn set_joint_qd(&self, state: &mut State, values: &[Real]) -> Result<()> {
        self.scatter_dofs(values, state.joint_qd.host_mut()?)
    }

    /// Selected feed-forward joint efforts of `control`.
    pub fn joint_force(&self, control: &Control) -> Result<Vec<Real>> {
        self.gather_dofs(control.joint_force.host()?)
    }

    /// Set the selected feed-forward joint efforts of `control`.
    pub fn set_joint_force(&self, control: &mut Control, values: &[Real]) -> Result<()> {
        self.scatter_dofs(values, control.joint_force.host_mut()?)
    }

    /// Set the selected joint position and velocity targets of `control`.
    pub fn set_joint_targets(
        &self,
        control: &mut Control,
        positions: &[Real],
        velocities: &[Real],
    ) -> Result<()> {
        self.scatter_dofs(positions, control.joint_target_pos.host_mut()?)?;
        self.scatter_dofs(velocities, control.joint_target_vel.host_mut()?)
    }

    /// World poses of the selected bodies.
    pub fn body_poses(&self, state: &State) -> Result<Vec<Transform>> {
        self.gather(|r| &r.body_slots, state.body_q.host()?)
    }

    /// World twists (COM linear, angular) of the selected bodies.
    pub fn body_twists(&self, state: &State) -> Result<Vec<SpatialVector>> {
        self.gather(|r| &r.body_slots, state.body_qd.host()?)
    }

    /// Set the external world wrenches (at the COM) of the selected bodies in `control`.
    pub fn set_body_wrenches(&self, control: &mut Control, values: &[SpatialVector]) -> Result<()> {
        self.scatter(
            |r| &r.body_slots,
            values,
            control.body_external_f.host_mut()?,
        )
    }

    /// Selected entries of an actuator control vector.
    pub fn gather_ctrl(&self, ctrl: &[Real]) -> Result<Vec<Real>> {
        self.gather(|r| &r.actuators, ctrl)
    }

    /// Write `values` into the selected entries of an actuator control vector.
    pub fn scatter_ctrl(&self, values: &[Real], ctrl: &mut [Real]) -> Result<()> {
        self.scatter(|r| &r.actuators, values, ctrl)
    }
}
