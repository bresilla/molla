//! The differentiable stepping contract shared by every adjoint.
//!
//! A [`Differentiable`] advances a `State` exactly like the solver it wraps
//! and pulls an adjoint of the output state back onto the step inputs: the
//! input state, the control and the model parameters. Gradients are flat
//! `Vec<Real>` arrays laid out like the arrays they differentiate (see
//! [`StateField`], [`ControlField`], [`ModelField`]). An empty array means
//! the adjoint does not differentiate that input.

use molla_core::{Error, Result};
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::{Contacts, Control, Model, State};
use molla_storage::{Buffer, BufferElement, BufferUsage};

/// Flattening of the array element types into scalars.
trait Flat: Copy {
    const WIDTH: usize;
    fn write_to(self, out: &mut [Real]);
    fn read_from(values: &[Real]) -> Self;
}

impl Flat for Real {
    const WIDTH: usize = 1;
    fn write_to(self, out: &mut [Real]) {
        out[0] = self;
    }
    fn read_from(values: &[Real]) -> Self {
        values[0]
    }
}

impl Flat for Vec3 {
    const WIDTH: usize = 3;
    fn write_to(self, out: &mut [Real]) {
        out.copy_from_slice(&self.to_array());
    }
    fn read_from(values: &[Real]) -> Self {
        Self::new(values[0], values[1], values[2])
    }
}

impl Flat for SpatialVector {
    const WIDTH: usize = 6;
    fn write_to(self, out: &mut [Real]) {
        self.linear.write_to(&mut out[..3]);
        self.angular.write_to(&mut out[3..]);
    }
    fn read_from(values: &[Real]) -> Self {
        Self::new(Vec3::read_from(&values[..3]), Vec3::read_from(&values[3..]))
    }
}

impl Flat for Transform {
    const WIDTH: usize = 7;
    fn write_to(self, out: &mut [Real]) {
        self.position.write_to(&mut out[..3]);
        out[3..].copy_from_slice(&self.rotation.to_array());
    }
    fn read_from(values: &[Real]) -> Self {
        Self::new(
            Vec3::read_from(&values[..3]),
            Quat::from_xyzw(values[3], values[4], values[5], values[6]),
        )
    }
}

impl Flat for Mat3 {
    const WIDTH: usize = 9;
    fn write_to(self, out: &mut [Real]) {
        out.copy_from_slice(&self.to_cols_array());
    }
    fn read_from(values: &[Real]) -> Self {
        Self::from_cols_slice(values)
    }
}

fn flatten<T: Flat>(items: &[T]) -> Vec<Real> {
    let mut out = vec![0.0; items.len() * T::WIDTH];
    for (item, chunk) in items.iter().zip(out.chunks_exact_mut(T::WIDTH)) {
        item.write_to(chunk);
    }
    out
}

fn unflatten<T: Flat>(items: &mut [T], values: &[Real]) -> Result<()> {
    if values.len() != items.len() * T::WIDTH {
        return Err(Error::Solver(format!(
            "gradient array has {} scalars, expected {}",
            values.len(),
            items.len() * T::WIDTH
        )));
    }
    for (item, chunk) in items.iter_mut().zip(values.chunks_exact(T::WIDTH)) {
        *item = T::read_from(chunk);
    }
    Ok(())
}

/// A differentiable array: a buffer, or a scalar seen as one element.
trait Array {
    fn read_flat(&self) -> Result<Vec<Real>>;
    fn write_flat(&mut self, values: &[Real]) -> Result<()>;
    fn elements(&self) -> usize;
}

impl<T: Flat + BufferElement> Array for Buffer<T> {
    fn read_flat(&self) -> Result<Vec<Real>> {
        Ok(flatten(self.host()?))
    }
    fn write_flat(&mut self, values: &[Real]) -> Result<()> {
        unflatten(self.host_mut()?, values)
    }
    fn elements(&self) -> usize {
        self.len()
    }
}

impl Array for Real {
    fn read_flat(&self) -> Result<Vec<Real>> {
        Ok(vec![*self])
    }
    fn write_flat(&mut self, values: &[Real]) -> Result<()> {
        unflatten(std::slice::from_mut(self), values)
    }
    fn elements(&self) -> usize {
        1
    }
}

macro_rules! grad_struct {
    (
        $(#[$meta:meta])*
        $name:ident, $field_enum:ident, $owner:ty {
            $($(#[$fmeta:meta])* $variant:ident => $member:ident: $elem:ty,)+
        }
    ) => {
        /// One differentiable array.
        #[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
        pub enum $field_enum {
            $($(#[$fmeta])* $variant,)+
        }

        impl $field_enum {
            /// Every field, in declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$variant,)+];

            /// Scalars per array element.
            #[must_use]
            pub fn width(self) -> usize {
                match self {
                    $(Self::$variant => <$elem as Flat>::WIDTH,)+
                }
            }

            /// The array, flattened into scalars.
            pub fn read(self, owner: &$owner) -> Result<Vec<Real>> {
                match self {
                    $(Self::$variant => Array::read_flat(&owner.$member),)+
                }
            }

            /// Overwrite the array from flattened scalars.
            pub fn write(self, owner: &mut $owner, values: &[Real]) -> Result<()> {
                match self {
                    $(Self::$variant => Array::write_flat(&mut owner.$member, values),)+
                }
            }

            /// Number of scalars in the array.
            #[must_use]
            pub fn len(self, owner: &$owner) -> usize {
                match self {
                    $(Self::$variant => Array::elements(&owner.$member) * <$elem as Flat>::WIDTH,)+
                }
            }
        }

        $(#[$meta])*
        #[derive(Clone, Debug, Default, PartialEq)]
        pub struct $name {
            $($(#[$fmeta])* pub $member: Vec<Real>,)+
        }

        impl $name {
            /// Gradient array of `field`.
            #[must_use]
            pub fn get(&self, field: $field_enum) -> &[Real] {
                match field {
                    $($field_enum::$variant => &self.$member,)+
                }
            }

            /// Mutable gradient array of `field`.
            pub fn get_mut(&mut self, field: $field_enum) -> &mut Vec<Real> {
                match field {
                    $($field_enum::$variant => &mut self.$member,)+
                }
            }

            /// Element-wise sum; an empty array counts as zeros.
            pub fn accumulate(&mut self, other: &Self) -> Result<()> {
                $(accumulate(&mut self.$member, &other.$member, stringify!($member))?;)+
                Ok(())
            }

            /// `true` when no array is filled.
            #[must_use]
            pub fn is_empty(&self) -> bool {
                true $(&& self.$member.is_empty())+
            }
        }
    };
}

fn accumulate(into: &mut Vec<Real>, from: &[Real], name: &str) -> Result<()> {
    if from.is_empty() {
        return Ok(());
    }
    if into.is_empty() {
        into.extend_from_slice(from);
        return Ok(());
    }
    if into.len() != from.len() {
        return Err(Error::Solver(format!(
            "gradient {name}: cannot add {} scalars to {}",
            from.len(),
            into.len()
        )));
    }
    for (a, b) in into.iter_mut().zip(from) {
        *a += b;
    }
    Ok(())
}

grad_struct! {
    /// Gradient with respect to the arrays of a `State`.
    StateGrad, StateField, State {
        /// Joint coordinates, one scalar per coordinate.
        JointQ => joint_q: Real,
        /// Joint velocities, one scalar per DOF.
        JointQd => joint_qd: Real,
        /// Body poses: position xyz, then rotation quaternion xyzw.
        BodyQ => body_q: Transform,
        /// Body twists: COM linear velocity xyz, then angular velocity xyz.
        BodyQd => body_qd: SpatialVector,
        /// Body wrenches at the COM: force xyz, then torque xyz.
        BodyF => body_f: SpatialVector,
        /// Particle positions.
        ParticleQ => particle_q: Vec3,
        /// Particle velocities.
        ParticleQd => particle_qd: Vec3,
        /// Particle forces.
        ParticleF => particle_f: Vec3,
    }
}

grad_struct! {
    /// Gradient with respect to the arrays of a `Control`.
    ControlGrad, ControlField, Control {
        /// Feed-forward joint efforts.
        JointForce => joint_force: Real,
        /// Drive position targets.
        JointTargetPos => joint_target_pos: Real,
        /// Drive velocity targets.
        JointTargetVel => joint_target_vel: Real,
        /// External body wrenches at the COM: force xyz, then torque xyz.
        BodyExternalF => body_external_f: SpatialVector,
    }
}

grad_struct! {
    /// Gradient with respect to parameter arrays of a `Model`.
    ModelGrad, ModelField, Model {
        /// Body masses.
        BodyMass => body_mass: Real,
        /// Body inverse masses.
        BodyInvMass => body_inv_mass: Real,
        /// Body COM offsets in the body frame.
        BodyCom => body_com: Vec3,
        /// Body rotational inertia about the COM, column-major.
        BodyInertia => body_inertia: Mat3,
        /// Body inverse rotational inertia, column-major.
        BodyInvInertia => body_inv_inertia: Mat3,
        /// Gravity per world.
        Gravity => gravity: Vec3,
        /// Global angular body damping (1/s).
        AngularDamping => angular_damping: Real,
        /// Joint armature per DOF.
        JointArmature => joint_armature: Real,
        /// Viscous joint friction per DOF.
        JointFriction => joint_friction: Real,
    }
}

/// Gradients of one step with respect to its inputs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepGrads {
    pub state: StateGrad,
    pub control: ControlGrad,
    pub model: ModelGrad,
}

/// Dense step Jacobians for the packed state `x` and control `u`.
#[derive(Clone, Debug, PartialEq)]
pub struct Linearization {
    pub nx: usize,
    pub nu: usize,
    /// `∂x'/∂x`, row-major `nx × nx`.
    pub fx: Vec<Real>,
    /// `∂x'/∂u`, row-major `nx × nu`.
    pub fu: Vec<Real>,
}

/// A solver step with its vector-Jacobian product.
pub trait Differentiable {
    /// What the forward step keeps for the backward step.
    type Record;

    /// Advance `state_in` by `dt` into `state_out`, as the solver steps it.
    fn forward(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<Self::Record>;

    /// Pull `adjoint`, the gradient of a loss with respect to the output
    /// state of `record`'s step, back onto that step's inputs.
    fn vjp(
        &mut self,
        model: &Model,
        record: &Self::Record,
        adjoint: &StateGrad,
    ) -> Result<StepGrads>;

    /// Step Jacobians over the packed fields, one vector-Jacobian product per row.
    fn linearize(
        &mut self,
        model: &Model,
        record: &Self::Record,
        state: &State,
        control: &Control,
        x: &[StateField],
        u: &[ControlField],
    ) -> Result<Linearization> {
        let x_len: Vec<usize> = x.iter().map(|f| f.len(state)).collect();
        let u_len: Vec<usize> = u.iter().map(|f| f.len(control)).collect();
        let nx: usize = x_len.iter().sum();
        let nu: usize = u_len.iter().sum();
        let mut fx = vec![0.0; nx * nx];
        let mut fu = vec![0.0; nx * nu];
        let mut row = 0;
        for (&field, &len) in x.iter().zip(&x_len) {
            for i in 0..len {
                let mut seed = StateGrad::default();
                let slot = seed.get_mut(field);
                slot.resize(len, 0.0);
                slot[i] = 1.0;
                let grads = self.vjp(model, record, &seed)?;
                pack_row(&grads.state, x, &x_len, &mut fx[row * nx..(row + 1) * nx]);
                pack_control_row(&grads.control, u, &u_len, &mut fu[row * nu..(row + 1) * nu]);
                row += 1;
            }
        }
        Ok(Linearization { nx, nu, fx, fu })
    }
}

fn pack_row(grad: &StateGrad, fields: &[StateField], lens: &[usize], out: &mut [Real]) {
    let mut at = 0;
    for (&field, &len) in fields.iter().zip(lens) {
        let values = grad.get(field);
        if !values.is_empty() {
            out[at..at + len].copy_from_slice(values);
        }
        at += len;
    }
}

fn pack_control_row(grad: &ControlGrad, fields: &[ControlField], lens: &[usize], out: &mut [Real]) {
    let mut at = 0;
    for (&field, &len) in fields.iter().zip(lens) {
        let values = grad.get(field);
        if !values.is_empty() {
            out[at..at + len].copy_from_slice(values);
        }
        at += len;
    }
}

/// Concatenated state arrays.
pub fn pack_state(state: &State, fields: &[StateField]) -> Result<Vec<Real>> {
    let mut out = Vec::new();
    for &field in fields {
        out.extend(field.read(state)?);
    }
    Ok(out)
}

/// Overwrite state arrays from a concatenation made by [`pack_state`].
pub fn unpack_state(state: &mut State, fields: &[StateField], values: &[Real]) -> Result<()> {
    let mut at = 0;
    for &field in fields {
        let len = field.len(state);
        let chunk = values
            .get(at..at + len)
            .ok_or_else(|| Error::Solver("packed state is too short".into()))?;
        field.write(state, chunk)?;
        at += len;
    }
    if at != values.len() {
        return Err(Error::Solver("packed state is too long".into()));
    }
    Ok(())
}

/// Concatenated control arrays.
pub fn pack_control(control: &Control, fields: &[ControlField]) -> Result<Vec<Real>> {
    let mut out = Vec::new();
    for &field in fields {
        out.extend(field.read(control)?);
    }
    Ok(out)
}

/// Overwrite control arrays from a concatenation made by [`pack_control`].
pub fn unpack_control(
    control: &mut Control,
    fields: &[ControlField],
    values: &[Real],
) -> Result<()> {
    let mut at = 0;
    for &field in fields {
        let len = field.len(control);
        let chunk = values
            .get(at..at + len)
            .ok_or_else(|| Error::Solver("packed control is too short".into()))?;
        field.write(control, chunk)?;
        at += len;
    }
    if at != values.len() {
        return Err(Error::Solver("packed control is too long".into()));
    }
    Ok(())
}

fn copy<T: BufferElement>(buffer: &Buffer<T>) -> Result<Buffer<T>> {
    Ok(Buffer::from_vec(
        buffer.host()?.to_vec(),
        BufferUsage::Storage,
    ))
}

/// Host copy of a control set.
pub fn clone_control(control: &Control) -> Result<Control> {
    Ok(Control {
        joint_target_mode: copy(&control.joint_target_mode)?,
        joint_target_pos: copy(&control.joint_target_pos)?,
        joint_target_vel: copy(&control.joint_target_vel)?,
        joint_target_kp: copy(&control.joint_target_kp)?,
        joint_target_kd: copy(&control.joint_target_kd)?,
        joint_motor_model: copy(&control.joint_motor_model)?,
        joint_motor_max_force: copy(&control.joint_motor_max_force)?,
        joint_force: copy(&control.joint_force)?,
        joint_damping: copy(&control.joint_damping)?,
        body_external_f: copy(&control.body_external_f)?,
    })
}

/// States and step records of a forward rollout.
pub struct Rollout<R> {
    /// `x_0 .. x_T`.
    pub states: Vec<State>,
    /// One record per step.
    pub records: Vec<R>,
}

/// Step `initial` once per control, recording every step.
pub fn rollout<D: Differentiable>(
    solver: &mut D,
    model: &Model,
    initial: &State,
    controls: &[Control],
    contacts: &Contacts,
    dt: Real,
) -> Result<Rollout<D::Record>> {
    let mut states = Vec::with_capacity(controls.len() + 1);
    let mut records = Vec::with_capacity(controls.len());
    states.push(initial.clone_host()?);
    for control in controls {
        let mut next = initial.clone_host()?;
        let record = solver.forward(
            model,
            &states[states.len() - 1],
            control,
            contacts,
            dt,
            &mut next,
        )?;
        records.push(record);
        states.push(next);
    }
    Ok(Rollout { states, records })
}

/// Gradients of a trajectory loss with respect to its inputs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrajectoryGrads {
    /// With respect to `x_0`.
    pub initial: StateGrad,
    /// With respect to each step's control.
    pub controls: Vec<ControlGrad>,
    /// With respect to the model, summed over the steps.
    pub model: ModelGrad,
}

/// Reverse pass over `rollout`; `seeds[t]` is the loss gradient with respect to `x_t`.
pub fn backward<D: Differentiable>(
    solver: &mut D,
    model: &Model,
    rollout: &Rollout<D::Record>,
    seeds: &[StateGrad],
) -> Result<TrajectoryGrads> {
    let steps = rollout.records.len();
    if seeds.len() != steps + 1 {
        return Err(Error::Solver(format!(
            "backward needs {} state seeds, got {}",
            steps + 1,
            seeds.len()
        )));
    }
    let mut adjoint = seeds[steps].clone();
    let mut controls = vec![ControlGrad::default(); steps];
    let mut model_grad = ModelGrad::default();
    for t in (0..steps).rev() {
        let grads = solver.vjp(model, &rollout.records[t], &adjoint)?;
        controls[t] = grads.control;
        model_grad.accumulate(&grads.model)?;
        adjoint = grads.state;
        adjoint.accumulate(&seeds[t])?;
    }
    Ok(TrajectoryGrads {
        initial: adjoint,
        controls,
        model: model_grad,
    })
}

/// Seeds that load only the final state of a `steps`-step rollout.
#[must_use]
pub fn final_seeds(steps: usize, last: StateGrad) -> Vec<StateGrad> {
    let mut seeds = vec![StateGrad::default(); steps + 1];
    seeds[steps] = last;
    seeds
}
