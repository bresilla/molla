//! GPU twin of [`GeneralActuatorBank`] for actuators on 1-dof joints.
//!
//! Every [`GeneralActuator`] whose transmission is a revolute or prismatic joint and
//! whose gain and bias are affine runs here with the CPU force law: control clamp,
//! delay line, activation dynamics (none, integrator, filter, exact filter, PID
//! integral), force range and DC-motor or table limits. Controls live in a device
//! buffer, so a neural controller can write them without a host round trip. The bank
//! adds `gear · force` into `control.joint_force`; several actuators may share a dof.

use molla_compute::Engine;
use molla_core::{Error, Result};
use molla_kernels::{
    ACTUATOR_BANK_INFO, ACTUATOR_BANK_PARAMS, ActuatorBankBuffers, ActuatorBankKernel,
    ActuatorBankShape,
};
use molla_math::Real;
use molla_sim::kinematics::joint_type;
use molla_sim::{
    ActuatorBias, ActuatorDynamics, ActuatorGain, ActuatorLimit, Control, GeneralActuator,
    GeneralActuatorBank, JointType, Model, State, Transmission,
};
use molla_storage::{Buffer, BufferUsage};

pub struct GpuActuatorBank {
    kernel: ActuatorBankKernel,
    shape: ActuatorBankShape,
    ctrl: Buffer<Real>,
    params: Buffer<Real>,
    info: Buffer<u32>,
    state: Buffer<Real>,
    ring: Buffer<u32>,
}

struct Packed {
    params: Vec<Real>,
    tables: Vec<Real>,
    info: Vec<u32>,
    state: Vec<Real>,
    history: Vec<Real>,
    ring: Vec<u32>,
    dofs: Vec<(u32, usize)>,
}

fn device_of(engine: &Engine) -> Result<(&wgpu::Device, &wgpu::Queue)> {
    let device = engine
        .device()
        .ok_or_else(|| Error::Gpu("actuator bank: no GPU device".into()))?;
    let queue = engine
        .queue()
        .ok_or_else(|| Error::Gpu("actuator bank: no GPU queue".into()))?;
    Ok((device, queue))
}

fn pack(model: &Model, actuators: &[GeneralActuator]) -> Result<Packed> {
    let coord = model.joint_coord_offset.host()?;
    let dof = model.joint_dof_offset.host()?;
    let mut p = Packed {
        params: Vec::with_capacity(actuators.len() * ACTUATOR_BANK_PARAMS),
        tables: Vec::new(),
        info: Vec::with_capacity(actuators.len() * ACTUATOR_BANK_INFO),
        state: vec![0.0; 2 * actuators.len()],
        history: Vec::new(),
        ring: Vec::with_capacity(2 * actuators.len()),
        dofs: Vec::new(),
    };
    for (i, a) in actuators.iter().enumerate() {
        a.validate(model)?;
        let bad = |m: &str| Error::Solver(format!("gpu actuator '{}': {m}", a.name));
        let joint = match a.transmission {
            Transmission::Joint(j) | Transmission::JointInParent(j) => j.index(),
            _ => return Err(bad("only joint transmissions run on the GPU")),
        };
        if !matches!(
            joint_type(model, joint)?,
            JointType::Revolute | JointType::Prismatic
        ) {
            return Err(bad("only revolute and prismatic joints run on the GPU"));
        }
        let gain = match a.gain {
            ActuatorGain::Fixed(g) => [g, 0.0, 0.0],
            ActuatorGain::Affine(g) => g,
            ActuatorGain::Muscle(_) => return Err(bad("muscle gains run on the CPU")),
        };
        let bias = match a.bias {
            ActuatorBias::None => [0.0; 3],
            ActuatorBias::Affine(b) => b,
            ActuatorBias::Muscle(_) => return Err(bad("muscle biases run on the CPU")),
        };
        let (kind, tau, imax) = match a.dynamics {
            ActuatorDynamics::None => (0, 0.0, 0.0),
            ActuatorDynamics::Integrator => (1, 0.0, 0.0),
            ActuatorDynamics::Filter { tau } => (2, tau, 0.0),
            ActuatorDynamics::FilterExact { tau } => (3, tau, 0.0),
            ActuatorDynamics::IntegralError { ki, imax } => (4, ki, imax),
            ActuatorDynamics::Muscle { .. } => return Err(bad("muscle dynamics run on the CPU")),
        };
        let range = |r: Option<[Real; 2]>| r.unwrap_or([0.0; 2]);
        let mut limit = [0.0; 3];
        let (limit_kind, table_offset, table_len) = match &a.limit {
            ActuatorLimit::None => (0, 0, 0),
            ActuatorLimit::DcMotor {
                stall,
                no_load_speed,
                corner_velocity,
            } => {
                limit = [*stall, *no_load_speed, *corner_velocity];
                (1, 0, 0)
            }
            ActuatorLimit::Table { lengths, efforts } => {
                let offset = p.tables.len();
                p.tables.extend(lengths.iter().chain(efforts));
                (2, offset, lengths.len())
            }
        };
        p.params.push(a.gear[0]);
        p.params.extend(gain);
        p.params.extend(bias);
        p.params.extend([tau, imax]);
        for r in [a.ctrl_range, a.force_range, a.act_range] {
            p.params.extend(range(r));
        }
        p.params.extend(limit);
        p.params.extend([0.0, 0.0]);
        let flags = u32::from(a.ctrl_range.is_some())
            | u32::from(a.force_range.is_some()) << 1
            | u32::from(a.act_range.is_some()) << 2
            | u32::from(a.act_early) << 3;
        let history_offset = p.history.len();
        let mut line: Vec<Real> = a.history.iter().rev().take(a.delay).copied().collect();
        line.reverse();
        let filled = line.len();
        line.resize(a.delay, 0.0);
        p.history.extend(line);
        p.ring.extend([0, filled as u32]);
        let cast = |v: usize| u32::try_from(v).map_err(|_| bad("index exceeds u32"));
        p.info.extend([
            coord[joint],
            dof[joint],
            kind,
            flags,
            limit_kind,
            cast(a.delay)?,
            cast(history_offset)?,
            cast(table_offset)?,
            cast(table_len)?,
            0,
        ]);
        p.state[i] = a.activation;
        p.dofs.push((dof[joint], i));
    }
    Ok(p)
}

impl GpuActuatorBank {
    /// Bank running `actuators` of `model` on the engine's GPU.
    pub fn new(engine: &Engine, model: &Model, actuators: &[GeneralActuator]) -> Result<Self> {
        if actuators.is_empty() {
            return Err(Error::Solver("gpu actuator bank: no actuators".into()));
        }
        let (device, queue) = device_of(engine)?;
        let mut p = pack(model, actuators)?;
        let n = actuators.len();
        p.dofs.sort_unstable();
        let mut rows = Vec::new();
        let mut list = Vec::with_capacity(n);
        for (k, &(d, i)) in p.dofs.iter().enumerate() {
            if k == 0 || p.dofs[k - 1].0 != d {
                rows.push([d, k as u32, k as u32]);
            }
            if let Some(row) = rows.last_mut() {
                row[2] = k as u32 + 1;
            }
            list.push(i as u32);
        }
        let list_offset = (p.info.len() + 3 * rows.len()) as u32;
        p.info.extend(rows.iter().flatten());
        p.info.extend(list);
        p.params.extend(p.tables);
        p.state.extend(p.history);
        let shape = ActuatorBankShape {
            actuator_count: n as u32,
            dof_count: rows.len() as u32,
            list_offset,
            overwrite: false,
        };
        let upload_real = |v: Vec<Real>| -> Result<Buffer<Real>> {
            let mut b = Buffer::from_vec(v, BufferUsage::Storage);
            b.ensure_device(device)?;
            b.upload(queue)?;
            Ok(b)
        };
        let upload_u32 = |v: Vec<u32>| -> Result<Buffer<u32>> {
            let mut b = Buffer::from_vec(v, BufferUsage::Storage);
            b.ensure_device(device)?;
            b.upload(queue)?;
            Ok(b)
        };
        Ok(Self {
            kernel: ActuatorBankKernel::new(device),
            shape,
            ctrl: upload_real(vec![0.0; n])?,
            params: upload_real(p.params)?,
            info: upload_u32(p.info)?,
            state: upload_real(p.state)?,
            ring: upload_u32(p.ring)?,
        })
    }

    /// Bank running the actuators compiled into `model`.
    pub fn from_model(engine: &Engine, model: &Model) -> Result<Self> {
        Self::new(engine, model, model.actuators())
    }

    /// GPU twin of a host bank, starting from its activations and delay lines.
    pub fn from_host(engine: &Engine, model: &Model, bank: &GeneralActuatorBank) -> Result<Self> {
        Self::new(engine, model, &bank.actuators)
    }

    /// Make [`Self::step`] zero `control.joint_force` before adding the actuator forces.
    pub fn overwriting(mut self, on: bool) -> Self {
        self.shape.overwrite = on;
        self
    }

    /// Number of actuators.
    pub fn actuator_count(&self) -> usize {
        self.shape.actuator_count as usize
    }

    /// Upload the controls, one per actuator.
    pub fn set_ctrl(&mut self, engine: &Engine, ctrl: &[Real]) -> Result<()> {
        if ctrl.len() != self.actuator_count() {
            return Err(Error::Solver(format!(
                "gpu actuator bank: {} controls for {} actuators",
                ctrl.len(),
                self.actuator_count()
            )));
        }
        let (device, queue) = device_of(engine)?;
        if self.ctrl.host().is_err() {
            self.ctrl.download(device, queue)?;
        }
        self.ctrl.host_mut()?[..ctrl.len()].copy_from_slice(ctrl);
        self.ctrl.upload(queue)
    }

    /// Device control buffer, for controllers that write it on the GPU.
    pub fn ctrl_mut(&mut self) -> &mut Buffer<Real> {
        &mut self.ctrl
    }

    /// Evaluate every actuator over `dt` and add its force into `control.joint_force`.
    pub fn step(
        &mut self,
        engine: &Engine,
        state: &State,
        control: &mut Control,
        dt: Real,
    ) -> Result<()> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(Error::Solver(
                "gpu actuator bank: dt must be positive".into(),
            ));
        }
        let (device, queue) = device_of(engine)?;
        self.kernel.dispatch(
            device,
            queue,
            state,
            control,
            ActuatorBankBuffers {
                ctrl: &self.ctrl,
                params: &self.params,
                info: &self.info,
                state: &mut self.state,
                ring: &mut self.ring,
            },
            self.shape,
            dt as f32,
        )
    }

    /// Activations and forces after the last step, read back from the GPU.
    pub fn read(&mut self, engine: &Engine) -> Result<(Vec<Real>, Vec<Real>)> {
        let (device, queue) = device_of(engine)?;
        if self.state.host().is_err() {
            self.state.download(device, queue)?;
        }
        let n = self.actuator_count();
        let host = self.state.host()?;
        Ok((host[..n].to_vec(), host[n..2 * n].to_vec()))
    }
}
