//! Rigid proxies solved inside the GPU strand step, as [`super::super::step_coupled`] does on the CPU.

use super::{GpuStrands, buffer, finite, invalid, m4, v4, vec3};
use crate::strands::rigid::{checked_pins, sphere_count};
use crate::strands::{
    BodyFeedback, CoupledReport, PinLoad, ProxyShape, RigidCoupling, StepConfig, StepReport,
    StrandModel,
};
use molla_compute::Engine;
use molla_core::{Error, Result};
use molla_geometry::{
    cell_contact::{edges, face_normal},
    convex_cut::ConvexCell,
};
use molla_kernels::strands::{
    RIGID_CONTACT_BYTES, RigidBodyRecord, RigidColliderRecord, RigidParams, RigidPinRecord,
    StrandProgram, StrandRigidDispatch, StrandRigidProgram,
};
use molla_math::{Mat3, Quat};
use std::sync::Arc;

/// Contact slots kept by default when the exact bound is larger.
pub(super) const DEFAULT_RIGID_CONTACTS: usize = 1 << 16;
const STATUS_RIGID: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    bodies: usize,
    colliders: usize,
    pins: usize,
    pairs: usize,
    geometry: usize,
    capacity: usize,
}

pub(super) struct RigidGpu {
    dispatch: StrandRigidDispatch,
    buffers: Vec<wgpu::Buffer>,
    staging: wgpu::Buffer,
    shape: Shape,
    stride: u32,
}

struct Records {
    bodies: Vec<RigidBodyRecord>,
    colliders: Vec<RigidColliderRecord>,
    geometry: Vec<u32>,
    pins: Vec<RigidPinRecord>,
    pairs: usize,
    bound: usize,
}

/// Faces as `(count, normal bits, vertices)` and edges as vertex pairs, appended to
/// `words`; returns the face offset, face count, edge offset and edge count.
fn push_topology(words: &mut Vec<u32>, cell: &ConvexCell) -> Result<[u32; 4]> {
    let offset = |n: usize| u32::try_from(n).map_err(|_| invalid("rigid geometry overflow"));
    let faces = offset(words.len())?;
    for (index, face) in cell.faces().iter().enumerate() {
        let n = v4(face_normal(cell, index));
        finite(&n)?;
        words.extend([
            face.vertices.len() as u32,
            n[0].to_bits(),
            n[1].to_bits(),
            n[2].to_bits(),
        ]);
        words.extend(&face.vertices);
    }
    let list = edges(cell);
    let start = offset(words.len())?;
    for edge in &list {
        words.extend(edge);
    }
    Ok([faces, cell.faces().len() as u32, start, list.len() as u32])
}

fn clip_ready(cell: &ConvexCell) -> bool {
    cell.vertices().len() <= 64
        && cell.faces().len() <= 64
        && cell.faces().iter().all(|f| f.vertices.len() <= 32)
}

fn quat(q: Quat) -> [f32; 4] {
    q.to_array().map(|v| v as f32)
}

/// Per-fiber face and edge table followed by each fiber's faces and edges, and whether
/// every fiber cell fits the clipping limits.
fn fiber_topology(model: &StrandModel) -> Result<(Vec<u32>, bool)> {
    let n = model.fibers().len();
    let mut words = vec![0u32; 4 * n];
    let mut ready = true;
    for (i, fiber) in model.fibers().iter().enumerate() {
        ready &= clip_ready(&fiber.shape);
        let table = push_topology(&mut words, &fiber.shape)?;
        words[4 * i..4 * i + 4].copy_from_slice(&table);
    }
    Ok((words, ready))
}

impl Records {
    fn new(
        model: &StrandModel,
        topology: &(Vec<u32>, bool),
        coupling: &RigidCoupling,
        pin_fibers: &[usize],
    ) -> Result<Self> {
        let n = model.fibers().len();
        let polytopes = coupling.bodies.iter().any(|b| {
            b.colliders
                .iter()
                .any(|c| matches!(c.shape, ProxyShape::Polytope(_)))
        });
        if polytopes && !topology.1 {
            return Err(invalid(
                "GPU rigid contact cell exceeds 64 vertices/faces or 32 vertices per face",
            ));
        }
        let mut geometry = topology.0.clone();
        let vertex_sum: usize = model
            .fibers()
            .iter()
            .map(|f| f.shape.vertices().len())
            .sum();
        let mut bodies = Vec::with_capacity(coupling.bodies.len());
        let mut colliders = Vec::new();
        let mut points_per_fiber = 0usize;
        let mut half_spaces = 0usize;
        for (index, body) in coupling.bodies.iter().enumerate() {
            let mut center = v4(body.center());
            center[3] = body.inverse_mass as f32;
            let rotation = quat(body.pose.rotation);
            let record = RigidBodyRecord {
                center,
                rotation,
                velocity: v4(body.linear_velocity),
                omega: v4(body.angular_velocity),
                inverse: m4(body.inverse_inertia),
                local_com: v4(body.local_com),
                start_center: center,
                start_rotation: rotation,
                ..Default::default()
            };
            finite(bytemuck::cast_slice(std::slice::from_ref(&record)))?;
            bodies.push(record);
            for collider in &body.colliders {
                let mut position = v4(collider.local.position);
                position[3] = collider.friction as f32;
                let mut record = RigidColliderRecord {
                    position,
                    rotation: quat(collider.local.rotation),
                    info: [0, index as u32, 0, 0],
                    ..Default::default()
                };
                match &collider.shape {
                    ProxyShape::Ball { radius } => {
                        record.shape = [*radius as f32, 0.0, 0.0, 0.0];
                        points_per_fiber += 1;
                    }
                    ProxyShape::Capsule {
                        half_height,
                        radius,
                    } => {
                        let spheres = sphere_count(*half_height, *radius);
                        record.info[0] = 1;
                        record.shape = [*half_height as f32, *radius as f32, spheres as f32, 0.0];
                        points_per_fiber += spheres;
                    }
                    ProxyShape::Polytope(cell) => {
                        if !clip_ready(cell) {
                            return Err(invalid(
                                "GPU rigid collider exceeds 64 vertices/faces or 32 vertices per face",
                            ));
                        }
                        record.info[0] = 2;
                        record.info[2] = u32::try_from(geometry.len())
                            .map_err(|_| invalid("rigid geometry overflow"))?;
                        record.info[3] = cell.vertices().len() as u32;
                        for &vertex in cell.vertices() {
                            let v = v4(vertex);
                            finite(&v)?;
                            geometry.extend(v[..3].iter().map(|x| x.to_bits()));
                        }
                        record.topology = push_topology(&mut geometry, cell)?;
                        points_per_fiber += 4;
                    }
                    ProxyShape::HalfSpace { normal } => {
                        record.info[0] = 3;
                        record.shape = v4(*normal);
                        half_spaces += 1;
                    }
                }
                finite(&record.position)?;
                finite(&record.shape)?;
                colliders.push(record);
            }
        }
        let mut pins = Vec::with_capacity(coupling.pins.len());
        for (pin, &fiber) in coupling.pins.iter().zip(pin_fibers) {
            let mut fiber_anchor = v4(pin.fiber_anchor);
            fiber_anchor[3] = pin.translation_compliance as f32;
            let rotation_compliance = pin.rotation_compliance.unwrap_or(molla_math::Vec3::ONE);
            let record = RigidPinRecord {
                info: [
                    fiber as u32,
                    pin.body as u32,
                    if pin.rotation_compliance.is_some() {
                        6
                    } else {
                        3
                    },
                    0,
                ],
                fiber_anchor,
                body_anchor: v4(pin.body_anchor),
                rest_rotation: quat(pin.rest_rotation),
                rotation_compliance: v4(rotation_compliance),
                ..Default::default()
            };
            for values in [
                record.fiber_anchor,
                record.body_anchor,
                record.rest_rotation,
                record.rotation_compliance,
            ] {
                finite(&values)?;
            }
            if !fiber_anchor[3].is_normal()
                || record.rotation_compliance[..3]
                    .iter()
                    .any(|c| !c.is_normal())
            {
                return Err(invalid("GPU pin compliance underflow"));
            }
            pins.push(record);
        }
        let pairs = n
            .checked_mul(colliders.len())
            .filter(|&p| p < u32::MAX as usize)
            .ok_or_else(|| invalid("GPU rigid pair count overflow"))?;
        let bound = n
            .saturating_mul(points_per_fiber)
            .saturating_add(vertex_sum.saturating_mul(half_spaces));
        Ok(Self {
            bodies,
            colliders,
            geometry,
            pins,
            pairs,
            bound,
        })
    }
}

/// Storage buffer of `count` records of `T`, holding at least one.
fn storage<T>(device: &wgpu::Device, label: &str, count: usize) -> Result<wgpu::Buffer> {
    buffer(
        device,
        label,
        &[],
        count.max(1) as u64 * std::mem::size_of::<T>() as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    )
}

impl RigidGpu {
    fn new(engine: &Engine, base: &Arc<StrandProgram>, shape: Shape) -> Result<Self> {
        let program = engine.cached_gpu_program("strands-rigid-v1", |device, cache| {
            StrandRigidProgram::new(device, base, cache)
        })?;
        engine.checked_gpu_setup(|device| {
            let limit = device.limits().max_compute_workgroups_per_dimension;
            let groups = (shape.pairs as u32).div_ceil(64).min(limit);
            let body_bytes = shape.bodies as u64 * std::mem::size_of::<RigidBodyRecord>() as u64;
            let pin_bytes = shape.pins as u64 * std::mem::size_of::<RigidPinRecord>() as u64;
            let buffers = vec![
                storage::<RigidBodyRecord>(device, "strand rigid bodies", shape.bodies)?,
                storage::<RigidColliderRecord>(device, "strand rigid colliders", shape.colliders)?,
                storage::<u32>(device, "strand rigid geometry", shape.geometry)?,
                storage::<RigidPinRecord>(device, "strand rigid pins", shape.pins)?,
                storage::<[u8; RIGID_CONTACT_BYTES as usize]>(
                    device,
                    "strand rigid contacts",
                    shape.capacity,
                )?,
                storage::<u32>(device, "strand rigid offsets", shape.pairs + 1)?,
                buffer(
                    device,
                    "strand rigid params",
                    &[],
                    std::mem::size_of::<RigidParams>() as u64,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                )?,
            ];
            let dispatch = StrandRigidDispatch::new(
                device,
                program,
                std::array::from_fn(|i| &buffers[i]),
                shape.bodies as u32,
                shape.pins as u32,
                groups,
            )?;
            let staging = buffer(
                device,
                "strand rigid readback",
                &[],
                body_bytes + pin_bytes + 8,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            )?;
            Ok(Self {
                dispatch,
                buffers,
                staging,
                shape,
                stride: groups * 64,
            })
        })
    }
}

impl GpuStrands {
    /// Contact slots for fiber-collider contacts in [`GpuStrands::step_coupled`]; a step that
    /// finds more faults and keeps the previous state.
    pub fn set_rigid_contact_capacity(&mut self, contacts: usize) -> Result<()> {
        if contacts == 0 || contacts as u64 * RIGID_CONTACT_BYTES > u32::MAX as u64 {
            return Err(invalid("invalid rigid contact capacity"));
        }
        self.rigid_capacity = contacts;
        Ok(())
    }

    /// Strand step with rigid proxies, as [`crate::strands::step_coupled`]: pins and
    /// fiber-collider contacts move fibers and proxies on the GPU, then the proxies'
    /// end state, impulses and pin loads are read back. The report has no bond loads
    /// or broken bonds; take those from a snapshot. Errors leave the coupling unchanged.
    pub fn step_coupled(
        &mut self,
        engine: &Engine,
        config: StepConfig,
        coupling: &mut RigidCoupling,
    ) -> Result<CoupledReport> {
        self.check_engine(engine)?;
        let pin_fibers = checked_pins(&self.template, coupling)?;
        if self.rigid_topology.is_none() {
            self.rigid_topology = Some(fiber_topology(&self.template)?);
        }
        let records = Records::new(
            &self.template,
            self.rigid_topology.as_ref().unwrap(),
            coupling,
            &pin_fibers,
        )?;
        let shape = Shape {
            bodies: records.bodies.len(),
            colliders: records.colliders.len(),
            pins: records.pins.len(),
            pairs: records.pairs,
            geometry: records.geometry.len(),
            capacity: records.bound.clamp(1, self.rigid_capacity),
        };
        if self.rigid.as_ref().is_none_or(|r| r.shape != shape) {
            self.rigid = Some(RigidGpu::new(engine, self.dispatch.program(), shape)?);
        }
        let rigid = self.rigid.as_ref().unwrap();
        let queue = engine.queue().unwrap();
        let params = RigidParams {
            counts: [
                shape.bodies as u32,
                shape.colliders as u32,
                shape.pins as u32,
                shape.capacity as u32,
            ],
            pairs: [shape.pairs as u32, rigid.stride, 0, 0],
            margin: [coupling.contact_margin as f32, 0.0, 0.0, 0.0],
        };
        finite(&params.margin)?;
        let write = |index: usize, bytes: &[u8]| {
            if !bytes.is_empty() {
                molla_core::gpu_write_buffer!(queue, &rigid.buffers[index], 0, bytes);
            }
        };
        write(0, bytemuck::cast_slice(&records.bodies));
        write(1, bytemuck::cast_slice(&records.colliders));
        write(2, bytemuck::cast_slice(&records.geometry));
        write(3, bytemuck::cast_slice(&records.pins));
        write(6, bytemuck::bytes_of(&params));
        let mut encoder = self.encode_step(engine, config, Some(&rigid.dispatch))?;
        let body_bytes = (shape.bodies * std::mem::size_of::<RigidBodyRecord>()) as u64;
        let pin_bytes = (shape.pins * std::mem::size_of::<RigidPinRecord>()) as u64;
        if body_bytes > 0 {
            encoder.copy_buffer_to_buffer(&rigid.buffers[0], 0, &rigid.staging, 0, body_bytes);
        }
        if pin_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &rigid.buffers[3],
                0,
                &rigid.staging,
                body_bytes,
                pin_bytes,
            );
        }
        let tail = body_bytes + pin_bytes;
        encoder.copy_buffer_to_buffer(
            &rigid.buffers[5],
            shape.pairs as u64 * 4,
            &rigid.staging,
            tail,
            4,
        );
        encoder.copy_buffer_to_buffer(&self.buffers[8], 0, &rigid.staging, tail + 4, 4);
        self.published_revision = None;
        queue.submit([encoder.finish()]);
        let slice = rigid.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.owner
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("strand rigid readback poll: {e}")))?;
        rx.recv()
            .map_err(|e| Error::Gpu(e.to_string()))?
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let decoded = {
            let bytes = molla_core::gpu_readback!(slice);
            let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let (total, status) = (word(tail as usize), word(tail as usize + 4));
            if status != 0 {
                Err(invalid(&format!(
                    "GPU strand fault bits {status:#x} in the rigid step{}; previous state retained",
                    if status & STATUS_RIGID != 0 && total as usize > shape.capacity {
                        format!(", {total} contacts for {} slots", shape.capacity)
                    } else {
                        String::new()
                    }
                )))
            } else {
                let bodies: Vec<RigidBodyRecord> =
                    bytemuck::pod_collect_to_vec(&bytes[..body_bytes as usize]);
                let pins: Vec<RigidPinRecord> =
                    bytemuck::pod_collect_to_vec(&bytes[body_bytes as usize..tail as usize]);
                Ok((bodies, pins, total as usize))
            }
        };
        rigid.staging.unmap();
        engine.check_device()?;
        let (bodies, pins, contacts) = decoded?;
        let mut next = coupling.bodies.clone();
        let mut feedback = Vec::with_capacity(bodies.len());
        for (proxy, record) in next.iter_mut().zip(&bodies) {
            finite(bytemuck::cast_slice(std::slice::from_ref(record)))?;
            feedback.push(BodyFeedback {
                linear_impulse: vec3(record.linear_impulse),
                angular_impulse: vec3(record.angular_impulse),
            });
            if proxy.inverse_mass == 0.0 && proxy.inverse_inertia == Mat3::ZERO {
                continue;
            }
            let q = Quat::from_array(record.rotation.map(f64::from));
            if (q.length_squared() - 1.0).abs() > 1e-3 {
                return Err(invalid("invalid GPU proxy orientation"));
            }
            proxy.pose.rotation = q.normalize();
            proxy.pose.position = vec3(record.center) - proxy.pose.rotation * proxy.local_com;
            proxy.linear_velocity = vec3(record.velocity);
            proxy.angular_velocity = vec3(record.omega);
        }
        let pins = pins
            .iter()
            .map(|p| {
                finite(&p.force)?;
                finite(&p.torque)?;
                Ok(PinLoad {
                    force: vec3(p.force),
                    torque: vec3(p.torque),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        coupling.bodies = next;
        Ok(CoupledReport {
            step: StepReport::default(),
            bodies: feedback,
            pins,
            contacts,
        })
    }
}
