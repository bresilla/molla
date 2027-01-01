//! Public contact sensor — orchestrates a [`ContactAggregateKernel`]
//! dispatch and returns one [`BodyContactReading`] per body.
//!
//! GPU-first: the per-body aggregation runs in
//! `shaders/contact_aggregate.wgsl` (one thread per body, walks the
//! contact CSR). This module owns the four output GPU buffers
//! and optionally collects a host-side `Vec<BodyContactReading>`.
//!
//! # What it measures
//!
//! For each body, the sensor reports
//! - `count` — number of contacts the body participates in.
//! - `max_depth` — largest penetration depth across the body's
//!   contacts.
//! - `normal_sum` — unweighted signed normals, negative on the a-side
//!   and positive on the b-side of each contact.
//! - `centroid` — mean contact point in world frame.
//! - `force` — net contact force on the body (world), from forces given with
//!   [`ContactSensor::set_forces`]; zero without them.
//! - `normal_force` — summed pressing normal force (MuJoCo touch without a zone).
//!
//! [`crate::summarize_contacts`] is the CPU twin of this sensor.

use crate::contact_summary::BodyContactReading;
use crate::device_results::{
    EncodedSensorFrame, SensorChannelSpec, SensorCommandBatch, SensorFramePool,
    SensorFramePoolConfig,
};
use crate::dispatch::{BindingsCache, SensorDispatchStats};
use crate::readback::{DeviceBuffer, ReadbackConfig, ReadbackRing, ReadbackStamp, ReadbackStats};
use crate::{SensorArrayLimits, SensorArrayStorage};
use molla_compute::Engine;
use molla_core::{Error, Result};
use molla_kernels::{ContactAggregateBindings, ContactAggregateKernel};
use molla_math::{Real, Vec3};
use molla_sim::{Contacts, Model};
use molla_storage::BufferUsage;

/// Per-body device outputs; submit consumers before the next dispatch.
pub struct ContactDeviceReadings<'a> {
    pub count: &'a DeviceBuffer<u32>,
    pub max_depth: &'a DeviceBuffer<Real>,
    pub normal_sum: &'a DeviceBuffer<Vec3>,
    pub centroid: &'a DeviceBuffer<Vec3>,
    pub force: &'a DeviceBuffer<Vec3>,
    pub normal_force: &'a DeviceBuffer<Real>,
}

/// Fixed-size GPU contact sensor; recreate after body remapping or count changes.
pub struct ContactSensor {
    kernel: ContactAggregateKernel,
    bindings: BindingsCache<ContactAggregateBindings>,
    leased_bindings: BindingsCache<ContactAggregateBindings>,
    dispatch_stats: SensorDispatchStats,
    body_count: u32,
    storage_usage: SensorArrayStorage,
    out_count: DeviceBuffer<u32>,
    out_max_depth: DeviceBuffer<Real>,
    out_normal_sum: DeviceBuffer<Vec3>,
    out_centroid: DeviceBuffer<Vec3>,
    out_force: DeviceBuffer<Vec3>,
    out_normal_force: DeviceBuffer<Real>,
    forces: DeviceBuffer<Vec3>,
    force_count: Option<usize>,
    readback: Option<ReadbackRing>,
}

/// Bytes read back per body: count, depth, normal sum, centroid, force, normal force.
const READBACK_BYTES_PER_BODY: u64 = 4 + 4 + 16 + 16 + 16 + 4;

impl ContactSensor {
    pub fn new(engine: &Engine, model: &Model) -> Result<Self> {
        Self::new_with_limits(engine, model, SensorArrayLimits::default())
    }

    /// Construct with a combined retained host/device array budget.
    pub fn new_with_limits(
        engine: &Engine,
        model: &Model,
        limits: SensorArrayLimits,
    ) -> Result<Self> {
        engine.check_device()?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("contact sensor: engine has no GPU device".into()))?
            .clone();
        let n = model.body_count;
        let body_count = u32::try_from(n)
            .map_err(|_| Error::Solver("contact sensor: too many bodies".into()))?;
        let storage_usage = SensorArrayStorage::for_contact(n)?;
        limits.check(storage_usage, body_count, 0, &device.limits())?;
        let usage = BufferUsage::StorageReadWrite;
        let out_count =
            DeviceBuffer::from_host(engine, crate::host_arrays::filled(n, 0u32)?, usage)?;
        let out_max_depth =
            DeviceBuffer::from_host(engine, crate::host_arrays::filled(n, 0.0)?, usage)?;
        let out_normal_sum =
            DeviceBuffer::from_host(engine, crate::host_arrays::filled(n, Vec3::ZERO)?, usage)?;
        let out_centroid =
            DeviceBuffer::from_host(engine, crate::host_arrays::filled(n, Vec3::ZERO)?, usage)?;
        let out_force =
            DeviceBuffer::from_host(engine, crate::host_arrays::filled(n, Vec3::ZERO)?, usage)?;
        let out_normal_force =
            DeviceBuffer::from_host(engine, crate::host_arrays::filled(n, 0.0)?, usage)?;
        let forces = DeviceBuffer::from_host(engine, vec![Vec3::ZERO], BufferUsage::Storage)?;

        Ok(Self {
            kernel: ContactAggregateKernel::new(&device),
            bindings: BindingsCache::new(),
            leased_bindings: BindingsCache::with_capacity(128),
            dispatch_stats: SensorDispatchStats::default(),
            body_count,
            storage_usage,
            out_count,
            out_max_depth,
            out_normal_sum,
            out_centroid,
            out_force,
            out_normal_force,
            forces,
            force_count: None,
            readback: None,
        })
    }

    /// Per-contact forces on each contact's side b (world, N), indexed like the
    /// contacts of the next update; their count must equal the contact count.
    pub fn set_forces(&mut self, engine: &Engine, forces: &[Vec3]) -> Result<()> {
        if forces.iter().any(|f| !f.is_finite()) {
            return Err(Error::Solver(
                "contact sensor: non-finite contact force".into(),
            ));
        }
        if forces.len() > self.forces.len() {
            self.forces = DeviceBuffer::from_host(engine, forces.to_vec(), BufferUsage::Storage)?;
        } else {
            self.forces.host_mut()?[..forces.len()].copy_from_slice(forces);
            self.forces.upload()?;
        }
        self.force_count = Some(forces.len());
        Ok(())
    }

    /// Stop aggregating forces; force outputs read zero.
    pub fn clear_forces(&mut self) {
        self.force_count = None;
    }

    fn check_forces(&self, contacts: &Contacts) -> Result<bool> {
        match self.force_count {
            None => Ok(false),
            Some(n) if n == contacts.count as usize => Ok(true),
            Some(_) => Err(Error::Solver(
                "contact sensor: force count differs from contact count".into(),
            )),
        }
    }

    /// Number of bodies covered by the sensor (= `model.body_count`
    /// at construction time).
    pub fn body_count(&self) -> u32 {
        self.body_count
    }

    /// Combined retained host/device array payload, excluding collection and output pools.
    pub fn storage_usage(&self) -> SensorArrayStorage {
        self.storage_usage
    }

    /// Run the kernel against the current `contacts` and return one
    /// reading per body (length = `body_count`).
    pub fn update(
        &mut self,
        engine: &Engine,
        contacts: &Contacts,
    ) -> Result<Vec<BodyContactReading>> {
        self.dispatch(engine, contacts)?;
        let n = self.body_count as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        if self.readback.is_none() {
            let bytes = (n as u64 * READBACK_BYTES_PER_BODY).next_multiple_of(8);
            self.readback = Some(ReadbackRing::new(
                engine,
                ReadbackConfig {
                    slots: 1,
                    bytes_per_slot: bytes,
                    max_total_bytes: bytes,
                },
            )?);
        }
        let ring = self.readback.as_mut().expect("initialized readback");
        let sources = [
            self.out_count.readback_source(0..n)?,
            self.out_max_depth.readback_source(0..n)?,
            self.out_normal_sum.readback_source(0..n)?,
            self.out_centroid.readback_source(0..n)?,
            self.out_force.readback_source(0..n)?,
            self.out_normal_force.readback_source(0..n)?,
        ];
        let ticket = ring
            .try_enqueue(&sources, ReadbackStamp::default())?
            .ok_or_else(|| Error::Storage("contact sensor: readback slot busy".into()))?;
        let frame = match ring.wait(&ticket, std::time::Duration::from_secs(30)) {
            Ok(frame) => frame,
            Err(error) => {
                ring.reset();
                return Err(error);
            }
        };
        Ok(frame
            .channel_iter::<u32>(0)?
            .zip(frame.channel_iter::<Real>(1)?)
            .zip(frame.channel_iter::<Vec3>(2)?)
            .zip(frame.channel_iter::<Vec3>(3)?)
            .zip(frame.channel_iter::<Vec3>(4)?)
            .zip(frame.channel_iter::<Real>(5)?)
            .map(
                |(((((count, max_depth), normal_sum), centroid), force), normal_force)| {
                    BodyContactReading {
                        count,
                        max_depth,
                        normal_sum,
                        centroid,
                        force,
                        normal_force,
                    }
                },
            )
            .collect())
    }

    fn mark_outputs_dirty(&mut self) {
        self.out_count.mark_device_dirty();
        self.out_max_depth.mark_device_dirty();
        self.out_normal_sum.mark_device_dirty();
        self.out_centroid.mark_device_dirty();
        self.out_force.mark_device_dirty();
        self.out_normal_force.mark_device_dirty();
    }

    /// Submit aggregation without readback. Contacts and their CSR must be current
    /// on this engine; recreate the sensor after changing body indexing/count.
    pub fn dispatch(
        &mut self,
        engine: &Engine,
        contacts: &Contacts,
    ) -> Result<ContactDeviceReadings<'_>> {
        engine.check_device()?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("contact sensor: engine has no GPU device".into()))?
            .clone();
        if !std::sync::Arc::ptr_eq(&device, &self.out_count.device) {
            return Err(Error::Gpu(
                "contact sensor belongs to a different engine".into(),
            ));
        }
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("contact sensor: engine has no GPU queue".into()))?
            .clone();
        let has_forces = self.check_forces(contacts)?;

        if self.body_count == 0 {
            if contacts.count != 0 {
                return Err(Error::Solver(
                    "contact sensor: contacts without bodies".into(),
                ));
            }
        } else if contacts.count == 0 {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("molla::contact sensor clear"),
            });
            for buffer in [
                self.out_count.device_buffer()?,
                self.out_max_depth.device_buffer()?,
                self.out_normal_sum.device_buffer()?,
                self.out_centroid.device_buffer()?,
                self.out_force.device_buffer()?,
                self.out_normal_force.device_buffer()?,
            ] {
                encoder.clear_buffer(buffer, 0, None);
            }
            queue.submit([encoder.finish()]);
            self.dispatch_stats.submissions += 1;
            self.dispatch_stats.output_clears += 1;
            self.mark_outputs_dirty();
        } else {
            let count = contacts.count as usize;
            if count > contacts.capacity
                || count > contacts.a_index.len()
                || count > contacts.b_index.len()
                || count > contacts.normal.len()
                || count > contacts.depth.len()
                || count > contacts.point.len()
                || contacts.body_contact_offsets.len() != self.body_count as usize + 1
                || contacts.body_contact_indices.is_empty()
            {
                return Err(Error::Solver(
                    "contact sensor: inconsistent contact arrays/CSR".into(),
                ));
            }
            let buffers = [
                contacts.a_index.device_buffer_current()?,
                contacts.b_index.device_buffer_current()?,
                contacts.normal.device_buffer_current()?,
                contacts.depth.device_buffer_current()?,
                contacts.point.device_buffer_current()?,
                contacts.body_contact_offsets.device_buffer_current()?,
                contacts.body_contact_indices.device_buffer_current()?,
                self.forces.device_buffer()?,
                self.out_count.device_buffer()?,
                self.out_max_depth.device_buffer()?,
                self.out_normal_sum.device_buffer()?,
                self.out_centroid.device_buffer()?,
                self.out_force.device_buffer()?,
                self.out_normal_force.device_buffer()?,
            ];
            let (bindings, prepared) = self.bindings.get_or_prepare(
                |binding| binding.matches(buffers),
                || self.kernel.prepare(&device, buffers),
            );
            self.dispatch_stats.binding_preparations += u64::from(prepared);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("molla::contact sensor aggregate"),
            });
            self.kernel.encode_prepared(
                &queue,
                &mut encoder,
                bindings,
                self.body_count,
                has_forces,
            );
            queue.submit([encoder.finish()]);
            self.dispatch_stats.submissions += 1;
            self.dispatch_stats.kernel_dispatches += 1;
            self.mark_outputs_dirty();
        }
        Ok(ContactDeviceReadings {
            count: &self.out_count,
            max_depth: &self.out_max_depth,
            normal_sum: &self.out_normal_sum,
            centroid: &self.out_centroid,
            force: &self.out_force,
            normal_force: &self.out_normal_force,
        })
    }

    fn output_specs(&self) -> [SensorChannelSpec; 6] {
        let count = self.body_count as usize;
        [
            SensorChannelSpec::of::<u32>(count),
            SensorChannelSpec::of::<Real>(count),
            SensorChannelSpec::of::<Vec3>(count),
            SensorChannelSpec::of::<Vec3>(count),
            SensorChannelSpec::of::<Vec3>(count),
            SensorChannelSpec::of::<Real>(count),
        ]
    }

    /// Fixed-capacity channels: count, maximum depth, signed normals, centroid,
    /// net force, pressing normal force.
    pub fn output_pool(
        &self,
        engine: &Engine,
        config: SensorFramePoolConfig,
    ) -> Result<SensorFramePool> {
        engine.check_device()?;
        if !std::sync::Arc::ptr_eq(
            engine.device().expect("checked engine"),
            &self.out_count.device,
        ) {
            return Err(Error::Gpu("contact sensor: foreign engine".into()));
        }
        SensorFramePool::new(engine, config, &self.output_specs())
    }

    /// Encode aggregation into leased slots. Empty contacts clear all active bodies.
    /// Contacts must be allocated/uploaded with the engine's canonical device Arc.
    /// `None` reports backpressure without encoding; input/producer borrows last until submit/drop.
    ///
    /// ```compile_fail
    /// use molla_sensors::{ContactSensor, SensorCommandBatch, SensorFramePool};
    /// use molla_compute::Engine;
    /// use molla_sim::Contacts;
    /// fn change_contacts(sensor: &mut ContactSensor, engine: &Engine, contacts: &mut Contacts, pool: &mut SensorFramePool) {
    ///     let mut batch = SensorCommandBatch::new(engine).unwrap();
    ///     sensor.encode(&mut batch, engine, contacts, pool, Default::default()).unwrap();
    ///     contacts.clear();
    ///     batch.submit().unwrap();
    /// }
    /// ```
    pub fn encode<'a>(
        &'a mut self,
        batch: &mut SensorCommandBatch<'a>,
        engine: &Engine,
        contacts: &'a Contacts,
        pool: &mut SensorFramePool,
        stamp: ReadbackStamp,
    ) -> Result<Option<EncodedSensorFrame>> {
        batch.check_engine(engine)?;
        let device = engine.device().expect("checked engine");
        if !std::sync::Arc::ptr_eq(device, &self.out_count.device) {
            return Err(Error::Gpu("contact sensor: foreign engine".into()));
        }
        let has_forces = self.check_forces(contacts)?;
        let count = contacts.count as usize;
        let inputs = if count == 0 {
            None
        } else {
            if self.body_count == 0
                || count > contacts.capacity
                || count > contacts.a_index.len()
                || count > contacts.b_index.len()
                || count > contacts.normal.len()
                || count > contacts.depth.len()
                || count > contacts.point.len()
                || contacts.body_contact_offsets.len() != self.body_count as usize + 1
                || contacts.body_contact_indices.is_empty()
            {
                return Err(Error::Solver(
                    "contact sensor: inconsistent contact arrays/CSR".into(),
                ));
            }
            Some([
                contacts.a_index.device_buffer_for(device)?,
                contacts.b_index.device_buffer_for(device)?,
                contacts.normal.device_buffer_for(device)?,
                contacts.depth.device_buffer_for(device)?,
                contacts.point.device_buffer_for(device)?,
                contacts.body_contact_offsets.device_buffer_for(device)?,
                contacts.body_contact_indices.device_buffer_for(device)?,
                self.forces.device_buffer()?,
            ])
        };
        let specs = self.output_specs();
        let ranges = std::array::from_fn::<_, 6, _>(|_| 0..self.body_count as usize);
        batch.encode_output(
            pool,
            &specs,
            &ranges,
            stamp,
            |device, queue, encoder, outputs| {
                let Some(inputs) = inputs else {
                    return Ok(0);
                };
                let buffers = [
                    inputs[0],
                    inputs[1],
                    inputs[2],
                    inputs[3],
                    inputs[4],
                    inputs[5],
                    inputs[6],
                    inputs[7],
                    &outputs[0],
                    &outputs[1],
                    &outputs[2],
                    &outputs[3],
                    &outputs[4],
                    &outputs[5],
                ];
                let (bindings, prepared) = self.leased_bindings.get_or_prepare(
                    |binding| binding.matches(buffers),
                    || self.kernel.prepare(device, buffers),
                );
                self.dispatch_stats.binding_preparations += u64::from(prepared);
                self.kernel
                    .encode_prepared(queue, encoder, bindings, self.body_count, has_forces);
                Ok(1)
            },
        )
    }

    /// Legacy submitted work plus preparations from both paths. Direct work is counted on its batch.
    pub fn dispatch_stats(&self) -> SensorDispatchStats {
        self.dispatch_stats
    }

    /// Collection counters; device-only dispatch leaves these zero.
    pub fn readback_stats(&self) -> ReadbackStats {
        self.readback
            .as_ref()
            .map(ReadbackRing::stats)
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensor_storage::tests::{assert_payload, buffer_bytes};

    #[test]
    #[ignore = "requires GPU"]
    fn contact_array_estimate_matches_allocated_payload_including_empty_model() {
        let engine = Engine::new_gpu().unwrap();
        for bodies in [0, 3] {
            let mut builder = molla_sim::ModelBuilder::new();
            for _ in 0..bodies {
                builder.add_body(Default::default());
            }
            let model = builder.build().unwrap();
            let sensor = ContactSensor::new(&engine, &model).unwrap();
            assert_payload(
                sensor.storage_usage(),
                &[
                    buffer_bytes(&sensor.out_count.buffer),
                    buffer_bytes(&sensor.out_max_depth.buffer),
                    buffer_bytes(&sensor.out_normal_sum.buffer),
                    buffer_bytes(&sensor.out_centroid.buffer),
                    buffer_bytes(&sensor.out_force.buffer),
                    buffer_bytes(&sensor.out_normal_force.buffer),
                ],
            );
        }
    }
}
