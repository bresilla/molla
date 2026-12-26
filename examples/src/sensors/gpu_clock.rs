//! GPU time between two marks on an engine's queue, from the device's own timestamps.

use crate::harness::Result;
use molla_compute::Engine;
use std::time::Duration;

pub struct GpuClock {
    queries: gpu_api::QuerySet,
    resolve: gpu_api::Buffer,
    staging: gpu_api::Buffer,
}

/// Engine that can time its own work, or a plain one where the adapter has no timestamps.
pub fn timed_engine() -> Result<(Engine, Option<GpuClock>)> {
    match Engine::new_gpu_with_features(gpu_api::Features::TIMESTAMP_QUERY) {
        Ok(engine) => {
            let clock = GpuClock::new(&engine)?;
            Ok((engine, Some(clock)))
        }
        Err(_) => Ok((Engine::new_gpu()?, None)),
    }
}

impl GpuClock {
    fn new(engine: &Engine) -> Result<Self> {
        let device = engine.device().ok_or("gpu clock: no device")?;
        let buffer = |usage| {
            device.create_buffer(&gpu_api::BufferDescriptor {
                label: Some("gpu clock"),
                size: 16,
                usage,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            queries: device.create_query_set(&gpu_api::QuerySetDescriptor {
                label: Some("gpu clock"),
                ty: gpu_api::QueryType::Timestamp,
                count: 2,
            }),
            resolve: buffer(gpu_api::BufferUsages::QUERY_RESOLVE | gpu_api::BufferUsages::COPY_SRC),
            staging: buffer(gpu_api::BufferUsages::COPY_DST | gpu_api::BufferUsages::MAP_READ),
        })
    }

    pub fn start(&self, engine: &Engine) -> Result<()> {
        self.mark(engine, 0)
    }

    /// Mark the end and return the seconds since [`Self::start`]; waits for the queue.
    pub fn stop(&self, engine: &Engine) -> Result<f64> {
        self.mark(engine, 1)?;
        let device = engine.device().ok_or("gpu clock: no device")?;
        let queue = engine.queue().ok_or("gpu clock: no queue")?;
        self.staging
            .slice(..)
            .map_async(gpu_api::MapMode::Read, |_| {});
        device.poll(gpu_api::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(30)),
        })?;
        let ticks = {
            let bytes = self.staging.slice(..).get_mapped_range()?;
            let tick =
                |i: usize| -> Result<u64> { Ok(u64::from_le_bytes(bytes[i..i + 8].try_into()?)) };
            tick(8)?
                .checked_sub(tick(0)?)
                .ok_or("gpu clock: time ran backwards")?
        };
        self.staging.unmap();
        Ok(ticks as f64 * f64::from(queue.get_timestamp_period()) * 1e-9)
    }

    /// Empty pass that stamps query `index`; the second one also copies both stamps out.
    fn mark(&self, engine: &Engine, index: u32) -> Result<()> {
        let device = engine.device().ok_or("gpu clock: no device")?;
        let queue = engine.queue().ok_or("gpu clock: no queue")?;
        let mut encoder = device.create_command_encoder(&Default::default());
        drop(encoder.begin_compute_pass(&gpu_api::ComputePassDescriptor {
            label: Some("gpu clock"),
            timestamp_writes: Some(gpu_api::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: (index == 0).then_some(0),
                end_of_pass_write_index: (index == 1).then_some(1),
            }),
        }));
        if index == 1 {
            encoder.resolve_query_set(&self.queries, 0..2, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.staging, 0, 16);
        }
        queue.submit(Some(encoder.finish()));
        Ok(())
    }
}
