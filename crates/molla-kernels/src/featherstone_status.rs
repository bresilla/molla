//! Host watch over the sticky stop status of steps the kernel submits itself.

use molla_core::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const IDLE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const LOST: u8 = 3;

/// Copies the status word after a submitted step and folds finished copies into a fault.
pub(super) struct StatusWatch {
    staging: wgpu::Buffer,
    map: Arc<AtomicU8>,
    fault: u32,
    enabled: bool,
}

impl StatusWatch {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let staging = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("molla::featherstone status watch"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        Self {
            staging,
            map: Arc::new(AtomicU8::new(IDLE)),
            fault: 0,
            enabled: true,
        }
    }

    /// Stops watching a status buffer whose owner reads it.
    pub(super) fn disable(&mut self) {
        self.enabled = false;
    }

    /// Folds any finished copy into the fault and refuses while a fault is recorded.
    pub(super) fn check(&mut self, device: &wgpu::Device) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if self.map.load(Ordering::Acquire) == PENDING {
            device
                .poll(wgpu::PollType::Poll)
                .map_err(|e| Error::Gpu(format!("Featherstone status poll: {e}")))?;
        }
        self.harvest();
        if self.fault != 0 {
            return Err(Error::Solver(format!(
                "GPU Featherstone step failed with status {:#x}; the state is frozen until the status is reset",
                self.fault
            )));
        }
        Ok(())
    }

    fn harvest(&mut self) {
        match self.map.load(Ordering::Acquire) {
            READY => {
                let mapped = molla_core::gpu_readback!(self.staging.slice(..));
                self.fault |= bytemuck::pod_read_unaligned::<u32>(&mapped[..4]);
                drop(mapped);
                self.staging.unmap();
                self.map.store(IDLE, Ordering::Release);
            }
            LOST => self.map.store(IDLE, Ordering::Release),
            _ => {}
        }
    }

    /// Encodes a copy of the status word when none is in flight; returns whether it did.
    pub(super) fn encode(&self, encoder: &mut wgpu::CommandEncoder, status: &wgpu::Buffer) -> bool {
        let copy = self.enabled && self.map.load(Ordering::Acquire) == IDLE;
        if copy {
            encoder.copy_buffer_to_buffer(status, 0, &self.staging, 0, 4);
        }
        copy
    }

    /// Maps the copy carried by the submission just queued.
    pub(super) fn arm(&self) {
        self.map.store(PENDING, Ordering::Release);
        let map = Arc::clone(&self.map);
        self.staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                map.store(if result.is_ok() { READY } else { LOST }, Ordering::Release);
            });
    }

    /// Drops in-flight copies and the recorded fault, then clears the status word.
    pub(super) fn reset(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        status: &wgpu::Buffer,
    ) -> Result<()> {
        if self.map.load(Ordering::Acquire) == PENDING {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| Error::Gpu(format!("Featherstone status poll: {e}")))?;
        }
        self.harvest();
        self.fault = 0;
        queue.write_buffer(status, 0, &[0; 4]);
        Ok(())
    }
}
