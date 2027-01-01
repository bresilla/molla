//! Reading device buffers back to the host, with a time limit and a check
//! for a lost device.

use std::{
    hash::{BuildHasher, BuildHasherDefault, DefaultHasher},
    ops::RangeBounds,
    sync::{Arc, Mutex, Weak, mpsc},
    time::{Duration, Instant},
};

use molla_core::{Error, Result};

use crate::DeviceHealth;

/// Longest wait for the device before a readback gives up.
pub const READBACK_LIMIT: Duration = Duration::from_secs(120);

/// Loss signals of the devices that an [`Engine`](crate::Engine) holds.
static WATCHED: Mutex<Vec<(u64, Weak<DeviceHealth>)>> = Mutex::new(Vec::new());

fn key(device: &wgpu::Device) -> u64 {
    BuildHasherDefault::<DefaultHasher>::default().hash_one(device)
}

/// Lets readbacks on `device` see the losses recorded in `health`.
pub(crate) fn watch(device: &wgpu::Device, health: &Arc<DeviceHealth>) {
    let mut watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    watched.retain(|(_, health)| health.strong_count() > 0);
    watched.push((key(device), Arc::downgrade(health)));
}

/// Fails once a loss of `device` is known to one of its engines.
pub fn check_device(device: &wgpu::Device) -> Result<()> {
    let key = key(device);
    let watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    watched
        .iter()
        .filter(|(k, _)| *k == key)
        .filter_map(|(_, health)| health.upgrade())
        .try_for_each(|health| health.check())
}

/// Maps `range` of `staging` once all submitted work is done, hands its bytes
/// to `read` and unmaps it. `staging` needs the `MAP_READ` usage. Fails when
/// the device is lost or not done within [`READBACK_LIMIT`].
pub fn with_mapped<R>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    range: impl RangeBounds<u64>,
    read: impl FnOnce(&[u8]) -> R,
) -> Result<R> {
    with_mapped_within(device, staging, range, READBACK_LIMIT, read)
}

fn with_mapped_within<R>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    range: impl RangeBounds<u64>,
    limit: Duration,
    read: impl FnOnce(&[u8]) -> R,
) -> Result<R> {
    check_device(device)?;
    let slice = staging.slice(range);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let start = Instant::now();
    let waited = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(limit),
    });
    // The callback may still run on another thread that polls the device.
    let mapped = match waited {
        Ok(_) => receiver
            .recv_timeout(limit.saturating_sub(start.elapsed()))
            .map_err(|e| format!("no answer: {e}"))
            .and_then(|result| result.map_err(|e| e.to_string())),
        Err(e) => Err(e.to_string()),
    };
    if let Err(reason) = mapped {
        staging.unmap();
        check_device(device)?;
        return Err(Error::Gpu(format!(
            "readback failed after {:.1} s: {reason}",
            start.elapsed().as_secs_f64()
        )));
    }
    let view = molla_core::gpu_readback!(slice);
    let out = read(&view);
    drop(view);
    staging.unmap();
    Ok(out)
}

/// The values in `range` (bytes) of the mappable buffer `staging`, as in
/// [`with_mapped`].
pub fn read_mapped<T: bytemuck::Pod>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    range: impl RangeBounds<u64>,
) -> Result<Vec<T>> {
    with_mapped(device, staging, range, |bytes| {
        bytemuck::pod_collect_to_vec(bytes)
    })
}

/// The first `bytes` bytes of `source`, which needs the `COPY_SRC` usage,
/// copied through a staging buffer after all submitted work.
pub fn read_buffer<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
    bytes: u64,
) -> Result<Vec<T>> {
    if bytes == 0 {
        return Ok(Vec::new());
    }
    let staging = molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some("molla::compute readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes);
    queue.submit([encoder.finish()]);
    read_mapped(device, &staging, ..)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Engine;

    fn staging(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    #[test]
    #[ignore = "needs a real wgpu adapter"]
    fn values_come_back_and_staging_serves_again() {
        let engine = Engine::new_gpu().unwrap();
        let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
        let staging = staging(device, 16);
        for add in 0..3u32 {
            let values = [1 + add, 2, 3, 4];
            queue.write_buffer(&staging, 0, bytemuck::cast_slice(&values));
            assert_eq!(
                read_mapped::<u32>(device, &staging, ..).unwrap(),
                values.to_vec()
            );
            assert_eq!(
                read_mapped::<u32>(device, &staging, 8..12).unwrap(),
                vec![3]
            );
        }
    }

    #[test]
    #[ignore = "needs a real wgpu adapter"]
    fn a_wait_past_its_limit_fails_and_the_next_one_works() {
        let engine = Engine::new_gpu().unwrap();
        let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
        let size = 64 << 20;
        let to = staging(device, size);
        let busy = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for _ in 0..64 {
            encoder.clear_buffer(&busy, 0, None);
            encoder.copy_buffer_to_buffer(&busy, 0, &to, 0, size);
        }
        queue.submit([encoder.finish()]);
        let early = with_mapped_within(device, &to, .., Duration::ZERO, |_| ());
        let text = early.unwrap_err().to_string();
        assert!(text.contains("readback failed"), "{text}");
        let zeros = read_mapped::<u32>(device, &to, ..16).unwrap();
        assert_eq!(zeros, vec![0; 4]);
    }

    #[test]
    #[ignore = "needs a real wgpu adapter"]
    fn a_lost_device_is_named_in_the_error() {
        let engine = Engine::new_gpu().unwrap();
        let other = Engine::new_gpu().unwrap();
        let staging = staging(engine.device().unwrap(), 16);
        let health = engine.device_health().unwrap();
        health.record(wgpu::DeviceLostReason::Unknown, "pulled out".into());
        let lost = read_mapped::<u32>(engine.device().unwrap(), &staging, ..);
        let text = lost.unwrap_err().to_string();
        assert!(
            text.contains("device lost") && text.contains("pulled out"),
            "{text}"
        );
        check_device(other.device().unwrap()).unwrap();
    }
}
