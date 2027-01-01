//! wgpu runtime selection and device/queue ownership.

#[cfg(feature = "gpu")]
mod engine;

#[cfg(feature = "gpu")]
mod program_cache;

#[cfg(feature = "gpu")]
pub use engine::{AdapterInfo, Backend, DeviceHealth, DeviceLoss, Engine};

#[cfg(feature = "gpu")]
mod readback;
#[cfg(feature = "gpu")]
pub use readback::{READBACK_LIMIT, check_device, read_buffer, read_mapped, with_mapped};

#[cfg(feature = "gpu")]
mod upload;
#[cfg(feature = "gpu")]
pub use upload::copy_to_mapped;
