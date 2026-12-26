//! Driver compiler cache of the examples' GPU engines, kept across runs in
//! `<target>/molla-pipeline-cache/<adapter-and-driver-key>-<shader-hash>.bin`.

use super::Result;
use molla_compute::Engine;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

type CacheData = Box<dyn Fn() -> Option<Vec<u8>> + Send>;

static CACHES: Mutex<Vec<(PathBuf, CacheData)>> = Mutex::new(Vec::new());

fn cache_file(engine: &Engine) -> Option<PathBuf> {
    let key = engine.adapter_info()?.cache_key();
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target"));
    let shaders = env!("MOLLA_SHADER_HASH");
    Some(
        target
            .join("molla-pipeline-cache")
            .join(format!("{key}-{shaders}.bin")),
    )
}

/// `engine` with its compiler cache loaded from disk and registered for [`save`]; prints
/// whether a cache file was found.
pub fn cached(mut engine: Engine) -> Result<Engine> {
    let Some(path) = cache_file(&engine) else {
        return Ok(engine);
    };
    let data = std::fs::read(&path).ok();
    match &data {
        Some(bytes) => eprintln!(
            "pipeline cache hit: {} bytes from {}",
            bytes.len(),
            path.display()
        ),
        None => eprintln!("pipeline cache miss: {}", path.display()),
    }
    // SAFETY: the file holds bytes `save` wrote for the same adapter key, and wgpu falls back
    // to an empty cache when their header does not match the device.
    if unsafe { engine.load_pipeline_cache(data.as_deref()) }?
        && let Some(cache) = engine.pipeline_cache().cloned()
    {
        CACHES
            .lock()
            .map_err(|_| "pipeline cache registry poisoned")?
            .push((path, Box::new(move || cache.get_data())));
    }
    Ok(engine)
}

/// Writes every registered compiler cache to its file and forgets it.
pub fn save() {
    let Ok(mut caches) = CACHES.lock() else {
        return;
    };
    for (path, data) in caches.drain(..) {
        let Some(bytes) = data().filter(|bytes| !bytes.is_empty()) else {
            continue;
        };
        if path
            .parent()
            .is_none_or(|dir| std::fs::create_dir_all(dir).is_err())
        {
            continue;
        }
        let staged = path.with_extension(format!("{}.tmp", std::process::id()));
        if std::fs::write(&staged, &bytes).is_ok() && std::fs::rename(&staged, &path).is_err() {
            let _ = std::fs::remove_file(&staged);
        }
    }
}

/// Calls [`save`] when dropped.
pub struct SaveOnDrop;

impl Drop for SaveOnDrop {
    fn drop(&mut self) {
        save();
    }
}
