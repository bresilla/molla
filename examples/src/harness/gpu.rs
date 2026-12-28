//! Driver compiler cache of the examples' GPU engines, kept across runs in
//! `<target>/molla-pipeline-cache/<adapter-and-driver-key>-<shader-hash>.bin`.

use super::Result;
use molla_compute::Engine;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Compiler cache of one engine. It keeps the engine's device, and the card memory of that
/// device, until it is forgotten.
struct Registered {
    path: PathBuf,
    data: Box<dyn Fn() -> Option<Vec<u8>> + Send>,
    /// Whether anything besides the compiler cache still uses the device.
    in_use: Box<dyn Fn() -> bool + Send>,
}

static CACHES: Mutex<Vec<Registered>> = Mutex::new(Vec::new());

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
/// whether a cache file was found. Caches of engines dropped since are saved and forgotten.
pub fn cached(mut engine: Engine) -> Result<Engine> {
    let Some(path) = cache_file(&engine) else {
        return Ok(engine);
    };
    save_if(|cache| !(cache.in_use)());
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
        && let (Some(cache), Some(device)) = (engine.pipeline_cache().cloned(), engine.device())
    {
        let device = Arc::downgrade(device);
        CACHES
            .lock()
            .map_err(|_| "pipeline cache registry poisoned")?
            .push(Registered {
                path,
                data: Box::new(move || cache.get_data()),
                in_use: Box::new(move || device.strong_count() > 0),
            });
    }
    Ok(engine)
}

/// Writes every registered compiler cache to its file and forgets it.
pub fn save() {
    save_if(|_| true);
}

fn save_if(chosen: impl Fn(&Registered) -> bool) {
    let Ok(mut caches) = CACHES.lock() else {
        return;
    };
    for Registered { path, data, .. } in caches.extract_if(.., |cache| chosen(cache)) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use molla_solvers::{ArmActionMode, ArmEnvConfig, VectorizedArmEnv};

    /// Card memory of this process (MB) as the driver counts it.
    fn card_memory() -> f64 {
        let table = std::process::Command::new("nvidia-smi").output().unwrap();
        let table = String::from_utf8_lossy(&table.stdout).into_owned();
        let pid = std::process::id().to_string();
        let rows = table.lines().filter_map(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            let size = words.iter().find_map(|w| w.strip_suffix("MiB"))?;
            words
                .contains(&pid.as_str())
                .then(|| size.parse::<f64>().ok())?
        });
        rows.sum()
    }

    #[test]
    #[ignore = "needs an NVIDIA card; run it alone under the GPU lock"]
    fn dropped_engines_do_not_pile_up_on_the_card() {
        let mut full = Vec::new();
        for _ in 0..3 {
            let engine = cached(Engine::new_gpu().unwrap()).unwrap();
            let config = ArmEnvConfig {
                num_envs: 16,
                action_mode: ArmActionMode::JointPosition { max_delta: 0.1 },
                ..Default::default()
            };
            let mut env = VectorizedArmEnv::new_gpu(engine, config).unwrap();
            env.step(&vec![0.2; 16 * env.action_dim()]).unwrap();
            full.push(card_memory());
        }
        println!("card memory with one engine in use (MB): {full:?}");
        assert!(full[0] > 0.0, "no reading from nvidia-smi");
        assert!(full.iter().all(|&m| m < full[0] + 100.0), "{full:?}");
        save();
        assert!(card_memory() < 0.1 * full[0], "{} MB left", card_memory());
    }
}
