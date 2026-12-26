use molla_compute::Engine;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

static ENGINE: OnceLock<Arc<Engine>> = OnceLock::new();

/// Compiler-cache file for this adapter under target/molla-pipeline-cache.
fn cache_file(engine: &Engine) -> Option<PathBuf> {
    let key = engine.adapter_info()?.cache_key();
    let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    Some(
        target
            .parent()?
            .join("molla-pipeline-cache")
            .join(format!("{key}.bin")),
    )
}

/// Writes the shared engine's compiler cache when a test thread that used it exits.
struct SaveOnExit;

impl Drop for SaveOnExit {
    fn drop(&mut self) {
        static WRITES: AtomicU64 = AtomicU64::new(0);
        let Some(engine) = ENGINE.get() else {
            return;
        };
        let (Some(path), Ok(data)) = (cache_file(engine), engine.pipeline_cache_data()) else {
            return;
        };
        if data.is_empty()
            || path
                .parent()
                .is_none_or(|dir| std::fs::create_dir_all(dir).is_err())
        {
            return;
        }
        let write = WRITES.fetch_add(1, Ordering::Relaxed);
        let staged = path.with_extension(format!("{}.{write}.tmp", std::process::id()));
        if std::fs::write(&staged, &data).is_ok() && std::fs::rename(&staged, &path).is_err() {
            let _ = std::fs::remove_file(&staged);
        }
    }
}

thread_local! {
    static SAVE: SaveOnExit = const { SaveOnExit };
}

pub fn engine() -> Arc<Engine> {
    SAVE.with(|_| {});
    ENGINE
        .get_or_init(|| {
            let mut engine = Engine::new_gpu().unwrap();
            let adapter = engine.adapter_info().expect("requires a GPU adapter");
            assert!(!adapter.is_software, "requires a hardware GPU");
            println!("adapter={adapter:?}");
            let data = cache_file(&engine).and_then(|path| std::fs::read(path).ok());
            // SAFETY: the file holds bytes this harness saved for the same adapter key, and wgpu
            // falls back to an empty cache when their header does not match the device.
            unsafe { engine.load_pipeline_cache(data.as_deref()) }.unwrap();
            Arc::new(engine)
        })
        .clone()
}

#[test]
#[ignore = "requires a hardware GPU through make test-gpu"]
fn hardware_engine_identity_is_shared_within_the_test_executable() {
    assert!(Arc::ptr_eq(&engine(), &engine()));
}
