//! Trial values from the environment while tuning.
use std::collections::HashMap;
use std::sync::OnceLock;

pub fn knob(name: &str, value: f64) -> f64 {
    static SET: OnceLock<HashMap<String, f64>> = OnceLock::new();
    let set = SET.get_or_init(|| {
        std::env::var("MOLLA_HAND")
            .unwrap_or_default()
            .split(',')
            .filter_map(|p| p.split_once('='))
            .filter_map(|(k, v)| Some((k.to_string(), v.parse().ok()?)))
            .collect()
    });
    set.get(name).copied().unwrap_or(value)
}
