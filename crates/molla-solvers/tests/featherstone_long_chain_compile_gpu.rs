#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, ModelBuilder};
use molla_solvers::{FeatherstoneSolver, Solver};
use std::path::PathBuf;
use std::time::Instant;

const LINKS: usize = 32;
/// Clock ticks per second in /proc/self/stat on Linux.
const USER_HZ: f64 = 100.0;

/// User plus system CPU seconds of this process, finished threads included.
fn process_cpu() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let fields: Vec<&str> = stat
        .rsplit_once(')')
        .unwrap()
        .1
        .split_whitespace()
        .collect();
    let ticks = |i: usize| fields[i].parse::<f64>().unwrap();
    (ticks(11) + ticks(12)) / USER_HZ
}

/// Peak memory of this process's cgroup in bytes.
fn cgroup_peak() -> u64 {
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap();
    let path = cgroup.trim().rsplit(':').next().unwrap().to_owned();
    std::fs::read_to_string(format!("/sys/fs/cgroup{path}/memory.peak"))
        .expect("needs a cgroup v2 scope with memory.peak")
        .trim()
        .parse()
        .unwrap()
}

#[test]
#[ignore = "cold GPU build; run alone inside `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0`"]
fn thirty_two_link_chain_builds_cold_within_thirty_cpu_seconds_and_two_gigabytes() {
    let cache = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("cold-driver-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);
    std::fs::create_dir_all(&cache).unwrap();
    // SAFETY: set before the GPU driver loads, while the harness thread only waits for this test.
    unsafe {
        std::env::set_var("__GL_SHADER_DISK_CACHE_PATH", &cache);
        std::env::set_var("MESA_SHADER_CACHE_DIR", &cache);
    }
    let (start, cpu_start) = (Instant::now(), process_cpu());
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let mut builder = ModelBuilder::new();
    let mut parent = BodyId::NONE;
    for link in 0..LINKS {
        let body = builder
            .add_body(BodyParams::new().with_spatial_inertia(SpatialInertia::sphere(1.0, 0.05)));
        let anchor = if link == 0 {
            Vec3::Y * 4.0
        } else {
            Vec3::NEG_Y * 0.06
        };
        let joint = builder
            .add_joint_revolute(
                parent,
                body,
                Transform::from_translation(anchor),
                Transform::from_translation(Vec3::Y * 0.06),
                Vec3::Z,
            )
            .unwrap();
        builder.set_joint_limits(joint, &[-0.5], &[0.5]).unwrap();
        parent = body;
    }
    let mut model = builder.build().unwrap();
    let mut state = model.state().unwrap();
    let mut next = model.state().unwrap();
    let mut control = model.control();
    model.upload_to_device(device, queue).unwrap();
    state.upload_to_device(device, queue).unwrap();
    next.upload_to_device(device, queue).unwrap();
    control.upload_to_device(device, queue).unwrap();
    let mut solver = FeatherstoneSolver::new_gpu(&engine, &model).unwrap();
    solver
        .step(
            &model,
            &state,
            &control,
            &Contacts::with_capacity(0),
            1.0 / 240.0,
            &mut next,
        )
        .unwrap();
    next.joint_q.download(device, queue).unwrap();
    let (seconds, cpu) = (start.elapsed().as_secs_f64(), process_cpu() - cpu_start);
    let peak = cgroup_peak();
    let _ = std::fs::remove_dir_all(&cache);
    eprintln!(
        "links={LINKS} cold build and step: {cpu:.1} s CPU, {seconds:.1} s wall, scope peak {} MB",
        peak >> 20
    );
    assert!(next.joint_q.host().unwrap().iter().all(|q| q.is_finite()));
    assert!(cpu < 30.0, "cold build took {cpu:.1} s of CPU");
    assert!(peak < 2 << 30, "scope peak {} MB", peak >> 20);
}
