//! Shared harness of the molla examples: every scene builds, steps, verifies, records and plays.
//!
//! Adding a scene:
//! 1. Create `src/<topic>/<name>.rs` with `pub const SPEC: Spec` and a type that implements
//!    [`Scene`] (`step`, `draw`, `sample`, `checks`). Start from `joints/pendulum.rs`;
//!    `use crate::harness::prelude::*;` brings the contract, the palette, the drawing canvas
//!    and the rigid-world helpers.
//! 2. Declare the module in `src/<topic>/mod.rs` and add `Entry::Scene(&<name>::SPEC)` to
//!    that topic's `EXAMPLES` list.
//!
//! `Scene::step` advances one video frame, `Scene::sample` feeds the generic checks
//! (finite state, energy gain of passive scenes, clearance above the ground) and
//! `Scene::checks` returns the scene's own invariants. `molla-examples verify` runs every
//! scene for its full length and fails on any failed check.

pub mod buggy;
pub mod car;
pub mod checks;
pub mod cloud;
pub mod follow;
pub mod framing;
pub mod gpu;
pub mod landing;
pub mod look;
pub mod outdoor;
pub mod panel;
pub mod play;
pub mod rigid;
pub mod run;
pub mod sand;
pub mod sheet;
pub mod soft;
pub mod tone;
pub mod tracked;
pub mod water;

use crate::render::draw::Camera;
pub use checks::{Check, Sample};
pub use look::Canvas;
use molla_solvers::RowTotals;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Static description of one example scene.
pub struct Spec {
    pub name: &'static str,
    /// One line saying what the scene shows.
    pub about: &'static str,
    /// What to watch for in the video.
    pub look_for: &'static str,
    pub view: View,
    pub seconds: f64,
    /// Run limits: [`Limits::DEFAULT`] unless the scene is long or slow to build.
    pub limits: Limits,
    /// Building the scene creates a GPU engine; its smoke test is then the ignored GPU one.
    pub gpu: bool,
    pub build: fn() -> Result<Box<dyn Scene>>,
}

/// Numeric run limits of a scene. A scene takes `Limits::DEFAULT`, or overrides single fields
/// with `Limits { budget: 900.0, ..Limits::DEFAULT }`.
#[derive(Clone, Copy)]
pub struct Limits {
    /// Budget of stepping one run (s), process CPU time or wall time for GPU scenes, counted
    /// after the build returns.
    pub budget: f64,
    /// Budget of the build (s), process CPU time or wall time for GPU scenes.
    pub build_budget: f64,
    /// Wall time a CPU-budgeted run or build may take, as a multiple of its budget, before it halts with
    /// CPU time to spare. GPU scenes ignore it.
    pub backstop: f64,
}

impl Limits {
    pub const DEFAULT: Self = Self {
        budget: run::BUDGET,
        build_budget: run::BUILD_BUDGET,
        backstop: run::BACKSTOP,
    };
}

/// Camera path of a scene: fixed, or a constant-rate orbit around the target.
#[derive(Clone, Copy)]
pub enum View {
    Fixed(Camera),
    Orbit { start: Camera, rate: f64 },
}

impl View {
    pub fn at(&self, seconds: f64) -> Camera {
        match *self {
            Self::Fixed(camera) => camera,
            Self::Orbit { start, rate } => Camera {
                yaw: start.yaw + rate * seconds,
                ..start
            },
        }
    }
}

/// Camera looking at `target` from `distance`, yaw and pitch in radians.
pub const fn camera(target: [f64; 3], distance: f64, yaw: f64, pitch: f64) -> Camera {
    Camera {
        yaw,
        pitch,
        distance,
        target: molla_math::Vec3::new(target[0], target[1], target[2]),
    }
}

/// A running scene.
pub trait Scene {
    /// Advance the simulation by `dt` seconds: one video frame divided by [`Scene::slowdown`].
    fn step(&mut self, dt: f64) -> Result<()>;
    /// How many times slower than real time the next video frame runs.
    fn slowdown(&self) -> f64 {
        1.0
    }
    /// Number of moments the next video frame averages, so that fast parts blur as in a real
    /// film. The scene steps and draws once for each; panels and values stay those of the first.
    fn moments(&self) -> usize {
        1
    }
    /// Weight of the last video frame in the next one, from 0 to 1. It evens out light that
    /// changes from frame to frame; panels and values then change only a few times a second.
    fn afterglow(&self) -> f64 {
        0.0
    }
    /// Sound of the film whose frames end at these simulated times, 48000 samples a second for
    /// the left and the right ear.
    fn sound(&self, _frames: &[f64]) -> Vec<[f32; 2]> {
        Vec::new()
    }
    /// Add the current state's geometry and HUD lines.
    fn draw(&self, canvas: &mut Canvas);
    /// Generic per-frame sample.
    fn sample(&self) -> Result<Sample>;
    /// Constraint solves of the scene's rigid world so far.
    fn rows(&self) -> Option<RowTotals> {
        None
    }
    /// Scene-specific invariants over everything stepped so far.
    fn checks(&self) -> Vec<Check>;
}

#[allow(unused_imports)]
pub mod prelude {
    pub use super::checks::{Check, Energy, Sample};
    pub use super::landing::Landings;
    pub use super::look::{Canvas, palette, reading, tile};
    pub use super::panel::{self, Panel};
    pub use super::rigid;
    pub use super::{Limits, Result, Scene, Spec, View, camera};
    pub use eframe::egui::Color32;
    pub use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
    pub use molla_sim::JointType;
    pub use molla_sim::runtime::{BodyHandle, ColliderGeometry, JointHandle};
    pub use molla_solvers::RowTotals;
    pub use molla_solvers::rigid_world::RigidWorld;
}

#[cfg(test)]
mod tests {
    use super::run::cpu_seconds;
    use super::*;
    use molla_math::Vec3;

    #[test]
    fn example_names_are_unique_and_lowercase() {
        let mut names: Vec<_> = crate::catalog::all()
            .map(|(_, entry)| entry.name())
            .collect();
        assert!(!names.is_empty());
        assert!(
            names
                .iter()
                .all(|n| n.chars().all(|c| c.is_ascii_lowercase() || c == '_'))
        );
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "duplicate example name");
    }

    /// Cheaper builds of scenes whose full build runs a long optimisation.
    type Build = fn() -> Result<Box<dyn Scene>>;
    const SMOKE_BUILDS: &[(&str, Build)] = &[
        ("ilqr_cartpole", crate::gradients::ilqr_cartpole::smoke),
        ("ilqr_arm", crate::gradients::ilqr_arm::smoke),
        ("learned_policy", crate::robots::learned_policy::smoke),
    ];
    /// Frames stepped per scene, and their length (s).
    const SMOKE_FRAMES: usize = 2;
    const SMOKE_DT: f64 = 1.0 / 240.0;
    /// CPU time all CPU scenes, run in parallel, get before an unfinished one fails (s), and the
    /// wall time after which they fail without having used it.
    const SMOKE_BUDGET: f64 = 830.0;
    const SMOKE_BACKSTOP: f64 = 900.0;
    /// Wall time all GPU scenes, run one at a time, get before an unfinished one fails (s).
    const SMOKE_GPU_DEADLINE: f64 = 300.0;

    /// Build, sample, step, sample and draw one scene; the error names the failing stage.
    fn smoke(spec: &Spec) -> std::result::Result<(), String> {
        let build = SMOKE_BUILDS
            .iter()
            .find(|(name, _)| *name == spec.name)
            .map_or(spec.build, |&(_, build)| build);
        let mut scene = build().map_err(|e| format!("build: {e}"))?;
        let finite = |scene: &dyn Scene| scene.sample().map(|s| s.finite);
        if !finite(scene.as_ref()).map_err(|e| format!("sample: {e}"))? {
            return Err("non-finite state after build".into());
        }
        for frame in 0..SMOKE_FRAMES {
            scene
                .step(SMOKE_DT)
                .map_err(|e| format!("step {frame}: {e}"))?;
        }
        if !finite(scene.as_ref()).map_err(|e| format!("sample after stepping: {e}"))? {
            return Err("non-finite state after stepping".into());
        }
        let mut canvas = Canvas::default();
        scene.draw(&mut canvas);
        if canvas.triangles.is_empty() && canvas.grains.is_empty() {
            return Err("draws nothing".into());
        }
        if scene.checks().is_empty() {
            return Err("has no invariants".into());
        }
        Ok(())
    }

    /// Set in the child run whose Vulkan loader finds no driver.
    const NO_ADAPTER: &str = "MOLLA_EXAMPLES_NO_ADAPTER";

    /// CPU scenes in a child process with no Vulkan driver, so a scene that creates a GPU
    /// engine without `gpu: true` fails its build here instead of reaching the GPU.
    #[test]
    fn cpu_scenes_build_step_sample_and_draw_without_a_gpu() {
        if std::env::var_os(NO_ADAPTER).is_some() {
            smoke_scenes(false);
            return;
        }
        let missing =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("no-vulkan-driver.json");
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "harness::tests::cpu_scenes_build_step_sample_and_draw_without_a_gpu",
                "--exact",
                "--nocapture",
            ])
            .env(NO_ADAPTER, "1")
            .env("VK_ICD_FILENAMES", &missing)
            .env("VK_DRIVER_FILES", &missing)
            .env_remove("VK_ADD_DRIVER_FILES")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "CPU scene smoke without a GPU adapter failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter; `make test-examples` runs it under the GPU lock"]
    fn gpu_scenes_build_step_sample_and_draw() {
        smoke_scenes(true);
    }

    /// Card scenes with rigid contacts, and the frames that each run of them steps.
    const REPEATED: [(&str, usize); 3] = [
        ("brick_wall_gpu", 150),
        ("car_fleet_gpu", 60),
        ("long_chain", 60),
    ];
    const REPEATS: usize = 5;

    /// Every run of a card scene from the same start draws the same picture, bit for bit.
    #[test]
    #[ignore = "needs a GPU adapter; steps each scene five times"]
    fn card_scenes_repeat_bit_for_bit() {
        let mut faults = Vec::new();
        for (name, frames) in REPEATED {
            let spec = crate::catalog::scenes().find(|s| s.name == name).unwrap();
            let mut first: Vec<Vec<Vec3>> = Vec::new();
            for run in 0..REPEATS {
                let start = std::time::Instant::now();
                let mut scene = (spec.build)().unwrap();
                let (mut parts, mut most) = (None, 0.0f64);
                for frame in 0..frames {
                    scene.step(1.0 / 60.0).unwrap();
                    let mut canvas = Canvas::default();
                    scene.draw(&mut canvas);
                    let points: Vec<Vec3> = canvas.triangles.iter().flat_map(|t| t.p).collect();
                    if run == 0 {
                        first.push(points);
                        continue;
                    }
                    assert_eq!(points.len(), first[frame].len(), "{name}");
                    let bits = |p: &Vec3| p.to_array().map(f64::to_bits);
                    let differs = |(a, b): &(&Vec3, &Vec3)| bits(a) != bits(b);
                    if points.iter().zip(&first[frame]).any(|pair| differs(&pair)) {
                        parts = parts.or(Some(frame));
                        most = points
                            .iter()
                            .zip(&first[frame])
                            .map(|(a, b)| (*a - *b).length())
                            .fold(most, f64::max);
                    }
                }
                let seconds = start.elapsed().as_secs_f64();
                let verdict = parts.map_or("the same as run 1".to_string(), |frame| {
                    format!("parts at frame {frame}, by up to {:.6} mm", 1e3 * most)
                });
                println!("{name}, run {}: {verdict} ({seconds:.0} s)", run + 1);
                if parts.is_some() {
                    faults.push(format!("{name}, run {}", run + 1));
                }
            }
        }
        assert!(faults.is_empty(), "not repeatable: {}", faults.join("; "));
    }

    /// The limit that scenes smoked for `cpu` seconds of CPU time and `wall` seconds have reached.
    fn smoke_limit(gpu: bool, cpu: f64, wall: f64) -> Option<String> {
        if gpu {
            (wall >= SMOKE_GPU_DEADLINE).then(|| format!("{SMOKE_GPU_DEADLINE} s"))
        } else if cpu >= SMOKE_BUDGET {
            Some(format!("{SMOKE_BUDGET} s of CPU time"))
        } else {
            (wall >= SMOKE_BACKSTOP).then(|| format!("{SMOKE_BACKSTOP} s of wall time"))
        }
    }

    #[test]
    fn cpu_smoke_counts_cpu_time_and_gpu_smoke_wall_time() {
        let past = 2.0 * SMOKE_GPU_DEADLINE;
        assert_eq!(smoke_limit(false, 0.0, past), None);
        assert_eq!(smoke_limit(true, 2.0 * SMOKE_BUDGET, 0.0), None);
        let over = |gpu, cpu, wall| smoke_limit(gpu, cpu, wall).unwrap();
        assert!(over(false, SMOKE_BUDGET, 0.0).contains("CPU"));
        assert!(over(false, 0.0, SMOKE_BACKSTOP).contains("wall"));
        assert_eq!(over(true, 0.0, past), format!("{SMOKE_GPU_DEADLINE} s"));
    }

    /// Smoke every scene whose `gpu` flag is `gpu` under one limit: CPU scenes in
    /// parallel, GPU scenes one at a time so their device memory never adds up.
    fn smoke_scenes(gpu: bool) {
        use std::time::{Duration, Instant};
        let limit = if gpu { 1 } else { usize::MAX };
        let start = Instant::now();
        let cpu0 = cpu_seconds();
        let (tx, rx) = std::sync::mpsc::channel();
        let mut queue = Vec::new();
        for spec in crate::catalog::scenes().filter(|spec| spec.gpu == gpu) {
            assert!(
                !spec.about.is_empty() && !spec.look_for.is_empty(),
                "{}",
                spec.name
            );
            queue.push(spec);
        }
        queue.reverse();
        let mut running = Vec::new();
        let mut failures = Vec::new();
        let mut spent = None;
        loop {
            while running.len() < limit
                && let Some(spec) = queue.pop()
            {
                running.push(spec.name);
                let tx = tx.clone();
                std::thread::spawn(move || {
                    let result = std::panic::catch_unwind(|| smoke(spec))
                        .unwrap_or_else(|_| Err("panicked".into()));
                    let _ = tx.send((spec.name, result, start.elapsed()));
                });
            }
            if running.is_empty() {
                break;
            }
            let used = cpu_seconds() - cpu0;
            spent = smoke_limit(gpu, used, start.elapsed().as_secs_f64());
            if spent.is_some() {
                break;
            }
            let Ok((name, result, at)) = rx.recv_timeout(Duration::from_millis(200)) else {
                continue;
            };
            running.retain(|n| *n != name);
            match result {
                Ok(()) => eprintln!("smoke {name:<18} done at {at:>8.2?}"),
                Err(e) => failures.push(format!("{name}: {e}")),
            }
        }
        failures.extend(
            running
                .iter()
                .chain(queue.iter().map(|spec| &spec.name))
                .map(|n| {
                    let limit = spent.as_deref().unwrap_or("no limit");
                    format!("{n}: unfinished after {limit}")
                }),
        );
        eprintln!("smoke used {:.0} s of CPU time", cpu_seconds() - cpu0);
        assert!(
            failures.is_empty(),
            "example smoke failures:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn orbit_turns_at_a_constant_rate() {
        let view = View::Orbit {
            start: camera([0.0, 1.0, 0.0], 5.0, 0.3, 0.2),
            rate: 0.1,
        };
        let yaws: Vec<f64> = (0..5).map(|i| view.at(f64::from(i)).yaw).collect();
        for pair in yaws.windows(2) {
            assert!((pair[1] - pair[0] - 0.1).abs() < 1e-12);
        }
    }
}
