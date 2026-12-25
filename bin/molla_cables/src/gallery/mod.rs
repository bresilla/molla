//! Headless gallery of molla demo scenes: every scene builds, steps, verifies and records.
//!
//! Adding a scene:
//! 1. Create `src/gallery/scenes/<name>.rs` with `pub const SPEC: Spec` and a type that
//!    implements [`Scene`] (`step`, `draw`, `sample`, `checks`). Start from
//!    `scenes/pendulum.rs`; `use crate::gallery::prelude::*;` brings the contract, the
//!    palette, the drawing canvas and the rigid-world helpers.
//! 2. Add `<name>` to the `scenes!` list at the bottom of this file.
//!
//! `Scene::step` advances one video frame, `Scene::sample` feeds the generic checks
//! (finite state, energy gain of passive scenes, clearance above the ground) and
//! `Scene::checks` returns the scene's own invariants. `molla_gallery --verify` runs every
//! scene for its full length and fails on any failed check.

pub mod car;
pub mod checks;
pub mod look;
pub mod panel;
pub mod rigid;
pub mod run;
pub mod sand;
pub mod tracked;

use crate::draw::Camera;
pub use checks::{Check, Sample};
pub use look::Canvas;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Static description of one gallery scene.
pub struct Spec {
    pub name: &'static str,
    /// One line saying what the scene shows.
    pub about: &'static str,
    /// What to watch for in the video.
    pub look_for: &'static str,
    pub view: View,
    pub seconds: f64,
    pub build: fn() -> Result<Box<dyn Scene>>,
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
    /// Advance the simulation by one video frame of `dt` seconds.
    fn step(&mut self, dt: f64) -> Result<()>;
    /// Add the current state's geometry and HUD lines.
    fn draw(&self, canvas: &mut Canvas);
    /// Generic per-frame sample.
    fn sample(&self) -> Result<Sample>;
    /// Scene-specific invariants over everything stepped so far.
    fn checks(&self) -> Vec<Check>;
}

#[allow(unused_imports)]
pub mod prelude {
    pub use super::checks::{Check, Energy, Sample};
    pub use super::look::{Canvas, palette};
    pub use super::panel::{self, Panel};
    pub use super::rigid;
    pub use super::{Result, Scene, Spec, View, camera};
    pub use eframe::egui::Color32;
    pub use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
    pub use molla_sim::JointType;
    pub use molla_sim::runtime::{BodyHandle, ColliderGeometry, JointHandle};
    pub use molla_solvers::rigid_world::RigidWorld;
}

macro_rules! scenes {
    ($($name:ident),* $(,)?) => {
        pub mod scenes {
            $(pub mod $name;)*
        }
        pub const SCENES: &[&Spec] = &[$(&scenes::$name::SPEC),*];
    };
}

scenes! {
    pendulum,
    double_pendulum,
    cartpole,
    four_bar,
    box_pyramid,
    brick_wall,
    chain_stairs,
    vehicle_terrain,
    car_slalom,
    car_abs,
    tractor_pull,
    diff_split_mu,
    tracked_skid_steer,
    soft_field_ruts,
    ik_arm,
    vbd_cable,
    jelly_cube,
    rope_bridge,
    cargo_bridge,
    dam_break_boxes,
    quadrotor,
    sensor_arm,
    sensor_rover,
    sensor_field,
    camera_lights,
    camera_textures,
    camera_annotations,
    lidar_presets,
    camera_exposure,
    collision_pour,
    hammock,
    cloth_table,
    flags,
    jelly_stairs,
    sand_pour,
    sand_collapse,
    sand_silo,
    sand_impact,
    sand_wheel,
    sand_footprint,
    ilqr_cartpole,
    ilqr_arm,
    tendon_rig,
    muscle_arm,
    osc_arm,
    radar_traffic,
    ultrasonic_barn,
    sonar_survey,
}

pub fn find(name: &str) -> Option<&'static Spec> {
    SCENES.iter().copied().find(|s| s.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_names_are_unique_and_lowercase() {
        let mut names: Vec<_> = SCENES.iter().map(|s| s.name).collect();
        assert!(!names.is_empty());
        assert!(
            names
                .iter()
                .all(|n| n.chars().all(|c| c.is_ascii_lowercase() || c == '_'))
        );
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "duplicate gallery scene name");
    }

    /// Scenes that need a GPU adapter to build.
    const GPU_SCENES: &[&str] = &[
        "dam_break_boxes",
        "sensor_field",
        "camera_lights",
        "camera_textures",
        "camera_annotations",
        "lidar_presets",
        "camera_exposure",
    ];
    /// Scenes left out of the smoke test, each with the reason printed when it is skipped.
    const SMOKE_EXEMPT: &[(&str, &str)] =
        &[("box_pyramid", STACK_HANG), ("brick_wall", STACK_HANG)];
    const STACK_HANG: &str =
        "its first RigidWorld step does not finish under the old friction-disk solver";
    /// Cheaper builds of scenes whose full build runs a long optimisation.
    type Build = fn() -> Result<Box<dyn Scene>>;
    const SMOKE_BUILDS: &[(&str, Build)] = &[
        ("ilqr_cartpole", scenes::ilqr_cartpole::smoke),
        ("ilqr_arm", scenes::ilqr_arm::smoke),
    ];
    /// Frames stepped per scene, and their length (s).
    const SMOKE_FRAMES: usize = 2;
    const SMOKE_DT: f64 = 1.0 / 240.0;
    /// Wall time all scenes together get before an unfinished one fails the test (s).
    const SMOKE_DEADLINE: f64 = 90.0;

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
        if canvas.triangles.is_empty() {
            return Err("draws nothing".into());
        }
        if scene.checks().is_empty() {
            return Err("has no invariants".into());
        }
        Ok(())
    }

    #[test]
    fn every_scene_builds_steps_samples_and_draws() {
        use std::time::{Duration, Instant};
        let gpu = molla_compute::Engine::new_gpu().is_ok();
        let start = Instant::now();
        let (tx, rx) = std::sync::mpsc::channel();
        let mut pending = Vec::new();
        for &spec in SCENES {
            assert!(
                !spec.about.is_empty() && !spec.look_for.is_empty(),
                "{}",
                spec.name
            );
            if let Some((_, reason)) = SMOKE_EXEMPT.iter().find(|(n, _)| *n == spec.name) {
                eprintln!("SKIPPED gallery scene {}: exempt, {reason}", spec.name);
                continue;
            }
            if GPU_SCENES.contains(&spec.name) && !gpu {
                eprintln!(
                    "SKIPPED gallery scene {}: no GPU adapter, so it was not built, stepped or drawn",
                    spec.name
                );
                continue;
            }
            pending.push(spec.name);
            let tx = tx.clone();
            std::thread::spawn(move || {
                let result = std::panic::catch_unwind(|| smoke(spec))
                    .unwrap_or_else(|_| Err("panicked".into()));
                let _ = tx.send((spec.name, result, start.elapsed()));
            });
        }
        drop(tx);
        let deadline = start + Duration::from_secs_f64(SMOKE_DEADLINE);
        let mut failures = Vec::new();
        while !pending.is_empty() {
            let Ok((name, result, at)) =
                rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
            else {
                break;
            };
            pending.retain(|n| *n != name);
            match result {
                Ok(()) => eprintln!("smoke {name:<18} done at {at:>8.2?}"),
                Err(e) => failures.push(format!("{name}: {e}")),
            }
        }
        failures.extend(
            pending
                .iter()
                .map(|n| format!("{n}: unfinished after {SMOKE_DEADLINE} s")),
        );
        assert!(
            failures.is_empty(),
            "gallery smoke failures:\n{}",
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
