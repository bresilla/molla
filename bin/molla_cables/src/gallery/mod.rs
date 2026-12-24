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

pub mod checks;
pub mod look;
pub mod panel;
pub mod rigid;
pub mod run;
pub mod sand;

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
    ik_arm,
    vbd_cable,
    jelly_cube,
    rope_bridge,
    cargo_bridge,
    dam_break_boxes,
    quadrotor,
    sensor_arm,
    sensor_rover,
    collision_pour,
    hammock,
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
    const GPU_SCENES: &[&str] = &["dam_break_boxes"];

    #[test]
    fn every_scene_builds_samples_and_draws() {
        let gpu = molla_compute::Engine::new_gpu().is_ok();
        for spec in SCENES {
            assert!(
                !spec.about.is_empty() && !spec.look_for.is_empty(),
                "{}",
                spec.name
            );
            if GPU_SCENES.contains(&spec.name) && !gpu {
                continue;
            }
            let scene = (spec.build)().unwrap_or_else(|e| panic!("{}: {e}", spec.name));
            assert!(scene.sample().unwrap().finite, "{}", spec.name);
            let mut canvas = Canvas::default();
            scene.draw(&mut canvas);
            assert!(!canvas.triangles.is_empty(), "{} draws nothing", spec.name);
            assert!(
                !scene.checks().is_empty(),
                "{} has no invariants",
                spec.name
            );
        }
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
