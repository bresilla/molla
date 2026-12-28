//! Every example, by topic: headless scenes and interactive apps.

use crate::harness::{Result, Spec};
use std::path::Path;

/// An example with its own window, tools and command-line modes.
pub struct App {
    pub name: &'static str,
    /// One line saying what the app shows.
    pub about: &'static str,
    /// Runs the app with `args`; `args[0]` is the example name.
    pub main: fn(Vec<String>) -> Result<()>,
    /// Headless scene that verifies and records the app; when set, `verify` and `record`
    /// are not used.
    pub scene: Option<&'static Spec>,
    /// Its headless verification run, if it has one.
    pub verify: Option<fn() -> Result<()>>,
    /// Its headless recording to a video path, if it has one.
    pub record: Option<fn(&Path) -> Result<()>>,
}

impl App {
    pub fn run(&self, args: &[&str]) -> Result<()> {
        let mut argv = vec![self.name.to_string()];
        argv.extend(args.iter().map(|a| (*a).to_string()));
        (self.main)(argv)
    }
}

pub enum Entry {
    Scene(&'static Spec),
    App(&'static App),
}

impl Entry {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Scene(spec) => spec.name,
            Self::App(app) => app.name,
        }
    }

    pub fn about(&self) -> &'static str {
        match self {
            Self::Scene(spec) => spec.about,
            Self::App(app) => app.about,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Scene(_) => "scene",
            Self::App(_) => "app",
        }
    }

    /// The scene that verifies and records this example, if it has one.
    pub fn scene(&self) -> Option<&'static Spec> {
        match self {
            Self::Scene(spec) => Some(spec),
            Self::App(app) => app.scene,
        }
    }
}

/// Topic folders under `src/`, in listing order.
pub const TOPICS: &[(&str, &[Entry])] = &[
    ("joints", crate::joints::EXAMPLES),
    ("contact", crate::contact::EXAMPLES),
    ("vehicles", crate::vehicles::EXAMPLES),
    ("engines", crate::engines::EXAMPLES),
    ("rods", crate::rods::EXAMPLES),
    ("cloth", crate::cloth::EXAMPLES),
    ("soft", crate::soft::EXAMPLES),
    ("fluids", crate::fluids::EXAMPLES),
    ("sand", crate::sand::EXAMPLES),
    ("sensors", crate::sensors::EXAMPLES),
    ("robots", crate::robots::EXAMPLES),
    ("control", crate::control::EXAMPLES),
    ("gradients", crate::gradients::EXAMPLES),
    ("actuators", crate::actuators::EXAMPLES),
    ("drones", crate::drones::EXAMPLES),
    ("trees", crate::trees::EXAMPLES),
    ("wind", crate::wind::EXAMPLES),
    ("space", crate::space::EXAMPLES),
];

/// Every example with its topic.
pub fn all() -> impl Iterator<Item = (&'static str, &'static Entry)> {
    TOPICS
        .iter()
        .flat_map(|(topic, entries)| entries.iter().map(move |entry| (*topic, entry)))
}

/// Every headless scene, the apps' own included.
#[cfg(test)]
pub fn scenes() -> impl Iterator<Item = &'static Spec> {
    all().filter_map(|(_, entry)| entry.scene())
}

pub fn find(name: &str) -> Option<(&'static str, &'static Entry)> {
    all().find(|(_, entry)| entry.name() == name)
}
