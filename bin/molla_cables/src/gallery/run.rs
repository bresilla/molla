//! Stepping a scene for verification and for video.

use super::checks::{Check, Monitor};
use super::look::{self, Canvas};
use super::{Result, Spec};
use crate::video_capture::{Capture, FPS};
use eframe::egui;
use std::path::Path;
use std::time::Instant;

/// Result of one full run of a scene.
pub struct Outcome {
    pub frames: usize,
    pub seconds: f64,
    pub wall: f64,
    pub checks: Vec<Check>,
}

impl Outcome {
    pub fn pass(&self) -> bool {
        self.checks.iter().all(Check::pass)
    }

    pub fn print(&self, name: &str) {
        println!(
            "{name:<18} {}  ({:.1} s simulated, {} frames, {:.1} s wall)",
            if self.pass() { "PASS" } else { "FAIL" },
            self.seconds,
            self.frames,
            self.wall
        );
        for check in &self.checks {
            println!("    {}", check.line());
        }
    }
}

/// Step `spec` for `seconds`, calling `frame` with each frame's canvas and time.
fn drive(
    spec: &Spec,
    seconds: f64,
    mut frame: impl FnMut(Canvas, f64) -> Result<()>,
    draw: bool,
) -> Result<Outcome> {
    let start = Instant::now();
    let mut scene = (spec.build)()?;
    let dt = 1.0 / f64::from(FPS);
    let frames = (seconds * f64::from(FPS)).round() as usize;
    let mut monitor = Monitor::default();
    for i in 0..frames {
        if i > 0 {
            scene.step(dt)?;
        }
        monitor.record(&scene.sample()?);
        if draw {
            let mut canvas = Canvas::default();
            scene.draw(&mut canvas);
            frame(canvas, i as f64 * dt)?;
        }
    }
    let mut checks = monitor.checks();
    checks.extend(scene.checks());
    Ok(Outcome {
        frames,
        seconds: (frames.saturating_sub(1)) as f64 * dt,
        wall: start.elapsed().as_secs_f64(),
        checks,
    })
}

pub fn verify(spec: &Spec, seconds: f64) -> Result<Outcome> {
    drive(spec, seconds, |_, _| Ok(()), false)
}

/// Record `spec` to `path` and write `path.txt` with the description and verify numbers.
pub fn record(spec: &Spec, path: &Path, seconds: f64) -> Result<Outcome> {
    let mut capture = Capture::new_with_title(path, &format!("molla gallery | {}", spec.name))?;
    let outcome = drive(
        spec,
        seconds,
        |canvas, time| {
            let camera = spec.view.at(time);
            let mut canvas = Some(canvas);
            capture.frame(
                |ui| {
                    let canvas = canvas.take().unwrap_or_default();
                    egui::CentralPanel::default()
                        .frame(egui::Frame::NONE)
                        .show_inside(ui, |ui| {
                            look::paint(ui, spec.name, spec.about, &camera, canvas, time);
                        });
                },
                None,
            )
        },
        true,
    )?;
    capture.finish()?;
    std::fs::remove_file(path.with_extension("ffmpeg.log"))?;
    let numbers: Vec<String> = outcome.checks.iter().map(Check::short).collect();
    std::fs::write(
        path.with_extension("txt"),
        format!(
            "{}\nLook for: {} Verify ({}): {}.\n",
            spec.about,
            spec.look_for,
            if outcome.pass() { "PASS" } else { "FAIL" },
            numbers.join("; ")
        ),
    )?;
    Ok(outcome)
}
