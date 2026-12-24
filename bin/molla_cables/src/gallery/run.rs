//! Stepping a scene for verification and for video.

use super::checks::{Check, Monitor};
use super::look::{self, Canvas};
use super::{Result, Spec};
use crate::video_capture::{Capture, FPS};
use eframe::egui;
use std::path::Path;
use std::time::Instant;

/// Default wall-clock budget for one scene run (s).
pub const BUDGET: f64 = 300.0;

/// Result of one full run of a scene.
pub struct Outcome {
    pub frames: usize,
    pub seconds: f64,
    pub wall: f64,
    pub halted: Option<String>,
    pub checks: Vec<Check>,
}

impl Outcome {
    pub fn pass(&self) -> bool {
        self.checks.iter().all(Check::pass)
    }

    pub fn print(&self, name: &str) {
        println!(
            "{name:<18} {}  ({:.2} s simulated, {} frames, {:.1} s wall)",
            if self.pass() { "PASS" } else { "FAIL" },
            self.seconds,
            self.frames,
            self.wall
        );
        if let Some(reason) = &self.halted {
            println!("    halted: {reason}");
        }
        for check in &self.checks {
            println!("    {}", check.line());
        }
    }
}

/// Step `spec` for `seconds`, calling `frame` with each frame's canvas and time.
///
/// A step error or a spent wall budget halts the simulation: later frames show the last state
/// and the run fails the "simulated time completed" check.
fn drive(
    spec: &Spec,
    seconds: f64,
    budget: f64,
    mut frame: impl FnMut(Canvas, f64) -> Result<()>,
    draw: bool,
) -> Result<Outcome> {
    let start = Instant::now();
    let mut scene = (spec.build)()?;
    let dt = 1.0 / f64::from(FPS);
    let frames = (seconds * f64::from(FPS)).round() as usize;
    let mut monitor = Monitor::default();
    let mut halted: Option<String> = None;
    let mut simulated = 0.0;
    for i in 0..frames {
        if i > 0 && halted.is_none() {
            if let Err(error) = scene.step(dt) {
                halted = Some(format!("step error at t = {simulated:.3} s: {error}"));
            } else {
                simulated += dt;
                let wall = start.elapsed().as_secs_f64();
                if wall > budget && i + 1 < frames {
                    halted = Some(format!(
                        "wall budget {budget:.0} s spent at t = {simulated:.3} s"
                    ));
                }
            }
        }
        monitor.record(&scene.sample()?);
        if draw {
            let mut canvas = Canvas::default();
            scene.draw(&mut canvas);
            if let Some(reason) = &halted {
                canvas.text(format!("HALTED: {reason}"));
            }
            frame(canvas, i as f64 * dt)?;
        }
    }
    let target = frames.saturating_sub(1) as f64 * dt;
    let mut checks = vec![Check::at_least(
        "simulated time completed",
        simulated,
        target - 1e-9,
        "s",
    )];
    checks.extend(monitor.checks());
    checks.extend(scene.checks());
    Ok(Outcome {
        frames,
        seconds: simulated,
        wall: start.elapsed().as_secs_f64(),
        halted,
        checks,
    })
}

pub fn verify(spec: &Spec, seconds: f64, budget: f64) -> Result<Outcome> {
    drive(spec, seconds, budget, |_, _| Ok(()), false)
}

/// Record `spec` to `path` and write `path.txt` with the description and verify numbers.
pub fn record(spec: &Spec, path: &Path, seconds: f64, budget: f64) -> Result<Outcome> {
    let mut capture = Capture::new_with_title(path, &format!("molla gallery | {}", spec.name))?;
    let outcome = drive(
        spec,
        seconds,
        budget,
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
    let halted = outcome
        .halted
        .as_ref()
        .map_or(String::new(), |reason| format!(" Halted: {reason}."));
    std::fs::write(
        path.with_extension("txt"),
        format!(
            "{}\nLook for: {} Verify ({}): {}.{halted}\n",
            spec.about,
            spec.look_for,
            if outcome.pass() { "PASS" } else { "FAIL" },
            numbers.join("; ")
        ),
    )?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gallery::prelude::*;

    struct Faulty(usize);

    impl Scene for Faulty {
        fn step(&mut self, _dt: f64) -> Result<()> {
            self.0 += 1;
            if self.0 == 3 {
                Err("solver diverged".into())
            } else {
                Ok(())
            }
        }
        fn draw(&self, _canvas: &mut Canvas) {}
        fn sample(&self) -> Result<Sample> {
            Ok(Sample {
                finite: true,
                energy: None,
                clearance: None,
            })
        }
        fn checks(&self) -> Vec<Check> {
            Vec::new()
        }
    }

    const FAULTY: Spec = Spec {
        name: "faulty",
        about: "",
        look_for: "",
        view: View::Fixed(camera([0.0; 3], 1.0, 0.0, 0.0)),
        seconds: 1.0,
        build: || Ok(Box::new(Faulty(0))),
    };

    #[test]
    fn step_errors_and_spent_budgets_halt_and_fail() {
        let failed = verify(&FAULTY, 1.0, BUDGET).unwrap();
        assert!(!failed.pass());
        assert!(
            failed
                .halted
                .as_deref()
                .unwrap()
                .contains("solver diverged")
        );
        assert!((failed.seconds - 2.0 / 30.0).abs() < 1e-12);
        let starved = verify(&crate::gallery::SCENES[0], 1.0, 0.0).unwrap();
        assert!(!starved.pass());
        assert!(starved.halted.as_deref().unwrap().contains("wall budget"));
        let full = verify(&crate::gallery::SCENES[0], 0.5, BUDGET).unwrap();
        assert!(
            full.halted.is_none() && full.checks[0].pass(),
            "{:?}",
            full.halted
        );
    }
}
