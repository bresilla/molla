//! Twelve seven-joint arms that practise on their own (`arm_swarm`).
//!
//! Every arm reaches for a target of its own under a fixed rule. When it gets there, or its time
//! is up, only that arm goes back to its start and gets its next target. The window steps the
//! arms on the graphics card when there is one; the video and the check run on the processor.

use crate::harness::look::z_up;
use crate::harness::prelude::*;
use crate::render::{draw, studio};

use std::time::Instant;

use eframe::egui::{self, CornerRadius, Margin, RichText, Stroke};
use molla_compute::Engine;
use molla_solvers::{ArmActionMode, ArmEnvConfig, VectorizedArmEnv, halton};

/// Arms side by side and rows behind each other, and the metres between them.
const GRID: [usize; 2] = [4, 3];
const ARMS: usize = GRID[0] * GRID[1];
const SPACING: Real = 1.9;
const DOFS: usize = 7;
const LENGTHS: [Real; DOFS] = [0.28, 0.30, 0.25, 0.25, 0.20, 0.16, 0.12];
const AXES: [Vec3; DOFS] = [
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
];
/// Height of the first joint (m) and the joint angles every run starts from (rad).
const SHOULDER: Real = 0.5;
const HOME: [Real; DOFS] = [0.0, -0.45, 0.0, 1.05, 0.0, 0.55, 0.0];
const MAX_POS_DELTA: Real = 0.06;
/// Physics steps per control step, and the control steps in a second at 240 physics steps.
const DECIMATION: usize = 4;
const CONTROL_RATE: usize = 240 / DECIMATION;
/// Control steps after which a run is over: 3 s.
const LONGEST_RUN: usize = 3 * CONTROL_RATE;
/// Distance to the target at which a run has reached it (m).
const REACHED: Real = 0.025;
/// Time in which the restart colour fades back (s).
const FADE: f64 = 0.3;
const SECONDS: usize = 12;
/// Runs every arm finishes in the video even when each one takes its longest time.
const RUNS_AT_LONGEST: usize = SECONDS * CONTROL_RATE / LONGEST_RUN;
/// Control steps after a restart at which the other arms are compared.
const COMPARED_AFTER: [usize; 2] = [1, 61];

const VIEW: draw::Camera = camera([0.35, 0.35, 0.2], 7.8, 0.10, 0.45);
const PAINT: [Color32; 4] = [
    palette::AMBER,
    palette::VIOLET,
    palette::CORAL,
    palette::TEAL,
];
const GREEN: Color32 = Color32::from_rgb(52, 196, 92);
const ABOUT: &str =
    "Twelve arms practise on their own. When one is done, only that one starts again.";

/// What a restart does wrongly to the next arm.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    None,
    /// The next arm goes back to its start too.
    PoseOfTheNext,
    /// The next arm skips a target in its own row.
    TargetsOfTheNext,
}

/// Where arm `w` stands (m).
fn place(w: usize) -> Vec3 {
    let centred = |i: usize, n: usize| (i as Real - 0.5 * (n - 1) as Real) * SPACING;
    Vec3::new(
        centred(w % GRID[0], GRID[0]),
        -centred(w / GRID[0], GRID[1]),
        0.0,
    )
}

/// Target number `run` of arm `w`, relative to its foot: where the hand is at joint angles from
/// the arm's own stretch of a Halton sequence.
fn target(w: usize, run: usize) -> Vec3 {
    let mut p = Vec3::Z * SHOULDER;
    let mut turn = Quat::IDENTITY;
    for (d, prime) in [2, 3, 5, 7, 11, 13, 17].into_iter().enumerate() {
        let span = if d % 2 == 0 { 0.7 } else { 0.55 };
        let share = halton((97 * w + run + 1) as u32, prime);
        turn *= Quat::from_axis_angle(AXES[d], HOME[d] + (2.0 * share - 1.0) * span);
        if d + 1 < DOFS {
            p += turn * Vec3::X * LENGTHS[d];
        }
    }
    p
}

fn environment(use_gpu: bool) -> Result<(VectorizedArmEnv, String)> {
    let cfg = ArmEnvConfig {
        num_envs: ARMS,
        dt: 1.0 / (CONTROL_RATE * DECIMATION) as Real,
        control_decimation: DECIMATION,
        max_episode_steps: LONGEST_RUN as u32,
        success_threshold: REACHED,
        action_mode: ArmActionMode::CartesianDeltaPose {
            max_pos_delta: MAX_POS_DELTA,
            max_rot_delta: 0.15,
            control_orientation: false,
        },
        ..Default::default()
    };
    if use_gpu && let Ok(engine) = Engine::new_gpu() {
        let engine = crate::harness::gpu::cached(engine)?;
        let name = engine.adapter_info().map(|i| i.name.clone());
        if let Ok(env) = VectorizedArmEnv::new_gpu(engine, cfg.clone()) {
            return Ok((env, name.unwrap_or_else(|| "graphics card".into())));
        }
    }
    Ok((VectorizedArmEnv::new_cpu(cfg)?, "processor".into()))
}

/// The arms, the place of each in its own row of targets, and the score.
struct Practice {
    env: VectorizedArmEnv,
    device: String,
    fault: Fault,
    /// Targets each arm has used up, and runs it has finished.
    row: [usize; ARMS],
    runs: [usize; ARMS],
    reached: usize,
    /// Seconds since each arm's last restart, and whether the run before it reached its target.
    since: [f64; ARMS],
    last: [Option<bool>; ARMS],
}

impl Practice {
    fn new(use_gpu: bool, fault: Fault) -> Result<Self> {
        let (mut env, device) = environment(use_gpu)?;
        env.set_goals(&std::array::from_fn::<_, ARMS, _>(|w| target(w, 0)))?;
        Ok(Self {
            env,
            device,
            fault,
            row: [0; ARMS],
            runs: [0; ARMS],
            reached: 0,
            since: [f64::INFINITY; ARMS],
            last: [None; ARMS],
        })
    }

    fn finished(&self) -> usize {
        self.runs.iter().sum()
    }

    /// One control step: every hand moves straight towards its target. Arms whose run is over
    /// start again, except `held`; returns which did.
    fn step(&mut self, held: Option<usize>) -> Result<[bool; ARMS]> {
        let width = self.env.obs_dim();
        let actions: Vec<f32> = self
            .env
            .observe()?
            .chunks(width)
            .flat_map(|o| &o[width - 3..])
            .map(|&d| (Real::from(d) / MAX_POS_DELTA).clamp(-1.0, 1.0) as f32)
            .collect();
        let out = self.env.step(&actions)?;
        let over: [bool; ARMS] = std::array::from_fn(|w| out.dones[w] && held != Some(w));
        let mut again = over;
        for w in (0..ARMS).filter(|&w| over[w]) {
            let hit = Real::from(out.ee_err[w]) <= REACHED;
            self.runs[w] += 1;
            self.row[w] += 1;
            self.reached += usize::from(hit);
            self.last[w] = Some(hit);
            let next = (w + 1) % ARMS;
            again[next] |= self.fault == Fault::PoseOfTheNext;
            self.row[next] += usize::from(self.fault == Fault::TargetsOfTheNext);
        }
        self.restart(&again)?;
        for w in 0..ARMS {
            self.since[w] = if over[w] {
                0.0
            } else {
                self.since[w] + 1.0 / CONTROL_RATE as f64
            };
        }
        Ok(over)
    }

    /// Put the arms in `again` back to their start and give them the next target of their row.
    fn restart(&mut self, again: &[bool; ARMS]) -> Result<()> {
        self.env.reset_masked(again)?;
        let mut goals = self.env.goals().to_vec();
        for w in (0..ARMS).filter(|&w| again[w]) {
            goals[w] = target(w, self.row[w]);
        }
        Ok(self.env.set_goals(&goals)?)
    }

    /// Everything arm `w` carries from step to step, as bits.
    fn carried(&self, w: usize) -> Result<Vec<u64>> {
        let state = self.env.state();
        let joints = w * DOFS..(w + 1) * DOFS;
        let mut out = vec![self.row[w] as u64];
        out.extend(
            state.joint_q.host()?[joints.clone()]
                .iter()
                .map(|v| v.to_bits()),
        );
        out.extend(
            state.joint_qd.host()?[joints.clone()]
                .iter()
                .map(|v| v.to_bits()),
        );
        for pose in &state.body_q.host()?[joints] {
            out.extend(pose.position.to_array().map(f64::to_bits));
            out.extend(pose.rotation.to_array().map(f64::to_bits));
        }
        out.extend(self.env.goals()[w].to_array().map(f64::to_bits));
        Ok(out)
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(studio::tile::ROBOT);
        let Ok(poses) = self.env.state().body_q.host() else {
            return;
        };
        for (w, links) in poses.chunks(DOFS).enumerate() {
            let left = (1.0 - self.since[w] / FADE).clamp(0.0, 1.0);
            let fresh = left * left * (3.0 - 2.0 * left);
            let calm = palette::mix(palette::IVORY, palette::SKY, 0.45);
            let tint = |c| palette::mix(c, calm, fresh);
            let paint = PAINT[(w + w / GRID[0]) % PAINT.len()];
            let mat = match self.last[w] {
                Some(true) => palette::mix(palette::IVORY, GREEN, 0.55),
                Some(false) => palette::mix(palette::IVORY, palette::BRICK, 0.55),
                None => palette::mix(palette::IVORY, palette::STEEL, 0.3),
            };
            let at = |p: Vec3| z_up(place(w) + p);
            canvas.cylinder(at(Vec3::ZERO), at(Vec3::Z * 0.015), 0.34, mat);
            canvas.cylinder(
                at(Vec3::Z * 0.015),
                at(Vec3::Z * 0.06),
                0.15,
                palette::GRAPHITE,
            );
            canvas.cylinder(
                at(Vec3::Z * 0.06),
                at(Vec3::Z * (SHOULDER - 0.06)),
                0.075,
                tint(palette::IVORY),
            );
            for d in 0..DOFS - 1 {
                let r = 0.062 - 0.005 * d as Real;
                let color = if d % 2 == 0 { paint } else { palette::IVORY };
                let (a, b) = (links[d].position, links[d + 1].position);
                canvas.capsule(at(a), at(b), r, tint(color));
                let hinge = links[d].rotation * AXES[d] * (1.12 * r);
                canvas.cylinder(at(a - hinge), at(a + hinge), 0.8 * r, palette::GRAPHITE);
            }
            let hand = links[DOFS - 1];
            for side in [-1.0, 1.0] {
                let finger = |x: Real| hand.transform_point(Vec3::new(x, 0.0, 0.052 * side));
                canvas.capsule(
                    at(finger(-0.06)),
                    at(finger(0.045)),
                    0.011,
                    palette::GRAPHITE,
                );
            }
            canvas.ball(at(self.env.goals()[w]), 0.036, paint);
        }
    }
}

struct Window {
    practice: Practice,
    use_gpu: bool,
    paused: bool,
    steps_per_frame: usize,
    step_ms: f64,
    camera: draw::Camera,
}

impl Window {
    fn new(use_gpu: bool) -> Result<Self> {
        Ok(Self {
            practice: Practice::new(use_gpu, Fault::None)?,
            use_gpu,
            paused: false,
            steps_per_frame: 1,
            step_ms: 0.0,
            camera: VIEW,
        })
    }

    fn step(&mut self) -> Result<()> {
        let start = Instant::now();
        for _ in 0..self.steps_per_frame {
            self.practice.step(None)?;
        }
        self.step_ms = start.elapsed().as_secs_f64() * 1e3 / self.steps_per_frame as f64;
        Ok(())
    }

    fn paint_view(&mut self, ui: &mut egui::Ui) {
        let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::drag());
        let rect = response.rect;
        let delta = ui.input(|i| i.pointer.delta());
        if response.dragged_by(egui::PointerButton::Primary) {
            self.camera.yaw -= f64::from(delta.x) * 0.006;
            self.camera.pitch = (self.camera.pitch + f64::from(delta.y) * 0.006).clamp(0.08, 1.44);
        }
        if response.dragged_by(egui::PointerButton::Secondary) {
            let (_, ray) = self.camera.ray(rect.center(), rect);
            let right = Vec3::Y.cross(-ray).normalize();
            let up = (-ray).cross(right);
            let s = self.camera.distance * 0.0014;
            self.camera.target += up * (f64::from(delta.y) * s) - right * (f64::from(delta.x) * s);
        }
        if response.hovered() {
            let scroll = f64::from(ui.input(|i| i.smooth_scroll_delta.y));
            self.camera.distance =
                (self.camera.distance * (-scroll * 0.0022).exp()).clamp(2.0, 40.0);
        }
        let mut canvas = Canvas::default();
        self.practice.draw(&mut canvas);
        studio::paint(&painter, &self.camera, rect, canvas.triangles);
    }

    fn paint_panel(&mut self, ctx: &egui::Context) -> Result<()> {
        let mut outcome = Ok(());
        egui::Area::new(egui::Id::new("arm_swarm_panel"))
            .fixed_pos(egui::pos2(16.0, 16.0))
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(Color32::from_rgb(250, 250, 252))
                    .stroke(Stroke::new(1.0_f32, palette::STEEL))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.visuals_mut().override_text_color = Some(palette::GRAPHITE);
                        ui.set_width(270.0);
                        ui.label(RichText::new("Twelve arms practise").strong().size(16.0));
                        ui.label(format!("stepped on: {}", self.practice.device));
                        ui.separator();
                        let done = self.practice.finished();
                        ui.label(format!("runs finished: {done}"));
                        ui.label(format!("reached the target: {}", self.practice.reached));
                        ui.label(format!("ran out of time: {}", done - self.practice.reached));
                        ui.label(format!("one step: {:.2} ms", self.step_ms));
                        ui.separator();
                        ui.checkbox(&mut self.paused, "Pause");
                        ui.add(
                            egui::Slider::new(&mut self.steps_per_frame, 1..=8)
                                .text("steps a picture"),
                        );
                        if ui
                            .checkbox(&mut self.use_gpu, "Use the graphics card")
                            .changed()
                        {
                            outcome = Practice::new(self.use_gpu, Fault::None)
                                .map(|practice| self.practice = practice);
                        }
                    });
            });
        outcome
    }
}

impl eframe::App for Window {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if !self.paused {
            self.step().expect("arm step");
        }
        let ctx = ui.ctx().clone();
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show_inside(ui, |ui| self.paint_view(ui));
        self.paint_panel(&ctx).expect("arm restart");
        ctx.request_repaint();
    }
}

pub fn main(_args: Vec<String>) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1400.0, 880.0]),
        renderer: eframe::Renderer::Wgpu,
        multisampling: 4,
        depth_buffer: 24,
        ..Default::default()
    };
    eframe::run_native(
        "Molla | Twelve arms practise on their own",
        options,
        Box::new(|creation| {
            let render = creation
                .wgpu_render_state
                .as_ref()
                .expect("wgpu render state");
            studio::initialize(render);
            Ok(Box::new(Window::new(true).map_err(|e| e.to_string())?))
        }),
    )?;
    Ok(())
}

pub const APP: crate::catalog::App = crate::catalog::App {
    name: "arm_swarm",
    about: ABOUT,
    main,
    scene: Some(&SPEC),
    verify: None,
    record: None,
};

const SPEC: Spec = Spec {
    name: "arm_swarm",
    about: ABOUT,
    look_for: "each hand goes to the ball between its fingers; that arm alone then jumps back to its start, pale for a moment, and gets a new ball, while the others carry on; the mat under it turns green when the ball was reached and red when time ran out.",
    view: View::Fixed(VIEW),
    seconds: SECONDS as f64,
    limits: Limits::DEFAULT,
    gpu: false,
    build: || Ok(Box::new(Arms::new(Fault::None)?)),
};

/// A second run in which `arm` does not start again, compared after that restart.
struct Held {
    practice: Practice,
    arm: usize,
    restarted: Option<usize>,
}

/// The practising arms, and one held run for the first restart of every arm.
struct Arms {
    practice: Practice,
    held: Vec<Held>,
    steps: usize,
    compared: usize,
    changed: usize,
}

impl Arms {
    fn new(fault: Fault) -> Result<Self> {
        let held = (0..ARMS).map(|arm| -> Result<Held> {
            Ok(Held {
                practice: Practice::new(false, fault)?,
                arm,
                restarted: None,
            })
        });
        Ok(Self {
            practice: Practice::new(false, fault)?,
            held: held.collect::<Result<_>>()?,
            steps: 0,
            compared: 0,
            changed: 0,
        })
    }

    fn control_step(&mut self) -> Result<()> {
        let again = self.practice.step(None)?;
        for held in &mut self.held {
            held.practice.step(Some(held.arm))?;
            if held.restarted.is_none() && again[held.arm] {
                held.restarted = Some(self.steps);
            }
            let Some(after) = held.restarted.map(|s| self.steps - s) else {
                continue;
            };
            if COMPARED_AFTER.contains(&after) {
                self.compared += 1;
                for w in (0..ARMS).filter(|&w| w != held.arm) {
                    let pairs = self.practice.carried(w)?.into_iter();
                    let other = held.practice.carried(w)?;
                    self.changed += pairs.zip(other).filter(|(a, b)| a != b).count();
                }
            }
        }
        let (steps, last) = (self.steps, COMPARED_AFTER[1]);
        self.held
            .retain(|h| h.restarted.is_none_or(|s| steps - s < last));
        self.steps += 1;
        Ok(())
    }
}

impl Scene for Arms {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt * CONTROL_RATE as f64).round().max(1.0) as usize {
            self.control_step()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.practice.draw(canvas);
        let done = self.practice.finished();
        canvas.text(format!("runs finished: {done}"));
        canvas.text(format!("reached the target: {}", self.practice.reached));
        canvas.text(format!("ran out of time: {}", done - self.practice.reached));
    }

    fn sample(&self) -> Result<Sample> {
        let poses = self.practice.env.state().body_q.host()?;
        Ok(Sample {
            finite: poses
                .iter()
                .all(|q| q.position.is_finite() && q.rotation.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let done = self.practice.finished();
        let share = 100.0 * self.practice.reached as f64 / done.max(1) as f64;
        let fewest = self.practice.runs.iter().copied().min().unwrap_or(0);
        let runs = RUNS_AT_LONGEST as f64;
        let compared = (ARMS * COMPARED_AFTER.len()) as f64;
        vec![
            Check::at_least("runs finished", done as f64, ARMS as f64 * runs, ""),
            Check::at_least("fewest runs finished by one arm", fewest as f64, runs, ""),
            Check::at_least("runs that reached the target", share, 90.0, "%"),
            Check::at_least("restarts compared", self.compared as f64, compared, ""),
            Check::at_most(
                "numbers of the other arms a restart changes",
                self.changed as f64,
                0.0,
                "",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Names of the checks that fail over the whole length with `fault`.
    fn failing(fault: Fault) -> Vec<String> {
        let mut arms = Arms::new(fault).unwrap();
        for _ in 0..SECONDS * CONTROL_RATE {
            arms.control_step().unwrap();
        }
        let checks = arms.checks();
        for check in &checks {
            eprintln!("{fault:?}: {}", check.line());
        }
        let red = checks.iter().filter(|c| !c.pass());
        red.map(|c| c.name.clone()).collect()
    }

    #[test]
    fn a_restart_leaves_the_other_arms_alone_and_both_faults_are_seen() {
        assert!(failing(Fault::None).is_empty());
        for fault in [Fault::PoseOfTheNext, Fault::TargetsOfTheNext] {
            let red = failing(fault);
            assert!(
                red.iter().any(|r| r.starts_with("numbers of")),
                "{fault:?}: {red:?}"
            );
        }
    }
}
