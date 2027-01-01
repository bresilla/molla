//! Stepping a scene for verification and for video.

use super::checks::{Check, Monitor, Sample};
use super::follow::{CameraPath, Operator};
use super::framing::{Shot, Subject, Tally};
use super::holds::Holds;
use super::look::{self, Canvas, Caption, Moment, Studio};
use super::{Result, Spec};
use crate::render::draw::Camera;
use crate::render::video_capture::{Capture, FPS};
use eframe::egui;
use molla_math::Vec3;
use molla_solvers::RowTotals;
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Default budget for stepping one scene run (s): process CPU time, or wall time for GPU
/// scenes, counted from the moment the scene's build returns.
pub const BUDGET: f64 = 300.0;

/// Default budget of a scene's build (s): process CPU time, or wall time for GPU scenes, cold
/// pipeline compiles included.
pub const BUILD_BUDGET: f64 = 600.0;

/// Default wall time a CPU-budgeted run may take, as a multiple of its budget, before it halts
/// even though its CPU time is under budget (a run blocked without computing).
pub const BACKSTOP: f64 = 10.0;

/// Longest single wait for the stepping thread before the budget is looked at again (s).
const POLL: f64 = 0.05;

/// Longest wait, once a run ends, for the stepping thread to finish its frame and drop the
/// scene (s).
const STOP_GRACE: f64 = 60.0;

/// CPU time of this process over all its threads (s).
pub fn cpu_seconds() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime only writes the timespec behind this valid pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) };
    t.tv_sec as f64 + 1e-9 * t.tv_nsec as f64
}

/// Result of one full run of a scene.
pub struct Outcome {
    pub frames: usize,
    pub seconds: f64,
    /// Process CPU time spent building the scene (s).
    pub build_cpu: f64,
    pub build_wall: f64,
    /// Process CPU time spent stepping the scene, after its build (s).
    pub cpu: f64,
    pub wall: f64,
    pub halted: Option<String>,
    /// Whether the hold ended before the run: its state is written, and the scene not yet checked.
    pub held: bool,
    pub checks: Vec<Check>,
    /// Line about the constraint solves of a rigid world.
    pub solves: Option<String>,
    /// Samples for the left and the right ear.
    pub sound: Vec<[f32; 2]>,
}

impl Outcome {
    /// Writes the sound as a WAV file of 16 bits.
    pub fn write_sound(&self, path: &Path) -> Result<()> {
        let rate = crate::engines::sound::RATE;
        let bytes = 4 * self.sound.len() as u32;
        let mut file = b"RIFF".to_vec();
        file.extend((36 + bytes).to_le_bytes());
        file.extend(b"WAVEfmt ");
        file.extend(16_u32.to_le_bytes());
        file.extend([1_u16, 2].map(u16::to_le_bytes).concat());
        file.extend([rate, 4 * rate].map(u32::to_le_bytes).concat());
        file.extend([4_u16, 16].map(u16::to_le_bytes).concat());
        file.extend(b"data");
        file.extend(bytes.to_le_bytes());
        for v in self.sound.iter().flatten() {
            file.extend(((32767.0 * v) as i16).to_le_bytes());
        }
        std::fs::write(path, file)?;
        Ok(())
    }

    pub fn pass(&self) -> bool {
        self.checks.iter().all(Check::pass)
    }

    /// An error naming the halt or the failed checks, unless the run finished and passed.
    pub fn verdict(&self, name: &str) -> Result<()> {
        if let Some(reason) = &self.halted {
            return Err(format!("{name} halted: {reason}").into());
        }
        if self.pass() {
            return Ok(());
        }
        let failed = self.checks.iter().filter(|check| !check.pass());
        let lines: Vec<_> = failed
            .map(|check| check.line().trim().to_string())
            .collect();
        Err(format!("{name} failed: {}", lines.join("; ")).into())
    }

    pub fn print(&self, name: &str) {
        println!(
            "{name:<18} {}  ({:.2} s simulated, {} frames, {:.1} s CPU, {:.1} s wall)",
            if self.pass() { "PASS" } else { "FAIL" },
            self.seconds,
            self.frames,
            self.cpu,
            self.wall
        );
        println!(
            "    build {:.1} s CPU, {:.1} s wall",
            self.build_cpu, self.build_wall
        );
        if self.held {
            println!(
                "    HELD after {} frames, to go on; the scene is not checked yet",
                self.frames
            );
        }
        if let Some(reason) = &self.halted {
            println!("    halted: {reason}");
        }
        for check in &self.checks {
            println!("    {}", check.line());
        }
        if let Some(solves) = &self.solves {
            println!("    solver: {solves}");
        }
    }
}

/// Video frames for which panels and values stay the same under an afterglow.
const HELD: usize = 6;

/// What the stepping thread reports to the run.
enum Event {
    Built,
    /// Frames shown and time simulated by the holds before this one.
    Resumed(usize, f64),
    /// The hold is over and the state written.
    Held,
    Frame {
        canvas: Option<Box<Canvas>>,
        sample: Sample,
        simulated: f64,
        /// Simulated time shown in the picture, and whether the video frame is complete.
        clock: f64,
        last: bool,
    },
    Halted(String),
    /// Checks, constraint solves and the sound of the film.
    Checks(Vec<Check>, Option<RowTotals>, Vec<[f32; 2]>),
    Failed(String),
}

/// Build and step the scene on its own thread, sending one event per frame.
fn worker(
    spec: &Spec,
    frames: usize,
    draw: bool,
    holds: Option<Holds>,
    stop: Arc<AtomicBool>,
    tx: SyncSender<Event>,
) {
    let _save = super::gpu::SaveOnDrop;
    let dt = 1.0 / f64::from(FPS);
    let mut scene = match (spec.build)() {
        Ok(scene) => scene,
        Err(error) => {
            let _ = tx.send(Event::Failed(error.to_string()));
            return;
        }
    };
    if stop.load(Ordering::Relaxed) || tx.send(Event::Built).is_err() {
        return;
    }
    let resumed = holds.as_ref().map(|h| h.resume(scene.as_mut()));
    let (begin, mut simulated) = match resumed.transpose() {
        Ok(place) => place.unwrap_or_default(),
        Err(error) => {
            let _ = tx.send(Event::Failed(error.to_string()));
            return;
        }
    };
    if tx.send(Event::Resumed(begin, simulated)).is_err() {
        return;
    }
    let mut ends = Vec::new();
    let mut shown: Option<(Vec<String>, Vec<super::panel::Panel>)> = None;
    'film: for i in begin..frames {
        let (count, dt) = match i {
            0 => (1, 0.0),
            _ => {
                let count = scene.moments().max(1);
                (count, dt / scene.slowdown() / count as f64)
            }
        };
        let mut clock = simulated;
        let afterglow = scene.afterglow();
        if afterglow <= 0.0 || i % HELD == 0 {
            shown = None;
        }
        for index in 0..count {
            if i > 0 {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                if let Err(error) = scene.step(dt) {
                    let reason = format!("step error at t = {simulated:.3} s: {error}");
                    let _ = tx.send(Event::Halted(reason));
                    break 'film;
                }
                simulated += dt;
            }
            if index == 0 {
                clock = simulated;
            }
            let sample = match scene.sample() {
                Ok(sample) => sample,
                Err(error) => {
                    let _ = tx.send(Event::Failed(error.to_string()));
                    return;
                }
            };
            let moment = Moment { index, count };
            let canvas = draw.then(|| {
                let mut canvas = Canvas {
                    moment,
                    afterglow,
                    repeats: shown.is_some(),
                    ..Default::default()
                };
                scene.draw(&mut canvas);
                if count > 1 || afterglow > 0.0 {
                    let (hud, panels) =
                        shown.get_or_insert_with(|| (canvas.hud.clone(), canvas.panels.clone()));
                    canvas.hud = hud.clone();
                    canvas.panels = panels.clone();
                }
                Box::new(canvas)
            });
            let event = Event::Frame {
                canvas,
                sample,
                simulated,
                clock,
                last: moment.last(),
            };
            if tx.send(event).is_err() {
                return;
            }
        }
        ends.push(simulated);
        let shown = i + 1;
        if let Some(holds) = holds.as_ref().filter(|h| shown < frames && h.over()) {
            let _ = tx.send(match holds.save(scene.as_ref(), shown, simulated) {
                Ok(()) => Event::Held,
                Err(error) => Event::Failed(error.to_string()),
            });
            return;
        }
    }
    let _ = tx.send(Event::Checks(
        scene.checks(),
        scene.rows(),
        scene.sound(&ends),
    ));
}

/// The stepping thread of one run and the channel it reports on.
struct Stepper {
    stop: Arc<AtomicBool>,
    rx: Receiver<Event>,
    thread: Option<JoinHandle<()>>,
}

impl Stepper {
    /// Stop the thread after its current frame, discard what it still sends, and join it once
    /// it has dropped the scene. False when it is still running after `grace` seconds.
    fn finish(&mut self, grace: f64) -> bool {
        self.stop.store(true, Ordering::Relaxed);
        let Some(thread) = self.thread.take() else {
            return true;
        };
        let until = Instant::now() + Duration::from_secs_f64(grace);
        loop {
            match self
                .rx
                .recv_timeout(until.saturating_duration_since(Instant::now()))
            {
                Ok(_) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    let _ = thread.join();
                    return true;
                }
                Err(RecvTimeoutError::Timeout) => {
                    self.thread = Some(thread);
                    return false;
                }
            }
        }
    }
}

impl Drop for Stepper {
    fn drop(&mut self) {
        self.finish(STOP_GRACE);
    }
}

/// Step `spec` for `seconds` of video, calling `frame` with each frame's canvas, its time in the
/// video and the simulated time, which falls behind it in slow motion.
///
/// A step error or a spent budget halts the simulation: the remaining frames repeat the last
/// state and the run fails the "simulated time completed" check, whose target counts every
/// missing frame. The budget counts process CPU time, so box load does not change the result;
/// GPU scenes count wall time, which also covers their GPU waits. A CPU-budgeted run still halts
/// after `spec.limits.backstop` budgets of wall.
/// These clocks start when the scene's build returns; the build has its own budget,
/// `spec.limits.build_budget`, on the same kind of clock, and a build past it fails the run
/// before the first frame.
/// However the run ends, it returns once the stepping thread has finished its frame and
/// dropped the scene, waiting at most [`STOP_GRACE`].
fn drive(
    spec: &'static Spec,
    seconds: f64,
    budget: f64,
    frame: impl FnMut(Canvas, f64, f64) -> Result<()>,
    draw: bool,
) -> Result<Outcome> {
    drive_hold(spec, seconds, budget, frame, draw, Holds::asked()?)
}

/// [`drive`] in one of several `holds`, if there are any.
fn drive_hold(
    spec: &'static Spec,
    seconds: f64,
    budget: f64,
    mut frame: impl FnMut(Canvas, f64, f64) -> Result<()>,
    draw: bool,
    holds: Option<Holds>,
) -> Result<Outcome> {
    let launched = (Instant::now(), cpu_seconds());
    let since =
        |(start, cpu0): (Instant, f64)| (cpu_seconds() - cpu0, start.elapsed().as_secs_f64());
    let mut build: Option<(f64, f64)> = None;
    let mut stepping: Option<(Instant, f64)> = None;
    let dt = 1.0 / f64::from(FPS);
    let frames = (seconds * f64::from(FPS)).round() as usize;
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::sync_channel(4);
    let flag = stop.clone();
    let thread = std::thread::Builder::new()
        .name(format!("example {}", spec.name))
        .spawn(move || worker(spec, frames, draw, holds, flag, tx))?;
    let mut stepper = Stepper {
        stop,
        rx,
        thread: Some(thread),
    };
    let mut monitor = Monitor::default();
    let mut halted: Option<String> = None;
    let mut simulated = 0.0;
    let mut shown = 0;
    let mut last: Option<Box<Canvas>> = None;
    let mut held = false;
    let mut scene_checks = None;
    let mut rows = None;
    let mut sound = Vec::new();
    loop {
        let (phase, budget, (cpu, wall)) = match stepping {
            None => ("build ", spec.limits.build_budget, since(launched)),
            Some(from) => ("", budget, since(from)),
        };
        let (clock, used, backstop) = if spec.gpu {
            ("wall", wall, budget)
        } else {
            ("CPU", cpu, spec.limits.backstop * budget)
        };
        let limit = if used >= budget {
            Some(format!("{clock} {phase}budget {budget:.0} s"))
        } else if wall >= backstop {
            Some(format!("wall {phase}backstop {backstop:.0} s"))
        } else {
            None
        };
        let left = (budget - used).min(backstop - wall);
        if let Some(limit) = limit {
            halted = Some(match stepping {
                None => format!("{limit} spent before the first frame"),
                Some(_) => format!("{limit} spent at t = {simulated:.3} s"),
            });
            break;
        }
        match stepper
            .rx
            .recv_timeout(Duration::from_secs_f64(left.clamp(0.0, POLL)))
        {
            Ok(Event::Built) => {
                build = Some(since(launched));
                stepping = Some((Instant::now(), cpu_seconds()));
            }
            Ok(Event::Frame {
                canvas,
                sample,
                simulated: time,
                clock,
                last: complete,
            }) => {
                monitor.record(&sample);
                simulated = time;
                if let Some(canvas) = canvas {
                    frame(canvas.duplicate(), shown as f64 * dt, clock)?;
                    last = Some(canvas);
                }
                shown += usize::from(complete);
            }
            Ok(Event::Resumed(frames, time)) => (shown, simulated) = (frames, time),
            Ok(Event::Held) => {
                held = true;
                break;
            }
            Ok(Event::Halted(reason)) => halted = Some(reason),
            Ok(Event::Checks(checks, solved, track)) => {
                (scene_checks, rows, sound) = (Some(checks), solved, track);
                break;
            }
            Ok(Event::Failed(error)) => return Err(error.into()),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                halted.get_or_insert_with(|| "stepping thread stopped without results".into());
                break;
            }
        }
    }
    let (build_cpu, build_wall) = build.unwrap_or_else(|| since(launched));
    let (cpu, wall) = stepping.map_or((0.0, 0.0), since);
    if !stepper.finish(STOP_GRACE) {
        let note = format!("stepping thread still running {STOP_GRACE:.0} s after the run ended");
        halted = Some(match halted {
            Some(reason) => format!("{reason}; {note}"),
            None => note,
        });
    }
    if let (Some(reason), Some(last)) = (&halted, &last) {
        for i in shown..frames {
            let mut canvas = last.duplicate();
            canvas.moment = Moment::default();
            canvas.text(format!("HALTED: {reason}"));
            frame(canvas, i as f64 * dt, simulated)?;
        }
    }
    let frames = if held { shown } else { frames };
    let target = simulated + frames.saturating_sub(shown) as f64 * dt;
    let mut checks = vec![Check::at_least(
        "simulated time completed",
        simulated,
        target - 1e-9,
        "s",
    )];
    checks.extend(monitor.checks());
    if build.is_none() {
        checks.push(Check::at_least("build finished in budget", 0.0, 1.0, ""));
    }
    match scene_checks {
        Some(scene_checks) => checks.extend(scene_checks),
        None if held => {}
        None => checks.push(Check::at_least("scene checks evaluated", 0.0, 1.0, "")),
    }
    let solves = rows.filter(|rows| rows.steps > 0).map(|rows| {
        let (held, line) = super::checks::solves(&rows);
        checks.extend(held);
        line
    });
    Ok(Outcome {
        frames,
        seconds: simulated,
        build_cpu,
        build_wall,
        cpu,
        wall,
        halted,
        held,
        checks,
        solves,
        sound,
    })
}

pub fn verify(spec: &'static Spec, seconds: f64, budget: f64) -> Result<Outcome> {
    drive(spec, seconds, budget, |_, _, _| Ok(()), false)
}

/// Light and tiles of a run of `seconds`, set up for the middle of the scene view's path, or for
/// the camera of its first `canvas` when the scene moves the camera itself.
fn setup(spec: &Spec, canvas: &Canvas, seconds: f64) -> Studio {
    let camera = canvas.camera.unwrap_or_else(|| spec.view.at(0.5 * seconds));
    Studio::for_view(&camera)
}

/// Render one frame into `capture` and measure its framing.
fn render(
    capture: &mut Capture,
    caption: &mut Caption,
    camera: &Camera,
    canvas: Canvas,
    time: f64,
    setup: Studio,
    still: Option<&Path>,
) -> Result<Option<Shot>> {
    // The first moment stands for the framing of the whole video frame.
    let first = canvas.moment.index == 0;
    let subject = first.then(|| Subject::of(camera, &canvas));
    let hero = first.then(|| Subject::hero(camera, &canvas)).flatten();
    let sharp = RefCell::default();
    let complete = canvas.moment.last().then_some(canvas.afterglow);
    let [w, h] = [1920.0, 1080.0];
    let texts = if canvas.panels.is_empty() {
        egui::Rect::from_min_max(egui::pos2(w - 320.0, h - 60.0), egui::pos2(w, h))
    } else {
        egui::Rect::from_min_max(egui::pos2(0.5 * w, 0.0), egui::pos2(w, h))
    };
    let mut canvas = Some(canvas);
    capture.expose(
        |ui| {
            let canvas = canvas.take().unwrap_or_default();
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show_inside(ui, |ui| {
                    let mut boxes = look::paint(ui, caption, camera, canvas, time, setup);
                    boxes.push(texts);
                    sharp.replace(boxes);
                });
        },
        still,
        complete,
        &sharp,
    )?;
    let mut boxes = sharp.into_inner();
    boxes.pop();
    Ok(subject.map(|subject| Shot {
        all: subject.framing(&boxes),
        hero: hero.map(|hero| hero.framing(&boxes)),
    }))
}

/// Camera while a video frame is exposed: it moves along with what it follows, nothing else.
#[derive(Default)]
struct Shutter(Option<(Camera, Option<Vec3>)>);

impl Shutter {
    /// Camera of a moment; the first of each frame takes the one of `next`.
    fn camera(&mut self, canvas: &Canvas, next: impl FnOnce() -> Camera) -> Camera {
        if let (Some((mut camera, from)), 1..) = (self.0, canvas.moment.index) {
            if let (Some(from), Some(to)) = (from, canvas.focus) {
                camera.target += to - from;
            }
            return camera;
        }
        let camera = next();
        self.0 = Some((camera, canvas.focus));
        camera
    }
}

/// One drawn frame, its time in the video and the time its clock shows.
type Drawn = (Canvas, f64, f64);

/// Passes frames on in order. The first waits for the second, shows its panels when it has
/// none itself and keeps room for its values, so the picture is laid out the same from the start.
#[derive(Default)]
struct Lead {
    first: Option<Drawn>,
    begun: bool,
}

impl Lead {
    fn pass(
        &mut self,
        frame: Drawn,
        shoot: &mut impl FnMut(Canvas, f64, f64) -> Result<()>,
    ) -> Result<()> {
        if !self.begun {
            self.begun = true;
            self.first = Some(frame);
            return Ok(());
        }
        if let Some((first, ..)) = &mut self.first {
            if first.panels.is_empty() {
                first.panels = frame.0.panels.clone();
            }
            first.reserve(frame.0.hud.clone());
        }
        self.finish(shoot)?;
        shoot(frame.0, frame.1, frame.2)
    }

    /// Hand on the first frame if it still waits.
    fn finish(&mut self, shoot: &mut impl FnMut(Canvas, f64, f64) -> Result<()>) -> Result<()> {
        match self.first.take() {
            Some((canvas, time, clock)) => shoot(canvas, time, clock),
            None => Ok(()),
        }
    }
}

/// Sizes of the value panel over a recording, each with the time from which it held.
#[derive(Default)]
struct PanelSizes(Vec<(f64, [f32; 2])>);

impl PanelSizes {
    fn add(&mut self, time: f64, size: [f32; 2]) {
        if self.0.last().is_none_or(|(_, last)| *last != size) {
            self.0.push((time, size));
        }
    }

    /// When and to what width and height the panel grew, if it did.
    fn report(&self) -> Option<String> {
        let times: Vec<String> = self
            .0
            .iter()
            .skip(1)
            .map(|(t, [w, h])| format!("at {t:.2} s to {w:.0} x {h:.0} px"))
            .collect();
        (!times.is_empty()).then(|| {
            format!(
                "VALUE PANEL grows {}; reserve its longest lines",
                times.join(", ")
            )
        })
    }
}

/// Lays the sound of a run under its film, which starts at the time `from`. Fails when the track
/// is silent or the film ends up without one.
fn lay_sound(path: &Path, outcome: &Outcome, from: f64) -> Result<()> {
    let peak = outcome.sound.iter().flatten();
    let peak = peak.fold(0.0_f32, |most, v| most.max(v.abs()));
    if peak < 1e-3 {
        return Err(format!("the sound of {} is silent", path.display()).into());
    }
    let (track, joined) = (path.with_extension("wav"), path.with_extension("sound.mp4"));
    outcome.write_sound(&track)?;
    let status = std::process::Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-y", "-i"])
        .arg(path)
        .args(["-ss", &from.to_string(), "-i"])
        .arg(&track)
        .args(["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac"])
        .args(["-b:a", "160k", "-movflags", "+faststart"])
        .arg(&joined)
        .status()?;
    std::fs::remove_file(track)?;
    if !status.success() {
        return Err(format!("no sound could be laid under {}", path.display()).into());
    }
    std::fs::rename(joined, path)?;
    println!("    sound laid, peak {:.1} dB", 20.0 * peak.log10());
    Ok(())
}

/// Record `spec` to `path` from the time `from` on, the camera `zoom_out` times farther than the scene view, print how
/// much of the picture the subject fills, and write `path.txt` with the description and verify
/// numbers.
pub fn record(
    spec: &'static Spec,
    path: &Path,
    seconds: f64,
    budget: f64,
    from: f64,
    zoom_out: f64,
) -> Result<Outcome> {
    let mut capture = Capture::new_with_title(path, &format!("molla examples | {}", spec.name))?;
    let mut caption = Caption::new(look::plain_title(spec.name), spec.about);
    let mut tally = Tally::default();
    let mut rendering = Duration::ZERO;
    let mut studio = None;
    let mut operator = Operator::default();
    let mut sizes = PanelSizes::default();
    let mut path_seen = CameraPath::new(1.0 / f64::from(FPS));
    let mut shutter = Shutter::default();
    let mut shoot = |canvas: Canvas, time: f64, clock: f64| -> Result<()> {
        // Camera, light and tiles follow the run from its start, also before the film begins.
        let camera = shutter.camera(&canvas, || {
            let camera = operator.camera(spec, &canvas, time, zoom_out);
            path_seen.add_zoomed(&camera, canvas.zoom.unwrap_or(1.0));
            camera
        });
        let setup = *studio.get_or_insert_with(|| setup(spec, &canvas, seconds));
        if time < from {
            return Ok(());
        }
        let start = Instant::now();
        let framing = render(
            &mut capture,
            &mut caption,
            &camera,
            canvas,
            clock,
            setup,
            None,
        )?;
        if let Some(framing) = framing {
            tally.add(time, framing);
            sizes.add(time, caption.panel_size());
        }
        rendering += start.elapsed();
        Ok(())
    };
    let mut lead = Lead::default();
    let outcome = drive(
        spec,
        seconds,
        budget,
        |canvas, time, clock| lead.pass((canvas, time, clock), &mut shoot),
        true,
    )?;
    lead.finish(&mut shoot)?;
    let frames = capture.frames.max(1) as f64;
    let start = Instant::now();
    capture.finish()?;
    println!(
        "    render {:.1} ms per frame, encoder flush {:.1} s",
        1000.0 * rendering.as_secs_f64() / frames,
        start.elapsed().as_secs_f64()
    );
    println!("    {}", tally.report());
    println!("    {}", path_seen.report());
    if let Some(growth) = sizes.report() {
        println!("    {growth}");
    }
    std::fs::remove_file(path.with_extension("ffmpeg.log"))?;
    if !outcome.sound.is_empty() {
        lay_sound(path, &outcome, from)?;
    }
    let numbers: Vec<String> = outcome.checks.iter().map(Check::short).collect();
    let halted = outcome
        .halted
        .as_ref()
        .map_or(String::new(), |reason| format!(" Halted: {reason}."));
    let solves = outcome
        .solves
        .as_ref()
        .map_or(String::new(), |line| format!(" Solver: {line}."));
    std::fs::write(
        path.with_extension("txt"),
        format!(
            "{}\nLook for: {} Verify ({}): {}.{halted}{solves}\n",
            spec.about,
            spec.look_for,
            if outcome.held {
                "HELD"
            } else if outcome.pass() {
                "PASS"
            } else {
                "FAIL"
            },
            numbers.join("; ")
        ),
    )?;
    Ok(outcome)
}

/// Steps `scene` as a recording of `spec` does and hands on every frame with its film time and
/// camera. The camera counts the seconds of the film, not the simulated ones of slow motion.
#[cfg(test)]
pub fn rehearse<S: super::Scene>(
    spec: &Spec,
    scene: &mut S,
    mut look: impl FnMut(&S, &Canvas, &Camera, f64),
) -> CameraPath {
    let dt = 1.0 / f64::from(FPS);
    let (mut operator, mut path) = (Operator::default(), CameraPath::new(dt));
    for frame in 0..(spec.seconds / dt).round() as usize {
        if frame > 0 {
            scene.step(dt / scene.slowdown()).unwrap();
        }
        let mut canvas = Canvas::default();
        scene.draw(&mut canvas);
        let time = frame as f64 * dt;
        let camera = operator.camera(spec, &canvas, time, 1.0);
        path.add(&camera);
        look(scene, &canvas, &camera, time);
    }
    path
}

/// Render the state of `spec` at `at` seconds of video to the PNG `path`, the camera `zoom_out`
/// times farther than the scene view.
pub fn still(
    spec: &'static Spec,
    path: &Path,
    at: f64,
    budget: f64,
    zoom_out: f64,
) -> Result<Shot> {
    let mut last: Vec<(Canvas, f64, Camera)> = Vec::new();
    let mut before = Vec::new();
    let mut shutter = Shutter::default();
    let mut operator = Operator::default();
    let keep = |canvas: Canvas, time: f64, clock: f64| {
        let camera = shutter.camera(&canvas, || operator.camera(spec, &canvas, time, zoom_out));
        if canvas.moment.index == 0 {
            before = std::mem::take(&mut last);
        }
        last.push((canvas, clock, camera));
        Ok(())
    };
    let outcome = drive(spec, at + 1.0 / f64::from(FPS), budget, keep, true)?;
    if let Some(reason) = outcome.halted {
        return Err(reason.into());
    }
    if last
        .first()
        .is_none_or(|(canvas, ..)| canvas.afterglow <= 0.0)
    {
        before.clear();
    }
    let (first, ..) = last.first().ok_or("the scene drew no frame")?;
    let setup = setup(spec, first, spec.seconds);
    let mut capture = Capture::stills()?;
    let mut caption = Caption::new(look::plain_title(spec.name), spec.about);
    let mut framing = None;
    let old = before.len();
    for (i, (canvas, clock, camera)) in before.into_iter().chain(last).enumerate() {
        let path = (i >= old && canvas.moment.last()).then_some(path);
        let shot = render(
            &mut capture,
            &mut caption,
            &camera,
            canvas,
            clock,
            setup,
            path,
        )?;
        framing = framing.or(shot);
    }
    capture.finish()?;
    framing.ok_or_else(|| "the scene drew no frame".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::prelude::*;

    #[test]
    fn a_film_gets_its_sound_and_silence_is_an_error() {
        let film = std::env::temp_dir().join(format!("molla_sound_{}.mp4", std::process::id()));
        let made = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i"])
            .args(["color=s=64x64:d=1", "-pix_fmt", "yuv420p"])
            .arg(&film)
            .status()
            .unwrap();
        assert!(made.success());
        let run = |level: f32| Outcome {
            frames: 30,
            seconds: 1.0,
            build_cpu: 0.0,
            build_wall: 0.0,
            cpu: 0.0,
            wall: 0.0,
            halted: None,
            held: false,
            checks: Vec::new(),
            solves: None,
            sound: (0..48_000)
                .map(|i| [level * (0.05 * i as f32).sin(); 2])
                .collect(),
        };
        assert!(lay_sound(&film, &run(0.0), 0.0).is_err());
        assert!(lay_sound(&film.with_extension("none"), &run(0.5), 0.0).is_err());
        lay_sound(&film, &run(0.5), 0.0).unwrap();
        let bytes = std::fs::read(&film).unwrap();
        assert!(bytes.windows(4).any(|w| w == b"mp4a"));
        std::fs::remove_file(film).unwrap();
    }

    #[test]
    fn the_camera_moves_with_its_subject_during_an_exposure() {
        let mut shutter = Shutter::default();
        let start = crate::harness::camera([1.0, 0.0, 0.0], 5.0, 0.0, 0.0);
        let mut seen = Vec::new();
        for (index, x) in [(0, 1.0), (1, 1.5), (2, 2.0), (0, 2.5)] {
            let canvas = Canvas {
                focus: Some(Vec3::X * x),
                moment: Moment { index, count: 3 },
                ..Default::default()
            };
            seen.push(shutter.camera(&canvas, || start).target.x);
        }
        assert_eq!(seen, [1.0, 1.5, 2.0, 1.0]);
    }

    /// Numbers of panels and times of the frames that come out for frames with `counts` panels.
    fn led(counts: &[usize]) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        let mut shoot = |canvas: Canvas, time: f64, _clock: f64| {
            out.push((canvas.panels.len(), time));
            Ok(())
        };
        let mut lead = Lead::default();
        for (i, &count) in counts.iter().enumerate() {
            let mut canvas = Canvas::default();
            for _ in 0..count {
                canvas.panel(Panel::new("p", 1, 1, vec![Color32::BLACK]));
            }
            lead.pass((canvas, i as f64, i as f64), &mut shoot).unwrap();
        }
        lead.finish(&mut shoot).unwrap();
        out
    }

    /// The report on a film whose value panel shows these lines, one set a frame.
    fn sizes_of(frames: &[&[&str]]) -> Option<String> {
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1920.0, 1080.0));
        let mut caption = Caption::new("Title", "What it shows");
        let mut sizes = PanelSizes::default();
        for (i, lines) in frames.iter().enumerate() {
            let hud: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
            let input = egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            };
            let _ = ctx.run_ui(input, |ui| {
                look::overlay(ui.painter(), screen, &mut caption, &hud, &[], 0.0);
            });
            sizes.add(i as f64, caption.panel_size());
        }
        sizes.report()
    }

    #[test]
    fn a_growing_value_panel_is_reported_with_its_times() {
        let (short, long) = ("speed 1 m/s", "speed 1 m/s, far too long for the panel");
        assert_eq!(sizes_of(&[&[short, long], &[short], &[long]]), None);
        let report = sizes_of(&[&[short], &[short], &[long], &[short], &[short, short]]).unwrap();
        assert!(
            report.starts_with("VALUE PANEL grows at 2.00 s to "),
            "{report}"
        );
        assert!(report.contains(", at 4.00 s to "), "{report}");
        assert_eq!(report.matches(" px").count(), 2, "{report}");
    }

    #[test]
    fn the_first_frame_keeps_room_for_the_values_of_the_second() {
        let mut lead = Lead::default();
        let mut room = Vec::new();
        let mut shoot = |canvas: Canvas, _: f64, _: f64| {
            room.push(canvas.reserved);
            Ok(())
        };
        for hud in ["short", "a longer line"] {
            let mut canvas = Canvas::default();
            canvas.text(hud);
            lead.pass((canvas, 0.0, 0.0), &mut shoot).unwrap();
        }
        assert_eq!(room, [vec![vec!["a longer line".to_string()]], vec![]]);
    }

    #[test]
    fn the_first_frame_is_split_like_the_second() {
        assert_eq!(led(&[0, 2, 2]), [(2, 0.0), (2, 1.0), (2, 2.0)]);
        assert_eq!(led(&[1, 2]), [(1, 0.0), (2, 1.0)]);
        assert_eq!(led(&[0, 0, 1]), [(0, 0.0), (0, 1.0), (1, 2.0)]);
        assert_eq!(led(&[0]), [(0, 0.0)]);
    }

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

    /// Spends `seconds` of process CPU time.
    fn spin(seconds: f64) {
        let until = cpu_seconds() + seconds;
        while cpu_seconds() < until {
            std::hint::spin_loop();
        }
    }

    /// Spends `pause` per step asleep, or as CPU time when `busy`.
    struct Load {
        busy: bool,
        pause: f64,
    }

    impl Scene for Load {
        fn step(&mut self, _dt: f64) -> Result<()> {
            if self.busy {
                spin(self.pause);
            } else {
                std::thread::sleep(Duration::from_secs_f64(self.pause));
            }
            Ok(())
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

    const SLEEPER: Spec = Spec {
        name: "sleeper",
        build: || {
            Ok(Box::new(Load {
                busy: false,
                pause: 0.02,
            }))
        },
        ..FAULTY
    };

    /// Backstop past any CPU share a loaded box leaves a test, so only the CPU budget halts.
    const PATIENT: Limits = Limits {
        backstop: 1000.0,
        ..Limits::DEFAULT
    };

    const PATIENT_SLEEPER: Spec = Spec {
        name: "patient sleeper",
        limits: PATIENT,
        ..SLEEPER
    };

    /// A sleeper whose backstop is one budget of wall.
    const TIGHT_SLEEPER: Spec = Spec {
        name: "tight sleeper",
        limits: Limits {
            backstop: 1.0,
            ..Limits::DEFAULT
        },
        ..SLEEPER
    };

    const SPINNER: Spec = Spec {
        name: "spinner",
        limits: PATIENT,
        build: || {
            Ok(Box::new(Load {
                busy: true,
                pause: 0.02,
            }))
        },
        ..FAULTY
    };

    const GPU_SLEEPER: Spec = Spec {
        name: "gpu sleeper",
        gpu: true,
        ..SLEEPER
    };

    /// Builds in 0.4 s of CPU time, then steps instantly.
    const SLOW_BUILD: Spec = Spec {
        name: "slow build",
        build: || {
            spin(0.4);
            Ok(Box::new(Load {
                busy: false,
                pause: 0.0,
            }))
        },
        ..FAULTY
    };

    /// Builds in 0.4 s asleep, as a GPU scene waiting on a pipeline compile.
    const GPU_SLOW_BUILD: Spec = Spec {
        name: "gpu slow build",
        gpu: true,
        build: || {
            std::thread::sleep(Duration::from_millis(400));
            Ok(Box::new(Load {
                busy: false,
                pause: 0.0,
            }))
        },
        ..FAULTY
    };

    const OVERDUE_BUILD: Spec = Spec {
        name: "overdue build",
        limits: Limits {
            build_budget: 0.2,
            ..Limits::DEFAULT
        },
        ..GPU_SLOW_BUILD
    };

    /// A build of 0.4 s of CPU time with half of that as its budget.
    const BUSY_BUILD: Spec = Spec {
        name: "busy build",
        limits: Limits {
            build_budget: 0.2,
            ..PATIENT
        },
        ..SLOW_BUILD
    };

    /// A build that sleeps past its CPU budget without using it.
    const SLEEPING_BUILD: Spec = Spec {
        name: "sleeping build",
        gpu: false,
        limits: Limits {
            build_budget: 0.2,
            ..PATIENT
        },
        ..GPU_SLOW_BUILD
    };

    /// A sleeping build whose backstop is one budget of wall.
    const BLOCKED_BUILD: Spec = Spec {
        name: "blocked build",
        limits: Limits {
            build_budget: 0.2,
            backstop: 1.0,
            ..Limits::DEFAULT
        },
        ..SLEEPING_BUILD
    };

    /// True in a child process that runs `test` alone, so no other test's CPU time lands in a
    /// budget; outside it, runs that child, asserts it passed and returns false.
    fn in_child(test: &str) -> bool {
        const CHILD: &str = "MOLLA_EXAMPLES_BUDGET_CHILD";
        if std::env::var_os(CHILD).is_some() {
            return true;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                &format!("harness::run::tests::{test}"),
                "--exact",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{test} child failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        false
    }

    #[test]
    fn builds_have_their_own_budget() {
        if !in_child("builds_have_their_own_budget") {
            return;
        }
        let halted = |o: &Outcome| o.halted.clone().unwrap_or_default();
        let slow = verify(&SLOW_BUILD, 1.0, 0.3).unwrap();
        assert!(slow.pass(), "{}", halted(&slow));
        assert!(
            slow.build_cpu >= 0.4 && slow.cpu < 0.3,
            "{} {}",
            slow.build_cpu,
            slow.cpu
        );
        let gpu = verify(&GPU_SLOW_BUILD, 1.0, 0.3).unwrap();
        assert!(gpu.pass(), "{}", halted(&gpu));
        assert!(gpu.build_wall >= 0.4 && gpu.wall < 0.3);
        let overdue = verify(&OVERDUE_BUILD, 1.0, 0.3).unwrap();
        assert!(!overdue.pass() && halted(&overdue).contains("build budget"));
        assert!(overdue.build_wall >= 0.2 && overdue.build_wall < 0.4);
        let named = |c: &&Check| c.line().contains("build finished in budget");
        assert!(overdue.checks.iter().find(named).is_some_and(|c| !c.pass()));
    }

    #[test]
    fn build_budgets_count_cpu_time_and_gpu_builds_wall_time() {
        if !in_child("build_budgets_count_cpu_time_and_gpu_builds_wall_time") {
            return;
        }
        let run = |spec| {
            let outcome = verify(spec, 1.0, BUDGET).unwrap();
            (outcome.pass(), outcome.halted.unwrap_or_default())
        };
        assert_eq!(run(&SLEEPING_BUILD), (true, String::new()));
        for (spec, limit) in [
            (&BUSY_BUILD, "CPU build budget"),
            (&BLOCKED_BUILD, "wall build backstop"),
            (&OVERDUE_BUILD, "wall build budget"),
        ] {
            let (pass, halted) = run(spec);
            assert!(!pass && halted.contains(limit), "{}: {halted}", spec.name);
        }
    }

    #[test]
    fn budgets_count_cpu_time_and_gpu_scenes_wall_time() {
        if !in_child("budgets_count_cpu_time_and_gpu_scenes_wall_time") {
            return;
        }
        let halted = |o: &Outcome| o.halted.clone().unwrap_or_default();
        let asleep = verify(&PATIENT_SLEEPER, 1.0, 0.3).unwrap();
        assert!(asleep.pass(), "{}", halted(&asleep));
        assert!(
            asleep.wall > 0.3 && asleep.cpu < 0.3,
            "{} {}",
            asleep.wall,
            asleep.cpu
        );
        let busy = verify(&SPINNER, 1.0, 0.3).unwrap();
        assert!(
            !busy.pass() && halted(&busy).contains("CPU budget") && busy.cpu >= 0.3,
            "{} after {} s CPU, {} s wall",
            halted(&busy),
            busy.cpu,
            busy.wall
        );
        let gpu = verify(&GPU_SLEEPER, 1.0, 0.3).unwrap();
        assert!(!gpu.pass() && halted(&gpu).contains("wall budget"));
        let blocked = verify(&SLEEPER, 1.0, 0.3 / BACKSTOP).unwrap();
        assert!(!blocked.pass() && halted(&blocked).contains("wall backstop"));
        let tight = verify(&TIGHT_SLEEPER, 1.0, 0.3).unwrap();
        assert!(!tight.pass() && halted(&tight).contains("wall backstop"));
    }

    /// Set when a `Lingering` scene is dropped.
    static LINGERING_DROPPED: AtomicBool = AtomicBool::new(false);

    /// Spends 0.5 s asleep per step, as a GPU scene waiting on its device, and records its drop.
    struct Lingering;

    impl Scene for Lingering {
        fn step(&mut self, _dt: f64) -> Result<()> {
            std::thread::sleep(Duration::from_millis(500));
            Ok(())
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

    impl Drop for Lingering {
        fn drop(&mut self) {
            LINGERING_DROPPED.store(true, Ordering::SeqCst);
        }
    }

    const LINGERING: Spec = Spec {
        name: "lingering",
        gpu: true,
        build: || Ok(Box::new(Lingering)),
        ..FAULTY
    };

    #[test]
    fn a_halted_run_returns_after_its_scene_is_dropped() {
        let halted = verify(&LINGERING, 1.0, 0.3).unwrap();
        let reason = halted.halted.clone().unwrap_or_default();
        assert!(!halted.pass() && reason.contains("wall budget"), "{reason}");
        assert!(
            LINGERING_DROPPED.load(Ordering::SeqCst),
            "the run returned with its scene still stepping"
        );
        assert!(halted.wall < 0.45, "{} s of wall", halted.wall);
    }

    const FAULTY: Spec = Spec {
        name: "faulty",
        about: "",
        look_for: "",
        view: View::Fixed(camera([0.0; 3], 1.0, 0.0, 0.0)),
        seconds: 1.0,
        limits: Limits::DEFAULT,
        gpu: false,
        build: || Ok(Box::new(Faulty(0))),
    };

    #[test]
    fn halted_and_failed_runs_are_errors() {
        let error = |o: &Outcome| o.verdict("scene").map_err(|e| e.to_string());
        let mut outcome = verify(&FAULTY, 1.0, BUDGET).unwrap();
        let halt = error(&outcome).unwrap_err();
        assert!(
            halt.contains("halted") && halt.contains("solver diverged"),
            "{halt}"
        );
        outcome.halted = None;
        outcome.checks = vec![
            Check::at_most("gap", 1.0, 2.0, "mm"),
            Check::at_most("sag", 3.0, 2.0, "mm"),
        ];
        let failed = error(&outcome).unwrap_err();
        assert!(
            failed.contains("sag") && !failed.contains("gap"),
            "{failed}"
        );
        outcome.checks.pop();
        assert_eq!(error(&outcome), Ok(()));
    }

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
        let starved = verify(crate::catalog::scenes().next().unwrap(), 1.0, 0.0).unwrap();
        assert!(!starved.pass());
        assert!(starved.halted.as_deref().unwrap().contains("CPU budget"));
        let full = verify(crate::catalog::scenes().next().unwrap(), 0.5, BUDGET).unwrap();
        assert!(
            full.halted.is_none() && full.checks[0].pass(),
            "{:?}",
            full.halted
        );
    }

    /// Runs four times slower from its tenth to its nineteenth step, and errs at step `fault`.
    struct Slowed {
        steps: usize,
        fault: usize,
    }

    impl Scene for Slowed {
        fn slowdown(&self) -> f64 {
            if (9..19).contains(&self.steps) {
                4.0
            } else {
                1.0
            }
        }
        fn step(&mut self, dt: f64) -> Result<()> {
            let want = 1.0 / (30.0 * self.slowdown());
            assert!((dt - want).abs() < 1e-12, "{dt} at step {}", self.steps);
            self.steps += 1;
            if self.steps == self.fault {
                return Err("solver diverged".into());
            }
            Ok(())
        }
        fn draw(&self, canvas: &mut Canvas) {
            let slow = self.steps.clamp(9, 19) - 9;
            let frames = (self.steps - slow) as f64 + slow as f64 / 4.0;
            canvas.focus = Some(Vec3::X * (0.2 * frames));
        }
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

    const SLOWED: Spec = Spec {
        name: "slowed",
        build: || Ok(Box::new(Slowed { steps: 0, fault: 0 })),
        ..FAULTY
    };

    const SLOWED_FAULT: Spec = Spec {
        name: "slowed fault",
        build: || {
            Ok(Box::new(Slowed {
                steps: 0,
                fault: 15,
            }))
        },
        ..FAULTY
    };

    /// Frames count video seconds beside the simulated ones; a halt in slow motion fails.
    #[test]
    fn slow_motion_counts_simulated_seconds() {
        let run = |spec| {
            let mut times = Vec::new();
            let note = |_, video: f64, clock: f64| {
                times.push((video, clock));
                Ok(())
            };
            let outcome = drive(spec, 1.0, BUDGET, note, true).unwrap();
            (outcome, times)
        };
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let (done, times) = run(&SLOWED);
        assert!(done.pass() && times.len() == 30);
        assert!(close(done.seconds, (19.0 + 10.0 / 4.0) / 30.0));
        for (step, clock) in [(9, 9.0), (13, 10.0), (19, 11.5), (29, 21.5)] {
            let (video, at) = times[step];
            assert!(close(video, step as f64 / 30.0) && close(at, clock / 30.0));
        }
        let (halted, times) = run(&SLOWED_FAULT);
        assert!(halted.halted.is_some() && !halted.checks[0].pass());
        assert!(times.len() == 30 && close(times[29].1, halted.seconds));
    }

    /// Adds up its steps in slow motion, and fails when a state comes from elsewhere.
    #[derive(Default)]
    struct Walk {
        way: f64,
    }

    impl Scene for Walk {
        fn step(&mut self, dt: f64) -> Result<()> {
            self.way += dt * (1.0 + self.way);
            Ok(())
        }
        fn slowdown(&self) -> f64 {
            2.0
        }
        fn draw(&self, canvas: &mut Canvas) {
            canvas.text(format!("{:.12}", self.way));
        }
        fn sample(&self) -> Result<Sample> {
            Ok(Sample {
                finite: true,
                energy: None,
                clearance: None,
            })
        }
        fn checks(&self) -> Vec<Check> {
            vec![Check::at_least("way", self.way, 0.1, "m")]
        }
        fn save(&self) -> Result<molla_core::SavedState> {
            let mut pack = molla_core::Pack::new();
            pack.reals(&[self.way]);
            let mut saved = molla_core::SavedState::new();
            saved.put("walk", pack.finish());
            Ok(saved)
        }
        fn restore(&mut self, saved: &molla_core::SavedState) -> Result<()> {
            [self.way] = molla_core::Unpack::new(saved.part("walk")?).reals()?;
            Ok(())
        }
    }

    const WALK: Spec = Spec {
        name: "walk",
        build: || Ok(Box::<Walk>::default()),
        ..SLEEPER
    };

    #[test]
    fn a_run_in_several_holds_shows_the_frames_of_one_in_one_go() {
        let file = std::env::temp_dir().join(format!("molla_holds_{}.state", std::process::id()));
        let run = |hold: Option<f64>, frames: &mut Vec<(String, f64, f64)>| {
            let note = |canvas: Canvas, time: f64, clock: f64| {
                frames.push((canvas.hud.join(" "), time, clock));
                Ok(())
            };
            let holds = hold.map(|seconds| Holds::new(file.clone(), seconds));
            drive_hold(&WALK, 0.4, BUDGET, note, true, holds).unwrap()
        };
        let (mut whole, mut pieces) = (Vec::new(), Vec::new());
        let once = run(None, &mut whole);
        assert!(once.pass() && !once.held);
        // Holds of no length end after one frame each.
        for hold in 1..12 {
            let outcome = run(Some(0.0), &mut pieces);
            assert!(outcome.held && outcome.pass() && outcome.frames == hold);
            assert!(outcome.checks.iter().all(|c| c.name != "way"));
        }
        let last = run(Some(0.0), &mut pieces);
        assert!(last.pass() && !last.held);
        assert!(last.checks.iter().any(|c| c.name == "way"));
        assert_eq!(last.seconds, once.seconds);
        assert_eq!(whole.len(), 12);
        assert_eq!(pieces, whole);
        std::fs::remove_file(file).unwrap();
    }

    /// Every recording and every rehearsal smooths its camera over the seconds of the film; the
    /// simulated seconds would give another path through slow motion.
    #[test]
    fn a_camera_counts_the_seconds_of_the_film() {
        let spec = &SLOWED;
        let film = |simulated: bool| {
            let (mut operator, mut aims) = (Operator::default(), Vec::new());
            let note = |canvas: Canvas, video: f64, clock: f64| {
                let time = if simulated { clock } else { video };
                aims.push(operator.camera(spec, &canvas, time, 1.0).target);
                Ok(())
            };
            drive(spec, spec.seconds, BUDGET, note, true).unwrap();
            aims
        };
        let mut aims = Vec::new();
        let mut scene = Slowed { steps: 0, fault: 0 };
        rehearse(spec, &mut scene, |_, _, camera, _| aims.push(camera.target));
        let apart = |other: Vec<Vec3>| {
            assert_eq!(aims.len(), other.len());
            let far = aims.iter().zip(other).map(|(a, b)| (*a - b).length());
            far.fold(0.0, f64::max)
        };
        assert!(apart(film(false)) < 1e-12);
        assert!(apart(film(true)) > 0.02);
    }
}
