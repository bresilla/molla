//! Live playback of a scene in a window: the same frames `record` writes, stepped in real time.

use super::follow::Operator;
use super::look::{self, Canvas, Caption, Studio};
use super::{Result, Scene, Spec};
use crate::render::draw::Camera;
use crate::render::{studio, video_capture::FPS};
use eframe::egui;
use std::time::Instant;

struct Player {
    spec: &'static Spec,
    scene: Box<dyn Scene>,
    /// Time in the video and simulated time (s).
    time: f64,
    clock: f64,
    paused: bool,
    error: Option<String>,
    last: Instant,
    owed: f64,
    setup: Studio,
    caption: Caption,
    operator: Operator,
    /// Camera of the last simulated frame, and its picture until it has been shown.
    camera: Camera,
    drawn: Option<Canvas>,
}

impl Player {
    fn new(spec: &'static Spec) -> Result<Self> {
        let scene = (spec.build)()?;
        let mut first = Canvas {
            eye: Some(spec.view.eye(0.0)),
            ..Canvas::default()
        };
        scene.draw(&mut first);
        let view = first
            .camera
            .unwrap_or_else(|| spec.view.at(0.5 * spec.seconds));
        let mut operator = Operator::default();
        let camera = operator.camera(spec, &first, 0.0, 1.0);
        Ok(Self {
            spec,
            scene,
            setup: Studio::for_view(&view),
            caption: caption(spec),
            time: 0.0,
            clock: 0.0,
            paused: false,
            error: None,
            last: Instant::now(),
            owed: 0.0,
            operator,
            camera,
            drawn: Some(first),
        })
    }

    fn reset(&mut self) {
        match (self.spec.build)() {
            Ok(scene) => {
                self.scene = scene;
                self.time = 0.0;
                self.clock = 0.0;
                self.error = None;
                self.operator = Operator::default();
                self.caption = caption(self.spec);
                self.shoot();
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    /// Draw the current state and move the camera on to it.
    fn shoot(&mut self) {
        let mut canvas = Canvas {
            eye: Some(self.spec.view.eye(self.time)),
            ..Canvas::default()
        };
        self.scene.draw(&mut canvas);
        self.camera = self.operator.camera(self.spec, &canvas, self.time, 1.0);
        self.drawn = Some(canvas);
    }

    /// Step whole frames for the wall time since the last call, at most four per call.
    fn advance(&mut self) {
        let dt = 1.0 / f64::from(FPS);
        let now = Instant::now();
        self.owed = (self.owed + now.duration_since(self.last).as_secs_f64()).min(4.0 * dt);
        self.last = now;
        if self.paused || self.error.is_some() || self.time >= self.spec.seconds {
            self.owed = 0.0;
            return;
        }
        while self.owed >= dt {
            self.owed -= dt;
            let step = dt / self.scene.slowdown();
            if let Err(error) = self.scene.step(step) {
                self.error = Some(error.to_string());
                return;
            }
            self.time += dt;
            self.clock += step;
            self.shoot();
        }
    }
}

fn caption(spec: &Spec) -> Caption {
    Caption::new(look::plain_title(spec.name), spec.about)
}

impl eframe::App for Player {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
            self.paused = !self.paused;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::R)) {
            self.reset();
        }
        self.advance();
        let mut canvas = self.drawn.take().unwrap_or_else(|| {
            let mut canvas = Canvas {
                eye: Some(self.spec.view.eye(self.time)),
                ..Canvas::default()
            };
            self.scene.draw(&mut canvas);
            canvas
        });
        if let Some(error) = &self.error {
            canvas.text(format!("HALTED: {error}"));
        } else if self.paused {
            canvas.text("paused [Space], reset [R]");
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show_inside(ui, |ui| {
                look::paint(
                    ui,
                    &mut self.caption,
                    &self.camera,
                    canvas,
                    self.clock,
                    self.setup,
                );
            });
        ctx.request_repaint();
    }
}

/// Open a window that plays `spec` live: Space pauses, R restarts.
pub fn window(spec: &'static Spec) -> Result<()> {
    let player = Player::new(spec)?;
    let options = eframe::NativeOptions {
        depth_buffer: 24,
        multisampling: 4,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1600.0, 900.0])
            .with_app_id("molla-examples"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        &format!("molla examples | {}", spec.name),
        options,
        Box::new(move |cc| {
            studio::initialize(cc.wgpu_render_state.as_ref().ok_or("wgpu renderer")?);
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(player))
        }),
    )?;
    Ok(())
}
