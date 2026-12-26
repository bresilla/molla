//! Live playback of a scene in a window: the same frames `record` writes, stepped in real time.

use super::look::{self, Canvas};
use super::{Result, Scene, Spec};
use crate::render::{studio, video_capture::FPS};
use eframe::egui;
use molla_math::Vec3;
use std::time::Instant;

struct Player {
    spec: &'static Spec,
    scene: Box<dyn Scene>,
    time: f64,
    paused: bool,
    error: Option<String>,
    last: Instant,
    owed: f64,
    /// Direction towards the key light.
    sun: Vec3,
}

impl Player {
    fn new(spec: &'static Spec) -> Result<Self> {
        let scene = (spec.build)()?;
        let mut first = Canvas::default();
        scene.draw(&mut first);
        let view = first
            .camera
            .unwrap_or_else(|| spec.view.at(0.5 * spec.seconds));
        Ok(Self {
            spec,
            scene,
            sun: studio::key_light(&view),
            time: 0.0,
            paused: false,
            error: None,
            last: Instant::now(),
            owed: 0.0,
        })
    }

    fn reset(&mut self) {
        match (self.spec.build)() {
            Ok(scene) => {
                self.scene = scene;
                self.time = 0.0;
                self.error = None;
            }
            Err(error) => self.error = Some(error.to_string()),
        }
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
            if let Err(error) = self.scene.step(dt) {
                self.error = Some(error.to_string());
                return;
            }
            self.time += dt;
        }
    }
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
        let mut canvas = Canvas::default();
        self.scene.draw(&mut canvas);
        if let Some(error) = &self.error {
            canvas.text(format!("HALTED: {error}"));
        } else if self.paused {
            canvas.text("paused [Space], reset [R]");
        }
        let mut camera = canvas
            .camera
            .unwrap_or_else(|| self.spec.view.at(self.time));
        if let Some(focus) = canvas.focus {
            camera.target = focus;
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show_inside(ui, |ui| {
                look::paint(
                    ui,
                    &look::plain_title(self.spec.name),
                    self.spec.about,
                    &camera,
                    canvas,
                    self.time,
                    self.sun,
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
