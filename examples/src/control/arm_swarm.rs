//! Interactive 3D 100-Arm Parallel GPU RL Farm in Molla (`arm_swarm`).
//!
//! Renders a 10x10 grid of 100 live 7-DOF robot arms stepped in parallel by
//! `VectorizedArmEnv` (GPU FlatScratch Featherstone + GPU HJCD-LM IK + GPU RNEA
//! gravity compensation + GPU masked asynchronous episode resets).
//!
//! Run:
//!   make example NAME=arm_swarm

use crate::harness::{self, Canvas, Check, Sample, Scene, Spec, View};
use crate::render::{draw, studio};

use std::time::Instant;

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke};
use molla_compute::Engine;
use molla_math::{Real, Vec3};
use molla_solvers::{ArmActionMode, ArmEnvConfig, VectorizedArmEnv};

const NUM_ENVS: usize = 100;
const GRID_SIDE: usize = 10;
const GRID_SPACING: Real = 2.3;
const DOFS: usize = 7;
const LENGTHS: [Real; DOFS] = [0.28, 0.30, 0.25, 0.25, 0.20, 0.16, 0.12];
const MAX_POS_DELTA: Real = 0.06;
/// Physics steps per policy step, and the policy step (s) at the 240 Hz default.
const DECIMATION: usize = 4;
const POLICY_DT: Real = DECIMATION as Real / 240.0;

/// Map Molla Z-up coordinates to studio Y-up coordinates with a grid offset.
#[inline]
fn to_grid_y_up(p: Vec3, world_idx: usize) -> Vec3 {
    let row = world_idx / GRID_SIDE;
    let col = world_idx % GRID_SIDE;
    let gx = (col as Real - (GRID_SIDE as Real - 1.0) * 0.5) * GRID_SPACING;
    let gz = (row as Real - (GRID_SIDE as Real - 1.0) * 0.5) * GRID_SPACING;
    Vec3::new(gx + p.x, p.z, gz - p.y)
}

/// Low-poly smooth-shaded tube (20 triangles) for a hundred arms.
fn round_tube(tris: &mut Vec<draw::Triangle>, a: Vec3, b: Vec3, radius: f64, color: Color32) {
    let axis = (b - a).normalize_or_zero();
    let helper = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = axis.cross(helper).normalize_or_zero() * radius;
    let v = axis.cross(u);
    const SIDES: usize = 10;
    let smooth = |out: [Vec3; 3]| {
        Some(draw::Surface {
            normals: out.map(Vec3::normalize_or_zero),
            uv: [[0.0; 2]; 3],
        })
    };
    for i in 0..SIDES {
        let t0 = std::f64::consts::TAU * i as f64 / SIDES as f64;
        let t1 = std::f64::consts::TAU * ((i + 1) % SIDES) as f64 / SIDES as f64;
        let p = u * t0.cos() + v * t0.sin();
        let q = u * t1.cos() + v * t1.sin();
        tris.push(draw::Triangle {
            p: [a + p, b + q, b + p],
            color,
            material: 0.0,
            surface: smooth([p, q, p]),
        });
        tris.push(draw::Triangle {
            p: [a + p, a + q, b + q],
            color,
            material: 0.0,
            surface: smooth([p, q, q]),
        });
    }
}

/// Low-poly octahedron marker (8 triangles) for goal orbs and joints.
fn octa_orb(tris: &mut Vec<draw::Triangle>, c: Vec3, r: f64, color: Color32) {
    let px = c + Vec3::X * r;
    let nx = c - Vec3::X * r;
    let py = c + Vec3::Y * r;
    let ny = c - Vec3::Y * r;
    let pz = c + Vec3::Z * r;
    let nz = c - Vec3::Z * r;
    let faces = [
        [py, px, pz],
        [py, pz, nx],
        [py, nx, nz],
        [py, nz, px],
        [ny, pz, px],
        [ny, nx, pz],
        [ny, nz, nx],
        [ny, px, nz],
    ];
    for [top, a, b] in faces {
        tris.push(draw::Triangle {
            p: [top, b, a],
            color,
            material: 0.0,
            surface: None,
        });
    }
}

fn make_env(use_gpu: bool, gravity_comp: bool) -> (VectorizedArmEnv, bool, String) {
    let cfg = ArmEnvConfig {
        num_envs: NUM_ENVS,
        control_decimation: DECIMATION,
        max_episode_steps: 180,
        gravity_compensation: gravity_comp,
        action_mode: ArmActionMode::CartesianDeltaPose {
            max_pos_delta: MAX_POS_DELTA,
            max_rot_delta: 0.15,
            control_orientation: false,
        },
        ..Default::default()
    };
    if use_gpu
        && let Ok(engine) = Engine::new_gpu()
            .map_err(Into::into)
            .and_then(crate::harness::gpu::cached)
    {
        let name = engine
            .adapter_info()
            .map(|i| i.name.clone())
            .unwrap_or_else(|| "GPU".into());
        if let Ok(env) = VectorizedArmEnv::new_gpu(engine, cfg.clone()) {
            return (env, true, format!("GPU ({name})"));
        }
    }
    let env = VectorizedArmEnv::new_cpu(cfg).expect("CPU VectorizedArmEnv");
    (env, false, "CPU (multi-core)".into())
}

struct SwarmApp {
    env: VectorizedArmEnv,
    use_gpu: bool,
    backend_label: String,
    gravity_comp: bool,
    auto_reset: bool,
    paused: bool,
    steps_per_frame: usize,
    camera: draw::Camera,

    reset_flash: [f32; NUM_ENVS],
    last_ee_err: Vec<f32>,
    episodes_done: u64,
    total_rl_steps: u64,
    last_step_ms: f64,
    ema_env_sps: f64,
    last_reset_ms: f64,
}

impl SwarmApp {
    fn new(use_gpu: bool) -> Self {
        let (env, is_gpu, backend_label) = make_env(use_gpu, true);
        Self {
            env,
            use_gpu: is_gpu,
            backend_label,
            gravity_comp: true,
            auto_reset: true,
            paused: false,
            steps_per_frame: 2,
            camera: draw::Camera {
                yaw: 0.62,
                pitch: 0.48,
                distance: 19.5,
                target: Vec3::new(0.0, 0.6, 0.0),
            },
            reset_flash: [0.0; NUM_ENVS],
            last_ee_err: vec![0.5; NUM_ENVS],
            episodes_done: 0,
            total_rl_steps: 0,
            last_step_ms: 0.0,
            ema_env_sps: 0.0,
            last_reset_ms: 0.0,
        }
    }

    fn rebuild(&mut self) {
        let (env, is_gpu, label) = make_env(self.use_gpu, self.gravity_comp);
        self.env = env;
        self.use_gpu = is_gpu;
        self.backend_label = label;
        self.reset_flash = [1.0; NUM_ENVS];
        self.ema_env_sps = 0.0;
    }

    fn compute_actions(&self) -> molla_core::Result<Vec<f32>> {
        let obs = self.env.observe()?;
        let od = self.env.obs_dim();
        let mut actions = Vec::with_capacity(NUM_ENVS * 3);
        for w in 0..NUM_ENVS {
            let b = w * od;
            actions.push(((obs[b + 20] as Real) / MAX_POS_DELTA).clamp(-1.0, 1.0) as f32);
            actions.push(((obs[b + 21] as Real) / MAX_POS_DELTA).clamp(-1.0, 1.0) as f32);
            actions.push(((obs[b + 22] as Real) / MAX_POS_DELTA).clamp(-1.0, 1.0) as f32);
        }
        Ok(actions)
    }

    fn step_swarm(&mut self) {
        let t0 = Instant::now();
        for _ in 0..self.steps_per_frame {
            let actions = self.compute_actions().unwrap();
            let out = if self.auto_reset {
                self.env.step_auto_reset(&actions).unwrap()
            } else {
                self.env.step(&actions).unwrap()
            };
            for (w, &done) in out.dones.iter().enumerate() {
                if done && self.auto_reset {
                    self.episodes_done += 1;
                    self.reset_flash[w] = 1.0;
                }
            }
            self.last_ee_err = out.ee_err;
            self.total_rl_steps += 1;
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        self.last_step_ms = (elapsed_s * 1e3) / self.steps_per_frame as f64;
        let inst_sps = (NUM_ENVS * self.steps_per_frame) as f64 / elapsed_s.max(1e-6);
        self.ema_env_sps = if self.ema_env_sps == 0.0 {
            inst_sps
        } else {
            0.85 * self.ema_env_sps + 0.15 * inst_sps
        };
        for f in &mut self.reset_flash {
            *f = (*f - 0.06).max(0.0);
        }
    }

    fn trigger_masked_reset(&mut self, odd_only: bool) {
        let mask: Vec<bool> = (0..NUM_ENVS)
            .map(|w| if odd_only { w % 2 == 1 } else { true })
            .collect();
        let t0 = Instant::now();
        let _ = self.env.reset_masked(&mask);
        self.last_reset_ms = t0.elapsed().as_secs_f64() * 1e3;
        for (w, &m) in mask.iter().enumerate() {
            if m {
                self.reset_flash[w] = 1.0;
            }
        }
    }

    fn build_mesh(&self) -> Vec<draw::Triangle> {
        let mut tris = Vec::with_capacity(NUM_ENVS * 120);
        let body_q = self.env.state().body_q.host().unwrap();
        let goals = self.env.goals();

        for w in 0..NUM_ENVS {
            let flash = self.reset_flash[w];
            let reached = self.last_ee_err[w] < 0.035;
            let base_col = Color32::from_rgb(56, 64, 76);
            let link_a = if flash > 0.15 {
                Color32::from_rgb(255, 168, 56)
            } else if reached {
                Color32::from_rgb(138, 245, 186)
            } else {
                Color32::from_rgb(220, 228, 238)
            };
            let link_b = if flash > 0.15 {
                Color32::from_rgb(245, 110, 42)
            } else if w % 2 == 0 {
                Color32::from_rgb(56, 178, 232)
            } else {
                Color32::from_rgb(232, 134, 52)
            };

            // Pedestal column.
            round_tube(
                &mut tris,
                to_grid_y_up(Vec3::new(0.0, 0.0, 0.0), w),
                to_grid_y_up(Vec3::new(0.0, 0.0, 0.50), w),
                0.065,
                base_col,
            );

            let body_base = w * DOFS;
            for d in 0..DOFS {
                let tf = body_q[body_base + d];
                let p0 = tf.position;
                let p1 = tf.position + tf.rotation * Vec3::new(LENGTHS[d], 0.0, 0.0);
                let col = if d % 2 == 0 { link_a } else { link_b };
                let radius = 0.038 - 0.0025 * d as Real;
                round_tube(
                    &mut tris,
                    to_grid_y_up(p0, w),
                    to_grid_y_up(p1, w),
                    radius,
                    col,
                );
            }

            // Goal orb floating in each arm's workspace.
            let orb_col = if reached {
                Color32::from_rgb(64, 245, 148)
            } else if flash > 0.15 {
                Color32::from_rgb(255, 182, 64)
            } else {
                Color32::from_rgb(68, 210, 255)
            };
            octa_orb(&mut tris, to_grid_y_up(goals[w], w), 0.062, orb_col);
        }

        tris
    }

    fn paint_viewport(&mut self, ui: &mut egui::Ui) {
        let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::drag());
        let rect = response.rect;
        painter.rect_filled(rect, 0.0, Color32::from_rgb(14, 19, 28));

        let left = response.dragged_by(egui::PointerButton::Primary);
        let pan = response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle);
        if left || pan {
            let delta = ui.input(|i| i.pointer.delta());
            if left {
                self.camera.yaw -= f64::from(delta.x) * 0.006;
                self.camera.pitch =
                    (self.camera.pitch + f64::from(delta.y) * 0.006).clamp(0.08, 1.44);
            }
            if pan {
                let (_, ray) = self.camera.ray(rect.center(), rect);
                let forward = -ray;
                let right = Vec3::Y.cross(forward).normalize();
                let up = forward.cross(right);
                let s = self.camera.distance * 0.0014;
                self.camera.target -= right * (f64::from(delta.x) * s);
                self.camera.target += up * (f64::from(delta.y) * s);
            }
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.camera.distance =
                    (self.camera.distance * (-f64::from(scroll) * 0.0022).exp()).clamp(4.0, 48.0);
            }
        }

        let tris = self.build_mesh();
        studio::paint(&painter, &self.camera, rect, tris);

        painter.text(
            rect.left_bottom() + egui::vec2(18.0, -16.0),
            egui::Align2::LEFT_BOTTOM,
            "100 PARALLEL 7-DOF ARMS (10x10)  |  LEFT-DRAG ORBIT  |  RIGHT-DRAG PAN  |  SCROLL ZOOM",
            egui::FontId::monospace(11.5),
            Color32::from_gray(60),
        );
    }

    fn paint_hud(&mut self, ctx: &egui::Context) {
        let mean_mm =
            self.last_ee_err.iter().map(|&e| e as f64).sum::<f64>() * 1e3 / NUM_ENVS as f64;
        let reached = self.last_ee_err.iter().filter(|&&e| e < 0.035).count();

        egui::Area::new(egui::Id::new("arm_swarm_hud"))
            .fixed_pos(egui::pos2(16.0, 16.0))
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(11, 16, 26, 224))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 86, 126)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_width(330.0);
                        ui.label(
                            RichText::new("MOLLA  |  100-ARM PARALLEL GPU RL FARM")
                                .strong()
                                .size(14.5)
                                .color(Color32::from_rgb(108, 220, 255)),
                        );
                        ui.label(
                            RichText::new(&self.backend_label)
                                .size(12.0)
                                .color(Color32::from_rgb(132, 238, 168)),
                        );
                        ui.separator();

                        ui.horizontal(|ui| {
                            if ui
                                .button(if self.paused { "Resume" } else { "Pause" })
                                .clicked()
                            {
                                self.paused = !self.paused;
                            }
                            if ui.button("Reset Odd 50/100").clicked() {
                                self.trigger_masked_reset(true);
                            }
                            if ui.button("Reset All 100").clicked() {
                                self.trigger_masked_reset(false);
                            }
                        });

                        ui.add_space(6.0);
                        let mut rebuild = false;
                        rebuild |= ui.checkbox(&mut self.use_gpu, "Use GPU Backend").changed();
                        rebuild |= ui
                            .checkbox(&mut self.gravity_comp, "RNEA Gravity Compensation")
                            .changed();
                        ui.checkbox(&mut self.auto_reset, "Auto-Reset Done Episodes (async)");
                        ui.add(
                            egui::Slider::new(&mut self.steps_per_frame, 1..=8)
                                .text("RL steps / frame"),
                        );
                        if rebuild {
                            self.rebuild();
                        }

                        ui.separator();
                        ui.monospace(format!(
                            "Throughput : {:>7.0} env-steps/s\n\
                             Physics    : {:>7.0} phys-steps/s\n\
                             Step time  : {:>6.2} ms (100 arms x 4 substeps)\n\
                             Last reset : {:>6.3} ms\n\
                             Mean error : {:>6.1} mm\n\
                             On target  : {:>3} / {}\n\
                             Episodes   : {}",
                            self.ema_env_sps,
                            self.ema_env_sps * 4.0,
                            self.last_step_ms,
                            self.last_reset_ms,
                            mean_mm,
                            reached,
                            NUM_ENVS,
                            self.episodes_done,
                        ));
                    });
            });
    }
}

impl eframe::App for SwarmApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if !self.paused {
            self.step_swarm();
        }
        let ctx = ui.ctx().clone();
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show_inside(ui, |ui| self.paint_viewport(ui));
        self.paint_hud(&ctx);
        ctx.request_repaint();
    }
}

pub fn main(_args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Molla | 100-Arm Parallel GPU RL Farm")
            .with_inner_size([1400.0, 880.0]),
        renderer: eframe::Renderer::Wgpu,
        multisampling: 4,
        depth_buffer: 24,
        ..Default::default()
    };
    eframe::run_native(
        "Molla | 100-Arm Parallel GPU RL Farm",
        options,
        Box::new(|creation| {
            let render = creation
                .wgpu_render_state
                .as_ref()
                .expect("wgpu render state");
            studio::initialize(render);
            Ok(Box::new(SwarmApp::new(true)))
        }),
    )?;
    Ok(())
}

pub const APP: crate::catalog::App = crate::catalog::App {
    name: "arm_swarm",
    about: "100 7-DOF arms stepped in parallel by VectorizedArmEnv with IK targets and episode resets.",
    main,
    scene: Some(&HEADLESS),
    verify: None,
    record: None,
};

/// Headless run of the app on the CPU environment, so it is deterministic and needs no GPU.
const HEADLESS: Spec = Spec {
    name: "arm_swarm",
    about: "A hundred seven-joint arms each reach for a target, then start again with a new one.",
    look_for: "arms reaching their goal orbs, the orbs turning green and new goals appearing in waves.",
    view: View::Fixed(harness::camera([0.0, 0.6, 0.0], 19.5, 0.62, 0.48)),
    seconds: 12.0,
    limits: harness::Limits::DEFAULT,
    gpu: false,
    build: || {
        Ok(Box::new(Headless {
            app: SwarmApp::new(false),
            finished: 0,
            reached: 0,
            policy_steps: 0,
        }))
    },
};

/// Distance under which an episode counts as reaching its goal (m).
const REACHED: f32 = 0.025;

struct Headless {
    app: SwarmApp,
    finished: usize,
    reached: usize,
    policy_steps: usize,
}

impl Scene for Headless {
    fn step(&mut self, dt: f64) -> harness::Result<()> {
        let steps = (dt / POLICY_DT).round().max(1.0) as usize;
        for _ in 0..steps {
            let actions = self.app.compute_actions()?;
            let out = self.app.env.step_auto_reset(&actions)?;
            for (w, &done) in out.dones.iter().enumerate() {
                if done {
                    self.finished += 1;
                    self.reached += usize::from(out.ee_err[w] <= REACHED);
                    self.app.reset_flash[w] = 1.0;
                }
            }
            self.app.last_ee_err = out.ee_err;
            self.policy_steps += 1;
        }
        for f in &mut self.app.reset_flash {
            *f = (*f - 0.06).max(0.0);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(studio::tile::ROBOT);
        canvas.triangles.extend(self.app.build_mesh());
        canvas.text(format!("episodes  {:6}", self.finished));
        canvas.text(format!("reached   {:6}", self.reached));
    }

    fn sample(&self) -> harness::Result<Sample> {
        let finite = self
            .app
            .env
            .state()
            .body_q
            .host()?
            .iter()
            .all(|q| q.position.is_finite() && q.rotation.is_finite());
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let share = self.reached as f64 / self.finished.max(1) as f64;
        vec![
            Check::at_least("policy steps", self.policy_steps as f64, 600.0, ""),
            Check::at_least("episodes finished", self.finished as f64, 300.0, ""),
            Check::at_least("episodes that reached the goal", 100.0 * share, 90.0, "%"),
        ]
    }
}
