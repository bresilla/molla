//! Interactive 3D 7-DOF Robot Arm Playground in Molla (`arm_ik`).
//!
//! Demonstrates real-time HJCD-LM 6-DOF IK, sphere obstacle avoidance, RNEA
//! gravity compensation, per-joint armature, and Featherstone dynamics.
//!
//! Run:
//!   make example NAME=arm_ik

use crate::harness::{self, Canvas, Check, Sample, Scene, Spec, View};
use crate::render::{draw, studio};

use std::time::Instant;

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke};
use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::{
    BodyParams, Contacts, Control, JointTargetMode, Model, ModelBuilder, State, eval_fk,
};
use molla_solvers::{
    ArmController, ArmPdConfig, BatchIkConfig, FeatherstoneSolver, IkSphereObstacle, IkTarget,
    Solver, gravity_compensation_torques,
};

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
const HOME_Q: [Real; DOFS] = [0.0, -0.45, 0.0, 1.05, 0.0, 0.55, 0.0];
const SIM_DT: Real = 1.0 / 240.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrajMode {
    Figure8,
    Circle,
    PickPlace,
    Manual,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DragObject {
    Target,
    Obstacle,
}

/// Map Molla Z-up coordinates to studio Y-up rendering coordinates.
#[inline]
fn z_to_y(p: Vec3) -> Vec3 {
    Vec3::new(p.x, p.z, -p.y)
}

/// Inverse mapping from studio Y-up back to Molla Z-up.
#[inline]
fn y_to_z(p: Vec3) -> Vec3 {
    Vec3::new(p.x, -p.z, p.y)
}

/// Drive every arm joint toward both its position and its velocity target.
fn track_velocity(control: &mut Control) {
    if let Ok(mode) = control.joint_target_mode.host_mut() {
        mode[..DOFS].fill(JointTargetMode::PositionVelocity as u32);
    }
}

fn build_arm_model(armature: Real) -> (Model, BodyId) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    b.begin_articulation();
    let mut parent = BodyId::NONE;
    for d in 0..DOFS {
        let len = LENGTHS[d];
        let mass = 2.5 - 0.25 * d as Real;
        let body = b.add_body(
            BodyParams::new()
                .with_world(WorldId(0))
                .with_mass(mass)
                .with_com(Vec3::new(0.5 * len, 0.0, 0.0))
                .with_inertia(Mat3::from_diagonal(Vec3::splat(0.02 * mass))),
        );
        let x_p = if d == 0 {
            Transform::from_translation(Vec3::new(0.0, 0.0, 0.5))
        } else {
            Transform::from_translation(Vec3::new(LENGTHS[d - 1], 0.0, 0.0))
        };
        let j = b
            .add_joint_revolute(parent, body, x_p, Transform::IDENTITY, AXES[d])
            .unwrap();
        b.set_joint_limits(j, &[-2.8], &[2.8]).unwrap();
        b.set_joint_armature(j, &[armature]).unwrap();
        parent = body;
    }
    (b.build().unwrap(), parent)
}

struct ArmApp {
    model: Model,
    ee_body: BodyId,
    state_a: State,
    state_b: State,
    control: Control,
    contacts: Contacts,
    solver: FeatherstoneSolver,
    controller: ArmController,

    camera: draw::Camera,
    paused: bool,
    traj_mode: TrajMode,
    time_s: Real,
    gravity_comp: bool,
    lock_orientation: bool,
    avoid_obstacle: bool,
    kp: Real,
    kd: Real,
    armature: Real,
    target_pitch_deg: f32,
    target_roll_deg: f32,

    target_pos: Vec3,
    target_rot: Quat,
    obstacle_pos: Vec3,
    obstacle_radius: Real,
    dragging: Option<(DragObject, f64)>,

    last_ik_us: f64,
    last_ik_iters: usize,
    last_pos_mm: f64,
    last_rot_deg: f64,
    last_tau_g: [Real; DOFS],
    ee_trail: Vec<Vec3>,
    last_frame: Instant,
    accumulator: Real,
    failures: usize,
    previous_targets: Option<[Real; DOFS]>,
}

impl ArmApp {
    fn new() -> Self {
        let armature = 0.08;
        let kp = 260.0;
        let kd = 32.0;
        let (model, ee_body) = build_arm_model(armature);
        let mut state_a = model.state().unwrap();
        state_a.joint_q.host_mut().unwrap().copy_from_slice(&HOME_Q);
        eval_fk(&model, &mut state_a).unwrap();
        let state_b = state_a.clone_host().unwrap();

        let mut ik_cfg = BatchIkConfig::realtime_rl();
        ik_cfg.max_iter = 20;
        ik_cfg.hjcd_sweeps = 2;
        ik_cfg.posture_weight = 0.02;
        ik_cfg.sphere_weight = 35.0;

        let pd = ArmPdConfig::uniform(DOFS, kp, kd, 300.0);
        let controller = ArmController::new_cpu(&model, vec![0], ee_body, ik_cfg, pd).unwrap();
        let mut control = model.control();
        controller.configure_drives(&mut control).unwrap();
        track_velocity(&mut control);
        controller.set_joint_targets(&HOME_Q, &mut control).unwrap();

        let ee0 = state_a.body_q.host().unwrap()[ee_body.0 as usize];
        let tau_g = gravity_compensation_torques(&model, &state_a, 0).unwrap();
        let mut last_tau_g = [0.0; DOFS];
        last_tau_g.copy_from_slice(&tau_g);

        Self {
            model,
            ee_body,
            state_a,
            state_b,
            control,
            contacts: Contacts::with_capacity(0),
            solver: FeatherstoneSolver::new_cpu().with_stable_motor_feedback(true),
            controller,
            camera: draw::Camera {
                yaw: 0.72,
                pitch: 0.36,
                distance: 2.9,
                target: Vec3::new(0.42, 0.65, 0.0),
            },
            paused: false,
            traj_mode: TrajMode::Figure8,
            time_s: 0.0,
            gravity_comp: true,
            lock_orientation: true,
            avoid_obstacle: false,
            kp,
            kd,
            armature,
            target_pitch_deg: 25.0,
            target_roll_deg: 0.0,
            target_pos: ee0.position,
            target_rot: ee0.rotation,
            obstacle_pos: Vec3::new(0.45, 0.05, 0.88),
            obstacle_radius: 0.14,
            dragging: None,
            last_ik_us: 0.0,
            last_ik_iters: 0,
            last_pos_mm: 0.0,
            last_rot_deg: 0.0,
            last_tau_g,
            ee_trail: Vec::with_capacity(160),
            last_frame: Instant::now(),
            accumulator: 0.0,
            failures: 0,
            previous_targets: None,
        }
    }

    fn rebuild_for_armature(&mut self) {
        let q_prev = self.state_a.joint_q.host().unwrap().to_vec();
        let qd_prev = self.state_a.joint_qd.host().unwrap().to_vec();
        let (model, ee_body) = build_arm_model(self.armature);
        let mut state_a = model.state().unwrap();
        state_a.joint_q.host_mut().unwrap().copy_from_slice(&q_prev);
        state_a.joint_qd.host_mut().unwrap().copy_from_slice(&qd_prev);
        eval_fk(&model, &mut state_a).unwrap();
        let state_b = state_a.clone_host().unwrap();

        let mut ik_cfg = BatchIkConfig::realtime_rl();
        ik_cfg.max_iter = 20;
        ik_cfg.hjcd_sweeps = 2;
        ik_cfg.posture_weight = 0.02;
        ik_cfg.sphere_weight = 35.0;

        let mut pd = ArmPdConfig::uniform(DOFS, self.kp, self.kd, 300.0);
        pd.gravity_compensation = self.gravity_comp;
        let controller = ArmController::new_cpu(&model, vec![0], ee_body, ik_cfg, pd).unwrap();
        let mut control = model.control();
        controller.configure_drives(&mut control).unwrap();
        track_velocity(&mut control);
        controller.set_joint_targets(&q_prev, &mut control).unwrap();

        self.model = model;
        self.ee_body = ee_body;
        self.state_a = state_a;
        self.state_b = state_b;
        self.control = control;
        self.controller = controller;
    }

    fn sync_pd_and_grav(&mut self) {
        let pd = self.controller.pd_config_mut();
        pd.kp.fill(self.kp);
        pd.kd.fill(self.kd);
        pd.gravity_compensation = self.gravity_comp;
        if self.controller.configure_drives(&mut self.control).is_err() {
            self.failures += 1;
        }
        track_velocity(&mut self.control);
    }

    fn update_trajectory(&mut self) {
        let t = self.time_s;
        match self.traj_mode {
            TrajMode::Figure8 => {
                self.target_pos = Vec3::new(
                    0.78 + 0.14 * (t * 0.9).cos(),
                    0.34 * (t * 1.1).sin(),
                    0.78 + 0.18 * (t * 2.2).sin(),
                );
            }
            TrajMode::Circle => {
                self.target_pos = Vec3::new(
                    0.74 + 0.22 * (t * 1.3).cos(),
                    0.28 * (t * 1.3).sin(),
                    0.82 + 0.10 * (t * 0.65).sin(),
                );
            }
            TrajMode::PickPlace => {
                let phase = (t * 0.45) % 4.0;
                let pts = [
                    Vec3::new(0.75, -0.32, 0.56),
                    Vec3::new(0.75, -0.32, 0.95),
                    Vec3::new(0.75, 0.32, 0.95),
                    Vec3::new(0.75, 0.32, 0.56),
                ];
                let i = (phase.floor() as usize) % 4;
                let j = (i + 1) % 4;
                let s = phase.fract();
                let smooth = s * s * (3.0 - 2.0 * s);
                self.target_pos = pts[i].lerp(pts[j], smooth);
            }
            TrajMode::Manual => {}
        }
        let pitch = (self.target_pitch_deg as Real).to_radians();
        let roll = (self.target_roll_deg as Real).to_radians();
        self.target_rot = (Quat::from_axis_angle(Vec3::Y, pitch)
            * Quat::from_axis_angle(Vec3::X, roll))
        .normalize();
    }

    fn step_physics(&mut self, substeps: usize) {
        if self.dragging.map(|(o, _)| o) != Some(DragObject::Target) {
            self.update_trajectory();
        }
        let mut target = if self.lock_orientation {
            IkTarget::pose(self.target_pos, self.target_rot)
        } else {
            IkTarget::position(self.target_pos)
        };
        if self.avoid_obstacle {
            for link_idx in 2..DOFS {
                target.spheres.push(IkSphereObstacle {
                    link_index: link_idx,
                    point_local: Vec3::new(0.5 * LENGTHS[link_idx], 0.0, 0.0),
                    center: self.obstacle_pos,
                    radius: self.obstacle_radius,
                    margin: 0.06,
                });
            }
        }
        let t0 = Instant::now();
        let previous = self.previous_targets;
        match self
            .controller
            .set_cartesian_targets(&self.state_a, &[target], &mut self.control)
        {
            Ok(res) => {
                self.last_ik_us = t0.elapsed().as_secs_f64() * 1e6;
                self.last_ik_iters = res[0].iters;
            }
            Err(_) => self.failures += 1,
        }
        if let (Ok(q), Ok(v)) = (
            self.control.joint_target_pos.host().map(|q| q[..DOFS].to_vec()),
            self.control.joint_target_vel.host_mut(),
        ) {
            let span = substeps as Real * SIM_DT;
            for d in 0..DOFS {
                v[d] = previous.map_or(0.0, |p| (q[d] - p[d]) / span);
            }
            self.previous_targets = q.try_into().ok();
        }

        for _ in 0..substeps {
            let feedforward =
                self.controller
                    .apply_feedforward_cpu(&self.model, &self.state_a, &mut self.control);
            let step = self.solver.step(
                &self.model,
                &self.state_a,
                &self.control,
                &self.contacts,
                SIM_DT,
                &mut self.state_b,
            );
            if feedforward.is_err() || step.is_err() {
                self.failures += 1;
            }
            std::mem::swap(&mut self.state_a, &mut self.state_b);
            self.time_s += SIM_DT;
        }

        if let Ok(tau) = gravity_compensation_torques(&self.model, &self.state_a, 0) {
            self.last_tau_g.copy_from_slice(&tau);
        }
        let ee = self.state_a.body_q.host().unwrap()[self.ee_body.0 as usize];
        let ee_tip = ee.position + ee.rotation * Vec3::new(LENGTHS[DOFS - 1], 0.0, 0.0);
        self.last_pos_mm = (ee.position - self.target_pos).length() * 1e3;
        let dot = ee.rotation.dot(self.target_rot).abs().clamp(0.0, 1.0);
        self.last_rot_deg = (2.0 * dot.acos()).to_degrees();
        if self.ee_trail.len() >= 140 {
            self.ee_trail.remove(0);
        }
        self.ee_trail.push(ee_tip);
    }

    fn build_mesh(&self) -> Vec<draw::Triangle> {
        let mut tris = Vec::with_capacity(2048);
        let body_q = self.state_a.body_q.host().unwrap();

        // Pedestal base on studio floor (y = 0 -> y = 0.5).
        draw::tube(
            &mut tris,
            z_to_y(Vec3::new(0.0, 0.0, 0.0)),
            z_to_y(Vec3::new(0.0, 0.0, 0.06)),
            0.16,
            Color32::from_rgb(52, 58, 68),
        );
        draw::tube(
            &mut tris,
            z_to_y(Vec3::new(0.0, 0.0, 0.06)),
            z_to_y(Vec3::new(0.0, 0.0, 0.50)),
            0.075,
            Color32::from_rgb(72, 80, 92),
        );

        let link_colors = [
            Color32::from_rgb(225, 232, 240),
            Color32::from_rgb(240, 138, 48),
            Color32::from_rgb(225, 232, 240),
            Color32::from_rgb(240, 138, 48),
            Color32::from_rgb(225, 232, 240),
            Color32::from_rgb(72, 168, 235),
            Color32::from_rgb(54, 62, 74),
        ];

        for d in 0..DOFS {
            let tf = body_q[d];
            let p0 = tf.position;
            let p1 = tf.position + tf.rotation * Vec3::new(LENGTHS[d], 0.0, 0.0);
            let r_link = 0.044 - 0.0032 * d as Real;
            let r_joint = r_link * 1.32;
            draw::sphere(
                &mut tris,
                z_to_y(p0),
                r_joint,
                Color32::from_rgb(46, 54, 66),
                12,
            );
            draw::tube(&mut tris, z_to_y(p0), z_to_y(p1), r_link, link_colors[d]);
        }

        // Parallel jaw gripper at the wrist/EE link showing full 3D orientation.
        let ee_tf = body_q[DOFS - 1];
        let wrist = ee_tf.position + ee_tf.rotation * Vec3::new(LENGTHS[DOFS - 1], 0.0, 0.0);
        let x_ax = ee_tf.rotation * Vec3::X;
        let y_ax = ee_tf.rotation * Vec3::Y;
        let palm_l = wrist + y_ax * 0.055;
        let palm_r = wrist - y_ax * 0.055;
        draw::tube(
            &mut tris,
            z_to_y(palm_l),
            z_to_y(palm_r),
            0.016,
            Color32::from_rgb(45, 52, 64),
        );
        for side in [palm_l, palm_r] {
            draw::tube(
                &mut tris,
                z_to_y(side),
                z_to_y(side + x_ax * 0.085),
                0.011,
                Color32::from_rgb(235, 240, 248),
            );
        }

        // Glowing target orb + orientation triad.
        let target_col = if self.last_pos_mm < 12.0 {
            Color32::from_rgb(72, 238, 152)
        } else {
            Color32::from_rgb(64, 212, 255)
        };
        draw::sphere(&mut tris, z_to_y(self.target_pos), 0.042, target_col, 14);
        if self.lock_orientation {
            let axes_triad = [
                (Vec3::X, Color32::from_rgb(245, 86, 86)),
                (Vec3::Y, Color32::from_rgb(90, 235, 115)),
                (Vec3::Z, Color32::from_rgb(86, 156, 255)),
            ];
            for (ax, col) in axes_triad {
                let end = self.target_pos + self.target_rot * (ax * 0.14);
                draw::tube(&mut tris, z_to_y(self.target_pos), z_to_y(end), 0.008, col);
            }
        }

        // Optional obstacle sphere for null-space avoidance.
        if self.avoid_obstacle {
            draw::sphere(
                &mut tris,
                z_to_y(self.obstacle_pos),
                self.obstacle_radius,
                Color32::from_rgb(235, 68, 78),
                18,
            );
        }

        tris
    }

    fn paint_viewport(&mut self, ui: &mut egui::Ui) {
        let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::drag());
        let rect = response.rect;
        painter.rect_filled(rect, 0.0, Color32::from_rgb(17, 23, 33));

        // Ray-sphere pick for target orb or obstacle sphere.
        if response.drag_started_by(egui::PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
        {
            let (ro, rd) = self.camera.ray(pos, rect);
            let hit = |obj: DragObject, center_y: Vec3, radius: f64| -> Option<f64> {
                let oc = center_y - ro;
                let t = oc.dot(rd);
                if t <= 0.0 {
                    return None;
                }
                let perp2 = (oc - rd * t).length_squared();
                if perp2 <= radius * radius {
                    let _ = obj;
                    Some(t)
                } else {
                    None
                }
            };
            if let Some(t) = hit(DragObject::Target, z_to_y(self.target_pos), 0.11) {
                self.dragging = Some((DragObject::Target, t));
                self.traj_mode = TrajMode::Manual;
            } else if self.avoid_obstacle
                && let Some(t) = hit(
                    DragObject::Obstacle,
                    z_to_y(self.obstacle_pos),
                    self.obstacle_radius + 0.04,
                )
            {
                self.dragging = Some((DragObject::Obstacle, t));
            }
        }
        if response.drag_stopped_by(egui::PointerButton::Primary) {
            self.dragging = None;
        }

        let left = response.dragged_by(egui::PointerButton::Primary);
        let pan = response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle);

        if left && let Some((obj, depth)) = self.dragging {
            if let Some(pos) = response.interact_pointer_pos() {
                let (ro, rd) = self.camera.ray(pos, rect);
                let mut world_z = y_to_z(ro + rd * depth);
                world_z.z = world_z.z.clamp(0.15, 1.85);
                match obj {
                    DragObject::Target => self.target_pos = world_z,
                    DragObject::Obstacle => self.obstacle_pos = world_z,
                }
            }
        } else if left || pan {
            let delta = ui.input(|i| i.pointer.delta());
            if left {
                self.camera.yaw -= f64::from(delta.x) * 0.0065;
                self.camera.pitch =
                    (self.camera.pitch + f64::from(delta.y) * 0.0065).clamp(0.06, 1.42);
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
                    (self.camera.distance * (-f64::from(scroll) * 0.0022).exp()).clamp(1.1, 10.0);
            }
        }

        let tris = self.build_mesh();
        studio::paint(&painter, &self.camera, rect, tris);

        // Overlay glowing EE trajectory ribbon in screen space.
        for pair in self.ee_trail.windows(2) {
            let (p0, d0) = self.camera.project(z_to_y(pair[0]), rect);
            let (p1, d1) = self.camera.project(z_to_y(pair[1]), rect);
            if d0 > 0.2 && d1 > 0.2 {
                painter.line_segment(
                    [p0, p1],
                    Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(72, 232, 255, 130)),
                );
            }
        }

        painter.text(
            rect.left_bottom() + egui::vec2(18.0, -16.0),
            egui::Align2::LEFT_BOTTOM,
            "DRAG TARGET ORB IN 3D  |  DRAG BACKGROUND TO ORBIT  |  RIGHT-DRAG PAN  |  SCROLL ZOOM",
            egui::FontId::monospace(11.5),
            Color32::from_gray(175),
        );
    }

    fn paint_hud(&mut self, ctx: &egui::Context) {
        egui::Area::new(egui::Id::new("arm_ik_hud"))
            .fixed_pos(egui::pos2(16.0, 16.0))
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(11, 16, 26, 224))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 86, 126)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_width(310.0);
                        ui.label(
                            RichText::new("MOLLA  |  7-DOF ARM IK + RNEA")
                                .strong()
                                .size(14.5)
                                .color(Color32::from_rgb(108, 220, 255)),
                        );
                        ui.separator();

                        ui.horizontal(|ui| {
                            if ui
                                .button(if self.paused { "Resume" } else { "Pause" })
                                .clicked()
                            {
                                self.paused = !self.paused;
                            }
                            if ui.button("Reset Pose").clicked() {
                                self.state_a.joint_q.host_mut().unwrap().copy_from_slice(&HOME_Q);
                                self.state_a.joint_qd.host_mut().unwrap().fill(0.0);
                                let _ = eval_fk(&self.model, &mut self.state_a);
                                self.ee_trail.clear();
                            }
                            if ui.button("Soft PD Sag Demo").clicked() {
                                self.kp = 18.0;
                                self.kd = 5.0;
                                self.sync_pd_and_grav();
                            }
                            if ui.button("Stiff PD").clicked() {
                                self.kp = 260.0;
                                self.kd = 32.0;
                                self.sync_pd_and_grav();
                            }
                        });

                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(&mut self.traj_mode, TrajMode::Figure8, "Figure-8");
                            ui.selectable_value(&mut self.traj_mode, TrajMode::Circle, "Circle");
                            ui.selectable_value(&mut self.traj_mode, TrajMode::PickPlace, "Pick/Place");
                            ui.selectable_value(&mut self.traj_mode, TrajMode::Manual, "Manual Drag");
                        });

                        ui.add_space(6.0);
                        let mut pd_dirty = false;
                        pd_dirty |= ui
                            .checkbox(&mut self.gravity_comp, "RNEA Gravity Compensation")
                            .changed();
                        ui.checkbox(&mut self.lock_orientation, "6-DOF Orientation Lock");
                        ui.checkbox(&mut self.avoid_obstacle, "Obstacle Sphere Avoidance (drag red orb)");

                        if self.lock_orientation {
                            ui.add(
                                egui::Slider::new(&mut self.target_pitch_deg, -85.0..=85.0)
                                    .text("Pitch (deg)"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.target_roll_deg, -120.0..=120.0)
                                    .text("Roll (deg)"),
                            );
                        }

                        let mut kp_f = self.kp as f32;
                        if ui.add(egui::Slider::new(&mut kp_f, 10.0..=400.0).text("PD Kp")).changed() {
                            self.kp = kp_f as Real;
                            pd_dirty = true;
                        }
                        let mut arm_f = self.armature as f32;
                        if ui
                            .add(egui::Slider::new(&mut arm_f, 0.0..=0.25).text("Armature"))
                            .changed()
                        {
                            self.armature = arm_f as Real;
                            self.rebuild_for_armature();
                        }
                        if pd_dirty {
                            self.sync_pd_and_grav();
                        }

                        ui.separator();
                        ui.monospace(format!(
                            "EE pos err : {:>6.2} mm\nEE rot err : {:>6.2} deg\nIK solve   : {:>6.1} us ({} iters)",
                            self.last_pos_mm, self.last_rot_deg, self.last_ik_us, self.last_ik_iters
                        ));

                        ui.add_space(4.0);
                        ui.label(
                            RichText::new("RNEA Gravity Torques (N*m)")
                                .size(11.5)
                                .color(Color32::from_gray(180)),
                        );
                        for d in 0..DOFS {
                            let val = self.last_tau_g[d];
                            let frac = (val.abs() / 70.0).clamp(0.0, 1.0) as f32;
                            ui.horizontal(|ui| {
                                ui.monospace(format!("J{d} {:>+6.1}", val));
                                let (bar_rect, _) = ui.allocate_exact_size(
                                    egui::vec2(170.0, 8.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect_filled(
                                    bar_rect,
                                    2.0,
                                    Color32::from_rgb(28, 36, 48),
                                );
                                let fill = egui::Rect::from_min_size(
                                    bar_rect.min,
                                    egui::vec2(bar_rect.width() * frac, bar_rect.height()),
                                );
                                ui.painter().rect_filled(
                                    fill,
                                    2.0,
                                    if self.gravity_comp {
                                        Color32::from_rgb(76, 210, 160)
                                    } else {
                                        Color32::from_rgb(130, 130, 140)
                                    },
                                );
                            });
                        }
                    });
            });
    }
}

impl eframe::App for ArmApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let frame_dt = (now - self.last_frame).as_secs_f64().min(0.05);
        self.last_frame = now;
        if !self.paused {
            self.accumulator += frame_dt;
            let substeps = ((self.accumulator / SIM_DT) as usize).min(12);
            if substeps > 0 {
                self.accumulator -= substeps as Real * SIM_DT;
                self.step_physics(substeps);
            }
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
            .with_title("Molla | 7-DOF Arm IK + RNEA Gravity Comp")
            .with_inner_size([1320.0, 840.0]),
        renderer: eframe::Renderer::Wgpu,
        multisampling: 4,
        depth_buffer: 24,
        ..Default::default()
    };
    eframe::run_native(
        "Molla | 7-DOF Arm IK + RNEA Gravity Comp",
        options,
        Box::new(|creation| {
            let render = creation
                .wgpu_render_state
                .as_ref()
                .expect("wgpu render state");
            studio::initialize(render);
            Ok(Box::new(ArmApp::new()))
        }),
    )?;
    Ok(())
}

pub const APP: crate::catalog::App = crate::catalog::App {
    name: "arm_ik",
    about: "Interactive 7-DOF arm: drag the target, IK with obstacle avoidance and gravity compensation.",
    main,
    scene: Some(&HEADLESS),
    verify: None,
    record: None,
};

/// Headless run of the app: the figure-eight target with gravity compensation.
const HEADLESS: Spec = Spec {
    name: "arm_ik",
    about: "7-DOF arm tracking a figure-eight pose target with IK, PD drives and gravity compensation.",
    look_for: "the wrist following the target orb and its triad closely while the arm sweeps a figure eight.",
    view: View::Fixed(harness::camera([0.42, 0.65, 0.0], 2.9, 0.72, 0.36)),
    seconds: 12.0,
    budget: harness::run::BUDGET,
    build_budget: harness::run::BUILD_BUDGET,
    gpu: false,
    build: || Ok(Box::new(Headless::new())),
};

/// Time the arm gets to reach the moving target before tracking is measured (s).
const SETTLE: Real = 2.0;

struct Headless {
    app: ArmApp,
    worst_mm: f64,
    worst_deg: f64,
    sum_mm: f64,
    frames: usize,
}

impl Headless {
    fn new() -> Self {
        Self {
            app: ArmApp::new(),
            worst_mm: 0.0,
            worst_deg: 0.0,
            sum_mm: 0.0,
            frames: 0,
        }
    }
}

impl Scene for Headless {
    fn step(&mut self, dt: f64) -> harness::Result<()> {
        let substeps = (dt / SIM_DT).round().max(1.0) as usize;
        self.app.step_physics(substeps);
        if self.app.time_s >= SETTLE {
            self.worst_mm = self.worst_mm.max(self.app.last_pos_mm);
            self.worst_deg = self.worst_deg.max(self.app.last_rot_deg);
            self.sum_mm += self.app.last_pos_mm;
            self.frames += 1;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.triangles.extend(self.app.build_mesh());
        canvas.text(format!("position error {:6.1} mm", self.app.last_pos_mm));
        canvas.text(format!("orientation    {:6.2} deg", self.app.last_rot_deg));
        canvas.text(format!("IK iterations  {:6}", self.app.last_ik_iters));
    }

    fn sample(&self) -> harness::Result<Sample> {
        let state = &self.app.state_a;
        let finite = state.joint_q.host()?.iter().all(|q| q.is_finite())
            && state.joint_qd.host()?.iter().all(|v| v.is_finite());
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mean = self.sum_mm / self.frames.max(1) as f64;
        vec![
            Check::at_most("solver and IK failures", self.app.failures as f64, 0.0, ""),
            Check::at_least("tracked frames", self.frames as f64, 1.0, ""),
            Check::at_most("mean position error", mean, 10.0, "mm"),
            Check::at_most("worst position error", self.worst_mm, 25.0, "mm"),
            Check::at_most("worst orientation error", self.worst_deg, 5.0, "deg"),
        ]
    }
}
