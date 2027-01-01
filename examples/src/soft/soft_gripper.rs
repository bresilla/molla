//! Long scene: a full run takes about 17 minutes of CPU time.

use crate::harness::prelude::*;
use crate::harness::soft::{SoftWorld, SolidBlock};
use molla_core::BodyId;
use molla_sim::{BodyParams, ModelBuilder, TetMaterial, TetViscosity};
use molla_solvers::VbdSolver;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "soft_gripper",
    about: "Soft pads lift a rough ball and a slick one. Friction carries the rough ball; the slick one slips out.",
    look_for: "the pads bulge around the balls; the rough ball rides up and stays put through the sway, the slick one slides out and stays on its stand.",
    view: View::Orbit {
        start: camera([-0.05, 0.46, 0.0], 1.75, -0.8, 0.2),
        rate: 0.025,
    },
    seconds: 8.5,
    limits: Limits {
        budget: 2400.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const PADS: usize = 3;
/// Pad size: across, along the finger, and in the closing direction (m).
const PAD: Vec3 = Vec3::new(0.07, 0.13, 0.045);
const CELLS: [u32; 3] = [3, 6, 2];
const DENSITY: f64 = 1100.0;
const YOUNG: f64 = 6.0e4;
const POISSON: f64 = 0.4;
const NODE: f64 = 0.002;
const BALL_RADIUS: f64 = 0.07;
const BALL_MASS: f64 = 3.0;
const FRICTION: [f64; 2] = [0.6, 0.03];
const SPACING: f64 = 0.5;
const STAND: f64 = 0.2;
/// Clearance of the open pads and depth the closed pads are pushed into the ball (m).
const OPEN: f64 = 0.035;
const SQUEEZE: f64 = 0.012;
const LIFT: f64 = 0.3;
const SWAY: f64 = 0.05;
/// End of the last commanded motion (s).
const SWAYED: f64 = 6.6;
const DT: f64 = 1.0 / 480.0;

struct SoftGripper {
    world: SoftWorld,
    pads: Vec<(usize, usize, SolidBlock)>,
    carriers: Vec<(usize, Vec3, usize, usize)>,
    balls: [usize; 2],
    pad_weight: f64,
    pull: f64,
    squeeze: f64,
    samples: usize,
    grip_offset: Option<f64>,
    slip: f64,
}

fn ease(time: f64, from: f64, to: f64) -> f64 {
    let s = ((time - from) / (to - from)).clamp(0.0, 1.0);
    s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
}

/// Distance of the pad backs from the ball's axis, and offset of the carriers.
fn path(time: f64) -> (f64, Vec3) {
    let gap = OPEN - (OPEN + SQUEEZE) * ease(time, 0.0, 1.2);
    let window = ease(time, 3.4, 4.0) * (1.0 - ease(time, 6.0, SWAYED));
    let sway = SWAY * window * (TAU * 0.7 * (time - 3.4)).sin();
    (
        BALL_RADIUS + gap + PAD.z,
        Vec3::new(0.0, LIFT * ease(time, 1.4, 3.2), sway),
    )
}

fn ball_start(gripper: usize) -> Vec3 {
    Vec3::new((gripper as f64 - 0.5) * SPACING, STAND + BALL_RADIUS, 0.0)
}

fn pad_turn(pad: usize) -> Quat {
    Quat::from_rotation_y(TAU * pad as f64 / PADS as f64)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    let material = TetMaterial::neo_hookean(YOUNG, POISSON)?.with_viscosity(TetViscosity {
        shear: 60.0,
        bulk: 0.0,
    });
    let mut pads = Vec::new();
    let mut carriers = Vec::new();
    let mut pad_weight = 0.0;
    let (back, _) = path(0.0);
    for gripper in 0..2 {
        for pad in 0..PADS {
            let turn = pad_turn(pad);
            let local = Vec3::Z * (back - 0.5 * PAD.z);
            let pose = Transform::new(ball_start(gripper) + turn * local, turn);
            let block = SolidBlock::add(&mut b, pose, PAD, CELLS, DENSITY, material, NODE)?;
            for j in 0..=CELLS[1] {
                for i in 0..=CELLS[0] {
                    let node = block.node(i, j, CELLS[2]);
                    let at = Vec3::new(
                        PAD.x * (f64::from(i) / f64::from(CELLS[0]) - 0.5),
                        PAD.y * (f64::from(j) / f64::from(CELLS[1]) - 0.5),
                        0.0,
                    );
                    b.pin_particle(node as u32);
                    carriers.push((node, at, gripper, pad));
                }
            }
            pads.push((gripper, pad, block));
        }
    }
    let balls = [0, 1].map(|gripper| {
        b.add_body(
            BodyParams::new()
                .with_mass(BALL_MASS)
                .with_inertia(Mat3::from_diagonal(rigid::ball_inertia(
                    BALL_MASS,
                    BALL_RADIUS,
                )))
                .with_pose(Transform::from_translation(ball_start(gripper))),
        )
    });
    for (body, friction) in balls.into_iter().zip(FRICTION) {
        let shape = b.add_shape_sphere(body, BALL_RADIUS, Transform::IDENTITY)?;
        b.set_shape_material(shape, friction, 0.0)?;
        b.set_shape_gap(shape, 0.01)?;
    }
    for gripper in 0..2 {
        let at = ball_start(gripper) - Vec3::Y * (BALL_RADIUS + 0.5 * STAND);
        b.add_shape_box(
            BodyId::NONE,
            Vec3::new(0.035, 0.5 * STAND, 0.035),
            Transform::from_translation(at),
        )?;
    }
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    let model = b.build()?;
    let (mass, inverse) = (model.particle_mass.host()?, model.particle_inv_mass.host()?);
    for (gripper, _, block) in &pads {
        if *gripper == 0 {
            pad_weight += block
                .nodes()
                .filter(|&i| inverse[i] > 0.0)
                .map(|i| 9.81 * mass[i])
                .sum::<f64>();
        }
    }
    let solver = VbdSolver::new_cpu()
        .with_iterations(10)
        .with_substeps(14)
        .with_contact_stiffness(2.0e4)
        .with_friction_epsilon(5.5e-3);
    Ok(Box::new(SoftGripper {
        world: SoftWorld::new(model, solver)?,
        pads,
        carriers,
        balls: balls.map(|b| b.index()),
        pad_weight,
        pull: 0.0,
        squeeze: 0.0,
        samples: 0,
        grip_offset: None,
        slip: 0.0,
    }))
}

impl SoftGripper {
    fn drive(&mut self) -> Result<()> {
        let time = self.world.time + DT;
        let (back, offset) = path(time);
        let (back0, offset0) = path(time - DT);
        for &(node, at, gripper, pad) in &self.carriers {
            let turn = pad_turn(pad);
            let place = |back: f64, offset: Vec3| {
                ball_start(gripper) + offset + turn * (at + Vec3::Z * back)
            };
            let to = place(back, offset);
            let speed = (to - place(back0, offset0)) / DT;
            self.world.points_mut()?[node] = to;
            self.world.velocities_mut()?[node] = speed;
        }
        Ok(())
    }

    /// Force of a gripper's pads on its carriers: the total downward pull and the mean push of a
    /// pad away from the ball (N).
    fn load(&self, gripper: usize) -> Result<(f64, f64)> {
        let (mut down, mut out) = (0.0, 0.0);
        for (g, pad, block) in &self.pads {
            if *g != gripper {
                continue;
            }
            let back = (0..=CELLS[1])
                .flat_map(|j| (0..=CELLS[0]).map(move |i| (i, j)))
                .map(|(i, j)| block.node(i, j, CELLS[2]))
                .collect::<Vec<_>>();
            let force = block
                .elastic_load(&self.world.model, self.world.points(), &back)?
                .linear;
            down -= force.y;
            out += force.dot(pad_turn(*pad) * Vec3::Z) / PADS as f64;
        }
        Ok((down, out))
    }

    /// Height of a ball over the carriers' lift.
    fn ride(&self, gripper: usize) -> f64 {
        let y = self.world.pose(self.balls[gripper]).position.y;
        y - ball_start(gripper).y - path(self.world.time).1.y
    }
}

impl Scene for SoftGripper {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.drive()?;
            self.world.step(DT)?;
        }
        let time = self.world.time;
        if time > 3.3 {
            let ride = self.ride(0);
            let start = *self.grip_offset.get_or_insert(ride);
            self.slip = self.slip.max((ride - start).abs());
        }
        if time > 7.5 {
            let (down, out) = self.load(0)?;
            self.pull += down;
            self.squeeze += out;
            self.samples += 1;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::TABLE_TOP);
        let q = self.world.points();
        let (back, offset) = path(self.world.time);
        for (gripper, _, block) in &self.pads {
            let colour = [palette::TEAL, palette::ROSE][*gripper];
            let rib = palette::mix(colour, palette::IVORY, 0.4);
            canvas.block(block, q, 2, |axis, at| {
                if axis != 1 && (at[1] * 8.0).fract() < 0.25 {
                    rib
                } else {
                    colour
                }
            });
        }
        for gripper in 0..2 {
            let hub = ball_start(gripper) + offset + Vec3::Y * 0.2;
            for pad in 0..PADS {
                let turn = pad_turn(pad);
                let plate = ball_start(gripper) + offset + turn * (Vec3::Z * (back + 0.006));
                canvas.cuboid(
                    Transform::new(plate, turn),
                    Vec3::new(0.5 * PAD.x, 0.5 * PAD.y, 0.005),
                    palette::STEEL,
                );
                let elbow = Vec3::new(plate.x, hub.y, plate.z) + turn * (Vec3::Z * 0.012);
                canvas.capsule(
                    plate + turn * (Vec3::Z * 0.012),
                    elbow,
                    0.009,
                    palette::STEEL,
                );
                canvas.capsule(elbow, hub, 0.009, palette::STEEL);
            }
            canvas.cylinder(
                hub - Vec3::Y * 0.02,
                hub + Vec3::Y * 0.03,
                0.035,
                palette::VIOLET,
            );
            canvas.cylinder(hub, Vec3::new(hub.x, 0.84, hub.z), 0.014, palette::STEEL);
            let ball = self.world.pose(self.balls[gripper]);
            let colour = [palette::AMBER, palette::SKY][gripper];
            canvas.striped_ball(ball, BALL_RADIUS, colour, palette::IVORY);
            let at = ball_start(gripper) - Vec3::Y * (BALL_RADIUS + 0.5 * STAND);
            canvas.cuboid(
                Transform::from_translation(at),
                Vec3::new(0.035, 0.5 * STAND, 0.035),
                palette::VIOLET,
            );
        }
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, 0.858, offset.z)),
            Vec3::new(0.42, 0.018, 0.03),
            palette::VIOLET,
        );
        let (down, out) = self.load(0).unwrap_or((f64::NAN, f64::NAN));
        canvas.text(format!(
            "rough ball: pads push {:5.1} N each, carry {:5.1} N",
            out.max(0.0),
            down.max(0.0)
        ));
        canvas.text(format!(
            "weight of ball and pads           {:5.1} N {}",
            self.pad_weight + 9.81 * BALL_MASS,
            if self.world.time < SWAYED {
                "(moving)"
            } else {
                ""
            }
        ));
        canvas.text(format!("rough ball crept      {:6.2} mm", 1e3 * self.slip));
        canvas.text(format!(
            "slick ball left behind {:5.0} mm",
            -1e3 * self.ride(1)
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.world.finite(),
            energy: None,
            clearance: Some(self.world.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let samples = self.samples.max(1) as f64;
        let weight = self.pad_weight + 9.81 * BALL_MASS;
        let demand = 9.81 * BALL_MASS / (PADS as f64 * self.squeeze / samples);
        vec![
            Check::at_most(
                "load on the carriers off the weight",
                1e2 * (self.pull / samples / weight - 1.0).abs(),
                3.0,
                "%",
            ),
            Check::at_most("rough ball: friction needed", demand, FRICTION[0], ""),
            Check::at_least("slick ball: friction needed", demand, FRICTION[1], ""),
            Check::at_most("rough ball slip in the grip", 1e3 * self.slip, 3.0, "mm"),
            Check::at_least("slick ball left behind", -self.ride(1), 0.9 * LIFT, "m"),
        ]
    }
}
