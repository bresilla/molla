use super::arm::{Arm, Goal, Grip, Move, PAD, SCENE, WORK, follow};
use super::kit;
use crate::harness::prelude::*;
use molla_sim::runtime::BodyDesc;
use molla_sim::{BodyParams, ColliderMass};

pub const SPEC: Spec = Spec {
    name: "gripper_pick",
    about: "A torque-controlled arm lifts four parts by pad friction alone and sets each one on its marker.",
    look_for: "the first try on the brick squeezes with 70 % of the force Coulomb friction needs, so \
               the pads slide off; the second try holds, then the other three parts follow.",
    view: View::Orbit {
        start: camera([0.15, 0.36, 0.20], 1.55, 0.98, 0.34),
        rate: 0.018,
    },
    seconds: 19.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 480.0;
const MU: f64 = 0.6;
const TABLE: f64 = 0.14;
const TABLE_AT: Vec3 = Vec3::new(0.47, 0.5 * TABLE, 0.0);
const TABLE_HALF: Vec3 = Vec3::new(0.21, 0.5 * TABLE, 0.44);
/// Squeeze of a good and of the failed grasp over the Coulomb minimum m g / (2 mu).
const FIRM: f64 = 2.5;
const WEAK: f64 = 0.7;
const CARRY: f64 = 0.17;
const OPEN: f64 = 0.042;
const HOME: Vec3 = Vec3::new(0.36, 0.42, 0.0);

#[derive(Clone, Copy)]
enum Shape {
    Block(Vec3),
    Can(f64, f64),
    Hex(f64, f64),
}

struct Part {
    shape: Shape,
    mass: f64,
    from: Vec3,
    to: Vec3,
    turn: f64,
    color: Color32,
}

impl Part {
    fn half_height(&self) -> f64 {
        match self.shape {
            Shape::Block(h) => h.y,
            Shape::Can(_, h) | Shape::Hex(_, h) => h,
        }
    }

    /// Smallest squeeze per pad that carries the weight by friction (N).
    fn least(&self) -> f64 {
        self.mass * 9.81 / (2.0 * MU)
    }
}

fn parts() -> [Part; 4] {
    let at = |x: f64, z: f64| Vec3::new(x, TABLE, z);
    [
        Part {
            shape: Shape::Block(Vec3::new(0.045, 0.030, 0.024)),
            mass: 0.80,
            from: at(0.38, 0.17),
            to: at(0.38, -0.17),
            turn: 0.0,
            color: palette::BRICK,
        },
        Part {
            shape: Shape::Can(0.026, 0.045),
            mass: 0.35,
            from: at(0.52, 0.15),
            to: at(0.54, -0.16),
            turn: 0.0,
            color: palette::TEAL,
        },
        Part {
            shape: Shape::Hex(0.027, 0.032),
            mass: 0.45,
            from: at(0.40, 0.33),
            to: at(0.38, -0.33),
            turn: std::f64::consts::FRAC_PI_3,
            color: palette::VIOLET,
        },
        Part {
            shape: Shape::Block(Vec3::new(0.022, 0.050, 0.022)),
            mass: 0.25,
            from: at(0.55, 0.31),
            to: at(0.55, -0.32),
            turn: std::f64::consts::FRAC_PI_4,
            color: palette::AMBER,
        },
    ]
}

fn hexagon(across: f64, half: f64) -> Vec<Vec3> {
    let radius = across / (std::f64::consts::PI / 6.0).cos();
    (0..12)
        .map(|i| {
            let a = std::f64::consts::TAU * f64::from(i % 6) / 6.0;
            let y = if i < 6 { -half } else { half };
            Vec3::new(radius * a.cos(), y, radius * a.sin())
        })
        .collect()
}

/// Phase of the grasp that a tool move belongs to.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Free,
    Try,
    Close(usize),
    Carry(usize),
}

struct Pick {
    world: RigidWorld,
    arm: Arm,
    parts: [Part; 4],
    bodies: Vec<BodyHandle>,
    moves: Vec<Move>,
    stages: Vec<Stage>,
    time: f64,
    stage: Stage,
    weak_rise: f64,
    grasp: Option<Grasp>,
    balance: f64,
    cone: f64,
    slide: f64,
    loads: [Vec3; 2],
    pads: [Vec3; 2],
    tracking: f64,
}

/// Bookkeeping of the running carry.
#[derive(Clone, Copy)]
struct Grasp {
    part: usize,
    time: f64,
    velocity: Vec3,
    impulse: Vec3,
    held: Transform,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, MU)?;
    let table = rigid::fixed(&mut world, Transform::from_translation(TABLE_AT))?;
    kit::part(
        &mut world,
        Some(table),
        Transform::IDENTITY,
        ColliderGeometry::Cuboid {
            half_extents: TABLE_HALF,
        },
        MU,
        (SCENE, WORK),
    )?;
    let mut arm = Arm::new(&mut world, Transform::IDENTITY, MU)?;
    let parts = parts();
    let mut bodies = Vec::new();
    for part in &parts {
        let body = world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(
                part.from + Vec3::Y * part.half_height(),
            )),
            ..Default::default()
        })?;
        let geometry = match part.shape {
            Shape::Block(half_extents) => ColliderGeometry::Cuboid { half_extents },
            Shape::Can(radius, half_height) => ColliderGeometry::Cylinder {
                half_height,
                radius,
            },
            Shape::Hex(across, half) => ColliderGeometry::ConvexHull(hexagon(across, half)),
        };
        let collider = kit::part(
            &mut world,
            Some(body),
            Transform::IDENTITY,
            geometry,
            MU,
            (WORK, SCENE | PAD | WORK),
        )?;
        world
            .scene
            .set_collider_mass(collider, ColliderMass::Mass(part.mass))?;
        world.recompute_body_mass(body)?;
        bodies.push(body);
    }
    arm.refresh(&world)?;
    let (moves, stages) = schedule(&parts);
    Ok(Box::new(Pick {
        world,
        arm,
        parts,
        bodies,
        moves,
        stages,
        time: 0.0,
        stage: Stage::Free,
        weak_rise: 0.0,
        grasp: None,
        balance: 0.0,
        cone: 0.0,
        slide: 0.0,
        loads: [Vec3::ZERO; 2],
        pads: [Vec3::ZERO; 2],
        tracking: 0.0,
    }))
}

/// Tool moves of the whole run and the grasp stage each belongs to.
fn schedule(parts: &[Part]) -> (Vec<Move>, Vec<Stage>) {
    let mut moves = Vec::new();
    let mut stages = Vec::new();
    let mut push = |to: Vec3, yaw: f64, time: f64, grip: Grip, stage: Stage| {
        moves.push(Move {
            to,
            yaw,
            time,
            grip,
        });
        stages.push(stage);
    };
    let open = Grip::Open(OPEN);
    for (i, part) in parts.iter().enumerate() {
        let grasp = part.from + Vec3::Y * part.half_height();
        let place = part.to + Vec3::Y * part.half_height();
        let up = |p: Vec3| p + Vec3::Y * CARRY;
        push(up(grasp), 0.0, 0.70, open, Stage::Free);
        push(grasp, 0.0, 0.45, open, Stage::Free);
        if i == 0 {
            let weak = Grip::Squeeze(WEAK * part.least());
            push(grasp, 0.0, 0.35, weak, Stage::Try);
            push(up(grasp), 0.0, 0.70, weak, Stage::Try);
            push(up(grasp), 0.0, 0.30, open, Stage::Free);
            push(grasp, 0.0, 0.50, open, Stage::Free);
        }
        let firm = Grip::Squeeze(FIRM * part.least());
        push(grasp, 0.0, 0.35, firm, Stage::Close(i));
        push(up(grasp), 0.0, 0.50, firm, Stage::Carry(i));
        push(up(place), part.turn, 0.85, firm, Stage::Carry(i));
        push(place, part.turn, 0.55, firm, Stage::Carry(i));
        push(place, part.turn, 0.25, open, Stage::Free);
        push(up(place), part.turn, 0.40, open, Stage::Free);
    }
    push(HOME, 0.0, 0.9, open, Stage::Free);
    (moves, stages)
}

impl Pick {
    fn pose(&self, part: usize) -> Transform {
        self.world
            .scene
            .body_pose(self.bodies[part])
            .unwrap_or(Transform::from_translation(Vec3::NAN))
    }

    /// Error of a finished part: distance and turn from its marker.
    fn placement(&self, part: usize) -> (f64, f64) {
        let pose = self.pose(part);
        let spec = &self.parts[part];
        let want = spec.to + Vec3::Y * spec.half_height();
        let turn = Quat::from_rotation_y(spec.turn);
        (
            pose.position.distance(want),
            kit::rotation_error(turn, pose.rotation).length(),
        )
    }

    /// Track a carried part: pad impulse against its momentum, cone use and creep.
    fn watch(&mut self, stage: Stage) -> Result<()> {
        let Stage::Carry(part) = stage else {
            self.close_grasp()?;
            return Ok(());
        };
        let body = self.bodies[part];
        let tool = self.arm.tool(&self.world)?;
        let pose = self.pose(part);
        let clear = pose.position.y - self.parts[part].half_height() - TABLE;
        let velocity = self.world.scene.body_velocity(body)?.linear;
        let held = tool.inverse().compose(&pose);
        if clear < 0.002 {
            self.close_grasp()?;
            return Ok(());
        }
        let Some(grasp) = &mut self.grasp else {
            self.grasp = Some(Grasp {
                part,
                time: 0.0,
                velocity,
                impulse: Vec3::ZERO,
                held,
            });
            return Ok(());
        };
        grasp.time += DT;
        grasp.impulse -= (self.loads[0] + self.loads[1]) * DT;
        self.slide = self
            .slide
            .max((held.position - grasp.held.position).length());
        let across = tool.rotation * Vec3::Z;
        for load in self.loads {
            let normal = load.dot(across).abs();
            let side = (load - across * load.dot(across)).length();
            self.cone = self.cone.max(side / (MU * normal).max(1e-9));
        }
        Ok(())
    }

    fn close_grasp(&mut self) -> Result<()> {
        if let Some(grasp) = self.grasp.take() {
            let mass = self.parts[grasp.part].mass;
            let velocity = self
                .world
                .scene
                .body_velocity(self.bodies[grasp.part])?
                .linear;
            let expected =
                (velocity - grasp.velocity) * mass + Vec3::Y * (9.81 * mass * grasp.time);
            let error = (grasp.impulse - expected).length() / (9.81 * mass * grasp.time);
            self.balance = self.balance.max(error);
        }
        Ok(())
    }
}

impl Scene for Pick {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let (goal, index): (Goal, usize) = follow((HOME, 0.0), &self.moves, self.time);
            let stage = self.stages[index];
            self.arm.grip = self.moves[index].grip;
            self.arm.payload = match stage {
                Stage::Carry(part) => self.parts[part].mass,
                _ => 0.0,
            };
            self.arm.drive(&mut self.world, &goal)?;
            self.world.step(DT)?;
            self.time += DT;
            for (k, finger) in self.arm.fingers().into_iter().enumerate() {
                (self.loads[k], self.pads[k]) = kit::contact_load(&self.world, finger);
            }
            if self.time > 0.7 {
                let tool = self.arm.tool(&self.world)?;
                let (next, _) = follow((HOME, 0.0), &self.moves, self.time);
                self.tracking = self.tracking.max(tool.position.distance(next.at));
            }
            if stage == Stage::Try {
                let rise = self.pose(0).position.y - self.parts[0].half_height() - TABLE;
                self.weak_rise = self.weak_rise.max(rise);
            }
            self.watch(stage)?;
            self.stage = stage;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        kit::rounded_box(
            canvas,
            Transform::from_translation(TABLE_AT),
            TABLE_HALF,
            0.008,
            kit::PAINT,
            palette::mix(palette::GRAPHITE, palette::STEEL, 0.35),
        );
        for part in &self.parts {
            let marker = palette::mix(part.color, palette::GRAPHITE, 0.45);
            let top = part.to + Vec3::Y * 0.0008;
            let turned = Transform::new(top, Quat::from_rotation_y(part.turn));
            match part.shape {
                Shape::Block(h) => {
                    canvas.cuboid(turned, Vec3::new(h.x + 0.009, 0.0008, h.z + 0.009), marker)
                }
                Shape::Can(r, _) | Shape::Hex(r, _) => {
                    canvas.cylinder(
                        top - Vec3::Y * 0.0008,
                        top + Vec3::Y * 0.0008,
                        r + 0.012,
                        marker,
                    );
                }
            }
        }
        for (i, part) in self.parts.iter().enumerate() {
            draw_part(canvas, part, self.pose(i));
        }
        self.arm.draw(canvas, &self.world, palette::AMBER);
        for (load, at) in self.loads.iter().zip(self.pads) {
            kit::arrow(canvas, at, *load, 0.006, 0.0022, palette::LIME);
        }
        let squeeze = self.loads.map(|l| (l.x * l.x + l.z * l.z).sqrt());
        let part = match self.stage {
            Stage::Close(i) | Stage::Carry(i) => Some(i),
            Stage::Try => Some(0),
            Stage::Free => None,
        };
        let mass = |m: f64| format!("part mass       {m:5.2} kg    friction coefficient {MU:.1}");
        canvas.reserve([mass(0.0)]);
        match part {
            Some(i) => {
                canvas.text(mass(self.parts[i].mass));
                canvas.text(format!(
                    "squeeze         {:5.1} N     needed to hold {:4.1} N",
                    0.5 * (squeeze[0] + squeeze[1]),
                    self.parts[i].least()
                ));
            }
            None => {
                canvas.text("gripper open");
                canvas.text("");
            }
        }
        canvas.text(match self.stage {
            Stage::Try => "weak grasp      the pads slide, the brick stays",
            Stage::Close(_) => "firm grasp      2.5 times the Coulomb minimum",
            Stage::Carry(_) => "carrying by friction",
            Stage::Free => "moving",
        });
        canvas.text(format!(
            "friction in use {:5.1} % of the cone at worst",
            100.0 * self.cone
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let placed: Vec<(f64, f64)> = (0..self.parts.len()).map(|i| self.placement(i)).collect();
        let far = placed.iter().map(|p| p.0).fold(0.0, f64::max);
        let turned = placed.iter().map(|p| p.1).fold(0.0, f64::max);
        vec![
            Check::at_most(
                "brick rise with 70 % of the Coulomb force",
                self.weak_rise * 1e3,
                2.0,
                "mm",
            ),
            Check::at_most(
                "pad impulse against weight and momentum",
                100.0 * self.balance,
                2.0,
                "%",
            ),
            Check::at_most("friction cone use while carrying", self.cone, 0.75, ""),
            Check::at_most("creep in the grasp", self.slide * 1e3, 1.0, "mm"),
            Check::at_most("worst placement error", far * 1e3, 3.0, "mm"),
            Check::at_most("worst placement turn", turned.to_degrees(), 1.0, "deg"),
            Check::at_most("tool tracking error", self.tracking * 1e3, 5.0, "mm"),
            Check::at_most(
                "peak demanded torque / motor limit",
                self.arm.demand,
                1.0,
                "",
            ),
        ]
    }
}

fn draw_part(canvas: &mut Canvas, part: &Part, pose: Transform) {
    let upright = Transform::new(
        pose.position,
        pose.rotation * Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
    );
    match part.shape {
        Shape::Block(half) => {
            kit::rounded_box(canvas, pose, half, 0.003, kit::PAINT, part.color);
        }
        Shape::Can(radius, half) => {
            kit::hub(
                canvas,
                pose.position,
                pose.rotation * Vec3::Y,
                half,
                radius,
                kit::PAINT,
                part.color,
            );
            for s in [-1.0, 1.0] {
                kit::hub(
                    canvas,
                    pose.transform_point(Vec3::Y * s * (half - 0.010)),
                    pose.rotation * Vec3::Y,
                    0.003,
                    radius + 0.0006,
                    kit::METAL,
                    kit::ALLOY,
                );
            }
        }
        Shape::Hex(across, half) => {
            let points = hexagon(across, half);
            for i in 0..6 {
                let j = (i + 1) % 6;
                let quad = [points[i], points[j], points[j + 6], points[i + 6]]
                    .map(|p| pose.transform_point(p));
                canvas.quad(quad, pose.position, part.color);
                for ring in [0, 6] {
                    let middle = pose.transform_point(Vec3::Y * points[ring].y);
                    canvas.quad(
                        [
                            middle,
                            pose.transform_point(points[i + ring]),
                            pose.transform_point(points[j + ring]),
                            middle,
                        ],
                        pose.position,
                        part.color,
                    );
                }
            }
            kit::loft(
                canvas,
                upright,
                &[
                    kit::ring(-half - 0.0004, 0.4 * across, 0.4 * across),
                    kit::ring(half + 0.0004, 0.4 * across, 0.4 * across),
                ],
                2.0,
                kit::METAL,
                kit::ALLOY,
            );
        }
    }
}
