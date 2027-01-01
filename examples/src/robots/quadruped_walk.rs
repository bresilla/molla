use super::kit;
use super::legged::{Command, LegPlan, Plan, Walker};
use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "quadruped_walk",
    about: "A 15 kg four-legged robot trots over low steps, every joint driven by torque control.",
    look_for: "diagonal legs move in pairs, the green ground forces swap from pair to pair, and the \
               trunk stays level while the feet climb two low steps and come down again.",
    view: View::Fixed(camera([-2.7, 0.24, 0.0], 1.25, 0.62, 0.20)),
    seconds: 15.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 480.0;
const START: f64 = -2.75;
const SPEED: f64 = 0.45;
const STAND: f64 = 0.5;
const TROT_IN_PLACE: f64 = 1.0;
const RAMP: f64 = 1.2;
const MU: f64 = 0.8;
const LIMIT: [f64; 3] = [24.0, 24.0, 36.0];
const FOOT: f64 = 0.022;
const PERIOD: f64 = 0.42;
/// Low plates across the path: start, end and height (m).
const PLATES: [(f64, f64, f64); 3] = [
    (-0.15, 0.75, 0.045),
    (0.75, 1.65, 0.09),
    (1.65, 2.45, 0.045),
];
const PLATE_WIDTH: f64 = 0.55;
/// Distance kept between a foothold and a plate edge (m).
const EDGE: f64 = 0.045;

fn height(x: f64) -> f64 {
    PLATES
        .iter()
        .find(|p| (p.0..p.1).contains(&x))
        .map_or(0.0, |p| p.2)
}

/// Ground point nearest to `p` that keeps clear of the plate edges.
fn foothold(p: Vec3) -> Vec3 {
    let mut x = p.x;
    for edge in PLATES.iter().map(|p| p.0).chain([PLATES[2].1]) {
        if (x - edge).abs() < EDGE {
            x = if x < edge { edge - EDGE } else { edge + EDGE };
        }
    }
    Vec3::new(x, height(x), p.z)
}

pub(super) fn plan() -> Plan {
    let leg = |front: f64, side: f64, phase: f64| {
        let hip = Vec3::new(0.21 * front, 0.0, 0.075 * side);
        let shoulder = hip + Vec3::Z * 0.075 * side;
        LegPlan {
            points: [
                hip,
                shoulder,
                shoulder + Vec3::new(-0.147, -0.15, 0.0),
                shoulder + Vec3::new(0.0, -0.30, 0.0),
            ],
            axes: [Vec3::X, Vec3::Z, Vec3::Z],
            masses: [0.6, 0.85, 0.2],
            phase,
        }
    };
    Plan {
        trunk_mass: 8.4,
        trunk_half: Vec3::new(0.27, 0.06, 0.08),
        legs: vec![
            leg(1.0, 1.0, 0.0),
            leg(1.0, -1.0, 0.5),
            leg(-1.0, 1.0, 0.5),
            leg(-1.0, -1.0, 0.0),
        ],
        foot_radius: FOOT,
        torque_limit: LIMIT,
        armature: 0.004,
        friction: MU,
        period: PERIOD,
        duty: 0.56,
        lift: 0.085,
        reach: 0.10,
        inertia: Vec3::new(0.13, 0.52, 0.47),
    }
}

struct Trot {
    robot: Walker,
    start: Option<Window>,
    flat: Option<f64>,
    window: Option<(f64, f64)>,
    speeds: Vec<(f64, f64)>,
    tilt: f64,
    support: f64,
    demand: f64,
}

/// State at the start of the measured walk.
#[derive(Clone, Copy)]
struct Window {
    time: f64,
    impulse: f64,
    velocity: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, MU)?;
    for (from, to, top) in PLATES {
        let half = Vec3::new(0.5 * (to - from), 0.5 * top, PLATE_WIDTH);
        let pose = Transform::from_translation(Vec3::new(0.5 * (from + to), half.y, 0.0));
        let plate = rigid::fixed(&mut world, pose)?;
        rigid::collider(
            &mut world,
            plate,
            ColliderGeometry::Cuboid { half_extents: half },
            MU,
            0.0,
        )?;
    }
    let robot = Walker::new(world, plan(), Vec3::new(START, 0.30 + FOOT, 0.0), foothold)?;
    Ok(Box::new(Trot {
        robot,
        start: None,
        flat: None,
        window: None,
        speeds: Vec::new(),
        tilt: 0.0,
        support: f64::NAN,
        demand: 0.0,
    }))
}

impl Trot {
    fn command(&self) -> Command {
        let t = self.robot.time;
        let (ramp, _, _) = kit::blend((t - STAND - TROT_IN_PLACE) / RAMP);
        Command {
            velocity: Vec3::X * SPEED * ramp,
            yaw: 0.0,
            stepping: t >= STAND,
        }
    }

    /// Mean forward speed over the last whole gait period.
    fn speed(&self) -> f64 {
        let Some(&(t1, x1)) = self.speeds.last() else {
            return 0.0;
        };
        self.speeds
            .iter()
            .rev()
            .find(|(t, _)| t1 - t >= PERIOD - 1e-9)
            .map_or(0.0, |(t0, x0)| (x1 - x0) / (t1 - t0))
    }
}

impl Scene for Trot {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let command = self.command();
            self.robot.step(command, DT)?;
            let (com, velocity) = self.robot.centre()?;
            self.speeds.push((self.robot.time, com.x));
            let up = self.robot.trunk_pose().rotation * Vec3::Y;
            self.tilt = self.tilt.max(up.angle_between(Vec3::Y));
            self.demand = self.robot.demand;
            let t = self.robot.time;
            if t > STAND + TROT_IN_PLACE + RAMP + 0.5 {
                let s = *self.start.get_or_insert(Window {
                    time: t,
                    impulse: self.robot.support_impulse,
                    velocity: velocity.y,
                });
                let span = t - s.time;
                if span > PERIOD {
                    let weight = self.robot.mass * 9.81 * span;
                    let gained = self.robot.mass * (velocity.y - s.velocity);
                    let felt = self.robot.support_impulse - s.impulse;
                    self.support = (felt - gained) / weight;
                }
                let first = self
                    .speeds
                    .iter()
                    .find(|(t, _)| *t >= s.time)
                    .map_or(0.0, |s| s.1);
                self.window = Some((span, com.x - first));
                if com.x < PLATES[0].0 - 0.35 {
                    self.flat = Some((com.x - first) / span.max(1e-9));
                }
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (i, (from, to, top)) in PLATES.into_iter().enumerate() {
            kit::rounded_box(
                canvas,
                Transform::from_translation(Vec3::new(0.5 * (from + to), 0.5 * top, 0.0)),
                Vec3::new(0.5 * (to - from), 0.5 * top, PLATE_WIDTH),
                0.004,
                kit::PAINT,
                palette::mix(palette::SAND, palette::BRICK, 0.25 + 0.2 * (i % 2) as f64),
            );
        }
        let trunk = self.robot.trunk_pose();
        draw_trunk(canvas, trunk);
        for i in 0..self.robot.legs.len() {
            draw_leg(canvas, &self.robot, i);
        }
        for leg in &self.robot.legs {
            if leg.standing {
                kit::arrow(
                    canvas,
                    leg.contact,
                    leg.force,
                    0.0016,
                    0.0045,
                    palette::LIME,
                );
            }
        }
        let at = self.robot.trunk_pose().position;
        canvas.focus = Some(Vec3::new(at.x + 0.05, 0.25 + 0.6 * (at.y - 0.32), 0.0));
        let peak = self
            .robot
            .legs
            .iter()
            .flat_map(|l| (0..3).map(|k| l.torque[k].abs() / LIMIT[k]))
            .fold(0.0, f64::max);
        canvas.text(format!(
            "speed          {:5.2} m/s   commanded {:4.2} m/s",
            self.speed(),
            self.command().velocity.x
        ));
        canvas.text(format!(
            "motor torque   {:5.1} % of limit   peak so far {:4.1} %",
            100.0 * peak,
            100.0 * self.demand
        ));
        let slip = self.robot.slips.iter().copied().fold(0.0, f64::max);
        canvas.text(format!(
            "steps taken    {:5}   worst foot slip {:4.1} mm",
            self.robot.slips.len(),
            slip * 1e3
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.robot.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.robot.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.robot.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let error = |v: f64| 100.0 * (v / SPEED - 1.0).abs();
        let whole = self.window.map_or(f64::NAN, |(t, x)| x / t);
        let slip = self.robot.slips.iter().copied().fold(0.0, f64::max);
        vec![
            Check::at_most(
                "speed error on flat ground",
                error(self.flat.unwrap_or(f64::NAN)),
                4.0,
                "%",
            ),
            Check::at_most("speed error over the steps", error(whole), 4.0, "%"),
            Check::at_most(
                "ground impulse against weight and momentum",
                100.0 * (self.support - 1.0).abs(),
                1.0,
                "%",
            ),
            Check::at_most(
                "peak demanded torque / motor limit",
                self.robot.demand,
                1.0,
                "",
            ),
            Check::at_most("worst foot slip in one stance", slip * 1e3, 10.0, "mm"),
            Check::at_most("worst trunk tilt", self.tilt.to_degrees(), 8.0, "deg"),
            Check::at_least("stances taken", self.robot.slips.len() as f64, 100.0, ""),
        ]
    }
}

pub(super) fn draw_trunk(canvas: &mut Canvas, pose: Transform) {
    let hull = [
        kit::ring_at(-0.300, 0.000, 0.0, 0.030, 0.045),
        kit::ring_at(-0.292, 0.002, 0.0, 0.044, 0.060),
        kit::ring_at(-0.265, 0.004, 0.0, 0.054, 0.070),
        kit::ring_at(-0.150, 0.008, 0.0, 0.058, 0.066),
        kit::ring_at(0.000, 0.010, 0.0, 0.060, 0.064),
        kit::ring_at(0.150, 0.008, 0.0, 0.058, 0.066),
        kit::ring_at(0.265, 0.004, 0.0, 0.054, 0.070),
        kit::ring_at(0.300, -0.002, 0.0, 0.046, 0.062),
        kit::ring_at(0.325, -0.008, 0.0, 0.030, 0.046),
    ];
    kit::loft(canvas, pose, &hull, 4.0, kit::PAINT, kit::SHELL);
    let belly = [
        kit::ring_at(-0.170, -0.040, 0.0, 0.024, 0.040),
        kit::ring_at(-0.155, -0.044, 0.0, 0.032, 0.054),
        kit::ring_at(0.155, -0.044, 0.0, 0.032, 0.054),
        kit::ring_at(0.170, -0.040, 0.0, 0.024, 0.040),
    ];
    kit::loft(canvas, pose, &belly, 5.0, kit::PAINT, kit::CARBON);
    let spine = [
        kit::ring_at(-0.200, 0.062, 0.0, 0.006, 0.014),
        kit::ring_at(-0.185, 0.068, 0.0, 0.010, 0.022),
        kit::ring_at(0.185, 0.068, 0.0, 0.010, 0.022),
        kit::ring_at(0.200, 0.062, 0.0, 0.006, 0.014),
    ];
    kit::loft(canvas, pose, &spine, 4.0, kit::PAINT, palette::TEAL);
    let visor = [
        kit::ring_at(0.296, 0.004, 0.0, 0.026, 0.050),
        kit::ring_at(0.328, 0.000, 0.0, 0.022, 0.044),
        kit::ring_at(0.336, -0.002, 0.0, 0.014, 0.036),
    ];
    kit::loft(
        canvas,
        pose,
        &visor,
        5.0,
        kit::PAINT,
        Color32::from_rgb(16, 20, 28),
    );
    for side in [-1.0, 1.0] {
        let eye = pose.transform_point(Vec3::new(0.334, 0.002, 0.022 * side));
        kit::lamp(canvas, eye, 0.0065, palette::TEAL);
        let tail = pose.transform_point(Vec3::new(-0.298, 0.006, 0.030 * side));
        kit::lamp(canvas, tail, 0.006, palette::CORAL);
    }
    let mast = pose.transform_point(Vec3::new(0.12, 0.076, 0.0));
    let up = pose.rotation * Vec3::Y;
    kit::hub(
        canvas,
        mast + up * 0.012,
        up,
        0.012,
        0.026,
        kit::PAINT,
        kit::CARBON,
    );
    kit::hub(
        canvas,
        mast + up * 0.032,
        up,
        0.010,
        0.022,
        kit::METAL,
        kit::ALLOY,
    );
}

pub(super) fn draw_leg(canvas: &mut Canvas, robot: &Walker, i: usize) {
    let leg = &robot.legs[i];
    let [root, hip, knee, foot] = robot.points(i);
    let Ok(thigh) = robot.world.scene.body_pose(leg.bodies[1]) else {
        return;
    };
    let Ok(coxa) = robot.world.scene.body_pose(leg.bodies[0]) else {
        return;
    };
    let side = thigh.rotation * Vec3::Z * leg.plan.points[1].z.signum();
    let forward = coxa.rotation * Vec3::X;
    kit::hub(canvas, root, forward, 0.052, 0.050, kit::PAINT, kit::CARBON);
    kit::hub(
        canvas,
        hip - side * 0.022,
        side,
        0.030,
        0.054,
        kit::PAINT,
        kit::CARBON,
    );
    kit::hub(
        canvas,
        hip + side * 0.020,
        side,
        0.014,
        0.046,
        kit::PAINT,
        palette::AMBER,
    );
    kit::hub(
        canvas,
        hip + side * 0.034,
        side,
        0.004,
        0.020,
        kit::METAL,
        kit::ALLOY,
    );
    kit::link(
        canvas,
        hip,
        knee,
        side,
        (0.044, 0.018),
        (0.026, 0.015),
        kit::PAINT,
        kit::SHELL,
    );
    kit::hub(canvas, knee, side, 0.021, 0.025, kit::PAINT, kit::CARBON);
    kit::hub(canvas, knee, side, 0.024, 0.012, kit::METAL, kit::ALLOY);
    let ankle = foot + (knee - foot).normalize() * 0.018;
    kit::link(
        canvas,
        knee,
        ankle,
        side,
        (0.020, 0.012),
        (0.011, 0.010),
        kit::PAINT,
        palette::TEAL,
    );
    canvas.ball(foot, FOOT, kit::RUBBER);
}
