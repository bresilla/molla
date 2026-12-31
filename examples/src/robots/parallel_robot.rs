use super::kit::{self, Slot};
use crate::harness::prelude::*;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "parallel_robot",
    about: "A delta robot draws with a pen: three driven arms and six rods closed into loops by rigid ball joints.",
    look_for: "the platform never tilts while three nested curves appear on the board; the ink is the \
               measured pen position, so any loop error would show as a wobble.",
    view: View::Orbit {
        start: camera([-0.12, 0.63, -0.03], 1.75, -0.25, 0.38),
        rate: 0.022,
    },
    seconds: 15.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 480.0;
const TOP: f64 = 1.02;
const BASE_R: f64 = 0.14;
const PLATE_R: f64 = 0.048;
const UPPER: f64 = 0.23;
const ROD: f64 = 0.50;
const SPREAD: f64 = 0.036;
const UPPER_MASS: f64 = 0.45;
const ROD_MASS: f64 = 0.06;
const PLATE_MASS: f64 = 0.35;
const LIMIT: f64 = 12.0;
const BOARD: f64 = 0.36;
const PEN: f64 = 0.075;
const HOVER: f64 = 0.10;
/// Curves drawn in turn: size (m), share of the fast circle, its frequency, duration (s).
const CURVES: [(f64, f64, f64, f64); 3] = [
    (0.170, 0.30, 7.0, 5.6),
    (0.098, 0.36, 4.0, 3.4),
    (0.040, 0.0, 1.0, 1.5),
];
const INKS: [Color32; 3] = [palette::TEAL, palette::AMBER, palette::CORAL];
const APPROACH: f64 = 0.9;
const HOP: f64 = 0.6;

/// Radial and tangential directions of arm `i`.
fn spoke(i: usize) -> (Vec3, Vec3) {
    let a = TAU * i as f64 / 3.0 + TAU / 4.0;
    let radial = Vec3::new(a.cos(), 0.0, a.sin());
    (radial, radial.cross(Vec3::Y))
}

/// Motor angle below the horizontal that puts the platform centre at `p` for arm `i`.
fn inverse(p: Vec3, i: usize) -> f64 {
    let (radial, side) = spoke(i);
    let wrist = p + radial * PLATE_R;
    let (u, v, s) = (wrist.dot(radial) - BASE_R, TOP - wrist.y, wrist.dot(side));
    let c = (u * u + v * v + s * s + UPPER * UPPER - ROD * ROD) / (2.0 * UPPER);
    v.atan2(u) - (c / (u * u + v * v).sqrt()).acos()
}

/// Point on curve `c` at angle `t`, pen on the board.
fn curve(c: usize, t: f64) -> Vec3 {
    let (size, share, n, _) = CURVES[c];
    Vec3::new(
        size * ((1.0 - share) * t.cos() + share * (n * t).cos()),
        BOARD + PEN,
        size * ((1.0 - share) * t.sin() - share * (n * t).sin()),
    )
}

/// Platform centre at time `t`, and the curve being drawn if the pen is down.
fn path(t: f64) -> (Vec3, Option<usize>) {
    let home = Vec3::new(0.0, BOARD + PEN + HOVER, 0.0);
    let glide = |a: Vec3, b: Vec3, u: f64, rise: f64| {
        let hump = 16.0 * u * u * (1.0 - u) * (1.0 - u);
        a + (b - a) * kit::blend(u).0 + Vec3::Y * rise * hump
    };
    let mut left = t;
    if left < APPROACH {
        return (
            glide(home, curve(0, 0.0), (left / APPROACH).max(0.0), 0.0),
            None,
        );
    }
    left -= APPROACH;
    for c in 0..CURVES.len() {
        let time = CURVES[c].3;
        if left < time {
            return (curve(c, TAU * kit::blend(left / time).0), Some(c));
        }
        left -= time;
        if c + 1 < CURVES.len() {
            if left < HOP {
                let (a, b) = (curve(c, 0.0), curve(c + 1, 0.0));
                return (glide(a, b, left / HOP, 0.03), None);
            }
            left -= HOP;
        }
    }
    let end = curve(CURVES.len() - 1, 0.0);
    (glide(end, home, (left / APPROACH).min(1.0), 0.0), None)
}

struct Delta {
    world: RigidWorld,
    uppers: Vec<BodyHandle>,
    motors: Vec<JointHandle>,
    slots: Vec<Slot>,
    rods: Vec<BodyHandle>,
    loops: Vec<JointHandle>,
    plate: BodyHandle,
    time: f64,
    ink: Vec<Vec<Vec3>>,
    error: f64,
    worst: f64,
    gap: f64,
    tilt: f64,
    closed_form: f64,
    demand: f64,
    top_speed: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    let start = path(0.0).0;
    let plate = rigid::body(
        &mut world,
        Transform::from_translation(start),
        PLATE_MASS,
        Vec3::new(4e-4, 7e-4, 4e-4),
    )?;
    let mut uppers = Vec::new();
    let mut motors = Vec::new();
    let mut rods = Vec::new();
    let mut loops = Vec::new();
    for i in 0..3 {
        let (radial, side) = spoke(i);
        let shoulder = radial * BASE_R + Vec3::Y * TOP;
        let angle = inverse(start, i);
        let elbow = shoulder + (radial * angle.cos() - Vec3::Y * angle.sin()) * UPPER;
        let wrist = start + radial * PLATE_R;
        let upper = bar(&mut world, shoulder, elbow, UPPER_MASS)?;
        let motor = rigid::joint(
            &mut world,
            None,
            upper,
            JointType::Revolute,
            shoulder,
            -side,
        )?;
        uppers.push(upper);
        motors.push(motor);
        for s in [-SPREAD, SPREAD] {
            let (a, b) = (elbow + side * s, wrist + side * s);
            let rod = bar(&mut world, a, b, ROD_MASS)?;
            rigid::joint(&mut world, Some(upper), rod, JointType::Ball, a, Vec3::X)?;
            let close = rigid::joint_desc(&world, Some(rod), plate, JointType::Ball, b, Vec3::X)?;
            loops.push(world.scene.insert_rigid_loop_joint(close)?);
            rods.push(rod);
        }
    }
    let slots = motors
        .iter()
        .map(|&m| kit::slot(&world, m))
        .collect::<Result<_>>()?;
    Ok(Box::new(Delta {
        world,
        uppers,
        motors,
        slots,
        rods,
        loops,
        plate,
        time: 0.0,
        ink: vec![Vec::new(); CURVES.len()],
        error: 0.0,
        worst: 0.0,
        gap: 0.0,
        tilt: 0.0,
        closed_form: 0.0,
        demand: 0.0,
        top_speed: 0.0,
    }))
}

/// Slender bar between two points, X axis along it.
fn bar(world: &mut RigidWorld, from: Vec3, to: Vec3, mass: f64) -> Result<BodyHandle> {
    let length = (to - from).length();
    let rotation = Quat::from_rotation_arc(Vec3::X, (to - from) / length);
    rigid::body(
        world,
        Transform::new((from + to) * 0.5, rotation),
        mass,
        rigid::box_inertia(mass, Vec3::new(0.5 * length, 0.012, 0.012)),
    )
}

/// Motor angles, rates and accelerations for the path at `t`, with the force-balance torques.
fn drive(t: f64) -> [(f64, f64, f64); 3] {
    const H: f64 = 1e-3;
    let points = [path(t - H).0, path(t).0, path(t + H).0];
    let accel = (points[2] - points[1] * 2.0 + points[0]) / (H * H);
    let mass = PLATE_MASS + 6.0 * 0.5 * ROD_MASS;
    let force = (accel + Vec3::Y * 9.81) * mass;
    let slope: [Vec3; 3] = std::array::from_fn(|i| {
        let d =
            |v: Vec3| (inverse(points[1] + v * H, i) - inverse(points[1] - v * H, i)) / (2.0 * H);
        Vec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z))
    });
    let balance = (0..3)
        .flat_map(|r| (0..3).map(move |c| (r, c)))
        .map(|(r, c)| slope[c][r])
        .collect();
    let lift = kit::solve(balance, force.to_array().to_vec());
    std::array::from_fn(|i| {
        let q: [f64; 3] = std::array::from_fn(|k| inverse(points[k], i));
        let rate = (q[2] - q[0]) / (2.0 * H);
        let bend = (q[2] - 2.0 * q[1] + q[0]) / (H * H);
        let carried = UPPER_MASS / 3.0 + ROD_MASS;
        let inertia = carried * UPPER * UPPER;
        let weight = -(0.5 * UPPER_MASS + ROD_MASS) * 9.81 * UPPER * q[1].cos();
        (q[1], rate, lift[i] + inertia * bend + weight)
    })
}

impl Delta {
    fn plate_pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.plate)
            .unwrap_or(Transform::from_translation(Vec3::NAN))
    }

    /// Ends of a bar body of length `length`.
    fn ends(&self, body: BodyHandle, length: f64) -> (Vec3, Vec3) {
        let pose = self
            .world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::IDENTITY);
        let half = pose.rotation * Vec3::X * (0.5 * length);
        (pose.position - half, pose.position + half)
    }
}

impl Scene for Delta {
    fn step(&mut self, dt: f64) -> Result<()> {
        let zero: Vec<f64> = (0..3).map(|i| inverse(path(0.0).0, i)).collect();
        for _ in 0..(dt / DT).round() as usize {
            let command = drive(self.time + DT);
            for (i, (angle, rate, torque)) in command.into_iter().enumerate() {
                let (q, v) = kit::reading(&self.world, self.slots[i])?;
                let demand = torque + 900.0 * (angle - zero[i] - q) + 14.0 * (rate - v);
                self.demand = self.demand.max(demand.abs() / LIMIT);
                kit::servo(
                    &mut self.world,
                    self.motors[i],
                    (angle - zero[i], rate),
                    (900.0, 14.0),
                    LIMIT,
                )?;
                kit::effort(&mut self.world, self.motors[i], torque)?;
            }
            self.world.step(DT)?;
            self.time += DT;
            let pose = self.plate_pose();
            let (want, drawing) = path(self.time);
            self.error = pose.position.distance(want);
            self.worst = self.worst.max(self.error);
            let speed = self.world.scene.body_velocity(self.plate)?.linear.length();
            self.top_speed = self.top_speed.max(speed);
            self.tilt = self.tilt.max(pose.rotation.angle_between(Quat::IDENTITY));
            for &joint in &self.loops {
                let (a, b) = rigid::joint_anchors(&self.world, joint)?;
                self.gap = self.gap.max((a - b).length());
            }
            for i in 0..3 {
                let q = kit::reading(&self.world, self.slots[i])?.0 + zero[i];
                self.closed_form = self.closed_form.max((q - inverse(pose.position, i)).abs());
            }
            if let Some(c) = drawing {
                let tip = pose.transform_point(-Vec3::Y * PEN);
                let line = &mut self.ink[c];
                if line.last().is_none_or(|p| p.distance(tip) > 0.0035) {
                    line.push(tip);
                }
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        draw_frame(canvas);
        for (line, color) in self.ink.iter().zip(INKS) {
            let raised: Vec<Vec3> = line.iter().map(|p| p.with_y(BOARD + 0.0008)).collect();
            let first = canvas.triangles.len();
            for p in raised.windows(2) {
                let along = (p[1] - p[0]).normalize_or(Vec3::X);
                let pose = kit::along((p[0] + p[1]) * 0.5, p[1], along.cross(Vec3::Y));
                canvas.cuboid(
                    pose,
                    Vec3::new(0.5 * p[0].distance(p[1]) + 0.0012, 0.0008, 0.0022),
                    color,
                );
            }
            for t in &mut canvas.triangles[first..] {
                t.material = kit::GLOW;
            }
        }
        for i in 0..3 {
            let (_, side) = spoke(i);
            let (shoulder, elbow) = self.ends(self.uppers[i], UPPER);
            kit::link(
                canvas,
                shoulder,
                elbow,
                side,
                (0.026, 0.018),
                (0.016, 0.013),
                kit::PAINT,
                palette::SKY,
            );
            kit::hub(
                canvas,
                shoulder,
                side,
                0.034,
                0.032,
                kit::PAINT,
                kit::CARBON,
            );
            kit::hub(
                canvas,
                shoulder,
                side,
                0.037,
                0.018,
                kit::PAINT,
                palette::AMBER,
            );
            canvas.cylinder(
                elbow - side * SPREAD,
                elbow + side * SPREAD,
                0.007,
                kit::ALLOY,
            );
        }
        for &rod in &self.rods {
            let (a, b) = self.ends(rod, ROD);
            canvas.cylinder(a, b, 0.0060, palette::CORAL);
            canvas.ball(a, 0.0105, kit::ALLOY);
            canvas.ball(b, 0.0105, kit::ALLOY);
        }
        let pose = self.plate_pose();
        kit::hub(
            canvas,
            pose.position,
            Vec3::Y,
            0.009,
            0.036,
            kit::PAINT,
            palette::AMBER,
        );
        for i in 0..3 {
            let (radial, side) = spoke(i);
            let wrist = pose.position + pose.rotation * radial * PLATE_R;
            let side = pose.rotation * side;
            canvas.cylinder(
                wrist - side * SPREAD,
                wrist + side * SPREAD,
                0.006,
                kit::ALLOY,
            );
        }
        let tip = pose.transform_point(-Vec3::Y * PEN);
        canvas.cylinder(
            pose.position,
            pose.transform_point(-Vec3::Y * 0.055),
            0.008,
            kit::SHELL,
        );
        kit::loft(
            canvas,
            kit::along(pose.transform_point(-Vec3::Y * 0.055), tip, Vec3::Z),
            &[
                kit::ring(0.0, 0.008, 0.008),
                kit::ring(0.020, 0.0012, 0.0012),
            ],
            2.0,
            kit::PAINT,
            INKS[path(self.time).1.unwrap_or(0)],
        );
        canvas.text(format!(
            "tracking error   {:6.3} mm   worst {:6.3} mm",
            self.error * 1e3,
            self.worst * 1e3
        ));
        canvas.text(format!(
            "loop closure gap {:6.4} mm at worst, six ball joints",
            self.gap * 1e3
        ));
        canvas.text(format!(
            "platform tilt    {:6.4} deg at worst",
            self.tilt.to_degrees()
        ));
        canvas.text(format!("top speed        {:6.2} m/s", self.top_speed));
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
        let drawn: f64 = self
            .ink
            .iter()
            .flat_map(|l| l.windows(2).map(|p| p[0].distance(p[1])))
            .sum();
        vec![
            Check::at_most("platform tracking error", self.worst * 1e3, 1.5, "mm"),
            Check::at_most("loop closure gap", self.gap * 1e3, 0.5, "mm"),
            Check::at_most(
                "platform tilt of a parallel linkage",
                self.tilt.to_degrees(),
                0.2,
                "deg",
            ),
            Check::at_most(
                "motor angle against closed-form inverse kinematics",
                self.closed_form.to_degrees(),
                0.1,
                "deg",
            ),
            Check::at_most("peak demanded torque / motor limit", self.demand, 1.0, ""),
            Check::at_least("ink on the board", drawn, 1.5, "m"),
        ]
    }
}

/// Stand, motor plate and drawing board.
fn draw_frame(canvas: &mut Canvas) {
    let centre = Vec3::Y * (TOP + 0.045);
    kit::hub(
        canvas,
        centre,
        Vec3::Y,
        0.012,
        0.185,
        kit::PAINT,
        kit::SHELL,
    );
    kit::hub(
        canvas,
        centre + Vec3::Y * 0.022,
        Vec3::Y,
        0.014,
        0.080,
        kit::PAINT,
        kit::CARBON,
    );
    for i in 0..3 {
        let (radial, side) = spoke(i);
        for s in [-1.0, 1.0] {
            let ear = radial * BASE_R + side * (0.045 * s);
            kit::rounded_box(
                canvas,
                kit::along(
                    ear + Vec3::Y * (TOP + 0.010),
                    ear + Vec3::Y * (TOP + 0.010) + radial,
                    side,
                ),
                Vec3::new(0.026, 0.040, 0.007),
                0.004,
                kit::METAL,
                kit::ALLOY,
            );
        }
        let post = -radial * 0.36;
        canvas.cylinder(post, post + Vec3::Y * (TOP + 0.045), 0.014, kit::ALLOY);
        kit::hub(
            canvas,
            post + Vec3::Y * 0.010,
            Vec3::Y,
            0.010,
            0.034,
            kit::PAINT,
            kit::CARBON,
        );
        kit::link(
            canvas,
            post + Vec3::Y * (TOP + 0.045),
            -radial * 0.12 + Vec3::Y * (TOP + 0.045),
            side,
            (0.012, 0.020),
            (0.012, 0.030),
            kit::PAINT,
            kit::SHELL,
        );
    }
    kit::hub(
        canvas,
        Vec3::Y * (BOARD - 0.012),
        Vec3::Y,
        0.012,
        0.235,
        kit::PAINT,
        Color32::from_rgb(34, 40, 50),
    );
    kit::hub(
        canvas,
        Vec3::Y * (BOARD - 0.022),
        Vec3::Y,
        0.012,
        0.250,
        kit::METAL,
        kit::ALLOY,
    );
    kit::hub(
        canvas,
        Vec3::Y * 0.17,
        Vec3::Y,
        0.17,
        0.045,
        kit::PAINT,
        kit::CARBON,
    );
    kit::hub(
        canvas,
        Vec3::Y * 0.012,
        Vec3::Y,
        0.012,
        0.16,
        kit::PAINT,
        kit::CARBON,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_kinematics_closes_every_rod() {
        for k in 0..60 {
            let p = path(0.25 * f64::from(k)).0;
            for i in 0..3 {
                let (radial, _) = spoke(i);
                let q = inverse(p, i);
                let elbow = radial * (BASE_R + UPPER * q.cos()) + Vec3::Y * (TOP - UPPER * q.sin());
                let rod = (p + radial * PLATE_R - elbow).length();
                assert!((rod - ROD).abs() < 1e-12, "{rod}");
            }
        }
    }
}
