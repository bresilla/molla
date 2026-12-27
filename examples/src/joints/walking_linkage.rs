use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "walking_linkage",
    about: "Eight six-bar legs on one motor-driven crankshaft walk across the floor on sixteen closed loops.",
    look_for: "feet land, roll the body forward at an even height and lift again, two sets of four in turn.",
    view: View::Orbit {
        start: camera([0.0, 0.42, 0.0], 2.35, 0.5, 0.2),
        rate: -0.03,
    },
    seconds: 12.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Metres per crank throw.
const SCALE: f64 = 0.1;
/// Leg geometry in crank throws, from a search for a level, even foot path: the pivots of the
/// upper and lower rocker, then the link lengths and the two bend angles (rad).
const UPPER: (f64, f64) = (0.8757, 2.8404);
const LOWER: (f64, f64) = (0.7555, -3.2665);
const ROD: f64 = 1.8135;
const LOWER_ROCKER: f64 = 3.4829;
const ARM: f64 = 1.0063;
const ARM_BEND: f64 = 0.5283;
const THIGH: f64 = 3.7871;
const UPPER_ROCKER: f64 = 2.9058;
const SHANK: f64 = 7.8236;
const SHANK_BEND: f64 = -0.8608;
const FOOT: f64 = 0.028;
const PLANES: [(f64, f64); 4] = [(0.24, 0.0), (0.33, PI), (-0.24, 0.0), (-0.33, PI)];
const SPEED: f64 = 3.2;
const RAMP: f64 = 1.0;
const BODY_MASS: f64 = 14.0;
const MU: f64 = 0.8;
const SUBSTEPS: usize = 16;

/// Joints of a leg in crank throws at one crank angle.
#[derive(Clone, Copy)]
struct Pose {
    pin: Vec3,
    low: Vec3,
    knee: Vec3,
    hip: Vec3,
    foot: Vec3,
}

/// Left-hand intersection of two circles, seen from `a` towards `b`.
fn meet(a: Vec3, ra: f64, b: Vec3, rb: f64) -> Vec3 {
    let d = (b - a).length();
    let along = (ra * ra - rb * rb + d * d) / (2.0 * d);
    let height = (ra * ra - along * along).max(0.0).sqrt();
    let u = (b - a) / d;
    a + u * along + Vec3::new(-u.y, u.x, 0.0) * height
}

/// Point `length` beyond `tip`, `bend` radians off the line from `from`.
fn beyond(from: Vec3, tip: Vec3, length: f64, bend: f64) -> Vec3 {
    let d = tip - from;
    let a = d.y.atan2(d.x) + bend;
    tip + Vec3::new(a.cos(), a.sin(), 0.0) * length
}

fn point((x, y): (f64, f64)) -> Vec3 {
    Vec3::new(x, y, 0.0)
}

fn leg(crank: f64) -> Pose {
    let pin = Vec3::new(crank.cos(), crank.sin(), 0.0);
    let low = meet(pin, ROD, point(LOWER), LOWER_ROCKER);
    let knee = beyond(pin, low, ARM, ARM_BEND);
    let hip = meet(knee, THIGH, point(UPPER), UPPER_ROCKER);
    let foot = beyond(hip, knee, SHANK, SHANK_BEND);
    Pose {
        pin,
        low,
        knee,
        hip,
        foot,
    }
}

/// Mean height and body travel per crank turn of the lower foot of two legs half a turn apart,
/// in metres; the round foot rolls as the shank turns.
fn gait() -> (f64, f64) {
    let n = 720;
    let (mut mean, mut travel) = (0.0, 0.0);
    for i in 0..n {
        let a = TAU * i as f64 / n as f64;
        let bear = |a: f64| {
            let (p, q) = (leg(a).foot, leg(a + PI).foot);
            if p.y < q.y { (p.y, a) } else { (q.y, a + PI) }
        };
        let (low, phase) = bear(a);
        let h = TAU / n as f64;
        mean += low / n as f64;
        let (p, q) = (leg(phase - 0.5 * h), leg(phase + 0.5 * h));
        let turn = (p.foot - p.hip).cross(q.foot - q.hip).z / (p.foot - p.hip).length_squared();
        travel += p.foot.x - q.foot.x - turn * FOOT / SCALE;
    }
    (mean * SCALE, travel * SCALE)
}

/// A drawn and simulated link: its body and the joint points in its own frame.
struct Link {
    body: BodyHandle,
    points: Vec<Vec3>,
    radius: f64,
    color: Color32,
}

struct WalkingLinkage {
    world: RigidWorld,
    chassis: BodyHandle,
    crank: BodyHandle,
    links: Vec<Link>,
    closures: Vec<JointHandle>,
    motor: JointHandle,
    time: f64,
    turned: f64,
    gap: f64,
    heights: [f64; 2],
    lean: f64,
}

/// Body whose origin is the mean of `points`, with the inertia of a slender link.
fn link(world: &mut RigidWorld, points: &[Vec3], mass: f64) -> Result<(BodyHandle, Vec<Vec3>)> {
    let centre = points.iter().copied().sum::<Vec3>() / points.len() as f64;
    let reach = points
        .iter()
        .map(|p| (*p - centre).length_squared())
        .sum::<f64>()
        / points.len() as f64;
    let inertia = Vec3::new(0.6, 0.6, 1.0) * (mass * (0.7 * reach + 2.0e-4));
    let body = rigid::body(world, Transform::from_translation(centre), mass, inertia)?;
    Ok((body, points.iter().map(|&p| p - centre).collect()))
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, MU)?;
    let lowest = PLANES
        .iter()
        .flat_map(|&(_, phase)| [leg(phase).foot.y, leg(PI - phase).foot.y])
        .fold(f64::INFINITY, f64::min);
    let axle = Vec3::Y * (FOOT - lowest * SCALE + 0.004);
    let chassis = rigid::body(
        &mut world,
        Transform::from_translation(axle),
        BODY_MASS,
        Vec3::new(0.7, 0.5, 0.5),
    )?;
    let crank = rigid::body(
        &mut world,
        Transform::from_translation(axle),
        1.5,
        Vec3::new(0.03, 0.03, 0.01),
    )?;
    let hinge = JointType::Revolute;
    let motor = rigid::joint(&mut world, Some(chassis), crank, hinge, axle, Vec3::Z)?;
    let (mut links, mut closures) = (Vec::new(), Vec::new());
    for (z, phase) in PLANES {
        for side in [1.0, -1.0] {
            let p = leg(if side > 0.0 { phase } else { PI - phase });
            let at = |p: Vec3| axle + Vec3::new(side * p.x * SCALE, p.y * SCALE, z);
            let [pin, low, knee, hip, foot] = [p.pin, p.low, p.knee, p.hip, p.foot].map(at);
            let (upper, lower) = (at(point(UPPER)), at(point(LOWER)));
            let mut add = |world: &mut RigidWorld, points: &[Vec3], mass, radius, color| {
                let (body, points) = link(world, points, mass)?;
                links.push(Link {
                    body,
                    points,
                    radius,
                    color,
                });
                Result::Ok(body)
            };
            let rod = add(&mut world, &[pin, low, knee], 0.25, 0.011, palette::IVORY)?;
            let below = add(&mut world, &[lower, low], 0.25, 0.012, palette::VIOLET)?;
            let above = add(&mut world, &[upper, hip], 0.25, 0.012, palette::TEAL)?;
            let shin = add(&mut world, &[hip, knee, foot], 0.6, 0.014, palette::AMBER)?;
            rigid::joint(&mut world, Some(crank), rod, hinge, pin, Vec3::Z)?;
            rigid::joint(&mut world, Some(chassis), below, hinge, lower, Vec3::Z)?;
            rigid::joint(&mut world, Some(chassis), above, hinge, upper, Vec3::Z)?;
            rigid::joint(&mut world, Some(above), shin, hinge, hip, Vec3::Z)?;
            for (other, at) in [(below, low), (shin, knee)] {
                let desc =
                    rigid::joint_desc(&world, Some(rod), other, JointType::Ball, at, Vec3::Z)?;
                closures.push(world.scene.insert_rigid_loop_joint(desc)?);
            }
            let local = foot - world.scene.body_pose(shin)?.position;
            let mut desc =
                molla_sim::runtime::ColliderDesc::new(ColliderGeometry::Ball { radius: FOOT });
            desc.parent = Some(shin);
            desc.friction = MU;
            desc.pose = Transform::from_translation(local);
            world.scene.insert_collider(desc)?;
        }
    }
    Ok(Box::new(WalkingLinkage {
        world,
        chassis,
        crank,
        links,
        closures,
        motor,
        time: 0.0,
        turned: 0.0,
        gap: 0.0,
        heights: [f64::INFINITY, f64::NEG_INFINITY],
        lean: 0.0,
    }))
}

impl WalkingLinkage {
    fn pose(&self, b: BodyHandle) -> Transform {
        self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY)
    }

    fn travel(&self) -> f64 {
        self.pose(self.chassis).position.x
    }
}

impl Scene for WalkingLinkage {
    fn step(&mut self, dt: f64) -> Result<()> {
        let speed = SPEED * ((self.time + dt) / RAMP).min(1.0);
        self.world.scene.set_joint_motor(
            self.motor,
            JointAxis::AngX,
            JointMotor {
                mode: JointTargetMode::Velocity,
                target_velocity: speed,
                damping: 60.0,
                max_force: 120.0,
                ..Default::default()
            },
        )?;
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            self.time += h;
            let (body, crank) = (self.chassis, self.crank);
            let rate = |b| Result::Ok(self.world.scene.body_velocity(b)?.angular.z);
            self.turned += (rate(crank)? - rate(body)?) * h;
        }
        for &joint in &self.closures {
            let (a, b) = rigid::joint_anchors(&self.world, joint)?;
            self.gap = self.gap.max((a - b).length());
        }
        let pose = self.pose(self.chassis);
        self.lean = self
            .lean
            .max((pose.rotation * Vec3::Y).y.clamp(-1.0, 1.0).acos());
        if self.time > RAMP {
            let y = pose.position.y;
            self.heights = [self.heights[0].min(y), self.heights[1].max(y)];
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let x = self.pose(self.chassis).position.x;
        canvas.focus = Some(Vec3::new(x + 0.1, 0.42, 0.0));
        for i in -2..16 {
            let x = i as f64 * 0.5;
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.001, 1.05)),
                Vec3::new(0.012, 0.002, if i % 2 == 0 { 0.12 } else { 0.06 }),
                palette::CORAL,
            );
        }
        for link in &self.links {
            let pose = self.pose(link.body);
            let at: Vec<Vec3> = link
                .points
                .iter()
                .map(|&p| pose.transform_point(p))
                .collect();
            for pair in at.windows(2) {
                canvas.capsule(pair[0], pair[1], link.radius, link.color);
            }
            if at.len() == 3 {
                canvas.capsule(at[0], at[2], 0.6 * link.radius, link.color);
            }
            let pin = pose.rotation * Vec3::Z * 0.022;
            for &p in &at[..2] {
                canvas.cylinder(p - pin, p + pin, 0.016, palette::GRAPHITE);
            }
            if link.color == palette::AMBER {
                canvas.ball(at[2], FOOT, palette::CORAL);
            }
        }
        let body = self.pose(self.chassis);
        let at = |x: f64, y: f64, z: f64| body.transform_point(Vec3::new(x, y, z) * SCALE);
        for side in [-1.0, 1.0] {
            for z in [-3.9, -2.85, -1.8, 1.8, 2.85, 3.9] {
                let (u, l) = (
                    at(side * UPPER.0, UPPER.1, z),
                    at(side * LOWER.0, LOWER.1, z),
                );
                canvas.capsule(u, l, 0.011, palette::STEEL);
            }
            for (x, y) in [UPPER, LOWER] {
                canvas.capsule(
                    at(side * x, y, -3.95),
                    at(side * x, y, 3.95),
                    0.014,
                    palette::STEEL,
                );
            }
        }
        canvas.cuboid(
            body.compose(&Transform::from_translation(Vec3::Y * 0.3 * SCALE)),
            Vec3::new(0.075, 0.13, 0.14),
            palette::SKY,
        );
        canvas.cylinder(
            at(0.0, 0.0, -4.0),
            at(0.0, 0.0, 4.0),
            0.012,
            palette::GRAPHITE,
        );
        let crank = self.pose(self.crank);
        for (z, phase) in PLANES {
            let pin = Vec3::new(phase.cos() * SCALE, phase.sin() * SCALE, z);
            let hub = crank.transform_point(Vec3::Z * z);
            let pin = crank.transform_point(pin);
            canvas.capsule(hub, pin, 0.018, palette::ROSE);
        }
        canvas.text(format!("crank turns      {:6.2}", self.turned / TAU));
        canvas.text(format!("distance walked  {:6.2} m", self.travel()));
        canvas.text(format!(
            "per crank turn   {:6.3} m   linkage geometry {:5.3} m",
            self.travel() / (self.turned / TAU).max(0.1),
            gait().1
        ));
        canvas.text(format!("widest loop gap  {:7.4} mm", self.gap * 1e3));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        let low = self
            .links
            .iter()
            .filter(|l| l.color == palette::AMBER)
            .map(|l| self.pose(l.body).transform_point(l.points[2]).y - FOOT)
            .fold(f64::INFINITY, f64::min);
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(low),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let (low, stride) = gait();
        let turns = self.turned / TAU;
        let middle = 0.5 * (self.heights[0] + self.heights[1]);
        vec![
            Check::at_least("distance walked", self.travel(), 4.0, "m"),
            Check::at_most(
                "travel per turn off the geometry",
                100.0 * (self.travel() / turns / stride - 1.0).abs(),
                5.0,
                "%",
            ),
            Check::at_most(
                "axle height off the geometry",
                (middle - (FOOT - low)).abs() * 1e3,
                10.0,
                "mm",
            ),
            Check::at_most(
                "rise and fall of the axle",
                (self.heights[1] - self.heights[0]) * 1e3,
                20.0,
                "mm",
            ),
            Check::at_most("largest lean", self.lean.to_degrees(), 3.0, "deg"),
            Check::at_most("widest loop gap", self.gap * 1e3, 1.0, "mm"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leg_links_keep_their_lengths_over_a_turn() {
        for i in 0..72 {
            let p = leg(TAU * f64::from(i) / 72.0);
            let near = |a: Vec3, b: Vec3, l: f64| ((a - b).length() - l).abs() < 1e-9;
            assert!(near(p.low, point(LOWER), LOWER_ROCKER) && near(p.pin, p.low, ROD));
            assert!(near(p.hip, point(UPPER), UPPER_ROCKER) && near(p.hip, p.knee, THIGH));
        }
    }
}
