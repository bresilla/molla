//! Start of the chain: a ball rolls into growing dominoes, and the last one falls on a lever
//! whose other end lifts the gate of the sand box.

use crate::harness::prelude::*;
use molla_sim::CoefficientCombineRule;
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::ColliderDesc;

/// Top of the shelf the dominoes stand on, and the foot the last one falls about (m).
const SHELF: f64 = 1.68;
const FOOT: f64 = -1.80;
/// End of the shelf, far enough beyond that foot that the domino stays on it.
const EDGE: f64 = -1.68;
pub const COUNT: usize = 12;
/// Height of the last domino, and each height over the one before.
const TALLEST: f64 = 0.307;
const GROWTH: f64 = 1.13;
/// Thickness of a domino and gap to the next one, over its height.
const THICK: f64 = 0.18;
const GAP: f64 = 0.45;
const WIDTH: f64 = 0.12;
const DENSITY: f64 = 600.0;
const MU: f64 = 0.2;
const MU_SHELF: f64 = 0.9;

const BALL_RADIUS: f64 = 0.06;
const BALL_MASS: f64 = 0.45;
const RAMP_SLOPE: f64 = 0.35;
const RAMP_LENGTH: f64 = 0.55;

/// Lever: pivot, ends seen from it, half thickness and mass.
const PIVOT: Vec3 = Vec3::new(-1.25, 1.86, 0.0);
const ARMS: [f64; 2] = [-0.36, 0.26];
const THIN: f64 = 0.014;
const LEVER_MASS: f64 = 0.4;
/// Farthest the lever turns (rad).
const TURN: f64 = 0.36;

/// Pawl that drops under a knob on the gate's stem once the gate is open: hinge, length, half
/// thickness, mass and lean towards the stem (rad).
const PAWL: Vec3 = Vec3::new(-0.86, 1.56, 0.0);
const PAWL_LONG: f64 = 0.122;
const PAWL_THIN: f64 = 0.006;
const PAWL_MASS: f64 = 0.03;
const PAWL_LEAN: f64 = 0.76;

pub struct Start {
    pub ball: BodyHandle,
    pub dominoes: Vec<BodyHandle>,
    lever: BodyHandle,
    pawl: BodyHandle,
}

/// Height and middle of the foot of every domino along the shelf.
fn row() -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(COUNT);
    let mut height = TALLEST;
    let mut right = FOOT;
    for _ in 0..COUNT {
        out.push((height, right - 0.5 * THICK * height));
        let next = height / GROWTH;
        right -= THICK * height + GAP * next;
        height = next;
    }
    out.reverse();
    out
}

fn half(height: f64) -> Vec3 {
    Vec3::new(THICK * height, height, WIDTH) * 0.5
}

/// Shelf and ramp as pose and half extents.
fn stand() -> [(Transform, Vec3); 2] {
    let left = row()[0].1 - 0.22;
    let normal = Vec3::new(RAMP_SLOPE.sin(), RAMP_SLOPE.cos(), 0.0);
    let up = Vec3::new(-RAMP_SLOPE.cos(), RAMP_SLOPE.sin(), 0.0);
    let foot = Vec3::new(left, SHELF, 0.0);
    [
        (
            Transform::from_translation(Vec3::new(0.5 * (left + EDGE), SHELF - 0.02, 0.0)),
            Vec3::new(0.5 * (EDGE - left), 0.02, 0.09),
        ),
        (
            Transform::new(
                foot + up * (0.5 * RAMP_LENGTH) - normal * 0.02,
                Quat::from_rotation_z(-RAMP_SLOPE),
            ),
            Vec3::new(0.5 * RAMP_LENGTH, 0.02, 0.09),
        ),
    ]
}

fn ball_start() -> Vec3 {
    let (ramp, half) = stand()[1];
    ramp.transform_point(Vec3::new(0.05 - half.x, half.y + BALL_RADIUS, 0.0))
}

fn rough(half_extents: Vec3, friction: f64) -> ColliderDesc {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
    desc.friction = friction;
    desc.contact_material.friction_combine = CoefficientCombineRule::Max;
    desc
}

/// Middle of the lever's bar seen from the pivot, and half its length.
fn bar() -> (f64, f64) {
    (0.5 * (ARMS[0] + ARMS[1]), 0.5 * (ARMS[1] - ARMS[0]))
}

/// The start of the chain; without `reach` the last domino is missing.
pub fn add(world: &mut RigidWorld, reach: bool) -> Result<Start> {
    for (pose, half) in stand() {
        let stand = rigid::fixed(world, pose)?;
        let mut desc = rough(half, MU_SHELF);
        desc.parent = Some(stand);
        world.scene.insert_collider(desc)?;
    }
    let mut dominoes = Vec::new();
    for (height, x) in row().into_iter().take(COUNT - usize::from(!reach)) {
        let half = half(height);
        let mass = DENSITY * 8.0 * half.x * half.y * half.z;
        let at = Transform::from_translation(Vec3::new(x, SHELF + half.y, 0.0));
        let domino = rigid::body(world, at, mass, rigid::box_inertia(mass, half))?;
        let mut desc = rough(half, MU);
        desc.parent = Some(domino);
        world.scene.insert_collider(desc)?;
        dominoes.push(domino);
    }
    let ball = rigid::body(
        world,
        Transform::from_translation(ball_start()),
        BALL_MASS,
        rigid::ball_inertia(BALL_MASS, BALL_RADIUS),
    )?;
    let shape = ColliderGeometry::Ball {
        radius: BALL_RADIUS,
    };
    rigid::collider(world, ball, shape, 0.5, 0.0)?;

    let (middle, long) = bar();
    let size = Vec3::new(long, THIN, 0.03);
    let at = Transform::from_translation(PIVOT + Vec3::X * middle);
    let lever = rigid::body(world, at, LEVER_MASS, rigid::box_inertia(LEVER_MASS, size))?;
    let hinge = rigid::joint(world, None, lever, JointType::Revolute, PIVOT, Vec3::Z)?;
    world
        .scene
        .set_joint_limits(hinge, JointAxis::AngX, Some([0.0, TURN]))?;
    let shape = ColliderGeometry::Cuboid { half_extents: size };
    rigid::collider(world, lever, shape, 0.1, 0.0)?;
    let lean = Quat::from_rotation_z(PAWL_LEAN);
    let size = Vec3::new(PAWL_THIN, 0.5 * PAWL_LONG, 0.02);
    let pose = Transform::new(PAWL + lean * (Vec3::Y * size.y), lean);
    let pawl = rigid::body(world, pose, PAWL_MASS, rigid::box_inertia(PAWL_MASS, size))?;
    let hinge = rigid::joint(world, None, pawl, JointType::Revolute, PAWL, Vec3::Z)?;
    world
        .scene
        .set_joint_limits(hinge, JointAxis::AngX, Some([-0.7, 0.05]))?;
    let shape = ColliderGeometry::Cuboid { half_extents: size };
    rigid::collider(world, pawl, shape, 0.1, 0.0)?;
    Ok(Start {
        ball,
        dominoes,
        lever,
        pawl,
    })
}

/// Stem on a gate whose top is at `gate_top`, the crossbar the lever lifts and the knob the pawl
/// holds: middle and half extents in the world.
pub fn hook(gate_top: f64) -> [(Vec3, Vec3); 3] {
    let tip = PIVOT.x + ARMS[1];
    let bar = PIVOT.y + THIN + 0.012;
    [
        (
            Vec3::new(tip + 0.03, 0.5 * (gate_top + bar), 0.0),
            Vec3::new(0.01, 0.5 * (bar - gate_top) + 0.01, 0.03),
        ),
        (Vec3::new(tip, bar, 0.0), Vec3::new(0.04, 0.01, 0.03)),
        (
            Vec3::new(tip + 0.055, PAWL.y + 0.04, 0.0),
            Vec3::new(0.015, 0.008, 0.02),
        ),
    ]
}

impl Start {
    /// Number of dominoes that lean by more than `angle`.
    pub fn fallen(&self, world: &RigidWorld, angle: f64) -> usize {
        let leans = |body: &&BodyHandle| {
            let pose = world.scene.body_pose(**body);
            pose.is_ok_and(|p| (p.rotation * Vec3::Y).y < angle.cos())
        };
        self.dominoes.iter().filter(leans).count()
    }

    /// Energy of the ball's motion, and what the dominoes have given up by falling (J).
    pub fn energies(&self, world: &RigidWorld) -> Result<[f64; 2]> {
        let ball = rigid::energy(world, &[self.ball])?;
        let height = world.scene.body_pose(self.ball)?.position.y;
        let motion = ball - BALL_MASS * 9.81 * height;
        let mut given = 0.0;
        for (&domino, (height, _)) in self.dominoes.iter().zip(row()) {
            let half = half(height);
            let mass = DENSITY * 8.0 * half.x * half.y * half.z;
            let fallen = SHELF + half.y - world.scene.body_pose(domino)?.position.y;
            given += mass * 9.81 * fallen;
        }
        Ok([motion, given])
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        for (pose, half) in stand() {
            canvas.cuboid(pose, half, palette::GRAPHITE);
        }
        if let Ok(pose) = world.scene.body_pose(self.ball) {
            canvas.ball(pose.position, BALL_RADIUS, palette::AMBER);
        }
        for (&domino, (height, _)) in self.dominoes.iter().zip(row()) {
            if let Ok(pose) = world.scene.body_pose(domino) {
                canvas.cuboid(pose, half(height), palette::SKY);
            }
        }
        if let Ok(pose) = world.scene.body_pose(self.lever) {
            canvas.cuboid(pose, Vec3::new(bar().1, THIN, 0.03), palette::CORAL);
        }
        canvas.ball(PIVOT, 0.022, palette::STEEL);
        if let Ok(pose) = world.scene.body_pose(self.pawl) {
            let half = Vec3::new(PAWL_THIN, 0.5 * PAWL_LONG, 0.02);
            canvas.cuboid(pose, half, palette::AMBER);
        }
        canvas.ball(PAWL, 0.014, palette::STEEL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the start with a bare gate for five seconds: lift of the gate (m), fallen dominoes.
    fn run(reach: bool) -> (f64, usize) {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 2;
        let start = add(&mut world, reach).unwrap();
        let at = Vec3::new(-1.01, 1.357, 0.0);
        let pose = Transform::from_translation(at);
        let gate = rigid::body(&mut world, pose, 0.5, Vec3::splat(0.01)).unwrap();
        let slide =
            rigid::joint(&mut world, None, gate, JointType::Prismatic, at, Vec3::Y).unwrap();
        world
            .scene
            .set_joint_limits(slide, JointAxis::LinX, Some([0.0, 0.1]))
            .unwrap();
        for (middle, half_extents) in hook(1.412) {
            let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
            desc.parent = Some(gate);
            desc.pose = Transform::from_translation(middle - at);
            desc.friction = 0.1;
            world.scene.insert_collider(desc).unwrap();
        }
        let lift = |world: &RigidWorld| world.scene.body_pose(gate).unwrap().position.y - at.y;
        for i in 0..1500 {
            world.step(1.0 / 300.0).unwrap();
            if i % 60 == 0 {
                let ball = world.scene.body_pose(start.ball).unwrap().position;
                println!(
                    "t {:.2} ball {:.3} {:.3} fallen {} lift {:.1} mm",
                    f64::from(i) / 300.0,
                    ball.x,
                    ball.y,
                    start.fallen(&world, 0.1),
                    1e3 * lift(&world)
                );
            }
        }
        (lift(&world), start.fallen(&world, 0.5))
    }

    #[test]
    fn the_ball_topples_the_row_and_the_last_domino_holds_the_gate_open() {
        let (lift, fallen) = run(true);
        assert_eq!(fallen, COUNT);
        assert!(lift > 0.05, "{lift}");
    }

    #[test]
    fn without_the_last_domino_the_gate_stays_shut() {
        let (lift, fallen) = run(false);
        assert_eq!(fallen, COUNT - 1);
        assert!(lift < 1e-3, "{lift}");
    }
}
