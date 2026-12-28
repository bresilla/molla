//! A chain on a table with its end over the edge, held back by a hook. A weight on the other end
//! of the hook lifts it, and the chain runs off the table.

use super::{ALUMINIUM, STEEL, made};
use crate::harness::prelude::*;
use crate::harness::rigid::{Part, Solid};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::FRAC_PI_2;

const CHAIN: u32 = 1 << 13;
/// Links of the chain, their length along the chain, radius and mass.
const LINKS: usize = 22;
const PITCH: f64 = 0.04;
const RADIUS: f64 = 0.01;
const LINK: f64 = 0.04;
/// Ball at the lower end and block at the upper end.
const BALL: f64 = 0.03;
const BALL_MASS: f64 = 0.3;
const BLOCK: Vec3 = Vec3::new(0.012, 0.012, 0.035);
const BLOCK_MASS: f64 = 0.05;
/// Radius of the table's edge, its length, thickness and half depth, and its friction.
const EDGE: f64 = 0.03;
const TABLE: [f64; 3] = [0.88, 0.03, 0.09];
pub const FRICTION: f64 = 0.2;
/// Hook: its hinge above the table, the reach to its teeth and to the pad under the weight,
/// the rod both sit on, and the block that keeps the teeth down with half its size.
const HINGE: Vec3 = Vec3::new(0.80, 0.005, 0.0);
const REACH: f64 = 0.15;
const ROD: f64 = 0.008;
const KEEPER: (Vec3, f64) = (Vec3::new(-0.09, 0.06, 0.0), 0.012);
const OPEN: f64 = 0.35;
const TOOTH: f64 = 0.008;
/// Top of the pad and its middle, seen from the edge of the table; it lies `back` behind it.
pub fn pad(back: f64) -> Vec3 {
    Vec3::new(HINGE.x + REACH, 0.053, -back)
}

pub struct TableChain {
    pub links: Vec<BodyHandle>,
    pub ball: BodyHandle,
    pub block: BodyHandle,
    pub hook: BodyHandle,
    back: f64,
    friction: f64,
    place: Transform,
    ends: Vec<f64>,
}

/// Point of the resting chain's middle line, `s` along it from the block.
fn line(s: f64) -> Vec3 {
    let r = EDGE + RADIUS;
    let flat = HINGE.x - REACH + TOOTH + BLOCK.x - EDGE;
    let bend = FRAC_PI_2 * r;
    if s < flat {
        Vec3::new(EDGE + flat - s, RADIUS, 0.0)
    } else if s < flat + bend {
        let a = (s - flat) / r;
        Vec3::new(EDGE - r * a.sin(), -EDGE + r * a.cos(), 0.0)
    } else {
        Vec3::new(EDGE - r, -EDGE - (s - flat - bend), 0.0)
    }
}

fn piece(
    world: &mut RigidWorld,
    body: BodyHandle,
    geometry: ColliderGeometry,
    pose: Transform,
    friction: f64,
    group: u32,
) -> Result<()> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    desc.pose = pose;
    desc.friction = friction;
    desc.memberships = group;
    desc.filter = !group;
    world.scene.insert_collider(desc)?;
    Ok(())
}

/// Boxes of the hook about its hinge: two teeth beside the chain, their bridge and bar, and bar
/// and pad `back` behind them.
fn hook(back: f64) -> [(Vec3, Vec3); 6] {
    let tooth = |z: f64| {
        let half = Vec3::new(TOOTH, 0.024, 0.009);
        (Vec3::new(-REACH, 0.0235, z), half)
    };
    [
        tooth(-0.026),
        tooth(0.026),
        (Vec3::new(-REACH, 0.04, 0.0), Vec3::new(TOOTH, 0.008, 0.035)),
        (
            Vec3::new(-0.5 * REACH, 0.04, 0.0),
            Vec3::new(0.5 * REACH, 0.008, 0.012),
        ),
        (
            Vec3::new(0.5 * REACH, 0.04, -back),
            Vec3::new(0.5 * REACH, 0.008, 0.012),
        ),
        (Vec3::new(REACH, 0.04, -back), Vec3::new(0.02, 0.008, 0.03)),
    ]
}

/// The hook about its hinge: its boxes, the rod along the hinge and the block on its bar.
fn hook_parts(back: f64, keeper: f64) -> Vec<Part> {
    let at = Transform::from_translation;
    let middle = Vec3::Z * (-0.5 * back);
    let rod = Transform::new(middle, Quat::from_rotation_x(FRAC_PI_2));
    let mut parts = vec![
        made(rod, Solid::Cylinder(ROD, 0.5 * back + 0.05), ALUMINIUM),
        made(
            at(KEEPER.0),
            Solid::Box(Vec3::splat(KEEPER.1)),
            keeper * STEEL,
        ),
    ];
    for (middle, half) in hook(back) {
        parts.push(made(at(middle), Solid::Box(half), ALUMINIUM));
    }
    parts
}

/// The table with the top of its left edge at `place`, chain and hook on it, and the hook's pad
/// `back` behind them.
#[allow(dead_code)]
pub fn add(world: &mut RigidWorld, place: Transform, back: f64) -> Result<TableChain> {
    add_rubbing(world, place, back, FRICTION, 1.0)
}

/// [`add`] with a friction of the chain's own and `keeper` times the weight that shuts the hook.
pub fn add_rubbing(
    world: &mut RigidWorld,
    place: Transform,
    back: f64,
    friction: f64,
    keeper: f64,
) -> Result<TableChain> {
    let chain = build(world, place, back, friction, keeper)?;
    let poses = rest(back, friction, keeper)?;
    for (body, pose) in chain.bodies().into_iter().zip(poses) {
        world.scene.set_body_pose(body, place.compose(&pose))?;
    }
    Ok(chain)
}

/// Poses of all bodies, seen from the table, once the chain has settled against the shut hook in
/// a world of its own: straight links cannot follow the round edge, so the line they are drawn in
/// is only a first guess. The last half second runs undamped and slower than 1 mm/s.
fn rest(back: f64, friction: f64, keeper: f64) -> Result<Vec<Transform>> {
    const STEP: f64 = 1.0 / 300.0;
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    let chain = build(&mut world, Transform::IDENTITY, back, friction, keeper)?;
    let bodies = chain.bodies();
    let mut quiet = 0;
    for step in 0..3000 {
        world.step(STEP)?;
        let mut fastest: f64 = 0.0;
        for &body in &bodies {
            let mut speed = world.scene.body_velocity(body)?;
            fastest = fastest.max(speed.linear.length() + 0.1 * speed.angular.length());
            if step < 300 {
                speed.linear *= 0.9;
                speed.angular *= 0.9;
                world.scene.set_body_velocity(body, speed)?;
            }
        }
        quiet = if step < 300 || fastest > 1.0e-3 {
            0
        } else {
            quiet + 1
        };
        if quiet == 150 {
            let poses = bodies.iter().map(|&body| world.scene.body_pose(body));
            return Ok(poses.collect::<std::result::Result<_, _>>()?);
        }
    }
    Err("the chain does not come to rest on its table".into())
}

/// Table, chain and hook, with the links along [`line`].
fn build(
    world: &mut RigidWorld,
    place: Transform,
    back: f64,
    friction: f64,
    keeper: f64,
) -> Result<TableChain> {
    let axis = place.rotation * Vec3::Z;
    let seat = |p: Vec3| place.transform_point(p);
    let table = rigid::fixed(world, place)?;
    let [long, thick, deep] = TABLE;
    let half = Vec3::new(0.5 * (long - EDGE), thick, deep);
    let top = Transform::from_translation(Vec3::new(EDGE + half.x, -thick, 0.0));
    piece(
        world,
        table,
        ColliderGeometry::Cuboid { half_extents: half },
        top,
        friction,
        1,
    )?;
    let round = ColliderGeometry::Capsule {
        radius: EDGE,
        half_height: deep,
    };
    let edge = Transform::new(
        Vec3::new(EDGE, -EDGE, 0.0),
        Quat::from_rotation_x(FRAC_PI_2),
    );
    piece(world, table, round, edge, friction, 1)?;

    let at = line(0.0).with_y(BLOCK.y);
    let block = rigid::body(
        world,
        Transform::new(seat(at), place.rotation),
        BLOCK_MASS,
        rigid::box_inertia(BLOCK_MASS, BLOCK),
    )?;
    let shape = ColliderGeometry::Cuboid {
        half_extents: BLOCK,
    };
    piece(world, block, shape, Transform::IDENTITY, friction, CHAIN)?;
    let mut links = Vec::new();
    let mut ends = Vec::new();
    let mut last = block;
    for i in 0..LINKS {
        let (a, b) = (line(PITCH * i as f64), line(PITCH * (i + 1) as f64));
        let along = b - a;
        let length = along.length();
        let turn = place.rotation * Quat::from_rotation_arc(Vec3::Y, along / length);
        let pose = Transform::new(seat(0.5 * (a + b)), turn);
        let half = Vec3::new(RADIUS, 0.5 * length, RADIUS);
        let link = rigid::body(world, pose, LINK, rigid::box_inertia(LINK, half))?;
        let shape = ColliderGeometry::Capsule {
            radius: RADIUS,
            half_height: 0.5 * length - 0.25 * RADIUS,
        };
        piece(world, link, shape, Transform::IDENTITY, friction, CHAIN)?;
        rigid::joint(world, Some(last), link, JointType::Revolute, seat(a), axis)?;
        links.push(link);
        ends.push(0.5 * length);
        last = link;
    }
    let end = line(PITCH * LINKS as f64);
    let ball = rigid::body(
        world,
        Transform::new(seat(end - Vec3::Y * BALL), place.rotation),
        BALL_MASS,
        rigid::ball_inertia(BALL_MASS, BALL),
    )?;
    let shape = ColliderGeometry::Ball { radius: BALL };
    piece(world, ball, shape, Transform::IDENTITY, friction, CHAIN)?;
    rigid::joint(
        world,
        Some(last),
        ball,
        JointType::Revolute,
        seat(end),
        axis,
    )?;

    let pose = Transform::new(seat(HINGE), place.rotation);
    let hook_body = rigid::body_of(world, pose, &hook_parts(back, keeper))?;
    for (at, half) in hook(back) {
        let pose = Transform::from_translation(at);
        let shape = ColliderGeometry::Cuboid { half_extents: half };
        piece(world, hook_body, shape, pose, friction, 1)?;
    }
    let hinge = rigid::joint(
        world,
        None,
        hook_body,
        JointType::Revolute,
        seat(HINGE),
        -axis,
    )?;
    world
        .scene
        .set_joint_limits(hinge, JointAxis::AngX, Some([0.0, OPEN]))?;
    Ok(TableChain {
        links,
        ball,
        block,
        hook: hook_body,
        back,
        friction,
        place,
        ends,
    })
}

impl TableChain {
    /// Every body that can move.
    pub fn bodies(&self) -> Vec<BodyHandle> {
        let mut bodies = vec![self.block, self.ball, self.hook];
        bodies.extend(&self.links);
        bodies
    }

    /// How far the block has been pulled along the table (m).
    pub fn run(&self, world: &RigidWorld) -> f64 {
        let start = self.place.transform_point(line(0.0));
        let pose = world.scene.body_pose(self.block);
        pose.map_or(f64::NAN, |p| (p.position - start).with_y(0.0).length())
    }

    /// Whether something presses the hook's pad down.
    pub fn pressed(&self, world: &RigidWorld) -> bool {
        self.tilt(world) > 0.008
    }

    /// Angle by which the hook is open (rad).
    pub fn tilt(&self, world: &RigidWorld) -> f64 {
        let pose = world.scene.body_pose(self.hook);
        pose.map_or(f64::NAN, |p| {
            -2.0 * (self.place.rotation.inverse() * p.rotation).z.asin()
        })
    }

    /// Pull of what hangs over the edge, less what rubs off there, over what friction can hold
    /// on the table.
    pub fn overhang(&self, world: &RigidWorld) -> f64 {
        let (mut hangs, mut lies) = (0.0, 0.0);
        let parts = self.links.iter().map(|&link| (link, LINK));
        for (body, mass) in parts.chain([(self.ball, BALL_MASS), (self.block, BLOCK_MASS)]) {
            let Ok(pose) = world.scene.body_pose(body) else {
                return f64::NAN;
            };
            let at = self.place.inverse().transform_point(pose.position);
            if at.y < -EDGE {
                hangs += mass;
            } else if at.x > EDGE {
                lies += mass;
            }
        }
        hangs * (-self.friction * FRAC_PI_2).exp() / (self.friction * lies)
    }

    /// Whether the chain is on its way off the table.
    pub fn running(&self, world: &RigidWorld) -> bool {
        self.run(world) > 0.03
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let at = |body: BodyHandle| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        let seat = |p: Vec3| self.place.transform_point(p);
        for (i, (&link, half)) in self.links.iter().zip(&self.ends).enumerate() {
            let pose = at(link);
            let end = |y: f64| pose.transform_point(Vec3::Y * y);
            let color = if i % 2 == 0 {
                palette::SKY
            } else {
                palette::AMBER
            };
            canvas.capsule(end(-half), end(*half), RADIUS, color);
        }
        canvas.ball(at(self.ball).position, BALL, palette::CORAL);
        canvas.cuboid(at(self.block), BLOCK, palette::CORAL);
        let hook_pose = at(self.hook);
        for (at, half) in hook(self.back) {
            let pose = Transform::from_translation(at);
            canvas.cuboid(hook_pose.compose(&pose), half, palette::LIME);
        }
        let keeper = Transform::from_translation(KEEPER.0);
        canvas.cuboid(
            hook_pose.compose(&keeper),
            Vec3::splat(KEEPER.1),
            palette::ROSE,
        );
        let [long, thick, deep] = TABLE;
        let turn = self.place.rotation;
        let half = Vec3::new(0.5 * (long - EDGE), thick, deep);
        let middle = seat(Vec3::new(EDGE + half.x, -thick, 0.0));
        canvas.cuboid(Transform::new(middle, turn), half, palette::STEEL);
        let edge = |z: f64| seat(Vec3::new(EDGE, -EDGE, z));
        canvas.cylinder(edge(-deep), edge(deep), EDGE, palette::STEEL);
        for z in [-self.back - 0.045, -deep - 0.02, 0.05] {
            let post = Transform::new(seat(HINGE.with_z(z) + Vec3::Y * 0.012), turn);
            canvas.cuboid(post, Vec3::new(0.012, 0.018, 0.006), palette::GRAPHITE);
        }
        let pin = |z: f64| seat(HINGE.with_z(z));
        canvas.cylinder(pin(-self.back - 0.055), pin(0.058), ROD, palette::IVORY);
        for z in [0.0, -self.back] {
            let rise = Transform::from_translation(Vec3::new(0.0, 0.02, z));
            let half = Vec3::new(0.01, 0.022, 0.012);
            canvas.cuboid(hook_pose.compose(&rise), half, palette::LIME);
        }
        for (x, y, z) in [
            (0.22, -thick, 0.0),
            (0.7, -thick, 0.0),
            (HINGE.x, 0.0, -self.back - 0.045),
        ] {
            let top = seat(Vec3::new(x, y, z));
            canvas.cylinder(top.with_y(0.0), top, 0.018, palette::STEEL);
        }
    }
}
