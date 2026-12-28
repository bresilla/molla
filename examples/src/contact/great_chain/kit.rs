//! Parts of the great chain: each is a collider and what is drawn of it, so the two never differ.

use crate::harness::prelude::*;
use crate::harness::rigid::{Part, Solid};
use eframe::egui::Color32;
use molla_sim::CoefficientCombineRule;
use molla_sim::ColliderMass;
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::ColliderDesc;

/// Density of a weight (kg/m³).
const STEEL: f64 = 7800.0;

fn weight_radius(mass: f64) -> f64 {
    (0.75 * mass / (std::f64::consts::PI * STEEL)).cbrt()
}

/// Share of a value that is used, 1 unless `GREAT_CHAIN_name` says otherwise: to try all stages with
/// smoother or rougher parts (GRIP), another BOUNCE, or cloths of another stiffness (CLOTH).
pub fn share(name: &str) -> f64 {
    let share = std::env::var(format!("GREAT_CHAIN_{name}")).ok();
    share.and_then(|share| share.parse().ok()).unwrap_or(1.0)
}

/// Friction and bounce of a part, and its colour.
#[derive(Clone, Copy)]
pub struct Stuff {
    pub friction: f64,
    pub bounce: f64,
    pub color: Color32,
}

pub const fn stuff(friction: f64, color: Color32) -> Stuff {
    Stuff {
        friction,
        bounce: 0.0,
        color,
    }
}

enum Shape {
    Box(Vec3),
    Ball(f64),
    /// Rod along the points, seen from the body; one that is only seen weighs nothing.
    Rod {
        points: Vec<Vec3>,
        radius: f64,
        weighs: bool,
    },
}

struct Piece {
    body: BodyHandle,
    pose: Transform,
    shape: Shape,
    color: Color32,
    /// Whether bodies touch it; else only its picture is there.
    solid: bool,
    /// Bodies that belong on a part that is only seen.
    bears: Vec<BodyHandle>,
}

/// The parts of one stage.
#[derive(Default)]
pub struct Kit {
    pieces: Vec<Piece>,
    /// Weights that balance levers: body, place in it and mass (kg).
    weights: Vec<(BodyHandle, Vec3, f64)>,
}

fn collider(
    world: &mut RigidWorld,
    body: BodyHandle,
    pose: Transform,
    shape: ColliderGeometry,
    of: Stuff,
) -> Result<()> {
    let mut desc = ColliderDesc::new(shape);
    desc.parent = Some(body);
    desc.pose = pose;
    desc.mass = ColliderMass::Mass(0.0);
    desc.friction = of.friction * share("GRIP");
    desc.restitution = of.bounce;
    desc.contact_material.friction_combine = CoefficientCombineRule::Max;
    world.scene.insert_collider(desc)?;
    Ok(())
}

impl Kit {
    fn piece(&mut self, body: BodyHandle, pose: Transform, shape: Shape, color: Color32) {
        self.pieces.push(Piece {
            body,
            pose,
            shape,
            color,
            solid: false,
            bears: Vec::new(),
        });
    }

    /// Says that the part made last touches bodies, as its collider does.
    fn solid(&mut self) {
        if let Some(piece) = self.pieces.last_mut() {
            piece.solid = true;
        }
    }

    /// Says that `bodies` belong on the part made last, which is only seen: a lever on its axle, a ball on
    /// its string.
    pub fn bears(&mut self, bodies: &[BodyHandle]) {
        if let Some(piece) = self.pieces.last_mut() {
            piece.bears.extend_from_slice(bodies);
        }
    }

    /// Every box, ball and straight piece of rod where it is now.
    #[cfg(test)]
    pub fn solids(&self, world: &RigidWorld) -> Vec<super::gaps::Solid> {
        use molla_sim::ShapeGeometry;
        let mut out = Vec::new();
        for piece in &self.pieces {
            let Ok(pose) = world.scene.body_pose(piece.body) else {
                continue;
            };
            let pose = pose.compose(&piece.pose);
            let parts = match &piece.shape {
                Shape::Box(half) => {
                    vec![(
                        ShapeGeometry::Box {
                            half_extents: *half,
                        },
                        pose,
                        half.length(),
                    )]
                }
                Shape::Ball(radius) => {
                    vec![(ShapeGeometry::Sphere { radius: *radius }, pose, *radius)]
                }
                Shape::Rod { points, radius, .. } => {
                    let part = |pair: &[Vec3]| {
                        let [a, b] = [pair[0], pair[1]].map(|p| pose.transform_point(p));
                        let half_height = 0.5 * a.distance(b);
                        let turn = Quat::from_rotation_arc(Vec3::Y, (b - a).normalize());
                        let shape = ShapeGeometry::Capsule {
                            half_height,
                            radius: *radius,
                        };
                        (
                            shape,
                            Transform::new((a + b) * 0.5, turn),
                            half_height + radius,
                        )
                    };
                    points.windows(2).map(part).collect()
                }
            };
            for (shape, pose, reach) in parts {
                out.push(super::gaps::Solid {
                    body: piece.body,
                    shape,
                    pose,
                    reach,
                    solid: piece.solid,
                    bears: piece.bears.clone(),
                    name: format!(
                        "{} {} of body {:?} at {:.3}",
                        if piece.solid { "solid" } else { "drawn" },
                        match shape {
                            ShapeGeometry::Box { .. } => "box",
                            ShapeGeometry::Sphere { .. } => "ball",
                            _ => "rod",
                        },
                        piece.body,
                        pose.position
                    ),
                });
            }
        }
        out
    }

    /// Box on `body`, at `pose` seen from it.
    pub fn block(
        &mut self,
        world: &mut RigidWorld,
        body: BodyHandle,
        pose: Transform,
        half: Vec3,
        of: Stuff,
    ) -> Result<()> {
        let shape = ColliderGeometry::Cuboid { half_extents: half };
        collider(world, body, pose, shape, of)?;
        self.piece(body, pose, Shape::Box(half), of.color);
        self.solid();
        Ok(())
    }

    pub fn ball(
        &mut self,
        world: &mut RigidWorld,
        body: BodyHandle,
        at: Vec3,
        radius: f64,
        of: Stuff,
    ) -> Result<()> {
        let pose = Transform::from_translation(at);
        collider(world, body, pose, ColliderGeometry::Ball { radius }, of)?;
        self.piece(body, pose, Shape::Ball(radius), of.color);
        self.solid();
        Ok(())
    }

    /// Bent rod through `points`, round at the bends.
    pub fn rod(
        &mut self,
        world: &mut RigidWorld,
        body: BodyHandle,
        points: Vec<Vec3>,
        radius: f64,
        of: Stuff,
    ) -> Result<()> {
        for pair in points.windows(2) {
            let shape = ColliderGeometry::CapsuleEndpoints {
                a: pair[0],
                b: pair[1],
                radius,
            };
            collider(world, body, Transform::IDENTITY, shape, of)?;
        }
        let shape = Shape::Rod {
            points,
            radius,
            weighs: true,
        };
        self.piece(body, Transform::IDENTITY, shape, of.color);
        self.solid();
        Ok(())
    }

    /// Part that is only seen: a string, a post or a bearing.
    pub fn show(&mut self, body: BodyHandle, points: Vec<Vec3>, radius: f64, color: Color32) {
        let shape = Shape::Rod {
            points,
            radius,
            weighs: false,
        };
        self.piece(body, Transform::IDENTITY, shape, color);
    }

    /// Plate that is only seen; what it holds, sand or water, knows it by itself.
    pub fn plate(&mut self, body: BodyHandle, pose: Transform, half: Vec3, color: Color32) {
        self.piece(body, pose, Shape::Box(half), color);
    }

    /// Steel ball that balances a lever; only its weight counts, it touches nothing.
    pub fn weight(&mut self, body: BodyHandle, at: Vec3, mass: f64) {
        let pose = Transform::from_translation(at);
        self.piece(
            body,
            pose,
            Shape::Ball(weight_radius(mass)),
            palette::GRAPHITE,
        );
        self.weights.push((body, at, mass));
    }

    /// Gives `body` the mass, centre of mass and inertia of the boxes, balls and rods it is made of:
    /// `mass` spread evenly over them, and its weights on top.
    pub fn weigh(&self, world: &mut RigidWorld, body: BodyHandle, mass: f64) -> Result<()> {
        let mut solids = Vec::new();
        for piece in self.pieces.iter().filter(|p| p.body == body) {
            match &piece.shape {
                Shape::Box(half) => solids.push((piece.pose, Solid::Box(*half))),
                Shape::Ball(r) if !self.is_weight(piece) => {
                    solids.push((piece.pose, Solid::Ball(*r)));
                }
                Shape::Rod {
                    points,
                    radius,
                    weighs: true,
                } => {
                    for pair in points.windows(2) {
                        let way = pair[1] - pair[0];
                        let turn = Quat::from_rotation_arc(Vec3::Y, way.normalize());
                        let pose = Transform::new((pair[0] + pair[1]) * 0.5, turn);
                        let solid = Solid::Cylinder(*radius, 0.5 * way.length());
                        solids.push((piece.pose.compose(&pose), solid));
                    }
                }
                _ => {}
            }
        }
        let mut parts = rigid::spread(mass, &solids);
        for &(_, at, mass) in self.weights.iter().filter(|w| w.0 == body) {
            parts.push(Part {
                pose: Transform::from_translation(at),
                solid: Solid::Ball(weight_radius(mass)),
                mass,
            });
        }
        let properties = rigid::weigh(&parts);
        world.scene.set_body_mass_properties(body, properties)?;
        Ok(())
    }

    fn is_weight(&self, piece: &Piece) -> bool {
        self.weights
            .iter()
            .any(|w| w.0 == piece.body && w.1 == piece.pose.position)
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        for piece in &self.pieces {
            let Ok(pose) = world.scene.body_pose(piece.body) else {
                continue;
            };
            let pose = pose.compose(&piece.pose);
            match &piece.shape {
                Shape::Box(half) => canvas.cuboid(pose, *half, piece.color),
                Shape::Ball(radius) => canvas.ball(pose.position, *radius, piece.color),
                Shape::Rod { points, radius, .. } => {
                    for pair in points.windows(2) {
                        let [a, b] = [pair[0], pair[1]].map(|p| pose.transform_point(p));
                        canvas.rod(a, b, *radius, 12, piece.color);
                    }
                }
            }
        }
    }
}

/// Free box of `mass` with its own collider.
pub fn free_box(
    kit: &mut Kit,
    world: &mut RigidWorld,
    pose: Transform,
    half: Vec3,
    mass: f64,
    of: Stuff,
) -> Result<BodyHandle> {
    let body = rigid::body(world, pose, mass, rigid::box_inertia(mass, half))?;
    kit.block(world, body, Transform::IDENTITY, half, of)?;
    Ok(body)
}

pub fn free_ball(
    kit: &mut Kit,
    world: &mut RigidWorld,
    at: Vec3,
    radius: f64,
    mass: f64,
    of: Stuff,
) -> Result<BodyHandle> {
    let pose = Transform::from_translation(at);
    let body = rigid::body(world, pose, mass, rigid::ball_inertia(mass, radius))?;
    kit.ball(world, body, Vec3::ZERO, radius, of)?;
    Ok(body)
}

/// Sees the world after a small step, and the time since the start of the whole one.
pub type Look<'a> = dyn FnMut(&RigidWorld, f64) -> Result<()> + 'a;

/// Lets `body` turn about the Z axis through `at`, within `limits` if there are any (rad).
pub fn hinge(
    world: &mut RigidWorld,
    body: BodyHandle,
    at: Vec3,
    limits: Option<[f64; 2]>,
) -> Result<()> {
    let joint = rigid::joint(world, None, body, JointType::Revolute, at, Vec3::Z)?;
    if let Some(limits) = limits {
        world
            .scene
            .set_joint_limits(joint, JointAxis::AngX, Some(limits))?;
    }
    Ok(())
}

/// Lets `body` slide along `axis` within `limits` (m).
pub fn slide(world: &mut RigidWorld, body: BodyHandle, axis: Vec3, limits: [f64; 2]) -> Result<()> {
    let at = world.scene.body_pose(body)?.position;
    let joint = rigid::joint(world, None, body, JointType::Prismatic, at, axis)?;
    world
        .scene
        .set_joint_limits(joint, JointAxis::LinX, Some(limits))?;
    Ok(())
}

/// Every second row of nodes of a cloth as a line on it, so that its shape can be seen.
pub fn threads(canvas: &mut Canvas, points: &[Vec3], nodes: [u32; 2]) {
    let [wide, deep] = nodes.map(|n| n as usize);
    let at = |x: usize, y: usize| points[y * wide + x];
    let mut thread = |a: Vec3, b: Vec3| canvas.capsule(a, b, 0.0015, palette::GRAPHITE);
    for x in (0..wide).step_by(2) {
        for y in 1..deep {
            thread(at(x, y - 1), at(x, y));
        }
    }
    for y in (0..deep).step_by(2) {
        for x in 1..wide {
            thread(at(x - 1, y), at(x, y));
        }
    }
}
