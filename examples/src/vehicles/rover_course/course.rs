//! Ground of the course: decks, rough bed with rocks, logs, steps and the see-saw.

use super::way::{FINISH, LOGS, PLANK, SLIDE, STEPS_DOWN, STEPS_UP, TREAD};
use crate::harness::outdoor;
use crate::harness::prelude::*;
use molla_geometry::hull::convex_hull;
use molla_sim::runtime::{BodyDesc, ColliderDesc};
use molla_sim::{BodyParams, Heightfield, MassProperties};
use std::f64::consts::{FRAC_PI_2, TAU};

pub const RISER: f64 = 0.14;
/// Height of the decks above the floor: four steps.
pub const DECK: f64 = 4.0 * RISER;
const HALF_WIDTH: f64 = 1.0;
/// Bed of the rocks: its x and z ranges, and the height of its bumps.
const BED: [[f64; 2]; 2] = [[0.9, 3.7], [-1.0, 4.9]];
const BUMPS: f64 = 0.06;
const CELL: f64 = 0.10;
const ROCK: Color32 = Color32::from_rgb(134, 142, 154);
const LOOSE_ROCKS: usize = 7;
const LOOSE: Color32 = Color32::from_rgb(178, 186, 196);
const BED_PAINT: [Color32; 2] = [Color32::from_rgb(196, 202, 210), Color32::WHITE];
const STEP_PAINT: [Color32; 2] = [
    Color32::from_rgb(120, 180, 250),
    Color32::from_rgb(196, 222, 252),
];
const LOG_RADIUS: f64 = 0.09;
/// Slant of the logs across the way.
const SLANT: f64 = 0.36;
/// See-saw: half thickness, half width, mass and its tilt at rest.
const BOARD: [f64; 2] = [0.02, 0.62];
const BOARD_MASS: f64 = 30.0;
const TILT: f64 = 9.0 * TAU / 360.0;
/// Turning resistance of its hinge (N m s/rad).
const HINGE_DAMPING: f64 = 60.0;
/// Its centre of mass lies this far on the near side of the hinge, so the near end rests below.
const BOARD_BIAS: f64 = 0.03;

struct Rock {
    vertices: Vec<Vec3>,
    faces: Vec<[u32; 3]>,
    at: Vec3,
    loose: Option<BodyHandle>,
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        let step = self.0.wrapping_mul(6_364_136_223_846_793_005);
        self.0 = step.wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn range(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next()
    }
}

pub struct Course {
    corner: [f64; 2],
    field: Heightfield,
    field_at: Vec3,
    rocks: Vec<Rock>,
    decks: Vec<(Vec3, Vec3, Color32)>,
    pub board: BodyHandle,
    pub hinge: Vec3,
}

/// Height of the bed above the deck.
fn bumps(x: f64, z: f64) -> f64 {
    let [[x0, x1], [z0, z1]] = BED;
    let edge = |d: f64| (d / 0.35).clamp(0.0, 1.0);
    let rim = edge(x - x0) * edge(x1 - x) * edge(z - z0) * edge(z1 - z);
    let wave = |a: f64, b: f64, c: f64| (a * x + b * z + c).sin();
    let broad = wave(4.1, 1.3, 0.0) + wave(1.9, -3.7, 1.0);
    let fine = wave(3.1, 10.9, 2.0) + wave(11.3, -5.7, 0.5) + wave(-9.1, -8.3, 4.0);
    BUMPS * rim * (0.5 + 0.15 * broad + 0.066 * fine)
}

fn rock(random: &mut Random, size: f64) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let half = Vec3::new(
        size * random.range(0.85, 1.25),
        size * random.range(0.6, 0.85),
        size * random.range(0.85, 1.25),
    );
    let cloud: Vec<Vec3> = (0..18)
        .map(|k| {
            let y = 1.0 - 2.0 * (k as f64 + 0.5) / 18.0;
            let turn = 2.399_963 * k as f64 + random.range(-0.45, 0.45);
            let ring = (1.0 - y * y).sqrt();
            Vec3::new(ring * turn.cos(), y, ring * turn.sin()) * half * random.range(0.86, 1.08)
        })
        .collect();
    let hull = convex_hull(&cloud);
    (hull.vertices, hull.faces)
}

/// Rocks spread over the bed with gaps between them: their centres and sizes.
fn spread(random: &mut Random) -> Vec<([f64; 2], f64)> {
    let [[x0, x1], [z0, z1]] = BED;
    let mut out: Vec<([f64; 2], f64)> = Vec::new();
    for k in 0..2600 {
        let (size, room) = match k {
            0..250 => (random.range(0.11, 0.17), 0.09),
            250..900 => (random.range(0.05, 0.10), 0.07),
            _ => (random.range(0.018, 0.036), 0.012),
        };
        let at = [
            random.range(x0 + 0.15, x1 - 0.15),
            random.range(z0 + 0.2, z1 - 0.2),
        ];
        let free = out.iter().all(|(other, reach)| {
            let gap = (at[0] - other[0]).hypot(at[1] - other[1]);
            gap > 1.2 * (size + reach) + room
        });
        if free {
            out.push((at, size));
        }
    }
    out
}

/// Part of the ground at `pose`. It belongs to no body, so it is never tested against other ground.
fn still(
    world: &mut RigidWorld,
    pose: Transform,
    shape: ColliderGeometry,
    friction: f64,
) -> Result<()> {
    let mut desc = ColliderDesc::new(shape);
    desc.pose = pose;
    desc.friction = friction;
    world.scene.insert_collider(desc)?;
    Ok(())
}

impl Course {
    /// Point of the second leg `s` metres past the turn, `right` of its middle and `y` above
    /// the floor.
    pub fn along(&self, s: f64, y: f64, right: f64) -> Vec3 {
        Vec3::new(self.corner[0] + right, y, self.corner[1] - s)
    }

    pub fn build(world: &mut RigidWorld, corner: [f64; 2], friction: f64) -> Result<Self> {
        let field = Self::bed()?;
        let [[x0, x1], [z0, z1]] = BED;
        let field_at = Vec3::new(0.5 * (x0 + x1), DECK, 0.5 * (z0 + z1));
        let mut ground = ColliderDesc::new(ColliderGeometry::Heightfield(field.clone()));
        ground.pose = Transform::from_translation(field_at);
        ground.friction = friction;
        world.scene.insert_collider(ground)?;
        rigid::ground(world, friction)?;

        let hinge_rise = (PLANK[1] - PLANK[0]) * 0.5 * TILT.sin() + BOARD[0] * TILT.cos();
        let middle = 0.5 * (PLANK[0] + PLANK[1]);
        let hinge = Vec3::new(corner[0], DECK + hinge_rise, corner[1] - middle);
        let lying = Transform::new(hinge, Quat::from_rotation_x(TILT));
        let half = Vec3::new(BOARD[1], BOARD[0], 0.5 * (PLANK[1] - PLANK[0]));
        let board = world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(lying),
            additional_mass: Some(MassProperties {
                mass: BOARD_MASS,
                local_com: Vec3::Z * BOARD_BIAS,
                inertia: Mat3::from_diagonal(rigid::box_inertia(BOARD_MASS, half)),
            }),
            ..Default::default()
        })?;
        let mut course = Self {
            corner,
            field,
            field_at,
            rocks: Vec::new(),
            decks: Vec::new(),
            board,
            hinge,
        };
        course.add_decks(world, friction)?;
        course.add_logs(world, friction)?;
        course.add_rocks(world, friction)?;
        course.add_board(world, half, friction)?;
        Ok(course)
    }

    fn bed() -> Result<Heightfield> {
        let [[x0, x1], [z0, z1]] = BED;
        let size = [x1 - x0, z1 - z0];
        let [nx, nz] = size.map(|s| (s / CELL).round() as usize + 1);
        let mut heights = Vec::with_capacity(nx * nz);
        for j in 0..nz {
            for i in 0..nx {
                let x = x0 + size[0] * i as f64 / (nx - 1) as f64;
                let z = z0 + size[1] * j as f64 / (nz - 1) as f64;
                heights.push(bumps(x, z));
            }
        }
        Ok(Heightfield::from_scaled(
            nz,
            nx,
            heights,
            Vec3::new(size[0], 1.0, size[1]),
        )?)
    }

    /// Decks round the bed, along the second leg, and the steps.
    fn add_decks(&mut self, world: &mut RigidWorld, friction: f64) -> Result<()> {
        let [[x0, x1], [z0, z1]] = BED;
        let [cx, cz] = self.corner;
        let mut slab = |low: [f64; 2], high: [f64; 2], top: f64, colour: Color32| {
            let half = Vec3::new(
                0.5 * (high[0] - low[0]),
                0.5 * top,
                0.5 * (high[1] - low[1]),
            );
            let centre = Vec3::new(low[0] + half.x, half.y, low[1] + half.z);
            self.decks.push((centre, half, colour));
        };
        let end = cx + HALF_WIDTH;
        let tile = outdoor::TILE;
        slab([-1.1, z0], [x0, z1], DECK, tile);
        slab([x1, cz - HALF_WIDTH], [end, z1], DECK, tile);
        let low = cx - HALF_WIDTH;
        slab([low, cz - STEPS_DOWN], [end, cz - HALF_WIDTH], DECK, tile);
        for k in 0..3 {
            let top = DECK - RISER * (k + 1) as f64;
            let paint = STEP_PAINT[k % 2];
            let near = STEPS_DOWN + TREAD * k as f64;
            slab([low, cz - near - TREAD], [end, cz - near], top, paint);
            let near = STEPS_UP + TREAD * (2 - k) as f64;
            slab([low, cz - near - TREAD], [end, cz - near], top, paint);
        }
        let last = STEPS_UP + 3.0 * TREAD;
        slab([low, cz - FINISH - 1.1], [end, cz - last], DECK, tile);
        for &(centre, half, _) in &self.decks {
            let cuboid = ColliderGeometry::Cuboid { half_extents: half };
            still(world, Transform::from_translation(centre), cuboid, friction)?;
        }
        Ok(())
    }

    /// Pose of a log, its Y axis along the wood.
    fn log(&self, k: usize) -> Transform {
        let slant = if k % 2 == 0 { SLANT } else { -SLANT };
        // The logs lie in the ground to differing depths, so none is like the last.
        let sunk = [0.025, 0.005, 0.035, 0.01, 0.02][k];
        let turn = Quat::from_rotation_y(slant) * Quat::from_rotation_z(FRAC_PI_2);
        Transform::new(self.along(LOGS[k], DECK - sunk, 0.0), turn)
    }

    fn add_logs(&self, world: &mut RigidWorld, friction: f64) -> Result<()> {
        for k in 0..LOGS.len() {
            let shape = ColliderGeometry::Cylinder {
                half_height: HALF_WIDTH - 0.05,
                radius: LOG_RADIUS,
            };
            still(world, self.log(k), shape, friction)?;
        }
        Ok(())
    }

    /// Rocks sit in the ground; a few middling ones on the way of the rover lie loose on it.
    fn add_rocks(&mut self, world: &mut RigidWorld, friction: f64) -> Result<()> {
        let mut random = Random(11);
        let wanted = std::env::var("ROVER_LOOSE").ok();
        let most = wanted.and_then(|n| n.parse().ok()).unwrap_or(LOOSE_ROCKS);
        let mut small = 0;
        for (at, size) in spread(&mut random) {
            let (vertices, faces) = rock(&mut random, size);
            let middling = (0.05..0.1).contains(&size);
            // Distance from the line the rover slides along.
            let aside = (at[0] - 0.7) * SLIDE.sin() - (at[1] - 0.2) * SLIDE.cos();
            let loose = middling && small < most && aside.abs() < 0.6;
            small += usize::from(loose);
            let low = vertices.iter().map(|v| v.y).fold(0.0, f64::min);
            let high = vertices.iter().map(|v| v.y).fold(0.0, f64::max);
            let ground = DECK + bumps(at[0], at[1]);
            let rise = if loose {
                0.004 - low
            } else {
                (0.105 - high).min(-0.35 * low)
            };
            let place = Vec3::new(at[0], ground + rise, at[1]);
            let pose = Transform::from_translation(place);
            let hull = ColliderGeometry::ConvexHull(vertices.clone());
            let body = if loose {
                let mass = 2500.0 * 4.19 * 0.72 * size.powi(3);
                let body = rigid::body(world, pose, mass, rigid::ball_inertia(mass, size))?;
                rigid::collider(world, body, hull, friction, 0.0)?;
                Some(body)
            } else {
                still(world, pose, hull, friction)?;
                None
            };
            self.rocks.push(Rock {
                vertices,
                faces,
                at: place,
                loose: body,
            });
        }
        Ok(())
    }

    fn add_board(&self, world: &mut RigidWorld, half: Vec3, friction: f64) -> Result<()> {
        let cuboid = ColliderGeometry::Cuboid { half_extents: half };
        rigid::collider(world, self.board, cuboid, friction, 0.0)?;
        let hinge = rigid::joint(
            world,
            None,
            self.board,
            JointType::Revolute,
            self.hinge,
            Vec3::X,
        )?;
        let axis = molla_sim::joint_control::JointAxis::AngX;
        world.scene.set_joint_brake(hinge, axis, HINGE_DAMPING)?;
        Ok(())
    }

    /// How far the rover's centre of mass must be past the hinge to tip the board (m).
    pub fn tipping_point(&self, rover_mass: f64) -> f64 {
        BOARD_BIAS * BOARD_MASS / rover_mass
    }

    /// Loose rocks.
    pub fn loose(&self) -> impl Iterator<Item = BodyHandle> + '_ {
        self.rocks.iter().filter_map(|r| r.loose)
    }

    /// Power lost in the hinge of the see-saw (W).
    pub fn hinge_loss(&self, world: &RigidWorld) -> Result<f64> {
        let turn = world.scene.body_velocity(self.board)?.angular.x;
        Ok(HINGE_DAMPING * turn * turn)
    }

    pub fn board_tilt(&self, world: &RigidWorld) -> f64 {
        let pose = world
            .scene
            .body_pose(self.board)
            .unwrap_or(Transform::IDENTITY);
        (pose.rotation * -Vec3::Z).y.asin()
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        for i in 0..self.field.nx as u32 - 1 {
            for j in 0..self.field.nz as u32 - 1 {
                for t in self.field.cell_triangles(i, j).into_iter().flatten() {
                    let height = (t[0].y + t[1].y + t[2].y) / (3.0 * BUMPS);
                    let paint = palette::mix(BED_PAINT[0], BED_PAINT[1], height);
                    outdoor::slab(canvas, t.map(|p| p + self.field_at), paint);
                }
            }
        }
        outdoor::tiled(canvas, |canvas| {
            for &(centre, half, colour) in &self.decks {
                canvas.cuboid(Transform::from_translation(centre), half, colour);
            }
            // Under the bed, so that it throws one shadow with its rocks.
            let [[x0, x1], [z0, z1]] = BED;
            let half = Vec3::new(x1 - x0, DECK - 0.01, z1 - z0) * 0.5;
            let centre = Vec3::new(x0, 0.0, z0) + half;
            canvas.cuboid(Transform::from_translation(centre), half, outdoor::TILE);
        });
        for rock in &self.rocks {
            let pose = match rock.loose {
                Some(body) => world.scene.body_pose(body).unwrap_or(Transform::IDENTITY),
                None => Transform::from_translation(rock.at),
            };
            let colour = if rock.loose.is_some() { LOOSE } else { ROCK };
            for f in &rock.faces {
                let p = f.map(|i| pose.transform_point(rock.vertices[i as usize]));
                canvas.quad([p[0], p[1], p[2], p[2]], pose.position, colour);
            }
        }
        for k in 0..LOGS.len() {
            let pose = self.log(k);
            let axis = pose.rotation * Vec3::Y * (HALF_WIDTH - 0.05);
            canvas.rod(
                pose.position - axis,
                pose.position + axis,
                LOG_RADIUS,
                40,
                palette::BRICK,
            );
        }
        self.draw_board(world, canvas);
    }

    fn draw_board(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let pose = world
            .scene
            .body_pose(self.board)
            .unwrap_or(Transform::IDENTITY);
        let half = Vec3::new(BOARD[1], BOARD[0], 0.5 * (PLANK[1] - PLANK[0]));
        canvas.cuboid(pose, half, palette::AMBER);
        let pin = Vec3::X * (BOARD[1] + 0.1);
        canvas.cylinder(self.hinge - pin, self.hinge + pin, 0.022, palette::GRAPHITE);
        let rise = self.hinge.y - DECK;
        for side in [-1.0, 1.0] {
            let foot = self.hinge + Vec3::X * (side * (BOARD[1] + 0.06));
            let turn = Quat::from_rotation_y(FRAC_PI_2);
            let stand = [[-0.16, -rise], [0.16, -rise], [0.03, 0.035], [-0.03, 0.035]];
            outdoor::prism(
                canvas,
                Transform::new(foot, turn),
                &stand,
                0.025,
                palette::VIOLET,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocks_lie_apart_and_come_in_many_sizes() {
        let rocks = spread(&mut Random(11));
        assert!(rocks.len() > 150, "{}", rocks.len());
        assert!(rocks.iter().any(|r| r.1 > 0.14) && rocks.iter().any(|r| r.1 < 0.03));
        for (k, a) in rocks.iter().enumerate() {
            for b in &rocks[k + 1..] {
                let gap = (a.0[0] - b.0[0]).hypot(a.0[1] - b.0[1]);
                assert!(gap > 1.2 * (a.1 + b.1));
            }
        }
    }
}
