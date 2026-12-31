use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;

pub const SPEC: Spec = Spec {
    name: "brick_wall",
    about: "A wrecking ball swings into a wall of loose bricks.",
    look_for: "the wall stands perfectly still until the ball arrives, then bricks fly and tumble; nothing passes through anything.",
    view: View::Orbit {
        start: camera([0.35, 1.05, 0.0], 5.5, 0.95, 0.2),
        rate: 0.03,
    },
    seconds: 6.0,
    limits: Limits {
        budget: 1100.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

pub const SPEC_GPU: Spec = Spec {
    name: "brick_wall_gpu",
    about: "The brick wall on the GPU rigid runtime, with backward-Euler contact normals.",
    look_for: "the wall stands still under its own weight until the ball arrives, then bricks fly and tumble.",
    view: View::Orbit {
        start: camera([0.35, 1.05, 0.0], 5.5, 0.95, 0.2),
        rate: 0.03,
    },
    seconds: 10.0,
    limits: Limits {
        budget: 3600.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build: build_gpu,
};

const BRICK: Vec3 = Vec3::new(0.075, 0.075, 0.15);
const COLUMNS: usize = 8;
const LAYERS: usize = 7;
const JOINT: f64 = 0.004;
const BRICK_DENSITY: f64 = 600.0;
const BALL_RADIUS: f64 = 0.3;
const BALL_MASS: f64 = 60.0;
const PIVOT: Vec3 = Vec3::new(-0.31, 4.0, 0.0);
const RELEASE_ANGLE: f64 = 1.05;
const HOLD: f64 = 1.0;
const SUBSTEPS: usize = 8;
const SAG_TOLERANCE: f64 = 20.0;

/// One wall piece: its course, its centre along the wall and its half length.
struct Piece {
    layer: usize,
    z: f64,
    half: f64,
}

/// Running-bond courses of full bricks, the short courses closed by a half
/// brick at each end so every course spans the same length.
fn courses() -> Vec<Piece> {
    let pitch = 2.0 * BRICK.z + JOINT;
    let mut pieces = Vec::new();
    for layer in 0..LAYERS {
        let long = layer % 2 == 0;
        let (count, shift) = if long {
            (COLUMNS, 0.0)
        } else {
            (COLUMNS - 1, 0.5)
        };
        for i in 0..count {
            let z = (i as f64 + shift - (COLUMNS - 1) as f64 * 0.5) * pitch;
            pieces.push(Piece {
                layer,
                z,
                half: BRICK.z,
            });
        }
        if !long {
            let half = 0.5 * BRICK.z;
            let z = (COLUMNS - 2) as f64 * 0.5 * pitch + BRICK.z + JOINT + half;
            pieces.push(Piece { layer, z: -z, half });
            pieces.push(Piece { layer, z, half });
        }
    }
    pieces
}

/// Static sag of each course on penalty contacts of stiffness `k`: every
/// interface sinks by the weight it carries over `k` times its points, four
/// per touching pair of pieces and four per piece on the ground.
fn static_sag(pieces: &[Piece], weight: impl Fn(&Piece) -> f64, k: f64) -> Vec<f64> {
    let mut sunk = 0.0;
    (0..LAYERS)
        .map(|layer| {
            let carried: f64 = pieces
                .iter()
                .filter(|p| p.layer >= layer)
                .map(&weight)
                .sum();
            let pairs: usize = pieces
                .iter()
                .filter(|p| p.layer == layer)
                .map(|p| match layer {
                    0 => 1,
                    _ => pieces
                        .iter()
                        .filter(|q| q.layer + 1 == layer && (p.z - q.z).abs() < p.half + q.half)
                        .count(),
                })
                .sum();
            sunk += carried / (k * 4.0 * pairs as f64);
            sunk
        })
        .collect()
}

struct BrickWall {
    world: RigidWorld,
    bricks: Vec<BodyHandle>,
    layer: Vec<usize>,
    start: Vec<Vec3>,
    sag: Vec<f64>,
    sag_error: f64,
    ball: BodyHandle,
    swing: JointHandle,
    time: f64,
    released: bool,
    impact: Option<f64>,
    rest_drift: f64,
    speed_before: f64,
    speed_after: Option<f64>,
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(wall(RigidWorld::new()?)?))
}

fn build_gpu() -> Result<Box<dyn Scene>> {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu()?);
    let mut wall = wall(RigidWorld::new()?)?;
    let capacity = molla_solvers::rigid_world::GpuContactCapacity {
        pairs: 512,
        contacts_per_island: 512,
    };
    let scene = std::mem::replace(
        &mut wall.world.scene,
        molla_sim::runtime::RigidScene::new()?,
    );
    wall.world = RigidWorld::from_scene_gpu_with_contact_capacity(scene, engine, capacity)?;
    wall.world.solver.substeps = SUBSTEPS;
    Ok(Box::new(wall))
}

fn wall(mut world: RigidWorld) -> Result<BrickWall> {
    rigid::ground(&mut world, 0.7)?;
    let pieces = courses();
    let mass = |p: &Piece| BRICK_DENSITY * 8.0 * BRICK.x * BRICK.y * p.half;
    let g = world.scene.gravity().length();
    let shape = |p: &Piece| ColliderGeometry::Cuboid {
        half_extents: Vec3::new(BRICK.x, BRICK.y, p.half),
    };
    let k = ColliderDesc::new(shape(&pieces[0]))
        .contact_material
        .stiffness;
    let sag = static_sag(&pieces, |p| mass(p) * g, k);
    let mut bricks = Vec::new();
    let mut start = Vec::new();
    for p in &pieces {
        let y = BRICK.y + p.layer as f64 * 2.0 * BRICK.y - sag[p.layer];
        let at = Vec3::new(BRICK.x, y, p.z);
        let half = Vec3::new(BRICK.x, BRICK.y, p.half);
        let b = rigid::body(
            &mut world,
            Transform::from_translation(at),
            mass(p),
            rigid::box_inertia(mass(p), half),
        )?;
        rigid::collider(&mut world, b, shape(p), 0.7, 0.0)?;
        bricks.push(b);
        start.push(at);
    }
    let length = PIVOT.y - (LAYERS as f64 * BRICK.y);
    let ball_at = PIVOT + Vec3::new(-RELEASE_ANGLE.sin(), -RELEASE_ANGLE.cos(), 0.0) * length;
    let ball = rigid::body(
        &mut world,
        Transform::from_translation(ball_at),
        BALL_MASS,
        rigid::ball_inertia(BALL_MASS, BALL_RADIUS),
    )?;
    rigid::collider(
        &mut world,
        ball,
        ColliderGeometry::Ball {
            radius: BALL_RADIUS,
        },
        0.4,
        0.0,
    )?;
    let swing = rigid::joint(&mut world, None, ball, JointType::Revolute, PIVOT, Vec3::Z)?;
    world.scene.set_joint_motor(
        swing,
        JointAxis::AngX,
        JointMotor {
            mode: JointTargetMode::Position,
            target_position: 0.0,
            stiffness: 2.0e5,
            damping: 2.0e4,
            ..Default::default()
        },
    )?;
    Ok(BrickWall {
        world,
        bricks,
        layer: pieces.iter().map(|p| p.layer).collect(),
        start,
        sag,
        sag_error: f64::NAN,
        ball,
        swing,
        time: 0.0,
        released: false,
        impact: None,
        rest_drift: 0.0,
        speed_before: 0.0,
        speed_after: None,
    })
}

impl BrickWall {
    fn position(&self, b: BodyHandle) -> Vec3 {
        self.world
            .scene
            .body_pose(b)
            .map_or(Vec3::NAN, |p| p.position)
    }

    fn ball_speed(&self) -> f64 {
        self.world
            .scene
            .body_velocity(self.ball)
            .map_or(f64::NAN, |v| v.linear.length())
    }

    /// Largest gap between a course's mean sag below its unloaded height and
    /// the computed static sag.
    fn sag_error(&self) -> f64 {
        (0..LAYERS)
            .map(|layer| {
                let ys: Vec<f64> = (0..self.bricks.len())
                    .filter(|&i| self.layer[i] == layer)
                    .map(|i| self.position(self.bricks[i]).y)
                    .collect();
                let mean = ys.iter().sum::<f64>() / ys.len() as f64;
                let unloaded = BRICK.y + layer as f64 * 2.0 * BRICK.y;
                (unloaded - mean - self.sag[layer]).abs()
            })
            .fold(0.0, f64::max)
    }

    fn displaced(&self, limit: f64) -> usize {
        (0..self.bricks.len())
            .filter(|&i| (self.position(self.bricks[i]) - self.start[i]).length() > limit)
            .count()
    }
}

impl Scene for BrickWall {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            if !self.released && self.time >= HOLD {
                self.world.scene.set_joint_motor(
                    self.swing,
                    JointAxis::AngX,
                    JointMotor::default(),
                )?;
                self.released = true;
            }
            self.world.step(dt / SUBSTEPS as f64)?;
            self.time += dt / SUBSTEPS as f64;
            let ball = self.position(self.ball);
            if self.impact.is_none() {
                if ball.x + BALL_RADIUS >= -0.01 {
                    self.impact = Some(self.time);
                    self.speed_before = self.ball_speed();
                    self.sag_error = self.sag_error();
                } else {
                    for i in 0..self.bricks.len() {
                        let drift = (self.position(self.bricks[i]) - self.start[i]).length();
                        self.rest_drift = self.rest_drift.max(drift);
                    }
                }
            } else if self.speed_after.is_none()
                && self.impact.is_some_and(|t| self.time >= t + 0.25)
            {
                self.speed_after = Some(self.ball_speed());
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        let mast = PIVOT - Vec3::Z * 2.6;
        canvas.cuboid(
            Transform::from_translation(mast.with_y(0.06)),
            Vec3::new(0.35, 0.06, 0.35),
            palette::AMBER,
        );
        canvas.cylinder(mast.with_y(0.0), mast, 0.06, palette::AMBER);
        canvas.cylinder(mast, PIVOT, 0.05, palette::AMBER);
        let ball = self.position(self.ball);
        canvas.cylinder(PIVOT, ball, 0.025, palette::GRAPHITE);
        let shades = [
            palette::CORAL,
            palette::mix(palette::CORAL, palette::AMBER, 0.7),
            palette::mix(palette::CORAL, palette::ROSE, 0.8),
        ];
        rigid::draw_colliders(&self.world, canvas, |b| {
            if b == self.ball {
                return Some(palette::SKY);
            }
            let i = self.bricks.iter().position(|&x| x == b)?;
            let layer = self.layer[i];
            let column = i - self.layer.partition_point(|&l| l < layer);
            let shade = match column {
                _ if layer.is_multiple_of(2) => column,
                _ if column < COLUMNS - 1 => column + 2,
                _ => COLUMNS - column,
            };
            Some(shades[shade % 3])
        });
        canvas.text(format!(
            "wall moved before the hit {:7.3} mm",
            self.rest_drift * 1e3
        ));
        canvas.text(format!(
            "ball speed                {:7.2} m/s",
            self.ball_speed()
        ));
        canvas.text(format!(
            "bricks moved over 10 cm   {:3} of {}",
            self.displaced(0.1),
            self.bricks.len()
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let kept = self
            .speed_after
            .map_or(f64::NAN, |after| after / self.speed_before);
        vec![
            Check::at_least("impact time", self.impact.unwrap_or(f64::NAN), HOLD, "s"),
            Check::at_most("wall drift before impact", self.rest_drift * 1e3, 1.0, "mm"),
            Check::at_most(
                "course sag off its static value",
                self.sag_error * 1e6,
                SAG_TOLERANCE,
                "um",
            ),
            Check::at_least("bricks moved > 10 cm", self.displaced(0.1) as f64, 10.0, ""),
            Check::at_most(
                "ball speed kept 0.25 s after impact",
                100.0 * kept,
                70.0,
                "%",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn courses_end_flush_within_a_joint() {
        let pieces = courses();
        assert_eq!(pieces.len(), 59);
        let ends: Vec<f64> = (0..LAYERS)
            .map(|layer| {
                pieces
                    .iter()
                    .filter(|p| p.layer == layer)
                    .map(|p| p.z.abs() + p.half)
                    .fold(0.0, f64::max)
            })
            .collect();
        let (lo, hi) = (ends.iter().copied().fold(f64::INFINITY, f64::min), ends[0]);
        assert!(ends.iter().all(|&e| (e - hi).abs() <= JOINT), "{ends:?}");
        assert!(hi - lo <= JOINT, "{ends:?}");
    }

    #[test]
    fn static_sag_counts_four_points_per_touching_pair() {
        let course = COLUMNS as f64;
        let sag = static_sag(&courses(), |p| p.half / BRICK.z, 1.0);
        let mut expected = LAYERS as f64 * course / (4.0 * COLUMNS as f64);
        assert!((sag[0] - expected).abs() < 1e-12, "{sag:?}");
        for (layer, &sunk) in sag.iter().enumerate().skip(1) {
            expected += (LAYERS - layer) as f64 * course / (4.0 * 2.0 * COLUMNS as f64);
            assert!((sunk - expected).abs() < 1e-12, "{layer}: {sag:?}");
        }
    }
}
