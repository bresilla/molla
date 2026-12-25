use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};

pub const SPEC: Spec = Spec {
    name: "brick_wall",
    about: "Wrecking ball on a hinge, held for 1 s then released into a running-bond wall of 52 bricks.",
    look_for: "the wall stands perfectly still until the ball arrives, then bricks fly and tumble; nothing passes through anything.",
    view: View::Orbit {
        start: camera([0.0, 1.8, 0.0], 9.0, 0.95, 0.2),
        rate: 0.03,
    },
    seconds: 10.0,
    budget: BUDGET,
    gpu: false,
    build,
};

pub const SPEC_GPU: Spec = Spec {
    name: "brick_wall_gpu",
    about: "The brick wall on the GPU rigid runtime, with backward-Euler contact normals.",
    look_for: "the wall stands still under its own weight until the ball arrives, then bricks fly and tumble.",
    view: View::Orbit {
        start: camera([0.0, 1.8, 0.0], 9.0, 0.95, 0.2),
        rate: 0.03,
    },
    seconds: 10.0,
    budget: 3600.0,
    gpu: true,
    build: build_gpu,
};

const BRICK: Vec3 = Vec3::new(0.075, 0.075, 0.15);
const COLUMNS: usize = 8;
const LAYERS: usize = 7;
const BRICK_DENSITY: f64 = 600.0;
const BALL_RADIUS: f64 = 0.3;
const BALL_MASS: f64 = 60.0;
const PIVOT: Vec3 = Vec3::new(-0.31, 4.0, 0.0);
const RELEASE_ANGLE: f64 = 1.05;
const HOLD: f64 = 1.0;
const SUBSTEPS: usize = 8;

struct BrickWall {
    world: RigidWorld,
    bricks: Vec<BodyHandle>,
    start: Vec<Vec3>,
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
        contacts_per_island: 400,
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
    let mass = BRICK_DENSITY * 8.0 * BRICK.x * BRICK.y * BRICK.z;
    let mut bricks = Vec::new();
    let mut start = Vec::new();
    for layer in 0..LAYERS {
        let shift = if layer % 2 == 0 { 0.0 } else { 0.5 };
        let count = if layer % 2 == 0 { COLUMNS } else { COLUMNS - 1 };
        for i in 0..count {
            let z = (i as f64 + shift - (COLUMNS - 1) as f64 * 0.5) * (2.0 * BRICK.z + 0.004);
            let at = Vec3::new(BRICK.x, BRICK.y + layer as f64 * 2.0 * BRICK.y, z);
            let b = rigid::body(
                &mut world,
                Transform::from_translation(at),
                mass,
                rigid::box_inertia(mass, BRICK),
            )?;
            rigid::collider(
                &mut world,
                b,
                ColliderGeometry::Cuboid {
                    half_extents: BRICK,
                },
                0.7,
                0.0,
            )?;
            bricks.push(b);
            start.push(at);
        }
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
        start,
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
        for z in [-0.9, 0.9] {
            let foot = Vec3::new(PIVOT.x, 0.0, z * 1.25);
            canvas.cylinder(
                foot - Vec3::X * 0.9,
                PIVOT + Vec3::Z * z,
                0.05,
                palette::STEEL,
            );
            canvas.cylinder(
                foot + Vec3::X * 0.9,
                PIVOT + Vec3::Z * z,
                0.05,
                palette::STEEL,
            );
        }
        canvas.cylinder(
            PIVOT - Vec3::Z * 0.95,
            PIVOT + Vec3::Z * 0.95,
            0.06,
            palette::GRAPHITE,
        );
        let ball = self.position(self.ball);
        canvas.cylinder(PIVOT, ball, 0.025, palette::GRAPHITE);
        let shades = [
            palette::BRICK,
            palette::mix(palette::BRICK, palette::SAND, 0.25),
        ];
        rigid::draw_colliders(&self.world, canvas, |b| {
            if b == self.ball {
                return Some(palette::STEEL);
            }
            let i = self.bricks.iter().position(|&x| x == b)?;
            Some(shades[i % 2])
        });
        canvas.text(format!(
            "wall drift before impact {:7.3} mm",
            self.rest_drift * 1e3
        ));
        canvas.text(format!(
            "ball speed               {:7.2} m/s",
            self.ball_speed()
        ));
        canvas.text(format!(
            "bricks moved > 10 cm     {:7}",
            self.displaced(0.1)
        ));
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
