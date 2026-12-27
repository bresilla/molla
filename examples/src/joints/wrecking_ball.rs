use crate::harness::prelude::*;
use molla_sim::runtime::JointBreakLimits;
use molla_solvers::rigid_world::SleepSettings;

pub const SPEC: Spec = Spec {
    name: "wrecking_ball",
    about: "A ball on a chain hits a block wall glued with joints that break at a set force or torque.",
    look_for: "the wall stands on its glue until the ball arrives, then tears into clusters along the joints that broke.",
    view: View::Orbit {
        start: camera([-0.5, 1.55, 0.0], 8.0, 0.62, 0.17),
        rate: 0.03,
    },
    seconds: 8.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const BLOCK: Vec3 = Vec3::new(0.16, 0.14, 0.24);
/// Collider size over block size.
const SHRINK: f64 = 0.998;
const COLUMNS: usize = 6;
const ROWS: usize = 6;
const DENSITY: f64 = 260.0;
const MU: f64 = 0.6;
/// Force and torque at which one glued joint lets go.
const HOLD_FORCE: f64 = 8000.0;
const HOLD_TORQUE: f64 = 700.0;
const PIVOT: Vec3 = Vec3::new(-0.45, 4.3, 0.0);
const LINKS: usize = 8;
const LINK: f64 = 0.34;
const LINK_RADIUS: f64 = 0.035;
const LINK_MASS: f64 = 3.0;
const BALL_RADIUS: f64 = 0.3;
const BALL_MASS: f64 = 180.0;
const RELEASE: f64 = 0.95;
const SUBSTEPS: usize = 24;

struct WreckingBall {
    world: RigidWorld,
    blocks: Vec<BodyHandle>,
    glue: Vec<JointHandle>,
    links: Vec<BodyHandle>,
    ball: BodyHandle,
    chain: Vec<JointHandle>,
    time: f64,
    impact: Option<f64>,
    support: Option<f64>,
    before: usize,
    weakest: f64,
    gap: f64,
    fastest: f64,
    energy: f64,
    landings: Landings,
}

fn block_mass() -> f64 {
    DENSITY * 8.0 * BLOCK.x * BLOCK.y * BLOCK.z
}

fn glue(
    world: &mut RigidWorld,
    below: BodyHandle,
    block: BodyHandle,
    at: Vec3,
) -> Result<JointHandle> {
    let joint = rigid::joint(world, Some(below), block, JointType::Fixed, at, Vec3::Y)?;
    world.scene.set_joint_break_limits(
        joint,
        JointBreakLimits {
            force: Some(HOLD_FORCE),
            torque: Some(HOLD_TORQUE),
        },
    )?;
    Ok(joint)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.set_reaction_readout(true)?;
    rigid::ground(&mut world, MU)?;
    let mass = block_mass();
    let (mut blocks, mut joints) = (Vec::new(), Vec::new());
    let mut below: Vec<(BodyHandle, f64)> = Vec::new();
    for row in 0..ROWS {
        let shift = if row % 2 == 0 { -0.5 } else { 0.5 } * BLOCK.z;
        let mut course = Vec::new();
        for column in 0..COLUMNS {
            let z = (column as f64 - (COLUMNS - 1) as f64 * 0.5) * 2.0 * BLOCK.z + shift;
            let at = Vec3::new(0.0, (2 * row + 1) as f64 * BLOCK.y, z);
            let block = rigid::body(
                &mut world,
                Transform::from_translation(at),
                mass,
                rigid::box_inertia(mass, BLOCK),
            )?;
            let shape = ColliderGeometry::Cuboid {
                half_extents: BLOCK * SHRINK,
            };
            rigid::collider(&mut world, block, shape, MU, 0.0)?;
            let seam = at - Vec3::Y * BLOCK.y;
            if row > 0 {
                let under = below[column];
                let middle = seam.with_z(0.5 * (z + under.1));
                joints.push(glue(&mut world, under.0, block, middle)?);
            }
            course.push((block, z));
            blocks.push(block);
        }
        below = course;
    }
    let along = Vec3::new(-RELEASE.sin(), -RELEASE.cos(), 0.0);
    let turn = Quat::from_rotation_arc(Vec3::Y, -along);
    let (mut links, mut chain) = (Vec::new(), Vec::new());
    let mut last = None;
    for i in 0..LINKS {
        let top = PIVOT + along * (i as f64 * LINK);
        let link = rigid::body(
            &mut world,
            Transform::new(top + along * (0.5 * LINK), turn),
            LINK_MASS,
            Vec3::new(1.0, 0.1, 1.0) * (LINK_MASS * LINK * LINK / 12.0),
        )?;
        chain.push(rigid::joint(
            &mut world,
            last,
            link,
            JointType::Ball,
            top,
            along,
        )?);
        links.push(link);
        last = Some(link);
    }
    let hook = PIVOT + along * (LINKS as f64 * LINK);
    let centre = hook + along * BALL_RADIUS;
    let ball = rigid::body(
        &mut world,
        Transform::new(centre, turn),
        BALL_MASS,
        rigid::ball_inertia(BALL_MASS, BALL_RADIUS),
    )?;
    let shape = ColliderGeometry::Ball {
        radius: BALL_RADIUS,
    };
    rigid::collider(&mut world, ball, shape, MU, 0.0)?;
    chain.push(rigid::joint(
        &mut world,
        last,
        ball,
        JointType::Ball,
        hook,
        along,
    )?);
    let law = rigid::compliance(&world, blocks[0]);
    let mut scene = WreckingBall {
        world,
        blocks,
        glue: joints,
        links,
        ball,
        chain,
        time: 0.0,
        impact: None,
        support: None,
        before: 0,
        weakest: f64::INFINITY,
        gap: 0.0,
        fastest: 0.0,
        energy: 0.0,
        landings: Landings::new(BLOCK * SHRINK, mass, rigid::box_inertia(mass, BLOCK), law),
    };
    scene.energy = scene.total_energy()?;
    Ok(Box::new(scene))
}

impl WreckingBall {
    fn position(&self, b: BodyHandle) -> Vec3 {
        self.world
            .scene
            .body_pose(b)
            .map_or(Vec3::NAN, |p| p.position)
    }

    fn total_energy(&self) -> Result<f64> {
        let mut bodies = self.blocks.clone();
        bodies.extend(&self.links);
        bodies.push(self.ball);
        rigid::energy(&self.world, &bodies)
    }

    fn broken(&self) -> usize {
        self.glue
            .iter()
            .filter(|&&j| self.world.scene.joint_broken(j).unwrap_or(false))
            .count()
    }

    fn moved(&self) -> usize {
        self.blocks
            .iter()
            .enumerate()
            .filter(|&(i, &b)| {
                let y = (2 * (i / COLUMNS) + 1) as f64 * BLOCK.y;
                let p = self.position(b);
                (p.y - y).abs() + p.x.abs() > 0.1
            })
            .count()
    }

    /// Follow the blocks that hit the ground; course `k + 1` is glued to course `k`.
    fn watch(&mut self, dt: f64) -> Result<()> {
        let (blocks, glue, scene) = (&self.blocks, &self.glue, &self.world.scene);
        self.landings.follow(&self.world, blocks, dt, |body| {
            let i = blocks.iter().position(|&b| b == body).unwrap_or(0);
            [i.checked_sub(COLUMNS), Some(i)]
                .into_iter()
                .flatten()
                .filter_map(|j| glue.get(j))
                .any(|&j| !scene.joint_broken(j).unwrap_or(true))
        })
    }

    /// Upward ground impulse on the wall over the last step (N s).
    fn push(&self) -> f64 {
        self.world
            .contact_pairs()
            .iter()
            .filter(|pair| {
                let wall = |b: &Option<BodyHandle>| b.is_some_and(|b| self.blocks.contains(&b));
                pair.bodies.iter().filter(|b| wall(b)).count() == 1
            })
            .flat_map(|pair| &pair.points)
            .map(|c| (c.normal_impulse * c.normal.y).abs())
            .sum()
    }
}

impl Scene for WreckingBall {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.world.solver.substeps = 1;
        let h = dt / SUBSTEPS as f64;
        let (mut impulse, mut events) = (0.0, Vec::new());
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            impulse += self.push();
            events.extend(self.world.drain_joint_break_events());
            self.watch(h)?;
        }
        self.time += dt;
        for &joint in &self.chain {
            let (a, b) = rigid::joint_anchors(&self.world, joint)?;
            self.gap = self.gap.max((a - b).length());
        }
        let speed = self.world.scene.body_velocity(self.ball)?.linear.length();
        if self.impact.is_none() {
            let front = self.position(self.ball).x + BALL_RADIUS;
            if !events.is_empty() || front >= -BLOCK.x {
                self.impact = Some(self.time);
                self.world.set_sleep_settings(Some(SleepSettings {
                    linear_speed: 0.02,
                    angular_speed: 0.1,
                    quiet_time: 0.3,
                }))?;
            } else {
                let weight = self.blocks.len() as f64 * block_mass() * 9.81;
                self.support = Some(impulse / dt / weight);
                self.before = self.broken();
                self.fastest = self.fastest.max(speed);
            }
        }
        for event in &events {
            let force = event.sample.child.linear.length() / HOLD_FORCE;
            let torque = event.sample.child.angular.length() / HOLD_TORQUE;
            self.weakest = self.weakest.min(force.max(torque));
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let mast = PIVOT + Vec3::new(0.0, 0.0, -2.6);
        canvas.capsule(
            mast.with_y(0.0),
            mast + Vec3::Y * 0.5,
            0.09,
            palette::GRAPHITE,
        );
        canvas.capsule(mast, PIVOT, 0.07, palette::AMBER);
        canvas.capsule(
            mast + Vec3::Y * 0.5,
            PIVOT.lerp(mast, 0.15),
            0.02,
            palette::STEEL,
        );
        canvas.capsule(
            mast - Vec3::Y * 0.9,
            PIVOT.lerp(mast, 0.65),
            0.04,
            palette::GRAPHITE,
        );
        canvas.cuboid(
            Transform::from_translation(mast.with_y(0.1)),
            Vec3::new(0.6, 0.1, 0.5),
            palette::AMBER,
        );
        canvas.ball(PIVOT, 0.09, palette::GRAPHITE);
        for (i, &link) in self.links.iter().enumerate() {
            let pose = self
                .world
                .scene
                .body_pose(link)
                .unwrap_or(Transform::IDENTITY);
            let end = |s: f64| pose.transform_point(Vec3::Y * (0.5 * LINK - 0.02) * s);
            let color = if i % 2 == 0 {
                palette::STEEL
            } else {
                palette::IVORY
            };
            canvas.capsule(end(-1.0), end(1.0), LINK_RADIUS, color);
        }
        canvas.hero(|canvas| {
            canvas.ball(self.position(self.ball), BALL_RADIUS, palette::VIOLET);
        });
        let shades = [
            palette::CORAL,
            palette::mix(palette::CORAL, palette::AMBER, 0.7),
            palette::mix(palette::CORAL, palette::ROSE, 0.8),
        ];
        for (i, &block) in self.blocks.iter().enumerate() {
            let pose = self
                .world
                .scene
                .body_pose(block)
                .unwrap_or(Transform::IDENTITY);
            canvas.cuboid(pose, BLOCK * 0.985, shades[(i * 5 + i / COLUMNS) % 3]);
        }
        for &joint in &self.glue {
            let scene = &self.world.scene;
            if scene.joint_broken(joint).unwrap_or(true) {
                continue;
            }
            let Some(desc) = scene.joint(joint) else {
                continue;
            };
            let Ok(pose) = scene.body_pose(desc.child) else {
                continue;
            };
            let seam = pose.compose(&desc.frame_child);
            canvas.cuboid(
                seam,
                Vec3::new(BLOCK.x + 0.004, 0.012, 0.45 * BLOCK.z),
                palette::TEAL,
            );
        }
        canvas.text(format!(
            "glued joints broken    {:4} of {}",
            self.broken(),
            self.glue.len()
        ));
        if let Some(support) = self.support {
            canvas.text(format!(
                "ground carries         {support:6.4} of the weight"
            ));
        }
        canvas.text(format!(
            "ball speed             {:5.2} m/s",
            self.world
                .scene
                .body_velocity(self.ball)
                .map_or(f64::NAN, |v| v.linear.length())
        ));
        canvas.text(self.landings.text());
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: self.total_energy()?,
                scale: self.energy,
            }),
            clearance: self.landings.clearance(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks = vec![
            Check::at_most(
                "ground reaction off the weight",
                100.0 * (self.support.unwrap_or(f64::NAN) - 1.0).abs(),
                0.5,
                "%",
            ),
            Check::at_most("joints broken before impact", self.before as f64, 0.0, ""),
            Check::at_least("joints broken", self.broken() as f64, 8.0, ""),
            Check::at_least("least load over limit at a break", self.weakest, 1.0, ""),
            Check::at_least("blocks thrown over 10 cm", self.moved() as f64, 6.0, ""),
            Check::at_most("chain joint separation", self.gap * 1e3, 1.0, "mm"),
        ];
        checks.extend(self.landings.checks(8, 8));
        checks
    }
}
