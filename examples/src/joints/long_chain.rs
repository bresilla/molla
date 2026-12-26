use crate::harness::gpu;
use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_sim::joint_control::JointAxis;
use std::sync::Arc;
use std::time::Instant;

pub const SPEC: Spec = Spec {
    name: "long_chain",
    about: "A 32-link chain falls and swings freely, simulated on the GPU; each joint bends at most 26 degrees.",
    look_for: "the chain falls from a diagonal, whips and folds in 3D, every joint stops at its limit, \
               and it swings down to hang below the pivot; links stay joined throughout.",
    view: View::Orbit {
        start: camera([-1.91, 2.89, -0.71], 6.6, -0.54, 0.12),
        rate: 0.05,
    },
    seconds: 12.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const LINKS: usize = 32;
const PITCH: f64 = 0.12;
const RADIUS: f64 = 0.04;
const LINK_MASS: f64 = 0.2;
const LIMIT: f64 = 0.45;
const PIVOT: Vec3 = Vec3::new(-1.4, 4.3, -0.6);
const SUBSTEPS: usize = 8;
const ARMATURE: f64 = 1e-3;

struct LongChain {
    world: RigidWorld,
    links: Vec<BodyHandle>,
    joints: Vec<JointHandle>,
    build_seconds: f64,
    max_separation: f64,
    overshoot: f64,
    widest: f64,
}

/// Rod inertia about the link centre, long axis along the body y axis.
fn link_inertia() -> Vec3 {
    let across = LINK_MASS * PITCH * PITCH / 12.0;
    Vec3::new(across, 0.5 * LINK_MASS * RADIUS * RADIUS, across)
}

fn build() -> Result<Box<dyn Scene>> {
    let started = Instant::now();
    let mut host = RigidWorld::new()?;
    let along = Vec3::new(1.0, 0.0, 0.6).normalize();
    let rotation = Quat::from_rotation_arc(Vec3::Y, along);
    let mut links = Vec::new();
    let mut joints = Vec::new();
    for i in 0..LINKS {
        let centre = PIVOT + along * ((i as f64 + 0.5) * PITCH);
        let link = rigid::body(
            &mut host,
            Transform::new(centre, rotation),
            LINK_MASS,
            link_inertia(),
        )?;
        let axis = if i % 2 == 0 { Vec3::Z } else { Vec3::X };
        let anchor = centre - along * (0.5 * PITCH);
        let joint = rigid::joint(
            &mut host,
            links.last().copied(),
            link,
            JointType::Revolute,
            anchor,
            axis,
        )?;
        host.scene
            .set_joint_limits(joint, JointAxis::AngX, Some([-LIMIT, LIMIT]))?;
        host.scene
            .set_joint_armature(joint, JointAxis::AngX, ARMATURE)?;
        links.push(link);
        joints.push(joint);
    }
    let engine = Arc::new(gpu::cached(Engine::new_gpu()?)?);
    let mut world = RigidWorld::from_scene_gpu(host.scene, engine)?;
    world.step(1.0 / 240.0)?;
    Ok(Box::new(LongChain {
        world,
        links,
        joints,
        build_seconds: started.elapsed().as_secs_f64(),
        max_separation: 0.0,
        overshoot: 0.0,
        widest: 0.0,
    }))
}

impl LongChain {
    fn ends(&self, link: BodyHandle) -> (Vec3, Vec3) {
        let pose = self
            .world
            .scene
            .body_pose(link)
            .unwrap_or(Transform::IDENTITY);
        let half = pose.rotation * Vec3::Y * (0.5 * PITCH - RADIUS);
        (pose.position - half, pose.position + half)
    }

    /// Largest relative rotation angle between neighbouring links (rad).
    fn widest_joint(&self) -> Result<f64> {
        let mut widest: f64 = 0.0;
        for pair in self.links.windows(2) {
            let parent = self.world.scene.body_pose(pair[0])?.rotation;
            let child = self.world.scene.body_pose(pair[1])?.rotation;
            let relative = parent.inverse() * child;
            let angle = 2.0 * relative.xyz().length().atan2(relative.w.abs());
            widest = widest.max(angle);
        }
        Ok(widest)
    }
}

impl Scene for LongChain {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
        }
        for &joint in &self.joints {
            let (a, b) = rigid::joint_anchors(&self.world, joint)?;
            self.max_separation = self.max_separation.max((a - b).length());
        }
        let widest = self.widest_joint()?;
        self.widest = self.widest.max(widest);
        self.overshoot = self.overshoot.max(widest - LIMIT);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.ball(PIVOT, 2.0 * RADIUS, palette::STEEL);
        for (i, &link) in self.links.iter().enumerate() {
            let (a, b) = self.ends(link);
            let shade = palette::mix(palette::TEAL, palette::AMBER, i as f64 / (LINKS - 1) as f64);
            canvas.capsule(a, b, RADIUS, shade);
        }
        canvas.text(format!(
            "GPU world build          {:8.2} s",
            self.build_seconds
        ));
        canvas.text(format!(
            "widest joint so far      {:8.3} rad (limit {LIMIT})",
            self.widest
        ));
        canvas.text(format!(
            "max joint separation     {:8.2e} m",
            self.max_separation
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &self.links)?,
                scale: (LINKS as f64 * LINK_MASS * 9.81 * LINKS as f64 * PITCH).max(1e-9),
            }),
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most(
                "max revolute separation",
                self.max_separation * 1e3,
                1.0,
                "mm",
            ),
            Check::at_most(
                "widest joint beyond its limit",
                self.overshoot.max(0.0),
                0.02,
                "rad",
            ),
            Check::at_least("widest joint reached", self.widest, 0.8 * LIMIT, "rad"),
        ]
    }
}
