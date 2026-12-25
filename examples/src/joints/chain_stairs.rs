use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "chain_stairs",
    about: "Chain of 14 capsule links on ball joints dropped across a flight of five stairs.",
    look_for: "the chain lands, drapes over the step edges and slithers down; links stay joined and never sink into a step.",
    view: View::Orbit {
        start: camera([0.7, 0.7, 0.0], 6.8, 0.3, 0.32),
        rate: 0.04,
    },
    seconds: 10.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const LINKS: usize = 14;
const RADIUS: f64 = 0.06;
const HALF_HEIGHT: f64 = 0.12;
const PITCH: f64 = 2.0 * (HALF_HEIGHT + RADIUS);
const LINK_MASS: f64 = 0.8;
const STEPS: usize = 5;
const RISE: f64 = 0.25;
const RUN: f64 = 0.45;
const DROP_HEIGHT: f64 = 2.3;
const SUBSTEPS: usize = 8;

struct ChainStairs {
    world: RigidWorld,
    links: Vec<BodyHandle>,
    joints: Vec<JointHandle>,
    steps: Vec<(Transform, Vec3)>,
    max_separation: f64,
    deepest: f64,
    start_x: f64,
}

/// Step `i` counted from the top: its top face and the box below it, down to the ground.
fn step_box(i: usize) -> (Transform, Vec3) {
    let top = (STEPS - i) as f64 * RISE;
    let half = Vec3::new(RUN * 0.5, top * 0.5, 0.8);
    (
        Transform::from_translation(Vec3::new(-0.9 + (i as f64 + 0.5) * RUN, top * 0.5, 0.0)),
        half,
    )
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.6)?;
    let mut steps = Vec::new();
    for i in 0..STEPS {
        let (pose, half) = step_box(i);
        let fixed = rigid::fixed(&mut world, pose)?;
        rigid::collider(
            &mut world,
            fixed,
            ColliderGeometry::Cuboid { half_extents: half },
            0.6,
            0.0,
        )?;
        steps.push((pose, half));
    }
    let along = Vec3::new(1.0, 0.0, 0.35).normalize();
    let first = Vec3::new(-1.0, DROP_HEIGHT, -0.9);
    let rotation = Quat::from_rotation_arc(Vec3::Y, along);
    let inertia = {
        let m = LINK_MASS;
        let l = 2.0 * HALF_HEIGHT + 2.0 * RADIUS;
        Vec3::new(
            m * l * l / 12.0,
            0.5 * m * RADIUS * RADIUS,
            m * l * l / 12.0,
        )
    };
    let mut links = Vec::new();
    let mut joints = Vec::new();
    for i in 0..LINKS {
        let centre = first + along * (i as f64 * PITCH);
        let link = rigid::body(
            &mut world,
            Transform::new(centre, rotation),
            LINK_MASS,
            inertia,
        )?;
        let capsule = ColliderGeometry::Capsule {
            half_height: HALF_HEIGHT,
            radius: RADIUS,
        };
        rigid::collider(&mut world, link, capsule, 0.6, 0.0)?;
        if let Some(&previous) = links.last() {
            let anchor = centre - along * (PITCH * 0.5);
            joints.push(rigid::joint(
                &mut world,
                Some(previous),
                link,
                JointType::Ball,
                anchor,
                Vec3::X,
            )?);
        }
        links.push(link);
    }
    let start_x = first.x;
    Ok(Box::new(ChainStairs {
        world,
        links,
        joints,
        steps,
        max_separation: 0.0,
        deepest: f64::INFINITY,
        start_x,
    }))
}

impl ChainStairs {
    fn link_axis(&self, b: BodyHandle) -> (Vec3, Vec3) {
        let pose = self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        let axis = pose.rotation * Vec3::Y * HALF_HEIGHT;
        (pose.position - axis, pose.position + axis)
    }

    /// Smallest surface gap between any link and any step (m); negative is penetration.
    fn step_gap(&self) -> f64 {
        let mut gap = f64::INFINITY;
        for &link in &self.links {
            let (a, b) = self.link_axis(link);
            for k in 0..=8 {
                let p = a.lerp(b, k as f64 / 8.0);
                for &(pose, half) in &self.steps {
                    gap = gap.min(rigid::box_distance(p, pose, half) - RADIUS);
                }
            }
        }
        gap
    }

    fn fastest(&self) -> f64 {
        self.links
            .iter()
            .map(|&b| {
                self.world
                    .scene
                    .body_velocity(b)
                    .map_or(f64::NAN, |v| v.linear.length())
            })
            .fold(0.0, f64::max)
    }

    fn centroid(&self) -> Vec3 {
        let sum: Vec3 = self
            .links
            .iter()
            .map(|&b| {
                self.world
                    .scene
                    .body_pose(b)
                    .map_or(Vec3::NAN, |p| p.position)
            })
            .sum();
        sum / self.links.len() as f64
    }
}

impl Scene for ChainStairs {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
            for &joint in &self.joints {
                let (a, b) = rigid::joint_anchors(&self.world, joint)?;
                self.max_separation = self.max_separation.max((a - b).length());
            }
        }
        self.deepest = self.deepest.min(self.step_gap());
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (i, &(pose, half)) in self.steps.iter().enumerate() {
            let shade = palette::mix(palette::STEEL, palette::GRAPHITE, i as f64 / STEPS as f64);
            canvas.cuboid(pose, half, shade);
        }
        for (i, &link) in self.links.iter().enumerate() {
            let (a, b) = self.link_axis(link);
            let colour = if i % 2 == 0 {
                palette::TEAL
            } else {
                palette::VIOLET
            };
            canvas.capsule(a, b, RADIUS, colour);
        }
        canvas.text(format!(
            "closest link to a step {:8.2} mm",
            self.step_gap() * 1e3
        ));
        canvas.text(format!(
            "max joint separation   {:8.2e} m",
            self.max_separation
        ));
        canvas.text(format!(
            "chain centre x         {:8.2} m",
            self.centroid().x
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
        vec![
            Check::at_most(
                "max ball-joint separation",
                self.max_separation * 1e3,
                1.0,
                "mm",
            ),
            Check::at_least("deepest link into a step", self.deepest * 1e3, -10.0, "mm"),
            Check::at_least(
                "chain centre travel",
                self.centroid().x - self.start_x,
                0.0,
                "m",
            ),
            Check::at_most("fastest link at the end", self.fastest(), 0.05, "m/s"),
        ]
    }
}
