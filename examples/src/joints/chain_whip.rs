use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "chain_whip",
    about: "A chain of 32 links falls from horizontal and cracks like a whip.",
    look_for: "the tail cracks like a whip at over 100 rad/s again and again while the energy error \
               (HUD) stays under 1 % of the chain's fall.",
    view: View::Orbit {
        start: camera([1.0, 4.5, 0.8], 5.6, 0.25, 0.1),
        rate: 0.04,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const LINKS: usize = 32;
const PITCH: f64 = 0.12;
const RADIUS: f64 = 0.025;
const LINK_MASS: f64 = 0.2;
const PIVOT: Vec3 = Vec3::new(-0.6, 4.5, -0.2);
const SUBSTEPS: usize = 8;
const TRAIL: usize = 30;

struct ChainWhip {
    world: RigidWorld,
    links: Vec<BodyHandle>,
    joints: Vec<JointHandle>,
    start: f64,
    error: f64,
    fastest: f64,
    separation: f64,
    trail: Vec<Vec3>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let along = Vec3::new(1.0, 0.0, 0.6).normalize();
    let rotation = Quat::from_rotation_arc(Vec3::Y, along);
    let across = LINK_MASS * PITCH * PITCH / 12.0;
    let inertia = Vec3::new(across, 0.5 * LINK_MASS * RADIUS * RADIUS, across);
    let mut links: Vec<BodyHandle> = Vec::new();
    let mut joints = Vec::new();
    for i in 0..LINKS {
        let centre = PIVOT + along * ((i as f64 + 0.5) * PITCH);
        let link = rigid::body(
            &mut world,
            Transform::new(centre, rotation),
            LINK_MASS,
            inertia,
        )?;
        joints.push(rigid::joint(
            &mut world,
            links.last().copied(),
            link,
            JointType::Revolute,
            centre - along * (0.5 * PITCH),
            if i % 2 == 0 { Vec3::Z } else { Vec3::X },
        )?);
        links.push(link);
    }
    let start = rigid::energy(&world, &links)?;
    Ok(Box::new(ChainWhip {
        world,
        links,
        joints,
        start,
        error: 0.0,
        fastest: 0.0,
        separation: 0.0,
        trail: Vec::new(),
    }))
}

impl ChainWhip {
    /// Energy the chain gives up from horizontal to hanging, `m g` of it times half its length.
    fn fall() -> f64 {
        0.5 * (LINKS as f64 * LINK_MASS * 9.81) * (LINKS as f64 * PITCH)
    }

    fn ends(&self, link: BodyHandle) -> (Vec3, Vec3) {
        let pose = self
            .world
            .scene
            .body_pose(link)
            .unwrap_or(Transform::IDENTITY);
        let half = pose.rotation * Vec3::Y * (0.5 * PITCH);
        (pose.position - half, pose.position + half)
    }
}

impl Scene for ChainWhip {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
            let energy = rigid::energy(&self.world, &self.links)?;
            self.error = self.error.max((energy - self.start).abs() / Self::fall());
            let rates = self.world.scene.state().joint_qd.host()?;
            self.fastest = rates.iter().fold(self.fastest, |most, r| most.max(r.abs()));
        }
        for &joint in &self.joints {
            let (a, b) = rigid::joint_anchors(&self.world, joint)?;
            self.separation = self.separation.max((a - b).length());
        }
        self.trail.push(self.ends(self.links[LINKS - 1]).1);
        if self.trail.len() > TRAIL {
            self.trail.remove(0);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        let middle = self.links.iter().map(|&l| self.ends(l).1).sum::<Vec3>() / LINKS as f64;
        canvas.focus = Some(middle);
        canvas.ball(PIVOT, 0.08, palette::VIOLET);
        for (i, pair) in self.trail.windows(2).enumerate() {
            let age = i as f64 / TRAIL as f64;
            let shade = palette::mix(palette::IVORY, palette::ROSE, age);
            canvas.capsule(pair[0], pair[1], 0.004 + 0.012 * age, shade);
        }
        // Links, thicker than their colliders, with a ball at each hinge.
        for (i, &link) in self.links.iter().enumerate() {
            let (a, b) = self.ends(link);
            let along = (b - a) / PITCH;
            let shade = [palette::TEAL, palette::CORAL][i % 2];
            canvas.capsule(a + along * 0.036, b - along * 0.036, 0.036, shade);
            canvas.ball(a, 0.026, palette::GRAPHITE);
        }
        let tip = self.ends(self.links[LINKS - 1]).1;
        canvas.ball(tip, 0.06, palette::AMBER);
        canvas.text(format!(
            "energy error   {:8.3} % of fall",
            100.0 * self.error
        ));
        canvas.text(format!("fastest joint  {:8.1} rad/s", self.fastest));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &self.links)?,
                scale: Self::fall(),
            }),
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let stats = self.world.solver.refine_stats();
        vec![
            Check::at_most(
                "energy error / energy of the fall",
                100.0 * self.error,
                1.0,
                "%",
            ),
            Check::at_least("fastest joint", self.fastest, 60.0, "rad/s"),
            Check::at_most(
                "substeps left over the tolerance",
                stats.exhausted as f64,
                0.0,
                "",
            ),
            Check::at_most("max revolute separation", self.separation * 1e3, 1e-6, "mm"),
        ]
    }
}
