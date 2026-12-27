use crate::harness::prelude::*;
use molla_sim::joint_control::JointAxis;

pub const SPEC: Spec = Spec {
    name: "chain_whip",
    about: "A steel chain falls from horizontal, flicks its tail and swings lower every time.",
    look_for: "the bend runs down the falling chain and the tail snaps round at the end of the first \
               swing; every swing after that is lower and the tail stays calm.",
    view: View::Orbit {
        start: camera([-0.8, 2.8, -0.2], 7.4, -0.54, 0.12),
        rate: 0.0,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const LINKS: usize = 32;
const PITCH: f64 = 0.12;
const RADIUS: f64 = 0.036;
const LINK_MASS: f64 = 0.2;
const PIVOT: Vec3 = Vec3::new(-0.6, 4.5, -0.2);
const SUBSTEPS: usize = 16;
const TRAIL: usize = 192;
/// Largest bend of one hinge (rad) and the rubbing in it (N m s/rad).
const BEND: f64 = 1.0;
const RUB: f64 = 0.02;
/// Drag of a link moving sideways, half air density times drag coefficient times area (N s²/m²).
const DRAG: f64 = 0.5 * 1.2 * 1.1 * (2.0 * RADIUS * PITCH);
/// Links this close along the chain do not collide; their hinges limit the bend.
const NEIGHBOURS: usize = 2;

struct ChainWhip {
    world: RigidWorld,
    links: Vec<BodyHandle>,
    joints: Vec<JointHandle>,
    time: f64,
    start: f64,
    energy: f64,
    lost: f64,
    excess: f64,
    lowest: f64,
    regained: f64,
    crossings: Vec<f64>,
    fastest: f64,
    late: f64,
    bend: f64,
    separation: f64,
    trail: Vec<Vec3>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let along = Vec3::new(1.0, 0.0, 0.6).normalize();
    let side = along.cross(Vec3::Y);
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
        let capsule = ColliderGeometry::Capsule {
            radius: RADIUS,
            half_height: 0.5 * PITCH - RADIUS,
        };
        rigid::collider(&mut world, link, capsule, 0.3, 0.0)?;
        // Hinges bend the chain up and down and sideways in turn, never around its own length.
        let joint = rigid::joint(
            &mut world,
            links.last().copied(),
            link,
            JointType::Revolute,
            centre - along * (0.5 * PITCH),
            if i % 2 == 0 { side } else { Vec3::Y },
        )?;
        if i > 0 {
            world
                .scene
                .set_joint_limits(joint, JointAxis::AngX, Some([-BEND, BEND]))?;
        }
        world.scene.set_joint_brake(joint, JointAxis::AngX, RUB)?;
        joints.push(joint);
        links.push(link);
    }
    let start = rigid::energy(&world, &links)?;
    Ok(Box::new(ChainWhip {
        world,
        links,
        joints,
        time: 0.0,
        start,
        energy: start,
        lost: 0.0,
        excess: 0.0,
        lowest: start,
        regained: 0.0,
        crossings: Vec::new(),
        fastest: 0.0,
        late: 0.0,
        bend: 0.0,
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

    /// Drag on a link from its speed across its own length.
    fn drag(pose: Transform, velocity: Vec3) -> Vec3 {
        let along = pose.rotation * Vec3::Y;
        let across = velocity - along * velocity.dot(along);
        across * (-DRAG * across.length())
    }

    /// Power lost to the air and in the hinges (W).
    fn loss(&self) -> Result<f64> {
        let mut power = 0.0;
        for &link in &self.links {
            let velocity = self.world.scene.body_velocity(link)?.linear;
            power -= Self::drag(self.world.scene.body_pose(link)?, velocity).dot(velocity);
        }
        let rates = self.world.scene.state().joint_qd.host()?;
        Ok(power + RUB * rates.iter().map(|r| r * r).sum::<f64>())
    }

    /// Period of a small swing of a hanging chain, `2 pi / 1.2024 sqrt(L / g)` (s).
    fn small_swing() -> f64 {
        std::f64::consts::TAU / 1.2024 * (LINKS as f64 * PITCH / 9.81).sqrt()
    }

    /// Time of the last full swing of the tail over the line below the pivot (s).
    fn swing(&self) -> f64 {
        match self.crossings.as_slice() {
            [.., first, _, last] => last - first,
            _ => f64::NAN,
        }
    }

    /// Kinetic and potential energy left above the hanging chain, as a share of the fall.
    fn left(&self) -> f64 {
        1.0 + (self.energy - self.start) / Self::fall()
    }
}

impl Scene for ChainWhip {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let before = self.loss()?;
            let links = &self.links;
            let place = |body: Option<BodyHandle>| links.iter().position(|&l| Some(l) == body);
            self.world.step_with_forces(
                h,
                |a, b| match (place(a), place(b)) {
                    (Some(a), Some(b)) => a.abs_diff(b) <= NEIGHBOURS,
                    _ => false,
                },
                |scene, state, _, wrenches| {
                    let poses = state.body_q.host()?;
                    let speeds = state.body_qd.host()?;
                    for &link in links {
                        let i = scene.body_index(link).map_or(0, |b| b.index());
                        wrenches[i].linear += Self::drag(poses[i], speeds[i].linear);
                    }
                    Ok(())
                },
            )?;
            self.time += h;
            self.lost += 0.5 * h * (before + self.loss()?);
            self.energy = rigid::energy(&self.world, &self.links)?;
            let balance = (self.energy + self.lost - self.start) / Self::fall();
            self.excess = self.excess.max(balance);
            self.lowest = self.lowest.min(self.energy);
            self.regained = self
                .regained
                .max((self.energy - self.lowest) / Self::fall());
            let state = self.world.scene.state();
            let rate = state
                .joint_qd
                .host()?
                .iter()
                .fold(0.0, |most: f64, r| most.max(r.abs()));
            self.fastest = self.fastest.max(rate);
            if self.time > SPEC.seconds - 2.0 {
                self.late = self.late.max(rate);
            }
            for angle in state.joint_q.host()?.iter().skip(1) {
                self.bend = self.bend.max(angle.abs());
            }
            let tip = self.ends(self.links[LINKS - 1]).1;
            if let Some(last) = self.trail.last()
                && (last.x < PIVOT.x) != (tip.x < PIVOT.x)
            {
                self.crossings.push(self.time);
            }
            self.trail.push(tip);
            if self.trail.len() > TRAIL {
                self.trail.remove(0);
            }
        }
        for &joint in &self.joints {
            let (a, b) = rigid::joint_anchors(&self.world, joint)?;
            self.separation = self.separation.max((a - b).length());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        super::draw_post(canvas, PIVOT, palette::VIOLET, palette::SKY);
        for (i, pair) in self.trail.windows(2).enumerate() {
            let age = i as f64 / TRAIL as f64;
            let shade = palette::mix(palette::IVORY, palette::ROSE, age);
            canvas.capsule(pair[0], pair[1], 0.004 + 0.012 * age, shade);
        }
        for (i, &link) in self.links.iter().enumerate() {
            let (a, b) = self.ends(link);
            super::draw_link(canvas, i, a, b, [palette::TEAL, palette::CORAL]);
        }
        let tip = self.ends(self.links[LINKS - 1]).1;
        canvas.ball(tip, 0.06, palette::AMBER);
        canvas.text(format!("energy left    {:6.1} %", 100.0 * self.left()));
        canvas.text(format!("fastest joint  {:6.1} rad/s", self.fastest));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let stats = self.world.solver.refine_stats();
        vec![
            Check::at_most(
                "energy above start minus losses / energy of the fall",
                100.0 * self.excess,
                1.0,
                "%",
            ),
            Check::at_most(
                "energy regained after a low",
                100.0 * self.regained,
                0.1,
                "%",
            ),
            Check::at_most("energy left at the end", 100.0 * self.left(), 25.0, "%"),
            Check::at_most(
                "last full swing against the small swing of theory",
                100.0 * (self.swing() / Self::small_swing() - 1.0).abs(),
                6.0,
                "%",
            ),
            Check::at_least("fastest joint", self.fastest, 20.0, "rad/s"),
            Check::at_most("fastest joint in the last 2 s", self.late, 3.0, "rad/s"),
            Check::at_most("largest bend of a hinge", self.bend, BEND + 0.02, "rad"),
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
