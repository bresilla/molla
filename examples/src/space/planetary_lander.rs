use crate::harness::outdoor;
use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::{FRAC_PI_4, PI, TAU};

pub const SPEC: Spec = Spec {
    name: "planetary_lander",
    about: "Three landers cut their engines and drop onto lunar slopes; crushable leg cores stop them.",
    look_for: "the uphill legs touch and crush first, then the lander rocks onto the downhill pair; the cores stay crushed, and nothing bounces or tips.",
    view: View::Orbit {
        start: camera([1.0, 5.5, 0.0], 14.5, 0.06, 0.20),
        rate: 0.018,
    },
    seconds: 8.2,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const GRAVITY: f64 = 1.62;
const SUBSTEPS: usize = 16;
const FRICTION: f64 = 0.9;
const BODY_MASS: f64 = 600.0;
const PAD_MASS: f64 = 4.0;
const DESCENT: f64 = 1.3;
/// Height of the pads above the ground under the lander when the engine cuts.
const CUT: f64 = 1.0;
const CRUSH: f64 = 1700.0;
const STROKE: f64 = 0.55;
/// Horizontal distance of each foot from the lander's axis.
const FOOT: f64 = 1.75;
/// Pad centre below the body's centre with the legs extended.
const LEG: f64 = 1.75;
const PAD_RADIUS: f64 = 0.3;
const PAD_HALF: f64 = 0.05;
const SLOPES: [f64; 3] = [0.0, 8.0, 15.0];
const SITES: [f64; 3] = [-6.4, 0.0, 6.6];
/// Engine cut times, each just after a whole number of steps (s).
const CUTS: [f64; 3] = [0.6, 2.1001, 3.6];
/// Points the camera looks at while the last lander is up and when it stands.
const AIM: [Vec3; 2] = [Vec3::new(1.0, 5.5, 0.0), Vec3::new(0.5, 3.0, 0.0)];
/// Half length of each sloped site.
const SITE: f64 = 2.9;

struct Lander {
    body: BodyHandle,
    pads: [BodyHandle; 4],
    start: Vec3,
    slope: f64,
    burning: bool,
    /// Total energy when the engine cut.
    energy: f64,
    touchdown: Option<f64>,
    stroke: [f64; 4],
    /// Work done on the leg cores.
    absorbed: f64,
    /// Work done on the ground by the pads.
    ground: f64,
    travel: [f64; 4],
}

struct Landing {
    world: RigidWorld,
    landers: Vec<Lander>,
    time: f64,
    /// Longest mean of leg crush plus pad sinking of the lander on the level (m).
    braking: f64,
}

fn foot(k: usize) -> Vec3 {
    let a = FRAC_PI_4 + 0.5 * PI * k as f64;
    Vec3::new(a.cos(), 0.0, a.sin()) * FOOT
}

/// Corners of a site: a wedge rising toward -X at `slope` radians around the site centre.
fn wedge(site: f64, slope: f64) -> Vec<Vec3> {
    let rise = 2.0 * SITE * slope.tan();
    let mut points = Vec::new();
    for z in [-SITE, SITE] {
        points.extend([
            Vec3::new(site + SITE, 0.0, z),
            Vec3::new(site - SITE, rise, z),
            Vec3::new(site - SITE - 1.6 * rise, -0.2, z),
            Vec3::new(site + SITE, -0.2, z),
        ]);
    }
    points
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(landing(SITES.len(), CRUSH)?))
}

/// The first `count` landers, their leg cores crushing at `crush` newtons.
fn landing(count: usize, crush: f64) -> Result<Landing> {
    let mut world = RigidWorld::new()?;
    world.scene.set_gravity(-Vec3::Y * GRAVITY)?;
    rigid::ground(&mut world, FRICTION)?;
    let mut landers = Vec::new();
    for ((site, degrees), cut) in SITES.into_iter().zip(SLOPES).zip(CUTS).take(count) {
        let slope = degrees.to_radians();
        if slope > 0.0 {
            let mound = rigid::fixed(&mut world, Transform::IDENTITY)?;
            let hull = ColliderGeometry::ConvexHull(wedge(site, slope));
            rigid::collider(&mut world, mound, hull, FRICTION, 0.0)?;
        }
        let under = SITE * slope.tan();
        let start = Vec3::new(site, under + CUT + DESCENT * cut + LEG + PAD_HALF, 0.0);
        let body = rigid::body(
            &mut world,
            Transform::from_translation(start),
            BODY_MASS,
            Vec3::new(420.0, 500.0, 420.0),
        )?;
        let falling = SpatialVector::new(-Vec3::Y * DESCENT, Vec3::ZERO);
        world.scene.set_body_velocity(body, falling)?;
        let mut pads = Vec::new();
        for k in 0..4 {
            let at = start + foot(k) - Vec3::Y * LEG;
            let pad = rigid::body(
                &mut world,
                Transform::from_translation(at),
                PAD_MASS,
                Vec3::splat(0.12),
            )?;
            world.scene.set_body_velocity(pad, falling)?;
            let mut sole = ColliderDesc::new(ColliderGeometry::Cylinder {
                half_height: PAD_HALF,
                radius: PAD_RADIUS,
            });
            sole.parent = Some(pad);
            sole.friction = FRICTION;
            world.scene.insert_collider(sole)?;
            let core = rigid::joint(
                &mut world,
                Some(body),
                pad,
                JointType::Prismatic,
                at,
                Vec3::Y,
            )?;
            world.scene.set_joint_motor(
                core,
                JointAxis::LinX,
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    damping: 1e7,
                    max_force: crush,
                    ..Default::default()
                },
            )?;
            world
                .scene
                .set_joint_limits(core, JointAxis::LinX, Some([0.0, STROKE]))?;
            pads.push(pad);
        }
        landers.push(Lander {
            body,
            pads: pads.try_into().map_err(|_| "four pads")?,
            start,
            slope,
            burning: true,
            energy: 0.0,
            touchdown: None,
            stroke: [0.0; 4],
            absorbed: 0.0,
            ground: 0.0,
            travel: [0.0; 4],
        });
    }
    Ok(Landing {
        world,
        landers,
        time: 0.0,
        braking: 0.0,
    })
}

/// Way in which four cores stop the body from `speed` on level ground.
fn braking_distance(speed: f64) -> f64 {
    0.5 * BODY_MASS * speed * speed / (4.0 * CRUSH - BODY_MASS * GRAVITY)
}

fn drop_speed() -> f64 {
    (DESCENT * DESCENT + 2.0 * GRAVITY * CUT).sqrt()
}

impl Lander {
    fn bodies(&self) -> [BodyHandle; 5] {
        let [a, b, c, d] = self.pads;
        [self.body, a, b, c, d]
    }

    fn strokes(&self, world: &RigidWorld) -> [f64; 4] {
        let body = world
            .scene
            .body_pose(self.body)
            .unwrap_or(Transform::IDENTITY);
        self.pads.map(|p| {
            let at = world
                .scene
                .body_pose(p)
                .map_or(Vec3::NAN, |pose| pose.position);
            body.inverse_transform_point(at).y + LEG
        })
    }

    /// Depth of the sole of every pad below the level ground.
    fn sinking(&self, world: &RigidWorld) -> [f64; 4] {
        self.pads.map(|p| {
            let height = world.scene.body_pose(p).map_or(f64::NAN, |q| q.position.y);
            (PAD_HALF - height).max(0.0)
        })
    }

    fn speed(&self, world: &RigidWorld) -> f64 {
        world
            .scene
            .body_velocity(self.body)
            .map_or(f64::NAN, |v| v.linear.length() + v.angular.length())
    }

    fn draw(&self, world: &RigidWorld, canvas: &mut Canvas, accent: Color32) {
        let Ok(pose) = world.scene.body_pose(self.body) else {
            return;
        };
        let foil = Color32::from_rgb(222, 164, 62);
        let first = canvas.triangles.len();
        octagon(canvas, pose, [-0.45, 0.35], [1.12, 1.12], foil);
        for t in &mut canvas.triangles[first..] {
            t.material = 12.0;
        }
        octagon(canvas, pose, [0.35, 0.47], [1.16, 1.16], palette::GRAPHITE);
        octagon(canvas, pose, [0.47, 1.45], [0.82, 0.66], accent);
        octagon(canvas, pose, [1.45, 1.6], [0.66, 0.34], palette::STEEL);
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z));
        for k in 0..4 {
            let a = 0.5 * PI * k as f64;
            let (x, z) = (0.92 * a.cos(), 0.92 * a.sin());
            canvas.ball(at(x, 0.66, z), 0.25, palette::IVORY);
            let (u, w) = (0.75 * a.cos(), 0.75 * a.sin());
            canvas.cylinder(
                at(0.99 * u, 1.02, 0.99 * w),
                at(1.02 * u, 1.02, 1.02 * w),
                0.13,
                outdoor::GLASS,
            );
        }
        canvas.capsule(at(0.0, 1.55, 0.0), at(0.0, 2.15, 0.0), 0.02, palette::STEEL);
        canvas.cylinder(
            at(0.0, 2.05, 0.0),
            at(0.05, 2.11, 0.05),
            0.22,
            palette::IVORY,
        );
        canvas.cylinder(
            at(0.0, -0.75, 0.0),
            at(0.0, -0.45, 0.0),
            0.3,
            palette::GRAPHITE,
        );
        canvas.cylinder(
            at(0.0, -0.95, 0.0),
            at(0.0, -0.75, 0.0),
            0.4,
            palette::GRAPHITE,
        );
        if self.burning {
            for (length, radius, colour) in
                [(1.5, 0.12, palette::AMBER), (1.05, 0.24, palette::CORAL)]
            {
                canvas.capsule(
                    at(0.0, -1.0, 0.0),
                    at(0.0, -1.0 - length, 0.0),
                    radius,
                    colour,
                );
            }
        }
        for (k, stroke) in self.strokes(world).into_iter().enumerate() {
            let Ok(pad) = world.scene.body_pose(self.pads[k]) else {
                continue;
            };
            let f = foot(k);
            let out = f / FOOT;
            let knee = |y: f64| pose.transform_point(f + Vec3::Y * y);
            let hot = palette::mix(palette::LIME, palette::CORAL, stroke / 0.4);
            canvas.cylinder(knee(-1.0), knee(-0.05), 0.11, palette::IVORY);
            canvas.cylinder(pad.position, knee(-0.95), 0.07, palette::STEEL);
            canvas.cylinder(knee(-1.04), knee(-1.0), 0.125, hot);
            canvas.cylinder(knee(-0.05), knee(-0.01), 0.125, hot);
            let core = knee(-0.95 + 0.85 * (stroke / STROKE));
            canvas.cylinder(knee(-0.95), core, 0.118, palette::CORAL);
            for (inner, y) in [(0.95, -0.35), (1.05, 0.3)] {
                for side in [-0.32, 0.32] {
                    let swing = Vec3::new(-out.z, 0.0, out.x) * side;
                    let root = pose.transform_point(out * inner + swing + Vec3::Y * y);
                    canvas.capsule(root, knee(-0.5 + 0.35 * (y + 0.35)), 0.03, palette::STEEL);
                }
            }
            let up = pad.rotation * Vec3::Y * PAD_HALF;
            canvas.cylinder(pad.position - up, pad.position + up, PAD_RADIUS, foil);
        }
    }
}

/// Eight-sided frustum about the local Y axis between two heights.
fn octagon(canvas: &mut Canvas, pose: Transform, y: [f64; 2], r: [f64; 2], colour: Color32) {
    let ring = |end: usize, k: usize| {
        let a = TAU * (k as f64 + 0.5) / 8.0;
        pose.transform_point(Vec3::new(r[end] * a.cos(), y[end], r[end] * a.sin()))
    };
    let middle = |end: usize| pose.transform_point(Vec3::Y * y[end]);
    let inside = (middle(0) + middle(1)) * 0.5;
    for k in 0..8 {
        canvas.quad(
            [ring(0, k), ring(0, k + 1), ring(1, k + 1), ring(1, k)],
            inside,
            colour,
        );
        for end in 0..2 {
            let q = [middle(end), ring(end, k), ring(end, k + 1)];
            canvas.quad([q[0], q[1], q[2], q[2]], inside, colour);
        }
    }
}

impl Landing {
    /// Velocity, spin and position of every pad.
    fn pad_motion(&self) -> Result<Vec<[[Vec3; 3]; 4]>> {
        let mut all = Vec::new();
        for lander in &self.landers {
            let mut motion = [[Vec3::ZERO; 3]; 4];
            for (m, pad) in motion.iter_mut().zip(lander.pads) {
                let v = self.world.scene.body_velocity(pad)?;
                *m = [
                    v.linear,
                    v.angular,
                    self.world.scene.body_pose(pad)?.position,
                ];
            }
            all.push(motion);
        }
        Ok(all)
    }

    /// Adds the latest step's work on the ground, given the pads' motion before it: each contact
    /// impulse times the mean of the velocities before and after the step.
    fn weigh_contacts(&mut self, arriving: &[[[Vec3; 3]; 4]]) -> Result<()> {
        let pairs = self.world.contact_pairs();
        for (lander, before) in self.landers.iter_mut().zip(arriving) {
            for (k, pad) in lander.pads.iter().enumerate() {
                let points = pairs
                    .iter()
                    .filter(|p| p.bodies.contains(&Some(*pad)))
                    .flat_map(|p| {
                        let side = if p.bodies[0] == Some(*pad) { 1.0 } else { -1.0 };
                        p.points.iter().map(move |c| (side, c))
                    })
                    .filter(|(_, c)| c.normal_impulse > 0.0);
                for (side, c) in points {
                    let v = self.world.scene.body_velocity_at_point(*pad, c.point)?;
                    let [v0, w0, x0] = before[k];
                    let mean = (v + v0 + w0.cross(c.point - x0)) * 0.5;
                    let impulse = c.normal * c.normal_impulse + c.tangent_impulse;
                    lander.ground += side * impulse.dot(mean);
                }
            }
        }
        Ok(())
    }
}

impl Landing {
    /// Measured braking distance on the level against the closed form (%).
    fn braking_off(&self) -> f64 {
        100.0 * (self.braking / braking_distance(drop_speed()) - 1.0).abs()
    }
}

impl Scene for Landing {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            for (lander, cut) in self.landers.iter_mut().zip(CUTS) {
                if self.time < cut {
                    for b in lander.bodies() {
                        let mass = self.world.scene.body_mass_properties(b)?.mass;
                        let lift = SpatialVector::new(Vec3::Y * mass * GRAVITY, Vec3::ZERO);
                        self.world.scene.reset_body_forces(b)?;
                        self.world.scene.add_body_wrench(b, lift)?;
                    }
                } else if lander.burning {
                    lander.burning = false;
                    for b in lander.bodies() {
                        self.world.scene.reset_body_forces(b)?;
                    }
                    lander.energy = rigid::energy(&self.world, &lander.bodies())?;
                }
            }
            let falling: Vec<f64> = self
                .landers
                .iter()
                .map(|l| {
                    self.world
                        .scene
                        .body_velocity(l.body)
                        .map_or(f64::NAN, |v| -v.linear.y)
                })
                .collect();
            let arriving = self.pad_motion()?;
            self.world.step(h)?;
            self.time += h;
            self.weigh_contacts(&arriving)?;
            for (lander, speed) in self.landers.iter_mut().zip(falling) {
                let now = lander.strokes(&self.world);
                for (k, s) in now.iter().enumerate() {
                    lander.travel[k] += (s - lander.stroke[k]).abs();
                }
                if lander.touchdown.is_none() && now.iter().any(|s| *s > 1e-4) {
                    lander.touchdown = Some(speed);
                }
                lander.stroke = now;
                lander.absorbed = CRUSH * lander.travel.iter().sum::<f64>();
            }
            let level = &self.landers[0];
            if level.touchdown.is_some() {
                let sunk = level.sinking(&self.world);
                let way = level.stroke.iter().zip(sunk).map(|(s, d)| s + d);
                self.braking = self.braking.max(way.sum::<f64>() / 4.0);
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (site, degrees) in SITES.into_iter().zip(SLOPES) {
            if degrees == 0.0 {
                continue;
            }
            let p = wedge(site, degrees.to_radians());
            let inside = p.iter().copied().sum::<Vec3>() / 8.0;
            for [a, b, c] in [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5]] {
                outdoor::slab(canvas, [p[a], p[b], p[c]], outdoor::TILE);
            }
            for side in [0, 4] {
                canvas.quad(
                    [p[side], p[side + 1], p[side + 2], p[side + 3]],
                    inside,
                    palette::STEEL,
                );
            }
        }
        let accents = [palette::TEAL, palette::VIOLET, palette::CORAL];
        for (lander, accent) in self.landers.iter().zip(accents) {
            canvas.hero(|canvas| lander.draw(&self.world, canvas, accent));
        }
        let last = &self.landers[2];
        if let Ok(pose) = self.world.scene.body_pose(last.body) {
            let ground = SITE * last.slope.tan() + LEG;
            let up = (pose.position.y - ground) / (last.start.y - ground);
            canvas.focus = Some(AIM[1].lerp(AIM[0], up.clamp(0.0, 1.0)));
        }
        let row = |name: &str, unit: &str, value: &dyn Fn(&Lander) -> Option<String>| {
            let cells = self.landers.iter().map(|l| {
                let text = value(l).unwrap_or_else(|| "-".to_string());
                format!("{text:>6}")
            });
            format!("{name:<18}{} {unit}", cells.collect::<String>())
        };
        canvas.text(row("ground slope", "deg", &|l| {
            Some(format!("{:.0}", l.slope.to_degrees()))
        }));
        canvas.text(row("touchdown speed", "m/s", &|l| {
            l.touchdown.map(|v| format!("{v:.2}"))
        }));
        canvas.text(row("legs crushed by", "mm", &|l| {
            let most = l.stroke.iter().copied().fold(0.0, f64::max);
            l.touchdown.map(|_| format!("{:.0}", most * 1e3))
        }));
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
        let level = &self.landers[0];
        let off = |a: f64, b: f64| 100.0 * (a / b - 1.0).abs();
        let most = |f: &dyn Fn(&Lander) -> f64| self.landers.iter().map(f).fold(0.0, f64::max);
        let unaccounted = most(&|l| {
            let now = rigid::energy(&self.world, &l.bodies()).unwrap_or(f64::NAN);
            let taken = l.absorbed + l.ground;
            100.0 * (taken / (l.energy - now) - 1.0).abs()
        });
        let tilt = most(&|l| {
            let up = self
                .world
                .scene
                .body_pose(l.body)
                .map_or(Vec3::NAN, |p| p.rotation * Vec3::Y);
            up.y.clamp(-1.0, 1.0).acos() - l.slope
        });
        let slid = most(&|l| {
            self.world
                .scene
                .body_pose(l.body)
                .map_or(f64::NAN, |p| (p.position - l.start).with_y(0.0).length())
        });
        vec![
            Check::at_most(
                "touchdown speed off the free fall",
                off(level.touchdown.unwrap_or(f64::NAN), drop_speed()),
                1.0,
                "%",
            ),
            Check::at_most(
                "leg crush and pad sinking off the closed form",
                self.braking_off(),
                1.0,
                "%",
            ),
            Check::at_most(
                "energy lost off the work of the cores and on the ground",
                unaccounted,
                2.0,
                "%",
            ),
            Check::at_most(
                "deepest crush",
                most(&|l| l.stroke.iter().copied().fold(0.0, f64::max)) * 1e3,
                0.95 * STROKE * 1e3,
                "mm",
            ),
            Check::at_most("tilt beyond the slope", tilt.to_degrees(), 3.0, "deg"),
            Check::at_most("slide from the aim point", slid, 0.6, "m"),
            Check::at_most(
                "speed at the end",
                most(&|l| l.speed(&self.world)) * 1e3,
                5.0,
                "mm/s",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn braking_distance_shows_cores_that_are_five_percent_too_weak() {
        let off = |crush: f64| {
            let mut scene = landing(1, crush).unwrap();
            while scene.time < 2.0 {
                scene.step(1.0 / 30.0).unwrap();
            }
            scene.braking_off()
        };
        let (right, weak) = (off(CRUSH), off(0.95 * CRUSH));
        println!("braking distance off by {right:.3} %, with weak cores by {weak:.3} %");
        assert!(right <= 1.0, "off by {right} %");
        assert!(weak > 1.0, "off by {weak} %");
    }
}
