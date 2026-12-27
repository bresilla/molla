use super::craft;
use crate::harness::prelude::*;
use crate::robots::kit::{self, Slot};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use std::f64::consts::{FRAC_PI_2, PI};

pub const SPEC: Spec = Spec {
    name: "solar_array",
    about: "Two satellites unfold a solar wing, with and without a cable that keeps the panels in step.",
    look_for: "each body turns the other way while its wing swings out; with the cable all panels open together, without it one after the other; the locked wings sway and calm down.",
    view: View::Orbit {
        start: camera([0.1, 2.55, 0.0], 7.2, 0.30, 0.16),
        rate: 0.0,
    },
    seconds: 24.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const STEP: f64 = 1.0 / 960.0;
/// The satellite body: mass and half sizes.
const BUS_MASS: f64 = 90.0;
const BUS: Vec3 = Vec3::new(0.45, 0.55, 0.50);
/// Yoke and panels: mass, length along the wing, height and thickness.
const YOKE: (f64, f64) = (3.3, 0.80);
const PANEL: (f64, f64) = (5.0, 0.76);
/// Place of the root hinge along the side of the body.
const ROOT: f64 = 0.10;
const HEIGHT: f64 = 1.42;
const THICK: f64 = 0.0158;
const PANELS: usize = 4;
const LINKS: usize = PANELS + 1;
/// Distance between the middle planes of folded neighbours.
const PITCH: f64 = 0.034;
/// Torsion springs of the root hinge and of the others (N m/rad), and the torque left when open.
const SPRING: [f64; 2] = [0.2499, 0.0936];
const LEFT: [f64; 2] = [0.15, 0.12];
/// Rotary damper of the root hinge and rubbing in the others (N m s/rad).
const RUB: [f64; 2] = [0.6, 0.03];
/// Stiffness of a closed latch (N m/rad) and damping ratio of the wing's first bending mode.
const LATCH: f64 = 3000.0;
const RATIO: f64 = 0.035;
/// First bending frequency of the open wing on the floating body (Hz).
const SWAY: f64 = 0.8;
/// Stiffness of the synchronising cables seen at a panel hinge (N m/rad) and their damping.
const CABLE: f64 = 12.0;
const CABLE_LOSS: f64 = 0.25;
const RELEASE: f64 = 1.0;
/// Heights of the two satellites over the floor.
const LEVELS: [f64; 2] = [3.45, 1.55];

/// Angle by which hinge `k` opens.
fn opening(k: usize) -> f64 {
    match k {
        0 => -FRAC_PI_2,
        k if k % 2 == 1 => PI,
        _ => -PI,
    }
}

fn link_size(k: usize) -> (f64, f64) {
    if k == 0 { YOKE } else { PANEL }
}

fn link_half(k: usize) -> Vec3 {
    Vec3::new(0.5 * link_size(k).1 - 0.004, 0.5 * HEIGHT, 0.5 * THICK)
}

/// Pose of every link in the frame of the body, and the point of every hinge, with the hinges
/// turned by `turned` from the folded state.
fn fold(turned: [f64; LINKS]) -> [(Transform, Vec3); LINKS] {
    let mut out = [(Transform::IDENTITY, Vec3::ZERO); LINKS];
    let mut hinge = Vec3::new(BUS.x + 0.07, 0.0, ROOT);
    let mut angle = 0.0;
    for k in 0..LINKS {
        angle += turned[k] - opening(k);
        let rotation = Quat::from_rotation_y(angle);
        let half = 0.5 * link_size(k).1;
        let face = |k: usize| {
            0.5 * PITCH
                * match k {
                    0 => 0.0,
                    k if k % 2 == 1 => 1.0,
                    _ => -1.0,
                }
        };
        let centre = hinge + rotation * Vec3::new(half, 0.0, -face(k));
        out[k] = (Transform::new(centre, rotation), hinge);
        hinge = centre + rotation * Vec3::new(half, 0.0, face(k + 1));
    }
    out
}

/// Turn of the body about Y while a wing with perfectly coupled hinges opens, from the angular
/// momentum that stays zero.
fn coupled_turn() -> f64 {
    const N: usize = 2000;
    let place = |u: f64| fold(std::array::from_fn(|k| opening(k) * u)).map(|(pose, _)| pose);
    let masses: [f64; LINKS] = std::array::from_fn(|k| link_size(k).0);
    let total = BUS_MASS + masses.iter().sum::<f64>();
    let spin_inertia = |k: usize| rigid::box_inertia(masses[k], link_half(k)).y;
    let h = 1.0 / N as f64;
    let mut turn = 0.0;
    for i in 0..N {
        let u = i as f64 * h;
        let (a, b, c) = (place(u), place(u + 0.5 * h), place(u + h));
        let moved: [Vec3; LINKS] = std::array::from_fn(|k| c[k].position - a[k].position);
        let centre: Vec3 = (0..LINKS).map(|k| b[k].position * masses[k]).sum::<Vec3>() / total;
        let drift: Vec3 = (0..LINKS).map(|k| moved[k] * masses[k]).sum::<Vec3>() / total;
        let mut inertia = rigid::box_inertia(BUS_MASS, BUS).y + BUS_MASS * centre.length_squared();
        let mut momentum = BUS_MASS * (-centre).cross(-drift).y;
        for k in 0..LINKS {
            let arm = b[k].position - centre;
            let own: f64 = (0..=k).map(|j| opening(j) * h).sum();
            inertia += spin_inertia(k) + masses[k] * arm.length_squared();
            momentum += spin_inertia(k) * own + masses[k] * arm.cross(moved[k] - drift).y;
        }
        turn -= momentum / inertia;
    }
    turn
}

struct Craft {
    bus: BodyHandle,
    links: [BodyHandle; LINKS],
    hinges: [JointHandle; LINKS],
    slots: [Slot; LINKS],
    cable: bool,
    /// Time each hinge locked (s).
    locked: [Option<f64>; LINKS],
    turn: f64,
    /// Largest angular momentum of the body alone (kg m²/s).
    busy: f64,
    /// Largest leftovers of the total momentum over that of the parts.
    leak: [f64; 2],
    /// Fastest sway of the wing tip against the body in the second before now and just after
    /// the last latch (rad/s).
    sway: [f64; 2],
    recent: f64,
}

struct SolarArray {
    world: RigidWorld,
    crafts: [Craft; 2],
    theory: f64,
    time: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.scene.set_gravity(Vec3::ZERO)?;
    world.solver.substeps = 1;
    let theory = coupled_turn();
    let mut crafts = Vec::new();
    for (level, cable) in LEVELS.into_iter().zip([true, false]) {
        crafts.push(craft_at(&mut world, level, -theory, cable)?);
    }
    for craft in &mut crafts {
        for k in 0..LINKS {
            craft.slots[k] = kit::slot(&world, craft.hinges[k])?;
        }
    }
    Ok(Box::new(SolarArray {
        world,
        crafts: crafts.try_into().map_err(|_| "two satellites")?,
        theory,
        time: 0.0,
    }))
}

fn craft_at(world: &mut RigidWorld, level: f64, heading: f64, cable: bool) -> Result<Craft> {
    let base = Transform::new(Vec3::new(-0.6, level, 0.0), Quat::from_rotation_y(heading));
    let bus = rigid::body(world, base, BUS_MASS, rigid::box_inertia(BUS_MASS, BUS))?;
    kit::part(
        world,
        Some(bus),
        Transform::IDENTITY,
        ColliderGeometry::Cuboid { half_extents: BUS },
        0.3,
        (1, 1),
    )?;
    let folded = fold([0.0; LINKS]);
    let mut links = Vec::new();
    let mut hinges = Vec::new();
    let mut parent = bus;
    for (k, (pose, hinge)) in folded.into_iter().enumerate() {
        let (mass, _) = link_size(k);
        let half = link_half(k);
        let link = rigid::body(
            world,
            base.compose(&pose),
            mass,
            rigid::box_inertia(mass, half),
        )?;
        kit::part(
            world,
            Some(link),
            Transform::IDENTITY,
            ColliderGeometry::Cuboid { half_extents: half },
            0.3,
            (1, 1),
        )?;
        world.scene.set_body_pair_excluded(parent, link, true)?;
        let joint = rigid::joint(
            world,
            Some(parent),
            link,
            JointType::Revolute,
            base.transform_point(hinge),
            Vec3::Y,
        )?;
        let open = opening(k);
        world.scene.set_joint_limits(
            joint,
            JointAxis::AngX,
            Some([
                open.min(0.0) - 0.2 * f64::from(open < 0.0),
                open.max(0.0) + 0.2 * f64::from(open > 0.0),
            ]),
        )?;
        links.push(link);
        hinges.push(joint);
        parent = link;
    }
    Ok(Craft {
        bus,
        links: links.try_into().map_err(|_| "links")?,
        hinges: hinges.try_into().map_err(|_| "hinges")?,
        slots: [Slot { q: 0, v: 0 }; LINKS],
        cable,
        locked: [None; LINKS],
        turn: 0.0,
        busy: 0.0,
        leak: [0.0; 2],
        sway: [0.0; 2],
        recent: 0.0,
    })
}

impl Craft {
    fn bodies(&self) -> Vec<BodyHandle> {
        std::iter::once(self.bus).chain(self.links).collect()
    }

    fn motor(&self, world: &mut RigidWorld, k: usize, target: f64, gains: [f64; 2]) -> Result<()> {
        world.scene.set_joint_motor(
            self.hinges[k],
            JointAxis::AngX,
            JointMotor {
                mode: JointTargetMode::Position,
                target_position: target,
                stiffness: gains[0],
                damping: gains[1],
                ..Default::default()
            },
        )?;
        Ok(())
    }

    /// Frees the folded wing: every hinge spring starts to push.
    fn release(&self, world: &mut RigidWorld) -> Result<()> {
        for k in 0..LINKS {
            let kind = usize::from(k > 0);
            let beyond = opening(k) + opening(k).signum() * LEFT[kind] / SPRING[kind];
            self.motor(world, k, beyond, [SPRING[kind], RUB[kind]])?;
        }
        Ok(())
    }

    /// Torques of the cable loops: each couples two neighbouring hinges through its pulleys.
    fn pull_cables(&self, world: &mut RigidWorld) -> Result<()> {
        let mut torque = [0.0; LINKS];
        for k in 0..LINKS - 1 {
            let ratio = if k == 0 { 2.0 } else { 1.0 };
            let (a, b) = (
                kit::reading(world, self.slots[k])?,
                kit::reading(world, self.slots[k + 1])?,
            );
            let pull = CABLE * (ratio * a.0 + b.0) + CABLE_LOSS * (ratio * a.1 + b.1);
            torque[k] -= ratio * pull;
            torque[k + 1] -= pull;
        }
        for (hinge, torque) in self.hinges.into_iter().zip(torque) {
            kit::effort(world, hinge, torque)?;
        }
        Ok(())
    }

    /// Closes the latch of every hinge that has reached its open angle.
    fn latch(&mut self, world: &mut RigidWorld, time: f64) -> Result<()> {
        for k in 0..LINKS {
            let (q, _) = kit::reading(world, self.slots[k])?;
            let open = opening(k);
            if self.locked[k].is_none() && (open - q) * open.signum() <= 0.0 {
                self.locked[k] = Some(time);
                let damping = RATIO * LATCH / (PI * SWAY);
                self.motor(world, k, open, [LATCH, damping])?;
            }
        }
        Ok(())
    }

    /// Largest angle by which a hinge is not open.
    fn unopened(&self, world: &RigidWorld) -> f64 {
        (0..LINKS)
            .map(|k| {
                let q = kit::reading(world, self.slots[k]).map_or(f64::NAN, |r| r.0);
                (q - opening(k)).abs()
            })
            .fold(0.0, f64::max)
    }

    fn all_locked(&self) -> Option<f64> {
        self.locked
            .iter()
            .try_fold(0.0_f64, |last, t| t.map(|t| last.max(t)))
    }

    fn watch(&mut self, world: &RigidWorld, time: f64, dt: f64) -> Result<()> {
        let body = world.scene.body_velocity(self.bus)?;
        self.turn += body.angular.y * dt;
        let own = rigid::momentum(world, &[self.bus])?;
        let centre = world.scene.body_world_com(self.bus)?;
        self.busy = self
            .busy
            .max((own.angular - centre.cross(own.linear)).length());
        let all = rigid::momentum(world, &self.bodies())?;
        self.leak[0] = self.leak[0].max(all.linear.length());
        self.leak[1] = self.leak[1].max(all.angular.length());
        let tip = world.scene.body_velocity(self.links[LINKS - 1])?.angular.y - body.angular.y;
        if let Some(last) = self.all_locked() {
            if time < last + 2.0 {
                self.sway[0] = self.sway[0].max(tip.abs());
            }
            self.recent = (self.recent * (1.0 - dt)).max(tip.abs());
            self.sway[1] = self.recent;
        }
        Ok(())
    }

    fn draw(&self, world: &RigidWorld, canvas: &mut Canvas, tint: Color32) {
        let pose = |b: BodyHandle| world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        let bus = pose(self.bus);
        craft::bus(canvas, bus, BUS, tint);
        let top = Vec3::new(-0.12, BUS.y, 0.0);
        craft::dish(
            canvas,
            bus.transform_point(top),
            bus.rotation * Vec3::new(-0.5, 1.0, 0.35),
            0.2,
        );
        let up = bus.rotation * Vec3::Y;
        let joints = fold([0.0; LINKS]);
        for k in 0..LINKS {
            let link = pose(self.links[k]);
            let half = link_half(k);
            if k == 0 {
                for y in [-0.42, 0.42] {
                    for (from, to) in [
                        (Vec3::NEG_X, Vec3::new(1.0, y, 0.0)),
                        (Vec3::new(1.0, y, 0.0), Vec3::X),
                    ] {
                        let at = |p: Vec3| {
                            link.transform_point(Vec3::new(p.x * half.x, p.y * HEIGHT, 0.0))
                        };
                        canvas.capsule(at(from), at(to), 0.014, palette::STEEL);
                    }
                }
            } else {
                craft::solar_panel(canvas, link, half, tint);
            }
            let hinge = link
                .compose(&joints[k].0.inverse())
                .transform_point(joints[k].1);
            let done = if self.locked[k].is_some() {
                palette::LIME
            } else {
                palette::GRAPHITE
            };
            let reach = if k == 0 { [0.0, 0.0] } else { [-0.55, 0.55] };
            for y in reach {
                let at = hinge + up * y;
                canvas.cylinder(at - up * 0.06, at + up * 0.06, 0.019, done);
            }
        }
        let bracket = bus.transform_point(Vec3::new(BUS.x, 0.0, ROOT));
        let root = bus.transform_point(joints[0].1);
        canvas.cylinder(bracket, root, 0.03, palette::GRAPHITE);
        if self.cable {
            self.draw_cables(world, canvas, up);
        }
    }

    /// Two cable runs along the lower edge of every link and the pulleys at its ends.
    fn draw_cables(&self, world: &RigidWorld, canvas: &mut Canvas, up: Vec3) {
        for k in 0..LINKS - 1 {
            let Ok(link) = world.scene.body_pose(self.links[k]) else {
                continue;
            };
            let half = link_half(k);
            let low = -0.5 * HEIGHT - 0.03;
            // The first loop follows the yoke's lower strut down from the root hinge.
            let y = |x: f64| if k == 0 && x < 0.0 { -0.08 } else { low };
            let end = |x: f64, z: f64| link.transform_point(Vec3::new(x * half.x, y(x), z));
            for z in [-0.022, 0.022] {
                canvas.rod(end(-1.0, z), end(1.0, z), 0.005, 8, palette::AMBER);
            }
            for x in [-1.0, 1.0] {
                let at = end(x, 0.0);
                canvas.cylinder(at - up * 0.012, at + up * 0.012, 0.027, palette::AMBER);
            }
        }
    }
}

impl SolarArray {
    /// Elastic energy of springs, latches and cables plus the kinetic energy (J).
    fn energy(&self) -> Result<f64> {
        let mut total = 0.0;
        for craft in &self.crafts {
            total += rigid::energy(&self.world, &craft.bodies())?;
            let q: Vec<f64> = craft
                .slots
                .iter()
                .map(|s| Ok(kit::reading(&self.world, *s)?.0))
                .collect::<Result<_>>()?;
            for k in 0..LINKS {
                let kind = usize::from(k > 0);
                let left = (opening(k) - q[k]) * opening(k).signum();
                total += if craft.locked[k].is_some() {
                    0.5 * LATCH * left * left
                } else {
                    0.5 * SPRING[kind] * left * left + LEFT[kind] * left
                };
            }
            if craft.cable {
                for k in 0..LINKS - 1 {
                    let ratio = if k == 0 { 2.0 } else { 1.0 };
                    total += 0.5 * CABLE * (ratio * q[k] + q[k + 1]).powi(2);
                }
            }
        }
        Ok(total)
    }
}

impl Scene for SolarArray {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / STEP).round() as usize {
            for craft in &self.crafts {
                if self.time < RELEASE && self.time + STEP >= RELEASE {
                    craft.release(&mut self.world)?;
                }
                if craft.cable && self.time >= RELEASE {
                    craft.pull_cables(&mut self.world)?;
                }
            }
            self.world.step(STEP)?;
            self.time += STEP;
            for craft in &mut self.crafts {
                craft.latch(&mut self.world, self.time)?;
                craft.watch(&self.world, self.time, STEP)?;
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        // The camera follows the growing wings and comes closer while the hinges lock.
        let ease = |from: f64, span: f64| kit::blend((self.time - from) / span).0;
        let (pan, near) = (ease(2.0, 7.0), ease(6.0, 2.6) * (1.0 - ease(12.6, 4.0)));
        let mut view = SPEC.view.at(0.0);
        view.target.x += 1.15 * pan - 0.25 * near;
        view.distance -= 1.0 * near;
        canvas.camera = Some(view);
        for (craft, tint) in self.crafts.iter().zip([palette::TEAL, palette::CORAL]) {
            canvas.hero(|canvas| craft.draw(&self.world, canvas, tint));
        }
        let row = |name: &str, unit: &str, value: &dyn Fn(&Craft) -> String| {
            let cells: String = self
                .crafts
                .iter()
                .map(|c| format!("{:>10}", value(c)))
                .collect();
            format!("{name:<16}{cells} {unit}")
        };
        canvas.text(row("", "", &|c| {
            if c.cable { "cable" } else { "no cable" }.to_string()
        }));
        canvas.text(row("hinges locked", &format!("of {LINKS}"), &|c| {
            c.locked.iter().flatten().count().to_string()
        }));
        canvas.text(row("body has turned", "deg", &|c| {
            format!("{:.0}", c.turn.to_degrees().abs())
        }));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        let energy = self.energy()?;
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: energy,
                scale: energy,
            }),
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let [tied, free] = &self.crafts;
        let most = |f: &dyn Fn(&Craft) -> f64| self.crafts.iter().map(f).fold(0.0, f64::max);
        let calm = most(&|c| c.sway[1] / c.sway[0].max(1e-12));
        let spread = |c: &Craft| {
            let times = || c.locked.iter().map(|t| t.unwrap_or(f64::NAN));
            times().fold(0.0, f64::max) - times().fold(f64::INFINITY, f64::min)
        };
        vec![
            Check::within(
                "turn of the body with the cable off the momentum balance",
                100.0 * (tied.turn - self.theory) / self.theory,
                1.0,
                "%",
            ),
            Check::at_most(
                "total spin left over that of the body",
                most(&|c| c.leak[1] / c.busy),
                1e-9,
                "",
            ),
            Check::at_most("total momentum left", most(&|c| c.leak[0]), 1e-9, "kg m/s"),
            Check::at_most(
                "hinges not open at the end",
                most(&|c| c.unopened(&self.world)).to_degrees(),
                0.5,
                "deg",
            ),
            Check::at_most(
                "time between latches with the cable",
                spread(tied),
                0.6,
                "s",
            ),
            Check::at_least("time between latches without it", spread(free), 1.0, "s"),
            Check::at_most(
                "sway at the end over the first sway",
                100.0 * calm,
                25.0,
                "%",
            ),
        ]
    }
}
