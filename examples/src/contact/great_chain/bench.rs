//! Three stages of the great chain reaction on their own: worm and cam, clock, chain and hook. A
//! motor stands in for the water wheel, a braked arm for the electric switch.

use super::clockwork::{self, Clockwork};
use super::table_chain::{self, TableChain};
use super::watch::Watch;
use super::worm_cam::{self, Rub, WormCam};
use crate::harness::prelude::*;
use crate::joints::gears::{self, Shaft, drive, ease};
use crate::render::draw::Camera;
use molla_sim::joint_control::JointAxis;

pub const SPEC: Spec = Spec {
    name: "great_gears",
    about: "A worm turns a cam, the cam frees a clock, the clock lets its weight down on a hook, the hook frees a chain.",
    look_for: "each part sets off the next: cam, pendulum, weight, hook, chain, switch.",
    view: View::Fixed(camera([1.3, 0.95, 0.2], 3.6, 0.1, 0.14)),
    seconds: 16.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

/// Views of worm and cam, of the clock, of its weight above the hook, and of the chain.
const SHOTS: [Camera; 4] = [
    camera([2.15, 1.30, 0.05], 1.75, 0.1, 0.12),
    camera([1.40, 1.27, 0.0], 1.35, 0.1, 0.12),
    camera([0.98, 1.15, 0.25], 1.15, 0.1, 0.12),
    camera([0.40, 0.78, 0.55], 1.3, 0.1, 0.12),
];

/// Left edge of the table, in front of the clock.
const EDGE: Vec3 = Vec3::new(0.0, 0.95, 0.55);
/// How far the pad of the hook lies behind the table: under the weight.
const BACK: f64 = EDGE.z - clockwork::WEIGHT_AT.z;
/// Room between the weight and the pad of the hook at the start (m).
const ROOM: f64 = 0.06;
/// The water wheel's shaft right of the cam, and its middle in front of the bevel gears.
const REACH: f64 = 0.908;
const SHAFT: f64 = 0.32;
const SPEED: f64 = 3.0;
const SOLVER_STEPS: usize = 4;
const STEP: f64 = 1.0 / 300.0;
/// Arm of the switch: hinge and length.
const HINGE: Vec3 = Vec3::new(-0.14, 0.5, EDGE.z);
const ARM: Vec3 = Vec3::new(0.085, 0.006, 0.03);

/// What a run changes: links taken out, and how hard things are.
#[derive(Clone, Copy)]
pub struct Case {
    /// Speed of the water wheel (rad/s); without one nothing drives or brakes it.
    pub speed: Option<f64>,
    /// Largest torque that drives the shaft (N m).
    pub effort: f64,
    /// Mass of the clock's weight (kg); at zero there is none.
    pub weight: f64,
    pub rub: Rub,
    /// Friction of chain and table, and how heavy the block that shuts the hook is.
    pub table: f64,
    pub keeper: f64,
    /// Whether the switch's arm is locked once it is shut, as by a perfect latch.
    pub latched: bool,
    /// How far clock and table stand off their places (m).
    pub off: [Vec3; 2],
    /// Mass and inertia of the wheel on the shaft against the usual ones.
    pub wheel: f64,
    /// Force at the ball that the switch resists with (N).
    pub switch: f64,
}

impl Case {
    pub const WHOLE: Self = Self {
        speed: Some(SPEED),
        effort: f64::INFINITY,
        weight: clockwork::WEIGHT,
        rub: Rub::USUAL,
        table: table_chain::FRICTION,
        keeper: 1.0,
        latched: false,
        off: [Vec3::ZERO; 2],
        wheel: 1.0,
        switch: 3.33,
    };
}

/// When each part first moved (s).
#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub freed: Option<f64>,
    pub landed: Option<f64>,
    pub unhooked: Option<f64>,
    pub switched: Option<f64>,
}

pub struct Rig {
    pub world: RigidWorld,
    case: Case,
    motor: JointHandle,
    hinge: JointHandle,
    pub shaft: Shaft,
    pub cam: WormCam,
    pub clock: Clockwork,
    pub chain: TableChain,
    pub arm: Shaft,
    pub times: Times,
    pub watch: Watch,
    shot: usize,
    pub time: f64,
    /// Largest torque of the bevel gears on the shaft until the cam lets go (N m), and their work (J).
    pub torque: [f64; 2],
    /// Largest swing once the pendulum is free (rad).
    pub swing: f64,
}

/// Places of clock and cam that fit the table at `edge`.
fn places(edge: Vec3) -> [Transform; 2] {
    let weight = clockwork::WEIGHT_AT;
    let pad = table_chain::pad(BACK);
    let bottom = pad.y + ROOM + clockwork::HALF_WEIGHT.y;
    let clock = edge + Vec3::new(pad.x - weight.x, bottom - weight.y, -edge.z);
    [clock, clock + clockwork::cam_axis()].map(Transform::from_translation)
}

impl Rig {
    pub fn new(case: Case) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = SOLVER_STEPS;
        rigid::ground(&mut world, 0.5)?;
        let [clock_at, cam_at] = places(EDGE);
        let [clock_at, table_at] = [clock_at.position, EDGE];
        let clock_at = Transform::from_translation(clock_at + case.off[0]);
        let table_at = Transform::from_translation(table_at + case.off[1]);
        let axis = cam_at.position + worm_cam::crossing(REACH) + Vec3::Z * SHAFT;
        let (mass, inertia) = gears::disc(0.24, 0.06);
        let (mass, inertia) = (case.wheel * mass, inertia * case.wheel);
        let wheel = rigid::body(&mut world, Transform::from_translation(axis), mass, inertia)?;
        let motor = rigid::joint(&mut world, None, wheel, JointType::Revolute, axis, Vec3::Z)?;
        let cam = worm_cam::add_rubbing(&mut world, wheel, cam_at, REACH, 1.0, case.rub)?;
        let clock = clockwork::add_with(&mut world, clock_at, case.weight, case.rub.cam)?;
        let chain = table_chain::add_rubbing(&mut world, table_at, BACK, case.table, case.keeper)?;
        let mass = 0.03;
        let at = HINGE + Vec3::X * ARM.x;
        let arm = rigid::body(
            &mut world,
            Transform::from_translation(at),
            mass,
            rigid::box_inertia(mass, ARM),
        )?;
        let hinge = rigid::joint(&mut world, None, arm, JointType::Revolute, HINGE, Vec3::Z)?;
        world
            .scene
            .set_joint_limits(hinge, JointAxis::AngX, Some([-0.35, 0.05]))?;
        drive(&mut world, hinge, 0.0, [50.0, case.switch * -HINGE.x])?;
        rigid::collider(
            &mut world,
            arm,
            ColliderGeometry::Cuboid { half_extents: ARM },
            0.3,
            0.0,
        )?;
        Ok(Self {
            shaft: Shaft::new(&world, wheel, Vec3::Z)?,
            arm: Shaft::new(&world, arm, Vec3::NEG_Z)?,
            world,
            case,
            motor,
            hinge,
            cam,
            clock,
            chain,
            times: Times::default(),
            watch: Watch::default(),
            shot: 0,
            time: 0.0,
            torque: [0.0; 2],
            swing: 0.0,
        })
    }

    pub fn step(&mut self) -> Result<()> {
        if let Some(speed) = self.case.speed {
            let speed = speed * ease(self.time, [0.0, 1.0]);
            drive(&mut self.world, self.motor, speed, [50.0, self.case.effort])?;
        }
        self.clock.load(&mut self.world)?;
        self.world.step(STEP)?;
        self.clock.unload(&mut self.world)?;
        self.time += STEP;
        let turned = self.shaft.follow(&self.world)?;
        self.arm.follow(&self.world)?;
        let angle = self.clock.angle();
        let mark = |slot: &mut Option<f64>, now: bool, time: f64| {
            if now && slot.is_none() {
                *slot = Some(time);
            }
        };
        mark(&mut self.times.freed, angle < 0.0, self.time);
        let landed = self.clock.sunk(&self.world) > ROOM - 1.0e-4;
        mark(&mut self.times.landed, landed, self.time);
        mark(
            &mut self.times.unhooked,
            self.chain.running(&self.world),
            self.time,
        );
        let next = [
            self.clock.off_the_cam(),
            self.clock.ticks() > 2.9,
            self.chain.pressed(&self.world),
        ];
        if next.get(self.shot) == Some(&true) {
            self.shot += 1;
        }
        // The electric switch closes after 20 mm at the ball.
        let closed = self.arm.angle * -HINGE.x > 0.02;
        if closed && self.case.latched && self.times.switched.is_none() {
            let shut = Some([-0.35, 0.02 / HINGE.x - 0.02]);
            self.world
                .scene
                .set_joint_limits(self.hinge, JointAxis::AngX, shut)?;
        }
        mark(&mut self.times.switched, closed, self.time);
        let parts = (&self.cam, &self.clock, &self.chain);
        let switch = (self.arm.body, closed);
        self.watch.follow(&self.world, self.time, parts, switch);
        if self.times.freed.is_none() {
            let body = self.shaft.body;
            let at = self.world.scene.body_pose(body)?.position;
            let torque = -gears::contact_twist(&self.world, body, at, Vec3::Z) / STEP;
            self.torque[0] = self.torque[0].max(torque);
            self.torque[1] += torque * turned;
        } else {
            self.swing = self.swing.max(-angle);
        }
        Ok(())
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        self.cam.draw(&self.world, canvas);
        self.clock.draw(&self.world, canvas);
        self.chain.draw(&self.world, canvas);
        let at = |b: BodyHandle| self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        let wheel = at(self.shaft.body);
        let axle = |z: f64| wheel.transform_point(Vec3::Z * z);
        canvas.cylinder(axle(-SHAFT), axle(0.12), 0.012, palette::IVORY);
        gears::band(canvas, wheel, [0.22, 0.24], [0.0, 0.1], palette::SKY);
        gears::spokes(
            canvas,
            wheel,
            8,
            [0.02, 0.23],
            [0.0, 0.006, 0.09],
            [palette::ROSE, palette::SKY],
        );
        let closed = self.times.switched.is_some();
        let color = if closed {
            palette::LIME
        } else {
            palette::BRICK
        };
        canvas.cuboid(at(self.arm.body), ARM, color);
        for z in [-0.05, 0.05] {
            let top = HINGE + Vec3::Z * z;
            canvas.cylinder(top.with_y(0.0), top, 0.008, palette::STEEL);
        }
        canvas.cylinder(
            HINGE - Vec3::Z * 0.05,
            HINGE + Vec3::Z * 0.05,
            0.01,
            palette::IVORY,
        );
    }
}

struct Bench(Rig);

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(Bench(Rig::new(Case::WHOLE)?)))
}

impl Scene for Bench {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / STEP).round() as usize {
            self.0.step()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.0.draw(canvas);
        canvas.camera = Some(SHOTS[self.0.shot]);
        canvas.text(format!("ticks   {:4.1}", self.0.clock.ticks()));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.0.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.0.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let t = self.0.times;
        let faults = self.0.watch.faults().len() as f64;
        let mut checks: Vec<Check> = [t.freed, t.landed, t.unhooked, t.switched]
            .iter()
            .zip([
                "pendulum freed",
                "weight on the hook",
                "chain runs",
                "switch closed",
            ])
            .map(|(time, name)| Check::at_most(name, time.unwrap_or(f64::INFINITY), 16.0, "s"))
            .collect();
        checks.push(Check::at_most("set off another way", faults, 0.0, ""));
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::touches::{Link, Touches};
    use crate::joints::gears::effort;
    use molla_solvers::coupling::add_wrench;

    #[test]
    #[ignore = "probe"]
    fn probe_run() {
        let mut rig = Rig::new(Case::WHOLE).unwrap();
        let start = std::time::Instant::now();
        for i in 0..4800 {
            rig.step().unwrap();
            if i % 75 == 74 {
                let y = |b| rig.world.scene.body_pose(b).unwrap().position.y;
                let hook = rig.world.scene.body_pose(rig.chain.hook).unwrap();
                println!(
                    "t {:5.2} shaft {:6.2} motor {:6.3} cam {:6.3} swing {:7.2} deg ticks {:5.2} sunk {:5.1} mm pull {:5.2} hook {:6.2} deg run {:6.1} mm ball {:6.3} arm {:6.2} deg wall {:.0?}",
                    rig.time,
                    rig.shaft.angle,
                    effort(&rig.world, rig.motor).unwrap(),
                    rig.world
                        .scene
                        .body_pose(rig.cam.wheel)
                        .unwrap()
                        .rotation
                        .z
                        .asin()
                        * -2.0,
                    rig.clock.angle().to_degrees(),
                    rig.clock.ticks(),
                    1000.0 * rig.clock.sunk(&rig.world),
                    rig.clock.pull,
                    hook.rotation.z.asin().to_degrees() * -2.0,
                    1000.0 * rig.chain.run(&rig.world),
                    y(rig.chain.ball),
                    rig.arm.angle.to_degrees(),
                    start.elapsed(),
                );
            }
        }
        println!(
            "{:?} torque {:?} swing {:.2}",
            rig.times,
            rig.torque,
            rig.swing.to_degrees()
        );
    }

    #[test]
    #[ignore = "probe"]
    fn probe_shaft() {
        let mut rig = Rig::new(Case::WHOLE).unwrap();
        let (mut work, mut turned, mut peak) = (0.0, 0.0, [0.0; 2]);
        while rig.times.freed.is_none() && rig.time < 6.0 {
            rig.step().unwrap();
            if rig.torque[0] > peak[0] {
                peak = [rig.torque[0], rig.shaft.angle];
            }
            if rig.shaft.angle - turned > 0.25 {
                let mean = (rig.torque[1] - work) / (rig.shaft.angle - turned);
                (work, turned) = (rig.torque[1], rig.shaft.angle);
                println!(
                    "t {:5.2} shaft {turned:5.2} mean torque {mean:7.4} work {work:6.4} swing {:6.2} deg",
                    rig.time,
                    rig.clock.angle().to_degrees()
                );
            }
        }
        println!("largest {:.3} N m at {:.2} rad", peak[0], peak[1]);
        for effort in [0.02, 0.03, 0.04, 0.06, 0.08, 0.12] {
            let mut rig = Rig::new(Case {
                effort,
                ..Case::WHOLE
            })
            .unwrap();
            while rig.times.freed.is_none() && rig.time < 8.0 {
                rig.step().unwrap();
            }
            println!(
                "effort {effort}: freed {:?} shaft {:.2} rad",
                rig.times.freed, rig.shaft.angle
            );
        }
    }

    fn rubbing(worm: f64, bevels: f64) -> Case {
        let rub = Rub {
            worm,
            bevels,
            ..Rub::USUAL
        };
        Case { rub, ..Case::WHOLE }
    }

    /// Lets a constant torque drive the shaft until the pendulum is free, or the shaft rests.
    fn push(case: Case, effort: f64) -> Rig {
        let mut rig = Rig::new(Case { effort, ..case }).unwrap();
        let (mut mark, mut since) = (0.0, 0.0);
        while rig.times.freed.is_none() && rig.time < 12.0 {
            rig.step().unwrap();
            if rig.shaft.angle > mark + 0.01 {
                (mark, since) = (rig.shaft.angle, rig.time);
            } else if rig.time > since + 1.0 {
                break;
            }
        }
        rig
    }

    #[test]
    #[ignore = "probe"]
    fn probe_worm_friction() {
        for (worm, bevels, wheel, efforts) in [
            (0.05, 0.0, 1.0, [0.02, 0.03, 0.04]),
            (0.1, 0.0, 1.0, [0.03, 0.04, 0.05]),
            (0.15, 0.0, 1.0, [0.045, 0.05, 0.055]),
            (0.2, 0.0, 1.0, [0.05, 0.06, 0.07]),
            (0.34, 0.0, 1.0, [0.08, 0.1, 0.12]),
            (0.15, 0.1, 1.0, [0.05, 0.055, 0.06]),
            (0.15, 0.2, 1.0, [0.05, 0.055, 0.06]),
            (0.15, 0.0, 0.1, [0.05, 0.07, 0.09]),
            (0.34, 0.0, 0.1, [0.1, 0.13, 0.16]),
        ] {
            for effort in efforts {
                let case = Case {
                    wheel,
                    ..rubbing(worm, bevels)
                };
                let rig = push(case, effort);
                println!(
                    "worm {worm} bevels {bevels} wheel {wheel} effort {effort}: freed {:?} shaft {:.2} rad",
                    rig.times.freed, rig.shaft.angle
                );
                if rig.times.freed.is_some() {
                    break;
                }
            }
        }
        for worm in [0.05, 0.1] {
            let case = Case {
                speed: None,
                ..rubbing(worm, 0.0)
            };
            let rig = run(case, 3.0);
            println!(
                "worm {worm} left alone: shaft {:.4} rad pendulum {:.2} deg",
                rig.shaft.angle,
                rig.clock.angle().to_degrees()
            );
        }
    }

    fn tell(rig: &Rig) {
        for (time, what, on, [cam, hook, chain, ball, arm]) in &rig.watch.story {
            println!(
                "  {time:7.4} {what} {on}: cam {cam:.4} rad hook {hook:.3} rad chain {:.1} mm ball {ball:.4} m arm {arm:.4} m",
                1000.0 * chain
            );
        }
        println!("  ball before the switch {:?}", rig.watch.impact);
        for (name, push) in ["ball down", "ball up", "links down", "links up"]
            .iter()
            .zip(rig.watch.pushes)
        {
            println!("  largest push, {name}: {push:.3?}");
        }
        println!(
            "  lowest ball {:.4?} m, overhang {:.2?}, block has run {:.0} mm, notes {:?}",
            rig.watch.lowest,
            rig.watch.overhang,
            1000.0 * rig.chain.run(&rig.world),
            rig.watch.notes
        );
    }

    /// Undriven, hook, arm and every piece of the chain stay within the millimetre that the recorder
    /// allows for settling, a point 0.1 m from its middle included.
    #[test]
    fn the_chain_lies_still_from_the_start() {
        for k in [0.8, 1.0, 1.25] {
            let table = k * table_chain::FRICTION;
            let mut rig = Rig::new(Case {
                speed: None,
                table,
                ..Case::WHOLE
            })
            .unwrap();
            let mut parts = rig.chain.bodies();
            parts.push(rig.arm.body);
            let start: Vec<Transform> = parts
                .iter()
                .map(|&part| rig.world.scene.body_pose(part).unwrap())
                .collect();
            let mut most: f64 = 0.0;
            while rig.time < 1.0 {
                rig.step().unwrap();
                for (&part, from) in parts.iter().zip(&start) {
                    let pose = rig.world.scene.body_pose(part).unwrap();
                    let turn = (pose.rotation * from.rotation.conjugate()).normalize();
                    let angle = 2.0 * turn.w.abs().min(1.0).acos();
                    most = most.max(pose.position.distance(from.position) + 0.1 * angle);
                }
            }
            println!("friction x {k}: farthest {:.3} mm", 1e3 * most);
            assert!(most < 1.0e-3, "friction x {k}: {most}");
        }
    }

    /// The machine seen by the recorder that all stages share.
    #[test]
    #[ignore = "long: one whole run"]
    fn the_recorder_sees_each_part_set_off_the_next() {
        let mut rig = Rig::new(Case::WHOLE).unwrap();
        let mut seen = Touches::default();
        let names = [
            (rig.shaft.body, "water wheel"),
            (rig.cam.worm, "worm"),
            (rig.cam.wheel, "cam"),
            (rig.clock.anchor, "pendulum"),
            (rig.clock.wheel.body, "escape wheel"),
            (rig.clock.weight.unwrap(), "clock weight"),
            (rig.chain.hook, "hook"),
            (rig.chain.block, "chain"),
            (rig.chain.ball, "chain ball"),
            (rig.arm.body, "switch"),
        ];
        for (body, name) in names {
            seen.name(body, name);
        }
        for &link in &rig.chain.links {
            seen.name(link, "chain");
        }
        while rig.time < 9.6 {
            rig.step().unwrap();
            let edge = rig.cam.turned(&rig.world) > 0.9 * worm_cam::TURN;
            seen.state("cam at its edge", edge, rig.time);
            seen.watch(&rig.world, rig.time).unwrap();
        }
        let list = [
            Link::after("water wheel", "worm"),
            Link::turns("cam at its edge", true),
            Link::after("cam at its edge", "pendulum"),
            Link::after("pendulum", "clock weight"),
            Link::hits("clock weight", "hook"),
            Link::after("hook", "chain"),
            Link::after("chain", "chain ball"),
            Link::hits("chain ball", "switch"),
        ];
        let faults = seen.faults(&list);
        println!("ties {:?}\n{}", seen.ties(&list), seen.story());
        assert!(faults.is_empty(), "{faults:#?}");
    }

    /// What comes past the tail and the catch of the real switch, which stand behind its hinge.
    #[test]
    #[ignore = "probe"]
    fn probe_passes_the_tail() {
        let low = Vec3::new(0.05, 0.44, 0.0);
        let high = Vec3::new(0.19, 0.53, 0.0);
        for latched in [true, false] {
            let mut rig = Rig::new(Case {
                switch: 1.53,
                latched,
                ..Case::WHOLE
            })
            .unwrap();
            let mut parts = vec![
                ("ball".to_owned(), rig.chain.ball, 0.03, 0.0),
                ("block".to_owned(), rig.chain.block, 0.037, 0.0),
            ];
            for (i, &link) in rig.chain.links.iter().enumerate() {
                parts.push((format!("link {}", i + 1), link, 0.01, 0.02));
            }
            let mut seen = vec![None; parts.len()];
            while rig.time < 10.0 {
                rig.step().unwrap();
                for ((_, body, radius, half), slot) in parts.iter().zip(&mut seen) {
                    let pose = rig.world.scene.body_pose(*body).unwrap();
                    let speed = rig.world.scene.body_velocity(*body).unwrap().linear;
                    for end in [-1.0, 0.0, 1.0] {
                        let at = pose.transform_point(Vec3::Y * (end * half));
                        let near = at.clamp(low, high.with_z(1.0));
                        let inside = at.distance(near) < *radius;
                        let faster = slot
                            .is_none_or(|(_, _, v): (f64, Vec3, Vec3)| speed.length() > v.length());
                        if inside && faster {
                            *slot = Some((rig.time, at, speed));
                        }
                    }
                }
            }
            println!("stand-in locks {latched}");
            for ((name, ..), slot) in parts.iter().zip(seen) {
                if let Some((time, at, speed)) = slot {
                    println!("  {name}: {time:.3} s at {at:.3?} with {speed:.2?} m/s");
                }
            }
        }
    }

    #[test]
    #[ignore = "probe"]
    fn probe_story() {
        let usual = Case {
            switch: 1.53,
            ..Case::WHOLE
        };
        for (latched, k) in [(false, 1.0), (true, 1.0), (true, 0.8), (true, 1.25)] {
            let table = k * usual.table;
            let case = Case {
                latched,
                table,
                ..usual
            };
            let rig = run(case, 14.0);
            println!(
                "latched {latched}, friction x {k}: {:?}",
                rig.watch.faults()
            );
            tell(&rig);
        }
    }

    #[test]
    #[ignore = "probe"]
    fn probe_values() {
        let usual = Case::WHOLE;
        for k in [0.8, 1.25] {
            let rub = Rub {
                cam: k * worm_cam::RUB,
                ..Rub::USUAL
            };
            let (table, weight) = (k * usual.table, k * usual.weight);
            for (name, case) in [
                ("arm on cam", Case { rub, ..usual }),
                ("hook", Case { keeper: k, ..usual }),
                ("table", Case { table, ..usual }),
                ("weight", Case { weight, ..usual }),
            ] {
                let rig = run(case, 14.0);
                println!(
                    "{name} x {k}: {:?} ticks {:.1} swing {:.2} deg faults {:?} at {:.2?}",
                    rig.times,
                    rig.clock.ticks(),
                    rig.swing.to_degrees(),
                    rig.watch.faults(),
                    rig.watch.ticks
                );
                tell(&rig);
            }
        }
    }

    /// Each stage with its trigger a little off, one way and the other.
    #[test]
    #[ignore = "long: six whole runs"]
    fn a_trigger_a_little_off_still_works() {
        let usual = Case {
            latched: true,
            switch: 1.53,
            ..Case::WHOLE
        };
        let mut wrong = Vec::new();
        for side in [1.0, -1.0] {
            let aside = Vec3::new(side, side, 0.0) * 1.0e-3;
            let speed = Some((1.0 + 0.1 * side) * SPEED);
            let clock = [aside, Vec3::ZERO];
            let table = [Vec3::ZERO, aside];
            for (name, case) in [
                ("15, speed", Case { speed, ..usual }),
                (
                    "16, clock",
                    Case {
                        off: clock,
                        effort: 0.11,
                        ..usual
                    },
                ),
                (
                    "17, table",
                    Case {
                        off: table,
                        ..usual
                    },
                ),
            ] {
                let rig = run(case, 16.0);
                let faults = rig.watch.faults();
                println!(
                    "stage {name} {side:+}: {:?} ticks at {:.2?} swing {:.2} deg {faults:?}",
                    rig.times,
                    rig.watch.ticks,
                    rig.swing.to_degrees()
                );
                tell(&rig);
                if !faults.is_empty() {
                    wrong.push(name);
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    fn run(case: Case, seconds: f64) -> Rig {
        let mut rig = Rig::new(case).unwrap();
        for _ in 0..(seconds / STEP) as usize {
            rig.step().unwrap();
            if rig.times.switched.is_some_and(|t| rig.time > t + 2.5) {
                break;
            }
        }
        rig
    }

    /// The arm holds against one and a half times the 1.02 N at which the first switch gave way,
    /// and locks once it is shut. It stands in for the switch with a catch: that the chain leaves
    /// that one shut is for the joined run to show.
    #[test]
    fn each_stage_sets_off_the_next() {
        let rig = run(
            Case {
                switch: 1.53,
                latched: true,
                ..Case::WHOLE
            },
            14.0,
        );
        let t = rig.times;
        let order = [t.freed, t.landed, t.unhooked, t.switched].map(|t| t.unwrap_or(f64::NAN));
        assert!(order.is_sorted(), "{t:?}");
        assert!(rig.swing >= 1.5 * clockwork::least_swing(), "{}", rig.swing);
        let faults = rig.watch.faults();
        assert!(faults.is_empty(), "{faults:?} at {:?}", rig.watch.ticks);
    }

    /// The arm drops, the machine is put back to before, and the arm drops again, with the clock
    /// in its place and a little above it.
    #[test]
    fn an_arm_that_drops_twice_is_noticed() {
        for up in [0.0, 1.0e-3] {
            let case = Case {
                off: [Vec3::new(up, up, 0.0), Vec3::ZERO],
                ..Case::WHOLE
            };
            let mut rig = Rig::new(case).unwrap();
            let run_to = |rig: &mut Rig, time: f64| {
                while rig.time < time {
                    rig.step().unwrap();
                }
            };
            run_to(&mut rig, 1.8);
            let bodies = rig.world.save().unwrap();
            let clock = rig.clock.save().unwrap();
            run_to(&mut rig, 2.7);
            let arm = |rig: &Rig| {
                let faults = rig.watch.faults();
                faults.into_iter().find(|f| f.starts_with("arm"))
            };
            assert_eq!(arm(&rig), None, "{up}");
            rig.world.restore(&bodies).unwrap();
            rig.clock.restore(&clock).unwrap();
            run_to(&mut rig, 3.6);
            let told = arm(&rig);
            assert_eq!(told.as_deref(), Some("arm left the cam 2 times"), "{up}");
        }
    }

    #[test]
    fn a_clock_set_too_high_is_noticed() {
        let case = Case {
            off: [Vec3::Y * 3.0e-3, Vec3::ZERO],
            ..Case::WHOLE
        };
        let mut rig = Rig::new(case).unwrap();
        while rig.time < 0.6 {
            rig.step().unwrap();
        }
        let faults = rig.watch.faults().join(", ");
        assert!(
            faults.contains("did not lie still in its place"),
            "{faults}"
        );
    }

    #[test]
    fn a_hook_opened_by_hand_is_noticed() {
        let case = Case {
            speed: None,
            weight: 0.0,
            ..Case::WHOLE
        };
        let mut rig = Rig::new(case).unwrap();
        let hook = rig.chain.hook;
        add_wrench(&mut rig.world, hook, Vec3::ZERO, Vec3::NEG_Z).unwrap();
        while rig.times.unhooked.is_none() && rig.time < 2.0 {
            rig.step().unwrap();
        }
        assert!(rig.times.unhooked.is_some());
        let faults = rig.watch.faults().join(", ");
        assert!(faults.contains("without the weight"), "{faults}");
    }

    /// Pose and speed of every moving part.
    fn state(rig: &Rig) -> Vec<(Transform, [Vec3; 2])> {
        let (cam, clock, chain) = (&rig.cam, &rig.clock, &rig.chain);
        let parts = [rig.shaft.body, cam.worm, cam.wheel, clock.anchor]
            .into_iter()
            .chain([clock.wheel.body, chain.hook, chain.block, chain.ball])
            .chain(clock.weight)
            .chain(chain.links.iter().copied());
        let scene = &rig.world.scene;
        parts
            .map(|b| {
                let speed = scene.body_velocity(b).unwrap();
                (scene.body_pose(b).unwrap(), [speed.linear, speed.angular])
            })
            .collect()
    }

    #[test]
    fn a_restored_clock_goes_on_as_if_it_had_not_stopped() {
        let mut rig = Rig::new(Case::WHOLE).unwrap();
        while rig.time < 5.2 {
            rig.step().unwrap();
        }
        let bodies = rig.world.save().unwrap();
        let clock = rig.clock.save().unwrap();
        let mut other = Rig::new(Case::WHOLE).unwrap();
        other.world.restore(&bodies).unwrap();
        other.clock.restore(&clock).unwrap();
        other.time = rig.time;
        assert!((3.0..5.0).contains(&other.clock.ticks()));
        for step in 0..300 {
            rig.step().unwrap();
            other.step().unwrap();
            assert_eq!(state(&rig), state(&other), "step {step}");
            assert_eq!(rig.clock.ticks(), other.clock.ticks(), "step {step}");
        }
        assert!(rig.chain.pressed(&rig.world));
    }

    #[test]
    fn cam_and_pendulum_stay_put_while_nothing_drives_the_shaft() {
        let rig = run(
            Case {
                speed: None,
                ..Case::WHOLE
            },
            3.0,
        );
        assert!(rig.clock.angle() > 0.95 * crate::joints::pendulum_clock::START);
        assert!(rig.clock.ticks().abs() < 0.1, "{}", rig.clock.ticks());
        let pose = rig.world.scene.body_pose(rig.cam.wheel).unwrap();
        let cam = 2.0 * pose.rotation.z.abs().asin();
        assert!(cam < 0.1 * worm_cam::TURN, "{cam}");
    }

    #[test]
    fn the_chain_stays_on_the_table_without_the_clocks_weight() {
        let rig = run(
            Case {
                weight: 0.0,
                ..Case::WHOLE
            },
            9.0,
        );
        assert!(rig.times.freed.is_some());
        assert!(
            rig.chain.run(&rig.world) < 1.0e-3,
            "{}",
            rig.chain.run(&rig.world)
        );
    }

    /// Whether a loose weight of `mass` on the pad lets a chain with this friction run.
    fn opens(mass: f64, friction: f64) -> bool {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = SOLVER_STEPS;
        let chain = table_chain::add_rubbing(
            &mut world,
            Transform::from_translation(EDGE),
            BACK,
            friction,
            1.0,
        )
        .unwrap();
        let half = clockwork::HALF_WEIGHT;
        let at = EDGE + table_chain::pad(BACK) + Vec3::Y * half.y;
        let inertia = rigid::box_inertia(mass, half);
        let pose = Transform::from_translation(at);
        let weight = rigid::body(&mut world, pose, mass, inertia).unwrap();
        rigid::joint(
            &mut world,
            None,
            weight,
            JointType::Prismatic,
            at,
            Vec3::NEG_Y,
        )
        .unwrap();
        let shape = ColliderGeometry::Cuboid { half_extents: half };
        rigid::collider(&mut world, weight, shape, 0.1, 0.0).unwrap();
        for _ in 0..600 {
            world.step(STEP).unwrap();
        }
        chain.run(&world) > 0.1
    }

    #[test]
    fn the_chain_runs_with_half_as_much_friction_again() {
        assert!(opens(clockwork::WEIGHT, 1.5 * table_chain::FRICTION));
    }

    #[test]
    fn two_thirds_of_the_weight_still_lift_the_hook() {
        assert!(opens(clockwork::WEIGHT / 1.5, table_chain::FRICTION));
        assert!(!opens(0.1 * clockwork::WEIGHT, table_chain::FRICTION));
    }

    #[test]
    #[ignore = "probe"]
    fn probe_hook() {
        for friction in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2] {
            println!(
                "friction {friction}: runs {}",
                opens(clockwork::WEIGHT, friction)
            );
        }
        for share in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7] {
            println!(
                "weight {share}: opens {}",
                opens(share * clockwork::WEIGHT, table_chain::FRICTION)
            );
        }
    }
}
