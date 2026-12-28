//! Three stages of the great chain reaction on their own: worm and cam, clock, chain and hook. A
//! motor stands in for the water wheel, a braked arm for the electric switch.

use super::clockwork::{self, Clockwork};
use super::table_chain::{self, TableChain};
use super::worm_cam::{self, WormCam};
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
pub(super) const EDGE: Vec3 = Vec3::new(0.0, 0.95, 0.55);
/// How far the pad of the hook lies behind the table: under the weight.
pub(super) const BACK: f64 = EDGE.z - clockwork::WEIGHT_AT.z;
/// Room between the weight and the pad of the hook at the start (m).
const ROOM: f64 = 0.06;
/// The water wheel's shaft right of the cam, and its middle in front of the bevel gears.
const REACH: f64 = 0.908;
const SHAFT: f64 = 0.2;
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
    pub weighted: bool,
    /// Force at the ball that the switch resists with (N).
    pub switch: f64,
}

impl Case {
    pub const WHOLE: Self = Self {
        speed: Some(SPEED),
        effort: f64::INFINITY,
        weighted: true,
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
    pub shaft: Shaft,
    pub cam: WormCam,
    pub clock: Clockwork,
    pub chain: TableChain,
    pub arm: Shaft,
    pub times: Times,
    shot: usize,
    pub time: f64,
    /// Largest torque of the bevel gears on the shaft until the cam lets go (N m), and their work (J).
    pub torque: [f64; 2],
    /// Largest swing once the pendulum is free (rad).
    pub swing: f64,
}

/// Places of clock and cam that fit the table at `edge`.
pub(super) fn places(edge: Vec3) -> [Transform; 2] {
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
        let axis = cam_at.position + worm_cam::crossing(REACH) + Vec3::Z * SHAFT;
        let (mass, inertia) = gears::disc(0.24, 0.06);
        let wheel = rigid::body(&mut world, Transform::from_translation(axis), mass, inertia)?;
        let motor = rigid::joint(&mut world, None, wheel, JointType::Revolute, axis, Vec3::Z)?;
        let cam = worm_cam::add(&mut world, wheel, cam_at, REACH, 1.0)?;
        let clock = clockwork::add(&mut world, clock_at, case.weighted)?;
        let chain = table_chain::add(&mut world, Transform::from_translation(EDGE), BACK)?;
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
            cam,
            clock,
            chain,
            times: Times::default(),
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
        mark(
            &mut self.times.switched,
            self.arm.angle * -HINGE.x > 0.02,
            self.time,
        );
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
        canvas.cylinder(axle(-0.15), axle(0.12), 0.012, palette::IVORY);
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
        [t.freed, t.landed, t.unhooked, t.switched]
            .iter()
            .zip([
                "pendulum freed",
                "weight on the hook",
                "chain runs",
                "switch closed",
            ])
            .map(|(time, name)| Check::at_most(name, time.unwrap_or(f64::INFINITY), 16.0, "s"))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joints::gears::effort;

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

    fn run(case: Case, seconds: f64) -> Rig {
        let mut rig = Rig::new(case).unwrap();
        for _ in 0..(seconds / STEP) as usize {
            rig.step().unwrap();
            if rig.times.switched.is_some() {
                break;
            }
        }
        rig
    }

    /// The switch gives way at 1.02 N; here it holds against one and a half times that.
    #[test]
    fn each_stage_sets_off_the_next() {
        let rig = run(
            Case {
                switch: 1.53,
                ..Case::WHOLE
            },
            14.0,
        );
        let t = rig.times;
        let order = [t.freed, t.landed, t.unhooked, t.switched].map(|t| t.unwrap_or(f64::NAN));
        assert!(order.is_sorted(), "{t:?}");
        assert!(rig.swing >= 1.5 * clockwork::least_swing(), "{}", rig.swing);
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
                weighted: false,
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
