use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "four_bar",
    about: "A motor turns the short crank round and round, and the linkage rocks the long arm back and forth.",
    look_for: "the crank turns full circles while the rocker swings back and forth; the closing pin never opens.",
    view: View::Orbit {
        start: camera([-0.36, 0.95, 0.0], 3.9, 0.22, 0.12),
        rate: 0.025,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const GROUND_A: Vec3 = Vec3::new(-0.5, 1.2, 0.0);
const GROUND_D: Vec3 = Vec3::new(0.5, 1.2, 0.0);
const CRANK: f64 = 0.3;
const COUPLER: f64 = 0.9;
const ROCKER: f64 = 0.7;
const SPEED: f64 = TAU / 3.0;
const SUBSTEPS: usize = 8;

struct FourBar {
    world: RigidWorld,
    links: [BodyHandle; 3],
    closure: JointHandle,
    /// First step of the same linkage closed by a rigid revolute loop joint.
    hinge_closure: std::result::Result<(), String>,
    time: f64,
    max_gap: f64,
    crank_turned: f64,
    last_crank: f64,
    rocker_range: [f64; 2],
}

/// Upper intersection of the circles |p - a| = ra and |p - b| = rb in the XY plane.
fn circle_intersection(a: Vec3, ra: f64, b: Vec3, rb: f64) -> Vec3 {
    let d = (b - a).length();
    let along = (ra * ra - rb * rb + d * d) / (2.0 * d);
    let height = (ra * ra - along * along).max(0.0).sqrt();
    let u = (b - a) / d;
    let n = Vec3::new(-u.y, u.x, 0.0);
    a + u * along + n * height
}

fn bar(world: &mut RigidWorld, from: Vec3, to: Vec3, mass: f64) -> Result<BodyHandle> {
    let length = (to - from).length();
    let rotation = Quat::from_rotation_arc(Vec3::X, (to - from) / length);
    rigid::body(
        world,
        Transform::new((from + to) * 0.5, rotation),
        mass,
        rigid::box_inertia(mass, Vec3::new(length * 0.5, 0.03, 0.02)),
    )
}

/// The driven linkage with its loop closed at C by a rigid loop joint of `closure` kind.
fn linkage(closure: JointType) -> Result<(RigidWorld, [BodyHandle; 3], JointHandle)> {
    let mut world = RigidWorld::new()?;
    let b = GROUND_A + Vec3::Y * CRANK;
    let c = circle_intersection(b, COUPLER, GROUND_D, ROCKER);
    let crank = bar(&mut world, GROUND_A, b, 0.6)?;
    let coupler = bar(&mut world, b, c, 1.2)?;
    let rocker = bar(&mut world, GROUND_D, c, 1.0)?;
    let drive = rigid::joint(
        &mut world,
        None,
        crank,
        JointType::Revolute,
        GROUND_A,
        Vec3::Z,
    )?;
    rigid::joint(
        &mut world,
        Some(crank),
        coupler,
        JointType::Revolute,
        b,
        Vec3::Z,
    )?;
    rigid::joint(
        &mut world,
        None,
        rocker,
        JointType::Revolute,
        GROUND_D,
        Vec3::Z,
    )?;
    let closing = rigid::joint_desc(&world, Some(coupler), rocker, closure, c, Vec3::Z)?;
    let closure = world.scene.insert_rigid_loop_joint(closing)?;
    world.scene.set_joint_motor(
        drive,
        JointAxis::AngX,
        JointMotor {
            mode: JointTargetMode::Velocity,
            target_velocity: SPEED,
            damping: 20.0,
            max_force: 40.0,
            ..Default::default()
        },
    )?;
    Ok((world, [crank, coupler, rocker], closure))
}

fn build() -> Result<Box<dyn Scene>> {
    let (world, links, closure) = linkage(JointType::Ball)?;
    let (mut hinged, _, _) = linkage(JointType::Revolute)?;
    let hinge_closure = hinged.step(1.0 / 240.0).map_err(|e| e.to_string());
    let mut scene = FourBar {
        world,
        links,
        closure,
        hinge_closure,
        time: 0.0,
        max_gap: 0.0,
        crank_turned: 0.0,
        last_crank: 0.0,
        rocker_range: [f64::INFINITY, f64::NEG_INFINITY],
    };
    scene.last_crank = scene.crank_angle();
    Ok(Box::new(scene))
}

impl FourBar {
    fn pose(&self, i: usize) -> Transform {
        self.world
            .scene
            .body_pose(self.links[i])
            .unwrap_or(Transform::IDENTITY)
    }

    fn crank_angle(&self) -> f64 {
        let d = self.pose(0).position - GROUND_A;
        d.y.atan2(d.x)
    }

    fn rocker_angle(&self) -> f64 {
        let d = self.pose(2).position - GROUND_D;
        d.y.atan2(d.x)
    }

    fn gap(&self) -> f64 {
        rigid::joint_anchors(&self.world, self.closure).map_or(f64::NAN, |(a, b)| (a - b).length())
    }
}

/// Rocker swing of a crank-rocker: angle at D between the two crank-coupler collinear poses.
fn analytic_swing() -> f64 {
    let ground = (GROUND_D - GROUND_A).length();
    let at_d = |diagonal: f64| {
        ((ground * ground + ROCKER * ROCKER - diagonal * diagonal) / (2.0 * ground * ROCKER)).acos()
    };
    (at_d(COUPLER + CRANK) - at_d(COUPLER - CRANK)).abs()
}

impl Scene for FourBar {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
            self.max_gap = self.max_gap.max(self.gap());
            let angle = self.crank_angle();
            let mut delta = angle - self.last_crank;
            delta -= TAU * (delta / TAU).round();
            self.crank_turned += delta;
            self.last_crank = angle;
            let rocker = self.rocker_angle();
            self.rocker_range = [
                self.rocker_range[0].min(rocker),
                self.rocker_range[1].max(rocker),
            ];
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, 0.05, -0.12)),
            Vec3::new(0.85, 0.05, 0.2),
            palette::SKY,
        );
        for ground in [GROUND_A, GROUND_D] {
            let base = ground.with_y(0.1) - Vec3::Z * 0.12;
            canvas.cylinder(base, ground - Vec3::Z * 0.12, 0.035, palette::CORAL);
            canvas.cylinder(
                ground - Vec3::Z * 0.12,
                ground + Vec3::Z * 0.05,
                0.03,
                palette::GRAPHITE,
            );
        }
        let colours = [palette::AMBER, palette::TEAL, palette::VIOLET];
        let lengths = [CRANK, COUPLER, ROCKER];
        let depths = [0.0, 0.045, -0.045];
        for i in 0..3 {
            let pose = self.pose(i);
            let offset = Vec3::Z * depths[i];
            canvas.cuboid(
                Transform::new(pose.position + offset, pose.rotation),
                Vec3::new(lengths[i] * 0.5, 0.028, 0.018),
                colours[i],
            );
        }
        let crank = self.pose(0);
        let b = crank.position + crank.rotation * Vec3::X * (CRANK * 0.5);
        let c = rigid::joint_anchors(&self.world, self.closure).map_or(b, |(a, _)| a);
        for pin in [GROUND_A, b, c, GROUND_D] {
            canvas.cylinder(
                pin - Vec3::Z * 0.07,
                pin + Vec3::Z * 0.07,
                0.022,
                palette::IVORY,
            );
        }
        canvas.text(format!("crank turns      {:6.2}", self.crank_turned / TAU));
        canvas.text(format!(
            "closing pin open {:6.4} mm at most",
            self.max_gap * 1e3
        ));
        canvas.text(format!(
            "rocker swing     {:6.2} deg   geometry {:.2} deg",
            (self.rocker_range[1] - self.rocker_range[0])
                .max(0.0)
                .to_degrees(),
            analytic_swing().to_degrees()
        ));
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
        let swing = (self.rocker_range[1] - self.rocker_range[0]).to_degrees();
        vec![
            Check::at_most("max loop-closure gap", self.max_gap * 1e3, 1.0, "mm"),
            Check::at_most(
                "crank turns error vs commanded",
                100.0 * (self.crank_turned / (SPEED * self.time) - 1.0).abs(),
                5.0,
                "%",
            ),
            Check::at_most(
                "rocker swing error vs geometry",
                (swing - analytic_swing().to_degrees()).abs(),
                1.0,
                "deg",
            ),
            Check::at_most(
                "revolute loop closure step failures",
                f64::from(u8::from(self.hinge_closure.is_err())),
                0.0,
                "",
            ),
        ]
    }
}
