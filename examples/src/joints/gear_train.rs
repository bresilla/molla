use super::gears::{DENSITY, Spur, band, prism, teeth};
use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "gear_train",
    about: "A motor drives a wheel and a planetary stage, 20 to 1, through tooth contact alone.",
    look_for: "teeth meshing without skipping, planets rolling between sun and ring, and shaft power arriving at the slow arm.",
    view: View::Orbit {
        start: camera([-0.12, 0.98, 0.0], 2.8, -0.42, 0.14),
        rate: 0.045,
    },
    seconds: 14.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const MODULE: f64 = 0.025;
const PINION: usize = 12;
const WHEEL: usize = 60;
const TAKEOFF: usize = 24;
const SUN: usize = 12;
const PLANET: usize = 12;
const RING: usize = 36;
const PLANETS: usize = 3;
/// Half width of every gear along its shaft, and the planes of the two gear layers.
const FACE: f64 = 0.03;
const BACK: f64 = -0.09;
const FRONT: f64 = 0.04;
const CUT: Spur = Spur {
    module: MODULE,
    pressure: 25.0 * PI / 180.0,
    slack: 0.02 * MODULE,
    face: FACE,
    steps: [7, 3],
};
const CENTRE: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const PINION_ANGLE: f64 = PI;
const TAKEOFF_ANGLE: f64 = 0.6;
const SPEED: f64 = 1.1 * TAU;
const RAMP: f64 = 1.5;
const LOAD: f64 = 40.0;
const SUBSTEPS: usize = 48;

/// One toothed rim of a body, for drawing.
struct Rim {
    body: Option<BodyHandle>,
    origin: Vec3,
    parts: Vec<Vec<Vec3>>,
    color: Color32,
}

struct GearTrain {
    world: RigidWorld,
    rims: Vec<Rim>,
    pinion: BodyHandle,
    wheel: BodyHandle,
    takeoff: BodyHandle,
    planets: Vec<BodyHandle>,
    carrier: BodyHandle,
    motor: JointHandle,
    arm: JointHandle,
    time: f64,
    turned: [f64; 4],
    work_in: f64,
    work_out: f64,
    power: [f64; 2],
    slip: f64,
}

fn at_angle(radius: f64, angle: f64) -> Vec3 {
    CENTRE + Vec3::new(angle.cos(), angle.sin(), 0.0) * radius
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let mut rims = Vec::new();
    let disc = |teeth: usize| {
        let r = CUT.pitch(teeth);
        let mass = DENSITY * PI * r * r * 2.0 * FACE;
        (mass, 0.5 * mass * r * r)
    };
    let mut gear = |world: &mut RigidWorld,
                    at: Vec3,
                    rims_of: &[(usize, f64, f64, u32, Color32)],
                    parent: Option<BodyHandle>|
     -> Result<(BodyHandle, JointHandle)> {
        let (mut mass, mut inertia) = (0.0, 0.0);
        for &(n, ..) in rims_of {
            mass += disc(n).0;
            inertia += disc(n).1;
        }
        let body = rigid::body(
            world,
            Transform::from_translation(at),
            mass,
            Vec3::new(0.6 * inertia, 0.6 * inertia, inertia),
        )?;
        for &(n, phase, z, group, color) in rims_of {
            let parts = CUT.prisms(n, phase, z, false);
            teeth(world, body, &parts, group)?;
            rims.push(Rim {
                body: Some(body),
                origin: Vec3::ZERO,
                parts,
                color,
            });
        }
        let joint = rigid::joint(world, parent, body, JointType::Revolute, at, Vec3::Z)?;
        Ok((body, joint))
    };
    let gap = |n: usize, towards: f64| towards + PI + PI / n as f64;
    let (wheel, _) = gear(
        &mut world,
        CENTRE,
        &[
            (WHEEL, 0.0, BACK, 1, palette::AMBER),
            (SUN, 0.0, FRONT, 2, palette::CORAL),
        ],
        None,
    )?;
    let tooth = TAU / WHEEL as f64;
    let snap = |angle: f64| (angle / tooth).round() * tooth;
    let (left, right) = (snap(PINION_ANGLE), snap(TAKEOFF_ANGLE));
    let (pinion, motor) = gear(
        &mut world,
        at_angle(CUT.pitch(WHEEL + PINION), left),
        &[(PINION, gap(PINION, left), BACK, 1, palette::TEAL)],
        None,
    )?;
    let (takeoff, _) = gear(
        &mut world,
        at_angle(CUT.pitch(WHEEL + TAKEOFF), right),
        &[(TAKEOFF, gap(TAKEOFF, right), BACK, 1, palette::VIOLET)],
        None,
    )?;
    let carrier = rigid::body(
        &mut world,
        Transform::from_translation(CENTRE),
        3.0,
        Vec3::new(0.08, 0.08, 0.15),
    )?;
    let arm = rigid::joint(
        &mut world,
        None,
        carrier,
        JointType::Revolute,
        CENTRE,
        Vec3::Z,
    )?;
    let mut planets = Vec::new();
    for k in 0..PLANETS {
        let angle = TAU * k as f64 / PLANETS as f64;
        let (planet, _) = gear(
            &mut world,
            at_angle(CUT.pitch(SUN + PLANET), angle),
            &[(PLANET, gap(PLANET, angle), FRONT, 2, palette::LIME)],
            Some(carrier),
        )?;
        planets.push(planet);
    }
    let ring = rigid::fixed(&mut world, Transform::from_translation(CENTRE))?;
    let parts = CUT.prisms(RING, 0.0, FRONT, true);
    teeth(&mut world, ring, &parts, 2)?;
    rims.push(Rim {
        body: None,
        origin: CENTRE,
        parts,
        color: palette::SKY,
    });
    Ok(Box::new(GearTrain {
        world,
        rims,
        pinion,
        wheel,
        takeoff,
        planets,
        carrier,
        motor,
        arm,
        time: 0.0,
        turned: [0.0; 4],
        work_in: 0.0,
        work_out: 0.0,
        power: [0.0; 2],
        slip: 0.0,
    }))
}

impl GearTrain {
    fn rate(&self, b: BodyHandle) -> f64 {
        self.world
            .scene
            .body_velocity(b)
            .map_or(f64::NAN, |v| v.angular.z)
    }

    fn effort(&self) -> Result<f64> {
        let joint = self.world.scene.joint_index(self.motor).ok_or("motor")?;
        let dof = self.world.scene.model().joint_dof_offset.host()?[joint.index()] as usize;
        Ok(self
            .world
            .solver
            .joint_efforts()
            .get(dof)
            .map_or(0.0, |e| e.drive))
    }

    fn kinetic(&self) -> f64 {
        let bodies = [self.pinion, self.wheel, self.takeoff, self.carrier];
        bodies
            .iter()
            .chain(&self.planets)
            .map(|&b| {
                let (Ok(m), Ok(v)) = (
                    self.world.scene.body_mass_properties(b),
                    self.world.scene.body_velocity(b),
                ) else {
                    return f64::NAN;
                };
                0.5 * m.mass * v.linear.length_squared()
                    + 0.5 * m.inertia.z_axis.z * v.angular.z * v.angular.z
            })
            .sum::<f64>()
    }

    /// Largest departure of any shaft from its tooth-count ratio, in teeth of the pinion.
    fn mesh_error(&self) -> f64 {
        let [pinion, wheel, takeoff, carrier] = self.turned;
        let ratio = |n: usize| PINION as f64 / n as f64;
        let planetary = SUN as f64 / (SUN + RING) as f64;
        let errors = [
            wheel * WHEEL as f64 + pinion * PINION as f64,
            takeoff * TAKEOFF as f64 - pinion * PINION as f64,
            (carrier / planetary + pinion * ratio(WHEEL)) * WHEEL as f64,
        ];
        errors.iter().map(|e| (e / TAU).abs()).fold(0.0, f64::max)
    }
}

impl Scene for GearTrain {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        let ramp = ((self.time + dt) / RAMP).min(1.0);
        self.world.scene.set_joint_motor(
            self.motor,
            JointAxis::AngX,
            JointMotor {
                mode: JointTargetMode::Velocity,
                target_velocity: -SPEED * ramp,
                damping: 20.0,
                max_force: 60.0,
                ..Default::default()
            },
        )?;
        self.world
            .scene
            .set_joint_feedforward(self.arm, JointAxis::AngX, -LOAD * ramp)?;
        let mut power = [0.0; 2];
        for _ in 0..SUBSTEPS {
            let shafts = [self.pinion, self.wheel, self.takeoff, self.carrier];
            let before = shafts.map(|b| self.rate(b));
            self.world.step(h)?;
            self.time += h;
            let after = shafts.map(|b| self.rate(b));
            for ((turned, a), b) in self.turned.iter_mut().zip(&before).zip(&after) {
                *turned += 0.5 * (a + b) * h;
            }
            let motor = self.effort()? * 0.5 * (before[0] + after[0]);
            let load = LOAD * ramp * 0.5 * (before[3] + after[3]);
            power[0] += motor / SUBSTEPS as f64;
            power[1] += load / SUBSTEPS as f64;
            self.work_in += motor * h;
            self.work_out += load * h;
        }
        self.power = power;
        self.slip = self.slip.max(self.mesh_error());
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let pose = |b: BodyHandle| self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        for rim in &self.rims {
            let at = rim
                .body
                .map_or(Transform::from_translation(rim.origin), &pose);
            for part in &rim.parts {
                prism(canvas, at, part, rim.color);
            }
        }
        let z = |v: f64| Vec3::Z * v;
        let disc = |canvas: &mut Canvas, b: BodyHandle, r: f64, layer: f64, color: Color32| {
            let p = pose(b).position;
            canvas.cylinder(p + z(layer - FACE), p + z(layer + FACE), r, color);
        };
        let root = |n: usize| CUT.pitch(n) - 1.2 * MODULE;
        // Wheel: rim, spokes and hub.
        let w = pose(self.wheel);
        band(canvas, w, [0.62, root(WHEEL)], [BACK, FACE], palette::AMBER);
        for i in 0..6 {
            let turn = Transform::new(
                w.position,
                w.rotation * Quat::from_rotation_z(TAU * i as f64 / 6.0),
            );
            canvas.cuboid(
                turn.compose(&Transform::from_translation(Vec3::new(0.34, 0.0, BACK))),
                Vec3::new(0.3, 0.035, FACE * 0.7),
                palette::mix(palette::AMBER, palette::GRAPHITE, 0.25),
            );
        }
        disc(canvas, self.wheel, 0.11, BACK, palette::GRAPHITE);
        disc(canvas, self.wheel, root(SUN), FRONT, palette::CORAL);
        disc(canvas, self.pinion, root(PINION), BACK, palette::TEAL);
        disc(canvas, self.takeoff, root(TAKEOFF), BACK, palette::VIOLET);
        let t = pose(self.takeoff);
        for i in 0..5 {
            let a = TAU * i as f64 / 5.0;
            let p = t.transform_point(Vec3::new(a.cos() * 0.15, a.sin() * 0.15, BACK));
            canvas.cylinder(
                p - z(FACE + 0.002),
                p + z(FACE + 0.002),
                0.045,
                palette::GRAPHITE,
            );
        }
        let shaft = pose(self.pinion).position;
        canvas.cylinder(
            shaft + z(BACK - 0.32),
            shaft + z(BACK - 0.06),
            0.13,
            palette::TEAL,
        );
        canvas.cylinder(shaft + z(BACK - 0.06), shaft + z(0.0), 0.03, palette::IVORY);
        let mark = pose(self.pinion).transform_point(Vec3::new(0.08, 0.0, BACK));
        canvas.cylinder(mark, mark + z(FACE + 0.004), 0.018, palette::IVORY);
        // Ring body, planets and the carrier arm.
        let ring = Transform::from_translation(CENTRE);
        let outer = CUT.pitch(RING) + 1.3 * MODULE;
        band(
            canvas,
            ring,
            [outer, outer + 0.05],
            [FRONT, FACE],
            palette::SKY,
        );
        let c = pose(self.carrier);
        let front = FRONT + FACE + 0.02;
        for &p in &self.planets {
            disc(canvas, p, root(PLANET), FRONT, palette::LIME);
            let at = pose(p).position;
            canvas.cylinder(at + z(FRONT), at + z(front + 0.02), 0.03, palette::IVORY);
            canvas.capsule(c.position + z(front), at + z(front), 0.02, palette::ROSE);
        }
        canvas.cylinder(
            c.position + z(front - 0.015),
            c.position + z(front + 0.03),
            0.055,
            palette::ROSE,
        );
        // Stand.
        for x in [-0.42, 0.42] {
            canvas.capsule(
                Vec3::new(x, 0.0, BACK - 0.12),
                CENTRE + z(BACK - 0.12),
                0.03,
                palette::GRAPHITE,
            );
        }
        canvas.capsule(
            shaft + z(BACK - 0.2),
            shaft.with_y(0.0).with_z(BACK - 0.2),
            0.03,
            palette::GRAPHITE,
        );
        canvas.capsule(
            t.position + z(BACK - 0.08),
            t.position.with_y(0.0) + z(BACK - 0.08),
            0.022,
            palette::GRAPHITE,
        );
        canvas.cylinder(
            t.position + z(BACK - 0.08),
            t.position + z(BACK + 0.05),
            0.025,
            palette::IVORY,
        );
        canvas.text(format!(
            "motor  {:7.2} rpm  {:6.1} W",
            self.rate(self.pinion).abs() * 60.0 / TAU,
            self.power[0]
        ));
        canvas.text(format!(
            "arm    {:7.2} rpm  {:6.1} W",
            self.rate(self.carrier).abs() * 60.0 / TAU,
            self.power[1]
        ));
        canvas.text(format!(
            "ratio  {:7.3}      teeth say {:6.3}",
            self.turned[0].abs() / self.turned[3].abs().max(1e-9),
            total_ratio()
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
        let ratio = (self.turned[0] / self.turned[3]).abs();
        let left = self.work_in - self.work_out - self.kinetic();
        vec![
            Check::at_least("motor turns", self.turned[0].abs() / TAU, 12.0, ""),
            Check::at_most(
                "speed ratio off the tooth counts",
                100.0 * (ratio / total_ratio() - 1.0).abs(),
                0.2,
                "%",
            ),
            Check::at_most("largest shaft lag in teeth", self.slip, 0.2, ""),
            Check::at_most(
                "energy unaccounted for over input",
                100.0 * left.abs() / self.work_in,
                2.0,
                "%",
            ),
        ]
    }
}

/// Motor turns per turn of the carrier with the ring held.
fn total_ratio() -> f64 {
    WHEEL as f64 / PINION as f64 * (1.0 + RING as f64 / SUN as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tooth_and_the_next_gap_share_the_pitch_circle() {
        for n in [PINION, TAKEOFF, RING, WHEEL] {
            let half = CUT.half_angle(n, CUT.pitch(n), 0.0);
            assert!((half - 0.5 * PI / n as f64).abs() < 1e-12);
            let ring = &CUT.slices(n, true)[0];
            assert!(ring[0].1 > 0.0 && ring[0].1 < ring[1].1);
        }
    }

    #[test]
    fn planets_fit_between_sun_and_ring() {
        assert_eq!(SUN + 2 * PLANET, RING);
        assert_eq!((SUN + RING) % PLANETS, 0);
        assert!((total_ratio() - 20.0).abs() < 1e-12);
    }
}
