use crate::harness::prelude::*;
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "double_pendulum",
    about: "Chaotic double pendulum: two revolute links released at 120 and 150 degrees.",
    look_for: "wild flips of the lower link while the total energy (HUD) should stay put. Known FAIL: the energy drifts down about 2 % in 10 s because the CPU Featherstone step is semi-implicit Euler in joint coordinates (first order, not symplectic once the mass matrix depends on q); the fix is the Integrator::Rk4 option on branch feat/one-rigid-engine, and this scene switches to RK4 once that merges.",
    view: View::Orbit {
        start: camera([0.0, 1.95, 0.0], 5.4, 0.24, 0.12),
        rate: 0.02,
    },
    seconds: 10.0,
    budget: BUDGET,
    gpu: false,
    build,
};

const PIVOT: Vec3 = Vec3::new(0.0, 2.2, 0.0);
const LENGTHS: [f64; 2] = [0.85, 0.75];
const MASSES: [f64; 2] = [1.6, 1.0];
const RADII: [f64; 2] = [0.11, 0.09];
const ANGLES: [f64; 2] = [120.0 * PI / 180.0, 150.0 * PI / 180.0];
const SUBSTEPS: usize = 8;
const TRAIL: usize = 90;

struct DoublePendulum {
    world: RigidWorld,
    bobs: [BodyHandle; 2],
    energy0: f64,
    available: f64,
    drift: f64,
    trail: Vec<Vec3>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let elbow = PIVOT + Vec3::new(ANGLES[0].sin(), -ANGLES[0].cos(), 0.0) * LENGTHS[0];
    let tip = elbow + Vec3::new(ANGLES[1].sin(), -ANGLES[1].cos(), 0.0) * LENGTHS[1];
    let mut bobs = Vec::new();
    for (i, at) in [elbow, tip].into_iter().enumerate() {
        bobs.push(rigid::body(
            &mut world,
            Transform::from_translation(at),
            MASSES[i],
            rigid::ball_inertia(MASSES[i], RADII[i]),
        )?);
    }
    let bobs = [bobs[0], bobs[1]];
    rigid::joint(
        &mut world,
        None,
        bobs[0],
        JointType::Revolute,
        PIVOT,
        Vec3::Z,
    )?;
    rigid::joint(
        &mut world,
        Some(bobs[0]),
        bobs[1],
        JointType::Revolute,
        elbow,
        Vec3::Z,
    )?;
    let energy0 = rigid::energy(&world, &bobs)?;
    let rest = 9.81
        * (MASSES[0] * (PIVOT.y - LENGTHS[0]) + MASSES[1] * (PIVOT.y - LENGTHS[0] - LENGTHS[1]));
    Ok(Box::new(DoublePendulum {
        world,
        bobs,
        energy0,
        available: energy0 - rest,
        drift: 0.0,
        trail: Vec::new(),
    }))
}

impl DoublePendulum {
    fn position(&self, i: usize) -> Vec3 {
        self.world
            .scene
            .body_pose(self.bobs[i])
            .map_or(Vec3::NAN, |p| p.position)
    }
}

impl Scene for DoublePendulum {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
            let energy = rigid::energy(&self.world, &self.bobs)?;
            self.drift = self.drift.max((energy - self.energy0).abs());
        }
        self.trail.push(self.position(1));
        if self.trail.len() > TRAIL {
            self.trail.remove(0);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let base = Vec3::new(0.0, 0.0, -0.25);
        canvas.cuboid(
            Transform::from_translation(base + Vec3::Y * 0.04),
            Vec3::new(0.45, 0.04, 0.3),
            palette::GRAPHITE,
        );
        canvas.cylinder(base, PIVOT - Vec3::Z * 0.25, 0.04, palette::STEEL);
        canvas.cylinder(
            PIVOT - Vec3::Z * 0.25,
            PIVOT + Vec3::Z * 0.04,
            0.05,
            palette::GRAPHITE,
        );
        let (elbow, tip) = (self.position(0), self.position(1));
        canvas.polyline(
            &self.trail,
            0.008,
            palette::mix(palette::VIOLET, palette::GRAPHITE, 0.3),
        );
        canvas.cylinder(PIVOT, elbow, 0.018, palette::IVORY);
        canvas.cylinder(elbow, tip, 0.015, palette::IVORY);
        canvas.ball(elbow, RADII[0], palette::TEAL);
        canvas.ball(tip, RADII[1], palette::CORAL);
        let energy = rigid::energy(&self.world, &self.bobs).unwrap_or(f64::NAN);
        canvas.text(format!("energy     {energy:9.4} J"));
        canvas.text(format!("start      {:9.4} J", self.energy0));
        canvas.text(format!(
            "max drift  {:9.4} % of {:.2} J",
            100.0 * self.drift / self.available,
            self.available
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &self.bobs)?,
                scale: self.available,
            }),
            clearance: Some((self.position(0).y - RADII[0]).min(self.position(1).y - RADII[1])),
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![Check::at_most(
            "energy drift / available energy",
            100.0 * self.drift / self.available,
            0.5,
            "%",
        )]
    }
}
