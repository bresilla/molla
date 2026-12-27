use crate::harness::prelude::*;
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "pendulum",
    about: "A rigid pendulum released from 70 degrees keeps its height and its textbook period.",
    look_for: "a steady swing that keeps its height; the period matches the large-angle elliptic-integral period.",
    view: View::Orbit {
        start: camera([0.0, 1.3, 0.0], 3.4, 0.30, 0.14),
        rate: 0.025,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const PIVOT: Vec3 = Vec3::new(0.0, 2.0, 0.0);
const LENGTH: f64 = 1.2;
const RADIUS: f64 = 0.12;
const MASS: f64 = 2.0;
const THETA0: f64 = 70.0 * PI / 180.0;
const SUBSTEPS: usize = 8;

struct Pendulum {
    world: RigidWorld,
    bob: BodyHandle,
    time: f64,
    angle: f64,
    crossings: Vec<f64>,
    energy0: f64,
    drift: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let start = PIVOT + Vec3::new(THETA0.sin(), -THETA0.cos(), 0.0) * LENGTH;
    let bob = rigid::body(
        &mut world,
        Transform::from_translation(start),
        MASS,
        rigid::ball_inertia(MASS, RADIUS),
    )?;
    rigid::joint(&mut world, None, bob, JointType::Revolute, PIVOT, Vec3::Z)?;
    let energy0 = rigid::energy(&world, &[bob])?;
    Ok(Box::new(Pendulum {
        world,
        bob,
        time: 0.0,
        angle: THETA0,
        crossings: Vec::new(),
        energy0,
        drift: 0.0,
    }))
}

/// Complete elliptic integral of the first kind K(k) by the arithmetic-geometric mean.
pub fn elliptic_k(k: f64) -> f64 {
    let (mut a, mut b) = (1.0, (1.0 - k * k).sqrt());
    while (a - b).abs() > 1e-15 * a {
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    PI / (2.0 * a)
}

/// Large-angle period of a physical pendulum: 4 sqrt(L_eq / g) K(sin(theta0 / 2)).
fn analytic_period() -> f64 {
    let inertia_cm = 0.4 * MASS * RADIUS * RADIUS;
    let equivalent = (inertia_cm + MASS * LENGTH * LENGTH) / (MASS * LENGTH);
    4.0 * (equivalent / 9.81).sqrt() * elliptic_k((THETA0 / 2.0).sin())
}

impl Pendulum {
    fn bob_position(&self) -> Vec3 {
        self.world
            .scene
            .body_pose(self.bob)
            .map_or(Vec3::NAN, |p| p.position)
    }

    fn measured_period(&self) -> Option<f64> {
        let n = self.crossings.len();
        (n >= 2).then(|| (self.crossings[n - 1] - self.crossings[0]) / (n - 1) as f64)
    }
}

impl Scene for Pendulum {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            let d = self.bob_position() - PIVOT;
            let angle = d.x.atan2(-d.y);
            if self.angle < 0.0 && angle >= 0.0 {
                self.crossings
                    .push(self.time + h * (-self.angle) / (angle - self.angle));
            }
            self.angle = angle;
            self.time += h;
            let energy = rigid::energy(&self.world, &[self.bob])?;
            self.drift = self.drift.max((energy - self.energy0).abs());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let post = Vec3::new(0.0, 0.0, -0.42);
        canvas.cuboid(
            Transform::from_translation(post + Vec3::Y * 0.03),
            Vec3::new(0.35, 0.03, 0.25),
            palette::TEAL,
        );
        canvas.cylinder(
            post,
            post + Vec3::Y * (PIVOT.y + 0.12),
            0.045,
            palette::TEAL,
        );
        canvas.cylinder(
            post + Vec3::Y * PIVOT.y,
            PIVOT + Vec3::Z * 0.05,
            0.035,
            palette::TEAL,
        );
        canvas.cylinder(
            PIVOT - Vec3::Z * 0.06,
            PIVOT + Vec3::Z * 0.06,
            0.05,
            palette::GRAPHITE,
        );
        let bob = self.bob_position();
        canvas.cylinder(PIVOT, bob, 0.016, palette::IVORY);
        canvas.ball(bob, RADIUS, palette::AMBER);
        canvas.text(format!(
            "angle             {:7.2} deg",
            self.angle.to_degrees()
        ));
        canvas.text(format!("textbook period   {:7.4} s", analytic_period()));
        match self.measured_period() {
            Some(t) => canvas.text(format!("measured period   {t:7.4} s")),
            None => canvas.text("measured period   after two swings"),
        }
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        let energy = rigid::energy(&self.world, &[self.bob])?;
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: energy,
                scale: peak_kinetic(),
            }),
            clearance: Some(self.bob_position().y - RADIUS),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let analytic = analytic_period();
        let measured = self.measured_period().unwrap_or(f64::NAN);
        vec![
            Check::at_least(
                "full periods measured",
                (self.crossings.len().max(1) - 1) as f64,
                3.0,
                "",
            ),
            Check::at_most(
                "period error vs elliptic K",
                100.0 * ((measured - analytic) / analytic).abs(),
                1.0,
                "%",
            ),
            Check::at_most(
                "energy drift / peak kinetic",
                100.0 * self.drift / peak_kinetic(),
                0.5,
                "%",
            ),
        ]
    }
}

fn peak_kinetic() -> f64 {
    MASS * 9.81 * LENGTH * (1.0 - THETA0.cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elliptic_k_matches_reference_values() {
        assert!((elliptic_k(0.0) - PI / 2.0).abs() < 1e-14);
        assert!((elliptic_k(0.5) - 1.685_750_354_812_596).abs() < 1e-12);
        let k: f64 = 0.3;
        let (mut term, mut series) = (1.0, 1.0);
        for n in 1..60 {
            let ratio = (2 * n - 1) as f64 / (2 * n) as f64;
            term *= ratio * ratio * k * k;
            series += term;
        }
        assert!((elliptic_k(k) - PI / 2.0 * series).abs() < 1e-13);
    }
}
