use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "domino_run",
    about: "One push topples a spiral of 56 dominoes, close to the wave speed published for this spacing.",
    look_for: "one steady wave running round the spiral to the centre, each domino leaning on the next.",
    view: View::Orbit {
        start: camera([0.0, 0.05, 0.05], 3.3, 0.2, 0.62),
        rate: 0.03,
    },
    seconds: 8.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const COUNT: usize = 56;
const HEIGHT: f64 = 0.24;
const THICKNESS: f64 = 0.179 * HEIGHT;
const WIDTH: f64 = 0.13;
/// Gap between neighbouring faces over the height.
const SPACING: f64 = 0.5;
const PITCH: f64 = SPACING * HEIGHT + THICKNESS;
const DENSITY: f64 = 600.0;
/// Friction between dominoes; the floor pair takes the larger coefficient of the two.
const MU: f64 = 0.2;
const MU_FLOOR: f64 = 0.9;
/// Asymptotic wave speed over sqrt(g h) at d/h = 0.179, s/h = 0.5 and mu = 0.2, from table 1 of
/// J. M. J. van Leeuwen, "The domino effect" (arXiv physics/0401018).
const PUBLISHED: f64 = 1.27272;
const OUTER: f64 = 1.3;
const INNER: f64 = 0.55;
const PUSH: f64 = 1.6;
const SUBSTEPS: usize = 14;
/// Tilt that counts as the arrival of the wave (rad).
const ARRIVED: f64 = 0.02;

struct DominoRun {
    world: RigidWorld,
    dominoes: Vec<BodyHandle>,
    start: Vec<Transform>,
    arrival: Vec<Option<f64>>,
    time: f64,
    slip: f64,
    energy: f64,
    landings: Landings,
}

/// Spiral point and tangent angle at arc length `s` from the outer end.
fn spiral(s: f64) -> (Vec3, f64) {
    let length = COUNT as f64 * PITCH;
    let turns = length / (0.5 * (OUTER + INNER));
    let radius = |phi: f64| OUTER + (INNER - OUTER) * phi / turns;
    let (mut phi, steps) = (0.0, 400);
    for _ in 0..steps {
        phi += s / steps as f64 / radius(phi);
    }
    let at = |phi: f64| Vec3::new(phi.cos(), 0.0, phi.sin()) * radius(phi);
    let tangent = at(phi + 1e-5) - at(phi - 1e-5);
    (at(phi), (-tangent.z).atan2(tangent.x))
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 1;
    rigid::ground(&mut world, MU_FLOOR)?;
    let half = Vec3::new(THICKNESS, HEIGHT, WIDTH) * 0.5;
    let mass = DENSITY * THICKNESS * HEIGHT * WIDTH;
    let (mut dominoes, mut start) = (Vec::new(), Vec::new());
    for i in 0..COUNT {
        let (at, yaw) = spiral(i as f64 * PITCH);
        let pose = Transform::new(at + Vec3::Y * half.y, Quat::from_rotation_y(yaw));
        let domino = rigid::body(&mut world, pose, mass, rigid::box_inertia(mass, half))?;
        let mut desc =
            molla_sim::runtime::ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
        desc.parent = Some(domino);
        desc.friction = MU;
        desc.contact_material.friction_combine = molla_sim::CoefficientCombineRule::Max;
        world.scene.insert_collider(desc)?;
        dominoes.push(domino);
        start.push(pose);
    }
    let axis = start[0].rotation * -Vec3::Z * PUSH;
    let foot = start[0].rotation * Vec3::new(half.x, -half.y, 0.0);
    world
        .scene
        .set_body_velocity(dominoes[0], SpatialVector::new(axis.cross(-foot), axis))?;
    world.set_sleep_settings(Some(molla_solvers::rigid_world::SleepSettings {
        linear_speed: 0.02,
        angular_speed: 0.1,
        quiet_time: 0.3,
    }))?;
    let energy = rigid::energy(&world, &dominoes)?;
    let law = rigid::compliance(&world, dominoes[0]);
    let landings = Landings::new(half, mass, rigid::box_inertia(mass, half), law);
    Ok(Box::new(DominoRun {
        landings,
        world,
        arrival: vec![None; COUNT],
        dominoes,
        start,
        time: 0.0,
        slip: 0.0,
        energy,
    }))
}

impl DominoRun {
    fn pose(&self, i: usize) -> Transform {
        self.world
            .scene
            .body_pose(self.dominoes[i])
            .unwrap_or(Transform::IDENTITY)
    }

    /// Forward tilt of domino `i` from the vertical (rad).
    fn tilt(&self, i: usize) -> f64 {
        (self.pose(i).rotation * Vec3::Y).y.clamp(-1.0, 1.0).acos()
    }

    fn head(&self) -> usize {
        self.arrival.iter().take_while(|t| t.is_some()).count()
    }

    /// Wave speed over sqrt(g h) between two dominoes.
    fn speed(&self, first: usize, last: usize) -> Option<f64> {
        let (a, b) = (self.arrival[first]?, self.arrival[last]?);
        Some((last - first) as f64 * PITCH / (b - a) / (9.81 * HEIGHT).sqrt())
    }
}

impl Scene for DominoRun {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            self.time += h;
            self.landings
                .follow(&self.world, &self.dominoes, h, |_| false)?;
            for i in self.head()..COUNT {
                if self.tilt(i) < ARRIVED {
                    break;
                }
                self.arrival[i] = Some(self.time);
            }
        }
        let foot = Vec3::new(0.5 * THICKNESS, -0.5 * HEIGHT, 0.0);
        for i in 0..COUNT {
            let moved = self.pose(i).transform_point(foot) - self.start[i].transform_point(foot);
            self.slip = self.slip.max(moved.length());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let half = Vec3::new(THICKNESS, HEIGHT, WIDTH) * 0.5;
        let ramp = [
            palette::TEAL,
            palette::SKY,
            palette::VIOLET,
            palette::ROSE,
            palette::CORAL,
            palette::AMBER,
        ];
        for i in 0..COUNT {
            let t = i as f64 / (COUNT - 1) as f64 * (ramp.len() - 1) as f64;
            let k = (t as usize).min(ramp.len() - 2);
            canvas.cuboid(
                self.pose(i),
                half,
                palette::mix(ramp[k], ramp[k + 1], t - k as f64),
            );
        }
        canvas.text(format!("fallen           {:5} of {COUNT}", self.head()));
        let (head, unit) = (self.head(), (9.81 * HEIGHT).sqrt());
        match (head > 12)
            .then(|| self.speed(head - 11, head - 1))
            .flatten()
        {
            Some(v) => canvas.text(format!("wave speed       {:5.2} m/s", v * unit)),
            None => canvas.text("wave speed         starting"),
        }
        canvas.text(format!("published        {:5.2} m/s", PUBLISHED * unit));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        let mass = DENSITY * THICKNESS * HEIGHT * WIDTH;
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &self.dominoes)?,
                scale: self.energy.max(mass * 9.81 * HEIGHT),
            }),
            clearance: self.landings.clearance(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let (first, last) = (COUNT / 4, COUNT * 9 / 10);
        let speed = self.speed(first, last).unwrap_or(f64::NAN);
        let middle = (first + last) / 2;
        let halves =
            [self.speed(first, middle), self.speed(middle, last)].map(|v| v.unwrap_or(f64::NAN));
        let mut checks = vec![
            Check::at_least("dominoes fallen", self.head() as f64, COUNT as f64, ""),
            Check::at_most(
                "wave speed off the published value",
                100.0 * (speed / PUBLISHED - 1.0).abs(),
                10.0,
                "%",
            ),
            Check::at_most(
                "speed change over the steady run",
                100.0 * (halves[1] / halves[0] - 1.0).abs(),
                5.0,
                "%",
            ),
            Check::at_most(
                "largest foot slip over the pitch",
                100.0 * self.slip / PITCH,
                50.0,
                "%",
            ),
        ];
        checks.extend(self.landings.checks(2, 0));
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spiral_places_neighbours_one_pitch_apart_and_half_a_turn_off_the_tangent() {
        for i in 0..COUNT - 1 {
            let (a, yaw) = spiral(i as f64 * PITCH);
            let (b, next) = spiral((i + 1) as f64 * PITCH);
            assert!(((b - a).length() / PITCH - 1.0).abs() < 0.003, "{i}");
            let along = |yaw: f64| Quat::from_rotation_y(yaw) * Vec3::X;
            let turn = along(yaw).dot(along(next)).acos();
            let off = along(yaw).dot((b - a).normalize()).acos();
            assert!((off - 0.5 * turn).abs() < 2e-3, "{i}");
        }
        assert!(spiral(COUNT as f64 * PITCH).0.length() > INNER * 0.9);
    }
}
