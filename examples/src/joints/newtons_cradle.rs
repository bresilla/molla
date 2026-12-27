use crate::harness::prelude::*;
use molla_sim::runtime::ColliderDesc;
use molla_sim::{CoefficientCombineRule, FrictionCoefficients};

pub const SPEC: Spec = Spec {
    name: "newtons_cradle",
    about: "Three Newton's cradles started with one, two and three balls, with elastic impacts.",
    look_for: "as many balls leave as arrive, at the same speed, while the others stay still.",
    view: View::Orbit {
        start: camera([0.0, 0.53, 0.0], 3.2, 0.3, 0.36),
        rate: 0.03,
    },
    seconds: 12.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const BALLS: usize = 5;
const RADIUS: f64 = 0.1;
const GAP: f64 = 0.0005;
const MASS: f64 = 1.5;
const LENGTH: f64 = 0.9;
const PIVOT: f64 = 1.25;
const RAIL: f64 = 0.17;
const LAUNCH: f64 = 0.75;
const LANES: [f64; 3] = [0.62, 0.0, -0.62];
const SUBSTEPS: usize = 192;
/// Quiet time that closes a burst of impacts (s).
const QUIET: f64 = 0.02;

/// Momentum (kg m/s), energy (J) and ball speeds of one cradle.
#[derive(Clone, Copy)]
struct Reading {
    momentum: f64,
    energy: f64,
    speeds: [f64; BALLS],
}

/// One cradle and the impact bursts measured on it.
struct Cradle {
    balls: Vec<BodyHandle>,
    launched: usize,
    before: Reading,
    last: Reading,
    burst: Option<f64>,
    bursts: usize,
    momentum_error: f64,
    energy_error: f64,
    speed_error: f64,
    miscounts: usize,
}

struct NewtonsCradle {
    world: RigidWorld,
    cradles: Vec<Cradle>,
    time: f64,
}

fn rest_x(i: usize) -> f64 {
    (i as f64 - (BALLS - 1) as f64 * 0.5) * (2.0 * RADIUS + GAP)
}

fn impact_speed() -> f64 {
    (2.0 * 9.81 * LENGTH * (1.0 - LAUNCH.cos()) / (1.0 + 0.4 * (RADIUS / LENGTH).powi(2))).sqrt()
}

fn read(world: &RigidWorld, balls: &[BodyHandle]) -> Result<Reading> {
    let mut speeds = [0.0; BALLS];
    for (v, &b) in speeds.iter_mut().zip(balls) {
        *v = world.scene.body_velocity(b)?.linear.x;
    }
    Ok(Reading {
        momentum: MASS * speeds.iter().sum::<f64>(),
        energy: rigid::energy(world, balls)? - BALLS as f64 * MASS * 9.81 * (PIVOT - LENGTH),
        speeds,
    })
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let mut cradles = Vec::new();
    for (lane, &z) in LANES.iter().enumerate() {
        let launched = lane + 1;
        let mut balls = Vec::new();
        for i in 0..BALLS {
            let pivot = Vec3::new(rest_x(i), PIVOT, z);
            let angle = if i < launched { LAUNCH } else { 0.0 };
            let at = pivot + Vec3::new(-angle.sin(), -angle.cos(), 0.0) * LENGTH;
            let ball = rigid::body(
                &mut world,
                Transform::from_translation(at),
                MASS,
                rigid::ball_inertia(MASS, RADIUS),
            )?;
            let mut desc = ColliderDesc::new(ColliderGeometry::Ball { radius: RADIUS });
            desc.parent = Some(ball);
            desc.restitution = 1.0;
            desc.contact_material.friction = Some(FrictionCoefficients::uniform(0.0));
            desc.contact_material.friction_combine = CoefficientCombineRule::Max;
            desc.contact_material.damping = 0.0;
            desc.contact_material.stiffness = 1.0e5;
            world.scene.insert_collider(desc)?;
            rigid::joint(&mut world, None, ball, JointType::Revolute, pivot, Vec3::Z)?;
            balls.push(ball);
        }
        let start = read(&world, &balls)?;
        cradles.push(Cradle {
            balls,
            launched,
            before: start,
            last: start,
            burst: None,
            bursts: 0,
            momentum_error: 0.0,
            energy_error: 0.0,
            speed_error: 0.0,
            miscounts: 0,
        });
    }
    Ok(Box::new(NewtonsCradle {
        world,
        cradles,
        time: 0.0,
    }))
}

impl Cradle {
    /// Follow one step: a jump of any ball speed opens or extends a burst, and a quiet spell
    /// closes it and compares the state after it with the state before it.
    fn follow(&mut self, now: Reading, time: f64, h: f64) {
        let jumped = now
            .speeds
            .iter()
            .zip(&self.last.speeds)
            .any(|(a, b)| (a - b).abs() > 3.0 * 9.81 * h + 0.02 * impact_speed());
        if jumped {
            if self.burst.is_none() {
                self.before = self.last;
            }
            self.burst = Some(time);
        } else if self.burst.is_some_and(|t| time > t + QUIET) {
            self.burst = None;
            self.bursts += 1;
            let scale = self.launched as f64 * MASS * impact_speed();
            let energy = 0.5 * scale * impact_speed();
            self.momentum_error = self
                .momentum_error
                .max((now.momentum - self.before.momentum).abs() / scale);
            self.energy_error = self
                .energy_error
                .max((now.energy - self.before.energy).abs() / energy);
            let moving = now
                .speeds
                .iter()
                .filter(|v| v.abs() > 0.5 * impact_speed())
                .count();
            self.miscounts += usize::from(moving != self.launched);
            let sum: f64 = now.speeds.iter().map(|v| v.abs()).sum();
            let mean = sum / self.launched as f64;
            self.speed_error = self.speed_error.max((mean / impact_speed() - 1.0).abs());
        }
        self.last = now;
    }
}

impl Scene for NewtonsCradle {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            self.time += h;
            for cradle in &mut self.cradles {
                let now = read(&self.world, &cradle.balls)?;
                cradle.follow(now, self.time, h);
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let reach = rest_x(BALLS - 1) + 0.28;
        let accents = [palette::AMBER, palette::TEAL, palette::VIOLET];
        for ((cradle, &z), accent) in self.cradles.iter().zip(&LANES).zip(accents) {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(0.0, 0.03, z)),
                Vec3::new(reach + 0.06, 0.03, RAIL + 0.06),
                accent,
            );
            for side in [-RAIL, RAIL] {
                let top = |x: f64| Vec3::new(x, PIVOT, z + side);
                canvas.capsule(top(-reach), top(reach), 0.014, palette::STEEL);
                for x in [-reach, reach] {
                    if side < 0.0 {
                        canvas.capsule(top(x), top(x).with_y(0.05), 0.014, palette::STEEL);
                        canvas.capsule(
                            top(x),
                            top(x) + Vec3::Z * (2.0 * RAIL),
                            0.014,
                            palette::STEEL,
                        );
                    }
                }
            }
            for (i, &ball) in cradle.balls.iter().enumerate() {
                let Ok(pose) = self.world.scene.body_pose(ball) else {
                    continue;
                };
                let hook = pose.position
                    + (Vec3::new(rest_x(i), PIVOT, z) - pose.position).normalize() * RADIUS;
                for side in [-RAIL, RAIL] {
                    canvas.cylinder(
                        hook,
                        Vec3::new(rest_x(i), PIVOT, z + side),
                        0.0035,
                        palette::IVORY,
                    );
                }
                canvas.ball(hook, 0.012, palette::GRAPHITE);
                let color = if i < cradle.launched {
                    accent
                } else {
                    palette::STEEL
                };
                canvas.ball(pose.position, RADIUS, color);
            }
        }
        canvas.text("balls   impacts   momentum off   energy off");
        for c in &self.cradles {
            canvas.text(format!(
                "{:5}   {:7}   {:10.3} %   {:8.3} %",
                c.launched,
                c.bursts,
                100.0 * c.momentum_error,
                100.0 * c.energy_error
            ));
        }
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        let mut total = 0.0;
        for c in &self.cradles {
            total += read(&self.world, &c.balls)?.energy;
        }
        let launched: usize = self.cradles.iter().map(|c| c.launched).sum();
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total,
                scale: 0.5 * launched as f64 * MASS * impact_speed().powi(2),
            }),
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let worst = |f: fn(&Cradle) -> f64| self.cradles.iter().map(f).fold(0.0, f64::max);
        let fewest = self.cradles.iter().map(|c| c.bursts).min().unwrap_or(0);
        vec![
            Check::at_least("impacts on every cradle", fewest as f64, 8.0, ""),
            Check::at_most(
                "momentum change over an impact",
                100.0 * worst(|c| c.momentum_error),
                2.0,
                "%",
            ),
            Check::at_most(
                "energy change over an impact",
                100.0 * worst(|c| c.energy_error),
                1.0,
                "%",
            ),
            Check::at_most(
                "impacts with a wrong ball count",
                worst(|c| c.miscounts as f64),
                0.0,
                "",
            ),
            Check::at_most(
                "leaving speed off sqrt(2 g h)",
                100.0 * worst(|c| c.speed_error),
                5.0,
                "%",
            ),
        ]
    }
}
