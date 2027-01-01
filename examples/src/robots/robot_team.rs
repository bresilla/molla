use super::arm::{Arm, Goal, Grip, PAD, SCENE, WORK};
use super::kit;
use crate::harness::prelude::*;
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "robot_team",
    about: "Two arms carry one beam over a wall and back, pressing or pulling on it with a steady force.",
    look_for: "the arrows at the grips: on the way over the arms press the beam together with 15 N, \
               on the way back they pull it apart with 15 N, and the beam does not care.",
    view: View::Orbit {
        start: camera([-0.08, 0.36, 0.01], 1.55, 0.12, 0.40),
        rate: 0.016,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 480.0;
const MU: f64 = 0.8;
const HALF: Vec3 = Vec3::new(0.36, 0.024, 0.022);
const MASS: f64 = 2.4;
/// Distance of each grip from the beam centre (m), and squeeze per pad (N).
const REACH: f64 = 0.26;
const SQUEEZE: f64 = 45.0;
const OPEN: f64 = 0.042;
const INNER: f64 = 15.0;
/// Rate at which the force along the beam is corrected from the pad forces (1/s).
const TRIM: f64 = 6.0;
const TRESTLE: Vec3 = Vec3::new(0.10, 0.09, 0.05);
const SIDE: f64 = 0.23;
const WALL: Vec3 = Vec3::new(0.15, 0.13, 0.012);
const REST_Y: f64 = 2.0 * TRESTLE.y + HALF.y;

/// Way point of the pair: beam pose, tool height over the beam, grip and force along the beam.
#[derive(Clone, Copy)]
struct Station {
    time: f64,
    centre: Vec3,
    yaw: f64,
    tilt: f64,
    hover: f64,
    closed: bool,
    press: f64,
}

/// One trip from side `from` to the other, holding `press` newtons along the beam.
fn trip(from: f64, press: f64, first: f64) -> Vec<Station> {
    let at = |y: f64, z: f64| Vec3::new(0.0, y, z);
    let still = Station {
        time: first,
        centre: at(REST_Y, from * SIDE),
        yaw: 0.0,
        tilt: 0.0,
        hover: 0.0,
        closed: false,
        press: 0.0,
    };
    let held = Station {
        closed: true,
        ..still
    };
    let high = REST_Y + 0.25;
    vec![
        Station {
            hover: 0.10,
            ..still
        },
        Station {
            time: 0.45,
            ..still
        },
        Station { time: 0.35, ..held },
        Station {
            time: 0.90,
            centre: at(high, from * SIDE),
            press,
            ..held
        },
        Station {
            time: 1.15,
            centre: at(high + 0.03, 0.0),
            yaw: 0.34 * from,
            tilt: 0.16,
            press,
            ..held
        },
        Station {
            time: 1.15,
            centre: at(high, -from * SIDE),
            yaw: 0.0,
            tilt: 0.0,
            press,
            ..held
        },
        Station {
            time: 1.00,
            centre: at(REST_Y, -from * SIDE),
            ..held
        },
        Station {
            time: 0.30,
            centre: at(REST_Y, -from * SIDE),
            ..still
        },
        Station {
            time: 0.45,
            centre: at(REST_Y, -from * SIDE),
            hover: 0.10,
            ..still
        },
    ]
}

fn route() -> Vec<Station> {
    let home = Station {
        time: 1.0,
        centre: Vec3::Y * 0.44,
        yaw: 0.0,
        tilt: 0.0,
        hover: 0.0,
        closed: false,
        press: 0.0,
    };
    let mut stations = vec![home];
    stations.extend(trip(1.0, INNER, 0.85));
    stations.extend(trip(-1.0, -INNER, 0.30));
    stations.push(home);
    stations
}

/// Beam pose, hover height and station index at `t`.
fn along(route: &[Station], t: f64) -> (Transform, f64, usize) {
    let mut left = t.max(0.0);
    let mut i = 1;
    while i + 1 < route.len() && left >= route[i].time {
        left -= route[i].time;
        i += 1;
    }
    let (a, b) = (route[i - 1], route[i]);
    let s = kit::blend(left / b.time).0;
    let mix = |x: f64, y: f64| x + (y - x) * s;
    let turn =
        Quat::from_rotation_y(mix(a.yaw, b.yaw)) * Quat::from_rotation_z(mix(a.tilt, b.tilt));
    (
        Transform::new(a.centre + (b.centre - a.centre) * s, turn),
        mix(a.hover, b.hover),
        i,
    )
}

struct Team {
    world: RigidWorld,
    arms: [Arm; 2],
    beam: BodyHandle,
    route: Vec<Station>,
    time: f64,
    /// Force of each arm on the beam (N).
    loads: [Vec3; 2],
    press: f64,
    inner: Vec<(f64, f64, usize)>,
    /// Correction of the pressing force from the forces measured at the pads (N).
    trim: f64,
    impulse: Vec3,
    lifted: Option<(f64, Vec3)>,
    balance: f64,
    tracking: f64,
    creep: f64,
    held: Option<[Vec3; 2]>,
    rested: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, MU)?;
    let mut fixed = |at: Vec3, half: Vec3| -> Result<()> {
        let body = rigid::fixed(&mut world, Transform::from_translation(at))?;
        kit::part(
            &mut world,
            Some(body),
            Transform::IDENTITY,
            ColliderGeometry::Cuboid { half_extents: half },
            MU,
            (SCENE, WORK),
        )?;
        Ok(())
    };
    for z in [-SIDE, SIDE] {
        fixed(Vec3::new(0.0, TRESTLE.y, z), TRESTLE)?;
    }
    fixed(Vec3::Y * WALL.y, WALL)?;
    let stand = REACH + 0.34;
    let base = [
        Transform::from_translation(Vec3::X * -stand),
        Transform::new(Vec3::X * stand, Quat::from_rotation_y(PI)),
    ];
    let mut arms = [
        Arm::new(&mut world, base[0], MU)?,
        Arm::new(&mut world, base[1], MU)?,
    ];
    let beam = rigid::body(
        &mut world,
        Transform::from_translation(Vec3::new(0.0, REST_Y, SIDE)),
        MASS,
        rigid::box_inertia(MASS, HALF),
    )?;
    kit::part(
        &mut world,
        Some(beam),
        Transform::IDENTITY,
        ColliderGeometry::Cuboid { half_extents: HALF },
        MU,
        (WORK, SCENE | PAD),
    )?;
    for arm in &mut arms {
        arm.refresh(&world)?;
    }
    Ok(Box::new(Team {
        world,
        arms,
        beam,
        route: route(),
        time: 0.0,
        loads: [Vec3::ZERO; 2],
        press: 0.0,
        inner: vec![(0.0, 0.0, 0); 2],
        trim: 0.0,
        impulse: Vec3::ZERO,
        lifted: None,
        balance: 0.0,
        tracking: 0.0,
        creep: 0.0,
        held: None,
        rested: f64::NAN,
    }))
}

impl Team {
    fn pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.beam)
            .unwrap_or(Transform::from_translation(Vec3::NAN))
    }

    /// Tool pose of arm `k` at `t`.
    fn tool(&self, k: usize, t: f64) -> (Vec3, Quat) {
        let (beam, hover, _) = along(&self.route, t);
        let side = [-1.0, 1.0][k];
        (
            beam.transform_point(Vec3::X * REACH * side) + Vec3::Y * hover,
            beam.rotation,
        )
    }

    fn goal(&self, k: usize) -> Goal {
        const H: f64 = 1e-3;
        let t = self.time + DT;
        let (at, turn) = self.tool(k, t);
        let (before, after) = (self.tool(k, t - H), self.tool(k, t + H));
        let axis = turn * Vec3::X;
        Goal {
            at,
            velocity: (after.0 - before.0) / (2.0 * H),
            accel: (after.0 - at * 2.0 + before.0) / (H * H),
            rotation: turn * self.arms[k].base.rotation,
            spin: kit::rotation_error(after.1, before.1) / (2.0 * H),
            push: axis * ((self.press + self.trim) * [1.0, -1.0][k]),
        }
    }

    /// Beam bookkeeping while it hangs free between the arms.
    fn watch(&mut self, station: usize) -> Result<()> {
        let pose = self.pose();
        let velocity = self.world.scene.body_velocity(self.beam)?.linear;
        let carried = self.route[station].closed && pose.position.y > REST_Y + 0.01;
        if !carried {
            if let Some((start, before)) = self.lifted.take() {
                let time = self.time - start;
                let expected = (velocity - before) * MASS + Vec3::Y * (9.81 * MASS * time);
                let error = (self.impulse - expected).length() / (9.81 * MASS * time);
                self.balance = self.balance.max(error);
                self.impulse = Vec3::ZERO;
            }
            self.held = None;
            return Ok(());
        }
        if self.lifted.is_none() {
            self.lifted = Some((self.time, velocity));
        } else {
            self.impulse += (self.loads[0] + self.loads[1]) * DT;
        }
        let mut grips = [Vec3::ZERO; 2];
        for (grip, arm) in grips.iter_mut().zip(&self.arms) {
            *grip = pose
                .inverse()
                .transform_point(arm.tool(&self.world)?.position);
        }
        let held = *self.held.get_or_insert(grips);
        for (now, then) in grips.iter().zip(held) {
            self.creep = self.creep.max((*now - then).length());
        }
        let (a, b) = (self.route[station - 1].press, self.route[station].press);
        if a == b && a != 0.0 {
            let axis = pose.rotation * Vec3::X;
            let inner = 0.5 * (self.loads[0] - self.loads[1]).dot(axis);
            let slot = &mut self.inner[usize::from(a < 0.0)];
            slot.0 += inner;
            slot.1 = slot.1.max((inner - a).abs());
            slot.2 += 1;
        }
        Ok(())
    }
}

impl Scene for Team {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let (beam, hover, station) = along(&self.route, self.time + DT);
            let (last, next) = (self.route[station - 1], self.route[station]);
            let begun: f64 = self.route[1..station].iter().map(|s| s.time).sum();
            let s = kit::blend((self.time + DT - begun) / next.time).0;
            self.press = last.press + (next.press - last.press) * s;
            for k in 0..2 {
                let goal = self.goal(k);
                let arm = &mut self.arms[k];
                arm.grip = if next.closed {
                    Grip::Squeeze(SQUEEZE)
                } else {
                    Grip::Open(OPEN)
                };
                arm.payload = if last.closed && next.closed {
                    0.5 * MASS
                } else {
                    0.0
                };
                arm.drive(&mut self.world, &goal)?;
            }
            self.world.step(DT)?;
            self.time += DT;
            for k in 0..2 {
                self.loads[k] = self.arms[k]
                    .fingers()
                    .iter()
                    .map(|&f| -kit::contact_load(&self.world, f).0)
                    .sum();
            }
            if hover == 0.0 && last.closed && next.closed {
                let error = self.pose().position.distance(beam.position);
                self.tracking = self.tracking.max(error);
            }
            let axis = self.pose().rotation * Vec3::X;
            let inner = 0.5 * (self.loads[0] - self.loads[1]).dot(axis);
            self.trim = if last.closed && next.closed {
                (self.trim + TRIM * (self.press - inner) * DT).clamp(-INNER, INNER)
            } else {
                0.0
            };
            self.watch(station)?;
            if last.closed && !next.closed {
                let goal = next.centre;
                self.rested = self.rested.max(self.pose().position.distance(goal));
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for z in [-SIDE, SIDE] {
            kit::rounded_box(
                canvas,
                Transform::from_translation(Vec3::new(0.0, TRESTLE.y, z)),
                TRESTLE,
                0.008,
                kit::PAINT,
                kit::CARBON,
            );
            kit::rounded_box(
                canvas,
                Transform::from_translation(Vec3::new(0.0, 2.0 * TRESTLE.y - 0.008, z)),
                Vec3::new(TRESTLE.x + 0.004, 0.0078, TRESTLE.z + 0.004),
                0.003,
                kit::METAL,
                kit::ALLOY,
            );
        }
        kit::rounded_box(
            canvas,
            Transform::from_translation(Vec3::Y * WALL.y),
            WALL,
            0.005,
            kit::PAINT,
            palette::BRICK,
        );
        let pose = self.pose();
        kit::rounded_box(canvas, pose, HALF, 0.005, kit::PAINT, palette::AMBER);
        for k in -2..=2 {
            kit::rounded_box(
                canvas,
                pose.compose(&Transform::from_translation(Vec3::X * 0.07 * f64::from(k))),
                Vec3::new(0.012, HALF.y + 0.0006, HALF.z + 0.0006),
                0.003,
                kit::PAINT,
                kit::CARBON,
            );
        }
        for (arm, tint) in self.arms.iter().zip([palette::TEAL, palette::VIOLET]) {
            arm.draw(canvas, &self.world, tint);
        }
        let axis = pose.rotation * Vec3::X;
        for (k, load) in self.loads.iter().enumerate() {
            let side = [-1.0, 1.0][k];
            let along = axis * load.dot(axis);
            let end = pose.transform_point(Vec3::new(side * (HALF.x + 0.02), 0.0, 0.0));
            let from = if along.dot(axis) * side < 0.0 {
                end - along * 0.008
            } else {
                end
            };
            kit::arrow(canvas, from, along, 0.008, 0.005, palette::LIME);
        }
        let inner = 0.5 * (self.loads[0] - self.loads[1]).dot(axis);
        let force = |state: &str| {
            let press = self.press;
            format!("force along beam {inner:6.1} N   commanded {press:5.1} N   {state}")
        };
        canvas.reserve([force("pressing")]);
        canvas.text(force(match self.press {
            p if p > 1.0 => "pressing",
            p if p < -1.0 => "pulling",
            _ => "",
        }));
        canvas.text(format!(
            "load shared      {:6.1} N and {:4.1} N of {:4.1} N",
            self.loads[0].y,
            self.loads[1].y,
            MASS * 9.81
        ));
        canvas.text(format!(
            "beam off path    {:6.2} mm at worst",
            1e3 * self.tracking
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
        let mean = |k: usize, want: f64| {
            let (sum, _, count) = self.inner[k];
            100.0 * (sum / count as f64 / want - 1.0).abs()
        };
        let demand = self.arms.iter().map(|a| a.demand).fold(0.0, f64::max);
        vec![
            Check::at_most(
                "mean pressing force along the beam against command",
                mean(0, INNER),
                5.0,
                "%",
            ),
            Check::at_most(
                "mean pulling force along the beam against command",
                mean(1, -INNER),
                5.0,
                "%",
            ),
            Check::at_most(
                "impulse of both arms against beam weight and momentum",
                100.0 * self.balance,
                2.0,
                "%",
            ),
            Check::at_most("beam tracking error", 1e3 * self.tracking, 5.0, "mm"),
            Check::at_most("creep in the grips", 1e3 * self.creep, 2.0, "mm"),
            Check::at_most("beam off its rest", 1e3 * self.rested, 5.0, "mm"),
            Check::at_most("peak demanded torque / motor limit", demand, 1.0, ""),
        ]
    }
}
