use crate::harness::prelude::*;
use crate::harness::water::{self, Fluid, Look, point};
use molla_solvers::box_tank_walls;
use molla_solvers::coupling::{add_wrench, body_state};
use molla_solvers::sph_scene::{BOUNDARY_INSET, SphRigidBody};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "water_wheel",
    about: "A header tank drains onto an overshot wheel that turns against a brake.",
    look_for: "the buckets fill, tip the wheel into motion and empty below; the brake never takes out more work than the falling water gives up.",
    view: View::Orbit {
        start: camera([-0.2, 0.79, 0.0], 2.45, 0.3, 0.14),
        rate: -0.022,
    },
    seconds: 12.0,
    limits: Limits {
        budget: 600.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const S: f32 = 0.0125;
const MIN: [f32; 3] = [-0.95, 0.0, -0.25];
const MAX: [f32; 3] = [0.75, 1.42, 0.25];
/// Header tank: left and right wall, floor and water level; it spans the whole width.
const TANK: [f64; 4] = [-0.95, -0.36, 0.98, 1.36];
/// Gate opening height and half width of the chute (m).
const GATE: (f64, f64) = (0.042, 0.075);
const CHUTE_END: f64 = -0.06;
const AXLE: Vec3 = Vec3::new(0.0, 0.52, 0.0);
const RADIUS: f64 = 0.36;
const SOLE: f64 = 0.24;
const HALF_WIDTH: f64 = 0.1;
const BUCKETS: usize = 12;
const WHEEL_MASS: f64 = 9.0;
/// Brake torque per unit speed (N m s).
const BRAKE: f64 = 2.2;
const EXCHANGES: usize = 10;
const SUBSTEPS: u32 = 4;
/// Times over which the falling level in the header tank is compared with its water (s).
const DRAINING: (f64, f64) = (2.0, 5.0);
const LOOK: Look = Look {
    spacing: S as f64,
    min: Vec3::new(MIN[0] as f64, MIN[1] as f64, MIN[2] as f64),
    max: Vec3::new(MAX[0] as f64, MAX[1] as f64, MAX[2] as f64),
    foam: [1.7, 3.4],
};

struct WaterWheel {
    world: RigidWorld,
    wheel: BodyHandle,
    hinge: JointHandle,
    fluid: Fluid,
    time: f64,
    start_energy: f64,
    /// Work of the water on the wheel and of the wheel on the brake (J).
    shaft: f64,
    braked: f64,
    /// Smallest surplus of the energy the water gave up over the wheel's gain (J).
    surplus: f64,
    speed: f64,
    top_speed: f64,
    slip: f64,
    /// Surface in the header tank over the height its water fills (m), once a frame.
    header: Vec<f64>,
}

/// Bucket blade `k` from the sole to the rim, in the wheel's frame.
fn blade(k: usize) -> [Vec3; 2] {
    let a = TAU * k as f64 / BUCKETS as f64;
    let at = |r: f64, a: f64| Vec3::new(r * a.cos(), r * a.sin(), 0.0);
    [at(SOLE, a), at(RADIUS, a + 0.3)]
}

fn wheel_samples() -> Vec<Vec3> {
    let s = f64::from(S);
    let mut out = Vec::new();
    let across = Vec3::Z * (2.0 * HALF_WIDTH);
    for k in 0..BUCKETS {
        let [a, b] = blade(k);
        let shift = (b - a).normalize() * (0.8 * s);
        out.extend(water::sheet(
            a + shift - across * 0.5,
            b - a - shift,
            across,
            s,
        ));
    }
    let around = (TAU * SOLE / s).ceil() as usize;
    for i in 0..around {
        let a = TAU * i as f64 / around as f64;
        let p = Vec3::new(SOLE * a.cos(), SOLE * a.sin(), 0.0) - across * 0.5;
        out.extend(
            water::sheet(p, across, Vec3::ZERO, s)
                .into_iter()
                .step_by(2),
        );
    }
    let rings = ((RADIUS - SOLE) / s).ceil() as usize;
    for side in [-1.0, 1.0] {
        for j in 0..=rings {
            let r = SOLE + (RADIUS - SOLE) * j as f64 / rings as f64;
            let n = (TAU * r / s).ceil() as usize;
            out.extend((0..n).map(|i| {
                let a = TAU * i as f64 / n as f64;
                Vec3::new(
                    r * a.cos(),
                    r * a.sin(),
                    side * (HALF_WIDTH + BOUNDARY_INSET * s),
                )
            }));
        }
    }
    out
}

/// Header tank floor and gate wall, chute floor and chute sides.
fn works() -> Vec<Vec3> {
    let s = f64::from(S);
    let gap = BOUNDARY_INSET * s;
    let [left, right, floor, _] = TANK;
    let (z0, z1) = (f64::from(MIN[2]), f64::from(MAX[2]));
    let deep = Vec3::Z * (z1 - z0);
    let mut out = water::sheet(
        Vec3::new(left, floor - gap, z0),
        Vec3::X * (right - left),
        deep,
        s,
    );
    let gate = water::sheet(
        Vec3::new(right + gap, floor, z0),
        Vec3::Y * (f64::from(MAX[1]) - floor),
        deep,
        s,
    );
    out.extend(
        gate.into_iter()
            .filter(|p| p.y - floor > GATE.0 + gap || p.z.abs() > GATE.1 + gap),
    );
    let run = Vec3::X * (CHUTE_END - right);
    let edge = GATE.1 + gap;
    out.extend(water::sheet(
        Vec3::new(right, floor - gap, -edge),
        run,
        Vec3::Z * (2.0 * edge),
        s,
    ));
    for side in [-edge, edge] {
        out.extend(water::sheet(
            Vec3::new(right, floor, side),
            run,
            Vec3::Y * 0.09,
            s,
        ));
    }
    out
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let spin = 0.5 * WHEEL_MASS * (RADIUS * RADIUS + SOLE * SOLE);
    let wheel = rigid::body(
        &mut world,
        Transform::from_translation(AXLE),
        WHEEL_MASS,
        Vec3::new(0.6 * spin, 0.6 * spin, spin),
    )?;
    let hinge = rigid::joint(&mut world, None, wheel, JointType::Revolute, AXLE, Vec3::Z)?;
    let mut body = SphRigidBody::new(wheel_samples());
    body.pose = Transform::from_translation(AXLE);
    body.com = AXLE;
    let [left, right, floor, level] = TANK;
    let size: [f32; 3] = std::array::from_fn(|a| MAX[a] - MIN[a]);
    let mut walls: Vec<[f32; 3]> = box_tank_walls([0.0; 3], size, S)
        .into_iter()
        .map(|p| std::array::from_fn(|a| p[a] + MIN[a]))
        .collect();
    walls.extend(water::narrow(&works()));
    let still = water::lattice(
        [left as f32, floor as f32, MIN[2]],
        [right as f32, MAX[1], MAX[2]],
        S,
        |p| p.y < level,
    );
    let fluid = Fluid::new(S, MIN, MAX, still, &walls, vec![body])?;
    let start_energy = fluid.water.energy(fluid.mass).1;
    Ok(Box::new(WaterWheel {
        world,
        wheel,
        hinge,
        fluid,
        time: 0.0,
        start_energy,
        shaft: 0.0,
        braked: 0.0,
        surplus: f64::INFINITY,
        speed: 0.0,
        top_speed: 0.0,
        slip: 0.0,
        header: Vec::new(),
    }))
}

impl WaterWheel {
    /// Mechanical energy the water has given up since the start (J).
    fn given(&self) -> f64 {
        let (kinetic, potential) = self.fluid.water.energy(self.fluid.mass);
        self.start_energy - kinetic - potential
    }

    /// Kinetic energy of the wheel plus the work its brake has taken (J).
    fn gained(&self) -> Result<f64> {
        let state = body_state(&self.world, self.wheel)?;
        let spin = 1.0 / state.inverse_inertia.z_axis.z;
        Ok(0.5 * spin * self.speed * self.speed + self.braked)
    }

    fn draw_works(&self, canvas: &mut Canvas) {
        let [left, right, floor, _] = TANK;
        let top = f64::from(MAX[1]);
        let (z0, z1) = (f64::from(MIN[2]), f64::from(MAX[2]));
        let glass = palette::mix(palette::STEEL, palette::SKY, 0.35);
        let frame = palette::VIOLET;
        let slab = |canvas: &mut Canvas, a: Vec3, b: Vec3, color| {
            canvas.cuboid(
                Transform::from_translation((a + b) * 0.5),
                (b - a).abs() * 0.5,
                color,
            );
        };
        slab(
            canvas,
            Vec3::new(left - 0.02, floor, z0 - 0.02),
            Vec3::new(right, top, z0 - 0.004),
            glass,
        );
        slab(
            canvas,
            Vec3::new(left - 0.02, floor, z0),
            Vec3::new(left - 0.004, top, z1),
            glass,
        );
        slab(
            canvas,
            Vec3::new(left - 0.02, floor - 0.025, z0 - 0.02),
            Vec3::new(right + 0.01, floor - 0.006, z1 + 0.01),
            frame,
        );
        for (a, b) in [(z0 - 0.02, -GATE.1), (GATE.1, z1 + 0.01)] {
            slab(
                canvas,
                Vec3::new(right + 0.002, floor - 0.02, a),
                Vec3::new(right + 0.014, top, b),
                frame,
            );
        }
        slab(
            canvas,
            Vec3::new(right + 0.002, floor + GATE.0, -GATE.1),
            Vec3::new(right + 0.014, top, GATE.1),
            frame,
        );
        slab(
            canvas,
            Vec3::new(right, floor - 0.02, -GATE.1 - 0.016),
            Vec3::new(CHUTE_END, floor - 0.005, GATE.1 + 0.016),
            frame,
        );
        slab(
            canvas,
            Vec3::new(right, floor - 0.02, -GATE.1 - 0.016),
            Vec3::new(CHUTE_END, floor + 0.075, -GATE.1 - 0.004),
            frame,
        );
        for (x, z) in [
            (left, z0),
            (left, z1 - 0.02),
            (right - 0.03, z0),
            (right - 0.03, z1 - 0.02),
        ] {
            slab(
                canvas,
                Vec3::new(x, 0.0, z),
                Vec3::new(x + 0.03, floor - 0.02, z + 0.03),
                frame,
            );
        }
        for z in [z0 + 0.03, z1 - 0.06] {
            for side in [-1.0, 1.0] {
                let foot = Vec3::new(side * 0.16, 0.0, z);
                canvas.cylinder(foot, Vec3::new(0.0, AXLE.y, z), 0.014, palette::STEEL);
            }
        }
        let (x0, x1) = (f64::from(MIN[0]), f64::from(MAX[0]));
        slab(
            canvas,
            Vec3::new(x0 - 0.02, 0.0, z0 - 0.02),
            Vec3::new(x1 + 0.02, 0.16, z0 - 0.006),
            glass,
        );
        let rim = [
            Vec3::new(x0, 0.01, z1 + 0.008),
            Vec3::new(x1 + 0.008, 0.01, z1 + 0.008),
            Vec3::new(x1 + 0.008, 0.01, z0),
        ];
        canvas.polyline(&rim, 0.01, palette::STEEL);
    }

    fn draw_wheel(&self, canvas: &mut Canvas, pose: Transform) {
        let bright = palette::AMBER;
        let dark = palette::CORAL;
        for k in 0..BUCKETS {
            let [a, b] = blade(k);
            let e = b - a;
            canvas.cuboid(
                pose.compose(&Transform::new(
                    (a + b) * 0.5,
                    Quat::from_rotation_z(e.y.atan2(e.x)),
                )),
                Vec3::new(0.5 * e.length(), 0.004, HALF_WIDTH),
                bright,
            );
        }
        let segments = 60;
        let at = |i: usize, r: f64, z: f64| {
            let a = TAU * i as f64 / segments as f64;
            pose.transform_point(Vec3::new(r * a.cos(), r * a.sin(), z))
        };
        let back = -HALF_WIDTH - 0.006;
        for i in 0..segments {
            let centre = at(i, 0.5 * (SOLE + RADIUS), 0.0);
            let shade = if i % 10 < 5 { bright } else { dark };
            let flat = |canvas: &mut Canvas, r0: f64, r1: f64, z: f64| {
                let q = [
                    at(i, r0, z),
                    at(i, r1, z),
                    at(i + 1, r1, z),
                    at(i + 1, r0, z),
                ];
                canvas.sheet([q[0], q[1], q[2]], shade);
                canvas.sheet([q[0], q[2], q[3]], shade);
            };
            flat(canvas, SOLE - 0.02, RADIUS + 0.008, back);
            flat(canvas, SOLE - 0.02, SOLE + 0.004, HALF_WIDTH + 0.006);
            flat(canvas, RADIUS - 0.006, RADIUS + 0.01, HALF_WIDTH + 0.006);
            let sole = [
                at(i, SOLE - 0.004, -HALF_WIDTH),
                at(i, SOLE - 0.004, HALF_WIDTH),
                at(i + 1, SOLE - 0.004, HALF_WIDTH),
                at(i + 1, SOLE - 0.004, -HALF_WIDTH),
            ];
            canvas.quad(sole, AXLE, dark);
            canvas.quad(sole, centre * 2.0 - AXLE, dark);
        }
        for k in 0..6 {
            let a = TAU * f64::from(k) / 6.0;
            let arm = Vec3::new(a.cos(), a.sin(), 0.0) * SOLE;
            for z in [back + 0.01, HALF_WIDTH - 0.01] {
                canvas.cylinder(
                    pose.transform_point(Vec3::Z * z),
                    pose.transform_point(arm + Vec3::Z * z),
                    0.01,
                    bright,
                );
            }
        }
        canvas.cylinder(
            AXLE - Vec3::Z * 0.24,
            AXLE + Vec3::Z * 0.24,
            0.02,
            palette::STEEL,
        );
    }
}

impl Scene for WaterWheel {
    fn step(&mut self, dt: f64) -> Result<()> {
        let part = dt / EXCHANGES as f64;
        for _ in 0..EXCHANGES {
            let state = body_state(&self.world, self.wheel)?;
            let body = self.fluid.sim.body_mut(0);
            body.pose = state.pose;
            body.com = state.com();
            body.linear_velocity = state.linear_velocity;
            body.angular_velocity = state.angular_velocity;
            let h = (part / f64::from(SUBSTEPS)) as f32;
            let load = self.fluid.sim.step_fsi(&self.fluid.engine, h, SUBSTEPS)?[0];
            let brake = Vec3::Z * (-BRAKE * state.angular_velocity.z);
            add_wrench(&mut self.world, self.wheel, load.force, load.torque + brake)?;
            self.world.step(part)?;
            add_wrench(
                &mut self.world,
                self.wheel,
                -load.force,
                -load.torque - brake,
            )?;
            let after = body_state(&self.world, self.wheel)?.angular_velocity.z;
            let turned = 0.5 * (state.angular_velocity.z + after) * part;
            self.shaft += load.torque.z * turned;
            self.braked -= brake.z * turned;
            self.speed = after;
            self.top_speed = self.top_speed.max(after.abs());
            self.time += part;
        }
        let (a, b) = rigid::joint_anchors(&self.world, self.hinge)?;
        self.slip = self.slip.max((a - b).length());
        self.fluid.read()?;
        if (DRAINING.0..DRAINING.1).contains(&self.time) {
            let [left, right, floor, _] = TANK;
            let z = [f64::from(MIN[2]), f64::from(MAX[2])];
            let water = &self.fluid.water;
            let swell = water.swell([left, right], z, floor, f64::from(S), self.fluid.mass);
            self.header.push(swell);
        }
        self.surplus = self.surplus.min(self.given() - self.gained()?);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.draw_works(canvas);
        if let Ok(pose) = self.world.scene.body_pose(self.wheel) {
            self.draw_wheel(canvas, pose);
        }
        let water = &self.fluid.water;
        water::draw_water(canvas, &LOOK, &water.positions, &water.velocities);
        let given = self.given();
        canvas.text(format!(
            "wheel           {:5.1} rpm",
            self.speed.abs() * 60.0 / TAU
        ));
        canvas.text(format!(
            "brake power     {:5.1} W",
            BRAKE * self.speed * self.speed
        ));
        canvas.text(format!("water gave up   {given:5.0} J"));
        canvas.text(format!("brake took out  {:5.0} J", self.braked));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.fluid.water.finite() && rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let efficiency = 100.0 * self.braked / self.given();
        let gained = self.gained().unwrap_or(f64::NAN);
        let water = &self.fluid.water;
        let below = water
            .positions
            .iter()
            .filter(|p| point(**p).y < TANK[2] - 0.05)
            .count();
        vec![
            Check::at_least(
                "least surplus of water energy over work out",
                self.surplus,
                0.0,
                "J",
            ),
            Check::at_most("brake work over the water's energy", efficiency, 100.0, "%"),
            Check::at_least("brake work over the water's energy", efficiency, 10.0, "%"),
            Check::within(
                "shaft work off the wheel's energy and brake work",
                100.0 * (self.shaft / gained - 1.0),
                2.0,
                "%",
            ),
            Check::within(
                "header tank level off its water's volume",
                1e3 * (self.header.iter().sum::<f64>() / self.header.len() as f64),
                0.5e3 * f64::from(S),
                "mm",
            ),
            Check::at_most("hinge opens", 1e3 * self.slip, 1.0, "mm"),
            Check::at_least(
                "water through the wheel",
                100.0 * below as f64 / water.positions.len() as f64,
                50.0,
                "%",
            ),
            Check::at_most(
                "particles outside the box",
                water.outside(MIN, MAX, S) as f64,
                0.0,
                "",
            ),
            self.fluid.check(),
        ]
    }
}
