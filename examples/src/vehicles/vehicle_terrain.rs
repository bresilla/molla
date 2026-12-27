use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::render::video_capture::FPS;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::{Heightfield, JointTargetMode};
use molla_solvers::wheel_forces::WheelDesc;
use molla_vehicle::BrushTire;
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "vehicle_terrain",
    about: "A rear-driven buggy steers a steady circle over rolling ground at 2 m/s.",
    look_for: "the car drives a steady circle at about 2 m/s, the body pitching and rolling over the bumps while all four tyres keep touching the ground.",
    view: View::Fixed(camera([0.0, 0.35, 0.0], 4.3, 0.6, 0.24)),
    seconds: 10.0 - SETTLE,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const RADIUS: f64 = 0.34;
const CHASSIS_HALF: Vec3 = Vec3::new(1.0, 0.16, 0.55);
const CHASSIS_MASS: f64 = 320.0;
const WHEEL_MASS: f64 = 16.0;
const STRUT_MASS: f64 = 6.0;
const KNUCKLE_MASS: f64 = 4.0;
const TOTAL_MASS: f64 = CHASSIS_MASS + 4.0 * (WHEEL_MASS + STRUT_MASS) + 2.0 * KNUCKLE_MASS;
const RIDE_HZ: f64 = 1.6;
const RIDE_DAMPING: f64 = 0.45;
const WHEELBASE: f64 = 1.5;
const TRACK: f64 = 1.36;
const STEER: f64 = 0.3;
const SPEED: f64 = 2.0;
const TERRAIN_SIZE: f64 = 30.0;
const TERRAIN_SAMPLES: usize = 76;
const SUBSTEPS: usize = 8;
const SETTLE: f64 = 1.0;

struct Wheel {
    body: BodyHandle,
    spin: JointHandle,
    strut: BodyHandle,
    driven: bool,
}

struct Vehicle {
    world: RigidWorld,
    field: Heightfield,
    chassis: BodyHandle,
    wheels: Vec<Wheel>,
    travelled: f64,
    last: Vec3,
    deepest: f64,
    sink: (f64, usize),
    lowest_up: f64,
    airborne_frames: usize,
    time: f64,
}

/// Radial tyre stiffness giving a static deflection of 6% of the radius.
fn normal_stiffness() -> f64 {
    TOTAL_MASS * 9.81 / 4.0 / (0.06 * RADIUS)
}

fn terrain(x: f64, z: f64) -> f64 {
    0.3 + 0.16 * (0.55 * x).sin() * (0.45 * z).cos() + 0.07 * (1.3 * x + 0.8 * z).sin()
        - 0.05 * (0.9 * z - 0.4 * x).cos()
}

/// Paint of the ground at height `h`: blue in the hollows to violet on the crests, which lie
/// 0.28 m, the sum of the wave amplitudes, either side of 0.3 m.
fn hill(h: f64) -> Color32 {
    let t = ((h - 0.02) / 0.56).clamp(0.0, 1.0);
    palette::mix(palette::SKY, palette::VIOLET, t)
}

fn field_height(field: &Heightfield, x: f64, z: f64) -> f64 {
    field.height_and_normal(x, z).map_or(f64::NAN, |(h, _)| h)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let n = TERRAIN_SAMPLES;
    let step = TERRAIN_SIZE / (n - 1) as f64;
    let mut heights = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            let x = -TERRAIN_SIZE * 0.5 + i as f64 * step;
            let z = -TERRAIN_SIZE * 0.5 + j as f64 * step;
            heights.push(terrain(x, z));
        }
    }
    let field =
        Heightfield::from_scaled(n, n, heights, Vec3::new(TERRAIN_SIZE, 1.0, TERRAIN_SIZE))?;
    let mut ground =
        molla_sim::runtime::ColliderDesc::new(ColliderGeometry::Heightfield(field.clone()));
    ground.friction = 1.0;
    let ground = world.scene.insert_collider(ground)?;
    world.wheels.register_ground(&world.scene, ground, None)?;

    let radius_of_turn = WHEELBASE / STEER.tan();
    let start = Vec3::new(-WHEELBASE * 0.5, 0.0, radius_of_turn);
    let ride = RADIUS + 0.12;
    let chassis_at = start + Vec3::Y * (field_height(&field, start.x, start.z) + ride + 0.02);
    let chassis = rigid::body(
        &mut world,
        Transform::from_translation(chassis_at),
        CHASSIS_MASS,
        rigid::box_inertia(CHASSIS_MASS, CHASSIS_HALF),
    )?;
    let load = TOTAL_MASS * 9.81 / 4.0;
    let sprung = CHASSIS_MASS * 9.81 / 4.0;
    let spring = CHASSIS_MASS / 4.0 * (std::f64::consts::TAU * RIDE_HZ).powi(2);
    let damper = 2.0 * RIDE_DAMPING * (spring * CHASSIS_MASS / 4.0).sqrt();
    let mut wheels = Vec::new();
    for (front, side) in [(true, 1.0), (true, -1.0), (false, 1.0), (false, -1.0)] {
        let hub = chassis_at
            + Vec3::new(
                if front {
                    WHEELBASE * 0.5
                } else {
                    -WHEELBASE * 0.5
                },
                -0.12,
                side * TRACK * 0.5,
            );
        let strut = rigid::body(
            &mut world,
            Transform::from_translation(hub),
            STRUT_MASS,
            Vec3::splat(0.08),
        )?;
        let travel = rigid::joint(
            &mut world,
            Some(chassis),
            strut,
            JointType::Prismatic,
            hub,
            Vec3::Y,
        )?;
        world.scene.set_joint_motor(
            travel,
            JointAxis::LinX,
            JointMotor {
                mode: JointTargetMode::Position,
                target_position: -sprung / spring,
                stiffness: spring,
                damping: damper,
                ..Default::default()
            },
        )?;
        let carrier = if front {
            let knuckle = rigid::body(
                &mut world,
                Transform::from_translation(hub),
                KNUCKLE_MASS,
                Vec3::splat(0.05),
            )?;
            let steer = rigid::joint(
                &mut world,
                Some(strut),
                knuckle,
                JointType::Revolute,
                hub,
                Vec3::Y,
            )?;
            world.scene.set_joint_motor(
                steer,
                JointAxis::AngX,
                JointMotor {
                    mode: JointTargetMode::Position,
                    target_position: STEER,
                    stiffness: 4000.0,
                    damping: 400.0,
                    ..Default::default()
                },
            )?;
            knuckle
        } else {
            strut
        };
        let wheel = rigid::body(
            &mut world,
            Transform::from_translation(hub),
            WHEEL_MASS,
            Vec3::new(
                0.25 * WHEEL_MASS * RADIUS * RADIUS,
                0.25 * WHEEL_MASS * RADIUS * RADIUS,
                0.5 * WHEEL_MASS * RADIUS * RADIUS,
            ),
        )?;
        let spin = rigid::joint(
            &mut world,
            Some(carrier),
            wheel,
            JointType::Revolute,
            hub,
            -Vec3::Z,
        )?;
        world.wheels.insert(
            &world.scene,
            WheelDesc {
                body: wheel,
                spin_joint: spin,
                heading_body: carrier,
                local_heading: Vec3::X,
                local_hub: Vec3::ZERO,
                spin_sign: 1.0,
                radius: RADIUS,
                normal_stiffness: normal_stiffness(),
                normal_damping: 0.15 * (normal_stiffness() * load / 9.81).sqrt(),
                tire: Arc::new(BrushTire::from_slip_stiffness(
                    RADIUS,
                    load,
                    0.09 * RADIUS,
                    10.0,
                    8.0,
                    1.0,
                )),
            },
        )?;
        wheels.push(Wheel {
            body: wheel,
            spin,
            strut,
            driven: !front,
        });
    }
    let mut scene = Vehicle {
        world,
        field,
        chassis,
        wheels,
        travelled: 0.0,
        last: chassis_at,
        deepest: f64::INFINITY,
        sink: (0.0, 0),
        lowest_up: 1.0,
        airborne_frames: 0,
        time: 0.0,
    };
    let frame = 1.0 / f64::from(FPS);
    while scene.time < SETTLE - 1e-9 {
        scene.step(frame)?;
    }
    Ok(Box::new(scene))
}

impl Vehicle {
    fn pose(&self, b: BodyHandle) -> Transform {
        self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY)
    }

    /// Distance from each tyre disc to the local terrain plane under its hub (m).
    fn tyre_gaps(&self) -> Vec<f64> {
        self.wheels
            .iter()
            .map(|w| {
                let pose = self.pose(w.body);
                let hub = pose.position;
                let Some((h, n)) = self.field.height_and_normal(hub.x, hub.z) else {
                    return f64::NAN;
                };
                let axle = pose.rotation * Vec3::Z;
                let reach = (n - axle * n.dot(axle)).length();
                (hub - Vec3::new(hub.x, h, hub.z)).dot(n) - RADIUS * reach
            })
            .collect()
    }

    fn drive(&mut self) -> Result<()> {
        let speed = self
            .world
            .scene
            .body_velocity(self.chassis)?
            .linear
            .length();
        let load = TOTAL_MASS * 9.81 / 4.0;
        let torque = 0.8 * load * RADIUS;
        let surface = SPEED.min(speed + 0.08 * speed + 0.15);
        for wheel in self.wheels.iter().filter(|w| w.driven) {
            self.world.scene.set_joint_motor(
                wheel.spin,
                JointAxis::AngX,
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    target_velocity: surface / RADIUS,
                    damping: torque / 0.1,
                    max_force: torque,
                    ..Default::default()
                },
            )?;
        }
        Ok(())
    }
}

/// Buggy body: tub, sloping nose, engine cover, two seats and a roll cage.
fn draw_body(canvas: &mut Canvas, pose: Transform) {
    let paint = Color32::from_rgb(228, 74, 52);
    outdoor::block(
        canvas,
        pose,
        Vec3::ZERO,
        CHASSIS_HALF * Vec3::new(0.72, 0.8, 0.86),
        palette::GRAPHITE,
    );
    let nose = [
        [1.05, -0.06],
        [1.05, 0.04],
        [0.42, 0.24],
        [0.3, 0.24],
        [0.3, -0.12],
        [0.9, -0.12],
    ];
    outdoor::prism(canvas, pose, &nose, 0.4, paint);
    let sill = [[0.34, -0.13], [0.34, 0.2], [-0.5, 0.12], [-0.5, -0.13]];
    for z in [-0.46, 0.46] {
        let side = pose.compose(&Transform::from_translation(Vec3::Z * z));
        outdoor::prism(canvas, side, &sill, 0.03, paint);
    }
    let tail = [
        [-0.46, -0.1],
        [-0.46, 0.3],
        [-0.78, 0.24],
        [-1.02, 0.04],
        [-1.02, -0.1],
    ];
    outdoor::prism(canvas, pose, &tail, 0.34, paint);
    for z in [-0.22, 0.22] {
        outdoor::block(
            canvas,
            pose,
            Vec3::new(-0.12, 0.17, z),
            Vec3::new(0.2, 0.05, 0.17),
            palette::STEEL,
        );
        outdoor::block(
            canvas,
            pose,
            Vec3::new(-0.34, 0.38, z),
            Vec3::new(0.05, 0.24, 0.17),
            palette::STEEL,
        );
        canvas.ball(
            pose.transform_point(Vec3::new(1.03, 0.06, 1.25 * z)),
            0.06,
            palette::IVORY,
        );
    }
    let mut tube = |a: [f64; 3], b: [f64; 3]| {
        let [a, b] = [a, b].map(|p| pose.transform_point(Vec3::from_array(p)));
        canvas.capsule(a, b, 0.026, palette::GRAPHITE);
    };
    for z in [-0.44, 0.44] {
        tube([0.36, 0.2, z], [0.06, 0.78, 0.9 * z]);
        tube([0.06, 0.78, 0.9 * z], [-0.46, 0.8, 0.9 * z]);
        tube([-0.46, 0.8, 0.9 * z], [-0.46, 0.1, z]);
        tube([-0.46, 0.8, 0.9 * z], [-0.95, 0.06, 0.7 * z]);
    }
    for (x, y) in [(0.06, 0.78), (-0.46, 0.8)] {
        tube([x, y, -0.4], [x, y, 0.4]);
    }
}

/// Tiled banks from the edges of the terrain down to the floor.
fn draw_banks(canvas: &mut Canvas) {
    let half = 0.5 * TERRAIN_SIZE;
    let step = TERRAIN_SIZE / (TERRAIN_SAMPLES - 1) as f64;
    let top = |x: f64, z: f64| Vec3::new(x, terrain(x, z), z);
    outdoor::tiled(canvas, |canvas| {
        for k in 0..TERRAIN_SAMPLES - 1 {
            let (s, t) = (-half + k as f64 * step, -half + (k + 1) as f64 * step);
            for (p, q) in [
                (top(s, -half), top(t, -half)),
                (top(s, half), top(t, half)),
                (top(-half, s), top(-half, t)),
                (top(half, s), top(half, t)),
            ] {
                canvas.quad(
                    [p, q, q.with_y(0.0), p.with_y(0.0)],
                    Vec3::Y * 0.3,
                    hill(0.5 * (p.y + q.y)),
                );
            }
        }
    });
}

impl Scene for Vehicle {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.drive()?;
            self.world.step(dt / SUBSTEPS as f64)?;
            self.time += dt / SUBSTEPS as f64;
            if self.time > SETTLE {
                let gaps = self.tyre_gaps();
                self.deepest = gaps.iter().copied().fold(self.deepest, f64::min);
                self.sink.0 -= gaps.iter().sum::<f64>() / gaps.len() as f64;
                self.sink.1 += 1;
            }
        }
        let at = self.pose(self.chassis).position;
        self.travelled += (at - self.last).with_y(0.0).length();
        self.last = at;
        let up = self.pose(self.chassis).rotation * Vec3::Y;
        self.lowest_up = self.lowest_up.min(up.y);
        if self.time > SETTLE && self.tyre_gaps().iter().any(|&g| g > 0.05) {
            self.airborne_frames += 1;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let field = &self.field;
        for j in 0..field.nz - 1 {
            for i in 0..field.nx - 1 {
                let Some(cells) = field.cell_triangles(i, j) else {
                    continue;
                };
                for t in cells {
                    let h = (t[0].y + t[1].y + t[2].y) / 3.0;
                    outdoor::slab(canvas, t, hill(h));
                }
            }
        }
        draw_banks(canvas);
        let chassis = self.pose(self.chassis);
        canvas.hero(|canvas| {
            draw_body(canvas, chassis);
            for wheel in &self.wheels {
                let pose = self.pose(wheel.body);
                outdoor::wheel(canvas, pose, RADIUS, 0.22, palette::AMBER);
                outdoor::lugs(canvas, pose, RADIUS - 0.004, 0.22, 18);
                let strut = self.pose(wheel.strut);
                let across = chassis.rotation * Vec3::Z;
                let inner =
                    across * (-0.15 * (pose.position - chassis.position).dot(across).signum());
                let top = strut.position.with_y(chassis.position.y + 0.2) + inner;
                canvas.cylinder(strut.position + inner, top, 0.035, palette::STEEL);
            }
        });
        let speed = self
            .world
            .scene
            .body_velocity(self.chassis)
            .map_or(f64::NAN, |v| v.linear.length());
        let gaps = self.tyre_gaps();
        canvas.text(format!(
            "speed {speed:4.2} m/s   driven {:5.1} m",
            self.travelled
        ));
        canvas.text(format!(
            "gap between tyre and ground (mm)   front {:5.1} {:5.1}   rear {:5.1} {:5.1}",
            gaps[0] * 1e3,
            gaps[1] * 1e3,
            gaps[2] * 1e3,
            gaps[3] * 1e3
        ));
        let View::Fixed(view) = SPEC.view else { return };
        canvas.camera = Some(crate::render::draw::Camera {
            target: chassis.position.with_y(0.45),
            yaw: view.yaw + 0.05 * self.travelled,
            ..view
        });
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
        let static_deflection = TOTAL_MASS * 9.81 / 4.0 / normal_stiffness();
        let mean_sink = self.sink.0 / self.sink.1.max(1) as f64;
        vec![
            Check::at_least(
                "mean tyre sink / (load / vertical stiffness)",
                mean_sink / static_deflection,
                0.95,
                "",
            ),
            Check::at_most(
                "mean tyre sink / (load / vertical stiffness) (upper)",
                mean_sink / static_deflection,
                1.05,
                "",
            ),
            Check::at_least(
                "deepest tyre sink / radius after 1 s",
                100.0 * self.deepest / RADIUS,
                -10.0,
                "%",
            ),
            Check::at_least("distance driven", self.travelled, 12.0, "m"),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.85, ""),
            Check::at_most(
                "frames with a tyre > 5 cm up after 1 s",
                self.airborne_frames as f64,
                15.0,
                "",
            ),
        ]
    }
}
