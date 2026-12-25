use crate::harness::prelude::*;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::{Heightfield, JointTargetMode};
use molla_solvers::wheel_forces::WheelDesc;
use molla_vehicle::BrushTire;
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "vehicle_terrain",
    about: "Four-wheeled car with steered front wheels and driven rear wheels circling over rolling terrain (WheelForces, brush tyres).",
    look_for: "the car drives a steady circle at about 2 m/s, the body pitching and rolling over the bumps while all four tyres keep touching the ground.",
    view: View::Orbit {
        start: camera([0.0, 0.0, 0.0], 8.5, 0.6, 0.5),
        rate: 0.12,
    },
    seconds: 10.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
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
    Ok(Box::new(Vehicle {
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
    }))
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
        let field = &self.field;
        for j in 0..field.nz - 1 {
            for i in 0..field.nx - 1 {
                let Some(cells) = field.cell_triangles(i, j) else {
                    continue;
                };
                for t in cells {
                    let h = (t[0].y + t[1].y + t[2].y) / 3.0;
                    let shade = palette::mix(
                        palette::mix(palette::LIME, palette::GRAPHITE, 0.7),
                        palette::mix(palette::SAND, palette::GRAPHITE, 0.5),
                        (h - 0.05) / 0.5,
                    );
                    canvas.sheet(t, shade);
                }
            }
        }
        let chassis = self.pose(self.chassis);
        canvas.focus = Some(chassis.position);
        canvas.cuboid(chassis, CHASSIS_HALF, palette::CORAL);
        canvas.cuboid(
            chassis.compose(&Transform::from_translation(Vec3::new(
                -0.15,
                CHASSIS_HALF.y + 0.14,
                0.0,
            ))),
            Vec3::new(0.5, 0.14, 0.45),
            palette::mix(palette::CORAL, palette::IVORY, 0.35),
        );
        for wheel in &self.wheels {
            let pose = self.pose(wheel.body);
            let axle = pose.rotation * Vec3::Z * 0.11;
            canvas.cylinder(
                pose.position - axle,
                pose.position + axle,
                RADIUS,
                palette::GRAPHITE,
            );
            let spoke = pose.rotation * Vec3::X * (RADIUS * 0.8);
            canvas.cylinder(
                pose.position - spoke + axle * 1.05,
                pose.position + spoke + axle * 1.05,
                0.04,
                palette::STEEL,
            );
            let strut = self.pose(wheel.strut);
            let top = strut.position.with_y(chassis.position.y) - axle * 1.6;
            canvas.cylinder(strut.position - axle * 1.6, top, 0.045, palette::AMBER);
        }
        let speed = self
            .world
            .scene
            .body_velocity(self.chassis)
            .map_or(f64::NAN, |v| v.linear.length());
        let gaps = self.tyre_gaps();
        canvas.text(format!("speed            {speed:6.2} m/s"));
        canvas.text(format!("distance driven  {:6.2} m", self.travelled));
        canvas.text(format!(
            "tyre gaps (mm)   {:6.1} {:6.1} {:6.1} {:6.1}",
            gaps[0] * 1e3,
            gaps[1] * 1e3,
            gaps[2] * 1e3,
            gaps[3] * 1e3
        ));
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
