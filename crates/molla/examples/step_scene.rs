//! Build a small rigid scene through the prelude, step it on the CPU and read
//! its sensors: a 1 m pendulum swinging from a fixed pivot and a 2 kg box
//! dropped onto the ground.
//!
//! ```bash
//! cargo run -p molla --example step_scene
//! ```
//!
//! Readings per row: hinge angle and rate, the bob's gyro and inertial-unit
//! pitch, the hinge reaction on the bob against the analytic rod force, the
//! box height, its accelerometer and the support force from its contacts.

use molla::prelude::*;

pub const DT: Real = 1.0 / 240.0;
pub const GRAVITY: Real = 9.81;
pub const PIVOT: Vec3 = Vec3::new(0.0, 0.0, 2.0);
pub const LENGTH: Real = 1.0;
pub const BOB_RADIUS: Real = 0.05;
pub const BOB_MASS: Real = 1.0;
pub const SWING: Real = 0.3;
pub const BOX_HALF: Real = 0.2;
pub const BOX_MASS: Real = 2.0;
pub const BOX_START: Vec3 = Vec3::new(0.0, 1.0, 0.6);

pub struct StepScene {
    pub world: RigidWorld,
    pub hinge: JointHandle,
    pub bob: BodyHandle,
    pub block: BodyHandle,
    pub bob_imu: ImuId,
    pub block_imu: ImuId,
    pub support: TouchSensor,
    pub time: Real,
}

/// One row of readings after a step.
pub struct Sample {
    pub time: Real,
    pub angle: Real,
    pub rate: Real,
    pub bob_position: Vec3,
    pub bob_gyro: Vec3,
    pub bob_specific_force: Vec3,
    pub bob_pitch: Real,
    /// Hinge reaction on the bob in world axes; none before the first step.
    pub rod_force: Option<Vec3>,
    pub block_position: Vec3,
    pub block_specific_force: Vec3,
    pub block_support: TouchReading,
}

fn solid_ball(mass: Real, radius: Real) -> MassProperties {
    MassProperties {
        mass,
        local_com: Vec3::ZERO,
        inertia: Mat3::from_diagonal(Vec3::splat(0.4 * mass * radius * radius)),
    }
}

fn solid_cube(mass: Real, half: Real) -> MassProperties {
    MassProperties {
        mass,
        local_com: Vec3::ZERO,
        inertia: Mat3::from_diagonal(Vec3::splat(2.0 / 3.0 * mass * half * half)),
    }
}

/// Noise-free IMU at the body origin, sampled every step.
fn ideal_imu(body: BodyHandle) -> ImuSpec {
    ImuSpec {
        body,
        mount_frame: Transform::IDENTITY,
        sample_rate_hz: 0.0,
        latency_s: 0.0,
        gyro_bias_init: Vec3::ZERO,
        gyro_arw: 0.0,
        gyro_rrw: 0.0,
        gyro_quantization: 0.0,
        accel_bias_init: Vec3::ZERO,
        accel_vrw: 0.0,
        accel_rrw: 0.0,
        seed: 0,
    }
}

pub fn build() -> Result<StepScene> {
    let mut builder = RigidSceneBuilder::new();
    builder.set_gravity(Vec3::new(0.0, 0.0, -GRAVITY))?;

    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 5.0, 0.5),
    });
    ground.pose = Transform::from_translation(Vec3::new(0.0, 0.0, -0.5));
    builder.insert_collider(ground)?;

    let tilt = Quat::from_rotation_y(SWING);
    let bob = builder.insert_body(BodyDesc {
        params: BodyParams::new()
            .with_pose(Transform::new(PIVOT + tilt * Vec3::new(0.0, 0.0, -LENGTH), tilt)),
        additional_mass: Some(solid_ball(BOB_MASS, BOB_RADIUS)),
        ..BodyDesc::default()
    })?;
    builder.insert_collider(ColliderDesc {
        parent: Some(bob),
        ..ColliderDesc::new(ColliderGeometry::Ball { radius: BOB_RADIUS })
    })?;
    let hinge = builder.insert_joint(JointDesc {
        parent: None,
        child: bob,
        kind: JointType::Revolute,
        frame_parent: Transform::from_translation(PIVOT),
        frame_child: Transform::from_translation(Vec3::new(0.0, 0.0, LENGTH)),
        axis: Vec3::Y,
    })?;

    let block = builder.insert_body(BodyDesc {
        params: BodyParams::new().with_position(BOX_START),
        additional_mass: Some(solid_cube(BOX_MASS, BOX_HALF)),
        ..BodyDesc::default()
    })?;
    builder.insert_collider(ColliderDesc {
        parent: Some(block),
        ..ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::splat(BOX_HALF),
        })
    })?;

    let mut world = RigidWorld::from_scene(builder.build()?)?;
    world.set_reaction_readout(true)?;
    let bob_imu = world
        .devices
        .space_sensors
        .insert_imu(&world.scene, ideal_imu(bob))?;
    let block_imu = world
        .devices
        .space_sensors
        .insert_imu(&world.scene, ideal_imu(block))?;
    let block_id = world
        .scene
        .body_index(block)
        .ok_or_else(|| Error::Build("box has no body index".into()))?;
    Ok(StepScene {
        world,
        hinge,
        bob,
        block,
        bob_imu,
        block_imu,
        support: TouchSensor::new(block_id, TouchKind::Force3d),
        time: 0.0,
    })
}

impl StepScene {
    pub fn step(&mut self) -> Result<()> {
        self.world.step(DT)?;
        self.time += DT;
        Ok(())
    }

    /// Frame-mean contact force on each body, from every substep sample.
    fn contact_forces(&self) -> Vec<ContactForceSample> {
        let mut forces = Vec::new();
        for pair in self.world.contact_pairs() {
            for point in &pair.points {
                let force = point.force_on_b * (point.sample_dt / DT);
                for (body, sign) in point.bodies.into_iter().zip([-1.0, 1.0]) {
                    let Some(body) = body else { continue };
                    forces.push(ContactForceSample {
                        body,
                        point: point.point,
                        force: force * sign,
                    });
                }
            }
        }
        forces
    }

    pub fn sample(&self) -> Result<Sample> {
        let scene = &self.world.scene;
        let joint = scene
            .joint_index(self.hinge)
            .ok_or_else(|| Error::Build("hinge has no joint index".into()))?
            .index();
        let coordinate = scene.model().joint_coord_offset.host()?[joint] as usize;
        let dof = scene.model().joint_dof_offset.host()?[joint] as usize;
        let sensors = &self.world.devices.space_sensors;
        let bob_imu = sensors.imu_reading(self.bob_imu).unwrap_or_default();
        let block_imu = sensors.imu_reading(self.block_imu).unwrap_or_default();
        let bob_pose = scene.body_pose(self.bob)?;
        let block_pose = scene.body_pose(self.block)?;
        let rod_force = self
            .world
            .joint_reaction(self.hinge)
            .map(|reaction| reaction.child.linear);
        Ok(Sample {
            time: self.time,
            angle: scene.state().joint_q.host()?[coordinate],
            rate: scene.state().joint_qd.host()?[dof],
            bob_position: bob_pose.position,
            bob_gyro: bob_imu.angular_velocity,
            bob_specific_force: bob_imu.specific_force,
            bob_pitch: inertial_unit(&WorldFrame::Z_UP_Y_NORTH, bob_pose.rotation).pitch,
            rod_force,
            block_position: block_pose.position,
            block_specific_force: block_imu.specific_force,
            block_support: self
                .support
                .sample(block_pose.rotation, &self.contact_forces()),
        })
    }

    /// Bob inertia about the pivot axis.
    pub fn pivot_inertia(&self) -> Result<Real> {
        let mass = self.world.scene.body_mass_properties(self.bob)?;
        Ok(mass.inertia.y_axis.y + mass.mass * LENGTH * LENGTH)
    }
}

fn agm(mut a: Real, mut b: Real) -> Real {
    while (a - b).abs() > 1e-15 * a {
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    a
}

/// Exact period of a physical pendulum released from rest at `amplitude`.
pub fn analytic_period(pivot_inertia: Real, mass: Real, amplitude: Real) -> Real {
    let small = std::f64::consts::TAU * (pivot_inertia / (mass * GRAVITY * LENGTH)).sqrt();
    small / agm(1.0, (0.5 * amplitude).cos())
}

/// Rod force along the bob-to-pivot direction for the given angle and rate.
pub fn analytic_rod_force(angle: Real, rate: Real) -> Real {
    BOB_MASS * (GRAVITY * angle.cos() + LENGTH * rate * rate)
}

/// Times at which the hinge angle crosses zero going up, linearly interpolated.
pub fn upward_crossings(samples: &[Sample]) -> Vec<Real> {
    samples
        .windows(2)
        .filter(|w| w[0].angle < 0.0 && w[1].angle >= 0.0)
        .map(|w| w[0].time + (w[1].time - w[0].time) * w[0].angle / (w[0].angle - w[1].angle))
        .collect()
}

/// Mean spacing between successive crossings.
pub fn mean_period(crossings: &[Real]) -> Option<Real> {
    let n = crossings.len().checked_sub(1).filter(|&n| n > 0)?;
    Some((crossings[n] - crossings[0]) / n as Real)
}

/// Readings before the first step and after each step for `seconds`.
pub fn run(seconds: Real) -> Result<(StepScene, Vec<Sample>)> {
    let mut scene = build()?;
    let steps = (seconds / DT).round() as usize;
    let mut samples = Vec::with_capacity(steps + 1);
    samples.push(scene.sample()?);
    for _ in 0..steps {
        scene.step()?;
        samples.push(scene.sample()?);
    }
    Ok((scene, samples))
}

fn main() -> Result<()> {
    let (scene, samples) = run(6.0)?;
    println!("molla step_scene: CPU RigidWorld at {:.0} Hz, gravity -Z", 1.0 / DT);
    println!(
        "pendulum: {LENGTH} m to the bob, {BOB_MASS} kg, released at {SWING} rad; \
         box: {BOX_MASS} kg, {} m cube, dropped from z = {} m",
        2.0 * BOX_HALF,
        BOX_START.z
    );
    println!();
    println!(
        "  t s | hinge rad  rate rad/s | gyro_y rad/s  pitch rad | rod N  analytic N \
         | box z m  accel_z m/s2  support N"
    );
    let every = (0.25 / DT).round() as usize;
    for s in samples.iter().step_by(every) {
        let rod = s
            .rod_force
            .map_or_else(|| "-".to_string(), |f| format!("{:.3}", f.length()));
        println!(
            "{:5.2} | {:9.4} {:10.4}  | {:12.4} {:10.4} | {:>6} {:10.3} | {:7.4} {:13.3} {:10.3}",
            s.time,
            s.angle,
            s.rate,
            s.bob_gyro.y,
            s.bob_pitch,
            rod,
            analytic_rod_force(s.angle, s.rate),
            s.block_position.z,
            s.block_specific_force.z,
            s.block_support.force,
        );
    }

    let last = samples.last().expect("run keeps the initial sample");
    let inertia = scene.pivot_inertia()?;
    let expected = analytic_period(inertia, BOB_MASS, SWING);
    let crossings = upward_crossings(&samples);
    let block_mass = scene.world.scene.body_mass_properties(scene.block)?.mass;
    println!();
    match mean_period(&crossings) {
        Some(period) => println!(
            "pendulum period: measured {period:.5} s over {} swings, analytic {expected:.5} s \
             ({:+.3} %)",
            crossings.len() - 1,
            100.0 * (period - expected) / expected
        ),
        None => println!("pendulum period: fewer than two upward zero crossings"),
    }
    println!(
        "resting box: accelerometer z {:.4} m/s^2 (g = {GRAVITY}), support force {:.3} N \
         from {} substep contact samples (m g = {:.3} N), height {:.4} m (half size {BOX_HALF})",
        last.block_specific_force.z,
        last.block_support.force,
        last.block_support.contacts,
        block_mass * GRAVITY,
        last.block_position.z,
    );
    Ok(())
}
