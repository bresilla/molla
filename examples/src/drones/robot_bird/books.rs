//! Energy of the bird: in still air and water it may only fall, but for the work of the motor.

use super::bird::{self, Bird, TWIST_SPRING};
use crate::harness::prelude::*;
use molla_solvers::devices::FlapDriveSpec;
use std::f64::consts::PI;

const GRAVITY: f64 = 9.81;
const WATER: f64 = 1000.0;

/// Work of the motor and of buoyancy so far, and how far the energy has risen without them (J).
pub struct Books {
    spec: FlapDriveSpec,
    given: f64,
    least: f64,
    speed: f64,
    pub risen: f64,
}

impl Books {
    pub fn new(spec: FlapDriveSpec) -> Self {
        Self {
            spec,
            given: 0.0,
            least: f64::INFINITY,
            speed: 0.0,
            risen: 0.0,
        }
    }

    pub fn enter(&mut self, world: &RigidWorld, bird: &Bird, dt: f64) -> Result<()> {
        let drive = bird.drive(world);
        let torque = self.spec.torque_constant * self.spec.gear * self.spec.gear_efficiency;
        self.given += torque * drive.current * 0.5 * (drive.speed + self.speed) * dt;
        self.speed = drive.speed;
        self.given += lift_power(world, bird)? * dt;
        let now = self.held(world, bird)? - self.given;
        self.risen = self.risen.max(now - self.least);
        self.least = self.least.min(now);
        Ok(())
    }

    /// Kinetic energy with the moved water and the rotor, wake, height and springs (J).
    fn held(&self, world: &RigidWorld, bird: &Bird) -> Result<f64> {
        let model = world.scene.model();
        let mut total = 0.0;
        for body in bird.bodies() {
            let Some(i) = world.scene.body_index(body).map(|i| i.index()) else {
                continue;
            };
            let pose = world.scene.body_pose(body)?;
            let twist = world.scene.body_velocity(body)?;
            let to = pose.rotation.conjugate();
            let own = SpatialVector::new(to * twist.linear, to * twist.angular);
            let mass = model.body_mass.host()?[i];
            let spin = model.body_inertia.host()?[i] * own.angular;
            total += 0.5 * (mass * own.linear.length_squared() + own.angular.dot(spin));
            if let Some(medium) = model.body_medium.get(i) {
                let moved = medium.inertia.mul_sv(own);
                total += 0.5 * (moved.linear.dot(own.linear) + moved.angular.dot(own.angular));
            }
            total += mass * GRAVITY * pose.transform_point(model.body_com.host()?[i]).y;
        }
        let (spec, drive) = (&self.spec, bird.drive(world));
        total += 0.5 * spec.rotor_inertia * (spec.gear * drive.speed).powi(2);
        for (_, reading) in bird
            .strips()
            .into_iter()
            .filter_map(|id| world.devices.immersed.strip(id))
        {
            total += reading.wake;
        }
        for wing in &bird.wings {
            let asked = spec.offset + spec.amplitude * drive.angle.sin();
            let off = asked - bird.angle(world, wing.flap)?;
            total += 0.5 * spec.stiffness * off * off;
            total += 0.5 * TWIST_SPRING * bird.angle(world, wing.twist)?.powi(2);
        }
        Ok(total)
    }
}

/// Power of buoyancy (W).
fn lift_power(world: &RigidWorld, bird: &Bird) -> Result<f64> {
    let parts = &world.devices.immersed;
    let mut total = 0.0;
    for (spec, reading) in bird.strips().into_iter().filter_map(|id| parts.strip(id)) {
        let volume = spec.chord * spec.span * spec.thickness;
        let rise = bird::speed_of(world, spec.body, spec.frame.position)?.y;
        total += reading.wet * WATER * GRAVITY * volume * rise;
    }
    if let Some((spec, reading)) = parts.hull(bird.hull) {
        let axes = spec.shape.semi_axes;
        let volume = 4.0 / 3.0 * PI * axes.x * axes.y * axes.z;
        let rise = bird::speed_of(world, spec.body, spec.pose.position)?.y;
        total += reading.wet * WATER * GRAVITY * volume * rise;
    }
    Ok(total)
}
