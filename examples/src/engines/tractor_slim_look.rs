//! The open diesel tractor of the engine scenes, drawn from its bodies and its engine.

use super::cutaway::{self, Stand};
use crate::harness::car::Machine;
use crate::harness::prelude::*;
use molla_combustion::EngineState;
use molla_solvers::vehicle::Powertrain;
use molla_vehicle::{EngineModel, EngineRun};
use std::f64::consts::{FRAC_PI_2, TAU};

pub struct TractorLook<'a> {
    pub world: &'a RigidWorld,
    pub tractor: &'a Machine,
    /// Angle of the shafts behind the gearbox (rad).
    pub turned: f64,
    /// Direction from the engine to the camera.
    pub eye: Vec3,
    /// Angle of the first lug of each wheel (rad).
    pub phases: [f64; 4],
}

pub fn train(tractor: &Machine) -> Result<&Powertrain> {
    let train = tractor.vehicle.powertrain.as_ref();
    Ok(train.ok_or("the tractor has no engine")?)
}

pub fn gas(tractor: &Machine) -> Result<&EngineState> {
    match &train(tractor)?.state.engine {
        EngineRun::Cylinders(state) => Ok(state),
        _ => Err("the engine has no cylinders".into()),
    }
}

impl TractorLook<'_> {
    /// Open frame, engine, gears and axles, each part in the colour of its bar in the panel.
    pub fn draw(&self, canvas: &mut Canvas) -> Result<()> {
        const HIGH: f64 = 1.02;
        let pose = self.tractor.pose(self.world);
        let machine = &self.tractor.spec;
        let base = Vec3::new(machine.com_ahead, machine.com_height, 0.0);
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z) - base);
        let bar = |canvas: &mut Canvas, a: [f64; 3], b: [f64; 3], r: f64| {
            let [a, b] = [a, b].map(|[x, y, z]| at(x, y, z));
            canvas.cylinder(a, b, r, palette::SKY);
            canvas.ball(a, r, palette::SKY);
            canvas.ball(b, r, palette::SKY);
        };
        for side in [-1.0, 1.0] {
            let z = 0.34 * side;
            bar(canvas, [-0.6, 0.72, z], [3.45, 0.72, z], 0.05);
            bar(canvas, [3.45, 0.72, z], [3.45, 1.55, z], 0.035);
            bar(canvas, [3.45, 1.55, z], [1.45, 1.70, z], 0.035);
            bar(canvas, [1.45, 1.70, z], [1.45, 0.72, z], 0.035);
            let z = 0.62 * side;
            for (x, foot) in [(-0.45, 1.05), (1.0, 0.95)] {
                bar(canvas, [x, foot, z], [x, 2.55, 0.92 * z], 0.035);
            }
            bar(
                canvas,
                [-0.45, 2.55, 0.92 * z],
                [1.0, 2.55, 0.92 * z],
                0.035,
            );
            bar(canvas, [-0.45, 1.05, z], [1.0, 0.95, z], 0.035);
        }
        for [x, y, z] in [
            [3.45, 0.72, 0.34],
            [3.45, 1.55, 0.34],
            [1.45, 1.70, 0.34],
            [-0.6, 0.72, 0.34],
            [-0.45, 2.55, 0.57],
            [1.0, 2.55, 0.57],
            [1.0, 0.95, 0.62],
            [-0.45, 1.05, 0.62],
        ] {
            bar(canvas, [x, y, -z], [x, y, z], 0.035);
        }
        let block = |canvas: &mut Canvas, middle: [f64; 3], half: [f64; 3], colour| {
            let [x, y, z] = middle;
            let half = Vec3::new(half[0], half[1], half[2]);
            canvas.cuboid(Transform::new(at(x, y, z), pose.rotation), half, colour);
        };
        block(
            canvas,
            [0.15, 1.28, 0.0],
            [0.24, 0.05, 0.24],
            palette::VIOLET,
        );
        block(
            canvas,
            [-0.08, 1.55, 0.0],
            [0.04, 0.26, 0.24],
            palette::VIOLET,
        );
        let train = train(self.tractor)?;
        if let EngineModel::Cylinders(engine) = &train.driveline.engine {
            let stand = Stand {
                at: at(2.55, HIGH, 0.0),
                turn: pose.rotation * Quat::from_rotation_y(FRAC_PI_2),
                legs: 0.0,
                scale: 1.6,
                eye: self.eye,
                colour: palette::STEEL,
                pistons: palette::AMBER,
                shaft: palette::LIME,
                wheel: 0.19,
            };
            cutaway::whole(canvas, engine, gas(self.tractor)?, &stand);
        }
        let shaft = |canvas: &mut Canvas, a: [f64; 2], b: [f64; 2], r: f64, turn: f64, colour| {
            let [a, b] = [a, b].map(|[x, y]| at(x, y, 0.0));
            canvas.rod(a, b, r, 24, colour);
            let along = (b - a).normalize();
            for share in [0.12, 0.88] {
                for k in 0..2 {
                    let turn =
                        Quat::from_axis_angle(along, turn + 0.5 * TAU * k as f64) * pose.rotation;
                    let mark = a.lerp(b, share) + turn * Vec3::Y * (1.3 * r);
                    canvas.cuboid(
                        Transform::new(mark, turn),
                        Vec3::new(0.05, 0.5 * r, 0.8 * r),
                        palette::GRAPHITE,
                    );
                }
            }
        };
        let crank = gas(self.tractor)?.angle;
        shaft(
            canvas,
            [2.02, HIGH],
            [1.25, HIGH],
            0.05,
            crank,
            palette::LIME,
        );
        block(
            canvas,
            [0.92, 0.95, 0.0],
            [0.34, 0.20, 0.20],
            palette::VIOLET,
        );
        shaft(
            canvas,
            [0.58, 0.80],
            [0.15, 0.76],
            0.05,
            self.turned,
            palette::TEAL,
        );
        shaft(
            canvas,
            [1.26, 0.80],
            [2.68, 0.68],
            0.04,
            self.turned,
            palette::TEAL,
        );
        for (x, r, high) in [
            (0.0, 0.19, machine.radius),
            (machine.wheelbase, 0.15, machine.wheel_radius(true)),
        ] {
            canvas.ball(at(x, high, 0.0), r, palette::TEAL);
            let end = 0.5 * machine.track - 0.2;
            canvas.rod(at(x, high, -end), at(x, high, end), 0.06, 24, palette::TEAL);
        }
        self.draw_wheels(canvas);
        Ok(())
    }

    /// Tyres with slanting lugs and a rim whose spokes show how fast they turn.
    fn draw_wheels(&self, canvas: &mut Canvas) {
        let spec = &self.tractor.spec;
        for (wheel, phase) in self.tractor.vehicle.wheels.iter().zip(self.phases) {
            let Ok(w) = self.world.scene.body_pose(wheel.body) else {
                continue;
            };
            let r = spec.wheel_radius(wheel.steer.is_some());
            let half = 0.5 * spec.width * (r / spec.radius).sqrt();
            let across = w.rotation * Vec3::Z;
            let disc = |canvas: &mut Canvas, out: f64, radius: f64, colour| {
                let end = across * (half * out);
                canvas.rod(w.position - end, w.position + end, radius, 48, colour);
            };
            disc(canvas, 0.94, 0.94 * r, palette::GRAPHITE);
            disc(canvas, 0.98, 0.60 * r, palette::IVORY);
            disc(canvas, 1.06, 0.14 * r, palette::TEAL);
            let lugs = 18;
            for i in 0..2 * lugs {
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                let turn = Quat::from_rotation_z(phase + 0.5 * TAU * i as f64 / lugs as f64);
                let slant = turn * Quat::from_rotation_x(0.6 * side);
                let at = turn * Vec3::X * (0.955 * r) + Vec3::Z * (0.48 * half * side);
                let bar = Transform::new(w.position + w.rotation * at, w.rotation * slant);
                let size = Vec3::new(0.045 * r, 0.032 * r, 0.52 * half);
                canvas.cuboid(bar, size, palette::GRAPHITE);
            }
            for side in [-1.0, 1.0] {
                for i in 0..6 {
                    let a = TAU * i as f64 / 6.0;
                    let at = |d: f64| {
                        let out = Vec3::new(d * a.cos(), d * a.sin(), 0.99 * half * side);
                        w.position + w.rotation * out
                    };
                    canvas.cylinder(at(0.1 * r), at(0.56 * r), 0.04 * r, palette::TEAL);
                }
            }
        }
    }
}
