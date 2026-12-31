//! Large articulated tractor with eight tyres and an open frame, its joint locked for driving
//! straight. The two tyres at each end of an axle count as one wheel.

use super::cutaway::{self, Stand};
use crate::harness::car::{Machine, MachineSpec, Tyre};
use crate::harness::prelude::*;
use crate::vehicles::tractor_pull::tractor_driveline;
use molla_combustion::{
    CombustionEngine, Crankshaft, EngineState, MovingMasses, Slider, Waves, layouts,
};
use molla_solvers::vehicle::Powertrain;
use molla_vehicle::{
    Clutch, Coupling, DiffNode, Differential, Driveline, EngineModel, EngineRun, Gearbox, Output,
    Powershift,
};
use std::f64::consts::{FRAC_PI_2, TAU};

/// Mass with all ballast (kg), its share on the front axle, and the wheelbase (m).
const MASS: f64 = 29_900.0;
const FRONT: f64 = 0.55;
const WHEELBASE: f64 = 3.91;
const RADIUS: f64 = 1.0;
/// Two tyres with their rims, discs and water (kg, kg m^2).
const PAIR: f64 = 900.0;
const PAIR_INERTIA: f64 = 500.0;
/// Middle of the inner and of the outer tyre from the middle of the axle, and their width (m).
const TYRES: [f64; 2] = [0.98, 1.78];
const BROAD: f64 = 0.71;
/// Turns of the engine for one turn of the wheels.
const CRAWLER: f64 = 700.0;
const FINAL: f64 = 18.0;
/// Hitch from the point on the ground below the rear axle.
pub const HITCH: Vec3 = Vec3::new(-1.4, 0.6, 0.0);

pub fn spec(tyre: Tyre) -> MachineSpec {
    let chassis = MASS - 4.0 * PAIR;
    let ahead = WHEELBASE * (MASS * FRONT - 2.0 * PAIR) / chassis;
    MachineSpec {
        chassis_mass: chassis,
        body_half: Vec3::new(3.6, 0.7, 0.7),
        cabin: true,
        wheel_mass: PAIR,
        wheel_inertia: PAIR_INERTIA,
        radius: RADIUS,
        front_radius: None,
        width: BROAD,
        wheelbase: WHEELBASE,
        com_ahead: ahead,
        com_height: 1.4,
        track: TYRES[0] + TYRES[1],
        tyre,
        brake_torque: 5.0e4,
    }
}

/// Six cylinders of 12.9 litres together, without a turbocharger.
pub fn engine() -> Result<CombustionEngine> {
    let slider = Slider {
        bore: 0.135,
        stroke: 0.150,
        rod: 0.240,
    };
    let cylinders = layouts::inline_six(0.162);
    let crank = Crankshaft::new(slider, MovingMasses::heavy(&slider), cylinders)?;
    let engine = CombustionEngine::diesel(crank).with_waves(Waves::default());
    engine.validate()?;
    Ok(engine)
}

pub fn driveline() -> Result<Driveline> {
    let axle = |l, r| Output::Diff(Box::new(DiffNode::axle(Differential::Locked, l, r)));
    Ok(Driveline {
        engine: engine()?.into(),
        coupling: Coupling::Powershift(Powershift {
            clutch: Clutch {
                stiffness: 1200.0,
                capacity: 2700.0,
                engage: [90.0, 130.0],
            },
            hold: 0.7,
            swap: 0.15,
            patience: 1.0,
        }),
        gearbox: Gearbox {
            forward: vec![CRAWLER / FINAL],
            final_drive: FINAL,
            ..tractor_driveline().gearbox
        },
        diff: DiffNode::new(Differential::Locked, axle(0, 1), axle(2, 3)),
        ..tractor_driveline()
    })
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

/// What a rope can hit: capsules around frame, bonnet, cab and tyres in the frame of the chassis.
/// The cab counts as closed, as a rope lies in pieces longer than its posts are thick.
pub fn hull(spec: &MachineSpec) -> Vec<(Vec3, Vec3, f64)> {
    let base = Vec3::new(spec.com_ahead, spec.com_height, 0.0);
    let mut out = Vec::new();
    let mut add = |a: [f64; 3], b: [f64; 3], r: f64| {
        let [a, b] = [a, b].map(|[x, y, z]| Vec3::new(x, y, z) - base);
        out.push((a, b, r));
    };
    for side in [-1.0, 1.0] {
        let z = 0.2 * side;
        add([-0.95, 1.35, z], [WHEELBASE + 1.7, 1.35, z], 0.35);
        add([-0.90, 1.65, z], [1.10, 1.75, z], 0.33);
        add([WHEELBASE - 0.1, 2.3, z], [WHEELBASE + 1.7, 2.1, z], 0.35);
        for x in [2.2, 3.0] {
            add([x, 2.0, z], [x, 3.25, z], 0.50);
        }
        for x in [0.0, WHEELBASE] {
            for (ring, r, count) in [(0.82, 0.18, 14), (0.50, 0.25, 8)] {
                for k in 0..count {
                    let (s, c) = (TAU * f64::from(k) / f64::from(count)).sin_cos();
                    let at = |z: f64| [x + ring * c, RADIUS + ring * s, side * z];
                    let edge = TYRES.map(|z| z + (z - 1.38).signum() * (0.5 * BROAD - r));
                    add(at(edge[0]), at(edge[1]), r);
                }
            }
        }
    }
    out
}

/// The tractor as it is drawn.
pub struct GiantLook<'a> {
    pub world: &'a RigidWorld,
    pub tractor: &'a Machine,
    /// Angle of the shafts to the axles (rad).
    pub turned: f64,
    /// Direction from the engine to the camera.
    pub eye: Vec3,
}

impl GiantLook<'_> {
    pub fn draw(&self, canvas: &mut Canvas) -> Result<()> {
        const DECK: f64 = 1.45;
        const HIGH: f64 = 1.75;
        let pose = self.tractor.pose(self.world);
        let machine = &self.tractor.spec;
        let base = Vec3::new(machine.com_ahead, machine.com_height, 0.0);
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z) - base);
        let bar = |canvas: &mut Canvas, a: [f64; 3], b: [f64; 3], r: f64, colour| {
            let [a, b] = [a, b].map(|[x, y, z]| at(x, y, z));
            canvas.cylinder(a, b, r, colour);
            canvas.ball(a, r, colour);
            canvas.ball(b, r, colour);
        };
        let block = |canvas: &mut Canvas, middle: [f64; 3], half: [f64; 3], colour| {
            let [x, y, z] = middle;
            let half = Vec3::new(half[0], half[1], half[2]);
            canvas.cuboid(Transform::new(at(x, y, z), pose.rotation), half, colour);
        };
        let front = WHEELBASE;
        let joint = 1.75;
        for side in [-1.0, 1.0] {
            let z = 0.45 * side;
            // Rear and front half of the frame with the joint between them.
            for (a, b) in [(-1.35, joint - 0.25), (joint + 0.25, front + 2.05)] {
                bar(canvas, [a, 1.02, z], [b, 1.02, z], 0.085, palette::SKY);
                bar(canvas, [a, DECK, z], [b, DECK, z], 0.055, palette::SKY);
                for k in 0..=3 {
                    let x = a + (b - a) * f64::from(k) / 3.0;
                    bar(canvas, [x, 1.02, z], [x, DECK, z], 0.05, palette::SKY);
                }
            }
            // Open bonnet over the engine.
            let nose = front + 2.0;
            let back = front - 0.35;
            bar(canvas, [nose, DECK, z], [nose, 2.45, z], 0.05, palette::SKY);
            bar(canvas, [nose, 2.45, z], [back, 2.75, z], 0.05, palette::SKY);
            bar(canvas, [back, 2.75, z], [back, DECK, z], 0.05, palette::SKY);
            // Cab.
            let z = 0.72 * side;
            for x in [joint + 0.12, front - 0.55] {
                bar(
                    canvas,
                    [x, DECK, z],
                    [x, 3.55, 0.92 * z],
                    0.05,
                    palette::SKY,
                );
            }
            let top = [joint + 0.12, 3.55, 0.92 * z];
            bar(
                canvas,
                top,
                [front - 0.55, 3.55, 0.92 * z],
                0.05,
                palette::SKY,
            );
            let sill = [joint + 0.12, DECK, z];
            bar(canvas, sill, [front - 0.55, DECK, z], 0.05, palette::SKY);
        }
        for ([x, y, z], r) in [
            ([-1.35, 1.02, 0.45], 0.085),
            ([joint - 0.25, 1.02, 0.45], 0.085),
            ([joint + 0.25, 1.02, 0.45], 0.085),
            ([front + 2.05, 1.02, 0.45], 0.085),
            ([front + 2.0, 2.45, 0.45], 0.05),
            ([front - 0.35, 2.75, 0.45], 0.05),
            ([joint + 0.12, 3.55, 0.66], 0.05),
            ([front - 0.55, 3.55, 0.66], 0.05),
        ] {
            bar(canvas, [x, y, -z], [x, y, z], r, palette::SKY);
        }
        let roof = [0.5 * (joint + front - 0.43), 3.62, 0.0];
        block(canvas, roof, [0.95, 0.05, 0.74], palette::CORAL);
        block(
            canvas,
            [joint + 0.75, 1.75, 0.0],
            [0.28, 0.06, 0.28],
            palette::VIOLET,
        );
        block(
            canvas,
            [joint + 0.50, 2.08, 0.0],
            [0.05, 0.32, 0.28],
            palette::VIOLET,
        );
        // The joint between the halves.
        for y in [1.02, DECK] {
            bar(
                canvas,
                [joint - 0.25, y, 0.0],
                [joint + 0.25, y, 0.0],
                0.10,
                palette::CORAL,
            );
        }
        canvas.rod(
            at(joint, 0.86, 0.0),
            at(joint, 1.60, 0.0),
            0.12,
            32,
            palette::GRAPHITE,
        );
        // Fuel tank behind the joint, and the ballast on nose and tail.
        block(
            canvas,
            [0.55, 1.78, 0.0],
            [0.60, 0.30, 0.42],
            palette::CORAL,
        );
        for k in -5..=5 {
            let z = 0.105 * f64::from(k);
            block(
                canvas,
                [front + 2.32, 1.12, z],
                [0.24, 0.32, 0.045],
                palette::VIOLET,
            );
        }
        block(
            canvas,
            [-0.95, 1.70, 0.0],
            [0.30, 0.22, 0.52],
            palette::VIOLET,
        );
        let train = train(self.tractor)?;
        if let EngineModel::Cylinders(engine) = &train.driveline.engine {
            let stand = Stand {
                at: at(front + 0.85, HIGH, 0.0),
                turn: pose.rotation * Quat::from_rotation_y(FRAC_PI_2),
                legs: 0.0,
                scale: 1.45,
                eye: self.eye,
                colour: palette::STEEL,
                pistons: palette::AMBER,
                shaft: palette::LIME,
                wheel: 0.24,
            };
            cutaway::whole(canvas, engine, gas(self.tractor)?, &stand);
        }
        let shaft = |canvas: &mut Canvas, a: [f64; 2], b: [f64; 2], r: f64, turn: f64, colour| {
            let [a, b] = [a, b].map(|[x, y]| at(x, y, 0.0));
            canvas.rod(a, b, r, 24, colour);
            let along = (b - a).normalize();
            for share in [0.15, 0.85] {
                for k in 0..2 {
                    let turn = Quat::from_axis_angle(along, turn + 0.5 * TAU * f64::from(k))
                        * pose.rotation;
                    let mark = a.lerp(b, share) + turn * Vec3::Y * (1.3 * r);
                    let half = Vec3::new(0.07, 0.5 * r, 0.8 * r);
                    canvas.cuboid(Transform::new(mark, turn), half, palette::GRAPHITE);
                }
            }
        };
        let crank = gas(self.tractor)?.angle;
        shaft(
            canvas,
            [front, HIGH],
            [2.75, 1.50],
            0.07,
            crank,
            palette::LIME,
        );
        block(
            canvas,
            [2.45, 1.30, 0.0],
            [0.32, 0.32, 0.30],
            palette::VIOLET,
        );
        shaft(
            canvas,
            [2.12, 1.10],
            [0.2, 1.0],
            0.07,
            self.turned,
            palette::TEAL,
        );
        shaft(
            canvas,
            [2.78, 1.10],
            [front - 0.2, 1.0],
            0.07,
            self.turned,
            palette::TEAL,
        );
        for x in [0.0, front] {
            canvas.ball(at(x, 1.0, 0.0), 0.30, palette::TEAL);
            let end = TYRES[1];
            canvas.rod(at(x, 1.0, -end), at(x, 1.0, end), 0.11, 24, palette::TEAL);
        }
        let hook = [HITCH.x, HITCH.y, 0.0];
        for z in [-0.45, 0.45] {
            bar(canvas, hook, [-1.35, 1.02, z], 0.06, palette::SKY);
            bar(canvas, hook, [-0.4, 1.02, z], 0.06, palette::SKY);
        }
        canvas.ball(at(HITCH.x, HITCH.y, 0.0), 0.12, palette::CORAL);
        self.wheels(canvas);
        Ok(())
    }

    /// Eight tyres with slanting lugs, and rims whose light spokes show how fast they turn.
    fn wheels(&self, canvas: &mut Canvas) {
        const PHASES: [f64; 4] = [0.05, 0.21, 0.13, 0.29];
        let r = RADIUS;
        let half = 0.5 * BROAD;
        for (wheel, phase) in self.tractor.vehicle.wheels.iter().zip(PHASES) {
            let Ok(w) = self.world.scene.body_pose(wheel.body) else {
                continue;
            };
            let centre = 0.5 * (TYRES[0] + TYRES[1]);
            let out = if self
                .tractor
                .pose(self.world)
                .inverse_transform_point(w.position)
                .z
                < 0.0
            {
                -1.0
            } else {
                1.0
            };
            for (k, place) in TYRES.into_iter().enumerate() {
                let middle = Vec3::Z * (out * (place - centre));
                let at = |x: f64, y: f64, z: f64| {
                    w.position + w.rotation * (middle + Vec3::new(x, y, z))
                };
                let disc = |canvas: &mut Canvas, wide: f64, radius: f64, colour| {
                    let z = half * wide;
                    canvas.rod(at(0.0, 0.0, -z), at(0.0, 0.0, z), radius, 56, colour);
                };
                disc(canvas, 0.94, 0.94 * r, palette::GRAPHITE);
                disc(canvas, 0.98, 0.58 * r, palette::CORAL);
                disc(canvas, 1.05, 0.16 * r, palette::TEAL);
                let lugs = 22;
                let phase = phase + 0.09 * k as f64;
                for i in 0..2 * lugs {
                    let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                    let turn = Quat::from_rotation_z(phase + 0.5 * TAU * i as f64 / lugs as f64);
                    let slant = turn * Quat::from_rotation_x(0.6 * side);
                    let p = turn * Vec3::X * (0.955 * r) + Vec3::Z * (0.48 * half * side);
                    let bar = Transform::new(at(p.x, p.y, p.z), w.rotation * slant);
                    let size = Vec3::new(0.045 * r, 0.030 * r, 0.52 * half);
                    canvas.cuboid(bar, size, palette::GRAPHITE);
                }
                for side in [-1.0, 1.0] {
                    for i in 0..6 {
                        let (s, c) = (TAU * f64::from(i) / 6.0).sin_cos();
                        let z = 0.99 * half * side;
                        let [a, b] = [0.12 * r, 0.54 * r].map(|d| at(d * c, d * s, z));
                        canvas.cylinder(a, b, 0.045 * r, palette::IVORY);
                    }
                }
            }
        }
    }
}
