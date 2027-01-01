//! Skid-steer tracked machines for gallery scenes: a chassis on two rows of
//! road wheels, one sprocket per side driven through
//! `molla_solvers::tracked`, the Coulomb steady-turn reference and drawing.

use super::look::{Canvas, palette};
use super::{Result, car};
use eframe::egui::Color32;
use molla_math::{Mat3, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::track_forces::TrackDesc;
use molla_solvers::tracked::{SteeringDrive, TrackedVehicle};
use molla_vehicle::track::{TrackMaterial, TrackMotor};
use molla_vehicle::{
    Clutch, Coupling, DiffNode, Differential, Driveline, Engine, EngineModel, Gear, Gearbox,
    TorqueCurve,
};

pub const G: f64 = 9.81;

#[derive(Clone, Debug)]
pub struct TrackedSpec {
    pub chassis_mass: f64,
    pub sprocket_mass: f64,
    pub sprocket_inertia: f64,
    pub pitch_radius: f64,
    /// Centre-to-centre distance of the tracks.
    pub tread: f64,
    /// Ground contact length.
    pub length: f64,
    pub rollers: usize,
    pub roller_radius: f64,
    /// Height of the chassis origin above the roller centres.
    pub roller_drop: f64,
    pub mu_long: f64,
    pub mu_lat: f64,
}

impl Default for TrackedSpec {
    fn default() -> Self {
        Self {
            chassis_mass: 5000.0,
            sprocket_mass: 20.0,
            sprocket_inertia: 20.0,
            pitch_radius: 0.35,
            tread: 2.0,
            length: 2.4,
            rollers: 6,
            roller_radius: 0.2,
            roller_drop: 0.6,
            mu_long: 0.8,
            mu_lat: 0.5,
        }
    }
}

impl TrackedSpec {
    pub fn weight(&self) -> f64 {
        (self.chassis_mass + 2.0 * self.sprocket_mass) * G
    }

    /// Road wheel offsets along the track from the machine centre.
    pub fn roller_offsets(&self) -> impl Iterator<Item = f64> + '_ {
        let pitch = self.length / self.rollers as f64;
        (0..self.rollers).map(move |k| -0.5 * self.length + (k as f64 + 0.5) * pitch)
    }

    fn sprocket_offset(&self, side: f64) -> Vec3 {
        Vec3::new(-0.5 * self.length - 0.3, 0.0, -side * 0.5 * self.tread)
    }
}

/// Dozer driveline: governed diesel, clutch, three forward gears and an open differential.
pub fn dozer_driveline() -> Driveline {
    Driveline {
        engine: EngineModel::Curve(Engine {
            curve: TorqueCurve::new(vec![[0.0, 400.0], [130.0, 800.0], [240.0, 650.0]])
                .expect("valid torque curve"),
            inertia: 1.2,
            idle: 85.0,
            redline: 240.0,
            drag: 0.4,
        }),
        coupling: Coupling::Clutch(Clutch {
            stiffness: 400.0,
            capacity: 1600.0,
            engage: [90.0, 130.0],
        }),
        gearbox: Gearbox {
            forward: vec![4.5, 2.8, 1.8],
            reverse: 4.5,
            final_drive: 30.0,
            efficiency: 0.9,
            shift_up: 230.0,
            shift_down: 100.0,
            shift_time: 1.0,
        },
        diff: DiffNode::axle(Differential::Open, 0, 1),
        pto: None,
    }
}

pub struct Tracked {
    pub chassis: BodyHandle,
    pub vehicle: TrackedVehicle,
    pub spec: TrackedSpec,
}

/// Builds a tracked machine heading +X with its centre above `at`; track 0 is the left.
pub fn build(world: &mut RigidWorld, spec: TrackedSpec, at: Vec3, gear: Gear) -> Result<Tracked> {
    let height = spec.roller_radius + spec.roller_drop;
    let origin = at + Vec3::Y * height;
    let lever = spec.sprocket_offset(1.0);
    let com = -lever.with_z(0.0) * (2.0 * spec.sprocket_mass / spec.chassis_mass);
    let chassis = world.scene.insert_body(BodyDesc {
        params: BodyParams::new().with_pose(Transform::from_translation(origin)),
        additional_mass: Some(MassProperties {
            mass: spec.chassis_mass,
            local_com: com,
            inertia: Mat3::from_diagonal(Vec3::new(3000.0, 4000.0, 2500.0)),
        }),
        ..Default::default()
    })?;
    let mut sprockets = Vec::new();
    for side in [1.0, -1.0] {
        let contact_colliders = spec
            .roller_offsets()
            .map(|x| {
                let mut roller = ColliderDesc::new(ColliderGeometry::Ball {
                    radius: spec.roller_radius,
                });
                roller.parent = Some(chassis);
                roller.pose = Transform::from_translation(Vec3::new(
                    x,
                    -spec.roller_drop,
                    -side * 0.5 * spec.tread,
                ));
                roller.friction = 0.0;
                world.scene.insert_collider(roller)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let offset = spec.sprocket_offset(side);
        let rotor = world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(origin + offset)),
            additional_mass: Some(MassProperties {
                mass: spec.sprocket_mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::new(
                    0.5 * spec.sprocket_inertia,
                    0.5 * spec.sprocket_inertia,
                    spec.sprocket_inertia,
                )),
            }),
            ..Default::default()
        })?;
        let spin_joint = world.scene.insert_joint(JointDesc {
            parent: Some(chassis),
            child: rotor,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(offset),
            frame_child: Transform::IDENTITY,
            axis: Vec3::Z,
        })?;
        world.tracks.insert(
            &world.scene,
            TrackDesc {
                carrier: chassis,
                sprocket: rotor,
                spin_joint,
                contact_colliders,
                local_axle: Vec3::Z,
                local_forward: Vec3::X,
                pitch_radius: spec.pitch_radius,
                material: TrackMaterial {
                    longitudinal_friction: spec.mu_long,
                    lateral_friction: spec.mu_lat,
                    ..Default::default()
                },
                motor: TrackMotor {
                    max_torque: 0.0,
                    max_power: 0.0,
                    speed_gain: 0.0,
                },
            },
        )?;
        sprockets.push(rotor);
    }
    let vehicle = TrackedVehicle::new(
        [sprockets[0], sprockets[1]],
        SteeringDrive { max_torque: 2.0e4 },
    )
    .with_driveline(dozer_driveline(), gear, false)?;
    Ok(Tracked {
        chassis,
        vehicle,
        spec,
    })
}

impl Tracked {
    pub fn pose(&self, world: &RigidWorld) -> Transform {
        world
            .scene
            .body_pose(self.chassis)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Forward speed, leftward speed and yaw rate in the machine frame.
    pub fn planar(&self, world: &RigidWorld) -> [f64; 3] {
        let pose = self.pose(world);
        let Ok(twist) = world.scene.body_velocity(self.chassis) else {
            return [0.0; 3];
        };
        [
            twist.linear.dot(pose.rotation * Vec3::X),
            twist.linear.dot(pose.rotation * -Vec3::Z),
            twist.angular.dot(pose.rotation * Vec3::Y),
        ]
    }

    /// World positions under the road wheels of both tracks.
    pub fn footprint(&self, world: &RigidWorld) -> Vec<Vec3> {
        let pose = self.pose(world);
        [1.0, -1.0]
            .into_iter()
            .flat_map(|side| {
                self.spec
                    .roller_offsets()
                    .map(move |x| Vec3::new(x, 0.0, -side * 0.5 * self.spec.tread))
            })
            .map(|p| {
                let p = pose.transform_point(
                    p + Vec3::Y * -(self.spec.roller_drop + self.spec.roller_radius),
                );
                p.with_y(super::car::MARK)
            })
            .collect()
    }

    /// The machine with a dozer blade.
    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas, colour: Color32) {
        self.draw_bare(world, canvas, colour);
        let s = &self.spec;
        let place = Vec3::new(0.5 * s.length + 0.75, -0.3, 0.0);
        canvas.cuboid(
            self.pose(world)
                .compose(&Transform::from_translation(place)),
            Vec3::new(0.08, 0.4, 0.5 * s.tread + 0.35),
            palette::mix(colour, palette::GRAPHITE, 0.4),
        );
    }

    /// Hull, cab, belts, road wheels and sprockets with a spoke.
    pub fn draw_bare(&self, world: &RigidWorld, canvas: &mut Canvas, colour: Color32) {
        let pose = self.pose(world);
        let s = &self.spec;
        let at = |p: Vec3| pose.compose(&Transform::from_translation(p));
        canvas.cuboid(
            at(Vec3::new(0.0, 0.15, 0.0)),
            Vec3::new(0.5 * s.length + 0.2, 0.35, 0.5 * s.tread - 0.3),
            colour,
        );
        let cabin = Vec3::new(-0.4, 0.5, 0.0);
        car::taper(
            canvas,
            at(cabin),
            [0.6, 0.58],
            [0.45, 0.48],
            0.8,
            palette::GRAPHITE,
        );
        canvas.cuboid(
            at(cabin + Vec3::Y * 0.83),
            Vec3::new(0.52, 0.05, 0.54),
            colour,
        );
        for side in [1.0, -1.0] {
            let z = -side * 0.5 * s.tread;
            let belt_y = -s.roller_drop * 0.5;
            let round = 0.5 * s.roller_drop + s.roller_radius;
            let straight = 0.5 * s.length + 0.45 - round;
            canvas.cuboid(
                at(Vec3::new(-0.15, belt_y, z)),
                Vec3::new(straight, round, 0.28),
                palette::GRAPHITE,
            );
            for end in [-straight, straight] {
                let centre = pose.transform_point(Vec3::new(end - 0.15, belt_y, z));
                let axle = pose.rotation * Vec3::Z * 0.28;
                canvas.cylinder(centre - axle, centre + axle, round, palette::GRAPHITE);
            }
            for x in s.roller_offsets() {
                let c = pose.transform_point(Vec3::new(x, -s.roller_drop, z));
                let axle = pose.rotation * Vec3::Z * 0.3;
                canvas.cylinder(c - axle, c + axle, 0.8 * s.roller_radius, palette::STEEL);
            }
        }
        for &sprocket in &self.vehicle.sprockets {
            let Ok(p) = world.scene.body_pose(sprocket) else {
                continue;
            };
            let axle = p.rotation * Vec3::Z * 0.32;
            canvas.cylinder(
                p.position - axle,
                p.position + axle,
                s.pitch_radius,
                palette::STEEL,
            );
            let spoke = p.rotation * Vec3::X * (0.9 * s.pitch_radius);
            let outer = axle
                * if axle.dot(pose.rotation * Vec3::Z) > 0.0 {
                    1.05
                } else {
                    -1.05
                };
            canvas.cylinder(
                p.position - spoke + outer,
                p.position + spoke + outer,
                0.06,
                palette::AMBER,
            );
        }
    }
}

/// Steady planar balance of a Coulomb track with the load concentrated under
/// the road wheels, every contact sliding along its slip velocity.
pub struct CoulombTrack<'a> {
    pub spec: &'a TrackedSpec,
    /// Left and right belt speeds.
    pub belt: [f64; 2],
    /// COM height above the ground, for the lateral load transfer.
    pub height: f64,
}

impl CoulombTrack<'_> {
    /// Track thrusts and the residuals of the steady balance at forward speed
    /// `v`, leftward speed `u` and yaw rate `w`.
    pub fn balance(&self, [v, u, w]: [f64; 3]) -> ([f64; 2], [f64; 3]) {
        let s = self.spec;
        let mass = s.weight() / G;
        let shift = mass * w * v * self.height / s.tread;
        let mut thrust = [0.0; 2];
        let mut residual = [mass * w * u, -mass * w * v, 0.0];
        for (side, y) in [0.5 * s.tread, -0.5 * s.tread].into_iter().enumerate() {
            let load = (0.5 * s.weight() - y.signum() * shift) / s.rollers as f64;
            for x in s.roller_offsets() {
                let slip = [self.belt[side] - (v - w * y), -(u + w * x)];
                let d = (slip[0] / (s.mu_long * load)).hypot(slip[1] / (s.mu_lat * load));
                let [fx, fy] = slip.map(|v| v / d);
                thrust[side] += fx;
                residual[0] += fx;
                residual[1] += fy;
                residual[2] += x * fy - y * fx;
            }
        }
        (thrust, residual)
    }

    /// Steady `(v, u, w)` by Newton iterations from `guess`.
    pub fn solve(&self, mut guess: [f64; 3]) -> [f64; 3] {
        for _ in 0..50 {
            let (_, r) = self.balance(guess);
            let mut a = [[0.0; 3]; 3];
            for j in 0..3 {
                let mut probe = guess;
                probe[j] += 1e-7;
                let (_, rp) = self.balance(probe);
                for i in 0..3 {
                    a[i][j] = (rp[i] - r[i]) / 1e-7;
                }
            }
            let det = |m: [[f64; 3]; 3]| {
                m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                    - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                    + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
            };
            let d = det(a);
            let step = [0, 1, 2].map(|j| {
                let mut m = a;
                for i in 0..3 {
                    m[i][j] = r[i];
                }
                det(m) / d
            });
            for i in 0..3 {
                guess[i] -= step[i];
            }
            if step.iter().all(|s| s.abs() < 1e-12) {
                break;
            }
        }
        guess
    }
}
