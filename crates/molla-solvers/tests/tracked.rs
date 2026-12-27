use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::track_forces::TrackDesc;
use molla_solvers::tracked::{SteeringDrive, TrackedInput, TrackedVehicle};
use molla_vehicle::track::{TrackMaterial, TrackMotor};
use molla_vehicle::{
    Clutch, Coupling, DiffNode, Differential, Driveline, Engine, EngineModel, Gear, Gearbox,
    TorqueCurve,
};

const DT: Real = 1.0 / 120.0;
const G: Real = 9.81;
const CHASSIS: Real = 5000.0;
const SPROCKET: Real = 20.0;
const SPROCKET_INERTIA: Real = 20.0;
const PITCH: Real = 0.35;
const TREAD: Real = 2.0;
const LENGTH: Real = 2.4;
const ROLLERS: usize = 6;
const ROLLER: Real = 0.2;
const MU_LONG: Real = 0.8;
const MU_LAT: Real = 0.5;
const CLUTCH: Real = 400.0;
const FORWARD: [Real; 3] = [4.5, 2.8, 1.8];
const FINAL_DRIVE: Real = 30.0;

struct Machine {
    world: RigidWorld,
    chassis: BodyHandle,
    vehicle: TrackedVehicle,
}

fn weight() -> Real {
    (CHASSIS + 2.0 * SPROCKET) * G
}

fn driveline() -> Driveline {
    Driveline {
        engine: EngineModel::Curve(Engine {
            curve: TorqueCurve::new(vec![[0.0, 400.0], [130.0, 800.0], [240.0, 650.0]]).unwrap(),
            inertia: 1.2,
            idle: 85.0,
            redline: 240.0,
            drag: 0.4,
        }),
        coupling: Coupling::Clutch(Clutch {
            stiffness: CLUTCH,
            capacity: 1600.0,
            engage: [90.0, 130.0],
        }),
        gearbox: Gearbox {
            forward: FORWARD.to_vec(),
            reverse: 4.5,
            final_drive: FINAL_DRIVE,
            efficiency: 0.9,
            shift_up: 230.0,
            shift_down: 100.0,
            shift_time: 1.0,
        },
        diff: DiffNode::axle(Differential::Open, 0, 1),
        pto: None,
    }
}

fn material() -> TrackMaterial {
    TrackMaterial {
        longitudinal_friction: MU_LONG,
        lateral_friction: MU_LAT,
        ..Default::default()
    }
}

fn machine(gear: Gear, grounded: bool) -> Machine {
    machine_on(gear, grounded, material())
}

fn machine_on(gear: Gear, grounded: bool, material: TrackMaterial) -> Machine {
    let mut world = RigidWorld::new().unwrap();
    world
        .scene
        .set_gravity(if grounded { -Vec3::Y * G } else { Vec3::ZERO })
        .unwrap();
    if grounded {
        let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(60.0, 0.5, 60.0),
        });
        ground.pose = Transform::from_translation(-Vec3::Y * 0.5);
        ground.friction = 1.0;
        world.scene.insert_collider(ground).unwrap();
    }
    let height = ROLLER + 0.6;
    let chassis = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(Vec3::Y * height)),
            additional_mass: Some(MassProperties {
                mass: CHASSIS,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::new(3000.0, 4000.0, 2500.0)),
            }),
            ..Default::default()
        })
        .unwrap();
    let sprockets = [1.0, -1.0].map(|side| {
        let contacts = (0..ROLLERS)
            .map(|k| {
                let z = -LENGTH / 2.0 + (k as Real + 0.5) * LENGTH / ROLLERS as Real;
                let mut roller = ColliderDesc::new(ColliderGeometry::Ball { radius: ROLLER });
                roller.parent = Some(chassis);
                roller.pose = Transform::from_translation(Vec3::new(side * TREAD / 2.0, -0.6, z));
                roller.friction = 0.0;
                world.scene.insert_collider(roller).unwrap()
            })
            .collect();
        let offset = Vec3::new(side * TREAD / 2.0, 0.0, 0.0);
        let rotor = world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new()
                    .with_pose(Transform::from_translation(Vec3::Y * height + offset)),
                additional_mass: Some(MassProperties {
                    mass: SPROCKET,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(Vec3::new(
                        SPROCKET_INERTIA,
                        SPROCKET_INERTIA / 2.0,
                        SPROCKET_INERTIA / 2.0,
                    )),
                }),
                ..Default::default()
            })
            .unwrap();
        let spin_joint = world
            .scene
            .insert_joint(JointDesc {
                parent: Some(chassis),
                child: rotor,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(offset),
                frame_child: Transform::IDENTITY,
                axis: Vec3::X,
            })
            .unwrap();
        world
            .tracks
            .insert(
                &world.scene,
                TrackDesc {
                    carrier: chassis,
                    sprocket: rotor,
                    spin_joint,
                    contact_colliders: contacts,
                    local_axle: Vec3::X,
                    local_forward: Vec3::Z,
                    pitch_radius: PITCH,
                    material,
                    motor: TrackMotor {
                        max_torque: 0.0,
                        max_power: 0.0,
                        speed_gain: 0.0,
                    },
                },
            )
            .unwrap();
        rotor
    });
    let vehicle = TrackedVehicle::new(sprockets, SteeringDrive { max_torque: 2.0e4 })
        .with_driveline(driveline(), gear, false)
        .unwrap();
    let mut m = Machine {
        world,
        chassis,
        vehicle,
    };
    for _ in 0..(1.0 / DT) as usize {
        m.step(TrackedInput::default());
    }
    m
}

impl Machine {
    fn step(&mut self, input: TrackedInput) {
        self.vehicle.step(&mut self.world, input, DT).unwrap();
    }

    /// Forward speed, leftward speed and yaw rate in the chassis frame.
    fn planar(&self) -> [Real; 3] {
        let pose = self.world.scene.body_pose(self.chassis).unwrap();
        let twist = self.world.scene.body_velocity(self.chassis).unwrap();
        [
            twist.linear.dot(pose.rotation * Vec3::Z),
            twist.linear.dot(pose.rotation * Vec3::X),
            twist.angular.dot(pose.rotation * Vec3::Y),
        ]
    }

    fn position(&self) -> Vec3 {
        self.world.scene.body_pose(self.chassis).unwrap().position
    }
}

fn rollers() -> impl Iterator<Item = Real> {
    (0..ROLLERS).map(|k| -LENGTH / 2.0 + (k as Real + 0.5) * LENGTH / ROLLERS as Real)
}

/// Coulomb track with the load concentrated under the rollers: every contact
/// slides, pushing along its slip velocity onto the friction ellipse.
struct CoulombTrack {
    /// Belt speeds of the left and right tracks.
    belt: [Real; 2],
    /// COM height above the ground, for the lateral load transfer.
    height: Real,
}

impl CoulombTrack {
    fn force(slip: [Real; 2], load: Real) -> [Real; 2] {
        let d = (slip[0] / (MU_LONG * load)).hypot(slip[1] / (MU_LAT * load));
        slip.map(|s| s / d)
    }

    /// Track thrusts and the residuals of the steady planar balance at
    /// forward speed `v`, leftward speed `u` and yaw rate `w`.
    fn balance(&self, [v, u, w]: [Real; 3]) -> ([Real; 2], [Real; 3]) {
        let mass = weight() / G;
        let shift = mass * w * v * self.height / TREAD;
        let mut thrust = [0.0; 2];
        let mut residual = [mass * w * u, -mass * w * v, 0.0];
        for (side, y) in [TREAD / 2.0, -TREAD / 2.0].into_iter().enumerate() {
            let load = (weight() / 2.0 - y.signum() * shift) / ROLLERS as Real;
            for x in rollers() {
                let [fx, fy] = Self::force([self.belt[side] - (v - w * y), -(u + w * x)], load);
                thrust[side] += fx;
                residual[0] += fx;
                residual[1] += fy;
                residual[2] += x * fy - y * fx;
            }
        }
        (thrust, residual)
    }

    /// Steady `(v, u, w)` from Newton iterations started at `guess`.
    fn solve(&self, mut guess: [Real; 3]) -> [Real; 3] {
        for _ in 0..50 {
            let (_, r) = self.balance(guess);
            let mut jacobian = [[0.0; 3]; 3];
            for j in 0..3 {
                let mut probe = guess;
                probe[j] += 1e-7;
                let (_, rp) = self.balance(probe);
                for i in 0..3 {
                    jacobian[i][j] = (rp[i] - r[i]) / 1e-7;
                }
            }
            let step = solve3(jacobian, r);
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

fn solve3(a: [[Real; 3]; 3], b: [Real; 3]) -> [Real; 3] {
    let det = |m: [[Real; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(a);
    [0, 1, 2].map(|j| {
        let mut m = a;
        for i in 0..3 {
            m[i][j] = b[i];
        }
        det(m) / d
    })
}

/// Window means of a steady run.
#[derive(Default)]
struct Means {
    planar: [Real; 3],
    spin: [Real; 2],
    torque: [Real; 2],
    steering: Real,
    power: Real,
    height: Real,
    samples: Real,
}

impl Means {
    fn add(&mut self, m: &Machine) {
        let r = m.vehicle.readout();
        for (sum, value) in self.planar.iter_mut().zip(m.planar()) {
            *sum += value;
        }
        for i in 0..2 {
            self.spin[i] += r[i].spin;
            self.torque[i] += r[i].torque;
            self.power += r[i].torque * r[i].spin;
        }
        self.steering += r[0].steering;
        self.height += m.position().y;
        self.samples += 1.0;
    }

    fn mean(mut self) -> Self {
        let n = self.samples;
        self.planar = self.planar.map(|v| v / n);
        self.spin = self.spin.map(|v| v / n);
        self.torque = self.torque.map(|v| v / n);
        self.steering /= n;
        self.power /= n;
        self.height /= n;
        self
    }
}

/// Runs `seconds` with `input` and averages the last `window` seconds.
fn steady(m: &mut Machine, input: TrackedInput, seconds: Real, window: Real) -> Means {
    let mut means = Means::default();
    let steps = (seconds / DT) as usize;
    for i in 0..steps {
        m.step(input);
        if (steps - i) as Real * DT <= window {
            means.add(m);
        }
    }
    means.mean()
}

#[test]
fn drawbar_pull_at_full_slip_is_mu_w_in_every_gear() {
    for (gear, belt) in [(1, 0.3), (3, 1.0)] {
        let p = drawbar_pull(gear, material());
        let want = MU_LONG * weight();
        assert!(
            (p.pull / want - 1.0).abs() < 0.01,
            "gear {gear}: drawbar pull {} N vs mu W {want} N",
            p.pull
        );
        assert!(
            p.belt > belt,
            "gear {gear}: tracks must slide, belt speed {}",
            p.belt
        );
        assert!(
            p.jump < 0.02 * p.clutch,
            "clutch torque jumps {} about {} N m",
            p.jump,
            p.clutch
        );
        assert!(
            (p.slip - p.clutch / CLUTCH).abs() < 0.1,
            "clutch slip {} rad/s vs torque / stiffness {}",
            p.slip,
            p.clutch / CLUTCH
        );
    }
}

#[test]
fn soft_lightly_damped_tracks_power_hop_at_full_slip() {
    let soft = TrackMaterial {
        sinkage: 0.04,
        damping_ratio: 0.08,
        ..material()
    };
    let want = MU_LONG * weight();
    let p = drawbar_pull(3, soft);
    eprintln!("power hop: drawbar pull {} of mu W {want}", p.pull);
    assert!(
        p.pull < 0.9 * want,
        "soft tracks must lose pull to hop: {} N of {want} N",
        p.pull
    );
}

/// Mean drawbar pull, belt speed, clutch torque and clutch slip speed over
/// the last two seconds, and the largest clutch torque change in a step.
struct Pull {
    pull: Real,
    belt: Real,
    clutch: Real,
    jump: Real,
    slip: Real,
}

fn drawbar_pull(gear: usize, material: TrackMaterial) -> Pull {
    let mut m = machine_on(Gear::Forward(gear), true, material);
    let chassis = m.world.scene.body_index(m.chassis).unwrap().index();
    let hitch_local = Vec3::new(0.0, -0.3, -LENGTH / 2.0 - 0.4);
    let anchor = m
        .world
        .scene
        .body_pose(m.chassis)
        .unwrap()
        .transform_point(hitch_local)
        .z;
    let (stiffness, damping) = (2e5, 6e4);
    let (mut pull, mut mean, mut spin) = (0.0, 0.0, 0.0);
    let (mut clutch, mut slip) = (Vec::new(), 0.0);
    let (total, window) = (6.0, 2.0);
    let steps = (total / DT) as usize;
    for i in 0..steps {
        let input = TrackedInput {
            throttle: 1.0,
            turn: 0.0,
        };
        m.vehicle.apply(&mut m.world, input, DT).unwrap();
        let vehicle = &mut m.vehicle;
        m.world
            .step_with_forces(
                DT,
                |_, _| false,
                |_, state, h, forces| {
                    let pose = state.body_q.host()?[chassis];
                    let twist = state.body_qd.host()?[chassis];
                    let hitch = pose.transform_point(hitch_local);
                    let velocity = twist.linear + twist.angular.cross(hitch - pose.position);
                    let force = Vec3::Z * (-stiffness * (hitch.z - anchor) - damping * velocity.z);
                    pull = -force.z;
                    forces[chassis].linear += force;
                    forces[chassis].angular += (hitch - pose.position).cross(force);
                    vehicle.drive(state, h, forces)
                },
            )
            .unwrap();
        if (steps - i) as Real * DT <= window {
            mean += pull * DT / window;
            let r = m.vehicle.readout();
            spin += r[0].spin * DT / window;
            let state = &m.vehicle.powertrain.as_ref().unwrap().state;
            clutch.push(state.clutch_torque);
            let ratio = FORWARD[gear - 1] * FINAL_DRIVE;
            slip += (state.engine_speed - ratio * (r[0].spin + r[1].spin) / 2.0) * DT / window;
        }
    }
    let late = clutch.iter().sum::<Real>() / clutch.len() as Real;
    let jump = clutch
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, Real::max);
    eprintln!(
        "gear {gear}: clutch {late} N m, jump {jump}, slip {slip} vs {}",
        late / CLUTCH
    );
    eprintln!(
        "gear {gear}: drawbar pull {mean} mu W {} belt {}",
        MU_LONG * weight(),
        spin * PITCH
    );
    Pull {
        pull: mean,
        belt: spin * PITCH,
        clutch: late,
        jump,
        slip,
    }
}

#[test]
fn pivot_turn_stays_on_the_spot_at_the_coulomb_rate() {
    let mut m = machine(Gear::Neutral, true);
    let start = m.position();
    let input = TrackedInput {
        throttle: 0.0,
        turn: 4.0,
    };
    let s = steady(&mut m, input, 6.0, 3.0);
    let drift = m.position() - start;
    let gap = s.spin[1] - s.spin[0] - input.turn;
    assert!(
        gap.abs() < 1e-6,
        "steering drive misses the speed difference by {gap} rad/s"
    );
    assert!(drift.x.hypot(drift.z) < 0.01, "pivot drift {drift:?}");
    let belt = PITCH * (s.spin[1] - s.spin[0]) / 2.0;
    let track = CoulombTrack {
        belt: [-belt, belt],
        height: s.height,
    };
    let [v, u, w] = track.solve([0.0, 0.0, belt / (TREAD / 2.0)]);
    assert!(
        v.abs() < 1e-9 && u.abs() < 1e-9,
        "closed-form pivot moves {v} {u}"
    );
    let (thrust, _) = track.balance([v, u, w]);
    let [_, _, yaw] = s.planar;
    assert!(
        (yaw / w - 1.0).abs() < 0.01,
        "pivot rate {yaw} vs {w} rad/s"
    );
    let moment = s.torque[1] * TREAD / PITCH;
    let want = thrust[1] * TREAD;
    assert!(
        (moment / want - 1.0).abs() < 0.02,
        "turning moment {moment} vs {want} N m"
    );
    let wong = MU_LAT * weight() * LENGTH / 4.0;
    eprintln!(
        "pivot rate {yaw} closed {w}; moment {moment} closed {want} wong {wong}; drift {}",
        drift.x.hypot(drift.z)
    );
    assert!(
        (0.9..1.0).contains(&(moment / wong)),
        "turning moment {moment} vs Wong mu_t W L / 4 {wong} N m"
    );
}

#[test]
fn skid_steer_turn_matches_radius_and_power() {
    let mut m = machine(Gear::Forward(1), true);
    let input = TrackedInput {
        throttle: 0.1,
        turn: 3.0,
    };
    let s = steady(&mut m, input, 10.0, 3.0);
    let track = CoulombTrack {
        belt: s.spin.map(|w| w * PITCH),
        height: s.height,
    };
    let [v, u, w] = track.solve(s.planar);
    let (thrust, _) = track.balance([v, u, w]);
    let [mv, mu, mw] = s.planar;
    let radius = mv.hypot(mu) / mw;
    let want = v.hypot(u) / w;
    assert!(
        (radius / want - 1.0).abs() < 0.01,
        "turn radius {radius} vs {want} m"
    );
    let power = thrust[0] * track.belt[0] + thrust[1] * track.belt[1];
    assert!(
        (s.power / power - 1.0).abs() < 0.02,
        "skid steer power {} vs {power} W",
        s.power
    );
    let kinematic = TREAD / 2.0 * (s.spin[0] + s.spin[1]) / (s.spin[1] - s.spin[0]);
    eprintln!(
        "radius {radius} closed {want} no-slip {kinematic}; power {} closed {power} wong {}",
        s.power,
        MU_LAT * weight() * LENGTH / 4.0 * mw
    );
}

#[test]
fn airborne_drive_and_steering_conserve_angular_momentum() {
    let mut m = machine(Gear::Forward(1), false);
    let bodies = [m.chassis, m.vehicle.sprockets[0], m.vehicle.sprockets[1]];
    let momentum = |m: &Machine| {
        let inertia = [
            Vec3::new(3000.0, 4000.0, 2500.0),
            Vec3::new(
                SPROCKET_INERTIA,
                SPROCKET_INERTIA / 2.0,
                SPROCKET_INERTIA / 2.0,
            ),
            Vec3::new(
                SPROCKET_INERTIA,
                SPROCKET_INERTIA / 2.0,
                SPROCKET_INERTIA / 2.0,
            ),
        ];
        let mass = [CHASSIS, SPROCKET, SPROCKET];
        let centre = bodies
            .iter()
            .zip(mass)
            .map(|(&b, mass)| m.world.scene.body_pose(b).unwrap().position * mass)
            .sum::<Vec3>()
            / mass.iter().sum::<Real>();
        bodies
            .iter()
            .zip(inertia.iter().zip(mass))
            .map(|(&b, (&inertia, mass))| {
                let pose = m.world.scene.body_pose(b).unwrap();
                let twist = m.world.scene.body_velocity(b).unwrap();
                let local = pose.rotation.inverse() * twist.angular;
                pose.rotation * (inertia * local)
                    + (pose.position - centre).cross(twist.linear * mass)
            })
            .sum::<Vec3>()
    };
    let before = momentum(&m);
    let mut spun: Real = 0.0;
    for i in 0..(3.0 / DT) as usize {
        let turn = if i * 2 > (3.0 / DT) as usize {
            2.0
        } else {
            0.0
        };
        m.step(TrackedInput {
            throttle: 1.0,
            turn,
        });
        spun = spun.max(m.vehicle.readout()[0].spin.abs());
    }
    let change = momentum(&m) - before;
    assert!(spun > 1.0, "sprockets must spin up, reached {spun} rad/s");
    assert!(
        change.length() < 1e-6 * SPROCKET_INERTIA * spun,
        "angular momentum changed by {change:?}"
    );
}
