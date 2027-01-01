//! Sensor rig on a stepping rigid world, checked against analytic values (Y up, gravity -Y).

use std::f64::consts::{FRAC_PI_2, PI};

use molla_core::{BodyId, JointId, ShapeId};
use molla_geometry::raycast_cpu::CpuRaycaster;
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sensors::{
    Actuator, Camera, ContactData, ContactMatch, ContactReduce, FrameRef, GeomSet, Mount, Noise,
    RigidRays, Sensor, SensorId, SensorKind, SensorRig, Timing, Zone,
};
use molla_sim::JointType;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry, ColliderHandle, JointDesc,
    JointHandle,
};
use molla_sim::{BodyParams, JointTargetMode, MassProperties};
use molla_solvers::devices::WorldReadout;
use molla_solvers::rigid_world::RigidWorld;

const G: Real = 9.81;
const DT: Real = 1.0 / 240.0;

fn body(world: &mut RigidWorld, position: Vec3, mass: Real, inertia: Vec3) -> BodyHandle {
    world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(position)),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap()
}

fn cube(world: &mut RigidWorld, position: Vec3, mass: Real, half: Real) -> BodyHandle {
    let b = body(
        world,
        position,
        mass,
        Vec3::splat(mass * half * half * 2.0 / 3.0),
    );
    collider(
        world,
        Some(b),
        ColliderGeometry::Cuboid {
            half_extents: Vec3::splat(half),
        },
        Vec3::ZERO,
    );
    b
}

fn collider(
    world: &mut RigidWorld,
    parent: Option<BodyHandle>,
    geometry: ColliderGeometry,
    offset: Vec3,
) -> ColliderHandle {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = parent;
    desc.pose = Transform::from_translation(offset);
    world.scene.insert_collider(desc).unwrap()
}

/// Static slab whose top face is the plane y = 0.
fn ground(world: &mut RigidWorld) -> BodyHandle {
    let slab = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            params: BodyParams::new()
                .with_pose(Transform::from_translation(Vec3::new(0.0, -0.5, 0.0))),
            ..Default::default()
        })
        .unwrap();
    collider(
        world,
        Some(slab),
        ColliderGeometry::Cuboid {
            half_extents: Vec3::new(20.0, 0.5, 20.0),
        },
        Vec3::ZERO,
    );
    slab
}

/// Joint at world `anchor` with world-aligned frames.
fn joint(
    world: &mut RigidWorld,
    parent: Option<BodyHandle>,
    child: BodyHandle,
    kind: JointType,
    anchor: Vec3,
    axis: Vec3,
) -> JointHandle {
    let anchor = Transform::from_translation(anchor);
    let frame = |b: Option<BodyHandle>| match b {
        Some(b) => world.scene.body_pose(b).unwrap().inverse().compose(&anchor),
        None => anchor,
    };
    let desc = JointDesc {
        parent,
        child,
        kind,
        frame_parent: frame(parent),
        frame_child: frame(Some(child)),
        axis,
    };
    world.scene.insert_joint(desc).unwrap()
}

/// A world, its step readout and a rig over it.
struct Bench {
    world: RigidWorld,
    readout: WorldReadout,
    rig: SensorRig,
}

impl Bench {
    fn new(world: RigidWorld, seed: u64) -> Self {
        let rig = SensorRig::new(world.scene.model(), seed).unwrap();
        Self {
            world,
            readout: WorldReadout::new(),
            rig,
        }
    }

    fn id(&self, b: BodyHandle) -> BodyId {
        self.world.scene.body_index(b).unwrap()
    }

    fn joint(&self, j: JointHandle) -> JointId {
        self.world.scene.joint_index(j).unwrap()
    }

    fn shape(&self, c: ColliderHandle) -> ShapeId {
        self.world.scene.collider_index(c).unwrap()
    }

    fn add(&mut self, sensor: impl Into<Sensor>) -> SensorId {
        self.rig.add(self.world.scene.model(), sensor).unwrap()
    }

    fn sense(&mut self) {
        self.rig.evaluate(self.readout.frame(&self.world)).unwrap();
    }

    fn step(&mut self) {
        self.world.step(DT).unwrap();
        self.readout.capture(&self.world, DT).unwrap();
        self.sense();
    }

    fn run(&mut self, seconds: Real) {
        for _ in 0..(seconds / DT).round() as usize {
            self.step();
        }
    }

    fn v3(&self, id: SensorId) -> Vec3 {
        self.rig.read_vec3(id)
    }

    fn s(&self, id: SensorId) -> Real {
        self.rig.read(id)[0]
    }

    fn pose(&self, b: BodyHandle) -> Transform {
        self.world.scene.body_pose(b).unwrap()
    }

    fn velocity(&self, b: BodyHandle) -> SpatialVector {
        self.world.scene.body_velocity(b).unwrap()
    }
}

fn close(a: Vec3, b: Vec3, tol: Real) -> bool {
    (a - b).length() <= tol
}

#[test]
fn accelerometer_reads_plus_g_at_rest_and_zero_in_free_fall() {
    let mut world = RigidWorld::new().unwrap();
    ground(&mut world);
    let resting = cube(&mut world, Vec3::new(0.0, 0.1, 0.0), 1.0, 0.1);
    let falling = body(
        &mut world,
        Vec3::new(5.0, 40.0, 0.0),
        1.0,
        Vec3::splat(0.01),
    );
    let mut b = Bench::new(world, 1);
    let up = b.add(SensorKind::Accelerometer(Mount::at(
        b.id(resting),
        Vec3::ZERO,
    )));
    let turned = b.add(SensorKind::Accelerometer(Mount::new(
        b.id(resting),
        Transform::from_rotation(Quat::from_rotation_z(FRAC_PI_2)),
    )));
    let fall = b.add(SensorKind::Accelerometer(Mount::new(
        b.id(falling),
        Transform::new(Vec3::new(0.2, 0.0, 0.0), Quat::from_rotation_x(0.7)),
    )));
    b.run(1.0);
    let (a, t, f) = (b.v3(up), b.v3(turned), b.v3(fall));
    assert!(close(a, Vec3::new(0.0, G, 0.0), 0.01 * G), "resting {a}");
    assert!(
        close(t, Vec3::new(G, 0.0, 0.0), 0.01 * G),
        "turned mount {t}"
    );
    assert!(f.length() < 1e-6, "free fall {f}");
}

#[test]
fn gyro_and_velocimeter_follow_the_body_in_the_mount_frame() {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let sat = body(
        &mut world,
        Vec3::new(0.0, 2.0, 0.0),
        3.0,
        Vec3::new(1.0, 2.0, 3.0),
    );
    world
        .scene
        .set_body_velocity(
            sat,
            SpatialVector::new(Vec3::new(0.2, 0.0, -0.1), Vec3::new(0.4, 1.5, -0.3)),
        )
        .unwrap();
    let mut b = Bench::new(world, 1);
    let mount = Transform::new(Vec3::new(0.3, -0.1, 0.2), Quat::from_rotation_y(0.5));
    let gyro = b.add(SensorKind::Gyro(Mount::new(b.id(sat), mount)));
    let vel = b.add(SensorKind::Velocimeter(Mount::new(b.id(sat), mount)));
    let mut worst: Real = 0.0;
    for _ in 0..200 {
        b.step();
        let sensor = b.pose(sat).compose(&mount);
        let v = b.velocity(sat);
        let com = b.pose(sat).position;
        let w_expected = sensor.rotation.inverse() * v.angular;
        let v_expected =
            sensor.rotation.inverse() * (v.linear + v.angular.cross(sensor.position - com));
        worst = worst
            .max((b.v3(gyro) - w_expected).length())
            .max((b.v3(vel) - v_expected).length());
    }
    assert!(worst < 1e-12, "worst mismatch {worst}");
    assert!(b.v3(gyro).length() > 1.0, "the body tumbles");
}

#[test]
fn force_sensor_reads_the_weight_hanging_below_it() {
    let mut world = RigidWorld::new().unwrap();
    let pivot = Vec3::new(0.0, 3.0, 0.0);
    let bob = body(&mut world, pivot - Vec3::Y * 0.5, 2.0, Vec3::splat(0.02));
    joint(&mut world, None, bob, JointType::Revolute, pivot, Vec3::Z);
    let top = Vec3::new(2.0, 3.0, 0.0);
    let upper = body(&mut world, top - Vec3::Y * 0.5, 2.0, Vec3::splat(0.02));
    let lower = body(&mut world, top - Vec3::Y * 1.5, 1.0, Vec3::splat(0.01));
    joint(&mut world, None, upper, JointType::Revolute, top, Vec3::Z);
    joint(
        &mut world,
        Some(upper),
        lower,
        JointType::Revolute,
        top - Vec3::Y,
        Vec3::Z,
    );
    let mut b = Bench::new(world, 1);
    let single = b.add(SensorKind::Force(Mount::at(b.id(bob), Vec3::Y * 0.5)));
    let twisted = b.add(SensorKind::Force(Mount::new(
        b.id(bob),
        Transform::new(Vec3::Y * 0.5, Quat::from_rotation_z(-FRAC_PI_2)),
    )));
    let chain_top = b.add(SensorKind::Force(Mount::at(b.id(upper), Vec3::Y * 0.5)));
    let chain_mid = b.add(SensorKind::Force(Mount::at(b.id(lower), Vec3::Y * 0.5)));
    let torque = b.add(SensorKind::Torque(Mount::at(b.id(bob), Vec3::Y * 0.5)));
    b.run(1.0);
    let weight = |m: Real| Vec3::new(0.0, m * G, 0.0);
    assert!(
        close(b.v3(single), weight(2.0), 1e-3),
        "single {}",
        b.v3(single)
    );
    assert!(
        close(b.v3(twisted), Vec3::new(-2.0 * G, 0.0, 0.0), 1e-3),
        "rotated mount {}",
        b.v3(twisted)
    );
    assert!(
        close(b.v3(chain_top), weight(3.0), 1e-3),
        "chain top {}",
        b.v3(chain_top)
    );
    assert!(
        close(b.v3(chain_mid), weight(1.0), 1e-3),
        "chain mid {}",
        b.v3(chain_mid)
    );
    assert!(
        b.v3(torque).length() < 1e-3,
        "hanging straight {}",
        b.v3(torque)
    );
}

#[test]
fn torque_sensor_reads_the_moment_holding_a_cantilever() {
    let mut world = RigidWorld::new().unwrap();
    let anchor = Vec3::new(1.5, 2.0, -0.7);
    let arm = body(&mut world, anchor + Vec3::X * 0.5, 1.0, Vec3::splat(0.01));
    joint(&mut world, None, arm, JointType::Fixed, anchor, Vec3::Z);
    let mut b = Bench::new(world, 1);
    let torque = b.add(SensorKind::Torque(Mount::at(b.id(arm), -Vec3::X * 0.5)));
    let force = b.add(SensorKind::Force(Mount::at(b.id(arm), -Vec3::X * 0.5)));
    b.run(0.5);
    assert!(
        close(b.v3(torque), Vec3::new(0.0, 0.0, 0.5 * G), 1e-3),
        "torque {}",
        b.v3(torque)
    );
    assert!(
        close(b.v3(force), Vec3::new(0.0, G, 0.0), 1e-3),
        "force {}",
        b.v3(force)
    );
}

#[test]
fn touch_under_a_resting_box_reads_its_weight() {
    let mut world = RigidWorld::new().unwrap();
    let floor = ground(&mut world);
    let crate_ = cube(&mut world, Vec3::new(0.0, 0.1, 0.0), 1.0, 0.1);
    let mut b = Bench::new(world, 1);
    let pad = |y: Real| Zone::Box {
        pose: Transform::from_translation(Vec3::Y * y),
        half_extents: Vec3::new(0.11, 0.02, 0.11),
    };
    let id = b.id(crate_);
    let whole = b.add(SensorKind::Touch {
        body: id,
        zone: None,
    });
    let bottom = b.add(SensorKind::Touch {
        body: id,
        zone: Some(pad(-0.1)),
    });
    let top = b.add(SensorKind::Touch {
        body: id,
        zone: Some(pad(0.1)),
    });
    let floor_touch = b.add(SensorKind::Touch {
        body: b.id(floor),
        zone: None,
    });
    b.run(1.0);
    for (name, sensor) in [
        ("whole", whole),
        ("bottom pad", bottom),
        ("floor", floor_touch),
    ] {
        let f = b.s(sensor);
        assert!((f - G).abs() < 0.01 * G, "{name} reads {f}");
    }
    assert_eq!(b.s(top), 0.0, "top pad feels nothing");
}

#[test]
fn contact_sensors_report_matched_forces_and_net_force() {
    let mut world = RigidWorld::new().unwrap();
    let floor = ground(&mut world);
    let crate_ = cube(&mut world, Vec3::new(1.0, 0.1, 0.0), 2.0, 0.1);
    let mut b = Bench::new(world, 1);
    let (floor_id, crate_id) = (b.id(floor), b.id(crate_));
    let net = b.add(SensorKind::Contact {
        first: ContactMatch::Body(floor_id),
        second: ContactMatch::Body(crate_id),
        num: 1,
        data: ContactData::FOUND | ContactData::FORCE | ContactData::POS,
        reduce: ContactReduce::NetForce,
    });
    let flipped = b.add(SensorKind::Contact {
        first: ContactMatch::Body(crate_id),
        second: ContactMatch::Any,
        num: 2,
        data: ContactData::FOUND | ContactData::FORCE | ContactData::NORMAL,
        reduce: ContactReduce::MaxForce,
    });
    let matrix = b.rig.add_contact_matrix(
        b.world.scene.model(),
        &[ContactMatch::Body(crate_id)],
        &[ContactMatch::Body(floor_id), ContactMatch::World],
    );
    let matrix = matrix.unwrap();
    b.run(1.0);
    let n = b.rig.read(net);
    assert!(n[0] >= 1.0, "found {}", n[0]);
    let force = Vec3::new(n[1], n[2], n[3]);
    let pos = Vec3::new(n[4], n[5], n[6]);
    assert!(
        close(force, Vec3::new(0.0, 2.0 * G, 0.0), 0.02 * G),
        "net force {force}"
    );
    assert!(close(pos, Vec3::new(1.0, 0.0, 0.0), 0.01), "centroid {pos}");
    let f = b.rig.read(flipped);
    let width = 7;
    assert!(f[0] >= 2.0, "found {}", f[0]);
    let normal = Vec3::new(f[4], f[5], f[6]);
    assert!(
        close(normal, -Vec3::Y, 1e-9),
        "normal runs from crate to floor: {normal}"
    );
    assert!(
        f[1] > 0.0 && f[1] >= f[width + 1],
        "max force first, pressing positive"
    );
    let entry = b.rig.read(matrix[0][0]);
    let total = Vec3::new(entry[0], entry[1], entry[2]);
    assert!(
        close(total, Vec3::new(0.0, 2.0 * G, 0.0), 0.02 * G),
        "floor on crate {total}"
    );
    assert!(
        b.rig.read(matrix[0][1]).iter().all(|&v| v == 0.0),
        "no world contacts"
    );
}

#[test]
fn pendulum_energy_is_conserved_within_a_tenth_of_a_percent() {
    let mut world = RigidWorld::new().unwrap();
    let pivot = Vec3::new(0.0, 2.0, 0.0);
    let theta: Real = 1.0;
    let start = pivot + Vec3::new(theta.sin(), -theta.cos(), 0.0) * 1.2;
    let bob = body(&mut world, start, 2.0, Vec3::splat(0.0115));
    joint(&mut world, None, bob, JointType::Revolute, pivot, Vec3::Z);
    let mut b = Bench::new(world, 1);
    let ek = b.add(SensorKind::EKinetic);
    let ep = b.add(SensorKind::EPotential);
    b.sense();
    let e0 = b.s(ek) + b.s(ep);
    assert!(
        (b.s(ep) - 2.0 * G * start.y).abs() < 1e-9,
        "potential {}",
        b.s(ep)
    );
    let mut drift: Real = 0.0;
    let mut peak: Real = 0.0;
    for _ in 0..(10.0 / DT) as usize {
        b.step();
        drift = drift.max((b.s(ek) + b.s(ep) - e0).abs());
        peak = peak.max(b.s(ek));
    }
    assert!(
        peak > 0.25 * 2.0 * G * 1.2 * (1.0 - theta.cos()),
        "it swings: {peak}"
    );
    assert!(drift < 1e-3 * e0.abs(), "drift {drift} of {e0}");
}

#[test]
fn subtree_sensors_match_the_analytic_centre_of_mass() {
    let mut world = RigidWorld::new().unwrap();
    let y = 30.0;
    let a = body(&mut world, Vec3::new(0.0, y, 0.0), 1.0, Vec3::splat(0.01));
    let bb = body(&mut world, Vec3::new(0.5, y, 0.0), 2.0, Vec3::splat(0.02));
    let c = body(&mut world, Vec3::new(1.0, y, 0.0), 3.0, Vec3::splat(0.03));
    joint(
        &mut world,
        Some(a),
        bb,
        JointType::Revolute,
        Vec3::new(0.25, y, 0.0),
        Vec3::Z,
    );
    joint(
        &mut world,
        Some(bb),
        c,
        JointType::Revolute,
        Vec3::new(0.75, y, 0.0),
        Vec3::Z,
    );
    world
        .scene
        .set_body_velocity(
            a,
            SpatialVector::new(Vec3::new(0.3, 1.0, 0.0), Vec3::new(0.0, 0.0, 2.0)),
        )
        .unwrap();
    let mut b = Bench::new(world, 1);
    let com_all = b.add(SensorKind::SubtreeCom(b.id(a)));
    let com_tail = b.add(SensorKind::SubtreeCom(b.id(bb)));
    let vel_all = b.add(SensorKind::SubtreeLinVel(b.id(a)));
    let mom_all = b.add(SensorKind::SubtreeAngMom(b.id(a)));
    b.sense();
    let c0 = Vec3::new((2.0 * 0.5 + 3.0 * 1.0) / 6.0, y, 0.0);
    assert!(
        close(b.v3(com_all), c0, 1e-12),
        "whole chain {}",
        b.v3(com_all)
    );
    assert!(
        close(b.v3(com_tail), Vec3::new(0.8, y, 0.0), 1e-12),
        "tail {}",
        b.v3(com_tail)
    );
    b.step();
    let (c1, v1, l1) = (b.v3(com_all), b.v3(vel_all), b.v3(mom_all));
    assert!(l1.z > 0.0, "spinning chain carries angular momentum {l1}");
    let t = 0.5;
    b.run(t);
    let fall = c1 + v1 * t - Vec3::Y * (0.5 * G * t * t);
    assert!(
        close(b.v3(com_all), fall, 0.5 * G * t * DT * 1.01),
        "ballistic {}",
        b.v3(com_all)
    );
    assert!(
        close(b.v3(vel_all), v1 - Vec3::Y * G * t, 1e-6),
        "velocity {}",
        b.v3(vel_all)
    );
    assert!(
        close(b.v3(mom_all), l1, 0.02 * l1.length()),
        "momentum {} vs {l1}",
        b.v3(mom_all)
    );
}

#[test]
fn noise_repeats_for_a_seed_and_has_its_deviation() {
    let run = |seed: u64| {
        let mut world = RigidWorld::new().unwrap();
        world.scene.set_gravity(Vec3::ZERO).unwrap();
        let sat = body(&mut world, Vec3::ZERO, 1.0, Vec3::splat(1.0));
        world
            .scene
            .set_body_velocity(
                sat,
                SpatialVector::new(Vec3::ZERO, Vec3::new(0.0, 0.5, 0.0)),
            )
            .unwrap();
        let mut b = Bench::new(world, seed);
        let gyro = b.add(
            Sensor::from(SensorKind::Gyro(Mount::at(b.id(sat), Vec3::ZERO)))
                .with_noise(Noise::white(0.01)),
        );
        let mut samples = Vec::new();
        for _ in 0..2000 {
            b.step();
            let t = b.rig.truth(gyro);
            samples.push(b.v3(gyro) - Vec3::new(t[0], t[1], t[2]));
        }
        samples
    };
    let (a, again, other) = (run(7), run(7), run(8));
    assert_eq!(a, again);
    assert_ne!(a, other);
    let var = a.iter().map(|e| e.length_squared()).sum::<Real>() / (3 * a.len()) as Real;
    assert!((var.sqrt() - 0.01).abs() < 0.001, "std {}", var.sqrt());
}

#[test]
fn sampling_period_and_delay_shape_the_delivered_reading() {
    let mut world = RigidWorld::new().unwrap();
    let ball = body(
        &mut world,
        Vec3::new(0.0, 50.0, 0.0),
        1.0,
        Vec3::splat(0.01),
    );
    let mut b = Bench::new(world, 3);
    let clock = b.add(SensorKind::Clock);
    let delayed = b.add(Sensor::from(SensorKind::Clock).with_timing(Timing {
        period: 4.0 * DT,
        phase: 0.0,
        delay: 2.0 * DT,
    }));
    let speed = b.add(
        Sensor::from(SensorKind::Velocimeter(Mount::at(b.id(ball), Vec3::ZERO))).with_cutoff(0.5),
    );
    let mut deliveries = Vec::new();
    b.sense();
    for _ in 0..30 {
        b.step();
        if b.rig.fresh(delayed) {
            deliveries.push((b.s(clock) / DT).round() as i64);
            assert!((b.s(clock) - b.s(delayed) - 2.0 * DT).abs() < 1e-9);
        }
    }
    assert_eq!(deliveries[..3], [2, 6, 10]);
    assert_eq!(b.v3(speed).y, -0.5, "cutoff clamps |v|");
}

#[test]
fn joint_sensors_read_coordinates_of_each_joint_kind() {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::new(0.0, -G, 0.0)).unwrap();
    let base = Vec3::new(0.0, 5.0, 0.0);
    let ball_child = body(
        &mut world,
        base - Vec3::Y * 0.6 + Vec3::X * 0.3,
        1.0,
        Vec3::splat(0.01),
    );
    let ball = joint(&mut world, None, ball_child, JointType::Ball, base, Vec3::Z);
    let hinge_child = body(
        &mut world,
        base - Vec3::Y * 0.6 + Vec3::X * 0.9,
        1.0,
        Vec3::splat(0.01),
    );
    let hinge = joint(
        &mut world,
        Some(ball_child),
        hinge_child,
        JointType::Revolute,
        base - Vec3::Y * 0.6 + Vec3::X * 0.5,
        Vec3::Z,
    );
    let rail = Vec3::new(3.0, 5.0, 0.0);
    let slider = body(&mut world, rail, 1.0, Vec3::splat(0.01));
    let prismatic = joint(
        &mut world,
        None,
        slider,
        JointType::Prismatic,
        rail,
        Vec3::Y,
    );
    let mut b = Bench::new(world, 1);
    let (ball, hinge, prismatic) = (b.joint(ball), b.joint(hinge), b.joint(prismatic));
    let quat = b.add(SensorKind::BallQuat(ball));
    let ball_rate = b.add(SensorKind::BallAngVel(ball));
    let ball_pos = b.add(SensorKind::JointPos(ball));
    let angle = b.add(SensorKind::JointPos(hinge));
    let rate = b.add(SensorKind::JointVel(hinge));
    let slide = b.add(SensorKind::JointPos(prismatic));
    let slide_rate = b.add(SensorKind::JointVel(prismatic));
    b.run(0.4);
    assert_eq!(b.rig.read(ball_pos), b.rig.read(quat));
    let q = b.rig.read_quat(quat);
    let rotation = b.pose(ball_child).rotation;
    assert!(
        q.dot(rotation).abs() > 1.0 - 1e-9,
        "ball quaternion {q:?} vs body {rotation:?}"
    );
    let w = rotation.inverse() * b.velocity(ball_child).angular;
    assert!(
        close(b.v3(ball_rate), w, 1e-9),
        "ball rate {} vs {w}",
        b.v3(ball_rate)
    );
    let relative = rotation.inverse() * b.pose(hinge_child).rotation;
    let (axis, theta) = relative.to_axis_angle();
    let expected = theta * axis.z.signum();
    assert!(
        (b.s(angle) - expected).abs() < 1e-9,
        "hinge {} vs {expected}",
        b.s(angle)
    );
    let wrel =
        (rotation * Vec3::Z).dot(b.velocity(hinge_child).angular - b.velocity(ball_child).angular);
    assert!(
        (b.s(rate) - wrel).abs() < 1e-6,
        "hinge rate {} vs {wrel}",
        b.s(rate)
    );
    let drop = b.pose(slider).position.y - rail.y;
    assert!(
        (b.s(slide) - drop).abs() < 1e-9 && drop < -0.5,
        "slide {} vs {drop}",
        b.s(slide)
    );
    let vy = b.velocity(slider).linear.y;
    assert!(
        (b.s(slide_rate) - vy).abs() < 1e-9,
        "slide rate {} vs {vy}",
        b.s(slide_rate)
    );
}

#[test]
fn limit_and_actuator_sensors_read_the_stop_and_the_drive() {
    let mut world = RigidWorld::new().unwrap();
    let pivot = Vec3::new(0.0, 2.0, 0.0);
    let arm = body(&mut world, pivot + Vec3::X * 0.5, 1.0, Vec3::splat(0.01));
    let held = joint(&mut world, None, arm, JointType::Revolute, pivot, Vec3::Z);
    world
        .scene
        .set_joint_limits(held, JointAxis::AngX, Some([0.0, 1.0]))
        .unwrap();
    let other = Vec3::new(3.0, 2.0, 0.0);
    let driven_arm = body(&mut world, other + Vec3::X * 0.5, 1.0, Vec3::splat(0.01));
    let driven = joint(
        &mut world,
        None,
        driven_arm,
        JointType::Revolute,
        other,
        Vec3::Z,
    );
    world
        .scene
        .set_joint_motor(
            driven,
            JointAxis::AngX,
            JointMotor {
                mode: JointTargetMode::Position,
                target_position: 0.3,
                stiffness: 400.0,
                damping: 40.0,
                max_force: 1.0e3,
                ..JointMotor::default()
            },
        )
        .unwrap();
    let mut b = Bench::new(world, 1);
    let (held, driven) = (b.joint(held), b.joint(driven));
    let limit_pos = b.add(SensorKind::JointLimitPos(held));
    let limit_vel = b.add(SensorKind::JointLimitVel(held));
    let limit_frc = b.add(SensorKind::JointLimitFrc(held));
    let free_limit = b.add(SensorKind::JointLimitFrc(driven));
    let axis = Actuator {
        joint: driven,
        axis: 0,
    };
    let pos = b.add(SensorKind::ActuatorPos(axis));
    let frc = b.add(SensorKind::ActuatorFrc(axis));
    let joint_frc = b.add(SensorKind::JointActuatorFrc(driven));
    b.run(3.0);
    assert!(
        b.s(limit_pos) <= 0.0 && b.s(limit_pos) > -0.05,
        "limit pos {}",
        b.s(limit_pos)
    );
    assert!(b.s(limit_vel).abs() < 1e-3, "limit vel {}", b.s(limit_vel));
    let hold = 0.5 * G;
    assert!(
        (b.s(limit_frc) - hold).abs() < 0.02 * hold,
        "limit force {}",
        b.s(limit_frc)
    );
    assert_eq!(b.s(free_limit), 0.0);
    let q = b.s(pos);
    assert!((q - 0.3).abs() < 0.05, "drive angle {q}");
    let gravity_torque = 0.5 * G * q.cos();
    assert!(
        (b.s(frc) - gravity_torque).abs() < 0.02 * gravity_torque,
        "drive {}",
        b.s(frc)
    );
    assert_eq!(b.s(frc), b.s(joint_frc));
}

#[test]
fn frame_sensors_resolve_in_a_reference_frame() {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let a = body(&mut world, Vec3::new(0.0, 1.0, 0.0), 1.0, Vec3::splat(0.1));
    let c = body(&mut world, Vec3::new(2.0, 1.0, 0.5), 1.0, Vec3::splat(0.1));
    world
        .scene
        .set_body_velocity(
            a,
            SpatialVector::new(Vec3::new(0.1, 0.0, 0.0), Vec3::new(0.0, 0.8, 0.0)),
        )
        .unwrap();
    world
        .scene
        .set_body_velocity(
            c,
            SpatialVector::new(Vec3::new(0.0, 0.3, 0.0), Vec3::new(0.2, 0.0, 0.0)),
        )
        .unwrap();
    let mut b = Bench::new(world, 1);
    let (ra, rc) = (FrameRef::XBody(b.id(a)), FrameRef::XBody(b.id(c)));
    let pos = b.add(SensorKind::FramePos {
        obj: rc,
        reference: Some(ra),
    });
    let quat = b.add(SensorKind::FrameQuat {
        obj: rc,
        reference: Some(ra),
    });
    let zaxis = b.add(SensorKind::FrameZAxis {
        obj: rc,
        reference: Some(ra),
    });
    let linvel = b.add(SensorKind::FrameLinVel {
        obj: rc,
        reference: Some(ra),
    });
    let angvel = b.add(SensorKind::FrameAngVel {
        obj: rc,
        reference: Some(ra),
    });
    let acc = b.add(SensorKind::FrameLinAcc(rc));
    b.run(0.7);
    let (pa, pc) = (b.pose(a), b.pose(c));
    let (va, vc) = (b.velocity(a), b.velocity(c));
    let inv = pa.rotation.inverse();
    assert!(close(b.v3(pos), inv * (pc.position - pa.position), 1e-12));
    assert!(b.rig.read_quat(quat).dot(inv * pc.rotation).abs() > 1.0 - 1e-12);
    assert!(close(b.v3(zaxis), inv * (pc.rotation * Vec3::Z), 1e-12));
    let rel = inv * (vc.linear - va.linear - va.angular.cross(pc.position - pa.position));
    assert!(close(b.v3(linvel), rel, 1e-12), "{} vs {rel}", b.v3(linvel));
    assert!(close(b.v3(angvel), inv * (vc.angular - va.angular), 1e-12));
    assert!(b.v3(acc).length() < 1e-6, "coasting {}", b.v3(acc));
}

#[test]
fn rangefinder_camera_and_distance_sensors_see_the_geometry() {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    ground(&mut world);
    let drone = body(&mut world, Vec3::new(0.0, 1.5, 0.0), 1.0, Vec3::splat(0.01));
    let hull = collider(
        &mut world,
        Some(drone),
        ColliderGeometry::Ball { radius: 0.2 },
        Vec3::ZERO,
    );
    let probe = body(&mut world, Vec3::new(1.0, 1.5, 0.0), 1.0, Vec3::splat(0.01));
    let tip = collider(
        &mut world,
        Some(probe),
        ColliderGeometry::Ball { radius: 0.3 },
        Vec3::ZERO,
    );
    let mut b = Bench::new(world, 1);
    let down = Quat::from_rotation_x(FRAC_PI_2);
    let range = b.add(SensorKind::Rangefinder(Mount::new(
        b.id(drone),
        Transform::from_rotation(down),
    )));
    let sideways = b.add(SensorKind::Rangefinder(Mount::new(
        b.id(drone),
        Transform::from_rotation(Quat::from_rotation_x(-FRAC_PI_2)),
    )));
    let camera = Camera {
        mount: Mount::new(
            b.id(drone),
            Transform::from_rotation(Quat::from_rotation_y(-FRAC_PI_2)),
        ),
        fovy: PI / 3.0,
        width: 640,
        height: 480,
    };
    let pixel = b.add(SensorKind::CamProjection {
        target: FrameRef::XBody(b.id(probe)),
        camera,
    });
    let (sa, sb) = (GeomSet::Shape(b.shape(hull)), GeomSet::Shape(b.shape(tip)));
    let dist = b.add(SensorKind::Distance {
        a: sa,
        b: sb,
        cutoff: 5.0,
    });
    let normal = b.add(SensorKind::Normal {
        a: sa,
        b: sb,
        cutoff: 5.0,
    });
    let fromto = b.add(SensorKind::FromTo {
        a: sa,
        b: sb,
        cutoff: 5.0,
    });
    let far = b.add(SensorKind::Distance {
        a: sa,
        b: sb,
        cutoff: 0.1,
    });
    let mut caster = CpuRaycaster::default();
    let mut rays = RigidRays {
        scene: &b.world.scene,
        caster: &mut caster,
    };
    let frame = b.readout.frame(&b.world).with_rays(&mut rays);
    b.rig.evaluate(frame).unwrap();
    assert!((b.s(range) - 1.5).abs() < 1e-9, "range {}", b.s(range));
    assert_eq!(b.s(sideways), -1.0, "nothing above");
    let p = b.rig.read(pixel);
    assert!(
        (p[0] - 320.0).abs() < 1e-9 && (p[1] - 240.0).abs() < 1e-9,
        "probe centred {p:?}"
    );
    assert!((b.s(dist) - 0.5).abs() < 1e-9, "distance {}", b.s(dist));
    assert!(
        close(b.v3(normal), Vec3::X, 1e-9),
        "normal {}",
        b.v3(normal)
    );
    let ft = b.rig.read(fromto);
    assert!(close(
        Vec3::new(ft[0], ft[1], ft[2]),
        Vec3::new(0.2, 1.5, 0.0),
        1e-9
    ));
    assert!(close(
        Vec3::new(ft[3], ft[4], ft[5]),
        Vec3::new(0.7, 1.5, 0.0),
        1e-9
    ));
    assert_eq!(
        b.s(far),
        0.1,
        "past the cutoff the distance reads the cutoff"
    );
}
