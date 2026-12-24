use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::track_forces::TrackDesc;
use molla_vehicle::track::{TrackMaterial, TrackMotor};

fn fixture(ground: bool, friction: f64) -> (RigidWorld, BodyHandle, [BodyHandle; 2]) {
    fixture_with(ground, friction, TrackMaterial::default(), 0.2)
}

/// Two box belts on one chassis, at `height` the belts rest on the ground without load.
fn fixture_with(
    ground: bool,
    friction: f64,
    material: TrackMaterial,
    height: f64,
) -> (RigidWorld, BodyHandle, [BodyHandle; 2]) {
    let mut w = RigidWorld::new().unwrap();
    w.scene
        .set_gravity(if ground { -Vec3::Y * 9.81 } else { Vec3::ZERO })
        .unwrap();
    if ground {
        let mut g = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(20.0, 0.1, 20.0),
        });
        g.pose = Transform::from_translation(-Vec3::Y * 0.1);
        g.friction = friction;
        w.scene.insert_collider(g).unwrap();
    }
    let chassis = w
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(Vec3::Y * height)),
            additional_mass: Some(MassProperties {
                mass: 734.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(120.0)),
            }),
            ..Default::default()
        })
        .unwrap();
    let rotors = [-1.0, 1.0].map(|side| {
        let mut belt = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(0.09, 0.06, 0.54),
        });
        belt.parent = Some(chassis);
        belt.pose = Transform::from_translation(Vec3::new(side * 0.41, -0.08, 0.0));
        belt.friction = 0.0;
        let contact = w.scene.insert_collider(belt).unwrap();
        let offset = Vec3::new(side * 0.41, 0.28, -0.40);
        let rotor = w
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new()
                    .with_pose(Transform::from_translation(Vec3::Y * height + offset)),
                additional_mass: Some(MassProperties {
                    mass: 8.0,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(Vec3::splat(0.3)),
                }),
                ..Default::default()
            })
            .unwrap();
        let joint = w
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
        w.tracks
            .insert(
                &w.scene,
                TrackDesc {
                    carrier: chassis,
                    sprocket: rotor,
                    spin_joint: joint,
                    contact_colliders: vec![contact],
                    local_axle: Vec3::X,
                    local_forward: Vec3::Z,
                    pitch_radius: 0.111,
                    material,
                    motor: TrackMotor::default(),
                },
            )
            .unwrap();
        rotor
    });
    (w, chassis, rotors)
}

fn run(w: &mut RigidWorld, count: usize) {
    for _ in 0..count {
        w.step(1.0 / 120.0).unwrap();
    }
}

#[test]
fn airborne_sprockets_spin_without_linear_propulsion() {
    let (mut w, _, rotors) = fixture(false, 0.85);
    for r in rotors {
        w.tracks.set_speed(r, 0.4).unwrap();
    }
    run(&mut w, 240);
    for r in rotors {
        let sample = w.tracks.sample(&w.scene, r).unwrap();
        assert!(sample.travel > 0.5 && sample.contacts == 0, "{sample:?}");
    }
    let mut momentum = Vec3::ZERO;
    for (id, _) in w.scene.bodies() {
        momentum += w.scene.body_velocity(id).unwrap().linear
            * w.scene.body_mass_properties(id).unwrap().mass;
    }
    assert!(momentum.length() < 1e-5, "{momentum:?}");
}

#[test]
fn grounded_sprocket_torque_produces_forward_and_reverse_motion() {
    for sign in [-1.0, 1.0] {
        let (mut w, chassis, rotors) = fixture(true, 0.85);
        run(&mut w, 120);
        let start = w.scene.body_pose(chassis).unwrap().position;
        for r in rotors {
            w.tracks.set_speed(r, sign * 0.4).unwrap();
        }
        run(&mut w, 480);
        let delta = w.scene.body_pose(chassis).unwrap().position - start;
        assert!(
            delta.z * sign > 0.4,
            "{delta:?}, {:?}",
            w.tracks.sample(&w.scene, rotors[0])
        );
        assert!(delta.x.abs() < 0.05 && delta.y.abs() < 0.05, "{delta:?}");
    }
}

#[test]
fn frictionless_surface_allows_belt_slip_without_propulsion() {
    let (mut w, chassis, rotors) = fixture(true, 0.0);
    run(&mut w, 120);
    let start = w.scene.body_pose(chassis).unwrap().position;
    for r in rotors {
        w.tracks.set_speed(r, 0.4).unwrap();
    }
    run(&mut w, 240);
    assert!((w.scene.body_pose(chassis).unwrap().position.z - start.z).abs() < 0.01);
    for r in rotors {
        let s = w.tracks.sample(&w.scene, r).unwrap();
        assert!(
            s.travel > 0.5 && s.longitudinal_force == 0.0 && s.contacts > 0,
            "{s:?}"
        );
    }
}

#[test]
fn opposed_tracks_pivot_and_stop_without_setting_body_velocity() {
    let (mut w, chassis, rotors) = fixture(true, 0.85);
    run(&mut w, 120);
    w.tracks.set_speed(rotors[0], 0.4).unwrap();
    w.tracks.set_speed(rotors[1], -0.4).unwrap();
    run(&mut w, 480);
    let v = w.scene.body_velocity(chassis).unwrap();
    assert!(v.angular.y.abs() > 0.05, "{v:?}");
    assert!(v.linear.length() < 0.1, "{v:?}");
    for r in rotors {
        w.tracks.set_speed(r, 0.0).unwrap();
    }
    run(&mut w, 360);
    let v = w.scene.body_velocity(chassis).unwrap();
    assert!(
        v.angular.length() < 0.02 && v.linear.length() < 0.02,
        "{v:?}"
    );
}

#[test]
fn invalid_commands_and_removed_bodies_do_not_leave_forces() {
    let (mut w, _, rotors) = fixture(false, 0.85);
    assert!(w.tracks.set_speed(rotors[0], f64::NAN).is_err());
    let before = w.tracks.sample(&w.scene, rotors[0]).unwrap().travel;
    assert!(w.step(f64::NAN).is_err());
    assert_eq!(w.tracks.sample(&w.scene, rotors[0]).unwrap().travel, before);
    w.tracks.set_speed(rotors[0], 0.4).unwrap();
    let state_before = w.scene.state().joint_q.host().unwrap().to_vec();
    assert!(
        w.step_with_forces(
            1.0 / 120.0,
            |_, _| false,
            |_, _, _, _| { Err(molla_core::Error::Solver("fixture force failure".into())) }
        )
        .is_err()
    );
    assert_eq!(w.tracks.sample(&w.scene, rotors[0]).unwrap().travel, before);
    assert_eq!(
        w.scene.state().joint_q.host().unwrap(),
        state_before.as_slice()
    );
    w.scene.remove_body(rotors[0]).unwrap();
    run(&mut w, 1);
    assert!(w.tracks.sample(&w.scene, rotors[0]).is_none());
    w.tracks.clear();
    assert!(w.tracks.is_empty());
    assert!(
        w.scene
            .state()
            .body_f
            .host()
            .unwrap()
            .iter()
            .all(|&f| f == SpatialVector::ZERO)
    );
}

#[test]
fn dynamic_ground_receives_equal_opposite_contact_reaction() {
    let (mut w, chassis, rotors) = fixture(false, 0.85);
    let platform = w
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(-Vec3::Y * 0.1)),
            additional_mass: Some(MassProperties {
                mass: 5000.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(10000.0)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut collider = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(10.0, 0.1, 10.0),
    });
    collider.parent = Some(platform);
    collider.friction = 0.85;
    w.scene.insert_collider(collider).unwrap();
    let mut pose = w.scene.body_pose(chassis).unwrap();
    pose.position.y = 0.13;
    w.scene.set_body_poses(&[(chassis, pose)], true).unwrap();
    for r in rotors {
        w.tracks.set_speed(r, 0.4).unwrap();
    }
    for _ in 0..3 {
        w.step(1.0 / 960.0).unwrap();
    }
    let mut momentum = Vec3::ZERO;
    let mut angular = Vec3::ZERO;
    for (id, _) in w.scene.bodies() {
        let mass = w.scene.body_mass_properties(id).unwrap();
        let velocity = w.scene.body_velocity(id).unwrap();
        let rotation = Mat3::from_quat(w.scene.body_pose(id).unwrap().rotation);
        let p = velocity.linear * mass.mass;
        momentum += p;
        angular += rotation * mass.inertia * rotation.transpose() * velocity.angular
            + w.scene.body_world_com(id).unwrap().cross(p);
    }
    assert!(w.scene.body_velocity(platform).unwrap().linear.z < -1e-7);
    assert!(momentum.length() < 1e-6, "{momentum:?}");
    assert!(angular.length() < 1e-3, "{angular:?}");
}

#[test]
fn fixed_substeps_are_independent_of_outer_step_rate() {
    let mut results = Vec::new();
    for hz in [60, 120, 240] {
        let (mut w, chassis, rotors) = fixture(true, 0.85);
        w.solver.substeps = 960 / hz;
        for _ in 0..hz {
            w.step(1.0 / hz as f64).unwrap();
        }
        w.tracks.set_speed(rotors[0], 0.4).unwrap();
        w.tracks.set_speed(rotors[1], 0.3).unwrap();
        for _ in 0..hz * 2 {
            w.step(1.0 / hz as f64).unwrap();
        }
        results.push((
            w.scene.body_pose(chassis).unwrap(),
            w.tracks.sample(&w.scene, rotors[0]).unwrap().travel,
        ));
    }
    for (pose, travel) in &results[1..] {
        assert!(
            (pose.position - results[0].0.position).length() < 1e-8,
            "{results:?}"
        );
        assert!((travel - results[0].1).abs() < 1e-8, "{results:?}");
    }
}

#[test]
fn excluded_ground_has_no_traction_and_external_impulses_do_not_disable_tracks() {
    let (mut w, chassis, rotors) = fixture(true, 0.85);
    run(&mut w, 120);
    for r in rotors {
        w.tracks.set_speed(r, 0.4).unwrap();
    }
    w.apply_body_impulse_with_wake(chassis, SpatialVector::new(Vec3::X, Vec3::ZERO), true)
        .unwrap();
    w.step(1.0 / 120.0).unwrap();
    assert!(w.tracks.sample(&w.scene, rotors[0]).unwrap().contacts > 0);
    w.step_filtered(1.0 / 120.0, |_, _| true).unwrap();
    for r in rotors {
        let s = w.tracks.sample(&w.scene, r).unwrap();
        assert_eq!(s.contacts, 0);
        assert_eq!(s.longitudinal_force, 0.0);
    }
}

#[test]
fn uphill_drive_and_blocking_obstacle_remain_finite() {
    let (mut w, chassis, rotors) = fixture(true, 0.85);
    let ground = w
        .scene
        .colliders()
        .find(|(_, c)| c.parent.is_none())
        .unwrap()
        .0;
    w.scene
        .set_collider_pose(
            ground,
            Transform::new(-Vec3::Y * 0.1, Quat::from_rotation_x(0.08)),
        )
        .unwrap();
    run(&mut w, 120);
    let start = w.scene.body_pose(chassis).unwrap().position;
    for r in rotors {
        w.tracks.set_speed(r, -0.4).unwrap();
    }
    run(&mut w, 480);
    let delta = w.scene.body_pose(chassis).unwrap().position - start;
    assert!(delta.z < -0.3 && delta.y > 0.0, "{delta:?}");

    let (mut w, chassis, rotors) = fixture(true, 0.85);
    let mut wall = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(2.0, 0.5, 0.1),
    });
    wall.pose = Transform::from_translation(Vec3::new(0.0, 0.5, 1.0));
    w.scene.insert_collider(wall).unwrap();
    for r in rotors {
        w.tracks.set_speed(r, 0.4).unwrap();
    }
    run(&mut w, 480);
    let pose = w.scene.body_pose(chassis).unwrap();
    let velocity = w.scene.body_velocity(chassis).unwrap();
    assert!(pose.position.z > 0.1 && pose.position.z < 0.5, "{pose:?}");
    assert!(
        velocity.linear.length() < 0.5 && velocity.angular.length() < 0.5,
        "{velocity:?}"
    );
}

#[test]
fn inactive_drive_is_pruned_and_sleep_cannot_skip_motor_commands() {
    let (mut w, chassis, rotors) = fixture(true, 0.85);
    run(&mut w, 120);
    w.sleep_body(chassis).unwrap();
    for r in rotors {
        w.tracks.set_speed(r, 0.4).unwrap();
    }
    run(&mut w, 60);
    assert!(!w.is_sleeping(chassis));
    assert!(w.scene.body_velocity(chassis).unwrap().linear.z > 0.1);
    w.scene.set_body_enabled(rotors[0], false).unwrap();
    run(&mut w, 1);
    assert!(w.tracks.sample(&w.scene, rotors[0]).is_none());
    assert!(w.tracks.set_speed(rotors[0], 0.4).is_err());
}

/// Replaces the fixture motors with ones strong enough to slide the belts.
fn strong_motors(w: &mut RigidWorld, rotors: [BodyHandle; 2]) {
    for r in rotors {
        let mut desc = w.tracks.descriptor(r).unwrap().clone();
        desc.motor = TrackMotor {
            max_torque: 3000.0,
            max_power: 1e5,
            speed_gain: 2000.0,
        };
        w.tracks.insert(&w.scene, desc).unwrap();
    }
}

fn weight(w: &RigidWorld) -> f64 {
    w.scene
        .bodies()
        .map(|(id, _)| w.scene.body_mass_properties(id).unwrap().mass)
        .sum::<f64>()
        * 9.81
}

#[test]
fn slow_full_slip_pulls_mu_w_without_chatter() {
    for belt in [0.1, 0.3, 0.6] {
        let (mut w, chassis, rotors) = fixture(true, 1.0);
        strong_motors(&mut w, rotors);
        run(&mut w, 120);
        let index = w.scene.body_index(chassis).unwrap().index();
        let anchor = w.scene.body_pose(chassis).unwrap().position.z;
        for r in rotors {
            w.tracks.set_speed(r, belt).unwrap();
        }
        let mut pulls = Vec::new();
        for _ in 0..480 {
            let mut pull = 0.0;
            w.step_with_forces(
                1.0 / 120.0,
                |_, _| false,
                |_, state, _, forces| {
                    let pose = state.body_q.host()?[index];
                    let twist = state.body_qd.host()?[index];
                    let force = -4e5 * (pose.position.z - anchor) - 2e4 * twist.linear.z;
                    pull = -force;
                    forces[index].linear += Vec3::Z * force;
                    Ok(())
                },
            )
            .unwrap();
            pulls.push(pull);
        }
        let late = &pulls[360..];
        let mean = late.iter().sum::<f64>() / late.len() as f64;
        let jump = late
            .windows(2)
            .map(|p| (p[1] - p[0]).abs())
            .fold(0.0, f64::max);
        let want = 0.85 * weight(&w);
        eprintln!("belt {belt} m/s: pull {mean} N, mu W {want} N, jump {jump} N");
        assert!(
            (mean / want - 1.0).abs() < 0.02,
            "belt {belt} m/s: pull {mean} N vs mu W {want} N"
        );
        assert!(jump < 1e-3 * want, "belt {belt} m/s: pull jumps {jump} N");
        for r in rotors {
            let s = w.tracks.sample(&w.scene, r).unwrap();
            let servo = 2000.0 * (belt / 0.111 - s.angular_velocity);
            assert!(
                (s.motor_torque / servo - 1.0).abs() < 0.01,
                "belt {belt} m/s: servo torque {} vs gain times error {servo}",
                s.motor_torque
            );
        }
    }
}

#[test]
fn held_tracks_stand_on_slopes_below_the_friction_angle() {
    for (name, slope, axis, mu) in [
        ("uphill", 25f64.to_radians(), Vec3::Z, 0.85),
        ("sideways", 20f64.to_radians(), Vec3::X, 0.65),
    ] {
        assert!(slope.tan() < mu);
        let (mut w, chassis, rotors) = fixture(true, 1.0);
        strong_motors(&mut w, rotors);
        lock_motors(&mut w, rotors);
        w.scene
            .set_gravity((-Vec3::Y * slope.cos() - axis * slope.sin()) * 9.81)
            .unwrap();
        for r in rotors {
            w.tracks.set_speed(r, 0.0).unwrap();
        }
        run(&mut w, 240);
        let start = w.scene.body_pose(chassis).unwrap().position;
        run(&mut w, 1200);
        let creep = w.scene.body_pose(chassis).unwrap().position - start;
        eprintln!("{name}: creep {} m over 10 s", creep.length());
        assert!(
            creep.length() < 5e-4,
            "{name}: held tracks creep {creep:?} m over 10 s"
        );
    }
}

/// Makes the sprocket servos stiff enough to stand for a locked sprocket.
fn lock_motors(w: &mut RigidWorld, rotors: [BodyHandle; 2]) {
    for r in rotors {
        let mut desc = w.tracks.descriptor(r).unwrap().clone();
        desc.motor.speed_gain = 1e7;
        w.tracks.insert(&w.scene, desc).unwrap();
    }
}

/// Gives both sprockets of the fixture the servo `motor`.
fn set_motors(w: &mut RigidWorld, rotors: [BodyHandle; 2], motor: TrackMotor) {
    for r in rotors {
        let mut desc = w.tracks.descriptor(r).unwrap().clone();
        desc.motor = motor;
        w.tracks.insert(&w.scene, desc).unwrap();
    }
}

#[test]
fn servo_caps_set_the_stall_pull_and_the_power_limited_speed() {
    let radius = 0.111;
    let (mut w, chassis, rotors) = fixture(true, 1.0);
    let cap = 150.0;
    set_motors(
        &mut w,
        rotors,
        TrackMotor {
            max_torque: cap,
            max_power: 1e6,
            speed_gain: 2000.0,
        },
    );
    run(&mut w, 120);
    let index = w.scene.body_index(chassis).unwrap().index();
    let anchor = w.scene.body_pose(chassis).unwrap().position.z;
    for r in rotors {
        w.tracks.set_speed(r, 0.5).unwrap();
    }
    let mut pull = 0.0;
    for _ in 0..480 {
        w.step_with_forces(
            1.0 / 120.0,
            |_, _| false,
            |_, state, _, forces| {
                let pose = state.body_q.host()?[index];
                let twist = state.body_qd.host()?[index];
                let force = -4e5 * (pose.position.z - anchor) - 2e4 * twist.linear.z;
                pull = -force;
                forces[index].linear += Vec3::Z * force;
                Ok(())
            },
        )
        .unwrap();
    }
    let stall = 2.0 * cap / radius;
    eprintln!("stall pull {pull} N vs 2 cap / r {stall} N");
    assert!(
        (pull / stall - 1.0).abs() < 1e-3,
        "stall pull {pull} N vs {stall} N"
    );
    for r in rotors {
        let torque = w.tracks.sample(&w.scene, r).unwrap().motor_torque;
        assert!((torque - cap).abs() < 1e-9, "stalled servo torque {torque}");
    }

    let (mut w, chassis, rotors) = fixture(true, 1.0);
    let (power, drag) = (500.0, 2000.0);
    set_motors(
        &mut w,
        rotors,
        TrackMotor {
            max_torque: 1e4,
            max_power: power,
            speed_gain: 1e5,
        },
    );
    run(&mut w, 120);
    let index = w.scene.body_index(chassis).unwrap().index();
    for r in rotors {
        w.tracks.set_speed(r, 2.0).unwrap();
    }
    for _ in 0..720 {
        w.step_with_forces(
            1.0 / 120.0,
            |_, _| false,
            |_, state, _, forces| {
                let twist = state.body_qd.host()?[index];
                forces[index].linear.z -= drag * twist.linear.z;
                Ok(())
            },
        )
        .unwrap();
    }
    let speed = w.scene.body_velocity(chassis).unwrap().linear.z;
    let want = (2.0 * power / drag).sqrt();
    eprintln!("power-limited speed {speed} m/s vs sqrt(2 P / c) {want} m/s");
    assert!(
        (speed / want - 1.0).abs() < 0.01,
        "power-limited speed {speed} m/s vs {want} m/s"
    );
    for r in rotors {
        let s = w.tracks.sample(&w.scene, r).unwrap();
        let limit = power / s.angular_velocity.abs();
        assert!(
            (s.motor_torque / limit - 1.0).abs() < 0.01,
            "servo torque {} vs P / omega {limit}",
            s.motor_torque
        );
    }
}

#[test]
fn tracks_sink_by_the_material_sinkage_with_its_damping_ratio() {
    for (sinkage, ratio) in [(0.003, 0.7), (0.008, 0.3)] {
        let material = TrackMaterial {
            sinkage,
            damping_ratio: ratio,
            ..Default::default()
        };
        let (mut w, chassis, rotors) = fixture_with(true, 0.85, material, 0.14);
        let mut peak: f64 = 0.0;
        for _ in 0..480 {
            w.step(1.0 / 120.0).unwrap();
            peak = peak.max(0.14 - w.scene.body_pose(chassis).unwrap().position.y);
        }
        let rest = 0.14 - w.scene.body_pose(chassis).unwrap().position.y;
        let overshoot = (-std::f64::consts::PI * ratio / (1.0 - ratio * ratio).sqrt()).exp();
        let sample = w.tracks.sample(&w.scene, rotors[0]).unwrap();
        eprintln!(
            "sinkage {rest} of {sinkage}, peak {peak} vs {}, {} contacts carry {} N of {} N",
            sinkage * (1.0 + overshoot),
            sample.contacts,
            sample.normal_load,
            weight(&w) / 2.0
        );
        assert!(
            (rest / sinkage - 1.0).abs() < 1e-3,
            "static sinkage {rest} m vs {sinkage} m"
        );
        assert!(
            (peak / (sinkage * (1.0 + overshoot)) - 1.0).abs() < 0.01,
            "first peak {peak} m vs step response {} m",
            sinkage * (1.0 + overshoot)
        );
        assert!(sample.contacts > 1);
        assert!((sample.normal_load / (weight(&w) / 2.0) - 1.0).abs() < 1e-3);
    }
}

/// Height of a dynamic slab resting on the static ground after `seconds`,
/// with the track fixture on it or with its mass added to the slab.
fn slab_height(machine: bool, seconds: f64) -> f64 {
    let (mut w, carried) = if machine {
        (
            fixture_with(false, 0.85, TrackMaterial::default(), 0.14).0,
            0.0,
        )
    } else {
        (RigidWorld::new().unwrap(), 734.0 + 2.0 * 8.0)
    };
    w.scene.set_gravity(-Vec3::Y * 9.81).unwrap();
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(20.0, 0.1, 20.0),
    });
    ground.pose = Transform::from_translation(-Vec3::Y * 0.3);
    w.scene.insert_collider(ground).unwrap();
    let slab = w
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(-Vec3::Y * 0.1)),
            additional_mass: Some(MassProperties {
                mass: 200.0 + carried,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(600.0)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut top = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(3.0, 0.1, 3.0),
    });
    top.parent = Some(slab);
    top.friction = 0.85;
    w.scene.insert_collider(top).unwrap();
    run(&mut w, (seconds * 120.0) as usize);
    w.scene.body_pose(slab).unwrap().position.y
}

#[test]
fn track_contacts_press_a_dynamic_ground_with_the_machine_weight() {
    let carried = slab_height(true, 6.0);
    let loaded = slab_height(false, 6.0);
    let sinkage = -0.1 - loaded;
    eprintln!("slab under the tracks {carried}, under its own added mass {loaded}");
    assert!(sinkage > 1e-3);
    assert!(
        (carried - loaded).abs() < 1e-3 * sinkage,
        "slab at {carried} m under the tracks vs {loaded} m under the same weight"
    );
}
