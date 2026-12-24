use molla_core::{BodyId, JointId, WorldId};
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::actuator::actuator_transmission;
use molla_sim::tendon::all_tendon_kinematics;
use molla_sim::{
    ActuatorDynamics, BodyParams, Contacts, FixedTendon, GeneralActuator, GeneralActuatorBank,
    GeneralizedForce, Keyframe, Model, ModelBuilder, PointKinematics, SpatialTendon, State,
    TendonTerm, TendonWaypoint, Transmission, eval_body_velocities, eval_fk, tendon_kinematics,
};

fn link(b: &mut ModelBuilder) -> BodyId {
    b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_com(Vec3::new(0.25, 0.0, 0.0))
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.01))),
    )
}

/// Two-link planar arm about Y plus one jointless box.
fn arm() -> (ModelBuilder, [BodyId; 2], [JointId; 2], BodyId) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    b.begin_articulation();
    let l1 = link(&mut b);
    let j1 = b
        .add_joint_revolute(
            BodyId::NONE,
            l1,
            Transform::from_translation(Vec3::new(0.0, 0.0, 1.0)),
            Transform::IDENTITY,
            Vec3::Y,
        )
        .unwrap();
    let l2 = link(&mut b);
    let j2 = b
        .add_joint_revolute(
            l1,
            l2,
            Transform::from_translation(Vec3::new(0.5, 0.0, 0.0)),
            Transform::IDENTITY,
            Vec3::Y,
        )
        .unwrap();
    let free = b.add_body(
        BodyParams::new()
            .with_mass(2.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.02)))
            .with_position(Vec3::new(1.5, 0.3, 0.2)),
    );
    (b, [l1, l2], [j1, j2], free)
}

fn set_state(model: &Model, state: &mut State, q: &[Real], qd: &[Real]) {
    state.joint_q.host_mut().unwrap().copy_from_slice(q);
    state.joint_qd.host_mut().unwrap().copy_from_slice(qd);
    eval_fk(model, state).unwrap();
    eval_body_velocities(model, state).unwrap();
}

#[test]
fn site_pose_follows_its_body_and_world_sites_stay_put() {
    let (mut b, links, _, _) = arm();
    let local = Transform::new(Vec3::new(0.3, 0.1, 0.05), Quat::from_rotation_z(0.4));
    let tip = b.add_site("tip", links[1], local).unwrap();
    let world = b
        .add_site("anchor", BodyId::NONE, Transform::from_translation(Vec3::X))
        .unwrap();
    assert!(b.add_site("tip", links[0], Transform::IDENTITY).is_err());
    assert!(
        b.add_site("ghost", BodyId(99), Transform::IDENTITY)
            .is_err()
    );
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    set_state(&model, &mut state, &[0.3, -0.7], &[0.0, 0.0]);
    let pose = model.site_world_pose(tip, &state).unwrap();
    let expect = state.body_q.host().unwrap()[links[1].index()].compose(&local);
    assert!((pose.position - expect.position).length() < 1e-15);
    assert!(pose.rotation.angle_between(expect.rotation) < 1e-12);
    assert_eq!(
        model.site_world_pose(world, &state).unwrap().position,
        Vec3::X
    );
    assert_eq!(model.site_id("tip"), Some(tip));
}

#[test]
fn keyframe_sets_coordinates_and_resets_jointless_bodies() {
    let (mut b, links, _, free) = arm();
    b.add_keyframe(Keyframe::from_joint_q("bent", vec![0.5, -1.0]).with_joint_qd(vec![0.1, 0.2]))
        .unwrap();
    b.add_keyframe(
        Keyframe::from_joint_q("moved", vec![0.0, 0.0])
            .with_body_pose(free, Transform::from_translation(Vec3::Z)),
    )
    .unwrap();
    assert!(
        b.add_keyframe(Keyframe::from_joint_q("bent", vec![0.0, 0.0]))
            .is_err()
    );
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state.body_q.host_mut().unwrap()[free.index()] = Transform::from_translation(Vec3::splat(9.0));
    model.apply_keyframe("bent", &mut state).unwrap();
    assert_eq!(state.joint_q.host().unwrap(), &[0.5, -1.0]);
    assert_eq!(state.joint_qd.host().unwrap(), &[0.1, 0.2]);
    let mut reference = model.state().unwrap();
    set_state(&model, &mut reference, &[0.5, -1.0], &[0.1, 0.2]);
    for l in links {
        let (a, r) = (
            state.body_q.host().unwrap()[l.index()],
            reference.body_q.host().unwrap()[l.index()],
        );
        assert!((a.position - r.position).length() < 1e-15);
    }
    assert_eq!(
        state.body_q.host().unwrap()[free.index()].position,
        Vec3::new(1.5, 0.3, 0.2)
    );
    model.apply_keyframe("moved", &mut state).unwrap();
    assert_eq!(state.body_q.host().unwrap()[free.index()].position, Vec3::Z);
    assert!(model.apply_keyframe("missing", &mut state).is_err());

    let (mut b, _, _, _) = arm();
    b.add_keyframe(Keyframe::from_joint_q("short", vec![0.0]))
        .unwrap();
    assert!(b.build().is_err());
}

/// Planar wrap length of a span between points at `d0`, `d1` from the axis, `theta` apart.
fn analytic_wrap(d0: Real, d1: Real, theta: Real, r: Real) -> Real {
    (d0 * d0 - r * r).sqrt()
        + (d1 * d1 - r * r).sqrt()
        + r * (theta - (r / d0).acos() - (r / d1).acos())
}

#[test]
fn spatial_tendon_wraps_a_cylinder_at_the_analytic_length() {
    let r = 0.2;
    for &(theta, d0, d1, z0, z1) in &[
        (2.5f64, 0.7, 0.5, 0.0, 0.0),
        (3.0, 1.1, 0.35, 0.0, 0.0),
        (2.8, 0.6, 0.9, -0.3, 0.45),
    ] {
        let mut b = ModelBuilder::new();
        let s0 = b
            .add_site(
                "a",
                BodyId::NONE,
                Transform::from_translation(Vec3::new(d0, 0.0, z0)),
            )
            .unwrap();
        let s1 = b
            .add_site(
                "b",
                BodyId::NONE,
                Transform::from_translation(Vec3::new(d1 * theta.cos(), d1 * theta.sin(), z1)),
            )
            .unwrap();
        let c = b.add_site("c", BodyId::NONE, Transform::IDENTITY).unwrap();
        let t = b
            .add_spatial_tendon(SpatialTendon::new(
                "t",
                vec![
                    TendonWaypoint::Site(s0),
                    TendonWaypoint::WrapCylinder {
                        center_site: c,
                        radius: r,
                        side_site: None,
                    },
                    TendonWaypoint::Site(s1),
                ],
                WorldId(0),
            ))
            .unwrap();
        let model = b.build().unwrap();
        let state = model.state().unwrap();
        let k = tendon_kinematics(&model, &state, t).unwrap();
        let planar = analytic_wrap(d0, d1, theta, r);
        let expect = (planar * planar + (z1 - z0) * (z1 - z0)).sqrt();
        assert!(
            (k.length - expect).abs() < 1e-9,
            "theta {theta}: {} vs {expect}",
            k.length
        );
        assert_eq!(k.arcs.len(), 1);
        for p in [k.arcs[0].first, k.arcs[0].second] {
            assert!(((p.x * p.x + p.y * p.y).sqrt() - r).abs() < 1e-12);
        }
    }
}

#[test]
fn spatial_tendon_wraps_a_sphere_along_a_great_circle() {
    let r = 0.3;
    let (d0, d1, theta): (Real, Real, Real) = (0.8, 0.6, 2.4);
    let mut b = ModelBuilder::new();
    let axis = Vec3::new(0.3, -0.5, 0.8).normalize();
    let e0 = axis.any_orthonormal_vector();
    let e1 = axis.cross(e0);
    let center = Vec3::new(0.2, 0.1, -0.4);
    let s0 = b
        .add_site(
            "a",
            BodyId::NONE,
            Transform::from_translation(center + e0 * d0),
        )
        .unwrap();
    let s1 = b
        .add_site(
            "b",
            BodyId::NONE,
            Transform::from_translation(center + (e0 * theta.cos() + e1 * theta.sin()) * d1),
        )
        .unwrap();
    let c = b
        .add_site(
            "c",
            BodyId::NONE,
            Transform::new(center, Quat::from_rotation_x(0.7)),
        )
        .unwrap();
    let t = b
        .add_spatial_tendon(SpatialTendon::new(
            "t",
            vec![
                TendonWaypoint::Site(s0),
                TendonWaypoint::WrapSphere {
                    center_site: c,
                    radius: r,
                    side_site: None,
                },
                TendonWaypoint::Site(s1),
            ],
            WorldId(0),
        ))
        .unwrap();
    let model = b.build().unwrap();
    let k = tendon_kinematics(&model, &model.state().unwrap(), t).unwrap();
    assert!(
        (k.length - analytic_wrap(d0, d1, theta, r)).abs() < 1e-9,
        "{}",
        k.length
    );
}

#[test]
fn side_site_selects_the_wrap_side_and_inside_wrap_touches_once() {
    let r = 0.2;
    let make = |side: Option<Vec3>, a: Vec3, bp: Vec3| {
        let mut b = ModelBuilder::new();
        let s0 = b
            .add_site("a", BodyId::NONE, Transform::from_translation(a))
            .unwrap();
        let s1 = b
            .add_site("b", BodyId::NONE, Transform::from_translation(bp))
            .unwrap();
        let c = b.add_site("c", BodyId::NONE, Transform::IDENTITY).unwrap();
        let side_site = side.map(|p| {
            b.add_site("s", BodyId::NONE, Transform::from_translation(p))
                .unwrap()
        });
        let t = b
            .add_spatial_tendon(SpatialTendon::new(
                "t",
                vec![
                    TendonWaypoint::Site(s0),
                    TendonWaypoint::WrapCylinder {
                        center_site: c,
                        radius: r,
                        side_site,
                    },
                    TendonWaypoint::Site(s1),
                ],
                WorldId(0),
            ))
            .unwrap();
        let model = b.build().unwrap();
        tendon_kinematics(&model, &model.state().unwrap(), t).unwrap()
    };
    let (a, bp) = (Vec3::new(-0.6, 0.05, 0.0), Vec3::new(0.6, 0.05, 0.0));
    let d = (0.6f64 * 0.6 + 0.05 * 0.05).sqrt();
    let tilt = 0.05f64.atan2(0.6);
    let free = make(None, a, bp);
    let near = analytic_wrap(d, d, std::f64::consts::PI - 2.0 * tilt, r);
    assert!(
        (free.length - near).abs() < 1e-9,
        "{} vs {near}",
        free.length
    );
    let below = make(Some(Vec3::new(0.0, -1.0, 0.0)), a, bp);
    let far = analytic_wrap(d, d, std::f64::consts::PI + 2.0 * tilt, r);
    assert!(
        (below.length - far).abs() < 1e-9,
        "{} vs {far}",
        below.length
    );
    let clear = make(None, Vec3::new(-0.6, 0.5, 0.0), Vec3::new(0.6, 0.5, 0.0));
    assert!(clear.arcs.is_empty() && (clear.length - 1.2).abs() < 1e-12);
    let inside = make(
        Some(Vec3::new(0.0, 0.1, 0.0)),
        Vec3::new(-0.5, 0.3, 0.0),
        Vec3::new(0.5, 0.3, 0.0),
    );
    let p = inside.arcs[0].first;
    assert_eq!(inside.arcs[0].first, inside.arcs[0].second);
    assert!(((p.x * p.x + p.y * p.y).sqrt() - r).abs() < 1e-6);
    assert!(p.y > 0.0 && p.x.abs() < 1e-6);
}

#[test]
fn pulley_divides_the_branch_after_it() {
    let mut b = ModelBuilder::new();
    let p = |b: &mut ModelBuilder, n: &str, x: Real, z: Real| {
        b.add_site(
            n,
            BodyId::NONE,
            Transform::from_translation(Vec3::new(x, 0.0, z)),
        )
        .unwrap()
    };
    let (a, m, c, d) = (
        p(&mut b, "a", 0.0, 0.0),
        p(&mut b, "m", 0.0, 1.0),
        p(&mut b, "c", 0.0, 1.0),
        p(&mut b, "d", 3.0, 1.0),
    );
    let t = b
        .add_spatial_tendon(SpatialTendon::new(
            "t",
            vec![
                TendonWaypoint::Site(a),
                TendonWaypoint::Site(m),
                TendonWaypoint::Pulley { divisor: 2.0 },
                TendonWaypoint::Site(c),
                TendonWaypoint::Site(d),
            ],
            WorldId(0),
        ))
        .unwrap();
    assert!(
        b.add_spatial_tendon(SpatialTendon::new(
            "bad",
            vec![
                TendonWaypoint::Site(a),
                TendonWaypoint::Pulley { divisor: 2.0 }
            ],
            WorldId(0)
        ))
        .is_err()
    );
    let model = b.build().unwrap();
    let k = tendon_kinematics(&model, &model.state().unwrap(), t).unwrap();
    assert!((k.length - 2.5).abs() < 1e-15);
    assert_eq!(k.branches.len(), 2);
}

#[test]
fn fixed_tendon_couples_joints_exactly() {
    let (mut b, _, joints, _) = arm();
    let t = b
        .add_fixed_tendon(FixedTendon::new(
            "f",
            vec![(joints[0], 1.5), (joints[1], -0.25)],
            WorldId(0),
        ))
        .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    set_state(&model, &mut state, &[0.4, 0.9], &[-1.0, 2.0]);
    let k = tendon_kinematics(&model, &state, t).unwrap();
    assert_eq!(k.length, 1.5 * 0.4 - 0.25 * 0.9);
    assert_eq!(k.velocity, -1.5 - 0.25 * 2.0);
    let kin = PointKinematics::new(&model, &state).unwrap();
    let mut f = GeneralizedForce::zeros(&model);
    k.generalized_force(&kin, 8.0, &mut f);
    assert_eq!(f.joint, vec![12.0, -2.0]);
}

fn route(b: &mut ModelBuilder, links: [BodyId; 2], free: BodyId) -> molla_core::TendonId {
    let anchor = b
        .add_site(
            "anchor",
            BodyId::NONE,
            Transform::from_translation(Vec3::new(-0.3, 0.0, 1.4)),
        )
        .unwrap();
    let mid = b
        .add_site(
            "mid",
            links[0],
            Transform::from_translation(Vec3::new(0.25, 0.0, 0.1)),
        )
        .unwrap();
    let roller = b
        .add_site(
            "roller",
            links[0],
            Transform::new(
                Vec3::new(0.5, 0.0, 0.0),
                Quat::from_rotation_x(-std::f64::consts::FRAC_PI_2),
            ),
        )
        .unwrap();
    let tip = b
        .add_site(
            "tip",
            links[1],
            Transform::from_translation(Vec3::new(0.4, 0.0, 0.05)),
        )
        .unwrap();
    let ball = b
        .add_site(
            "ball",
            links[1],
            Transform::from_translation(Vec3::new(0.6, 0.0, 0.0)),
        )
        .unwrap();
    let load = b
        .add_site(
            "load",
            free,
            Transform::from_translation(Vec3::new(0.0, 0.0, 0.1)),
        )
        .unwrap();
    b.add_spatial_tendon(SpatialTendon::new(
        "route",
        vec![
            TendonWaypoint::Site(anchor),
            TendonWaypoint::Site(mid),
            TendonWaypoint::WrapCylinder {
                center_site: roller,
                radius: 0.06,
                side_site: None,
            },
            TendonWaypoint::Site(tip),
            TendonWaypoint::WrapSphere {
                center_site: ball,
                radius: 0.05,
                side_site: None,
            },
            TendonWaypoint::Site(load),
        ],
        WorldId(0),
    ))
    .unwrap()
}

#[test]
fn spatial_tendon_velocity_matches_finite_differences() {
    let (mut b, links, _, free) = arm();
    let t = route(&mut b, links, free);
    let model = b.build().unwrap();
    let (q, qd) = ([0.6, 0.5], [0.7, -1.3]);
    let twist = SpatialVector::new(Vec3::new(0.2, -0.4, 0.3), Vec3::new(0.5, 0.1, -0.8));
    let mut reference = model.state().unwrap();
    set_state(&model, &mut reference, &q, &qd);
    let l2 = reference.body_q.host().unwrap()[links[1].index()];
    let c0 = l2.transform_point(Vec3::new(1.1, 0.0, -0.06)) - Vec3::new(0.0, 0.0, 0.1);
    let at = |h: Real| {
        let mut s = model.state().unwrap();
        set_state(&model, &mut s, &[q[0] + h * qd[0], q[1] + h * qd[1]], &qd);
        let pose = &mut s.body_q.host_mut().unwrap()[free.index()];
        let rot = Quat::from_scaled_axis(twist.angular * h);
        *pose = Transform::new(c0 + twist.linear * h, rot);
        s.body_qd.host_mut().unwrap()[free.index()] = twist;
        s
    };
    let s = at(0.0);
    let k = tendon_kinematics(&model, &s, t).unwrap();
    assert_eq!(k.arcs.len(), 2, "both wraps active");
    let h = 1e-6;
    let fd = (tendon_kinematics(&model, &at(h), t).unwrap().length
        - tendon_kinematics(&model, &at(-h), t).unwrap().length)
        / (2.0 * h);
    assert!((k.velocity - fd).abs() < 1e-7, "{} vs {fd}", k.velocity);

    let kin = PointKinematics::new(&model, &s).unwrap();
    let mut f = GeneralizedForce::zeros(&model);
    k.generalized_force(&kin, 1.0, &mut f);
    assert!((f.power(&s).unwrap() - k.velocity).abs() < 1e-12);
    assert!(f.body[free.index()] != SpatialVector::ZERO);
}

#[test]
fn point_jacobian_matches_body_velocities() {
    let (b, links, _, _) = arm();
    let model = b.build().unwrap();
    let mut s = model.state().unwrap();
    set_state(&model, &mut s, &[0.3, 1.1], &[0.9, -0.4]);
    let kin = PointKinematics::new(&model, &s).unwrap();
    let pose = s.body_q.host().unwrap()[links[1].index()];
    let com = pose.transform_point(Vec3::new(0.25, 0.0, 0.0));
    let twist = s.body_qd.host().unwrap()[links[1].index()];
    assert!((kin.point_velocity(links[1], com) - twist.linear).length() < 1e-14);
    assert!((kin.angular_velocity(links[1]) - twist.angular).length() < 1e-14);
}

#[test]
fn filter_exact_step_response_is_exponential() {
    let tau = 0.15;
    let dt = 1.0 / 120.0;
    let (b, _, joints, _) = arm();
    let model = b.build().unwrap();
    let mut a = GeneralActuator::filtered_position_servo("servo", joints[0], 14.0, 1.2, tau, 1e9);
    let mut state = model.state().unwrap();
    set_state(&model, &mut state, &[0.0, 0.0], &[0.0, 0.0]);
    let mut bank = GeneralActuatorBank::new(vec![a.clone()]);
    let mut control = model.control();
    for k in 1..=240 {
        let out = bank
            .apply(&model, &state, &[1.0], dt, &mut control)
            .unwrap();
        let expect = 1.0 - (-(k as Real) * dt / tau).exp();
        assert!((out[0].activation - expect).abs() < 1e-6, "step {k}");
        assert!((bank.actuators[0].activation - expect).abs() < 1e-12);
    }
    a.dynamics = ActuatorDynamics::Filter { tau };
    let rate = a.activation_rate(1.0, 0.0);
    assert!((a.next_activation(rate, dt) - dt / tau).abs() < 1e-15);
}

#[test]
fn servo_force_law_and_clamps() {
    let (b, _, joints, _) = arm();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    set_state(&model, &mut state, &[0.2, 0.0], &[0.5, 0.0]);
    let mut bank = GeneralActuatorBank::new(vec![
        GeneralActuator::position("p", Transmission::Joint(joints[0]), 10.0, 2.0).with_gear(2.0),
        GeneralActuator::velocity("v", Transmission::Joint(joints[1]), 3.0)
            .with_ctrl_range(-1.0, 1.0),
    ]);
    let mut control = model.control();
    let out = bank
        .apply(&model, &state, &[1.0, 5.0], 0.01, &mut control)
        .unwrap();
    let f0 = 10.0 * 1.0 - 10.0 * 0.4 - 2.0 * 1.0;
    assert!((out[0].force - f0).abs() < 1e-12);
    assert!((out[1].force - 3.0).abs() < 1e-12);
    let jf = control.joint_force.host().unwrap();
    assert!((jf[0] - 2.0 * f0).abs() < 1e-12 && (jf[1] - 3.0).abs() < 1e-12);

    let mut clamp = GeneralActuatorBank::new(vec![
        GeneralActuator::motor("m", Transmission::Joint(joints[0])).with_force_range(-1.0, 1.0),
        GeneralActuator::intvelocity("i", Transmission::Joint(joints[1]), 1.0, 0.0, [-0.5, 0.5]),
    ]);
    let out = clamp
        .apply(&model, &state, &[7.0, 100.0], 0.01, &mut model.control())
        .unwrap();
    assert_eq!(out[0].force, 1.0);
    assert_eq!(out[1].activation, 0.5);
}

#[test]
fn slider_crank_matches_the_analytic_mechanism() {
    let (r, rod, d) = (0.1, 0.35, 0.6);
    let mut b = ModelBuilder::new();
    let crank = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.01))),
    );
    let j = b
        .add_joint_revolute(
            BodyId::NONE,
            crank,
            Transform::from_translation(Vec3::new(d, 0.0, 0.0)),
            Transform::IDENTITY,
            Vec3::Y,
        )
        .unwrap();
    let pin = b
        .add_site(
            "pin",
            crank,
            Transform::from_translation(Vec3::new(r, 0.0, 0.0)),
        )
        .unwrap();
    let slider = b
        .add_site(
            "slider",
            BodyId::NONE,
            Transform::from_rotation(Quat::from_rotation_y(std::f64::consts::FRAC_PI_2)),
        )
        .unwrap();
    let a = GeneralActuator::motor(
        "crank",
        Transmission::SliderCrank {
            crank_site: pin,
            slider_site: slider,
            rod_length: rod,
        },
    );
    let model = b.build().unwrap();
    assert_eq!(j.index(), 0);
    for &theta in &[0.0, 0.4, 1.3, 2.2, -2.9] {
        let mut s = model.state().unwrap();
        set_state(&model, &mut s, &[theta], &[1.0]);
        let kin = PointKinematics::new(&model, &s).unwrap();
        let trn = actuator_transmission(&kin, &a, &[], None).unwrap();
        let (sx, sz) = (r * theta.cos(), -r * theta.sin());
        let root = (rod * rod - sz * sz).sqrt();
        let expect = d + sx - root;
        let dsx = -r * theta.sin();
        let dsz = -r * theta.cos();
        let dexpect = dsx + sz * dsz / root;
        assert!((trn.length - expect).abs() < 1e-12, "theta {theta}");
        assert!(
            (trn.moment.joint[0] - dexpect).abs() < 1e-12,
            "theta {theta}"
        );
        assert!((trn.velocity - dexpect).abs() < 1e-12);
    }
}

#[test]
fn tendon_and_site_transmissions_project_their_jacobians() {
    let (mut b, links, joints, free) = arm();
    let t = route(&mut b, links, free);
    let tip = b
        .add_site(
            "grip",
            links[1],
            Transform::new(Vec3::new(0.5, 0.0, 0.0), Quat::from_rotation_z(0.3)),
        )
        .unwrap();
    let model = b.build().unwrap();
    let mut s = model.state().unwrap();
    set_state(&model, &mut s, &[0.5, -0.6], &[0.4, 0.9]);
    let kin = PointKinematics::new(&model, &s).unwrap();
    let tendons = all_tendon_kinematics(&model, &kin).unwrap();
    let ten = GeneralActuator::motor("pull", Transmission::Tendon(t)).with_gear(-3.0);
    let trn = actuator_transmission(&kin, &ten, &tendons, None).unwrap();
    assert!((trn.length + 3.0 * tendons[0].length).abs() < 1e-14);
    assert!((trn.velocity + 3.0 * tendons[0].velocity).abs() < 1e-12);
    assert!(
        tendons[0]
            .terms
            .iter()
            .any(|t| matches!(t, TendonTerm::Point { .. }))
    );

    let site = GeneralActuator::motor(
        "push",
        Transmission::Site {
            site: tip,
            ref_site: None,
        },
    )
    .with_gear6([1.0, 0.0, 0.0, 0.0, 0.5, 0.0]);
    let trn = actuator_transmission(&kin, &site, &tendons, None).unwrap();
    let pose = model.site_world_pose(tip, &s).unwrap();
    let v = kin.point_velocity(links[1], pose.position);
    let w = kin.angular_velocity(links[1]);
    let expect = (pose.rotation * Vec3::X).dot(v) + (pose.rotation * Vec3::Y * 0.5).dot(w);
    assert!((pose.rotation * Vec3::Y).dot(w).abs() > 0.1);
    assert!((trn.velocity - expect).abs() < 1e-12);
    assert_eq!(trn.length, 0.0);
    let _ = joints;
}

#[test]
fn adhesion_pulls_both_sides_together_and_filters_shapes() {
    let mut b = ModelBuilder::new();
    let pad_body = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::IDENTITY),
    );
    let pad = b
        .add_shape_box(pad_body, Vec3::splat(0.05), Transform::IDENTITY)
        .unwrap();
    let other = b
        .add_shape_box(
            pad_body,
            Vec3::splat(0.05),
            Transform::from_translation(Vec3::X),
        )
        .unwrap();
    let boxb = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::IDENTITY)
            .with_position(Vec3::new(0.0, 0.0, -0.1)),
    );
    let box_shape = b
        .add_shape_box(boxb, Vec3::splat(0.05), Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut contacts = Contacts::with_capacity(4);
    {
        let n = 3;
        contacts.count = n;
        for i in 0..n as usize {
            contacts.a_index.host_mut().unwrap()[i] = boxb.0;
            contacts.b_index.host_mut().unwrap()[i] = pad_body.0;
            contacts.a_shape.host_mut().unwrap()[i] = box_shape.0;
            contacts.b_shape.host_mut().unwrap()[i] = if i == 2 { other.0 } else { pad.0 };
            contacts.point.host_mut().unwrap()[i] = Vec3::new(0.01 * i as Real, 0.0, -0.05);
            contacts.normal.host_mut().unwrap()[i] = Vec3::Z;
        }
    }
    let mut state = model.state().unwrap();
    let suction = molla_sim::AdhesionActuator::new("cup", pad_body, 30.0).with_shape(pad);
    assert_eq!(
        suction.apply(&model, &contacts, 1.0, &mut state).unwrap(),
        2
    );
    let f = state.body_f.host().unwrap();
    assert!((f[boxb.index()].linear - Vec3::new(0.0, 0.0, 30.0)).length() < 1e-12);
    assert!((f[pad_body.index()].linear + Vec3::new(0.0, 0.0, 30.0)).length() < 1e-12);
    let mut quiet = model.state().unwrap();
    assert_eq!(
        suction.apply(&model, &contacts, 0.0, &mut quiet).unwrap(),
        0
    );
    assert!(
        quiet
            .body_f
            .host()
            .unwrap()
            .iter()
            .all(|w| *w == SpatialVector::ZERO)
    );

    let general = GeneralActuator::adhesion("cup", pad_body, 30.0, 1.0);
    let kin = PointKinematics::new(&model, &state).unwrap();
    let trn = actuator_transmission(&kin, &general, &[], Some(&contacts)).unwrap();
    assert_eq!(trn.contacts, 3);
    assert!((trn.moment.body[boxb.index()].linear - Vec3::Z).length() < 1e-12);
}

#[test]
fn muscle_curves_and_activation_follow_mujoco() {
    use molla_sim::MuscleCurve;
    use molla_sim::actuator::{
        muscle_activation_rate, muscle_bias, muscle_gain, muscle_gain_length,
    };
    assert_eq!(muscle_gain_length(1.0, 0.5, 1.6), 1.0);
    assert_eq!(muscle_gain_length(0.5, 0.5, 1.6), 0.0);
    assert!((muscle_gain_length(0.75, 0.5, 1.6) - 0.5).abs() < 1e-15);
    assert!((muscle_gain_length(1.3, 0.5, 1.6) - 0.5).abs() < 1e-12);
    let curve = MuscleCurve::with_force(100.0);
    let range = [0.1, 0.4];
    assert!((muscle_gain(&curve, 0.35, 0.0, range) + 100.0).abs() < 1e-12);
    assert!((muscle_gain(&curve, 0.35, -1.5, range)).abs() < 1e-12);
    assert!((muscle_gain(&curve, 0.35, -0.75, range) + 25.0).abs() < 1e-12);
    assert!((muscle_gain(&curve, 0.35, 10.0, range) + 120.0).abs() < 1e-12);
    assert!((muscle_gain(&curve, 0.35, 0.15, range) + 115.0).abs() < 1e-9);
    assert_eq!(muscle_bias(&curve, 0.35, range), 0.0);
    assert!((muscle_bias(&curve, 0.1 + 0.85 * 1.0, range) + 195.0).abs() < 1e-9);
    assert!((muscle_activation_rate(1.0, 0.0, 0.01, 0.04, 0.0) - 200.0).abs() < 1e-9);
    assert!((muscle_activation_rate(0.0, 1.0, 0.01, 0.04, 0.0) + 50.0).abs() < 1e-9);
    let mut m = GeneralActuator::muscle("m", Transmission::Joint(JointId(0)), curve, range);
    m.activation = 0.5;
    assert!((m.force(1.0, 0.35, 0.0, 0.01) + 50.0).abs() < 1e-12);
}

#[test]
fn pid_integrates_the_error_with_anti_windup() {
    let (b, _, joints, _) = arm();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    set_state(&model, &mut state, &[0.2, 0.0], &[0.5, 0.0]);
    let joint = Transmission::Joint(joints[0]);
    let mut bank = GeneralActuatorBank::new(vec![GeneralActuator::pid(
        "pid", joint, 10.0, 4.0, 2.0, 0.05,
    )]);
    let mut control = model.control();
    let dt = 0.01;
    let mut step = |u: Real| bank.apply(&model, &state, &[u], dt, &mut control).unwrap()[0];
    let first = step(1.0);
    assert!((first.activation - 0.008).abs() < 1e-15);
    assert!((first.force - (10.0 * 0.8 + 4.0 * 0.008 - 2.0 * 0.5)).abs() < 1e-12);
    let mut held = first;
    for _ in 0..100 {
        held = step(1.0);
    }
    assert!((held.activation - 0.05).abs() < 1e-15);
    assert!((held.force - (10.0 * 0.8 + 4.0 * 0.05 - 2.0 * 0.5)).abs() < 1e-12);
    let unwound = step(-0.8);
    assert!((unwound.activation - 0.04).abs() < 1e-15);
    for (ki, imax) in [(-1.0, 1.0), (1.0, 0.0), (Real::NAN, 1.0)] {
        let bad = GeneralActuator::pid("bad", joint, 1.0, ki, 0.0, imax);
        assert!(bad.validate(&model).is_err());
    }
}

#[test]
fn delay_lags_the_control_by_whole_steps() {
    let (b, _, joints, _) = arm();
    let model = b.build().unwrap();
    let state = model.state().unwrap();
    let mut control = model.control();
    let mut run = |delay: usize| {
        let motor = GeneralActuator::motor("m", Transmission::Joint(joints[0])).with_delay(delay);
        let mut bank = GeneralActuatorBank::new(vec![motor]);
        (0..7)
            .map(|k| {
                let u = [10.0 + k as Real];
                bank.apply(&model, &state, &u, 0.01, &mut control).unwrap()[0].force
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(run(3), vec![10.0, 10.0, 10.0, 10.0, 11.0, 12.0, 13.0]);
    assert_eq!(run(1), vec![10.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
    assert_eq!(run(0), vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);

    let motor = GeneralActuator::motor("m", Transmission::Joint(joints[0])).with_delay(2);
    let mut bank = GeneralActuatorBank::new(vec![motor]);
    let mut force = |bank: &mut GeneralActuatorBank, u: Real| {
        bank.apply(&model, &state, &[u], 0.01, &mut control)
            .unwrap()[0]
            .force
    };
    for u in [1.0, 2.0, 3.0] {
        force(&mut bank, u);
    }
    bank.actuators[0].delay = 0;
    assert_eq!(force(&mut bank, 4.0), 4.0);
    bank.actuators[0].delay = 2;
    assert_eq!(force(&mut bank, 5.0), 5.0);
    assert_eq!(force(&mut bank, 6.0), 5.0);
}

#[test]
fn dc_motor_and_table_limits_bound_the_force() {
    use molla_sim::ActuatorLimit;
    let dc = ActuatorLimit::DcMotor {
        stall: 20.0,
        no_load_speed: 4.0,
        corner_velocity: 3.0,
    };
    assert_eq!(dc.apply(100.0, 0.0, 1.0), 15.0);
    assert_eq!(dc.apply(-100.0, 0.0, 1.0), -25.0);
    assert_eq!(dc.apply(100.0, 0.0, 10.0), 5.0);
    assert_eq!(dc.apply(-100.0, 0.0, -10.0), -5.0);
    assert_eq!(dc.apply(3.0, 0.0, 1.0), 3.0);
    let table = ActuatorLimit::Table {
        lengths: vec![-1.0, 0.0, 1.0],
        efforts: vec![2.0, 10.0, 4.0],
    };
    assert_eq!(table.apply(50.0, 0.5, 0.0), 7.0);
    assert_eq!(table.apply(-50.0, -0.25, 0.0), -8.0);
    assert_eq!(table.apply(50.0, 3.0, 0.0), 4.0);
    assert_eq!(table.apply(50.0, -3.0, 0.0), 2.0);
    assert_eq!(table.apply(1.5, 0.0, 0.0), 1.5);

    let (b, _, joints, _) = arm();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    set_state(&model, &mut state, &[0.0, 0.0], &[2.0, 0.0]);
    let motor = GeneralActuator::motor("m", Transmission::Joint(joints[0]))
        .with_force_range(-12.0, 12.0)
        .with_limit(dc);
    let mut bank = GeneralActuatorBank::new(vec![motor.clone()]);
    let mut control = model.control();
    let up = bank
        .apply(&model, &state, &[100.0], 0.01, &mut control)
        .unwrap();
    assert_eq!(up[0].force, 10.0);
    let down = bank
        .apply(&model, &state, &[-100.0], 0.01, &mut control)
        .unwrap();
    assert_eq!(down[0].force, -12.0);
    let bad = [
        ActuatorLimit::DcMotor {
            stall: 0.0,
            no_load_speed: 1.0,
            corner_velocity: 1.0,
        },
        ActuatorLimit::DcMotor {
            stall: 1.0,
            no_load_speed: Real::INFINITY,
            corner_velocity: 1.0,
        },
        ActuatorLimit::Table {
            lengths: vec![0.0, 0.0],
            efforts: vec![1.0, 1.0],
        },
        ActuatorLimit::Table {
            lengths: vec![0.0],
            efforts: vec![-1.0],
        },
        ActuatorLimit::Table {
            lengths: vec![0.0, 1.0],
            efforts: vec![1.0],
        },
        ActuatorLimit::Table {
            lengths: vec![],
            efforts: vec![],
        },
    ];
    for limit in bad {
        assert!(motor.clone().with_limit(limit).validate(&model).is_err());
    }
}
