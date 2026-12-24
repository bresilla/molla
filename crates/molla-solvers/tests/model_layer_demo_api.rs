use molla_actuators::{ActuatorDynamics, AdhesionActuator, GeneralActuator, GeneralActuatorBank};
use molla_core::{BodyId, JointId, SiteId, WorldId};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::{
    BodyParams, Contacts, Control, FixedTendon, Keyframe, Model, ModelBuilder, SpatialTendon,
    State, TendonWaypoint,
};
use molla_solvers::{FeatherstoneSolver, Solver, apply_tendon_forces_cpu};

struct Rig {
    model: Model,
    state: State,
    control: Control,
    actuators: GeneralActuatorBank,
    sites: [SiteId; 2],
}

fn rig() -> Rig {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    let link = |b: &mut ModelBuilder, len: Real| {
        b.add_body(
            BodyParams::new()
                .with_mass(0.4)
                .with_com(Vec3::new(0.5 * len, 0.0, 0.0))
                .with_inertia(Mat3::from_diagonal(Vec3::splat(0.004))),
        )
    };
    b.begin_articulation();
    let l1 = link(&mut b, 0.45);
    b.add_joint_revolute(
        BodyId::NONE,
        l1,
        Transform::from_translation(Vec3::new(-0.5, 0.0, 0.8)),
        Transform::IDENTITY,
        Vec3::Y,
    )
    .unwrap();
    let l2 = link(&mut b, 0.35);
    b.add_joint_revolute(
        l1,
        l2,
        Transform::from_translation(Vec3::new(0.45, 0.0, 0.0)),
        Transform::IDENTITY,
        Vec3::Y,
    )
    .unwrap();
    let anchor = b
        .add_site(
            "anchor",
            BodyId::NONE,
            Transform::from_translation(Vec3::new(-0.88, 0.0, 0.85)),
        )
        .unwrap();
    let pulley = b
        .add_site(
            "pulley",
            BodyId::NONE,
            Transform::new(
                Vec3::new(-0.55, 0.0, 0.78),
                Quat::from_axis_angle(Vec3::X, -std::f64::consts::FRAC_PI_2),
            ),
        )
        .unwrap();
    let mid = b
        .add_site(
            "mid",
            l1,
            Transform::from_translation(Vec3::new(0.24, 0.0, 0.065)),
        )
        .unwrap();
    let knuckle = b
        .add_site(
            "knuckle",
            l1,
            Transform::from_translation(Vec3::new(0.42, 0.0, 0.02)),
        )
        .unwrap();
    let tip = b
        .add_site(
            "tip",
            l2,
            Transform::from_translation(Vec3::new(0.32, 0.0, 0.05)),
        )
        .unwrap();
    b.add_spatial_tendon(
        SpatialTendon::new(
            "arm_cable",
            vec![
                TendonWaypoint::Site(anchor),
                TendonWaypoint::WrapCylinder {
                    center_site: pulley,
                    radius: 0.085,
                    side_site: None,
                },
                TendonWaypoint::Site(mid),
                TendonWaypoint::WrapSphere {
                    center_site: knuckle,
                    radius: 0.065,
                    side_site: None,
                },
                TendonWaypoint::Site(tip),
            ],
            WorldId(0),
        )
        .with_spring(0.82, 45.0, 3.0),
    )
    .unwrap();
    b.begin_articulation();
    let mut joints = [JointId::NONE; 3];
    let mut parent = BodyId::NONE;
    for (i, j) in joints.iter_mut().enumerate() {
        let body = link(&mut b, 0.2);
        let x_p = Transform::from_translation(if i == 0 {
            Vec3::new(0.55, 0.0, 0.25)
        } else {
            Vec3::new(0.2, 0.0, 0.0)
        });
        *j = b
            .add_joint_revolute(parent, body, x_p, Transform::IDENTITY, Vec3::Y)
            .unwrap();
        parent = body;
    }
    b.add_fixed_tendon(
        FixedTendon::new(
            "flexor",
            vec![(joints[0], 1.0), (joints[1], 0.85), (joints[2], 0.65)],
            WorldId(0),
        )
        .with_spring(0.0, 12.0, 1.5)
        .with_limits(-0.3, 2.3),
    )
    .unwrap();
    b.add_keyframe(Keyframe::from_joint_q(
        "rest",
        vec![0.35, 0.25, 0.0, 0.0, 0.0],
    ))
    .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    model.apply_keyframe("rest", &mut state).unwrap();
    let control = model.control();
    let actuators = GeneralActuatorBank::new(vec![GeneralActuator::filtered_position_servo(
        "servo", joints[0], 14.0, 1.2, 0.15, 25.0,
    )]);
    Rig {
        model,
        state,
        control,
        actuators,
        sites: [pulley, tip],
    }
}

#[test]
fn tendon_rig_runs_through_the_demo_call_sequence() {
    let mut r = rig();
    let mut solver = FeatherstoneSolver::new_cpu();
    let contacts = Contacts::with_capacity(0);
    let mut next = r.state.clone_host().unwrap();
    let dt = 1.0 / 120.0;
    let (mut first, mut last) = (0.0, 0.0);
    for step in 0..360 {
        r.actuators.actuators[0].dynamics = if step < 180 {
            ActuatorDynamics::FilterExact { tau: 0.15 }
        } else {
            ActuatorDynamics::None
        };
        r.control.joint_force.host_mut().unwrap().fill(0.0);
        r.actuators
            .apply(&r.model, &r.state, &[0.9], dt, &mut r.control)
            .unwrap();
        let (fixed, spatial) =
            apply_tendon_forces_cpu(&r.model, &mut r.state, &[10.0], &[30.0], &mut r.control)
                .unwrap();
        if step == 0 {
            first = spatial[0].length;
        }
        last = spatial[0].length;
        assert!(fixed[0].length.is_finite());
        solver
            .step(&r.model, &r.state, &r.control, &contacts, dt, &mut next)
            .unwrap();
        std::mem::swap(&mut r.state, &mut next);
    }
    assert!(
        r.state
            .joint_q
            .host()
            .unwrap()
            .iter()
            .all(|q| q.is_finite())
    );
    assert!(
        last < first,
        "a 30 N pull shortens the cable: {first} -> {last}"
    );
    let tip = r
        .model
        .site_world_pose(r.sites[1], &r.state)
        .unwrap()
        .position;
    assert!(tip.is_finite());
    assert_eq!(
        r.model
            .site_world_pose(r.sites[0], &r.state)
            .unwrap()
            .position,
        Vec3::new(-0.55, 0.0, 0.78)
    );
}

#[test]
fn suction_cup_call_shape() {
    let mut b = ModelBuilder::new();
    let hand = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::IDENTITY),
    );
    let pad = b
        .add_shape_box(hand, Vec3::splat(0.03), Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let suction = AdhesionActuator::new("panda_suction", hand, 65.0).with_shape(pad);
    let mut state = model.state().unwrap();
    state.body_f.host_mut().unwrap().fill(Default::default());
    assert_eq!(
        suction
            .apply(&model, &Contacts::with_capacity(4), 1.0, &mut state)
            .unwrap(),
        0
    );
}
