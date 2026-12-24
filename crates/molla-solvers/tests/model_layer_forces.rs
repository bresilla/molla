use molla_core::{BodyId, JointId, WorldId};
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::fluid::{ShapeFluid, added_mass_kappa, carlson_rd};
use molla_sim::{
    BodyParams, Contacts, EllipsoidFluid, FixedTendon, FluidMedium, GeneralActuator,
    GeneralActuatorBank, Model, ModelBuilder, SpatialTendon, State, TendonWaypoint, Transmission,
    eval_body_velocities, eval_fk, tendon_kinematics,
};
use molla_solvers::{
    Actuation, SemiImplicitSolver, Solver, apply_actuation_cpu, apply_passive_forces_cpu,
    apply_tendon_forces_cpu, ellipsoid_fluid, gravity_torques, inertia_box_fluid, passive_forces,
    tendon_passive_force,
};

const PI: Real = std::f64::consts::PI;

fn link(b: &mut ModelBuilder) -> BodyId {
    b.add_body(
        BodyParams::new()
            .with_mass(1.3)
            .with_com(Vec3::new(0.25, 0.02, 0.0))
            .with_inertia(Mat3::from_diagonal(Vec3::new(0.01, 0.02, 0.015))),
    )
}

fn arm() -> (ModelBuilder, [BodyId; 2], [JointId; 2]) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    b.begin_articulation();
    let l1 = link(&mut b);
    let j1 = b
        .add_joint_revolute(
            BodyId::NONE,
            l1,
            Transform::from_translation(Vec3::Z),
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
    (b, [l1, l2], [j1, j2])
}

fn set_state(model: &Model, state: &mut State, q: &[Real], qd: &[Real]) {
    state.joint_q.host_mut().unwrap().copy_from_slice(q);
    state.joint_qd.host_mut().unwrap().copy_from_slice(qd);
    eval_fk(model, state).unwrap();
    eval_body_velocities(model, state).unwrap();
}

fn ball(mass: Real, r: Real) -> BodyParams {
    BodyParams::new()
        .with_mass(mass)
        .with_inertia(Mat3::from_diagonal(Vec3::splat(0.4 * mass * r * r)))
        .with_position(Vec3::new(0.0, 0.0, 10.0))
}

#[test]
fn falling_sphere_reaches_the_inertia_box_terminal_velocity() {
    let (m, r, rho, g) = (1.0, 0.1, 1000.0, 9.81);
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -g));
    b.set_angular_damping(0.0);
    let sphere = b.add_body(ball(m, r));
    b.set_fluid_medium(FluidMedium {
        density: rho,
        viscosity: 0.0,
        wind: Vec3::ZERO,
    })
    .unwrap();
    let model = b.build().unwrap();
    let side = r * (12.0f64 / 5.0).sqrt();
    let terminal = (2.0 * m * g / (rho * side * side)).sqrt();

    let mut solver = SemiImplicitSolver::new_cpu();
    let (mut a, mut out) = (model.state().unwrap(), model.state().unwrap());
    let contacts = Contacts::with_capacity(1);
    let dt = 1e-3;
    for _ in 0..1500 {
        let mut control = model.control();
        apply_passive_forces_cpu(&model, &a, &mut control).unwrap();
        solver
            .step(&model, &a, &control, &contacts, dt, &mut out)
            .unwrap();
        std::mem::swap(&mut a, &mut out);
    }
    let v = -a.body_qd.host().unwrap()[sphere.index()].linear.z;
    assert!((v - terminal).abs() < 0.01 * terminal, "{v} vs {terminal}");
    assert!((v - terminal).abs() < 1e-3 * terminal, "{v} vs {terminal}");
}

#[test]
fn inertia_box_matches_mujoco_terms_in_the_principal_frame() {
    let rot = Quat::from_rotation_z(0.7) * Quat::from_rotation_x(-0.4);
    let medium = FluidMedium {
        density: 1.2,
        viscosity: 0.0,
        wind: Vec3::new(0.0, 0.0, 0.0),
    };
    let (mass, box_) = (2.0, Vec3::new(0.4, 0.2, 0.1));
    let moments = Vec3::new(
        box_.y * box_.y + box_.z * box_.z,
        box_.x * box_.x + box_.z * box_.z,
        box_.x * box_.x + box_.y * box_.y,
    ) * (mass / 12.0);
    let local_v = Vec3::new(0.5, -1.5, 2.0);
    let local_w = Vec3::new(3.0, -2.0, 1.0);
    let tilt = Quat::from_rotation_y(0.6) * Quat::from_rotation_x(0.25);
    let inertia =
        Mat3::from_quat(tilt) * Mat3::from_diagonal(moments) * Mat3::from_quat(tilt).transpose();
    let body_rot = rot * tilt.conjugate();
    let w = inertia_box_fluid(
        mass,
        inertia,
        body_rot,
        rot * local_v,
        rot * local_w,
        &medium,
    );
    let f = rot.conjugate() * w.linear;
    let t = rot.conjugate() * w.angular;
    let q = |v: Real| v.abs() * v;
    let expect_f = -0.5
        * 1.2
        * Vec3::new(
            box_.y * box_.z * q(local_v.x),
            box_.x * box_.z * q(local_v.y),
            box_.x * box_.y * q(local_v.z),
        );
    let p4 = |v: Real| v.powi(4);
    let expect_t = -1.2 / 64.0
        * Vec3::new(
            box_.x * (p4(box_.y) + p4(box_.z)) * q(local_w.x),
            box_.y * (p4(box_.x) + p4(box_.z)) * q(local_w.y),
            box_.z * (p4(box_.x) + p4(box_.y)) * q(local_w.z),
        );
    assert!((f - expect_f).length() < 1e-10, "{f} vs {expect_f}");
    assert!((t - expect_t).length() < 1e-10, "{t} vs {expect_t}");

    let viscous = FluidMedium {
        density: 0.0,
        viscosity: 0.01,
        wind: Vec3::new(0.3, 0.0, 0.0),
    };
    let w = inertia_box_fluid(
        mass,
        inertia,
        body_rot,
        rot * local_v,
        rot * local_w,
        &viscous,
    );
    let d = (box_.x + box_.y + box_.z) / 3.0;
    let rel = rot * local_v - viscous.wind;
    assert!((w.linear + rel * (3.0 * PI * d * 0.01)).length() < 1e-12);
    assert!((w.angular + rot * local_w * (PI * d * d * d * 0.01)).length() < 1e-12);
}

#[test]
fn carlson_added_mass_matches_closed_forms() {
    assert!((carlson_rd(2.0, 2.0, 2.0) - 2.0f64.powf(-1.5)).abs() < 1e-14);
    assert!((added_mass_kappa(0.3, 0.3, 0.3) - 2.0 / 3.0).abs() < 1e-14);
    let sphere = ShapeFluid::new(EllipsoidFluid::default(), Vec3::splat(0.2));
    let volume = 4.0 / 3.0 * PI * 0.008;
    assert!((sphere.virtual_mass - Vec3::splat(volume / 2.0)).length() < 1e-14);
    assert!(sphere.virtual_inertia.length() < 1e-14);
    let (a, c): (Real, Real) = (0.5, 0.2);
    let e: Real = (1.0 - (c * c) / (a * a)).sqrt();
    let alpha = 2.0 * (1.0 - e * e) / (e * e * e) * (0.5 * ((1.0 + e) / (1.0 - e)).ln() - e);
    let beta = 1.0 / (e * e) - (1.0 - e * e) / (2.0 * e * e * e) * ((1.0 + e) / (1.0 - e)).ln();
    assert!(
        (added_mass_kappa(a, c, c) - alpha).abs() < 1e-12,
        "{} vs {alpha}",
        added_mass_kappa(a, c, c)
    );
    assert!((added_mass_kappa(c, a, c) - beta).abs() < 1e-12);
    assert!((added_mass_kappa(c, c, a) - beta).abs() < 1e-12);
}

#[test]
fn ellipsoid_model_drag_and_magnus_on_a_sphere() {
    let r = 0.1;
    let fluid = ShapeFluid::new(EllipsoidFluid::default(), Vec3::splat(r));
    let medium = FluidMedium {
        density: 1000.0,
        viscosity: 0.0,
        wind: Vec3::ZERO,
    };
    let rot = Quat::from_rotation_y(0.3);
    let v = Vec3::new(0.0, 0.0, -2.0);
    let w = ellipsoid_fluid(&fluid, rot, v, Vec3::ZERO, &medium);
    let drag = 1000.0 * 4.0 * PI * r * r * 0.5;
    assert!(
        (w.linear - Vec3::new(0.0, 0.0, drag)).length() < 1e-9,
        "{}",
        w.linear
    );
    let spin = Vec3::new(0.0, 5.0, 0.0);
    let w = ellipsoid_fluid(&fluid, rot, v, spin, &medium);
    let volume = 4.0 / 3.0 * PI * r * r * r;
    let added = fluid.virtual_mass.x * 1000.0;
    let magnus = spin.cross(v) * (1000.0 * volume) + (v * added).cross(spin);
    let ang_drag = 1000.0 * (spin * (8.0 / 15.0 * PI * r.powi(5) * 1.5)).length();
    assert!(
        (w.linear - Vec3::new(0.0, 0.0, drag) - magnus).length() < 1e-9,
        "{}",
        w.linear
    );
    assert!((w.angular + spin * ang_drag).length() < 1e-9);
}

#[test]
fn ellipsoid_shapes_replace_the_inertia_box_of_their_body() {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let body = b.add_body(ball(1.0, 0.1).with_position(Vec3::ZERO));
    let shape = b
        .add_shape_ellipsoid(
            body,
            Vec3::new(0.3, 0.1, 0.05),
            Transform::from_translation(Vec3::new(0.2, 0.0, 0.0)),
        )
        .unwrap();
    b.set_shape_fluid(shape, EllipsoidFluid::default()).unwrap();
    b.set_fluid_medium(FluidMedium {
        density: 1.2,
        viscosity: 1e-3,
        wind: Vec3::new(1.0, -2.0, 0.5),
    })
    .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    let twist = SpatialVector::new(Vec3::new(0.3, 0.4, -0.2), Vec3::new(0.0, 0.0, 2.0));
    state.body_qd.host_mut().unwrap()[body.index()] = twist;
    let f = passive_forces(&model, &state).unwrap();
    let center = Vec3::new(0.2, 0.0, 0.0);
    let fluid = model.passive_params().shape_fluid[shape.index()].unwrap();
    let w = ellipsoid_fluid(
        &fluid,
        Quat::IDENTITY,
        twist.linear + twist.angular.cross(center),
        twist.angular,
        &model.passive_params().medium,
    );
    let at_com = f.body[body.index()];
    assert!((at_com.linear - w.linear).length() < 1e-14);
    assert!((at_com.angular - w.angular - center.cross(w.linear)).length() < 1e-14);

    let mut bad = ModelBuilder::new();
    let body = bad.add_body(ball(1.0, 0.1));
    let plane = bad
        .add_shape_plane(body, Vec3::Z, Transform::IDENTITY)
        .unwrap();
    bad.set_shape_fluid(plane, EllipsoidFluid::default())
        .unwrap();
    assert!(bad.build().is_err());
}

#[test]
fn gravity_compensation_matches_rnea_gravity_torques() {
    let (mut b, links, _) = arm();
    for l in links {
        b.set_body_gravcomp(l, 1.0).unwrap();
    }
    let free = b.add_body(ball(2.0, 0.1));
    b.set_body_gravcomp(free, 0.5).unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    set_state(&model, &mut state, &[0.4, -1.1], &[0.0, 0.0]);
    let f = passive_forces(&model, &state).unwrap();
    let g = gravity_torques(&model, &state, 0).unwrap();
    for (a, b) in f.joint.iter().zip(&g) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
    assert!((f.body[free.index()].linear - Vec3::new(0.0, 0.0, 9.81)).length() < 1e-12);
}

fn spring_model(hinge_ref: &[Real]) -> molla_core::Result<Model> {
    let mut b = ModelBuilder::new();
    let body = |b: &mut ModelBuilder| {
        b.add_body(
            BodyParams::new()
                .with_mass(1.0)
                .with_inertia(Mat3::IDENTITY),
        )
    };
    b.begin_articulation();
    let l1 = body(&mut b);
    let hinge = b.add_joint_revolute(
        BodyId::NONE,
        l1,
        Transform::IDENTITY,
        Transform::IDENTITY,
        Vec3::Z,
    )?;
    let l2 = body(&mut b);
    let socket = b.add_joint_ball(l1, l2, Transform::IDENTITY, Transform::IDENTITY)?;
    b.begin_articulation();
    let l3 = body(&mut b);
    let free = b.add_joint_free(BodyId::NONE, l3, Transform::IDENTITY, Transform::IDENTITY)?;
    b.set_joint_stiffness(hinge, 4.0)?;
    b.set_joint_spring_ref(hinge, hinge_ref)?;
    b.set_joint_stiffness(socket, 3.0)?;
    b.set_joint_stiffness(free, 2.0)?;
    let r = Quat::from_rotation_x(0.2);
    b.set_joint_spring_ref(free, &[1.0, 0.0, -1.0, r.x, r.y, r.z, r.w])?;
    b.build()
}

#[test]
fn joint_springs_pull_toward_their_reference() {
    assert!(
        spring_model(&[0.1, 0.2]).is_err(),
        "wrong coordinate count is rejected at build"
    );
    let model = spring_model(&[0.25]).unwrap();
    let mut state = model.state().unwrap();
    let qb = Quat::from_rotation_y(0.5);
    let qf = Quat::from_rotation_z(0.3) * Quat::from_rotation_x(0.2);
    let q = [
        1.0, qb.x, qb.y, qb.z, qb.w, 1.5, 0.5, -1.0, qf.x, qf.y, qf.z, qf.w,
    ];
    set_state(&model, &mut state, &q, &[0.0; 10]);
    let f = passive_forces(&model, &state).unwrap();
    let expect = [-4.0 * 0.75, 0.0, -1.5, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, -0.6];
    for (a, b) in f.joint.iter().zip(expect) {
        assert!((a - b).abs() < 1e-12, "{:?}", f.joint);
    }
}

#[test]
fn tendon_spring_band_and_damping() {
    let props = FixedTendon::new("t", vec![], WorldId(0))
        .with_spring_band(0.5, 0.8, 10.0)
        .with_damping(2.0)
        .properties;
    assert_eq!(tendon_passive_force(&props, 0.6, 0.0), 0.0);
    assert!((tendon_passive_force(&props, 1.0, 0.0) + 2.0).abs() < 1e-12);
    assert!((tendon_passive_force(&props, 0.3, 0.0) - 2.0).abs() < 1e-12);
    assert!((tendon_passive_force(&props, 0.6, 1.5) + 3.0).abs() < 1e-12);
}

#[test]
fn tendon_pull_maps_through_the_tendon_jacobian() {
    let (mut b, links, joints) = arm();
    b.add_fixed_tendon(
        FixedTendon::new(
            "coupler",
            vec![(joints[0], 1.0), (joints[1], -0.5)],
            WorldId(0),
        )
        .with_spring(0.0, 12.0, 1.5),
    )
    .unwrap();
    let anchor = b
        .add_site(
            "anchor",
            BodyId::NONE,
            Transform::from_translation(Vec3::new(-0.2, 0.0, 1.3)),
        )
        .unwrap();
    let roller = b
        .add_site(
            "roller",
            links[0],
            Transform::new(Vec3::new(0.5, 0.0, 0.0), Quat::from_rotation_x(-PI / 2.0)),
        )
        .unwrap();
    let tip = b
        .add_site(
            "tip",
            links[1],
            Transform::from_translation(Vec3::new(0.4, 0.0, 0.08)),
        )
        .unwrap();
    let spatial = b
        .add_spatial_tendon(SpatialTendon::new(
            "cable",
            vec![
                TendonWaypoint::Site(anchor),
                TendonWaypoint::WrapCylinder {
                    center_site: roller,
                    radius: 0.05,
                    side_site: None,
                },
                TendonWaypoint::Site(tip),
            ],
            WorldId(0),
        ))
        .unwrap();
    let model = b.build().unwrap();
    let (q, qd) = ([0.3, 0.2], [0.2, -0.7]);
    let mut state = model.state().unwrap();
    state.joint_q.host_mut().unwrap().copy_from_slice(&q);
    state.joint_qd.host_mut().unwrap().copy_from_slice(&qd);
    let mut control = model.control();
    let (fixed, cable) =
        apply_tendon_forces_cpu(&model, &mut state, &[5.0], &[20.0], &mut control).unwrap();
    let fixed_len = q[0] - 0.5 * q[1];
    assert!((fixed[0].length - fixed_len).abs() < 1e-15);
    assert!((fixed[0].force - (-12.0 * fixed_len - 1.5 * (0.2 + 0.35) - 5.0)).abs() < 1e-12);

    let length_at = |q: [Real; 2]| {
        let mut s = model.state().unwrap();
        set_state(&model, &mut s, &q, &[0.0, 0.0]);
        tendon_kinematics(&model, &s, spatial).unwrap().length
    };
    let h = 1e-6;
    let tau = control.joint_force.host().unwrap();
    for i in 0..2 {
        let (mut p, mut m) = (q, q);
        p[i] += h;
        m[i] -= h;
        let dl = (length_at(p) - length_at(m)) / (2.0 * h);
        let coef = [1.0, -0.5][i];
        let expect = fixed[0].force * coef + cable[0].force * dl;
        assert!(
            (tau[i] - expect).abs() < 1e-6,
            "dof {i}: {} vs {expect}",
            tau[i]
        );
    }
    assert_eq!(cable[0].force, -20.0);
    assert!(apply_tendon_forces_cpu(&model, &mut state, &[1.0, 2.0], &[], &mut control).is_err());
}

#[test]
fn compiled_actuators_match_a_host_bank() {
    let (mut b, _, joints) = arm();
    let servo = GeneralActuator::filtered_position_servo("servo", joints[0], 14.0, 1.2, 0.15, 25.0);
    let motor = GeneralActuator::motor("motor", Transmission::Joint(joints[1])).with_gear(3.0);
    b.add_actuator(servo.clone()).unwrap();
    b.add_actuator(motor.clone()).unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    set_state(&model, &mut state, &[0.2, -0.3], &[0.5, 0.1]);
    let mut bank = GeneralActuatorBank::new(vec![servo, motor]);
    let mut actuation = Actuation::new(&model);
    actuation.ctrl = vec![0.9, -0.4];
    let (mut c1, mut c2) = (model.control(), model.control());
    for _ in 0..5 {
        let a = apply_actuation_cpu(&model, &state, &mut actuation, None, 0.01, &mut c1).unwrap();
        let h = bank
            .apply(&model, &state, &actuation.ctrl, 0.01, &mut c2)
            .unwrap();
        assert_eq!(a, h);
    }
    assert_eq!(
        c1.joint_force.host().unwrap(),
        c2.joint_force.host().unwrap()
    );
    assert_eq!(actuation.activation[0], bank.actuators[0].activation);
    assert!(actuation.activation[0] > 0.0);
}
