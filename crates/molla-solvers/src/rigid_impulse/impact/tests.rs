use super::*;
use molla_math::Transform;
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc, RigidScene};
use molla_sim::{BodyParams, JointType, MassProperties};

/// A floating body moving at `velocity` toward a wall at `x = 0.5`, with a
/// hinged leg whose foot touches the floor behind it; returns the scene, the
/// body, the leg and the hinge's dof.
fn legged(velocity: Vec3) -> (RigidScene, BodyHandle, BodyHandle, usize) {
    let mut scene = RigidScene::new().unwrap();
    let mut insert = |mass: Real, inertia: Real, at: Vec3| {
        scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_position(at),
                additional_mass: Some(MassProperties {
                    mass,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::IDENTITY * inertia,
                }),
                ..Default::default()
            })
            .unwrap()
    };
    let body = insert(10., 1., Vec3::Y);
    let leg = insert(1., 0.1, Vec3::new(-0.3, 0.6, 0.));
    scene
        .insert_joint(JointDesc {
            parent: Some(body),
            child: leg,
            kind: JointType::Revolute,
            axis: Vec3::Z,
            frame_parent: Transform::IDENTITY,
            frame_child: Transform::from_translation(Vec3::new(0.3, 0.4, 0.)),
        })
        .unwrap();
    scene
        .set_body_velocity(body, SpatialVector::new(velocity, Vec3::ZERO))
        .unwrap();
    let dof = scene.model().joint_dof_total - 1;
    (scene, body, leg, dof)
}

fn contact(
    bodies: [Option<BodyId>; 2],
    point: Vec3,
    normal: Vec3,
    [static_friction, dynamic_friction]: [Real; 2],
    restitution: Real,
) -> ImpactConstraint {
    ImpactConstraint::Contact(ImpactContact {
        bodies,
        point,
        normal,
        static_friction,
        dynamic_friction,
        restitution,
        surface_velocity: [Vec3::ZERO; 2],
    })
}

/// Kinetic energy, linear momentum and angular momentum about the origin.
fn motion(model: &Model, state: &State) -> (Real, Vec3, Vec3) {
    let (mut energy, mut linear, mut angular) = (0., Vec3::ZERO, Vec3::ZERO);
    for b in 0..model.body_count {
        let mass = model.body_mass.host().unwrap()[b];
        let pose = state.body_q.host().unwrap()[b];
        let velocity = state.body_qd.host().unwrap()[b];
        let centre = pose.position + pose.rotation * model.body_com.host().unwrap()[b];
        let local = pose.rotation.inverse() * velocity.angular;
        let spin = pose.rotation * (model.body_inertia.host().unwrap()[b] * local);
        energy += 0.5 * (mass * velocity.linear.length_squared() + local.dot(spin));
        linear += velocity.linear * mass;
        angular += centre.cross(velocity.linear * mass) + spin;
    }
    (energy, linear, angular)
}

/// Velocity of the second endpoint of `contact` relative to its first.
fn relative(model: &Model, state: &State, contact: &ImpactConstraint) -> Vec3 {
    let ImpactConstraint::Contact(c) = contact else {
        unreachable!()
    };
    let mut velocity = Vec3::ZERO;
    for (side, sign) in [(0, -1.), (1, 1.)] {
        if let Some(body) = c.bodies[side] {
            let i = body.index();
            let pose = state.body_q.host().unwrap()[i];
            let arm = c.point - (pose.position + pose.rotation * model.body_com.host().unwrap()[i]);
            let v = state.body_qd.host().unwrap()[i];
            velocity += (v.linear + v.angular.cross(arm)) * sign;
        }
    }
    velocity
}
/// One impact on [`legged`]: its drive, its start and whether the foot ends
/// pressed and sticking.
#[derive(Clone, Copy)]
struct Case {
    impedance: Real,
    bias: Real,
    bounds: [Real; 2],
    velocity: Vec3,
    rate: Real,
    friction: [Real; 2],
    closes: bool,
    sticks: bool,
}

#[test]
fn a_drive_that_lifts_a_resting_contact_meets_the_impact_without_rejecting_it() {
    // A holding drive lifting a sliding foot, a drive the impact makes yield
    // under it, and the same yield under a foot at rest that then sticks.
    let yielding = Case {
        impedance: 1e3,
        bias: 0.,
        bounds: [-0.05, 0.05],
        velocity: Vec3::X,
        rate: 0.,
        friction: [0.6, 0.5],
        closes: true,
        sticks: false,
    };
    let cases = [
        Case {
            impedance: 2.,
            bias: -1.,
            bounds: [Real::NEG_INFINITY, Real::INFINITY],
            closes: false,
            ..yielding
        },
        yielding,
        Case {
            velocity: Vec3::new(0.8, -0.601, 0.),
            rate: -1.,
            friction: [3., 0.5],
            sticks: true,
            ..yielding
        },
    ];
    for Case {
        impedance,
        bias,
        bounds,
        velocity,
        rate,
        friction: [stick, slide],
        closes,
        sticks,
    } in cases
    {
        let case = format!("impedance {impedance} rate {rate}");
        let (scene, body, leg, dof) = legged(velocity);
        let model = scene.model();
        let ids = [body, leg].map(|b| scene.body_index(b).unwrap());
        let wall_point = Vec3::new(0.5, 1., 0.);
        let foot_point = Vec3::new(-0.6, 0.2, 0.);
        let constraints = [
            contact([Some(ids[0]), None], wall_point, Vec3::X, [0.; 2], 0.5),
            contact(
                [None, Some(ids[1])],
                foot_point,
                Vec3::Y,
                [stick, slide],
                0.,
            ),
        ];
        let drives = [ImpactDrive {
            dof,
            impedance,
            bias,
            bounds,
        }];
        let mut state = scene.state().clone_host().unwrap();
        state.joint_qd.host_mut().unwrap()[dof] = rate;
        eval_body_velocities(model, &mut state).unwrap();
        let before = state.clone_host().unwrap();
        let onset = relative(model, &before, &constraints[1]);
        let approach = relative(model, &before, &constraints[0]).x;
        assert!(onset.y <= 0. && approach < 0., "{case}: onset {onset}");
        let (result, impulses) = apply_impact_with_drives(model, &mut state, &constraints, &drives)
            .unwrap_or_else(|e| panic!("{case}: {e}"));
        let end = relative(model, &state, &constraints[1]);
        let wall = relative(model, &state, &constraints[0]).x;
        let foot_impulse = result.contact_impulses[1].unwrap();
        let wall_impulse = -result.contact_impulses[0].unwrap();
        let pushed = foot_impulse.y;
        assert!(
            end.y >= -1e-12 && wall >= -0.5 * approach - 1e-8,
            "{case}: foot {end} wall {wall:e}"
        );
        assert_eq!(pushed > 0., closes, "{case}: foot impulse {foot_impulse}");
        // Friction takes its static cap unless the foot slides at onset or on
        // the mean of onset and end, where it opposes that mean slip.
        let (sliding, slip) = (onset.with_y(0.), 0.5 * (onset + end).with_y(0.));
        let dynamic = sliding.length() > 1e-4 || slip.length() > 1e-4;
        assert_eq!(slip.length() <= 1e-9, sticks, "{case}: slip {slip}");
        assert_eq!(result.solution.dynamic[1], dynamic, "{case}: slip {slip}");
        let friction = foot_impulse.with_y(0.);
        if slip.length() > 1e-9 {
            let law = -slip.normalize() * (slide * pushed);
            assert!(
                (friction - law).length() <= 1e-9,
                "{case}: friction {friction} slip {slip} normal {pushed:e}"
            );
        } else {
            assert!(
                friction.length() <= stick * pushed + 1e-9,
                "{case}: friction {friction}"
            );
        }
        let rate = |s: &State| s.joint_qd.host().unwrap()[dof];
        let work = impulses[0] * 0.5 * (rate(&before) + rate(&state));
        let (e0, p0, l0) = motion(model, &before);
        let (e1, p1, l1) = motion(model, &state);
        let contacts: Real = result.relative_work.iter().sum();
        assert!(contacts <= 1e-12, "{case}: contact work {contacts:e}");
        assert!(
            (e1 - e0 - work - contacts).abs() <= 1e-10 * e0,
            "{case}: energy change {:e} drive {work:e} contacts {contacts:e}",
            e1 - e0
        );
        let near = |a: Vec3, b: Vec3| (a - b).length() <= 1e-10 * (1. + b.length());
        assert!(
            near(p1 - p0, wall_impulse + foot_impulse),
            "{case}: {}",
            p1 - p0
        );
        assert!(
            near(
                l1 - l0,
                wall_point.cross(wall_impulse) + foot_point.cross(foot_impulse)
            ),
            "{case}: {}",
            l1 - l0
        );
    }
}

#[test]
fn a_contact_parting_at_onset_takes_impulse_only_when_closed() {
    let (scene, _, leg, _) = legged(Vec3::X);
    let model = scene.model();
    let foot = contact(
        [None, scene.body_index(leg)],
        Vec3::new(-0.6, 0.2, 0.),
        Vec3::Y,
        [0.6, 0.5],
        0.,
    );
    let meet = |change: Real| {
        let mut state = scene.state().clone_host().unwrap();
        apply_moving_impact(
            model,
            &mut state,
            std::slice::from_ref(&foot),
            &[],
            &[Vec3::Y * change],
        )
    };
    for parting in [1e-13, 1e-9, 0.1] {
        let (apart, _) = meet(parting).unwrap();
        assert_eq!(apart.contact_impulses[0].unwrap(), Vec3::ZERO);
    }
    let (closing, _) = meet(-0.1).unwrap();
    assert!(closing.contact_impulses[0].unwrap().y > 0.);
}

/// A body held by a touching row on one side and a new row asking it to move by `depth`
/// into that side, in the order of `ImpactCache::position_rows`: the move along the
/// touching row's normal, or the solver's error.
fn squeeze(depth: Real) -> Result<Real> {
    let (scene, body, _, _) = legged(Vec3::ZERO);
    let index = scene.body_index(body).unwrap();
    let row = |normal: Vec3, bias: Real| {
        ImpactConstraint::Nonnegative(ImpactRow {
            ends: vec![(index, SpatialVector::new(normal, Vec3::ZERO))],
            velocity_bias: bias,
            direct: Vec::new(),
        })
    };
    let rows = [row(-Vec3::X, -depth), row(Vec3::X, 0.)];
    let mut state = scene.state().clone_host().unwrap();
    apply_impact_with_drives(scene.model(), &mut state, &rows, &[])?;
    Ok(state.body_qd.host().unwrap()[index.index()].linear.x)
}

#[test]
fn a_new_row_with_no_room_leaves_the_touching_row_or_fails() {
    let moved = squeeze(1e-5).unwrap();
    assert!(
        moved.abs() <= 1e-12,
        "moved {moved:e} along the touching row"
    );
    let failed = squeeze(1e-2);
    assert!(
        matches!(&failed, Err(Error::Solver(m)) if m.contains("did not converge")),
        "{failed:?}"
    );
}
