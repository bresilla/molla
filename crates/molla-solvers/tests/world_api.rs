//! Every `Solver::step` rejects joints, equality rows and contacts it does
//! not integrate, and still steps the inputs it does.

use molla_core::{BodyId, JointId, Result};
use molla_geometry::CollisionPipeline;
use molla_math::{SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder};
use molla_solvers::{
    BarrierSolver, FeatherstoneSolver, SemiImplicitSolver, Solver, VbdSolver, XpbdSolver,
};

fn step(solver: &mut dyn Solver, model: &Model, contacts: &Contacts) -> Result<()> {
    let input = model.state()?;
    let mut output = model.state()?;
    let control = model.control();
    solver.step(model, &input, &control, contacts, 1.0 / 240.0, &mut output)
}

fn ball(b: &mut ModelBuilder, position: Vec3) -> BodyId {
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia::sphere(1.0, 0.1))
            .with_position(position),
    );
    b.add_shape_sphere(body, 0.1, Transform::IDENTITY).unwrap();
    body
}

fn hinge(b: &mut ModelBuilder, x: f64) -> JointId {
    let body = ball(b, Vec3::new(x, 2.0, 0.0));
    let mount = Transform::from_translation(Vec3::new(x, 2.5, 0.0));
    let child = Transform::from_translation(Vec3::new(0.0, 0.5, 0.0));
    b.add_joint_revolute(BodyId::NONE, body, mount, child, Vec3::Z)
        .unwrap()
}

/// One revolute joint hanging from the world.
fn revolute() -> Model {
    let mut b = ModelBuilder::new();
    hinge(&mut b, 0.0);
    b.build().unwrap()
}

/// Two world hinges coupled by a Joint equality row.
fn joint_row() -> Model {
    let mut b = ModelBuilder::new();
    let driver = hinge(&mut b, -1.0);
    b.begin_articulation();
    let driven = hinge(&mut b, 1.0);
    b.add_equality_joint(driven, driver, [0.0, 1.0, 0.0, 0.0, 0.0])
        .unwrap();
    b.build().unwrap()
}

/// A sphere resting on a plane, optionally pinned by a Connect row to a
/// second sphere on a Free joint; returns the model and its contacts.
fn resting_sphere(connect: bool) -> (Model, Contacts) {
    let mut b = ModelBuilder::new();
    let rest = ball(&mut b, Vec3::new(0.0, 0.095, 0.0));
    if connect {
        let pose = Transform::from_translation(Vec3::new(0.0, 0.6, 0.0));
        let other = ball(&mut b, pose.position);
        b.add_joint_free(BodyId::NONE, other, pose, Transform::IDENTITY)
            .unwrap();
        b.add_equality_connect(
            rest,
            other,
            Vec3::new(0.0, 0.25, 0.0),
            Vec3::new(0.0, -0.25, 0.0),
        );
    }
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut contacts = Contacts::with_capacity(16);
    CollisionPipeline::new()
        .collide(&model, &model.state().unwrap(), &mut contacts)
        .unwrap();
    assert!(contacts.count > 0, "sphere does not touch the plane");
    (model, contacts)
}

fn assert_rejects(
    solver: &mut dyn Solver,
    name: &str,
    item: &str,
    model: &Model,
    contacts: &Contacts,
) {
    let error = step(solver, model, contacts).expect_err(name);
    let expected = format!("{name} cannot integrate {item}");
    assert!(
        error.to_string().contains(&expected),
        "expected `{expected}`, got: {error}"
    );
}

#[test]
fn solvers_reject_unsupported() {
    let none = Contacts::with_capacity(0);
    let revolute = revolute();
    let (resting, contacts) = resting_sphere(false);
    let touching = format!("{} contacts", contacts.count);

    let mut xpbd = XpbdSolver::new_cpu();
    let mut semi = SemiImplicitSolver::new_cpu();
    let mut vbd = VbdSolver::new_cpu();
    let mut barrier = BarrierSolver::new();

    let hinge = "joint 0 (Revolute)";
    assert_rejects(&mut xpbd, "XpbdSolver", hinge, &revolute, &none);
    assert_rejects(&mut semi, "SemiImplicitSolver", hinge, &revolute, &none);
    assert_rejects(&mut vbd, "VbdSolver", hinge, &revolute, &none);
    assert_rejects(&mut barrier, "BarrierSolver", hinge, &revolute, &none);

    assert_rejects(
        &mut semi,
        "SemiImplicitSolver",
        &touching,
        &resting,
        &contacts,
    );
    assert_rejects(
        &mut barrier,
        "BarrierSolver",
        &touching,
        &resting,
        &contacts,
    );

    let mut coupled = joint_row();
    coupled.joint_enabled.host_mut().unwrap().fill(0);
    let row = "equality row 0 (Joint)";
    assert_rejects(&mut xpbd, "XpbdSolver", row, &coupled, &none);
    assert_rejects(&mut vbd, "VbdSolver", row, &coupled, &none);

    let (connected, connected_contacts) = resting_sphere(true);
    let mut featherstone = FeatherstoneSolver::new_cpu();
    let row = "equality row 0 (Connect)";
    assert_rejects(
        &mut featherstone,
        "FeatherstoneSolver",
        row,
        &connected,
        &none,
    );

    step(&mut XpbdSolver::new_cpu(), &connected, &connected_contacts)
        .expect("XPBD steps a Free joint, contacts and Connect");
    step(&mut XpbdSolver::new_cpu(), &resting, &contacts).expect("XPBD steps contacts");
    step(&mut VbdSolver::new_cpu(), &resting, &contacts).expect("VBD steps pipeline contacts");
    step(&mut FeatherstoneSolver::new_cpu(), &joint_row(), &none)
        .expect("Featherstone steps a Joint row");
}
