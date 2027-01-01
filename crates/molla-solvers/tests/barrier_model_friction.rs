//! Barrier friction from the model's shapes, combined as VBD combines it: a box on a tilted
//! plane takes the pair's contact-material rule, cloth on a plane takes the plane's own
//! coefficient. Each sticks below its friction angle and slides as Coulomb says above it.

use molla_core::{BodyId, ShapeId, WorldId};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::{
    BodyParams, CoefficientCombineRule, ContactMaterial, Contacts, Model, ModelBuilder,
};
use molla_solvers::{BarrierSolver, Solver};

const G: Real = molla_math::GRAVITY;
const H: Real = 1.0 / 240.0;
const SECONDS: Real = 1.0;
const GAP: Real = 5.0e-4;

/// Normal and downhill direction of a plane tilted `degrees` about z.
fn incline(degrees: Real) -> (Vec3, Vec3) {
    let theta = degrees.to_radians();
    (
        Vec3::new(theta.sin(), theta.cos(), 0.0),
        Vec3::new(theta.cos(), -theta.sin(), 0.0),
    )
}

/// Coulomb slide of a block released at rest for `SECONDS` at `degrees` and coefficient `mu`.
fn coulomb(degrees: Real, mu: Real) -> Real {
    let theta = degrees.to_radians();
    (0.5 * G * (theta.sin() - mu * theta.cos()) * SECONDS * SECONDS).max(0.0)
}

/// A world plane through the origin at `degrees`, with coefficient `mu`.
fn plane(b: &mut ModelBuilder, degrees: Real, mu: Real) -> ShapeId {
    let (n, _) = incline(degrees);
    let shape = b
        .add_shape_plane(BodyId::NONE, n, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, mu, 0.0).unwrap();
    shape
}

/// Makes `shape` average its coefficient with the other side's.
fn averaging(b: &mut ModelBuilder, shape: ShapeId) {
    let material = ContactMaterial {
        friction_combine: CoefficientCombineRule::Average,
        ..ContactMaterial::default()
    };
    b.set_shape_contact_material(shape, material).unwrap();
}

/// Distance `model` travels downhill in `SECONDS` under `solver`, measured by `position`.
fn slide(
    model: &Model,
    downhill: Vec3,
    mut solver: BarrierSolver,
    position: impl Fn(&molla_sim::State) -> Vec3,
) -> Real {
    let mut state = model.state().unwrap();
    let mut next = model.state().unwrap();
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let start = position(&state);
    for _ in 0..(SECONDS / H).round() as usize {
        Solver::step(
            &mut solver,
            model,
            &state,
            &control,
            &contacts,
            H,
            &mut next,
        )
        .unwrap();
        std::mem::swap(&mut state, &mut next);
    }
    (position(&state) - start).dot(downhill)
}

/// A 1 kg box of 0.1 m half extents resting on a plane at `degrees`, the box at `box_mu` and the
/// plane at `plane_mu`, both averaging.
fn box_slide(degrees: Real, box_mu: Real, plane_mu: Real) -> Real {
    let (n, downhill) = incline(degrees);
    let half = 0.1;
    let mut b = ModelBuilder::new();
    let ground = plane(&mut b, degrees, plane_mu);
    averaging(&mut b, ground);
    let body = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(4.0 * half * half / 6.0)))
            .with_pose(Transform::new(
                n * (half + GAP),
                Quat::from_rotation_z(-degrees.to_radians()),
            )),
    );
    let shape = b
        .add_shape_box(body, Vec3::splat(half), Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, box_mu, 0.0).unwrap();
    averaging(&mut b, shape);
    let model = b.build().unwrap();
    slide(&model, downhill, BarrierSolver::new(), |s| {
        s.body_q.host().unwrap()[0].position
    })
}

/// A 6 cm square spring patch of 4 by 4 particles resting on a plane at `degrees` and `mu`,
/// under `solver`.
fn cloth_slide(degrees: Real, mu: Real, solver: BarrierSolver) -> Real {
    let (n, downhill) = incline(degrees);
    let mut b = ModelBuilder::new();
    plane(&mut b, degrees, mu);
    b.add_cloth_grid(
        n * GAP,
        downhill * 0.06,
        Vec3::Z * 0.06,
        4,
        4,
        0.01,
        0.002,
        1.0e-4,
        1.5,
        WorldId(0),
    );
    let model = b.build().unwrap();
    slide(&model, downhill, solver, |s| {
        let q = s.particle_q.host().unwrap();
        q.iter().copied().sum::<Vec3>() / q.len() as Real
    })
}

/// Box at 0.6 on a plane at 0.2, both averaging, so 0.4, a friction angle of 21.8 degrees: at 15
/// degrees it holds within 3 mm over 1 s, at 30 degrees it slides within 15% of Coulomb's
/// 0.75 m. Either coefficient alone would get one of them wrong.
#[test]
fn a_box_on_an_incline_takes_the_pair_coefficient() {
    let held = box_slide(15.0, 0.6, 0.2);
    let slid = box_slide(30.0, 0.6, 0.2);
    let theory = coulomb(30.0, 0.4);
    eprintln!("box: 15 degrees {held:.5} m, 30 degrees {slid:.4} m against {theory:.4} m");
    assert!(held.abs() < 3.0e-3, "the box crept {held} m at 15 degrees");
    assert!(
        (slid / theory - 1.0).abs() < 0.15,
        "the box slid {slid} m against {theory} m"
    );
}

/// Cloth on a plane at 0.4 takes the plane's coefficient: at 15 degrees it holds within 3 mm
/// over 1 s, at 30 degrees it slides within 15% of Coulomb's 0.75 m.
#[test]
fn cloth_on_an_incline_takes_the_plane_coefficient() {
    let held = cloth_slide(15.0, 0.4, BarrierSolver::new());
    let slid = cloth_slide(30.0, 0.4, BarrierSolver::new());
    let theory = coulomb(30.0, 0.4);
    eprintln!("cloth: 15 degrees {held:.5} m, 30 degrees {slid:.4} m against {theory:.4} m");
    assert!(
        held.abs() < 3.0e-3,
        "the cloth crept {held} m at 15 degrees"
    );
    assert!(
        (slid / theory - 1.0).abs() < 0.15,
        "the cloth slid {slid} m against {theory} m"
    );
}

/// The GPU backend takes the plane's coefficient as the CPU does: the cloth holds within 3 mm at
/// 15 degrees and slides within 15% of Coulomb at 30.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires GPU; run via make test-ppf-gpu"]
fn gpu_cloth_on_an_incline_takes_the_plane_coefficient() {
    let engine = molla_compute::Engine::new_gpu().unwrap();
    let held = cloth_slide(15.0, 0.4, BarrierSolver::new_gpu(&engine).unwrap());
    let slid = cloth_slide(30.0, 0.4, BarrierSolver::new_gpu(&engine).unwrap());
    let theory = coulomb(30.0, 0.4);
    eprintln!("gpu cloth: 15 degrees {held:.5} m, 30 degrees {slid:.4} m against {theory:.4} m");
    assert!(
        held.abs() < 3.0e-3,
        "the cloth crept {held} m at 15 degrees"
    );
    assert!(
        (slid / theory - 1.0).abs() < 0.15,
        "the cloth slid {slid} m against {theory} m"
    );
}
