//! Self-contact of one cloth with only incident primitives excluded: at rest, flat or curved, a
//! sheet whose contact margin is under the rest clearance of its neighbouring triangles (half
//! the diagonal of a grid cell) feels no contact and stays still in zero gravity; a margin over
//! that clearance pushes it, unless the rings are left at their default, which then keep the
//! neighbours apart. Under the clearance the default lets a vertex driven into its neighbouring
//! triangle stop short of it, where the rings would let it pass through.

use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{ClothMaterial, Contacts, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

const NODES: u32 = 11;
const CELL: Real = 0.025;

/// Rest positions and model of an 11 by 11 sheet of 2.5 cm cells, bent round a cylinder of
/// `radius` (flat when infinite), with `membrane` stiffness (N/m) and the self-contact `rings`
/// (the default when `None`), in zero gravity.
fn sheet(radius: Real, membrane: Real, rings: Option<u32>) -> (Vec<Vec3>, Model) {
    let mut vertices = Vec::new();
    for j in 0..NODES {
        for i in 0..NODES {
            let (s, z) = (i as Real * CELL, j as Real * CELL);
            vertices.push(if radius.is_finite() {
                Vec3::new(
                    radius * (s / radius).sin(),
                    radius * (1.0 - (s / radius).cos()),
                    z,
                )
            } else {
                Vec3::new(s, 0.0, z)
            });
        }
    }
    let mut triangles = Vec::new();
    for j in 0..NODES - 1 {
        for i in 0..NODES - 1 {
            let [a, b, c, d] =
                [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].map(|(x, y)| y * NODES + x);
            triangles.extend([[a, b, c], [a, c, d]]);
        }
    }
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.0);
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let material = ClothMaterial::neo_hookean(membrane / 4.0e-4, 0.35, 4.0e-4, 0.15)
        .unwrap()
        .with_bending(8.3e-6);
    let mesh = b
        .add_cloth_mesh(&vertices, &triangles, material, 0.004, WorldId(0))
        .unwrap();
    b.set_cloth_mesh_self_collision(mesh.index(), true);
    if let Some(rings) = rings {
        b.set_soft_self_contact_rings(rings);
    }
    (vertices, b.build().unwrap())
}

/// Positions of `model` from `state` after `steps` steps of 1/240 s with self-contact `margin`.
fn run(model: &Model, mut s: State, margin: Real, steps: usize) -> Vec<Vec3> {
    let mut t = model.state().unwrap();
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(10)
        .with_vt_contact_margin(margin);
    for _ in 0..steps {
        Solver::step(
            &mut solver,
            model,
            &s,
            &control,
            &contacts,
            1.0 / 240.0,
            &mut t,
        )
        .unwrap();
        std::mem::swap(&mut s, &mut t);
    }
    let q = s.particle_q.host().unwrap().to_vec();
    assert!(q.iter().all(|p| p.is_finite()), "the sheet blew up");
    q
}

/// Largest distance any particle of the sheet moves from rest in 0.1 s.
fn drift(radius: Real, margin: Real, rings: Option<u32>) -> Real {
    let (vertices, model) = sheet(radius, 825.0, rings);
    let q = run(&model, model.state().unwrap(), margin, 24);
    q.iter()
        .zip(&vertices)
        .map(|(p, v)| p.distance(*v))
        .fold(0.0, Real::max)
}

#[test]
fn sheet_at_rest_feels_no_self_contact_under_its_rest_clearance() {
    let clearance = CELL / 2.0_f64.sqrt();
    let (under, over) = (0.4 * CELL, 1.2 * clearance);
    for (shape, radius) in [("flat", Real::INFINITY), ("curved", 0.2)] {
        let still = drift(radius, under, Some(1));
        let pushed = drift(radius, over, Some(1));
        let kept = drift(radius, over, None);
        eprintln!(
            "{shape} sheet, incident only: margin {:.1} mm drifts {still:.2e} m, {:.1} mm \
             drifts {pushed:.2e} m; default rings at {:.1} mm drift {kept:.2e} m",
            under * 1e3,
            over * 1e3,
            over * 1e3
        );
        assert!(still < 1.0e-9, "{shape} sheet drifted {still} m at rest");
        assert!(
            pushed > 1.0e-5,
            "{shape} sheet drifted only {pushed} m with a margin over its rest clearance"
        );
        assert!(
            kept < 1.0e-9,
            "{shape} sheet with default rings drifted {kept} m at rest"
        );
    }
}

/// Least signed distance, in the sheet's plane, of vertex (6, 5) from the diagonal of its
/// neighbouring triangle when it is driven into it at 2 m/s through a slack membrane.
fn driven_vertex(rings: Option<u32>) -> Real {
    let (vertices, model) = sheet(Real::INFINITY, 0.05, rings);
    let at = |i: u32, j: u32| (j * NODES + i) as usize;
    let (v, a, c) = (at(6, 5), at(5, 5), at(6, 6));
    let normal = Vec3::new(1.0, 0.0, -1.0).normalize();
    let (mut s, mut t) = (model.state().unwrap(), model.state().unwrap());
    s.particle_qd.host_mut().unwrap()[v] = -normal * 2.0;
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(10)
        .with_vt_contact_margin(0.4 * CELL);
    let mut least = (vertices[v] - vertices[a]).dot(normal);
    for _ in 0..12 {
        Solver::step(
            &mut solver,
            &model,
            &s,
            &control,
            &contacts,
            1.0 / 240.0,
            &mut t,
        )
        .unwrap();
        std::mem::swap(&mut s, &mut t);
        let q = s.particle_q.host().unwrap();
        assert!(q.iter().all(|p| p.is_finite()), "the sheet blew up");
        let line = (q[c] - q[a]).normalize();
        let across = (q[v] - q[a]) - line * (q[v] - q[a]).dot(line);
        least = least.min(across.length() * across.dot(normal).signum());
    }
    least
}

#[test]
fn default_rings_stop_a_vertex_driven_into_its_neighbouring_triangle() {
    let stopped = driven_vertex(None);
    let crossed = driven_vertex(Some(2));
    eprintln!(
        "vertex driven at its neighbour: default rings least {:.2} mm, rings of 2 least {:.2} mm",
        stopped * 1e3,
        crossed * 1e3
    );
    assert!(
        stopped > 0.0,
        "the vertex crossed its neighbour to {stopped} m"
    );
    assert!(
        crossed < 0.0,
        "with rings of 2 the vertex stopped at {crossed} m"
    );
}
