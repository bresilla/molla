//! Stretch caps held inside the VBD solve: a soft membrane hung by two corners, alone or
//! draped over a sphere, stops at its cap with no projection after the solve.

use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

const DT: Real = 1.0 / 60.0;

/// Triangle edges of `grid` with their rest lengths.
fn edges(model: &Model, grid: &ClothGrid) -> Vec<([usize; 2], Real)> {
    let q = model.initial_particle_q.host().unwrap();
    let mut out = Vec::new();
    for j in 0..grid.ny - 1 {
        for i in 0..grid.nx - 1 {
            let [a, b, c, d] = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                .map(|(x, y)| grid.particle(x, y) as usize);
            for [p, r] in [[a, b], [a, c], [a, d], [b, c], [d, c]] {
                out.push(([p, r], q[p].distance(q[r])));
            }
        }
    }
    out
}

fn stretch(q: &[Vec3], edges: &[([usize; 2], Real)]) -> Real {
    edges
        .iter()
        .map(|&([a, b], rest)| q[a].distance(q[b]) / rest - 1.0)
        .fold(0.0, Real::max)
}

fn run(model: &Model, solver: &mut VbdSolver, frames: usize, mut visit: impl FnMut(&State)) {
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for frame in 0..frames {
        if let Err(e) = Solver::step(solver, model, &a, &control, &contacts, DT, &mut b) {
            panic!("frame {frame}: {e}");
        }
        std::mem::swap(&mut a, &mut b);
        assert!(
            a.particle_q.host().unwrap().iter().all(|p| p.is_finite()),
            "positions blew up"
        );
        visit(&a);
    }
}

/// A 1 m sheet of a 100 N/m membrane hung by two corners; worst stretch over the last
/// second of three.
fn hung_sheet(cap: Option<Real>) -> Real {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(1.0);
    let mut material = ClothMaterial::neo_hookean(1.0e5, 0.3, 1.0e-3, 0.2)
        .unwrap()
        .with_bending(1.0e-5);
    if let Some(cap) = cap {
        material = material.with_max_stretch(cap);
    }
    let grid = b
        .add_cloth_sheet(
            Vec3::new(-0.5, 1.0, -0.5),
            Vec3::X,
            Vec3::Z,
            24,
            24,
            material,
            0.005,
            WorldId(0),
        )
        .unwrap();
    b.pin_particle(grid.particle(0, 0));
    b.pin_particle(grid.particle(23, 0));
    let model = b.build().unwrap();
    let edges = edges(&model, &grid);
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(12)
        .with_substeps(4)
        .with_stretch_limit_sweeps(0);
    let (mut frame, mut worst) = (0, 0.0);
    run(&model, &mut solver, 180, |s| {
        frame += 1;
        if frame > 120 {
            worst = Real::max(worst, stretch(s.particle_q.host().unwrap(), &edges));
        }
    });
    worst
}

#[test]
fn hung_soft_sheet_stops_at_its_cap_inside_the_solve() {
    let free = hung_sheet(None);
    let capped = hung_sheet(Some(0.05));
    eprintln!(
        "hung sheet: worst stretch {:.2} % free, {:.2} % capped at 5 %",
        free * 100.0,
        capped * 100.0
    );
    assert!(free > 0.15, "the free membrane stretches only {free}");
    assert!(capped <= 0.0515, "capped sheet stretches {capped}");
    assert!(
        capped >= 0.045,
        "capped sheet stops short of its cap at {capped}"
    );
}

/// A 1 m sheet of a 100 N/m membrane, self-colliding, dropped by two corners over a
/// sphere; worst stretch over the last second of three and the deepest node in the sphere.
fn draped_sheet(cap: Option<Real>) -> (Real, Real) {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(1.0);
    let mut material = ClothMaterial::neo_hookean(1.0e5, 0.3, 1.0e-3, 0.2)
        .unwrap()
        .with_bending(1.0e-5);
    if let Some(cap) = cap {
        material = material.with_max_stretch(cap);
    }
    let grid = b
        .add_cloth_sheet(
            Vec3::new(-0.5, 0.0, -0.5),
            Vec3::X,
            Vec3::Z,
            24,
            24,
            material,
            0.005,
            WorldId(0),
        )
        .unwrap();
    b.pin_particle(grid.particle(0, 0));
    b.pin_particle(grid.particle(23, 0));
    b.set_cloth_mesh_self_collision(grid.mesh.index(), true);
    let (centre, radius) = (Vec3::new(0.0, -0.3, 0.0), 0.25);
    b.add_shape_sphere(BodyId::NONE, radius, Transform::from_translation(centre))
        .unwrap();
    let model = b.build().unwrap();
    let edges = edges(&model, &grid);
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(12)
        .with_substeps(4)
        .with_stretch_limit_sweeps(0)
        .with_contact_stiffness(1.0e4)
        .with_vt_contact_margin(0.005);
    let (mut frame, mut worst, mut depth) = (0, 0.0, 0.0);
    run(&model, &mut solver, 180, |s| {
        frame += 1;
        let q = s.particle_q.host().unwrap();
        for p in q {
            depth = Real::max(depth, radius - p.distance(centre));
        }
        if frame > 120 {
            worst = Real::max(worst, stretch(q, &edges));
        }
    });
    (worst, depth)
}

#[test]
fn draped_soft_sheet_stops_at_its_cap_on_a_sphere() {
    let (free, _) = draped_sheet(None);
    let (capped, depth) = draped_sheet(Some(0.05));
    eprintln!(
        "draped sheet: worst stretch {:.2} % free, {:.2} % capped at 5 %, {:.1} mm deep",
        free * 100.0,
        capped * 100.0,
        depth * 1e3
    );
    assert!(free > 0.15, "the free membrane stretches only {free}");
    assert!(capped <= 0.0515, "capped sheet stretches {capped}");
    assert!(depth < 0.005, "a node sank {depth} m into the sphere");
}
