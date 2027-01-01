//! Stretch caps held inside the VBD solve: a soft membrane hung by two corners, alone or
//! draped over a sphere, stops at its cap with no projection after the solve, holds together
//! at one iteration per substep, and one hit by a dropped box holds together.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::{BodyParams, ClothGrid, ClothMaterial, Contacts, Model, ModelBuilder, State};
use molla_solvers::{CAP_SLACK, Solver, VbdSolver, VbdStats};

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

/// A 1 m sheet of a 100 N/m membrane hung by two corners, solved at `iterations` per
/// substep; worst stretch over the last second of three.
fn hung_sheet(cap: Option<Real>, iterations: usize) -> Real {
    hung_report(cap, iterations).0
}

/// [`hung_sheet`] with the solver's report over the last second and the worst stretch at
/// the end.
fn hung_report(cap: Option<Real>, iterations: usize) -> (Real, VbdStats, Real) {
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
    let solver = VbdSolver::new_cpu()
        .with_iterations(iterations)
        .with_substeps(4)
        .with_stretch_limit_sweeps(0);
    let (mut frame, mut worst, mut last) = (0, 0.0, 0.0);
    let mut solver = run_split(&model, solver, 120, 60, |s| {
        frame += 1;
        last = stretch(s.particle_q.host().unwrap(), &edges);
        if frame > 120 {
            worst = Real::max(worst, last);
        }
    });
    (worst, solver.read_stats().unwrap(), last)
}

/// Runs `first` frames, clears the solver's report, then runs `then` more.
fn run_split(
    model: &Model,
    mut solver: VbdSolver,
    first: usize,
    then: usize,
    mut visit: impl FnMut(&State),
) -> VbdSolver {
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for frame in 0..first + then {
        if frame == first {
            solver.read_stats().unwrap();
        }
        Solver::step(&mut solver, model, &a, &control, &contacts, DT, &mut b).unwrap();
        std::mem::swap(&mut a, &mut b);
        visit(&a);
    }
    solver
}

/// The solver reports a cap it does not meet: hung at one iteration a substep the capped
/// sheet ends substeps more than [`CAP_SLACK`] of its cap past the cap, every such substep
/// counted, the largest excess matches the stretch measured from the positions and the last
/// one the end positions; at 12 iterations it ends none past the slack.
#[test]
fn a_cap_the_solve_does_not_meet_is_reported() {
    const TOLERANCE: Real = 1.0e-9;
    let (loose, short, end) = hung_report(Some(0.05), 1);
    let (held, full, _) = hung_report(Some(0.05), 12);
    eprintln!(
        "one iteration: stretch {:.2} %, {} of {} substeps past the cap, excess {:.3} %; \
         12 iterations: stretch {:.2} %, {} past, excess {:.3} %",
        loose * 100.0,
        short.cap_violations,
        short.substeps,
        short.max_cap_excess * 100.0,
        held * 100.0,
        full.cap_violations,
        full.max_cap_excess * 100.0
    );
    assert!(short.cap_violations > 0, "no substep reported past the cap");
    assert!(short.max_cap_excess > CAP_SLACK);
    assert!(
        ((1.0 + short.max_cap_excess) * 1.05 - 1.0 - loose).abs() < 0.2 * loose,
        "reported excess {} against stretch {loose}",
        short.max_cap_excess
    );
    let end_excess = ((1.0 + end) / 1.05 - 1.0).max(0.0);
    assert!(
        (short.cap_excess - end_excess).abs() < TOLERANCE,
        "last substep's excess {} against {end_excess} from the end positions",
        short.cap_excess
    );
    assert_eq!(full.cap_violations, 0);
    assert!(full.max_cap_excess <= CAP_SLACK);
}

#[test]
fn hung_soft_sheet_stops_at_its_cap_inside_the_solve() {
    let free = hung_sheet(None, 12);
    let capped = hung_sheet(Some(0.05), 12);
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

#[test]
fn hung_capped_sheet_holds_together_at_one_iteration() {
    let free = hung_sheet(None, 12);
    let capped = hung_sheet(Some(0.05), 1);
    eprintln!(
        "hung sheet at one iteration: worst stretch {:.2} % capped at 5 %, {:.2} % free at 12",
        capped * 100.0,
        free * 100.0
    );
    assert!(
        capped < free,
        "capped sheet at one iteration stretches {capped}, the free one {free}"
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

#[test]
fn capped_soft_sheet_survives_a_dropped_box() {
    let (nodes, size, height, half) = (40, 0.6, 0.6, 0.1);
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.3);
    let material = ClothMaterial::neo_hookean(1650.0 / 8.0e-4, 0.35, 8.0e-4, 0.3)
        .unwrap()
        .with_bending(5.0e-5)
        .with_max_stretch(0.03);
    let grid = b
        .add_cloth_sheet(
            Vec3::new(-size / 2.0, height, -size / 2.0),
            Vec3::X * size,
            Vec3::Z * size,
            nodes,
            nodes,
            material,
            0.006,
            WorldId(0),
        )
        .unwrap();
    for iy in 0..nodes {
        b.pin_particle(grid.particle(0, iy));
        b.pin_particle(grid.particle(nodes - 1, iy));
    }
    let inertia = (2.0 * half) * (2.0 * half) / 6.0;
    let body = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(inertia)))
            .with_pose(Transform::new(
                Vec3::new(0.05, height + 0.45, 0.0),
                Quat::from_rotation_z(0.3) * Quat::from_rotation_x(0.2),
            )),
    );
    b.add_shape_box(body, Vec3::splat(half), Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(10)
        .with_substeps(4)
        .with_stretch_limit_sweeps(0)
        .with_contact_stiffness(1.0e4)
        .with_contact_damping(20.0);
    let mut lowest: Real = Real::INFINITY;
    run(&model, &mut solver, 150, |s| {
        let q = s.particle_q.host().unwrap();
        lowest = q.iter().map(|p| p.y).fold(lowest, Real::min);
    });
    eprintln!("dropped box: lowest node {:.1} mm", lowest * 1e3);
    assert!(lowest > -1.0, "the sheet flew apart to {lowest} m");
}
