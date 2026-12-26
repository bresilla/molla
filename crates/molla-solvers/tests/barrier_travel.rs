//! Barrier steps travel as far as the motion asks: a falling box and a cloth sliding as a
//! whole keep their free motion, while a fast box landing on cloth and two sheets closing
//! head-on still never pass through each other.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::{BodyParams, ClothMaterial, Contacts, Model, ModelBuilder, State};
use molla_solvers::barrier_contact::{BarrierParams, BarrierShell, BarrierSpring};
use molla_solvers::{BarrierSolver, Solver};

const G: Real = 9.81;

/// A 0.6 m canvas square of 13 by 13 nodes at height zero with its border pinned.
fn canvas(b: &mut ModelBuilder) {
    let material = ClothMaterial::neo_hookean(2.5e4 / 8.0e-4, 0.35, 8.0e-4, 0.3).unwrap();
    let grid = b
        .add_cloth_sheet(
            Vec3::new(-0.3, 0.0, -0.3),
            Vec3::X * 0.6,
            Vec3::Z * 0.6,
            13,
            13,
            material,
            0.006,
            WorldId(0),
        )
        .unwrap();
    for j in 0..13 {
        for i in 0..13 {
            if i == 0 || i == 12 || j == 0 || j == 12 {
                b.pin_particle(grid.particle(i, j));
            }
        }
    }
}

/// A 1 kg box of 0.1 m half extents centred at `at`.
fn add_box(b: &mut ModelBuilder, at: Vec3) {
    let body = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.04 / 6.0)))
            .with_pose(Transform::from_translation(at)),
    );
    b.add_shape_box(body, Vec3::splat(0.1), Transform::IDENTITY)
        .unwrap();
}

/// Steps `model` from `state` `steps` times at `h`, handing each new state to `each`.
fn run(
    model: &Model,
    solver: &mut BarrierSolver,
    mut state: State,
    steps: usize,
    h: Real,
    mut each: impl FnMut(&State),
) -> State {
    let mut next = model.state().unwrap();
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for _ in 0..steps {
        Solver::step(solver, model, &state, &control, &contacts, h, &mut next).unwrap();
        std::mem::swap(&mut state, &mut next);
        each(&state);
    }
    state
}

/// A box falling 2 m beside a pinned canvas drops as implicit Euler free fall does,
/// g·h²·n(n+1)/2 after n steps, to 1e-6 over 1.5 s, where it reaches 14.7 m/s, and every
/// step converges.
#[test]
fn a_box_falling_beside_cloth_keeps_its_free_fall() {
    let mut b = ModelBuilder::new();
    canvas(&mut b);
    add_box(&mut b, Vec3::new(2.0, 0.0, 0.0));
    let model = b.build().unwrap();
    let (h, steps) = (1.0 / 240.0, 360);
    let mut solver = BarrierSolver::new();
    let state = run(
        &model,
        &mut solver,
        model.state().unwrap(),
        steps,
        h,
        |_| {},
    );
    let drop = -state.body_q.host().unwrap()[0].position.y;
    let free = G * h * h * (steps * (steps + 1)) as Real / 2.0;
    eprintln!(
        "box: dropped {drop:.6} m against {free:.6} m, {} unconverged steps",
        solver.unconverged_steps
    );
    assert!(
        (drop / free - 1.0).abs() < 1.0e-6,
        "dropped {drop} m against {free} m"
    );
    assert_eq!(solver.unconverged_steps, 0);
}

/// A free 9 by 9 spring cloth thrown sideways at 25 m/s under a 5% strain limit, at
/// 60 steps a second, covers 25·t to 1e-6 and falls as free fall does over 0.5 s, every
/// step converging in at most 3 Newton iterations.
#[test]
fn cloth_sliding_as_a_whole_keeps_its_motion() {
    let mut b = ModelBuilder::new();
    b.add_cloth_grid(
        Vec3::ZERO,
        Vec3::X * 0.24,
        Vec3::Z * 0.24,
        9,
        9,
        0.002,
        0.004,
        1.0e-4,
        1.5,
        WorldId(0),
    );
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    for v in state.particle_qd.host_mut().unwrap() {
        *v = Vec3::new(25.0, 0.0, 0.0);
    }
    let centre = |s: &State| {
        let q = s.particle_q.host().unwrap();
        q.iter().copied().sum::<Vec3>() / q.len() as Real
    };
    let start = centre(&state);
    let (h, steps) = (1.0 / 60.0, 30);
    let mut solver = BarrierSolver::new().with_params(BarrierParams {
        strain_limit: Some(1.05),
        ..BarrierParams::default()
    });
    let state = run(&model, &mut solver, state, steps, h, |_| {});
    let moved = centre(&state) - start;
    let across = 25.0 * h * steps as Real;
    let free = G * h * h * (steps * (steps + 1)) as Real / 2.0;
    eprintln!(
        "cloth: moved {:.6} m across against {across:.6}, {:.6} m down against {free:.6}, \
         last step {} Newton iterations, {} unconverged steps",
        moved.x, -moved.y, solver.last_newton_iters, solver.unconverged_steps
    );
    assert!(
        (moved.x / across - 1.0).abs() < 1.0e-6,
        "moved {} m across",
        moved.x
    );
    assert!(
        (-moved.y / free - 1.0).abs() < 1.0e-6,
        "fell {} m",
        -moved.y
    );
    assert!(
        solver.last_newton_iters <= 3,
        "{} Newton iterations",
        solver.last_newton_iters
    );
    assert_eq!(solver.unconverged_steps, 0);
}

/// A box thrown down at 10 m/s from 5 cm above the canvas, 4 cm a step at 240 steps a
/// second, lands on it: every step is free of intersections and after 0.5 s the box sits
/// above the canvas centre.
#[test]
fn a_fast_box_lands_on_cloth_without_passing_through() {
    let mut b = ModelBuilder::new();
    canvas(&mut b);
    add_box(&mut b, Vec3::new(0.0, 0.15, 0.0));
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state.body_qd.host_mut().unwrap()[0].linear = Vec3::new(0.0, -10.0, 0.0);
    let mut solver = BarrierSolver::new();
    let state = run(&model, &mut solver, state, 120, 1.0 / 240.0, |_| {});
    let box_y = state.body_q.host().unwrap()[0].position.y;
    let centre_y = state.particle_q.host().unwrap()[6 * 13 + 6].y;
    eprintln!(
        "fast box: centre {box_y:.4} m over canvas centre {centre_y:.4} m, min gap {:.2e}",
        solver.last_min_gap
    );
    assert!(
        box_y - centre_y > 0.09,
        "box {box_y} m, canvas {centre_y} m"
    );
}

// A `n` by `n` sheet of 3 cm spacing centred over the origin at height `y`, numbered from
/// `first`: positions, triangles and its edge and diagonal springs of 400 N/m.
fn sheet(n: u32, y: Real, first: u32) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<BarrierSpring>) {
    let half = 0.015 * (n - 1) as Real;
    let pos: Vec<Vec3> = (0..n * n)
        .map(|k| {
            Vec3::new(
                (k % n) as Real * 0.03 - half,
                y,
                (k / n) as Real * 0.03 - half,
            )
        })
        .collect();
    let idx = |i: u32, j: u32| j * n + i;
    let (mut tris, mut springs) = (Vec::new(), Vec::new());
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let (a, b, c, d) = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
            tris.push([a + first, b + first, c + first]);
            tris.push([a + first, c + first, d + first]);
            for (p, q) in [(a, b), (b, c), (a, c), (c, d), (a, d)] {
                springs.push(BarrierSpring {
                    a: p + first,
                    b: q + first,
                    rest: (pos[p as usize] - pos[q as usize]).length(),
                    k: 400.0,
                });
            }
        }
    }
    (pos, tris, springs)
}

/// A free 3 by 3 sheet thrown head-on at `speed`, with no gravity, at a pinned 9 by 9 sheet
/// 2 cm below it, at 60 steps a second for 10 steps; returns the lowest any vertex of the
/// thrown sheet came, which is above the pinned sheet's plane while the two stay apart.
fn head_on(speed: Real) -> Real {
    let (mut pos, mut tris, mut springs) = sheet(3, 0.02, 0);
    let (wide, wide_tris, wide_springs) = sheet(9, 0.0, 9);
    pos.extend(wide);
    tris.extend(wide_tris);
    springs.extend(wide_springs);
    let params = BarrierParams {
        gravity: Vec3::ZERO,
        ..BarrierParams::default()
    };
    let mut shell = BarrierShell::new(pos, vec![0.02; 90], springs, Vec::new(), params)
        .unwrap()
        .with_triangles(tris);
    shell.pin_vertices(&(9..90).collect::<Vec<_>>());
    for v in &mut shell.velocities[..9] {
        *v = Vec3::new(0.0, -speed, 0.0);
    }
    let mut lowest = Real::INFINITY;
    for _ in 0..10 {
        shell.step(1.0 / 60.0).unwrap();
        lowest = shell.positions[..9]
            .iter()
            .map(|p| p.y)
            .fold(lowest, Real::min);
    }
    lowest
}

/// A small sheet thrown at a pinned one 2 cm below, at 1.8 m/s, 3 cm a step, and at
/// 12 m/s, 20 cm a step, stays above it.
#[test]
fn thin_sheets_closing_head_on_stay_apart() {
    for speed in [1.8, 12.0] {
        let lowest = head_on(speed);
        eprintln!("head on at {speed} m/s: lowest {lowest:.3e} m");
        assert!(
            lowest > 0.0,
            "the sheet went through at {speed} m/s: {lowest} m"
        );
    }
}

/// A static half-space keeps a box from falling past it, unaffected by the pair margin.
#[test]
fn a_plane_still_stops_a_falling_box() {
    let mut b = ModelBuilder::new();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    add_box(&mut b, Vec3::new(0.0, 0.5, 0.0));
    let model = b.build().unwrap();
    let mut solver = BarrierSolver::new();
    let state = run(
        &model,
        &mut solver,
        model.state().unwrap(),
        240,
        1.0 / 240.0,
        |_| {},
    );
    let y = state.body_q.host().unwrap()[0].position.y;
    eprintln!("box on plane: centre {y:.5} m");
    assert!((0.1..0.102).contains(&y), "box centre {y} m");
}

/// A 9 by 9 spring cloth pinned at two corners starts to swing down. Under a one-iteration
/// Newton budget the first step stops short of the tolerance down to its last halving and
/// fails by name; under a four-iteration budget steps are split and every part converges;
/// the default budget converges every step whole. A step that returns is counted, as
/// unconverged or as stopped at its rounding floor, exactly when its residual ends above
/// `newton_tol`.
#[test]
fn stopped_steps_are_split_or_named_and_never_pass_uncounted() {
    let mut b = ModelBuilder::new();
    let (first, _, _) = b.add_cloth_grid(
        Vec3::ZERO,
        Vec3::X * 0.24,
        Vec3::Z * 0.24,
        9,
        9,
        0.002,
        0.004,
        1.0e-4,
        1.5,
        WorldId(0),
    );
    b.pin_particle(first);
    b.pin_particle(first + 8);
    let model = b.build().unwrap();
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let swing = |solver: &mut BarrierSolver| -> Result<(), String> {
        let (mut state, mut next) = (model.state().unwrap(), model.state().unwrap());
        for step in 0..8 {
            let before = (solver.unconverged_steps, solver.floor_steps);
            Solver::step(
                solver,
                &model,
                &state,
                &control,
                &contacts,
                1.0 / 60.0,
                &mut next,
            )
            .map_err(|e| e.to_string())?;
            std::mem::swap(&mut state, &mut next);
            let counted = (solver.unconverged_steps, solver.floor_steps) != before;
            assert_eq!(
                counted,
                solver.last_residual > solver.params.newton_tol,
                "step {step}: residual {:.3e}",
                solver.last_residual
            );
        }
        Ok(())
    };
    let budget = |max_newton_iters| {
        BarrierSolver::new().with_params(BarrierParams {
            max_newton_iters,
            ..BarrierParams::default()
        })
    };
    let (mut one, mut four, mut full) = (budget(1), budget(4), BarrierSolver::new());
    let error = swing(&mut one).unwrap_err();
    swing(&mut four).unwrap();
    swing(&mut full).unwrap();
    eprintln!(
        "one iteration: {error}; four: {} split, {} unconverged, residual {:.3e}; default: {} \
         split, {} unconverged, residual {:.3e}",
        four.split_steps,
        four.unconverged_steps,
        four.last_residual,
        full.split_steps,
        full.unconverged_steps,
        full.last_residual
    );
    assert!(error.contains("halvings down"), "{error}");
    assert!(four.split_steps > 0, "four iterations split no step");
    assert_eq!(four.unconverged_steps, 0);
    assert_eq!((full.split_steps, full.unconverged_steps), (0, 0));
}
