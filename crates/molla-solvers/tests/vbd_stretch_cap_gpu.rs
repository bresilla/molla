//! Stretch caps held inside the GPU VBD solve: a soft membrane hung by two corners stops at
//! its cap with no projection after the solve, as on the CPU.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Model, ModelBuilder};
use molla_solvers::{CAP_SLACK, Solver, VbdSolver, VbdStats};

const DT: Real = 1.0 / 60.0;
const NODES: u32 = 24;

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

/// A 1 m sheet of a 100 N/m membrane hung by two corners at 12 iterations of 4 substeps, on
/// the GPU when `engine` is given; worst edge stretch over the last second of three.
fn hung_sheet(cap: Option<Real>, engine: Option<&Engine>) -> Real {
    hung_report(cap, engine, 12).0
}

/// [`hung_sheet`] at `iterations` a substep, with the solver's report over the last second
/// and the worst stretch at the end.
fn hung_report(
    cap: Option<Real>,
    engine: Option<&Engine>,
    iterations: usize,
) -> (Real, VbdStats, Real) {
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
            NODES,
            NODES,
            material,
            0.005,
            WorldId(0),
        )
        .unwrap();
    b.pin_particle(grid.particle(0, 0));
    b.pin_particle(grid.particle(NODES - 1, 0));
    let mut model = b.build().unwrap();
    let edges = edges(&model, &grid);
    let (mut a, mut next) = (model.state().unwrap(), model.state().unwrap());
    let mut control = model.control();
    let contacts = Contacts::with_capacity(1);
    let mut solver = match engine {
        Some(engine) => {
            let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
            model.upload_to_device(device, queue).unwrap();
            a.upload_to_device(device, queue).unwrap();
            next.upload_to_device(device, queue).unwrap();
            control.upload_to_device(device, queue).unwrap();
            VbdSolver::new_gpu(engine, &model).unwrap()
        }
        None => VbdSolver::new_cpu(),
    }
    .with_iterations(iterations)
    .with_substeps(4)
    .with_stretch_limit_sweeps(0);
    let (mut worst, mut last): (Real, Real) = (0.0, 0.0);
    for frame in 0..180 {
        solver
            .step(&model, &a, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut a, &mut next);
        if frame < 120 {
            continue;
        }
        if frame == 120 {
            solver.read_stats().unwrap();
        }
        if let Some(engine) = engine {
            let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
            a.particle_q.download(device, queue).unwrap();
        }
        let q = a.particle_q.host().unwrap();
        assert!(q.iter().all(|p| p.is_finite()), "frame {frame}: blew up");
        last = edges
            .iter()
            .map(|&([p, r], rest)| q[p].distance(q[r]) / rest - 1.0)
            .fold(0.0, Real::max);
        worst = worst.max(last);
    }
    (worst, solver.read_stats().unwrap(), last)
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_hung_soft_sheet_stops_at_its_cap_inside_the_solve() {
    let engine = Engine::new_gpu().unwrap();
    let free = hung_sheet(None, Some(&engine));
    let capped = hung_sheet(Some(0.05), Some(&engine));
    let cpu = hung_sheet(Some(0.05), None);
    eprintln!(
        "hung sheet on the GPU: worst stretch {:.2} % free, {:.2} % capped at 5 % ({:.2} % on the CPU)",
        free * 100.0,
        capped * 100.0,
        cpu * 100.0
    );
    assert!(free > 0.15, "the free membrane stretches only {free}");
    assert!(capped <= 0.0515, "capped sheet stretches {capped}");
    assert!(
        capped >= 0.045,
        "capped sheet stops short of its cap at {capped}"
    );
    assert!(
        (capped - cpu).abs() < 2.0e-3,
        "GPU cap {capped} against the CPU's {cpu}"
    );
}

/// The GPU solve reports a cap it does not meet: at one iteration a substep the capped sheet
/// ends substeps more than [`CAP_SLACK`] of its cap past the cap, every such substep
/// counted, the largest excess matches the stretch measured from the positions and the last
/// one the end positions; at 12 iterations it ends none past the slack.
#[test]
#[ignore = "needs a GPU"]
fn gpu_cap_the_solve_does_not_meet_is_reported() {
    let engine = Engine::new_gpu().unwrap();
    const TOLERANCE: Real = 1.0e-5;
    let (loose, short, end) = hung_report(Some(0.05), Some(&engine), 1);
    let (held, full, _) = hung_report(Some(0.05), Some(&engine), 12);
    eprintln!(
        "GPU one iteration: stretch {:.2} %, {} substeps past the cap, excess {:.3} %; \
         12 iterations: stretch {:.2} %, {} past, excess {:.3} %",
        loose * 100.0,
        short.cap_violations,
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
