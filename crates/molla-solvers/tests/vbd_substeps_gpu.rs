//! Substeps on the GPU VBD backend: from rest a free sheet falls `g dt² (n + 1) / (2 n)` in one
//! step of `n` implicit Euler substeps on both backends, and a sheet hung by two corners swings
//! the same on both at four substeps. The GPU reports the residual of each substep's last
//! iteration as the CPU does.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::WorldId;
use molla_math::{GRAVITY, Real, Vec3};
use molla_sim::{ClothMaterial, Contacts, Model, ModelBuilder};
use molla_solvers::{Solver, VbdSolver, VbdStats};

const NODES: u32 = 16;

fn sheet(pinned: bool) -> Model {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.0);
    b.set_world_gravity(WorldId(0), Vec3::NEG_Y * GRAVITY);
    let material = ClothMaterial::neo_hookean(1.0e3 / 5.0e-4, 0.3, 5.0e-4, 0.2)
        .unwrap()
        .with_bending(1.0e-5);
    let grid = b
        .add_cloth_sheet(
            Vec3::new(-0.25, 1.0, -0.25),
            Vec3::X * 0.5,
            Vec3::Z * 0.5,
            NODES,
            NODES,
            material,
            0.004,
            WorldId(0),
        )
        .unwrap();
    if pinned {
        b.pin_particle(grid.particle(0, 0));
        b.pin_particle(grid.particle(NODES - 1, 0));
    }
    b.build().unwrap()
}

/// Positions of the sheet after `steps` steps of `dt` at `substeps`, on the GPU when
/// `engine` is given.
fn run(
    pinned: bool,
    engine: Option<&Engine>,
    substeps: usize,
    steps: usize,
    dt: Real,
) -> Vec<Vec3> {
    run_iterations(pinned, engine, substeps, steps, dt, 10).0
}

/// [`run`] at `iterations` per substep, with the solve stats of the last step.
fn run_iterations(
    pinned: bool,
    engine: Option<&Engine>,
    substeps: usize,
    steps: usize,
    dt: Real,
    iterations: usize,
) -> (Vec<Vec3>, VbdStats) {
    let mut model = sheet(pinned);
    let (mut a, mut next) = (model.state().unwrap(), model.state().unwrap());
    let mut control = model.control();
    let contacts = Contacts::with_capacity(1);
    let mut solver = match engine {
        Some(engine) => {
            let device = engine.device().unwrap().clone();
            let queue = engine.queue().unwrap().clone();
            model.upload_to_device(&device, &queue).unwrap();
            a.upload_to_device(&device, &queue).unwrap();
            next.upload_to_device(&device, &queue).unwrap();
            control.upload_to_device(&device, &queue).unwrap();
            VbdSolver::new_gpu(engine, &model).unwrap()
        }
        None => VbdSolver::new_cpu(),
    }
    .with_iterations(iterations)
    .with_substeps(substeps);
    let mut stats = VbdStats::default();
    for _ in 0..steps {
        solver
            .step(&model, &a, &control, &contacts, dt, &mut next)
            .unwrap();
        std::mem::swap(&mut a, &mut next);
        stats = solver.read_stats().unwrap();
    }
    if let Some(engine) = engine {
        let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
        a.particle_q.download(device, queue).unwrap();
    }
    (a.particle_q.host().unwrap().to_vec(), stats)
}

fn mean_y(q: &[Vec3]) -> Real {
    q.iter().map(|p| p.y).sum::<Real>() / q.len() as Real
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_free_sheet_falls_the_implicit_euler_distance_of_its_substeps() {
    let engine = Engine::new_gpu().expect("GPU adapter");
    let dt = 1.0 / 30.0;
    for substeps in [1, 4] {
        let n = substeps as Real;
        let theory = GRAVITY * dt * dt * (n + 1.0) / (2.0 * n);
        for (backend, engine) in [("cpu", None), ("gpu", Some(&engine))] {
            let drop = 1.0 - mean_y(&run(false, engine, substeps, 1, dt));
            eprintln!("{backend} at {substeps} substeps falls {drop:.6} m, theory {theory:.6} m");
            assert!(
                (drop / theory - 1.0).abs() < 1.0e-3,
                "{backend} at {substeps} substeps falls {drop}, theory {theory}"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_hung_sheet_swings_as_on_the_cpu_at_four_substeps() {
    let engine = Engine::new_gpu().expect("GPU adapter");
    let (dt, steps) = (1.0 / 60.0, 30);
    let cpu = run(true, None, 4, steps, dt);
    let gpu = run(true, Some(&engine), 4, steps, dt);
    let single = run(true, Some(&engine), 1, steps, dt);
    let gap = |q: &[Vec3]| {
        q.iter()
            .zip(&cpu)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0, Real::max)
    };
    let (four, one) = (gap(&gpu), gap(&single));
    eprintln!(
        "hung sheet after 0.5 s: gpu at 4 substeps {:.2} mm from the cpu, at 1 substep {:.2} mm",
        four * 1e3,
        one * 1e3
    );
    assert!(gpu.iter().all(|p| p.is_finite()), "the gpu sheet blew up");
    assert!(
        four < 0.25 * one,
        "gpu at 4 substeps is {four} m from the cpu, at 1 substep {one} m"
    );
}

/// A step of four substeps reports its iterations and four substeps on both backends, and the
/// GPU's residuals, of the last substep and the largest since the last read, lie within a
/// tenth of the CPU's at 4 and at 64 iterations.
#[test]
#[ignore = "needs a GPU"]
fn gpu_substeps_report_their_residuals() {
    let engine = Engine::new_gpu().expect("GPU adapter");
    for iterations in [4, 64] {
        let [cpu, gpu] = [None, Some(&engine)].map(|engine| {
            let (_, stats) = run_iterations(true, engine, 4, 3, 1.0 / 60.0, iterations);
            assert_eq!(stats.iterations as usize, iterations, "{stats:?}");
            assert_eq!(stats.substeps, 4, "{stats:?}");
            assert!(
                stats.residual.is_finite() && stats.residual > 0.0,
                "{stats:?}"
            );
            assert!(stats.max_residual >= stats.residual, "{stats:?}");
            stats
        });
        eprintln!(
            "{iterations} iterations: residual gpu {:.4e} cpu {:.4e}, largest gpu {:.4e} cpu {:.4e}",
            gpu.residual, cpu.residual, gpu.max_residual, cpu.max_residual
        );
        assert!(
            (gpu.residual - cpu.residual).abs() < 0.1 * cpu.residual,
            "{gpu:?} against {cpu:?}"
        );
        assert!(
            (gpu.max_residual - cpu.max_residual).abs() < 0.1 * cpu.max_residual,
            "{gpu:?} against {cpu:?}"
        );
    }
}
