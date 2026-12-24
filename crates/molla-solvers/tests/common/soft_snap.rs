//! Scenes where tension-only springs snap soft cloth at about 100 m/s toward cloth it is not
//! paired with at the step start, and a driver that steps them on either backend.

use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{Contacts, Model, ModelBuilder};
use molla_solvers::{Solver, VbdSolver};

/// A 2×2 cloth patch 0.9 m under a pinned 2 m sheet, tied by tension-only springs of
/// `stiffness` and rest length 0.5 m to anchors 1.2 m above the sheet; returns the model and the
/// patch's first particle and count.
pub fn patch_under_sheet(stiffness: Real) -> (Model, u32, u32) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let n = 9;
    let (sheet, _, _) = b.add_cloth_grid(
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 2.0),
        n,
        n,
        0.01,
        0.005,
        1.0e-6,
        0.05,
        WorldId(0),
    );
    for i in 0..n * n {
        b.pin_particle(sheet + i);
    }
    let (patch, _, _) = b.add_cloth_grid(
        Vec3::new(-0.05, -0.9, -0.05),
        Vec3::new(0.1, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.1),
        2,
        2,
        0.01,
        0.005,
        1.0e-6,
        0.05,
        WorldId(0),
    );
    for i in 0..4 {
        let at = Vec3::new(
            -0.05 + 0.1 * Real::from(i % 2),
            1.2,
            -0.05 + 0.1 * Real::from(i / 2),
        );
        let anchor = b.add_particle(at, 0.0, 0.005, WorldId(0));
        b.add_tension_element(patch + i, anchor, 0.5, stiffness)
            .unwrap();
    }
    (b.build().unwrap(), patch, 4)
}

/// Spring stiffness of [`patch_under_sheet`] that pushes the patch into the sheet with `push` in
/// all, 0.7 m past rest.
pub fn pressing(push: Real) -> Real {
    push / (4.0 * 0.7)
}

/// A 2 m pinned strip along x at y = 0, 1 cm wide, and 0.9 m below it a free strip along z,
/// 1 cm wide, tied by tension-only springs of 500 N/m and rest length 0.5 m to anchors 1.2 m
/// above the pinned one. Only the strips' long edges can meet: neither strip's vertices lie
/// over the other strip. Returns the model and the free strip's first particle.
pub fn crosswise_strips() -> (Model, u32) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let (fixed, _, _) = b.add_cloth_grid(
        Vec3::new(-1.0, 0.0, -0.005),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.01),
        2,
        2,
        0.01,
        0.002,
        1.0e-6,
        0.05,
        WorldId(0),
    );
    for i in 0..4 {
        b.pin_particle(fixed + i);
    }
    let (free, _, _) = b.add_cloth_grid(
        Vec3::new(-0.005, -0.9, -1.0),
        Vec3::new(0.01, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 2.0),
        2,
        2,
        0.01,
        0.002,
        1.0e-6,
        0.05,
        WorldId(0),
    );
    for i in 0..4 {
        let at = Vec3::new(
            -0.005 + 0.01 * Real::from(i % 2),
            1.2,
            -1.0 + 2.0 * Real::from(i / 2),
        );
        let anchor = b.add_particle(at, 0.0, 0.002, WorldId(0));
        b.add_tension_element(free + i, anchor, 0.5, 500.0).unwrap();
    }
    (b.build().unwrap(), free)
}

/// Height of the free strip's long edges where they cross the pinned strip's, highest first.
pub fn crossing_height(q: &[Vec3], free: u32) -> Real {
    let mut highest = Real::NEG_INFINITY;
    for side in 0..2 {
        let (p0, p1) = (q[(free + side) as usize], q[(free + 2 + side) as usize]);
        for z in [-0.005, 0.005] {
            let t = (z - p0.z) / (p1.z - p0.z);
            highest = highest.max(p0.y + (p1.y - p0.y) * t);
        }
    }
    highest
}

/// Steps `model` from rest `steps` times by `dt` at `iterations`, contact stiffness 1e5 and
/// margin 1 cm, on the GPU when `gpu` is set, and calls `visit` with the positions and
/// velocities after each step.
pub fn run(
    #[allow(unused_mut)] mut model: Model,
    gpu: bool,
    iterations: usize,
    dt: Real,
    steps: usize,
    mut visit: impl FnMut(&[Vec3], &[Vec3]),
) {
    let (control, contacts) = (model.control(), Contacts::with_capacity(8));
    let configure = |solver: VbdSolver| {
        solver
            .with_iterations(iterations)
            .with_contact_stiffness(1.0e5)
            .with_vt_contact_margin(0.01)
    };
    if gpu {
        #[cfg(feature = "gpu")]
        {
            let engine = molla_compute::Engine::new_gpu().expect("GPU adapter");
            let device = engine.device().unwrap().clone();
            let queue = engine.queue().unwrap().clone();
            model.upload_to_device(&device, &queue).unwrap();
            let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
            a.upload_to_device(&device, &queue).unwrap();
            b.upload_to_device(&device, &queue).unwrap();
            let mut solver = configure(VbdSolver::new_gpu(&engine, &model).unwrap());
            for _ in 0..steps {
                Solver::step(&mut solver, &model, &a, &control, &contacts, dt, &mut b).unwrap();
                std::mem::swap(&mut a, &mut b);
                a.particle_q.download(&device, &queue).unwrap();
                a.particle_qd.download(&device, &queue).unwrap();
                visit(a.particle_q.host().unwrap(), a.particle_qd.host().unwrap());
            }
            return;
        }
        #[cfg(not(feature = "gpu"))]
        panic!("the GPU backend needs the gpu feature");
    }
    let mut solver = configure(VbdSolver::new_cpu());
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    for _ in 0..steps {
        Solver::step(&mut solver, &model, &a, &control, &contacts, dt, &mut b).unwrap();
        std::mem::swap(&mut a, &mut b);
        visit(a.particle_q.host().unwrap(), a.particle_qd.host().unwrap());
    }
}
