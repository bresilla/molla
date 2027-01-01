//! One XPBD scene stepped on the processor or on the device, with its
//! kinematic bodies moved along their own velocity.

use molla_compute::Engine;
use molla_geometry::CollisionPipeline;
use molla_math::{Quat, Real, SpatialVector, Transform};
use molla_sim::{BodyFlags, Contacts, Model, State};
use molla_solvers::{Solver, XpbdSolver};

pub const DT: Real = 1.0 / 240.0;

/// Pose and velocity of every body after each step.
pub type Track = Vec<Vec<(Transform, SpatialVector)>>;

/// Steps `model` from rest; `speeds` holds the velocity of each kinematic body.
pub fn run(
    engine: Option<&Engine>,
    mut model: Model,
    speeds: &[(usize, SpatialVector)],
    steps: usize,
    substeps: usize,
) -> Track {
    let gpu = engine.map(|e| (e.device().unwrap().clone(), e.queue().unwrap().clone()));
    let mut control = model.control();
    let mut solver = match engine {
        Some(engine) => XpbdSolver::new_gpu(engine, model.body_count as u32).unwrap(),
        None => XpbdSolver::new_cpu(),
    }
    .with_iterations(8)
    .with_substeps(substeps);
    let (mut now, mut next): (State, State) = (model.state().unwrap(), model.state().unwrap());
    if let Some((device, queue)) = &gpu {
        model.upload_to_device(device, queue).unwrap();
        control.upload_to_device(device, queue).unwrap();
        next.upload_to_device(device, queue).unwrap();
    }
    for &(body, speed) in speeds {
        let flags = model.body_flags.host().unwrap()[body];
        assert_ne!(flags & BodyFlags::KINEMATIC, 0, "body {body} is free");
        now.body_qd.host_mut().unwrap()[body] = speed;
    }
    let mut contacts = Contacts::with_capacity(64);
    let mut pipeline = CollisionPipeline::new();
    pipeline.set_speculative_time(DT);
    let mut track = Track::new();
    for _ in 0..steps {
        pipeline.collide(&model, &now, &mut contacts).unwrap();
        if let Some((device, queue)) = &gpu {
            now.upload_to_device(device, queue).unwrap();
            contacts.upload_to_device(device, queue).unwrap();
        }
        solver
            .step(&model, &now, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut now, &mut next);
        if let Some((device, queue)) = &gpu {
            now.download_from_device(device, queue).unwrap();
        }
        let q = now.body_q.host_mut().unwrap();
        for &(body, speed) in speeds {
            q[body].position += speed.linear * DT;
            q[body].rotation = Quat::from_scaled_axis(speed.angular * DT) * q[body].rotation;
        }
        let qd = now.body_qd.host().unwrap();
        let q = now.body_q.host().unwrap();
        track.push(q.iter().copied().zip(qd.iter().copied()).collect());
    }
    track
}
