//! Masked per-world CPU and GPU episode reset tests on 100 parallel 7-DOF arms.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, ModelBuilder, eval_fk};
use molla_solvers::{FeatherstoneSolver, Solver, WorldResetter};

fn build_n_world_franka(n_worlds: usize) -> molla_sim::Model {
    let mut b = ModelBuilder::new();
    let inertia = Mat3::from_diagonal(Vec3::splat(0.015));
    let axes = [
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
    ];
    let link_lens = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.107];
    for w in 0..n_worlds {
        let wid = WorldId(w as u32);
        b.set_world_gravity(wid, Vec3::new(0.0, -9.81, 0.0));
        b.begin_articulation();
        let mut prev = BodyId::NONE;
        let base_x = (w % 16) as Real * 2.0;
        let base_z = (w / 16) as Real * 2.0;
        for i in 0..7 {
            let body = b.add_body(BodyParams::new().with_world(wid).with_spatial_inertia(
                SpatialInertia {
                    mass: 1.0,
                    com: Vec3::new(0.0, 0.0, 0.05),
                    inertia,
                },
            ));
            let xp = if i == 0 {
                Transform::from_translation(Vec3::new(base_x, 0.0, base_z))
            } else {
                Transform::from_translation(Vec3::new(0.0, 0.0, link_lens[i - 1]))
            };
            let jid = b
                .add_joint_revolute(prev, body, xp, Transform::IDENTITY, axes[i])
                .unwrap();
            b.set_joint_armature(jid, &[0.05]).unwrap();
            prev = body;
        }
    }
    b.build().unwrap()
}

#[test]
fn masked_world_reset_100_arms_cpu_preserves_unmasked_worlds_exactly() {
    let n_worlds = 100usize;
    let model = build_n_world_franka(n_worlds);
    let mut initial = model.state().unwrap();
    eval_fk(&model, &mut initial).unwrap();
    let resetter = WorldResetter::new_cpu(initial.clone_host().unwrap());

    let mut s0 = initial.clone_host().unwrap();
    let mut s1 = model.state().unwrap();
    let mut ctrl = model.control();
    for i in 0..model.joint_dof_total {
        ctrl.joint_force.host_mut().unwrap()[i] = ((i % 7) as Real - 3.0) * 1.2;
    }
    let contacts = Contacts::with_capacity(0);
    let mut solver = FeatherstoneSolver::new_cpu();
    for _ in 0..10 {
        solver
            .step(&model, &s0, &ctrl, &contacts, 1.0 / 120.0, &mut s1)
            .unwrap();
        std::mem::swap(&mut s0, &mut s1);
    }

    let before_q = s0.joint_q.host().unwrap().to_vec();
    let before_qd = s0.joint_qd.host().unwrap().to_vec();
    let before_bq = s0.body_q.host().unwrap().to_vec();

    // Reset only odd worlds to custom per-world poses.
    let mask: Vec<bool> = (0..n_worlds).map(|w| w % 2 == 1).collect();
    let mut custom_q = vec![0.0; model.joint_coord_total];
    for w in 0..n_worlds {
        for j in 0..7 {
            custom_q[w * 7 + j] =
                0.1 * ((w % 5) as Real + 1.0) * if j % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let zeros_qd = vec![0.0; model.joint_dof_total];
    resetter
        .reset_worlds_with_joints(&model, &mut s0, &mask, Some(&custom_q), Some(&zeros_qd))
        .unwrap();

    // Compute ground-truth FK for custom_q to compare reset worlds.
    let mut gt = model.state().unwrap();
    gt.joint_q.host_mut().unwrap().copy_from_slice(&custom_q);
    eval_fk(&model, &mut gt).unwrap();

    let after_q = s0.joint_q.host().unwrap();
    let after_qd = s0.joint_qd.host().unwrap();
    let after_bq = s0.body_q.host().unwrap();
    let gt_bq = gt.body_q.host().unwrap();

    for w in 0..n_worlds {
        if w % 2 == 0 {
            // Unmasked worlds must be bit-for-bit unchanged.
            for j in 0..7 {
                assert_eq!(after_q[w * 7 + j], before_q[w * 7 + j]);
                assert_eq!(after_qd[w * 7 + j], before_qd[w * 7 + j]);
                assert_eq!(after_bq[w * 7 + j].position, before_bq[w * 7 + j].position);
            }
        } else {
            // Masked worlds must match custom_q, zero qd, and exact FK.
            for j in 0..7 {
                assert!((after_q[w * 7 + j] - custom_q[w * 7 + j]).abs() < 1e-12);
                assert_eq!(after_qd[w * 7 + j], 0.0);
                let pos_err = (after_bq[w * 7 + j].position - gt_bq[w * 7 + j].position).length();
                assert!(pos_err < 1e-12, "world {w} body {j} fk pos err={pos_err}");
            }
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a real wgpu adapter"]
fn masked_world_reset_100_arms_gpu_preserves_unmasked_and_benchmarks_speed() {
    use molla_kernels::{FeatherstoneExecution, FeatherstoneRounding};
    let engine = molla_compute::Engine::new_gpu().expect("GPU adapter required");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();

    let n_worlds = 100usize;
    let mut model = build_n_world_franka(n_worlds);
    let mut initial = model.state().unwrap();
    eval_fk(&model, &mut initial).unwrap();
    model.upload_to_device(&device, &queue).unwrap();
    initial.upload_to_device(&device, &queue).unwrap();

    let resetter = WorldResetter::new_gpu(&engine, &model, initial.clone_host().unwrap()).unwrap();

    let mut s0 = initial.clone_host().unwrap();
    let mut s1 = model.state().unwrap();
    s0.upload_to_device(&device, &queue).unwrap();
    s1.upload_to_device(&device, &queue).unwrap();

    let mut ctrl = model.control();
    for i in 0..model.joint_dof_total {
        ctrl.joint_force.host_mut().unwrap()[i] = ((i % 7) as Real - 3.0) * 1.2;
    }
    ctrl.upload_to_device(&device, &queue).unwrap();

    let contacts = Contacts::with_capacity(0);
    let mut gpu_solver = FeatherstoneSolver::new_gpu_with_options(
        &engine,
        &model,
        FeatherstoneRounding::Storage,
        FeatherstoneExecution::FlatScratch,
    )
    .unwrap();
    for _ in 0..10 {
        gpu_solver
            .step(&model, &s0, &ctrl, &contacts, 1.0 / 120.0, &mut s1)
            .unwrap();
        std::mem::swap(&mut s0, &mut s1);
    }

    s0.joint_q.download(&device, &queue).unwrap();
    s0.joint_qd.download(&device, &queue).unwrap();
    s0.body_q.download(&device, &queue).unwrap();
    let before_q = s0.joint_q.host().unwrap().to_vec();
    let before_qd = s0.joint_qd.host().unwrap().to_vec();
    let before_bq = s0.body_q.host().unwrap().to_vec();

    let mask: Vec<bool> = (0..n_worlds).map(|w| w % 2 == 1).collect();
    let mut custom_q = vec![0.0; model.joint_coord_total];
    for w in 0..n_worlds {
        for j in 0..7 {
            custom_q[w * 7 + j] =
                0.1 * ((w % 5) as Real + 1.0) * if j % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let zeros_qd = vec![0.0; model.joint_dof_total];

    // Warmup + timed masked GPU reset of 50/100 arms.
    resetter
        .reset_worlds_with_joints(&model, &mut s0, &mask, Some(&custom_q), Some(&zeros_qd))
        .unwrap();
    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    let t0 = std::time::Instant::now();
    for _ in 0..50 {
        resetter.reset_worlds(&model, &mut s0, &mask).unwrap();
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let avg_ms = (t0.elapsed().as_secs_f64() * 1e3) / 50.0;
    eprintln!(
        "GPU masked reset (50/100 7-DOF arms + FK): avg = {avg_ms:.3} ms ({:.0} Hz)",
        1000.0 / avg_ms.max(1e-6)
    );

    // Verify exact values on both masked and unmasked worlds.
    s0.joint_q.download(&device, &queue).unwrap();
    s0.joint_qd.download(&device, &queue).unwrap();
    s0.body_q.download(&device, &queue).unwrap();

    let mut gt = model.state().unwrap();
    gt.joint_q.host_mut().unwrap().copy_from_slice(&custom_q);
    eval_fk(&model, &mut gt).unwrap();

    let after_q = s0.joint_q.host().unwrap();
    let after_qd = s0.joint_qd.host().unwrap();
    let after_bq = s0.body_q.host().unwrap();
    let gt_bq = gt.body_q.host().unwrap();

    for w in 0..n_worlds {
        if w % 2 == 0 {
            for j in 0..7 {
                assert_eq!(
                    after_q[w * 7 + j],
                    before_q[w * 7 + j],
                    "even world {w} q changed!"
                );
                assert_eq!(
                    after_qd[w * 7 + j],
                    before_qd[w * 7 + j],
                    "even world {w} qd changed!"
                );
                assert!(
                    (after_bq[w * 7 + j].position - before_bq[w * 7 + j].position).length() < 1e-6
                );
            }
        } else {
            for j in 0..7 {
                assert!((after_q[w * 7 + j] - custom_q[w * 7 + j]).abs() < 1e-5);
                assert!(after_qd[w * 7 + j].abs() < 1e-6);
                let pos_err = (after_bq[w * 7 + j].position - gt_bq[w * 7 + j].position).length();
                assert!(
                    pos_err < 1e-4,
                    "GPU reset world {w} body {j} fk err={pos_err}"
                );
            }
        }
    }
}
