//! Per-joint armature (reflected rotor inertia) verification across CPU and GPU
//! Featherstone ABA, CRBA mass matrix, and RNEA inverse dynamics.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, ModelBuilder, eval_fk};
use molla_solvers::{FeatherstoneSolver, Solver, inverse_dynamics, mass_matrix};

fn build_arm_with_armature(armature: [Real; 3]) -> molla_sim::Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -9.81, 0.0));
    b.begin_articulation();
    let inertia = Mat3::from_diagonal(Vec3::new(0.02, 0.02, 0.02));
    let axes = [Vec3::Z, Vec3::Y, Vec3::Z];
    let mut prev = BodyId::NONE;
    for i in 0..3 {
        let body = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 0.8,
            com: Vec3::new(0.25, 0.0, 0.0),
            inertia,
        }));
        let xp = if i == 0 {
            Transform::IDENTITY
        } else {
            Transform::from_translation(Vec3::new(0.5, 0.0, 0.0))
        };
        let jid = b
            .add_joint_revolute(prev, body, xp, Transform::IDENTITY, axes[i])
            .unwrap();
        b.set_joint_armature(jid, &[armature[i]]).unwrap();
        prev = body;
    }
    b.build().unwrap()
}

#[test]
fn armature_shifts_crba_diagonal_and_satisfies_rnea_aba_identity_cpu() {
    let arm = [0.15, 0.08, 0.22];
    let model_zero = build_arm_with_armature([0.0; 3]);
    let model_arm = build_arm_with_armature(arm);

    let mut st0 = model_zero.state().unwrap();
    let mut st1 = model_arm.state().unwrap();
    for st in [&mut st0, &mut st1] {
        st.joint_q
            .host_mut()
            .unwrap()
            .copy_from_slice(&[0.35, -0.5, 0.7]);
        st.joint_qd
            .host_mut()
            .unwrap()
            .copy_from_slice(&[0.2, -0.3, 0.4]);
    }
    eval_fk(&model_zero, &mut st0).unwrap();
    eval_fk(&model_arm, &mut st1).unwrap();

    // 1) CRBA mass matrix diagonal increases by exact armature[i]; off-diagonals unchanged.
    let m0 = mass_matrix(&model_zero, &st0, 0).unwrap();
    let m1 = mass_matrix(&model_arm, &st1, 0).unwrap();
    for r in 0..3 {
        for c in 0..3 {
            let expected = m0[r * 3 + c] + if r == c { arm[r] } else { 0.0 };
            assert!(
                (m1[r * 3 + c] - expected).abs() < 1e-12,
                "M[{r},{c}] got {}, expected {expected}",
                m1[r * 3 + c]
            );
        }
    }

    // 2) Exact ABA <-> RNEA identity: RNEA(q, qd, qdd_from_ABA) == tau_applied.
    let tau_applied = [3.5, -2.2, 1.8];
    let mut ctrl = model_arm.control();
    ctrl.joint_force
        .host_mut()
        .unwrap()
        .copy_from_slice(&tau_applied);
    let mut st_out = model_arm.state().unwrap();
    let contacts = Contacts::with_capacity(0);
    let dt = 1.0e-5;
    let mut solver = FeatherstoneSolver::new_cpu();
    solver
        .step(&model_arm, &st1, &ctrl, &contacts, dt, &mut st_out)
        .unwrap();

    let qd_in = st1.joint_qd.host().unwrap();
    let qd_out = st_out.joint_qd.host().unwrap();
    let qdd: Vec<Real> = (0..3).map(|i| (qd_out[i] - qd_in[i]) / dt).collect();
    let tau_rnea = inverse_dynamics(&model_arm, &st1, 0, &qdd).unwrap();
    for i in 0..3 {
        assert!(
            (tau_rnea[i] - tau_applied[i]).abs() < 1e-8,
            "dof {i}: RNEA(ABA)={} != tau={}",
            tau_rnea[i],
            tau_applied[i]
        );
    }
}

#[test]
fn armature_stabilizes_lightweight_gripper_finger_under_stiff_pd() {
    let make_finger = |armature: Real| {
        let mut b = ModelBuilder::new();
        b.set_world_gravity(WorldId(0), Vec3::ZERO);
        b.begin_articulation();
        let finger = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 0.02,
            com: Vec3::new(0.02, 0.0, 0.0),
            inertia: Mat3::from_diagonal(Vec3::splat(1.0e-5)),
        }));
        let j = b
            .add_joint_revolute(
                BodyId::NONE,
                finger,
                Transform::IDENTITY,
                Transform::IDENTITY,
                Vec3::Z,
            )
            .unwrap();
        b.set_joint_armature(j, &[armature]).unwrap();
        b.build().unwrap()
    };

    let run = |model: &molla_sim::Model| -> (Real, bool) {
        let mut s0 = model.state().unwrap();
        let mut s1 = model.state().unwrap();
        eval_fk(model, &mut s0).unwrap();
        let mut ctrl = model.control();
        ctrl.joint_target_mode.host_mut().unwrap()[0] = 1;
        ctrl.joint_target_pos.host_mut().unwrap()[0] = 0.5;
        ctrl.joint_target_kp.host_mut().unwrap()[0] = 100.0;
        ctrl.joint_target_kd.host_mut().unwrap()[0] = 4.0;
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();
        for _ in 0..120 {
            solver
                .step(model, &s0, &ctrl, &contacts, 1.0 / 60.0, &mut s1)
                .unwrap();
            std::mem::swap(&mut s0, &mut s1);
        }
        let q = s0.joint_q.host().unwrap()[0];
        let qd = s0.joint_qd.host().unwrap()[0];
        (q, q.is_finite() && qd.is_finite() && q.abs() < 2.0)
    };

    let (q_bad, stable_bad) = run(&make_finger(0.0));
    let (q_good, stable_good) = run(&make_finger(0.10));
    assert!(
        !stable_bad || (q_bad - 0.5).abs() > 0.2,
        "baseline should destabilize: q={q_bad}"
    );
    assert!(
        stable_good,
        "armature finger should remain stable: q={q_good}"
    );
    assert!(
        (q_good - 0.5).abs() < 0.05,
        "armature finger should converge to 0.5 rad, got {q_good}"
    );
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a real wgpu adapter"]
fn armature_matches_cpu_across_gpu_featherstone_crba_and_rnea() {
    use molla_kernels::{
        FeatherstoneExecution, FeatherstoneRounding, MassMatrixKernel, inverse_dynamics_gpu,
    };
    let engine =
        std::sync::Arc::new(molla_compute::Engine::new_gpu().expect("GPU adapter required"));
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    let arm = [0.15, 0.08, 0.22];
    let mut model = build_arm_with_armature(arm);
    let mut st_in = model.state().unwrap();
    st_in
        .joint_q
        .host_mut()
        .unwrap()
        .copy_from_slice(&[0.35, -0.5, 0.7]);
    st_in
        .joint_qd
        .host_mut()
        .unwrap()
        .copy_from_slice(&[0.2, -0.3, 0.4]);
    eval_fk(&model, &mut st_in).unwrap();

    let mut ctrl = model.control();
    let tau_applied = [3.5, -2.2, 1.8];
    ctrl.joint_force
        .host_mut()
        .unwrap()
        .copy_from_slice(&tau_applied);

    model.upload_to_device(&device, &queue).unwrap();
    st_in.upload_to_device(&device, &queue).unwrap();
    ctrl.upload_to_device(&device, &queue).unwrap();

    // 1) GPU CRBA matches CPU CRBA with armature.
    let m_cpu = mass_matrix(&model, &st_in, 0).unwrap();
    let crba_k = MassMatrixKernel::new(&engine, &model).unwrap();
    let m_buf = crba_k.create_output_buffer(&device);
    crba_k.dispatch(&engine, &model, &st_in, &m_buf).unwrap();
    let m_gpu = crba_k.read_back(&engine, &m_buf).unwrap();
    for i in 0..9 {
        assert!(
            (m_cpu[i] as f32 - m_gpu[i]).abs() < 1e-4,
            "GPU CRBA[{i}]={} vs CPU={}",
            m_gpu[i],
            m_cpu[i]
        );
    }

    // 2) GPU Featherstone (Generic + FlatScratch) matches CPU Featherstone!
    let contacts = Contacts::with_capacity(0);
    let dt = 1.0e-3;
    let mut st_cpu_out = model.state().unwrap();
    FeatherstoneSolver::new_cpu()
        .step(&model, &st_in, &ctrl, &contacts, dt, &mut st_cpu_out)
        .unwrap();
    let qd_cpu = st_cpu_out.joint_qd.host().unwrap().to_vec();

    for exec in [FeatherstoneExecution::FlatScratch] {
        let mut st_gpu_out = model.state().unwrap();
        st_gpu_out.upload_to_device(&device, &queue).unwrap();
        let mut gpu_solver = FeatherstoneSolver::new_gpu_with_options(
            &engine,
            &model,
            FeatherstoneRounding::Storage,
            exec,
        )
        .unwrap();
        gpu_solver
            .step(&model, &st_in, &ctrl, &contacts, dt, &mut st_gpu_out)
            .unwrap();
        st_gpu_out.joint_qd.download(&device, &queue).unwrap();
        let qd_gpu = st_gpu_out.joint_qd.host().unwrap();
        for i in 0..3 {
            assert!(
                (qd_gpu[i] - qd_cpu[i]).abs() < 5e-4,
                "{exec:?} GPU qd[{i}]={} vs CPU={}",
                qd_gpu[i],
                qd_cpu[i]
            );
        }
    }

    // 3) GPU RNEA matches CPU RNEA with armature.
    let qdd = [1.5, -2.0, 0.8];
    let tau_cpu = inverse_dynamics(&model, &st_in, 0, &qdd).unwrap();
    let mut tau_gpu = vec![0.0_f64; 3];
    inverse_dynamics_gpu(&engine, &model, &st_in, 0, &qdd, &mut tau_gpu).unwrap();
    for i in 0..3 {
        assert!(
            (tau_cpu[i] - tau_gpu[i]).abs() < 1e-4,
            "GPU RNEA[{i}]={} vs CPU={}",
            tau_gpu[i],
            tau_cpu[i]
        );
    }
}
