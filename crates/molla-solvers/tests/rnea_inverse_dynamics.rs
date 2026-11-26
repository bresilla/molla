//! RNEA inverse-dynamics tests.

use molla_core::BodyId;
use molla_math::{Mat3, Real, SpatialInertia, Transform, Vec3 as V3};
use molla_sim::{BodyParams, ModelBuilder};
use molla_solvers::{inverse_dynamics, mass_matrix};

/// Pendulum at q = π/4, q̇ = 0, q̈ = 0. RNEA should return the joint
/// torque τ that holds the link in place against gravity, which
/// equals the gravity torque about the joint axis.
#[test]
fn pendulum_gravity_torque_matches_rnea() {
    let mass = 1.0_f64;
    let l = 0.5_f64;
    let i_xx = mass * (2.0 * l).powi(2) / 12.0;
    let inertia = Mat3::from_diagonal(V3::new(i_xx, 0.0, i_xx));

    let mut b = ModelBuilder::new();
    let link = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
        mass,
        com: V3::ZERO,
        inertia,
    }));
    b.add_joint_revolute(
        BodyId::NONE,
        link,
        Transform::IDENTITY,
        Transform::from_translation(V3::new(0.0, -l, 0.0)),
        V3::Z,
    )
    .unwrap();
    let model = b.build().unwrap();

    let mut state = model.state().unwrap();
    state.joint_q.host_mut().unwrap()[0] = std::f64::consts::FRAC_PI_4;
    molla_sim::eval_fk(&model, &mut state).unwrap();

    // q̈ = 0: RNEA returns the torque required to hold the
    // pendulum static at q = π/4 against gravity. From the
    // Lagrangian: τ_static = m·g·L·sin(q).
    // The RNEA convention returns τ such that M·q̈ + C·q̇ + G(q) = τ.
    // With q̇ = 0 and q̈ = 0: τ = G(q) = -gravity torque (the torque
    // YOU must apply to cancel gravity).
    let qdd = vec![0.0_f64];
    let tau = inverse_dynamics(&model, &state, 0, &qdd).unwrap();
    assert_eq!(tau.len(), 1);

    let q = state.joint_q.host().unwrap()[0];
    let g = molla_math::GRAVITY;
    let tau_g_external = mass * g * l * q.sin(); // gravity-driven swing torque
    // To hold static, applied τ must oppose gravity → τ = -tau_g_external.
    let expected = -tau_g_external;
    let got = tau[0];
    eprintln!("pendulum: τ_RNEA={got:.6}, expected={expected:.6}");
    assert!(
        (got - expected).abs() < 1e-9,
        "RNEA gravity torque off: got {got}, expected {expected}"
    );
}

/// CRBA + RNEA closed loop: pick an arbitrary q, q̇, q̈; compute
/// τ via RNEA; then verify M(q)·q̈ + bias = τ where bias = RNEA(q̇, q̈=0).
/// The relation `RNEA(q, q̇, q̈) = M(q)·q̈ + RNEA(q, q̇, 0)` is the
/// classical decomposition of inverse dynamics.
#[test]
fn rnea_decomposes_into_mass_matrix_plus_bias() {
    let mass = 1.5_f64;
    let l = 0.4_f64;
    let i_xx = mass * (2.0 * l).powi(2) / 12.0;
    let inertia = Mat3::from_diagonal(V3::new(i_xx, 0.0, i_xx));

    let mut b = ModelBuilder::new();
    let l0 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
        mass,
        com: V3::ZERO,
        inertia,
    }));
    let l1 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
        mass,
        com: V3::ZERO,
        inertia,
    }));
    b.add_joint_revolute(
        BodyId::NONE,
        l0,
        Transform::IDENTITY,
        Transform::from_translation(V3::new(0.0, -l, 0.0)),
        V3::Z,
    )
    .unwrap();
    b.add_joint_revolute(
        l0,
        l1,
        Transform::from_translation(V3::new(0.0, l, 0.0)),
        Transform::from_translation(V3::new(0.0, -l, 0.0)),
        V3::Z,
    )
    .unwrap();
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    // Non-trivial config + velocities.
    state
        .joint_q
        .host_mut()
        .unwrap()
        .copy_from_slice(&[0.3, -0.2]);
    state
        .joint_qd
        .host_mut()
        .unwrap()
        .copy_from_slice(&[0.4, 0.1]);
    molla_sim::eval_fk(&model, &mut state).unwrap();

    let qdd_test = [1.7_f64, -0.6];
    let tau_full = inverse_dynamics(&model, &state, 0, &qdd_test).unwrap();
    let tau_bias = inverse_dynamics(&model, &state, 0, &[0.0, 0.0]).unwrap();
    let m = mass_matrix(&model, &state, 0).unwrap();
    let n = (m.len() as f64).sqrt() as usize;
    assert_eq!(n, 2);

    // M·q̈ + bias should equal tau_full.
    let mut mqdd = [0.0_f64; 2];
    for i in 0..n {
        for j in 0..n {
            mqdd[i] += m[i * n + j] * qdd_test[j];
        }
    }
    for i in 0..n {
        let expected = mqdd[i] + tau_bias[i];
        let got = tau_full[i];
        let err = (got - expected).abs();
        eprintln!("i={i}: τ_full={got:.6}, M·q̈+bias={expected:.6}, |Δ|={err:.2e}");
        assert!(
            err < 1e-9,
            "RNEA decomposition broken at i={i}: |Δ|={err:.4e}"
        );
    }
}

/// Empty model returns empty.
#[test]
fn rnea_empty_returns_empty() {
    let model = ModelBuilder::new().build().unwrap();
    let state = model.state().unwrap();
    let tau = inverse_dynamics(&model, &state, 0, &[]).unwrap();
    assert!(tau.is_empty());
    let _: Real = 0.0;
}

#[cfg(feature = "gpu")]
#[path = "support/hardware_engine.rs"]
mod hardware_engine;

#[cfg(feature = "gpu")]
mod gpu_parity {
    use super::*;
    use molla_math::SpatialVector;
    use molla_sim::BodyFlags;

    fn assert_gpu_matches_cpu(
        label: &str,
        mut model: molla_sim::Model,
        mut state: molla_sim::State,
        qdd: &[Real],
    ) {
        let engine = hardware_engine::engine();
        let device = engine.device().unwrap();
        let queue = engine.queue().unwrap();
        model.upload_to_device(device, queue).unwrap();
        state.upload_to_device(device, queue).unwrap();

        let tau_cpu = inverse_dynamics(&model, &state, 0, qdd).unwrap();
        let mut tau_gpu = vec![0.0_f64; qdd.len()];
        molla_kernels::inverse_dynamics_gpu(
            &engine,
            &model,
            &state,
            0,
            qdd,
            &mut tau_gpu,
        )
        .unwrap();
        assert_eq!(tau_cpu.len(), tau_gpu.len(), "{label}: length mismatch");
        for (i, (&c, &g)) in tau_cpu.iter().zip(tau_gpu.iter()).enumerate() {
            assert!(
                (c - g).abs() < 1e-3,
                "{label}[{i}]: cpu={c:.6} gpu={g:.6} diff={:.3e}",
                (c - g).abs()
            );
        }
    }

    #[test]
    #[ignore = "requires GPU through make test-gpu"]
    fn gpu_rnea_matches_cpu_for_reversed_locked_and_prescribed_chains() {
        let inertia = Mat3::from_diagonal(V3::new(0.25, 0.35, 0.45));

        // 1. Reversed revolute + prismatic 2-link chain.
        {
            let mut b = ModelBuilder::new();
            let l0 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.8,
                com: V3::new(0.05, -0.1, 0.02),
                inertia,
            }));
            let l1 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.2,
                com: V3::new(-0.04, 0.08, 0.0),
                inertia,
            }));
            let j0 = b
                .add_joint_revolute(
                    BodyId::NONE,
                    l0,
                    Transform::from_translation(V3::new(0.1, 0.2, 0.0)),
                    Transform::from_translation(V3::new(0.0, -0.35, 0.0)),
                    V3::Z,
                )
                .unwrap();
            b.set_joint_reversed(j0, true).unwrap();
            let j1 = b
                .add_joint_prismatic(
                    l0,
                    l1,
                    Transform::from_translation(V3::new(0.0, 0.25, 0.0)),
                    Transform::from_translation(V3::new(0.0, -0.15, 0.0)),
                    V3::X,
                )
                .unwrap();
            b.set_joint_reversed(j1, true).unwrap();
            let model = b.build().unwrap();
            let mut state = model.state().unwrap();
            state
                .joint_q
                .host_mut()
                .unwrap()
                .copy_from_slice(&[0.45, 0.2]);
            state
                .joint_qd
                .host_mut()
                .unwrap()
                .copy_from_slice(&[-0.6, 0.35]);
            molla_sim::eval_fk(&model, &mut state).unwrap();
            assert_gpu_matches_cpu("reversed_chain", model, state, &[1.2, -0.8]);
        }

        // 2. Scalar equality-locked revolute root + dynamic revolute child.
        {
            let mut b = ModelBuilder::new();
            let l0 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 2.0,
                com: V3::ZERO,
                inertia,
            }));
            let l1 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.5,
                com: V3::new(0.0, -0.2, 0.0),
                inertia,
            }));
            let j0 = b
                .add_joint_revolute(
                    BodyId::NONE,
                    l0,
                    Transform::IDENTITY,
                    Transform::from_translation(V3::new(0.0, -0.3, 0.0)),
                    V3::Z,
                )
                .unwrap();
            b.set_joint_limits(j0, &[0.3], &[0.3]).unwrap();
            b.add_joint_revolute(
                l0,
                l1,
                Transform::from_translation(V3::new(0.0, 0.3, 0.0)),
                Transform::from_translation(V3::new(0.0, -0.25, 0.0)),
                V3::Z,
            )
            .unwrap();
            let model = b.build().unwrap();
            let mut state = model.state().unwrap();
            state
                .joint_q
                .host_mut()
                .unwrap()
                .copy_from_slice(&[0.3, -0.5]);
            state
                .joint_qd
                .host_mut()
                .unwrap()
                .copy_from_slice(&[0.0, 0.9]);
            molla_sim::eval_fk(&model, &mut state).unwrap();
            assert_gpu_matches_cpu("scalar_equality_lock", model, state, &[2.5, -1.1]);
        }

        // 3. FIXED root on revolute joint + dynamic revolute child.
        {
            let mut b = ModelBuilder::new();
            let root = b.add_body(BodyParams {
                flags: BodyFlags::FIXED,
                ..BodyParams::new().with_spatial_inertia(SpatialInertia {
                    mass: 5.0,
                    com: V3::ZERO,
                    inertia,
                })
            });
            let child = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.5,
                com: V3::new(0.0, -0.3, 0.0),
                inertia,
            }));
            b.add_joint_revolute(
                BodyId::NONE,
                root,
                Transform::IDENTITY,
                Transform::IDENTITY,
                V3::Z,
            )
            .unwrap();
            b.add_joint_revolute(
                root,
                child,
                Transform::from_translation(V3::new(0.2, 0.0, 0.0)),
                Transform::from_translation(V3::new(0.0, 0.4, 0.0)),
                V3::Z,
            )
            .unwrap();
            let model = b.build().unwrap();
            let mut state = model.state().unwrap();
            state
                .joint_q
                .host_mut()
                .unwrap()
                .copy_from_slice(&[0.0, 0.6]);
            state
                .joint_qd
                .host_mut()
                .unwrap()
                .copy_from_slice(&[0.0, -0.7]);
            molla_sim::eval_fk(&model, &mut state).unwrap();
            assert_gpu_matches_cpu("fixed_root_chain", model, state, &[1.0, 1.4]);
        }

        // 4. KINEMATIC root with prescribed linear + angular velocity + dynamic revolute child.
        {
            let mut b = ModelBuilder::new();
            let root = b.add_body(BodyParams {
                flags: BodyFlags::KINEMATIC,
                ..BodyParams::new().with_spatial_inertia(SpatialInertia {
                    mass: 3.0,
                    com: V3::new(0.1, 0.0, 0.0),
                    inertia,
                })
            });
            let child = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.4,
                com: V3::new(0.0, -0.25, 0.0),
                inertia,
            }));
            b.add_joint_revolute(
                BodyId::NONE,
                root,
                Transform::IDENTITY,
                Transform::IDENTITY,
                V3::Z,
            )
            .unwrap();
            b.add_joint_revolute(
                root,
                child,
                Transform::from_translation(V3::new(0.3, 0.1, 0.0)),
                Transform::from_translation(V3::new(0.0, 0.35, 0.0)),
                V3::Z,
            )
            .unwrap();
            let model = b.build().unwrap();
            let mut state = model.state().unwrap();
            state
                .joint_q
                .host_mut()
                .unwrap()
                .copy_from_slice(&[0.0, 0.5]);
            state
                .joint_qd
                .host_mut()
                .unwrap()
                .copy_from_slice(&[0.0, 0.8]);
            molla_sim::eval_fk(&model, &mut state).unwrap();
            state.body_qd.host_mut().unwrap()[0] =
                SpatialVector::new(V3::new(1.2, -0.4, 0.3), V3::new(0.2, -0.5, 1.1));
            assert_gpu_matches_cpu("kinematic_root_chain", model, state, &[0.0, -0.9]);
        }
    }

    #[test]
    #[ignore = "requires GPU through make test-gpu"]
    fn gpu_rnea_matches_cpu_for_all_multidof_joint_kinds() {
        let inertia = Mat3::from_diagonal(V3::new(0.3, 0.4, 0.5));

        // 1. Free root -> Ball (partially locked angular axis 1) -> D6 (partially locked lin X & ang Z) -> Cable.
        {
            let mut b = ModelBuilder::new();
            let b0 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 2.2,
                com: V3::new(0.05, -0.08, 0.02),
                inertia,
            }));
            let b1 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.4,
                com: V3::new(0.0, -0.15, 0.04),
                inertia,
            }));
            let b2 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.1,
                com: V3::new(0.03, 0.06, -0.02),
                inertia,
            }));
            let b3 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 0.9,
                com: V3::new(0.0, -0.1, 0.0),
                inertia,
            }));
            b.add_joint_free(
                BodyId::NONE,
                b0,
                Transform::from_translation(V3::new(0.1, 0.2, -0.1)),
                Transform::IDENTITY,
            )
            .unwrap();
            let j_ball = b
                .add_joint_ball(
                    b0,
                    b1,
                    Transform::from_translation(V3::new(0.0, 0.25, 0.0)),
                    Transform::from_translation(V3::new(0.0, -0.15, 0.0)),
                )
                .unwrap();
            // Partial equality lock on Ball Y axis (tests FILTER_LOCKED parity).
            b.set_joint_limits(
                j_ball,
                &[f64::NAN, 0.0, f64::NAN],
                &[f64::NAN, 0.0, f64::NAN],
            )
            .unwrap();
            let j_d6 = b
                .add_joint_d6(
                    b1,
                    b2,
                    Transform::from_translation(V3::new(0.1, 0.2, 0.0)),
                    Transform::from_translation(V3::new(0.0, -0.1, 0.0)),
                )
                .unwrap();
            b.set_joint_limits(
                j_d6,
                &[0.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0],
                &[0.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0],
            )
            .unwrap();
            b.add_joint_cable(
                b2,
                b3,
                Transform::from_translation(V3::new(0.0, 0.15, 0.0)),
                Transform::from_translation(V3::new(0.0, -0.12, 0.0)),
                10.0,
                1.0,
                0.1,
                0.1,
            )
            .unwrap();

            let model = b.build().unwrap();
            let mut state = model.state().unwrap();
            // Free: 7 coords (3 pos + 4 quat), 6 dofs; Ball: 4 coords, 3 dofs;
            // D6: 7 coords, 6 dofs; Cable: 2 coords, 2 dofs. Total = 17 DOFs.
            let qd = [
                0.4, -0.3, 0.2, 0.5, -0.2, 0.6, // Free
                0.3, 0.0, -0.4, // Ball
                0.0, 0.25, -0.15, 0.2, -0.35, 0.0, // D6
                0.3, -0.5, // Cable
            ];
            let qdd = [
                1.1, -0.7, 0.5, -0.8, 0.4, 1.3, // Free
                -0.6, 0.9, 0.7, // Ball
                1.5, -0.4, 0.8, -0.3, 0.6, 2.0, // D6
                -0.9, 1.2, // Cable
            ];
            state.joint_qd.host_mut().unwrap().copy_from_slice(&qd);
            molla_sim::eval_fk(&model, &mut state).unwrap();
            assert_gpu_matches_cpu("free_ball_d6_cable_chain", model, state, &qdd);
        }

        // 2. Distance joint (6 DOFs) with non-zero linear + angular velocities & accelerations.
        {
            let mut b = ModelBuilder::new();
            let body = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.7,
                com: V3::new(0.02, -0.05, 0.03),
                inertia,
            }));
            b.add_joint_distance(
                BodyId::NONE,
                body,
                Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
                Transform::IDENTITY,
            )
            .unwrap();
            let model = b.build().unwrap();
            let mut state = model.state().unwrap();
            state.joint_q.host_mut().unwrap()[0] = 0.2;
            state.joint_q.host_mut().unwrap()[1] = -0.3;
            state.joint_q.host_mut().unwrap()[2] = 0.1;
            state
                .joint_qd
                .host_mut()
                .unwrap()
                .copy_from_slice(&[0.5, -0.2, 0.4, -0.3, 0.7, -0.5]);
            molla_sim::eval_fk(&model, &mut state).unwrap();
            assert_gpu_matches_cpu(
                "distance_joint",
                model,
                state,
                &[-0.4, 0.8, -0.6, 1.1, -0.9, 0.5],
            );
        }
    }
}
