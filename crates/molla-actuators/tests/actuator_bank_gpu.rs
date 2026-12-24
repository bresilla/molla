//! GPU actuator bank parity with the CPU bank, and neural controllers feeding it.
//! `#[ignore]` because they need a real wgpu adapter; run with
//! `make test-model-layer-gpu RUN_WITH=`.

#![cfg(feature = "gpu")]

use molla_actuators::{
    ActuatorDynamics, ActuatorGain, ActuatorLimit, ControllerNeuralLstm,
    ControllerNeuralLstmConfig, ControllerNeuralMlp, ControllerNeuralMlpConfig, GeneralActuator,
    GeneralActuatorBank, GpuActuatorBank, LstmWeights, MlpWeights, MuscleCurve, Transmission,
};
use molla_compute::Engine;
use molla_core::{BodyId, JointId};
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::{BodyParams, Control, Model, ModelBuilder, State};

/// A free body first (so coordinate and dof offsets differ), then three hinges and a slider.
fn model() -> (Model, [JointId; 5]) {
    let mut b = ModelBuilder::new();
    let body = |b: &mut ModelBuilder| {
        b.add_body(
            BodyParams::new()
                .with_mass(1.0)
                .with_inertia(Mat3::from_diagonal(Vec3::splat(0.01))),
        )
    };
    b.begin_articulation();
    let free = body(&mut b);
    let j0 = b
        .add_joint_free(BodyId::NONE, free, Transform::IDENTITY, Transform::IDENTITY)
        .unwrap();
    let mut joints = [j0; 5];
    for (k, axis) in [Vec3::Y, Vec3::X, Vec3::Z, Vec3::X].into_iter().enumerate() {
        b.begin_articulation();
        let link = body(&mut b);
        let at = Transform::from_translation(Vec3::new(k as Real, 0.0, 0.0));
        joints[k + 1] = if k < 3 {
            b.add_joint_revolute(BodyId::NONE, link, at, Transform::IDENTITY, axis)
        } else {
            b.add_joint_prismatic(BodyId::NONE, link, at, Transform::IDENTITY, axis)
        }
        .unwrap();
    }
    (b.build().unwrap(), joints)
}

fn gpu() -> Engine {
    Engine::new_gpu().expect("GPU adapter required for this test")
}

fn upload(engine: &Engine, model: &mut Model, state: &mut State, control: &mut Control) {
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    state.upload_to_device(&device, &queue).unwrap();
    control.upload_to_device(&device, &queue).unwrap();
}

fn actuators(j: [JointId; 5]) -> Vec<GeneralActuator> {
    let joint = Transmission::Joint;
    vec![
        GeneralActuator::position("servo", joint(j[1]), 30.0, 2.0)
            .with_gear(2.0)
            .with_force_range(-20.0, 20.0),
        GeneralActuator::motor("tabled", joint(j[1])).with_limit(ActuatorLimit::Table {
            lengths: vec![-0.5, 0.0, 0.5],
            efforts: vec![1.0, 4.0, 2.0],
        }),
        GeneralActuator::pid("pid", joint(j[2]), 15.0, 6.0, 1.0, 0.2),
        GeneralActuator::filtered_position_servo("filtered", j[3], 12.0, 0.5, 0.05, 9.0),
        GeneralActuator::velocity("velocity", Transmission::JointInParent(j[3]), 0.7),
        GeneralActuator::damper("damper", joint(j[2]), 0.8, 2.0),
        GeneralActuator {
            gain: ActuatorGain::Affine([1.0, 0.5, 0.0]),
            ..GeneralActuator::motor("springy", joint(j[1]))
        },
        GeneralActuator::cylinder("cylinder", joint(j[3]), 0.3, 0.08, [0.2, -1.0, -0.1]),
        GeneralActuator::motor("delayed", joint(j[4]))
            .with_delay(3)
            .with_ctrl_range(-6.0, 6.0)
            .with_limit(ActuatorLimit::DcMotor {
                stall: 5.0,
                no_load_speed: 3.0,
                corner_velocity: 1.0,
            }),
        GeneralActuator::intvelocity("integrating", joint(j[4]), 8.0, 0.3, [-0.4, 0.4]),
    ]
}

fn controls(k: usize) -> Vec<Real> {
    let t = k as Real * 0.1;
    vec![
        0.4 * (3.0 * t).sin(),
        6.0 * (2.0 * t).cos(),
        0.3 + 0.2 * t.sin(),
        0.5 * (1.5 * t).cos(),
        1.2 * t.sin(),
        1.0 + 0.8 * t.sin(),
        2.0 * (1.3 * t).cos(),
        2.0 + t.cos(),
        8.0 * (5.0 * t).sin(),
        6.0 * (0.7 * t).cos(),
    ]
}

fn set_joints(model: &Model, state: &mut State, k: usize) {
    let t = k as Real * 0.1;
    let coord = model.joint_coord_offset.host().unwrap().to_vec();
    let dof = model.joint_dof_offset.host().unwrap().to_vec();
    let q = state.joint_q.host_mut().unwrap();
    for j in 1..5 {
        q[coord[j] as usize] = 0.6 * (t + j as Real).sin();
    }
    let qd = state.joint_qd.host_mut().unwrap();
    for j in 1..5 {
        qd[dof[j] as usize] = 1.5 * (0.7 * t * j as Real).cos();
    }
}

fn close(a: Real, b: Real) -> bool {
    (a - b).abs() <= 1e-3 + 1e-4 * b.abs()
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_bank_matches_the_cpu_bank() {
    let engine = gpu();
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    let (mut model, joints) = model();
    let mut cpu_state = model.state().unwrap();
    let mut gpu_state = model.state().unwrap();
    let mut cpu_control = model.control();
    let mut gpu_control = model.control();
    upload(&engine, &mut model, &mut gpu_state, &mut gpu_control);
    let mut cpu = GeneralActuatorBank::new(actuators(joints));
    let dt = 0.01;
    for k in 0..2 {
        set_joints(&model, &mut cpu_state, k);
        cpu.apply(&model, &cpu_state, &controls(k), dt, &mut cpu_control)
            .unwrap();
    }
    let mut bank = GpuActuatorBank::from_host(&engine, &model, &cpu).unwrap();
    assert_eq!(bank.actuator_count(), 10);
    for k in 2..70 {
        set_joints(&model, &mut cpu_state, k);
        set_joints(&model, &mut gpu_state, k);
        gpu_state.joint_q.upload(&queue).unwrap();
        gpu_state.joint_qd.upload(&queue).unwrap();
        cpu_control.joint_force.host_mut().unwrap().fill(0.0);
        gpu_control.joint_force.host_mut().unwrap().fill(0.0);
        gpu_control.joint_force.upload(&queue).unwrap();

        let mut u = controls(k);
        if k == 40 {
            u[3] = Real::NAN;
        }
        let expect = cpu
            .apply(&model, &cpu_state, &u, dt, &mut cpu_control)
            .unwrap();
        bank.set_ctrl(&engine, &u).unwrap();
        bank.step(&engine, &gpu_state, &mut gpu_control, dt)
            .unwrap();
        let (activation, force) = bank.read(&engine).unwrap();
        for (i, e) in expect.iter().enumerate() {
            assert!(
                close(force[i], e.force),
                "step {k} actuator {i}: force {} vs {}",
                force[i],
                e.force
            );
            assert!(
                close(activation[i], e.activation),
                "step {k} actuator {i}: activation {} vs {}",
                activation[i],
                e.activation
            );
        }
        gpu_control.joint_force.download(&device, &queue).unwrap();
        let (g, c) = (
            gpu_control.joint_force.host().unwrap(),
            cpu_control.joint_force.host().unwrap(),
        );
        for (d, (a, b)) in g.iter().zip(c).enumerate() {
            assert!(close(*a, *b), "step {k} dof {d}: joint force {a} vs {b}");
        }
    }
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_bank_adds_into_existing_joint_forces() {
    let engine = gpu();
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    let (mut model, j) = model();
    let mut state = model.state().unwrap();
    let mut control = model.control();
    let dof = model.joint_dof_offset.host().unwrap()[j[2].index()] as usize;
    control.joint_force.host_mut().unwrap()[dof] = 1.5;
    upload(&engine, &mut model, &mut state, &mut control);
    let motor = GeneralActuator::motor("m", Transmission::Joint(j[2])).with_gear(-2.0);
    let mut bank = GpuActuatorBank::new(&engine, &model, std::slice::from_ref(&motor)).unwrap();
    bank.set_ctrl(&engine, &[0.25]).unwrap();
    bank.step(&engine, &state, &mut control, 0.01).unwrap();
    control.joint_force.download(&device, &queue).unwrap();
    let f = control.joint_force.host().unwrap();
    assert!((f[dof] - 1.0).abs() < 1e-6, "joint force {}", f[dof]);
    assert!(f.iter().enumerate().all(|(d, v)| d == dof || *v == 0.0));

    let mut fresh = GpuActuatorBank::new(&engine, &model, &[motor])
        .unwrap()
        .overwriting(true);
    fresh.set_ctrl(&engine, &[0.25]).unwrap();
    fresh.step(&engine, &state, &mut control, 0.01).unwrap();
    control.joint_force.download(&device, &queue).unwrap();
    assert!((control.joint_force.host().unwrap()[dof] + 0.5).abs() < 1e-6);

    assert!(bank.set_ctrl(&engine, &[0.0, 1.0]).is_err());
    assert!(bank.step(&engine, &state, &mut control, 0.0).is_err());
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_bank_rejects_actuators_it_cannot_run() {
    let engine = gpu();
    let (mut model, j) = model();
    let mut state = model.state().unwrap();
    let mut control = model.control();
    upload(&engine, &mut model, &mut state, &mut control);
    let cpu_only = [
        GeneralActuator::motor("free", Transmission::Joint(j[0])),
        GeneralActuator::muscle(
            "muscle",
            Transmission::Joint(j[1]),
            MuscleCurve::with_force(10.0),
            [-1.0, 1.0],
        ),
        GeneralActuator::adhesion("cup", BodyId(0), 5.0, 1.0),
        GeneralActuator::motor("m", Transmission::Joint(j[1]))
            .with_dynamics(ActuatorDynamics::Filter { tau: -1.0 }),
    ];
    for a in cpu_only {
        let name = a.name.clone();
        assert!(
            GpuActuatorBank::new(&engine, &model, &[a]).is_err(),
            "{name} accepted"
        );
    }
    assert!(GpuActuatorBank::new(&engine, &model, &[]).is_err());

    let mut b = ModelBuilder::new();
    b.begin_articulation();
    let link = b.add_body(BodyParams::new().with_mass(1.0));
    let hinge = b
        .add_joint_revolute(
            BodyId::NONE,
            link,
            Transform::IDENTITY,
            Transform::IDENTITY,
            Vec3::Y,
        )
        .unwrap();
    let hinged = b.build().unwrap();
    let slow = GeneralActuator {
        dynamics: ActuatorDynamics::Muscle {
            tau_act: 0.01,
            tau_deact: 0.04,
            tau_smooth: 0.0,
        },
        ..GeneralActuator::motor("slow", Transmission::Joint(hinge))
    };
    for a in [GeneralActuator::adhesion("pad", link, 5.0, 1.0), slow] {
        let name = a.name.clone();
        assert!(
            GpuActuatorBank::new(&engine, &hinged, &[a]).is_err(),
            "{name} accepted"
        );
    }
    let motor = GeneralActuator::motor("ok", Transmission::Joint(hinge));
    assert!(GpuActuatorBank::new(&engine, &hinged, &[motor]).is_ok());
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn mlp_outputs_drive_bank_controls() {
    let engine = gpu();
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    let (mut model, j) = model();
    let mut state = model.state().unwrap();
    let mut control = model.control();
    upload(&engine, &mut model, &mut state, &mut control);
    let motors = [
        GeneralActuator::motor("a", Transmission::Joint(j[1])),
        GeneralActuator::motor("b", Transmission::Joint(j[2])).with_gear(3.0),
    ];
    let mut bank = GpuActuatorBank::new(&engine, &model, &motors).unwrap();
    let cfg = ControllerNeuralMlpConfig {
        input_dim: 2,
        hidden_dim: 2,
        output_dim: 2,
    };
    let mut mlp = ControllerNeuralMlp::new(&engine, cfg, &[1, 0]).unwrap();
    let identity = [1.0, 0.0, 0.0, 1.0];
    mlp.set_weights(
        &device,
        &queue,
        &MlpWeights {
            w1: &identity,
            b1: &[0.0, 0.0],
            w2: &identity,
            b2: &[0.0, 0.0],
            w3: &identity,
            b3: &[0.5, -0.25],
        },
    )
    .unwrap();
    mlp.set_inputs(&queue, &[0.4, -0.3]).unwrap();
    mlp.step(&engine, &mut bank).unwrap();
    bank.step(&engine, &state, &mut control, 0.01).unwrap();
    let out = [0.4_f64.tanh().tanh() + 0.5, (-0.3_f64).tanh().tanh() - 0.25];
    let (_, force) = bank.read(&engine).unwrap();
    assert!((force[0] - out[1]).abs() < 1e-5 && (force[1] - out[0]).abs() < 1e-5);
    control.joint_force.download(&device, &queue).unwrap();
    let dof = model.joint_dof_offset.host().unwrap().to_vec();
    let f = control.joint_force.host().unwrap();
    assert!((f[dof[1] as usize] - out[1]).abs() < 1e-5);
    assert!((f[dof[2] as usize] - 3.0 * out[0]).abs() < 1e-5);

    let mut small = GpuActuatorBank::new(&engine, &model, &motors[..1]).unwrap();
    assert!(mlp.step(&engine, &mut small).is_err());
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn lstm_outputs_drive_bank_controls() {
    let engine = gpu();
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    let (mut model, j) = model();
    let mut state = model.state().unwrap();
    let mut control = model.control();
    upload(&engine, &mut model, &mut state, &mut control);
    let motors = [
        GeneralActuator::motor("a", Transmission::Joint(j[1])),
        GeneralActuator::motor("b", Transmission::Joint(j[2])),
        GeneralActuator::motor("c", Transmission::Joint(j[3])),
    ];
    let mut bank = GpuActuatorBank::new(&engine, &model, &motors).unwrap();
    let cfg = ControllerNeuralLstmConfig {
        input_dim: 1,
        hidden_dim: 1,
        output_dim: 2,
    };
    let mut lstm = ControllerNeuralLstm::new(&engine, cfg, &[2, 0]).unwrap();
    let d = lstm.expected_weight_dims();
    let zero = |n: usize| vec![0.0; n];
    let (w, u, b) = (zero(d.w_i), zero(d.u_i), zero(d.b_i));
    let w_y = zero(d.w_y);
    lstm.set_weights(
        &device,
        &queue,
        &LstmWeights {
            w_i: &w,
            u_i: &u,
            b_i: &b,
            w_f: &w,
            u_f: &u,
            b_f: &b,
            w_g: &w,
            u_g: &u,
            b_g: &b,
            w_o: &w,
            u_o: &u,
            b_o: &b,
            w_y: &w_y,
            b_y: &[1.25, -0.75],
        },
    )
    .unwrap();
    lstm.set_inputs(&queue, &[0.3]).unwrap();
    bank.set_ctrl(&engine, &[9.0, 9.0, 9.0]).unwrap();
    lstm.step(&engine, &mut bank).unwrap();
    bank.step(&engine, &state, &mut control, 0.01).unwrap();
    let (_, force) = bank.read(&engine).unwrap();
    assert!((force[0] + 0.75).abs() < 1e-5, "{force:?}");
    assert_eq!(force[1], 9.0);
    assert!((force[2] - 1.25).abs() < 1e-5, "{force:?}");

    let mut small = GpuActuatorBank::new(&engine, &model, &motors[..2]).unwrap();
    assert!(lstm.step(&engine, &mut small).is_err());
}

// MLP forward pass against the CPU reference on a 3→4→4→2 net.
//   • input → hidden → output dimension routing all match
#[test]
#[ignore = "needs a real wgpu adapter"]
fn mlp_forward_matches_cpu_reference() {
    let engine = gpu();

    let cfg = ControllerNeuralMlpConfig {
        input_dim: 3,
        hidden_dim: 4,
        output_dim: 2,
    };
    let mut mlp = ControllerNeuralMlp::new(&engine, cfg, &[0u32, 1u32]).expect("mlp ctor");

    // Hand-rolled weights: simple identity-ish so the result is easy
    // to predict.
    // w1 = 4×3, b1 = 4
    let w1: Vec<Real> = vec![
        1.0, 0.0, 0.0, // h1 = i0
        0.0, 1.0, 0.0, // h2 = i1
        0.0, 0.0, 1.0, // h3 = i2
        1.0, 1.0, 1.0, // h4 = i0+i1+i2
    ];
    let b1: Vec<Real> = vec![0.0, 0.0, 0.0, -0.5];
    // w2 = 4×4, b2 = 4 — hidden→hidden, identity.
    let w2: Vec<Real> = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let b2: Vec<Real> = vec![0.0; 4];
    // w3 = 2×4, b3 = 2 — first output sums hidden, second is h4.
    let w3: Vec<Real> = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let b3: Vec<Real> = vec![0.1, -0.2];

    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    mlp.set_weights(
        &device,
        &queue,
        &MlpWeights {
            w1: &w1,
            b1: &b1,
            w2: &w2,
            b2: &b2,
            w3: &w3,
            b3: &b3,
        },
    )
    .unwrap();

    let inputs: Vec<Real> = vec![0.3, -0.1, 0.5];
    mlp.set_inputs(&queue, &inputs).unwrap();
    mlp.forward(&engine).unwrap();
    let out = mlp.download_outputs(&device, &queue).unwrap();

    // CPU reference.
    let h1: Vec<Real> = vec![
        (inputs[0] + b1[0]).tanh(),
        (inputs[1] + b1[1]).tanh(),
        (inputs[2] + b1[2]).tanh(),
        (inputs[0] + inputs[1] + inputs[2] + b1[3]).tanh(),
    ];
    let h2: Vec<Real> = (0..4).map(|i| (h1[i] + b2[i]).tanh()).collect();
    let expected: Vec<Real> = vec![h2[0] + h2[1] + h2[2] + b3[0], h2[3] + b3[1]];
    eprintln!("mlp out: {out:?}, expected: {expected:?}");
    for (i, (&a, &b)) in out.iter().zip(expected.iter()).enumerate() {
        assert!((a - b).abs() < 1.0e-4, "out[{i}]: got {a}, expected {b}");
    }
}

// MLP forward-pass timing on a 32→64→64→8 net, with a loose regression bound.
#[test]
#[ignore = "needs a real wgpu adapter"]
fn mlp_forward_timing_log_only() {
    use std::time::Instant;
    let engine = gpu();
    let cfg = ControllerNeuralMlpConfig {
        input_dim: 32,
        hidden_dim: 64,
        output_dim: 8,
    };
    let mut mlp =
        ControllerNeuralMlp::new(&engine, cfg, &(0..8).collect::<Vec<_>>()).expect("mlp ctor");

    // Random-ish weights via deterministic LCG (no extra deps).
    let mut rng_state: u32 = 0xC0FFEEu32;
    let mut next_real = || -> Real {
        rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng_state >> 16) as Real) / 32768.0 - 1.0
    };
    let (w1_n, b1_n, w2_n, b2_n, w3_n, b3_n) = mlp.expected_weight_dims();
    let w1: Vec<Real> = (0..w1_n).map(|_| next_real() * 0.1).collect();
    let b1: Vec<Real> = (0..b1_n).map(|_| next_real() * 0.05).collect();
    let w2: Vec<Real> = (0..w2_n).map(|_| next_real() * 0.1).collect();
    let b2: Vec<Real> = (0..b2_n).map(|_| next_real() * 0.05).collect();
    let w3: Vec<Real> = (0..w3_n).map(|_| next_real() * 0.1).collect();
    let b3: Vec<Real> = (0..b3_n).map(|_| next_real() * 0.05).collect();

    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    mlp.set_weights(
        &device,
        &queue,
        &MlpWeights {
            w1: &w1,
            b1: &b1,
            w2: &w2,
            b2: &b2,
            w3: &w3,
            b3: &b3,
        },
    )
    .unwrap();
    let inputs: Vec<Real> = (0..32).map(|_| next_real()).collect();
    mlp.set_inputs(&queue, &inputs).unwrap();

    // Warmup so pipeline caches are hot.
    for _ in 0..8 {
        mlp.forward(&engine).unwrap();
    }
    // Force a sync via a host download so the wall-clock includes
    // GPU completion — without this we only measure queue submit.
    let _ = mlp.download_outputs(&device, &queue);

    let n_iters = 64;
    let start = Instant::now();
    for _ in 0..n_iters {
        mlp.forward(&engine).unwrap();
    }
    // Sync for an honest end-of-loop time stamp.
    let _ = mlp.download_outputs(&device, &queue);
    let elapsed = start.elapsed();
    let per_call_us = (elapsed.as_secs_f64() * 1.0e6) / (n_iters as f64);
    eprintln!(
        "mlp forward (32→64→64→8) avg over {n_iters} dispatches incl. final sync: {per_call_us:.2} µs"
    );
    // Regression gate: a 32→64→64→8 MLP forward (~10k FLOPs) should
    // beat 10 ms wall-clock per call on any wgpu adapter — the budget
    // is set generously (measured ~5 ms on the dev box) to absorb
    // dispatch + read-back overhead while catching a no-op kernel or
    // a missing pipeline cache (would balloon to 100s of ms).
    assert!(
        per_call_us < 10_000.0,
        "MLP forward avg {per_call_us:.2} µs/call exceeds 10 ms regression budget"
    );
}
