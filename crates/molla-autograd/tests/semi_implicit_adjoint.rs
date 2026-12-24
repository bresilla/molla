//! Adjoint of the semi-implicit rigid step against Warp's tape of Newton's
//! `integrate_rigid_body`, against finite differences of the real
//! `SemiImplicitSolver`, and against its plain trajectories.

use molla_autograd::differentiable::{
    ControlField, Differentiable, ModelField, StateField, StateGrad, StepGrads, rollout,
};
use molla_autograd::gradcheck::{GradCheckConfig, Input, check_rollout, fd_jacobian};
use molla_autograd::semi_implicit::{self, SemiImplicitRecord};
use molla_core::{Result, WorldId};
use molla_math::{Mat3, Quat, Real, SpatialInertia, SpatialVector, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::{SemiImplicitSolver, Solver};

/// The real solver, stepped through its own `Solver::step`.
struct Semi(SemiImplicitSolver);

impl Differentiable for Semi {
    type Record = SemiImplicitRecord;

    fn forward(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<SemiImplicitRecord> {
        let record = semi_implicit::record(model, state_in, control, dt)?;
        self.0
            .step(model, state_in, control, contacts, dt, state_out)?;
        Ok(record)
    }

    fn vjp(
        &mut self,
        model: &Model,
        record: &SemiImplicitRecord,
        adjoint: &StateGrad,
    ) -> Result<StepGrads> {
        semi_implicit::vjp(model, record, adjoint)
    }
}

fn axis_angle(axis: [Real; 3], angle: Real) -> Quat {
    Quat::from_axis_angle(Vec3::from_array(axis).normalize(), angle)
}

/// Two tumbling bodies with off-diagonal inertia and offset COMs.
fn tumbling_bodies() -> (Model, State, Control) {
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.05);
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -9.81, 0.0));
    let specs = [
        (
            [0.3, 1.2, -0.4],
            axis_angle([1.0, 2.0, 3.0], 0.7),
            2.0,
            Vec3::new(0.05, -0.1, 0.2),
            Mat3::from_cols_array(&[0.30, 0.02, -0.01, 0.02, 0.45, 0.03, -0.01, 0.03, 0.25]),
        ),
        (
            [-1.0, 0.5, 2.0],
            axis_angle([-1.0, 0.5, 0.2], 2.1),
            0.7,
            Vec3::new(-0.2, 0.0, 0.1),
            Mat3::from_cols_array(&[0.12, 0.0, 0.01, 0.0, 0.08, 0.0, 0.01, 0.0, 0.10]),
        ),
    ];
    for (p, r, mass, com, inertia) in specs {
        b.add_body(
            BodyParams::new()
                .with_spatial_inertia(SpatialInertia { mass, com, inertia })
                .with_pose(Transform::new(Vec3::from_array(p), r)),
        );
    }
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    state.body_qd.host_mut().unwrap().copy_from_slice(&[
        SpatialVector::new(Vec3::new(0.5, -0.2, 0.1), Vec3::new(1.5, -0.7, 2.2)),
        SpatialVector::new(Vec3::new(-0.3, 0.8, 0.0), Vec3::new(-2.0, 0.3, 0.9)),
    ]);
    state.body_f.host_mut().unwrap().copy_from_slice(&[
        SpatialVector::new(Vec3::new(3.0, -1.0, 0.5), Vec3::new(0.2, 0.4, -0.3)),
        SpatialVector::new(Vec3::new(0.0, 4.0, -2.0), Vec3::new(-0.5, 0.1, 0.6)),
    ]);
    let control = model.control();
    (model, state, control)
}

fn final_weights() -> StateGrad {
    StateGrad {
        body_q: vec![
            0.3, -0.7, 1.1, 0.4, -0.9, 0.25, 0.6, -0.2, 0.5, 0.8, -1.3, 0.35, 0.7, -0.45,
        ],
        body_qd: vec![
            0.9, -0.1, 0.4, -0.6, 1.2, 0.3, 0.15, -0.8, 0.55, 1.05, -0.25, 0.65,
        ],
        ..StateGrad::default()
    }
}

fn close(a: &[Real], b: &[Real], tol: Real) -> Real {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(1e-12_f64, |m, v| m.max(v.abs()));
    let worst = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs() / scale));
    assert!(
        worst < tol,
        "max scaled error {worst:e}\n ours {a:?}\n ref  {b:?}"
    );
    worst
}

/// Drops the component along `q`, which glam's and Warp's rotation formulas
/// extend differently off the unit sphere.
fn tangential(grad: &[Real], q: Quat) -> Vec<Real> {
    let g = Quat::from_slice(grad);
    let n = q.normalize();
    (g - n * g.dot(n)).to_array().to_vec()
}

fn transpose3(m: &[Real]) -> Vec<Real> {
    (0..9).map(|k| m[(k % 3) * 3 + k / 3]).collect()
}

/// Warp 1.20.1 `wp.Tape` over a float64 transliteration of Newton 1.9.0's
/// `integrate_rigid_body`, same inputs and loss weights as this test.
#[test]
fn semi_implicit_vjp_matches_warp_tape_of_newton() {
    let (model, state, control) = tumbling_bodies();
    let record = semi_implicit::record(&model, &state, &control, 0.01).unwrap();
    let grads = semi_implicit::vjp(&model, &record, &final_weights()).unwrap();

    let warp_body_q = [
        0.3,
        -0.7,
        1.1,
        -0.12521107983459,
        -1.9171282577536062,
        -1.31395519400348,
        -4.739409211925977,
        -0.2,
        0.5,
        0.8,
        10.259004557800749,
        -5.458601269636907,
        -1.6926067150936042,
        -7.978140800763166,
    ];
    let warp_body_qd = [
        0.903,
        -0.10700000000000001,
        0.41100000000000003,
        -0.5997521925071916,
        1.19336028693382,
        0.3033721101661131,
        0.148,
        -0.795,
        0.558,
        1.0420593456589953,
        -0.2563425891652007,
        0.6521545132386769,
    ];
    let warp_body_f = [
        0.004515,
        -0.0005350000000000001,
        0.0020550000000000004,
        -0.016010953367119128,
        0.026571451207024536,
        0.0030026760046739298,
        0.0021142857142857144,
        -0.011357142857142857,
        0.007971428571428572,
        0.12262023137536181,
        -0.020448039399218534,
        0.08726607517406368,
    ];
    let warp_com = [
        0.0028678919027272376,
        -0.014358843204645033,
        -0.003960542320600169,
        -0.001958935193221656,
        0.004640285745703854,
        0.016740153959867728,
    ];
    let warp_inertia_rows = [
        -0.010917659854511227,
        0.054818360508407056,
        -0.2062402801419306,
        0.0005642003093604826,
        -0.002832890598317909,
        0.010658037657272225,
        0.0007279074318216184,
        -0.0036548759116962442,
        0.013750550452829136,
        0.19222725233768986,
        -0.07935128679786506,
        0.042454035478109435,
        0.19279124688411714,
        -0.0795841033858448,
        0.04257859557139643,
        -0.5100359194084922,
        0.2105425012635461,
        -0.11264314895184502,
    ];
    let warp_inv_inertia_rows = [
        0.00030244413539050617,
        0.00024876831621775507,
        -0.00019888655264175973,
        0.003995334522221555,
        0.003286268522074058,
        -0.0026273225921516763,
        -0.00013429512352847097,
        -0.00011046129796267111,
        8.831215761777105e-05,
        -0.0028527838663498306,
        -7.63604418949531e-05,
        -0.001313541725392828,
        0.008153780570794604,
        0.00021825217635467644,
        0.0037543436520972935,
        0.0026049747394766586,
        6.972733706817565e-05,
        0.00119943997659909,
    ];
    let warp_inv_mass = [0.030215000000000002, -0.042960000000000005];
    let warp_gravity = [0.01051, -0.00902, 0.00969];
    let warp_damping = [0.026717894552689914];

    let rotations: Vec<Quat> = state
        .body_q
        .host()
        .unwrap()
        .iter()
        .map(|t| t.rotation)
        .collect();
    for body in 0..2 {
        let at = body * 7;
        close(
            &grads.state.body_q[at..at + 3],
            &warp_body_q[at..at + 3],
            1e-12,
        );
        close(
            &tangential(&grads.state.body_q[at + 3..at + 7], rotations[body]),
            &tangential(&warp_body_q[at + 3..at + 7], rotations[body]),
            1e-12,
        );
        close(
            &grads.model.body_inertia[body * 9..body * 9 + 9],
            &transpose3(&warp_inertia_rows[body * 9..body * 9 + 9]),
            1e-12,
        );
        close(
            &grads.model.body_inv_inertia[body * 9..body * 9 + 9],
            &transpose3(&warp_inv_inertia_rows[body * 9..body * 9 + 9]),
            1e-12,
        );
    }
    close(&grads.state.body_qd, &warp_body_qd, 1e-12);
    close(&grads.state.body_f, &warp_body_f, 1e-12);
    close(&grads.model.body_com, &warp_com, 1e-12);
    close(&grads.model.body_inv_mass, &warp_inv_mass, 1e-12);
    close(&grads.model.gravity, &warp_gravity, 1e-12);
    close(&grads.model.angular_damping, &warp_damping, 1e-12);
}

#[test]
fn semi_implicit_gradcheck_through_solver_steps() {
    let (mut model, state, control) = tumbling_bodies();
    let mut controls: Vec<Control> = (0..40)
        .map(|t| {
            let mut c = molla_autograd::clone_control(&control).unwrap();
            let phase = t as Real * 0.3;
            c.body_external_f.host_mut().unwrap()[0] = SpatialVector::new(
                Vec3::new(phase.sin(), 0.5, -phase.cos()),
                Vec3::new(0.1, -0.2 * phase.cos(), 0.05),
            );
            c
        })
        .collect();
    let contacts = Contacts::with_capacity(0);
    let mut solver = Semi(SemiImplicitSolver::new_cpu());
    let inputs = [
        Input::State(StateField::BodyQ),
        Input::State(StateField::BodyQd),
        Input::State(StateField::BodyF),
        Input::Control(ControlField::BodyExternalF),
        Input::Model(ModelField::BodyCom),
        Input::Model(ModelField::BodyInertia),
        Input::Model(ModelField::BodyInvInertia),
        Input::Model(ModelField::BodyInvMass),
        Input::Model(ModelField::Gravity),
        Input::Model(ModelField::AngularDamping),
    ];
    let report = check_rollout(
        &mut solver,
        &mut model,
        &state,
        &mut controls,
        &contacts,
        0.01,
        &final_weights(),
        &inputs,
        GradCheckConfig::default(),
    )
    .unwrap();
    println!("semi-implicit gradcheck: {report:?}");
    report.require(1e-6).unwrap();
    assert!(report.checked > 500, "checked only {}", report.checked);
}

#[test]
fn semi_implicit_rollout_matches_plain_steps_bitwise() {
    let (model, state, control) = tumbling_bodies();
    let controls: Vec<Control> = (0..25)
        .map(|_| molla_autograd::clone_control(&control).unwrap())
        .collect();
    let contacts = Contacts::with_capacity(0);
    let run = rollout(
        &mut Semi(SemiImplicitSolver::new_cpu()),
        &model,
        &state,
        &controls,
        &contacts,
        0.01,
    )
    .unwrap();
    let mut plain = SemiImplicitSolver::new_cpu();
    let mut a = state.clone_host().unwrap();
    let mut b = state.clone_host().unwrap();
    for (t, c) in controls.iter().enumerate() {
        plain.step(&model, &a, c, &contacts, 0.01, &mut b).unwrap();
        std::mem::swap(&mut a, &mut b);
        let ours = run.states[t + 1].body_q.host().unwrap();
        let theirs = a.body_q.host().unwrap();
        for (x, y) in ours.iter().zip(theirs) {
            assert_eq!(
                x.position.to_array().map(f64::to_bits),
                y.position.to_array().map(f64::to_bits)
            );
            assert_eq!(
                x.rotation.to_array().map(f64::to_bits),
                y.rotation.to_array().map(f64::to_bits)
            );
        }
    }
}

#[test]
fn semi_implicit_linearize_matches_fd_jacobian() {
    let (model, state, control) = tumbling_bodies();
    let contacts = Contacts::with_capacity(0);
    let mut solver = Semi(SemiImplicitSolver::new_cpu());
    let x = [StateField::BodyQ, StateField::BodyQd];
    let u = [ControlField::BodyExternalF];
    let mut out = state.clone_host().unwrap();
    let record = solver
        .forward(&model, &state, &control, &contacts, 0.01, &mut out)
        .unwrap();
    let lin = solver
        .linearize(&model, &record, &state, &control, &x, &u)
        .unwrap();
    let x0 = molla_autograd::pack_state(&state, &x).unwrap();
    let u0 = molla_autograd::pack_control(&control, &u).unwrap();
    let z0: Vec<Real> = x0.iter().chain(&u0).copied().collect();
    let numeric = fd_jacobian(
        |z| {
            let mut s = state.clone_host().unwrap();
            let mut c = molla_autograd::clone_control(&control).unwrap();
            molla_autograd::unpack_state(&mut s, &x, &z[..x0.len()])?;
            molla_autograd::unpack_control(&mut c, &u, &z[x0.len()..])?;
            let mut next = s.clone_host()?;
            solver.forward(&model, &s, &c, &contacts, 0.01, &mut next)?;
            molla_autograd::pack_state(&next, &x)
        },
        &z0,
        1e-4,
    )
    .unwrap();
    let (nx, nu) = (lin.nx, lin.nu);
    assert_eq!((nx, nu), (26, 12));
    let mut worst: Real = 0.0;
    for i in 0..nx {
        for j in 0..nx {
            worst = worst.max((lin.fx[i * nx + j] - numeric[i * (nx + nu) + j]).abs());
        }
        for j in 0..nu {
            worst = worst.max((lin.fu[i * nu + j] - numeric[i * (nx + nu) + nx + j]).abs());
        }
    }
    assert!(worst < 1e-9, "linearization error {worst:e}");
}

/// The real solver with a VJP that drops the gyroscopic coupling of every body.
struct WrongSemi(SemiImplicitSolver);

impl Differentiable for WrongSemi {
    type Record = SemiImplicitRecord;

    fn forward(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<SemiImplicitRecord> {
        let record = semi_implicit::record(model, state_in, control, dt)?;
        self.0
            .step(model, state_in, control, contacts, dt, state_out)?;
        Ok(record)
    }

    fn vjp(
        &mut self,
        model: &Model,
        record: &SemiImplicitRecord,
        adjoint: &StateGrad,
    ) -> Result<StepGrads> {
        let mut grads = semi_implicit::vjp(model, record, adjoint)?;
        for g in grads.state.body_qd.iter_mut().skip(3).step_by(6) {
            *g *= 1.0 + 1e-4;
        }
        Ok(grads)
    }
}

#[test]
fn gradcheck_rejects_a_slightly_wrong_adjoint() {
    let (mut model, state, control) = tumbling_bodies();
    let mut controls: Vec<Control> = (0..10)
        .map(|_| molla_autograd::clone_control(&control).unwrap())
        .collect();
    let report = check_rollout(
        &mut WrongSemi(SemiImplicitSolver::new_cpu()),
        &mut model,
        &state,
        &mut controls,
        &Contacts::with_capacity(0),
        0.01,
        &final_weights(),
        &[Input::State(StateField::BodyQd)],
        GradCheckConfig::default(),
    )
    .unwrap();
    assert!(report.require(1e-6).is_err(), "{report:?}");
    assert!(report.max_relative_error > 1e-5, "{report:?}");
}
