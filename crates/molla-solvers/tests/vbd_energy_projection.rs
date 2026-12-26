//! Energy projection on the CPU VBD backend: a swinging ribbon keeps the energy implicit Euler
//! damps away, and a free ribbon keeps its fall and its ringing.

use molla_core::WorldId;
use molla_math::{GRAVITY, Real, Vec3};
use molla_sim::{Contacts, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

const DT: Real = 1.0 / 60.0;
const MASS: Real = 0.01;
const MAX_SPRING_STIFFNESS: Real = 1.0e10;

/// A 0.5 m by 0.1 m ribbon of 10 by 2 nodes on springs of `compliance`, held level, pinned along
/// its first column when `pinned`.
fn ribbon(pinned: bool, compliance: Real) -> Model {
    let mut b = ModelBuilder::new();
    let (first, _, _) = b.add_cloth_grid(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::X * 0.5,
        Vec3::Z * 0.1,
        10,
        2,
        MASS,
        0.002,
        compliance,
        1.5,
        WorldId(0),
    );
    if pinned {
        b.pin_particle(first);
        b.pin_particle(first + 10);
    }
    b.build().unwrap()
}

/// Kinetic, gravity and spring energy, the springs at the solver's stiffness, with the kinetic
/// energy taken relative to `frame`.
fn energy(model: &Model, state: &State, frame: Vec3, gravity: bool) -> Real {
    let q = state.particle_q.host().unwrap();
    let v = state.particle_qd.host().unwrap();
    let inv_mass = model.particle_inv_mass.host().unwrap();
    let mut e = 0.0;
    for i in 0..q.len() {
        if inv_mass[i] > 0.0 {
            let m = 1.0 / inv_mass[i];
            e += 0.5 * m * (v[i] - frame).length_squared();
            if gravity {
                e += m * GRAVITY * q[i].y;
            }
        }
    }
    let (a, b) = (
        model.spring_a.host().unwrap(),
        model.spring_b.host().unwrap(),
    );
    let rest = model.spring_rest_length.host().unwrap();
    let compliance = model.spring_compliance.host().unwrap();
    for s in 0..a.len() {
        let k = (1.0 / compliance[s]).min(MAX_SPRING_STIFFNESS);
        let stretch = (q[a[s] as usize] - q[b[s] as usize]).length() - rest[s];
        e += 0.5 * k * stretch * stretch;
    }
    e
}

/// Steps `model` from `state` for `seconds` at `substeps`, calling `each` after every step with
/// the substeps the projection rescaled to its target and those it clamped.
fn run(
    model: &Model,
    mut state: State,
    projection: bool,
    seconds: Real,
    substeps: usize,
    mut each: impl FnMut(&State, u32, u32),
) {
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(20)
        .with_substeps(substeps)
        .with_energy_projection(projection);
    let mut next = model.state().unwrap();
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for _ in 0..(seconds / DT).round() as usize {
        Solver::step(
            &mut solver,
            model,
            &state,
            &control,
            &contacts,
            DT,
            &mut next,
        )
        .unwrap();
        std::mem::swap(&mut state, &mut next);
        let stats = solver.read_stats().unwrap();
        each(&state, stats.projected, stats.clamped);
    }
}

/// Released level from a pin, the ribbon swings for 3 s at four substeps a frame. Implicit Euler
/// damps away more than half of the drop the ribbon swings through; projected, the total energy
/// stays within 5% of that drop of its start, with every substep but the first rescaled.
#[test]
fn a_projected_pendulum_keeps_its_energy() {
    let model = ribbon(true, 1.0e-3);
    let start = model.state().unwrap();
    let initial = energy(&model, &start, Vec3::ZERO, true);
    let drop = 0.25 * 20.0 * MASS * GRAVITY;
    let mut worst = [0.0 as Real; 2];
    for (k, projection) in [false, true].into_iter().enumerate() {
        let (mut projected, mut clamped, mut steps) = (0, 0, 0);
        run(
            &model,
            start_of(&model),
            projection,
            3.0,
            4,
            |state, p, c| {
                (projected, clamped, steps) = (projected + p, clamped + c, steps + 4);
                let now = energy(&model, state, Vec3::ZERO, true);
                worst[k] = worst[k].max((now - initial).abs() / drop);
            },
        );
        eprintln!(
            "projection {projection}: worst energy change {:.4} of the drop, {projected} of {steps} substeps projected, {clamped} clamped",
            worst[k]
        );
        let expected = if projection { (steps - 1, 0) } else { (0, 0) };
        assert_eq!((projected, clamped), expected);
    }
    assert!(
        worst[0] > 0.5,
        "implicit Euler kept its energy: {}",
        worst[0]
    );
    assert!(
        worst[1] < 0.05,
        "the projected ribbon drifts {} of the drop",
        worst[1]
    );
}

/// The rest state of `model`.
fn start_of(model: &Model) -> State {
    model.state().unwrap()
}

/// Mean velocity of the particles, which weigh the same.
fn mean_velocity(state: &State) -> Vec3 {
    let v = state.particle_qd.host().unwrap();
    v.iter().copied().sum::<Vec3>() / v.len() as Real
}

/// A free ribbon on soft springs, stretched 5% along its length, falls 2 s at one substep a
/// frame while it rings. Projected about its mean velocity, its centre of mass falls as `g t`
/// within 0.1% of that speed, and its ringing, the kinetic energy about the mean plus the spring
/// energy, ends within 10% of its start, where implicit Euler damps away more than half of it.
/// The ringing passes through rest twice a period, so some projections clamp and carry.
#[test]
fn a_projected_free_ribbon_keeps_its_fall_and_its_ringing() {
    let model = ribbon(false, 0.1);
    let stretched = || {
        let mut start = start_of(&model);
        for p in start.particle_q.host_mut().unwrap() {
            p.x *= 1.05;
        }
        start
    };
    let initial = energy(&model, &stretched(), Vec3::ZERO, false);
    let mut ringing = [0.0; 2];
    for (k, projection) in [false, true].into_iter().enumerate() {
        let (mut time, mut worst): (Real, Real) = (0.0, 0.0);
        let (mut projected, mut clamped, mut steps) = (0, 0, 0);
        run(&model, stretched(), projection, 2.0, 1, |state, p, c| {
            (projected, clamped, steps) = (projected + p, clamped + c, steps + 1);
            time += DT;
            let mean = mean_velocity(state);
            worst = worst.max((mean.y + GRAVITY * time).abs() / (GRAVITY * time));
            ringing[k] = energy(&model, state, mean, false) / initial;
        });
        eprintln!(
            "projection {projection}: ringing ends at {:.4} of its start, centre of mass speed off g t by {worst:.2e}, {projected} projected, {clamped} clamped of {steps}",
            ringing[k]
        );
        assert!(worst < 1.0e-3, "the centre of mass falls {worst} off g t");
        if projection {
            assert_eq!(projected + clamped, steps - 1);
            assert!(clamped * 4 < steps, "{clamped} of {steps} substeps clamped");
        }
    }
    assert!(
        ringing[0] < 0.5,
        "implicit Euler kept {} of the ringing",
        ringing[0]
    );
    assert!(
        (ringing[1] - 1.0).abs() < 0.1,
        "the projection kept {} of the ringing",
        ringing[1]
    );
}
