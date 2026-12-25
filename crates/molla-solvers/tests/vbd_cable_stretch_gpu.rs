//! Stretch of cable segments on the GPU VBD backend at the 18 iterations of the cable
//! example: a cable that whips down onto the floor peaks under the strain of a string struck
//! sideways as fast as it strikes, as on the CPU.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sim::{Contacts, ModelBuilder};
use molla_solvers::{Solver, VbdSolver};

const COUNT: usize = 48;
const LENGTH: Real = 2.6;
const MASS: Real = 0.03;
const STIFFNESS: Real = 5.0e5;
const MAX_STRETCH: Real = 0.01;
const DT: Real = 1.0 / 240.0;
const ITERATIONS: usize = 18;

/// Peak segment strain, the fastest speed at which a particle meets the floor and the mean
/// segment length, for the cable of the `vbd_cable` example released horizontal from 2.1 m.
fn swing(engine: &Engine) -> (Real, Real, Real) {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.15);
    let pin = Vec3::new(-0.6, 2.1, 0.0);
    let ids: Vec<u32> = (0..COUNT)
        .map(|i| {
            let t = i as Real / (COUNT - 1) as Real;
            let at = pin + Vec3::new(LENGTH * t, 0.0, -0.4 * t * t);
            b.add_particle(at, MASS, 0.025, WorldId(0))
        })
        .collect();
    let cable = b.add_cable(&ids, STIFFNESS, MAX_STRETCH);
    b.set_cable_bending_stiffness(cable, 1.0e2);
    b.pin_particle(ids[0]);
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let mut model = b.build().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let mut control = model.control();
    let contacts = Contacts::with_capacity(64);
    let q = a.particle_q.host().unwrap();
    let rest: Vec<Real> = q.windows(2).map(|w| (w[1] - w[0]).length()).collect();
    model.upload_to_device(device, queue).unwrap();
    a.upload_to_device(device, queue).unwrap();
    s.upload_to_device(device, queue).unwrap();
    control.upload_to_device(device, queue).unwrap();
    let mut solver = VbdSolver::new_gpu(engine, &model)
        .unwrap()
        .with_iterations(ITERATIONS)
        .with_contact_stiffness(2.0e5);
    let (mut peak, mut strike) = (0.0, 0.0);
    let mut falling = [0.0; COUNT];
    let mut struck = [false; COUNT];
    for _ in 0..720 {
        Solver::step(&mut solver, &model, &a, &control, &contacts, DT, &mut s).unwrap();
        std::mem::swap(&mut a, &mut s);
        a.particle_q.download(device, queue).unwrap();
        a.particle_qd.download(device, queue).unwrap();
        let (q, qd) = (a.particle_q.host().unwrap(), a.particle_qd.host().unwrap());
        assert!(q.iter().all(|p| p.is_finite()), "the cable blew up");
        for (w, r) in q.windows(2).zip(&rest) {
            peak = Real::max(peak, (w[1] - w[0]).length() / r - 1.0);
        }
        for i in 1..COUNT {
            if !struck[i] && q[i].y - 0.025 <= 0.002 {
                struck[i] = true;
                strike = Real::max(strike, falling[i]);
            }
            falling[i] = -qd[i].y;
        }
    }
    (peak, strike, rest.iter().sum::<Real>() / rest.len() as Real)
}

/// Strain of a string struck sideways at `speed`, from Smith, McCrackin and Schiefer (1958):
/// `v² = c² (2 e sqrt(e (1 + e)) - e²)` with the axial wave speed `c = l sqrt(k / m)` of
/// segments of length `l`.
fn struck_string_strain(speed: Real, l: Real) -> Real {
    let c = l * (STIFFNESS / MASS).sqrt();
    let at = |e: Real| c * (2.0 * e * (e * (1.0 + e)).sqrt() - e * e).sqrt();
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if at(mid) < speed { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_swinging_cable_peaks_under_the_struck_string_strain() {
    let engine = Engine::new_gpu().unwrap();
    let (peak, strike, l) = swing(&engine);
    let bound = struck_string_strain(strike, l);
    eprintln!(
        "gpu swing: strike {strike:.3} m/s, peak {:.4}% against {:.4}%",
        100.0 * peak,
        100.0 * bound
    );
    assert!(strike > 1.0, "the cable strikes the floor at {strike} m/s");
    assert!(
        peak <= bound,
        "peak strain {peak} past the struck string's {bound}"
    );
    assert!(
        peak < MAX_STRETCH,
        "peak strain {peak} reaches the stretch limit"
    );
}
