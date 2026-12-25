//! Stretch of VBD cable segments at the 18 iterations of the cable example: the static strain
//! of a hanging cable, the sag of a cable pinned taut at both ends, the strain of a cable
//! stretched straight between pins, and the peak strain of a cable swinging onto the floor.

use molla_core::{BodyId, WorldId};
use molla_math::{GRAVITY, Real, Transform, Vec3};
use molla_sim::{Contacts, ModelBuilder};
use molla_solvers::{Solver, VbdSolver};

const COUNT: usize = 48;
const LENGTH: Real = 2.6;
const MASS: Real = 0.03;
const STIFFNESS: Real = 5.0e5;
const MAX_STRETCH: Real = 0.01;
const DT: Real = 1.0 / 240.0;
const ITERATIONS: usize = 18;

/// Strain of every segment of a cable hanging from its pinned top after 4 s at `iterations`.
fn hanging_strains(iterations: usize) -> Vec<Real> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(1.0);
    let (first, ..) = b.add_cable_polyline(
        Vec3::new(0.0, LENGTH, 0.0),
        Vec3::ZERO,
        COUNT as u32,
        MASS,
        0.02,
        STIFFNESS,
        MAX_STRETCH,
        WorldId(0),
    );
    b.pin_particle(first);
    let model = b.build().unwrap();
    let rest = LENGTH / (COUNT - 1) as Real;
    let mut solver = VbdSolver::new_cpu().with_iterations(iterations);
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for _ in 0..960 {
        Solver::step(&mut solver, &model, &a, &control, &contacts, DT, &mut s).unwrap();
        std::mem::swap(&mut a, &mut s);
    }
    let q = a.particle_q.host().unwrap();
    assert!(q.iter().all(|p| p.is_finite()), "the hanging cable blew up");
    q.windows(2)
        .map(|w| (w[1] - w[0]).length() / rest - 1.0)
        .collect()
}

/// Segment `i` from the top carries the weight of the `47 - i` particles below it, so it
/// stretches by `(47 - i) m g / (k l)`: 0.050% at the top for `k` = 5e5 N/m and `l` = 5.5 cm.
/// Every segment stays within a tenth of the top strain of that profile.
#[test]
fn hanging_cable_stretches_by_the_weight_below_each_segment() {
    let rest = LENGTH / (COUNT - 1) as Real;
    let expected = |i: usize| (COUNT - 1 - i) as Real * MASS * GRAVITY / (STIFFNESS * rest);
    for iterations in [ITERATIONS, 4 * ITERATIONS] {
        let strains = hanging_strains(iterations);
        let worst = (0..strains.len())
            .map(|i| (strains[i] - expected(i)).abs())
            .fold(0.0, Real::max);
        eprintln!(
            "hanging at {iterations} iterations: top {:.4}% against {:.4}%, middle {:.4}% \
             against {:.4}%, worst error {:.4}%",
            100.0 * strains[0],
            100.0 * expected(0),
            100.0 * strains[23],
            100.0 * expected(23),
            100.0 * worst
        );
        assert!(
            worst < 0.1 * expected(0),
            "a segment at {iterations} iterations is {worst} off the weight it carries"
        );
    }
}

/// A cable of 48 particles pinned at both ends 2.6 m apart, its rest length, sags until its
/// stretch carries its weight. For weight `w` per metre, span `D` and axial stiffness
/// `EA = k l`, the small-sag elastic catenary of Irvine (Cable Structures, 1981) sags by
/// `(3 w D⁴ / (64 EA))^(1/3)`, 7.4 cm here, at a horizontal tension `w D² / (8 sag)`.
#[test]
fn taut_cable_sags_as_an_elastic_catenary() {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(1.0);
    let left = Vec3::new(-0.5 * LENGTH, 2.0, 0.0);
    let (first, count, _) = b.add_cable_polyline(
        left,
        left + Vec3::X * LENGTH,
        COUNT as u32,
        MASS,
        0.02,
        STIFFNESS,
        MAX_STRETCH,
        WorldId(0),
    );
    b.pin_particle(first);
    b.pin_particle(first + count - 1);
    let model = b.build().unwrap();
    let mut solver = VbdSolver::new_cpu().with_iterations(ITERATIONS);
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for _ in 0..960 {
        Solver::step(&mut solver, &model, &a, &control, &contacts, DT, &mut s).unwrap();
        std::mem::swap(&mut a, &mut s);
    }
    let q = a.particle_q.host().unwrap();
    assert!(q.iter().all(|p| p.is_finite()), "the taut cable blew up");
    let rest = LENGTH / (COUNT - 1) as Real;
    let w = MASS * GRAVITY / rest;
    let sag = (3.0 * w * LENGTH.powi(4) / (64.0 * STIFFNESS * rest)).cbrt();
    let lowest = q.iter().map(|p| p.y).fold(Real::INFINITY, Real::min);
    let tension = w * LENGTH * LENGTH / (8.0 * sag);
    let strain = (q[COUNT / 2] - q[COUNT / 2 - 1]).length() / rest - 1.0;
    eprintln!(
        "taut: sag {:.2} mm against {:.2} mm, middle strain {:.4}% against {:.4}%",
        1e3 * (left.y - lowest),
        1e3 * sag,
        100.0 * strain,
        100.0 * tension / (STIFFNESS * rest)
    );
    assert!(
        ((left.y - lowest) / sag - 1.0).abs() < 0.02,
        "the cable sags {} m against {sag} m",
        left.y - lowest
    );
}

/// A cable stretched straight by 0.5% between pins in zero gravity is in equilibrium at that
/// strain in every segment: each particle is pulled equally both ways, and the segments
/// cannot change length together.
#[test]
fn cable_stretched_between_pins_holds_its_strain() {
    const STRAIN: Real = 0.005;
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let (first, count, _) = b.add_cable_polyline(
        Vec3::ZERO,
        Vec3::X * LENGTH,
        COUNT as u32,
        MASS,
        0.02,
        STIFFNESS,
        MAX_STRETCH,
        WorldId(0),
    );
    b.pin_particle(first);
    b.pin_particle(first + count - 1);
    let mut model = b.build().unwrap();
    for p in model.initial_particle_q.host_mut().unwrap() {
        p.x *= 1.0 + STRAIN;
    }
    let mut solver = VbdSolver::new_cpu().with_iterations(ITERATIONS);
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for _ in 0..960 {
        Solver::step(&mut solver, &model, &a, &control, &contacts, DT, &mut s).unwrap();
        std::mem::swap(&mut a, &mut s);
    }
    let rest = LENGTH / (COUNT - 1) as Real;
    let q = a.particle_q.host().unwrap();
    assert!(
        q.iter().all(|p| p.is_finite()),
        "the stretched cable blew up"
    );
    let worst = q
        .windows(2)
        .map(|w| ((w[1] - w[0]).length() / rest - 1.0 - STRAIN).abs())
        .fold(0.0, Real::max);
    eprintln!("stretched: worst strain error {:.3e}", worst);
    assert!(
        worst < 1e-3 * STRAIN,
        "a segment is {worst} off the imposed strain"
    );
}

/// Peak segment strain over every substep, the fastest speed at which a particle meets the
/// floor and the mean segment length, for the cable of the `vbd_cable` example released
/// horizontal from 2.1 m.
fn swing() -> (Real, Real, Real) {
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
    let model = b.build().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(ITERATIONS)
        .with_contact_stiffness(2.0e5);
    let (mut a, mut s) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(64));
    let q = a.particle_q.host().unwrap();
    let rest: Vec<Real> = q.windows(2).map(|w| (w[1] - w[0]).length()).collect();
    let (mut peak, mut strike) = (0.0, 0.0);
    let mut falling = [0.0; COUNT];
    let mut struck = [false; COUNT];
    for _ in 0..720 {
        Solver::step(&mut solver, &model, &a, &control, &contacts, DT, &mut s).unwrap();
        std::mem::swap(&mut a, &mut s);
        let (q, qd) = (a.particle_q.host().unwrap(), a.particle_qd.host().unwrap());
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
    let q = a.particle_q.host().unwrap();
    assert!(
        q.iter().all(|p| p.is_finite()),
        "the swinging cable blew up"
    );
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

/// A cable that whips down onto the floor stretches no further than a string struck sideways
/// as fast as the cable strikes the floor, and the stretch limit never has to hold it.
#[test]
fn swinging_cable_peaks_under_the_struck_string_strain() {
    let (peak, strike, l) = swing();
    let bound = struck_string_strain(strike, l);
    eprintln!(
        "swing: strike {strike:.3} m/s, peak {:.4}% against {:.4}%",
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
