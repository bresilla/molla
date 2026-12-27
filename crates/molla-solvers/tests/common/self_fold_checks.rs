//! Checks of one cloth mesh meeting itself, run on either backend.

use molla_math::{GRAVITY, Real, Vec3};

use crate::self_fold::{
    self, CREASE_MARGIN, HALF_ROWS, STRIP_COLUMNS, STRIP_EDGE, SWING_EDGE, Stack,
};

/// The crease's free rows face each other 3 cm apart, inside the 4 cm pair clearance and outside
/// the 2 cm margin, and every other two primitives sharing no particle are at least 7 cm apart,
/// so nothing moves. With 1 ring only incident primitives drop: `p0` faces `c0 q0 q1`, `p1`
/// both q-triangles, mirrored for `q0` and `q1`, 6 vertex-triangle pairs; edge `p0 p1` faces
/// `q0 q1`, `c0 q0`, `c0 q1` and `c1 q1`, `c0 p0` faces `q0 q1`, `c0 p1` faces `q0 q1` and
/// `c1 q1`, `c1 p1` faces `q0 q1` and `c0 q1`, 9 edge-edge pairs. With 2 rings every q-triangle
/// has `c0`, next to `p0` and `p1`, and every q-edge but `q0 q1` touches `c0` or `c1`, next to
/// the ends of every p-edge but `p0 p1`: one pair. With 3 rings `q0` and `q1` lie two edges from
/// `p0` and `p1`: none. The default drops the ring neighbours only when the margin reaches their
/// rest distance, 3 cm here, so under the 2 cm margin it pairs as 1 ring.
pub fn crease_pairs(gpu: bool) {
    for (rings, expected) in [(Some(1), 15), (None, 15), (Some(2), 1), (Some(3), 0)] {
        let model = self_fold::crease(rings);
        let start = model.initial_particle_q.host().unwrap().to_vec();
        let (mut pairs, mut moved) = (usize::MAX, Real::INFINITY);
        self_fold::run(
            model,
            |_| {},
            gpu,
            |s| {
                s.with_iterations(4)
                    .with_contact_stiffness(1.0e5)
                    .with_vt_contact_margin(CREASE_MARGIN)
            },
            1.0 / 60.0,
            1,
            |solver, q, _| {
                pairs = solver.last_soft_pair_count().unwrap();
                moved = q
                    .iter()
                    .zip(&start)
                    .map(|(a, b)| (*a - *b).length())
                    .fold(0.0, Real::max);
            },
        );
        eprintln!("rings {rings:?}: {pairs} pairs, moved {moved:.2e} m");
        assert_eq!(pairs, expected, "crease pairs at {rings:?} rings");
        assert!(moved < 1.0e-6, "crease moved {moved} m at {rings:?} rings");
    }
}

/// The swinging sheet's ring neighbours come within 0.71 edges of each other, inside a margin of
/// one edge, while the closest primitives outside the default 2 rings never come within it, so
/// self-contact adds no force: the sheet swings as with self-contact off, to `tolerance`. With
/// 1 ring the ring neighbours push each other apart and the swing departs from it.
pub fn swing(gpu: bool, tolerance: Real) {
    let run = |self_collision: bool, rings: u32, check: bool| {
        let model = self_fold::swinging_sheet(self_collision, rings);
        let (mut path, mut closest) = (Vec::new(), Real::INFINITY);
        let probe = self_fold::swinging_sheet(self_collision, rings);
        self_fold::run(
            model,
            |_| {},
            gpu,
            |s| {
                s.with_iterations(8)
                    .with_contact_stiffness(1.0e5)
                    .with_vt_contact_margin(SWING_EDGE)
            },
            1.0 / 60.0,
            60,
            |_, q, _| {
                if check {
                    closest = closest.min(self_fold::closest_outside_rings(&probe, q, 2));
                }
                path.push(q.to_vec());
            },
        );
        (path, closest)
    };
    let apart = |a: &[Vec<Vec3>], b: &[Vec<Vec3>]| {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (*p - *q).length()))
            .fold(0.0, Real::max)
    };
    let (free, _) = run(false, 2, false);
    let (rings, closest) = run(true, 2, true);
    let (tight, _) = run(true, 1, false);
    let swept = free[0]
        .iter()
        .zip(free.last().unwrap())
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0, Real::max);
    let (same, pushed) = (apart(&free, &rings), apart(&free, &tight));
    eprintln!(
        "swing: swept {swept:.3} m, closest outside rings {closest:.4} m, \
         2 rings off by {same:.2e} m, 1 ring off by {pushed:.2e} m"
    );
    assert!(swept > 0.1, "sheet barely swung: {swept} m");
    assert!(
        closest > SWING_EDGE,
        "sheet came {closest} m from itself outside its rings"
    );
    assert!(
        same <= tolerance,
        "self-contact moved the swing by {same} m"
    );
    assert!(
        pushed > 1.0e-3,
        "1 ring left the swing within {pushed} m of no self-contact"
    );
}

/// Heights of the upper half's rows at least `from` rows past the hinge.
fn upper_heights(q: &[Vec3], from: u32) -> Vec<Real> {
    let first = HALF_ROWS + 3 + from;
    (first..self_fold::strip_rows())
        .flat_map(|r| (0..STRIP_COLUMNS).map(move |c| q[(r * STRIP_COLUMNS + c) as usize].y))
        .collect()
}

/// Soft-contact margin of the stacked sheets (m).
const STACK_MARGIN: Real = 0.01;

/// Drops the free sheet of [`self_fold::stacked_sheets`] for 3 s; returns its positions, the
/// fastest particle and the total momentum at the end.
fn drop_sheet(
    gpu: bool,
    stack: Stack,
    stiffness: Real,
    iterations: usize,
) -> (Vec<Vec3>, Real, Real) {
    let (model, upper) = self_fold::stacked_sheets(stack);
    let mass: Vec<Real> = model
        .particle_inv_mass
        .host()
        .unwrap()
        .iter()
        .map(|w| if *w > 0.0 { 1.0 / *w } else { 0.0 })
        .collect();
    let (mut end, mut speed, mut momentum) = (Vec::new(), 0.0 as Real, 0.0 as Real);
    self_fold::run(
        model,
        |_| {},
        gpu,
        |s| {
            s.with_iterations(iterations)
                .with_contact_stiffness(stiffness)
                .with_vt_contact_margin(STACK_MARGIN)
        },
        1.0 / 60.0,
        180,
        |_, q, qd| {
            end = q[upper as usize..].to_vec();
            speed = qd.iter().map(|v| v.length()).fold(0.0, Real::max);
            let total: Vec3 = qd.iter().zip(&mass).map(|(v, m)| *v * *m).sum();
            momentum = total.length();
        },
    );
    (end, speed, momentum)
}

/// Largest distance between the particles of `a` and `b`.
fn farthest(a: &[Vec3], b: &[Vec3]) -> Real {
    a.iter()
        .zip(b)
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0, Real::max)
}

/// With 80 iterations at a contact stiffness of 1e5 N/m, where 20 leave the step of the impact
/// unsolved, the dropped sheet of two meshes lands within 1 µm the same whether or not they
/// meet themselves, in contact and within 1 µm straight below where it was let go.
pub fn stacked_solved() {
    let [own, plain] = [Stack::TwoSelfColliding, Stack::TwoMeshes].map(|stack| {
        let (model, upper) = self_fold::stacked_sheets(stack);
        let start = model.initial_particle_q.host().unwrap()[upper as usize..].to_vec();
        let (end, _, _) = drop_sheet(false, stack, 1.0e5, 80);
        let slid = end
            .iter()
            .zip(&start)
            .map(|(a, b)| (*a - *b).reject_from(Vec3::Y).length())
            .fold(0.0, Real::max);
        eprintln!("stacked with 80 iterations, {stack:?}: slid {slid:.2e} m");
        assert!(slid <= 1.0e-6, "{stack:?}: the sheet slid {slid} m");
        assert!(
            end.iter().all(|p| p.y > 0.0 && p.y < STACK_MARGIN),
            "{stack:?}: the sheet does not rest in contact"
        );
        end
    });
    let apart = farthest(&own, &plain);
    eprintln!("stacked with 80 iterations: self-collision moves the landing by {apart:.2e} m");
    assert!(
        apart <= 1.0e-6,
        "self-collision moved the landing by {apart} m"
    );
}

/// A free sheet dropped 13 cm onto a pinned one lands within `tolerance` the same whether both
/// sheets are one self-colliding mesh or two, and within `plain` of there, at contact
/// stiffnesses of 1e3 and 1e5 N/m, when they are two meshes that do not meet themselves. In
/// each case it rests 3 s later, slower than 0.1 mm/s, in contact under the 1 cm margin. A pair's
/// stiffness grows by 1e4 N/m² times its penetration each of the 20 iterations, 0.99 of it
/// carries to the next step, and it stops at the contact stiffness `k`: with one pair under a
/// vertex of weight
/// `w = g * 0.2 kg/m^2 * edge^2` = 4.9 mN, the steady penetration is `sqrt(0.01 w / (20 * 1e4))`
/// = 1.6e-5 m, or `w / k` once the pair reaches `k`, and more pairs share the weight.
pub fn stacked(gpu: bool, tolerance: Real, plain: [Real; 2]) {
    let margin = STACK_MARGIN;
    let weight = GRAVITY * 0.2 * STRIP_EDGE * STRIP_EDGE;
    let ramped = (0.01 * weight / (20.0 * 1.0e4)).sqrt();
    let mut wrong = Vec::new();
    for (stiffness, plain) in [1.0e3, 1.0e5].into_iter().zip(plain) {
        let mut reference = Vec::new();
        let cases = [
            (Stack::TwoSelfColliding, tolerance),
            (Stack::OneMesh, tolerance),
            (Stack::TwoMeshes, plain),
        ];
        for (stack, limit) in cases {
            let (end, speed, momentum) = drop_sheet(gpu, stack, stiffness, 20);
            if stack == Stack::TwoSelfColliding {
                reference.clone_from(&end);
            }
            let apart = farthest(&end, &reference);
            let (low, high) = end
                .iter()
                .fold((Real::INFINITY, Real::NEG_INFINITY), |(lo, hi), p| {
                    (lo.min(p.y), hi.max(p.y))
                });
            eprintln!(
                "stacked at k {stiffness:.0e}, {stack:?}: off two self-colliding meshes by \
                 {apart:.2e} m, rest {low:.7}..{high:.7} m, fastest {speed:.2e} m/s, momentum \
                 {momentum:.2e} kg m/s"
            );
            let sunk = margin - low;
            if apart > limit
                || high >= margin
                || sunk > ramped.max(weight / stiffness)
                || speed >= 1.0e-4
            {
                wrong.push(format!(
                    "{stack:?} at k {stiffness:.0e}: {apart} m from two self-colliding meshes \
                     (limit {limit}), rests up to {high} m, sunk {sunk} m, moving at {speed} m/s"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "stacked sheets off: {wrong:#?}");
}

/// The upper half of the folded strip falls 13 cm onto its pinned lower half: no edge ever
/// crosses a triangle and no upper row 4 or more past the hinge gets below the lower half.
/// Without self-collision, beside a second surface so that soft contact runs, the same upper
/// half falls through the lower half.
pub fn landing(gpu: bool) {
    let fall = |self_collision: bool| {
        let model = self_fold::landing_strip(self_collision, !self_collision);
        let probe = self_fold::landing_strip(self_collision, !self_collision);
        let (mut crossed, mut lowest) = (None, Real::INFINITY);
        self_fold::run(
            model,
            |_| {},
            gpu,
            |s| {
                s.with_iterations(20)
                    .with_contact_stiffness(1.0e3)
                    .with_vt_contact_margin(0.01)
            },
            1.0 / 60.0,
            90,
            |_, q, _| {
                crossed = crossed.or(self_fold::crossing(&probe, q));
                lowest = upper_heights(q, 4).into_iter().fold(lowest, Real::min);
            },
        );
        (crossed, lowest)
    };
    let (crossed, lowest) = fall(true);
    let (through, sunk) = fall(false);
    eprintln!(
        "landing: lowest upper row {lowest:.5} m; without self-collision {sunk:.3} m, \
         crossing {through:?}"
    );
    assert_eq!(crossed, None, "the strip passed through itself");
    assert!(
        lowest > 0.0,
        "upper half got below the lower half: {lowest} m"
    );
    assert!(
        through.is_some(),
        "without self-collision the strip never crossed itself"
    );
    assert!(
        sunk < -0.05,
        "without self-collision the upper half stopped at {sunk} m"
    );
}

/// Largest momentum of the free fold on the CPU over a half's with 10, 20 and 40 iterations:
/// the 6.89, 2.11 and 3.71 % measured, with a quarter on top.
const CPU_DRIFT: [Real; 3] = [0.0862, 0.0264, 0.0464];

/// Halves of the free fold thrown together at 1 m/s each, with no gravity, solved with 10, 20
/// and 40 iterations: no edge crosses a triangle, the halves meet within the margin and no
/// kinetic energy is gained. The largest momentum, zero in the exact solution, shrinks on the
/// GPU as the iterations grow. On the CPU, where the runs take different paths after contact,
/// it is smaller with 40 iterations than with 10 and at most [`CPU_DRIFT`].
pub fn free_fold(gpu: bool) {
    let drift = [10, 20, 40].map(|iterations| fold_freely(gpu, iterations));
    if gpu {
        assert!(
            drift[1] < drift[0] && drift[2] < drift[1],
            "momentum drift {drift:?} does not shrink with 10, 20 and 40 iterations"
        );
        return;
    }
    assert!(
        drift[2] < drift[0],
        "momentum drift {} with 40 iterations, {} with 10",
        drift[2],
        drift[0]
    );
    assert!(
        drift.iter().zip(CPU_DRIFT).all(|(d, most)| *d <= most),
        "momentum drift {drift:?} with 10, 20 and 40 iterations, at most {CPU_DRIFT:?}"
    );
}

/// [`free_fold`] with `iterations` iterations; returns the largest momentum over a half's.
fn fold_freely(gpu: bool, iterations: usize) -> Real {
    let margin: Real = 0.01;
    let model = self_fold::free_fold();
    let probe = self_fold::free_fold();
    let mass: Vec<Real> = model
        .particle_inv_mass
        .host()
        .unwrap()
        .iter()
        .map(|w| if *w > 0.0 { 1.0 / *w } else { 0.0 })
        .collect();
    let rows = self_fold::strip_rows();
    let first = HALF_ROWS + 3;
    let upper: Vec<(usize, usize)> = (first..rows)
        .flat_map(|r| {
            (0..STRIP_COLUMNS).map(move |c| {
                (
                    (r * STRIP_COLUMNS + c) as usize,
                    ((rows - 1 - r) * STRIP_COLUMNS + c) as usize,
                )
            })
        })
        .collect();
    let half_mass: Real = upper.iter().map(|&(i, _)| mass[i]).sum();
    let start: Real = {
        let mut state = probe.state().unwrap();
        self_fold::launch(&mut state, 1.0);
        let qd = state.particle_qd.host().unwrap();
        qd.iter()
            .zip(&mass)
            .map(|(v, m)| 0.5 * m * v.length_squared())
            .sum::<Real>()
    };
    let (mut drift, mut crossed, mut closest, mut energy) =
        (0.0 as Real, None, Real::INFINITY, 0.0 as Real);
    self_fold::run(
        model,
        |state| self_fold::launch(state, 1.0),
        gpu,
        |s| {
            s.with_iterations(iterations)
                .with_contact_stiffness(1.0e3)
                .with_vt_contact_margin(margin)
        },
        1.0 / 120.0,
        60,
        |_, q, qd| {
            let total: Vec3 = qd.iter().zip(&mass).map(|(v, m)| *v * *m).sum();
            drift = drift.max(total.length() / half_mass);
            crossed = crossed.or(self_fold::crossing(&probe, q));
            closest = upper
                .iter()
                .map(|&(i, j)| q[i].y - q[j].y)
                .fold(closest, Real::min);
            let kinetic: Real = qd
                .iter()
                .zip(&mass)
                .map(|(v, m)| 0.5 * m * v.length_squared())
                .sum();
            energy = energy.max(kinetic);
        },
    );
    eprintln!(
        "free fold, {iterations} iterations: closest {closest:.4} m, kinetic energy at most \
         {energy:.4} J of {start:.4} J, momentum drift {:.2}% of a half's",
        100.0 * drift
    );
    assert_eq!(crossed, None, "the halves passed through each other");
    assert!(closest < margin, "halves never met: {closest} m");
    assert!(
        energy <= start,
        "kinetic energy rose to {energy} J from {start} J"
    );
    drift
}

/// A ribbon standing on its end collapses onto the floor and piles up in folds, 2 s at 240
/// steps/s, self-colliding outside `rings` edge rings: no edge ever crosses a triangle that has
/// no vertex within those rings of its ends, and the top row ends below 20 cm. With one ring
/// and a margin of a fifth of an edge, no edge crosses any triangle it does not touch.
pub fn ribbon_pile(gpu: bool, rings: u32) {
    let (model, ripple) = self_fold::ribbon(rings);
    let (probe, _) = self_fold::ribbon(rings);
    let top = (self_fold::RIBBON_ROWS - 1) * self_fold::RIBBON_COLUMNS;
    let (mut crossed, mut step, mut pairs, mut end) = (None, 0usize, 0usize, Vec::new());
    self_fold::run(
        model,
        ripple,
        gpu,
        |s| {
            s.with_iterations(10)
                .with_contact_stiffness(1.0e3)
                .with_vt_contact_margin(0.01)
        },
        1.0 / 240.0,
        480,
        |s, q, _| {
            step += 1;
            crossed =
                crossed.or(self_fold::crossing_outside_rings(&probe, q, rings).map(|c| (step, c)));
            if step == 480 {
                pairs = s.last_soft_pair_count().unwrap();
                end = q.to_vec();
            }
        },
    );
    let highest = end[top as usize..]
        .iter()
        .map(|p| p.y)
        .fold(Real::NEG_INFINITY, Real::max);
    let pile = end[..(top / 2) as usize]
        .iter()
        .map(|p| p.y)
        .fold(Real::NEG_INFINITY, Real::max);
    eprintln!(
        "ribbon, {rings} rings: {pairs} pairs at the end, top row at {highest:.3} m, bottom half \
         piles {pile:.4} m, crossing {crossed:?}"
    );
    assert_eq!(crossed, None, "the ribbon passed through itself");
    assert!(highest < 0.2, "the ribbon still stands {highest} m high");
}
