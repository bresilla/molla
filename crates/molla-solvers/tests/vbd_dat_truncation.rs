//! Soft-contact truncation on the CPU with each pair's division plane placed by how far either
//! side closes in the common motion of their particles, and a new detection after every cut:
//! free silk sheets keep their flight to round-off without a cut, a sheet spinning in its plane
//! keeps its spin as without self-contact, and patches flying at a pinned sheet or at each other
//! keep their momentum until they reach the contact margin, inside which a cut stands. A patch
//! pushed onto a pinned sheet with next to no contact stiffness stays 1 µm off its planes.

#[path = "common/dat_flight.rs"]
#[allow(dead_code)]
mod flight;

use flight::{FREE_STEPS, LAST_GAP, MARGIN, STEP};
use molla_math::{Real, Vec3};
use molla_solvers::{MAX_DETECTIONS, VbdSolver, VbdStats};

/// Share of a gap a particle closing on a still primitive covers per detection: the floor of
/// 0.05 leaves it 0.95 of the gap, and it may cover 0.85 of that.
const COVER: Real = 0.85 * 0.95;
/// Velocity and momentum change, over the launch value, that counts as round-off.
const ROUND_OFF: Real = 1.0e-10;
/// Free steps of each sheet flight.
const SHEET_STEPS: usize = 4;

fn read(solver: &mut VbdSolver) -> VbdStats {
    solver.read_stats().unwrap()
}

/// Detections a body closing `closing` per step on what it flies at needs in the step that ends
/// [`LAST_GAP`] short of it, covering `cover` of the gap per detection.
fn last_free_detections(closing: Real, cover: Real) -> u32 {
    let gap = closing + LAST_GAP;
    let mut left = gap;
    let mut count = 0;
    while gap - left < closing {
        left *= 1.0 - cover;
        count += 1;
    }
    count
}

#[test]
fn free_sheets_keep_their_flight_without_a_cut() {
    let speeds = [2.0, 4.0, 6.0, 20.0];
    let directions = [
        ("flat on", Vec3::Y),
        ("thread", Vec3::X),
        ("diagonal", Vec3::new(1.0, 0.0, 1.0).normalize()),
        ("across", Vec3::new(1.0, 0.0, -1.0).normalize()),
    ];
    let mut wrong = Vec::new();
    for nodes in [13, 25] {
        for speed in speeds {
            for (name, dir) in directions {
                let mut stats = Vec::new();
                let (velocity, momentum) =
                    flight::free_sheet(nodes, dir, speed, SHEET_STEPS, |s| stats.push(read(s)));
                let counts: Vec<u32> = stats.iter().map(|s| s.detections).collect();
                let plane: u32 = stats.iter().map(|s| s.plane_cuts).sum();
                let bound: u32 = stats.iter().map(|s| s.bound_cuts).sum();
                let short: u32 = stats.iter().map(|s| s.short_particles).sum();
                let caps: u32 = stats.iter().map(|s| s.detection_caps).sum();
                eprintln!(
                    "{nodes} nodes, {speed:4.1} m/s {name:8}: detections {counts:?}, plane cuts {plane}, bound cuts {bound}, short {short}, caps \
                     {caps}, velocity change {velocity:.1e}, momentum change {momentum:.1e}"
                );
                if counts.iter().any(|&c| c != 1)
                    || plane > 0
                    || bound > 0
                    || short > 0
                    || caps > 0
                    || velocity > ROUND_OFF
                    || momentum > ROUND_OFF
                {
                    wrong.push(format!("{nodes} nodes {speed} m/s {name}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "free sheets off: {wrong:?}");
}

#[test]
fn spinning_sheet_keeps_its_spin_as_without_self_contact() {
    for rim in [2.0, 4.0] {
        let off = flight::spin(rim, false, |_| {});
        let mut stats = Vec::new();
        let on = flight::spin(rim, true, |s| stats.push(read(s)));
        let mut spread = [0u32; MAX_DETECTIONS as usize + 1];
        for s in &stats {
            spread[s.detections as usize] += 1;
        }
        let short: u32 = stats.iter().map(|s| s.short_particles).sum();
        let caps: u32 = stats.iter().map(|s| s.detection_caps).sum();
        eprintln!(
            "spin {rim} m/s: kept {:.2} % without self-contact, {:.2} % with, steps by \
             detections {spread:?}, short {short}, caps {caps}",
            1e2 * off,
            1e2 * on
        );
        assert!(
            (on - off).abs() <= 0.01,
            "self-contact changed the spin kept from {off} to {on}"
        );
        assert_eq!(
            (short, caps),
            (0, 0),
            "spin {rim} m/s lost motion at the cap"
        );
    }
}

#[test]
fn patch_keeps_its_momentum_until_it_reaches_a_pinned_sheet() {
    for (speed, expected) in [(30.0, 2), (60.0, 3), (90.0, 3)] {
        assert_eq!(last_free_detections(speed * STEP, COVER), expected);
        for iterations in [8, 32] {
            let height = FREE_STEPS as Real * speed * STEP + LAST_GAP;
            let model = flight::patch_over_pinned_sheet(height);
            let mass = flight::masses(&model);
            let launch = Vec3::new(0.0, -speed, 0.0);
            let mut stats = Vec::new();
            let frames = flight::fly(
                &model,
                |i, _| if i >= 81 { launch } else { Vec3::ZERO },
                iterations,
                FREE_STEPS + 3,
                |s| stats.push(read(s)),
            );
            let counts: Vec<u32> = stats.iter().map(|s| s.detections).collect();
            let lowest = |q: &[Vec3]| q[81..].iter().map(|p| p.y).fold(Real::INFINITY, Real::min);
            let first = flight::momentum(&mass, &frames[0].1, 81..85);
            eprintln!(
                "patch at {speed} m/s, {iterations} iterations: detections {counts:?}, heights \
                 {:?} mm, contact step short {} lost up to {:.3}",
                frames
                    .iter()
                    .map(|(q, _)| 1e3 * lowest(q))
                    .collect::<Vec<_>>(),
                stats[FREE_STEPS].short_particles,
                stats[FREE_STEPS].max_lost
            );
            for (step, pair) in frames
                .windows(2)
                .enumerate()
                .filter(|(step, _)| counts[*step] == 1)
            {
                let met = flight::swept_crossing(&model, 81, &pair[0].0, &pair[1].0);
                assert_eq!(met, None, "patch passed through in step {}", step + 1);
            }
            for step in 1..=FREE_STEPS {
                let (q, v) = &frames[step];
                assert!(lowest(q) > MARGIN, "step {step} ended in the margin");
                let change = (flight::momentum(&mass, v, 81..85) - first).length();
                let worst = v[81..85]
                    .iter()
                    .map(|v| (*v - launch).length())
                    .fold(0.0, Real::max);
                assert!(
                    change <= ROUND_OFF * first.length() && worst <= ROUND_OFF * speed,
                    "{speed} m/s step {step}: momentum off by {change}, a node by {worst} m/s"
                );
                let want = if step < FREE_STEPS { 1 } else { expected };
                assert_eq!(counts[step - 1], want, "{speed} m/s step {step}");
                assert_eq!(stats[step - 1].short_particles, 0);
            }
            // From 9 mm the first detection leaves the patch 1.7 mm off the sheet, inside the
            // margin, where the second detection's cut stands.
            let contact = stats[FREE_STEPS];
            assert_eq!(contact.detections, 2);
            assert_eq!(contact.detection_caps, 0);
            assert!(contact.contact_cuts > 0);
            for (step, (q, _)) in frames.iter().enumerate() {
                assert!(
                    !flight::crossed(&model, q),
                    "patch crossed the sheet at step {step}"
                );
            }
        }
    }
}

/// Both patches keep their momentum to round-off up to the contact margin, in one detection a
/// step and in the last free step with at most one more than an even split of the gap takes:
/// three of the four particles that share a step in a vertex-triangle pair are on one side, so a
/// detection may cover less.
#[test]
fn patches_flying_at_each_other_keep_their_momentum_until_they_meet() {
    // Equal patches at 30 m/s each, and a patch 10 times heavier at a tenth of the speed.
    let cases = [(1.0, 30.0, 30.0), (10.0, 30.0, 3.0)];
    for ((ratio, upper, lower), iterations) in cases.into_iter().flat_map(|c| [(c, 8), (c, 32)]) {
        let closing = (upper + lower) * STEP;
        let expected = last_free_detections(closing, 0.85);
        assert_eq!(expected, 2);
        let model = flight::patches_apart(FREE_STEPS as Real * closing + LAST_GAP, ratio);
        let mass = flight::masses(&model);
        let launch = |i: usize| Vec3::new(0.0, if i < 4 { lower } else { -upper }, 0.0);
        let mut stats = Vec::new();
        let frames = flight::fly(
            &model,
            |i, _| launch(i),
            iterations,
            FREE_STEPS + 3,
            |s| stats.push(read(s)),
        );
        let counts: Vec<u32> = stats.iter().map(|s| s.detections).collect();
        // Height of the lowest upper node over the highest lower one: the gap while both are
        // level, less than it once they tilt.
        let gap = |q: &[Vec3]| {
            let top = q[..4]
                .iter()
                .map(|p| p.y)
                .fold(Real::NEG_INFINITY, Real::max);
            q[4..].iter().map(|p| p.y).fold(Real::INFINITY, Real::min) - top
        };
        let total = |v: &[Vec3]| flight::momentum(&mass, v, 0..8);
        let scale = flight::momentum(&mass, &frames[0].1, 4..8).length();
        eprintln!(
            "patches, mass ratio {ratio}, {iterations} iterations: detections {counts:?}, \
             lowest upper over highest lower node {:?} mm, total momentum {:?} of the upper patch's",
            frames.iter().map(|(q, _)| 1e3 * gap(q)).collect::<Vec<_>>(),
            frames
                .iter()
                .map(|(_, v)| total(v).y / scale)
                .collect::<Vec<_>>()
        );
        for (step, pair) in frames
            .windows(2)
            .enumerate()
            .filter(|(step, _)| counts[*step] == 1)
        {
            let met = flight::swept_crossing(&model, 4, &pair[0].0, &pair[1].0);
            assert_eq!(met, None, "patches passed through in step {}", step + 1);
        }
        for step in 1..=FREE_STEPS {
            let (q, v) = &frames[step];
            assert!(gap(q) > MARGIN, "step {step} ended in the margin");
            let worst = (0..8)
                .map(|i| (v[i] - launch(i)).length())
                .fold(0.0, Real::max);
            assert!(
                worst <= ROUND_OFF * upper,
                "step {step}: a node off by {worst} m/s"
            );
            assert!(total(v).length() <= ROUND_OFF * scale);
            let most = if step < FREE_STEPS { 1 } else { expected + 1 };
            assert!(
                counts[step - 1] <= most,
                "mass ratio {ratio} step {step}: {} detections",
                counts[step - 1]
            );
        }
        for (step, (q, _)) in frames.iter().enumerate() {
            assert!(
                !flight::crossed(&model, q),
                "patches crossed at step {step}"
            );
        }
    }
}

#[test]
fn patch_catching_up_with_another_keeps_its_momentum_until_it_reaches_it() {
    // In the common motion of the two the patches close by 0.0625 m a step each. The gaps at the
    // start of the four free steps are 0.509, 0.384, 0.259 and 0.134 m, and a detection covers
    // 0.85 of half the gap: 0.057 m in the last step, which then takes a second one.
    const EXPECTED: [u32; FREE_STEPS] = [1, 1, 1, 2];
    let (rear, front) = (60.0, 30.0);
    let model = flight::patches_apart(FREE_STEPS as Real * (rear - front) * STEP + LAST_GAP, 1.0);
    let mass = flight::masses(&model);
    let launch = |i: usize| Vec3::new(0.0, if i < 4 { -front } else { -rear }, 0.0);
    for iterations in [8, 32] {
        let mut stats = Vec::new();
        let frames = flight::fly(
            &model,
            |i, _| launch(i),
            iterations,
            FREE_STEPS + 3,
            |s| stats.push(read(s)),
        );
        let counts: Vec<u32> = stats.iter().map(|s| s.detections).collect();
        let first = flight::momentum(&mass, &frames[0].1, 0..8);
        let changes: Vec<Real> = frames
            .iter()
            .map(|(_, v)| (flight::momentum(&mass, v, 0..8) - first).length() / first.length())
            .collect();
        eprintln!(
            "patch catching up, {iterations} iterations: detections {counts:?}, momentum change \
             at most {:.1e}",
            changes.iter().copied().fold(0.0, Real::max)
        );
        for (step, pair) in frames
            .windows(2)
            .enumerate()
            .filter(|(step, _)| counts[*step] == 1)
        {
            let met = flight::swept_crossing(&model, 4, &pair[0].0, &pair[1].0);
            assert_eq!(met, None, "patches passed through in step {}", step + 1);
        }
        for (step, (q, _)) in frames.iter().enumerate() {
            assert!(
                !flight::crossed(&model, q),
                "patches crossed at step {step}"
            );
        }
        assert_eq!(counts[..FREE_STEPS], EXPECTED);
        for (step, (_, v)) in frames.iter().enumerate().take(FREE_STEPS + 1) {
            let worst = (0..8)
                .map(|i| (v[i] - launch(i)).length())
                .fold(0.0, Real::max);
            assert!(
                worst <= ROUND_OFF * rear && changes[step] <= ROUND_OFF,
                "step {step}: a node off by {worst} m/s"
            );
        }
        let contact = stats[FREE_STEPS];
        assert!(contact.contact_cuts > 0 && contact.detection_caps == 0);
    }
}

#[test]
fn patch_pushed_onto_a_pinned_sheet_stays_a_micrometre_off_its_planes() {
    use molla_solvers::Solver;
    let model = flight::patch_over_pinned_sheet(LAST_GAP);
    let (mut s, mut t) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), molla_sim::Contacts::with_capacity(1));
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(8)
        .with_contact_stiffness(1.0e-6)
        .with_vt_contact_margin(MARGIN);
    let mut lowest = Real::INFINITY;
    for step in 0..60 {
        for v in &mut s.particle_qd.host_mut().unwrap()[81..] {
            *v = Vec3::new(0.0, -1.0, 0.0);
        }
        Solver::step(&mut solver, &model, &s, &control, &contacts, STEP, &mut t).unwrap();
        std::mem::swap(&mut s, &mut t);
        let q = s.particle_q.host().unwrap();
        lowest = q[81..].iter().map(|p| p.y).fold(lowest, Real::min);
        assert!(
            !flight::crossed(&model, q),
            "patch crossed the sheet at step {step}"
        );
    }
    eprintln!("patch pushed at 1 m/s for 60 steps: lowest node {lowest:.3e} m");
    assert!(lowest >= 1.0e-6, "the patch came {lowest} m from the sheet");
}
