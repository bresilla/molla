//! Soft contact on the CPU seen from frames moving at 0, 3 and 30 m/s: free patches of silk that
//! fly or fall together, and patches that hit each other, move relative to the frame as they do
//! at rest, layers 5 mm apart fall as fast as free ones, and the falling half of a pile leaves
//! its resting half alone.

#[path = "common/dat_flight.rs"]
#[allow(dead_code)]
mod flight;

use flight::STEP;
use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{ClothMaterial, Model, ModelBuilder};
use molla_solvers::VbdSolver;

const STEPS: usize = 24;

/// Farthest a particle of `model`, launched at `launch` plus the frame's velocity, gets from
/// where it is in the frame at rest, over frames of 3 and 30 m/s in two directions.
fn frame_error(model: &Model, launch: impl Fn(usize) -> Vec3, iterations: usize) -> Real {
    let run = |frame: Vec3| flight::fly(model, |i, _| launch(i) + frame, iterations, STEPS, |_| {});
    let still = run(Vec3::ZERO);
    let mut worst: Real = 0.0;
    for dir in [Vec3::Y, Vec3::new(0.6, -0.8, 0.0)] {
        for speed in [3.0, 30.0] {
            let frame = dir * speed;
            for (step, ((q, _), (at, _))) in run(frame).iter().zip(&still).enumerate() {
                let moved = frame * (step as Real * STEP);
                let off = q.iter().zip(at).map(|(a, b)| (*a - *b - moved).length());
                worst = off.fold(worst, Real::max);
            }
        }
    }
    worst
}

#[test]
fn layers_flying_together_move_as_at_rest() {
    let off = frame_error(&flight::patches_apart(0.005, 1.0), |_| Vec3::ZERO, 8);
    eprintln!("layers 5 mm apart: {off:.2e} m from the frame at rest");
    assert!(off <= 1.0e-10, "off by {off} m");
}

/// Patches 9 mm apart: after the impact they are within 1 % of that gap of where they are in the
/// frame at rest.
#[test]
fn patches_hit_each_other_as_at_rest() {
    for (ratio, speed) in [(1.0, 0.5), (1.0, 3.0), (1.0, 30.0), (10.0, 30.0)] {
        for iterations in [8, 32] {
            let model = flight::patches_apart(flight::LAST_GAP, ratio);
            let launch = |i: usize| Vec3::new(0.0, if i < 4 { 0.0 } else { -speed }, 0.0);
            let off = frame_error(&model, launch, iterations);
            eprintln!(
                "mass ratio {ratio}, closing at {speed} m/s, {iterations} iterations: {off:.2e} m \
                 from the frame at rest"
            );
            assert!(
                off <= 0.01 * flight::LAST_GAP,
                "mass ratio {ratio}, {speed} m/s, {iterations} iterations: off by {off} m"
            );
        }
    }
}

#[test]
fn layers_fall_together_as_fast_as_free_ones() {
    let mut model = flight::patches_apart(0.005, 1.0);
    let gravity = -9.81;
    for g in model.gravity.host_mut().unwrap() {
        *g = Vec3::new(0.0, gravity, 0.0);
    }
    let mass = flight::masses(&model);
    let total: Real = mass.iter().sum();
    let mut spread = Vec::new();
    for speed in [0.0, 1.0, 3.0, 10.0] {
        let frames = flight::fly(&model, |_, _| Vec3::new(0.0, -speed, 0.0), 8, 48, |_| {});
        let (_, v) = &frames[48];
        let free = gravity * 48.0 * STEP - speed;
        let mean = |r: std::ops::Range<usize>| flight::momentum(&mass, v, r).y / (0.5 * total);
        let (lower, upper) = (mean(0..4), mean(4..8));
        eprintln!("let go at {speed} m/s: {lower:.4} and {upper:.4} m/s, free fall {free:.4} m/s");
        assert!(
            (0.5 * (lower + upper) - free).abs() <= 0.01,
            "let go at {speed} m/s, the layers fall at {lower} and {upper} m/s, not {free}"
        );
        spread.push(upper - lower);
    }
    for s in &spread {
        assert!(
            (s - spread[0]).abs() <= 1.0e-9,
            "the layers part at speeds that depend on how fast they fall: {spread:?}"
        );
    }
}

/// Four free soft sheets of 21 by 3 nodes, 1 m long, `apart` above each other, the lowest pinned
/// along its half at the origin when `pin` is set.
fn long_sheets(apart: Real, pin: bool) -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    add_long_sheets(&mut b, 0.0, apart, pin);
    b.build().unwrap()
}

/// Adds the sheets of [`long_sheets`] with their end at `x`.
fn add_long_sheets(b: &mut ModelBuilder, x: Real, apart: Real, pin: bool) {
    for k in 0..4 {
        let material = ClothMaterial::neo_hookean(1.0e3, 0.0, 1.64e-4, 0.05825).unwrap();
        let (corner, across) = (Vec3::new(x, apart * k as Real, 0.0), Vec3::Z * 0.1);
        let g = b
            .add_cloth_sheet(corner, Vec3::X, across, 21, 3, material, 0.004, WorldId(0))
            .unwrap();
        for i in 0..if pin && k == 0 { 30 } else { 0 } {
            b.pin_particle(g.particle(i % 10, i / 10));
        }
    }
}

/// Layers 5 mm apart, inside the contact margin, push each other apart. Half of a second pile
/// 5 m away falls at 10 m/s. Free, it does not move the first one: the two fly along with
/// steps of their own. Partly pinned, it needs many detections a step, and each of them takes
/// the first pile's contacts back to their stiffness at the start of the step and moves it:
/// 2.88 mm measured, a quarter more allowed.
#[test]
fn busy_pile_far_away_moves_a_lying_one_by_millimetres_at_most() {
    let run = |busy: Option<bool>| {
        let mut b = ModelBuilder::new();
        b.set_world_gravity(WorldId(0), Vec3::ZERO);
        add_long_sheets(&mut b, 0.0, 0.005, false);
        if let Some(pin) = busy {
            add_long_sheets(&mut b, 5.0, 0.005, pin);
        }
        let launch = |_: usize, p: Vec3| Vec3::new(0.0, if p.x > 5.5 { -10.0 } else { 0.0 }, 0.0);
        let mut detections = 0;
        let count =
            |s: &mut VbdSolver| detections = s.read_stats().unwrap().detections.max(detections);
        let frames = flight::fly(&b.build().unwrap(), launch, 8, 12, count);
        (frames, detections)
    };
    let (alone, _) = run(None);
    for (pin, most) in [(false, 1.0e-6), (true, 3.6e-3)] {
        let (beside, detections) = run(Some(pin));
        let off = alone
            .iter()
            .zip(&beside)
            .flat_map(|((a, _), (b, _))| a.iter().zip(b));
        let off = off.map(|(a, b)| (*a - *b).length()).fold(0.0, Real::max);
        eprintln!(
            "pile beside a busy one, pinned {pin}: off by {off:.2e} m, detections at most \
             {detections}"
        );
        assert!(
            !pin || detections > 4,
            "the pinned pile needs only {detections} detections"
        );
        assert!(off <= most, "pinned {pin}: the pile moves by {off} m");
    }
}

/// Layers 8 mm apart, one half at rest while the other falls: both outer thirds move within
/// 0.2 mm of where they do with the layers too far apart to meet.
#[test]
fn falling_half_of_a_pile_leaves_the_resting_half_alone() {
    for pin in [false, true] {
        for speed in [3.0, 10.0] {
            let launch =
                |_: usize, p: Vec3| Vec3::new(0.0, if p.x > 0.5 { -speed } else { 0.0 }, 0.0);
            let run = |apart: Real| flight::fly(&long_sheets(apart, pin), launch, 8, 12, |_| {});
            let (near, far) = (run(0.008), run(1.0));
            let (mut resting, mut falling): (Real, Real) = (0.0, 0.0);
            for ((a, _), (b, _)) in near.iter().zip(&far) {
                for i in 0..a.len() {
                    let (from, to) = (near[0].0[i], far[0].0[i]);
                    let off = ((a[i] - from) - (b[i] - to)).length();
                    if from.x < 0.34 {
                        resting = resting.max(off);
                    } else if from.x > 0.66 {
                        falling = falling.max(off);
                    }
                }
            }
            eprintln!(
                "half falling at {speed} m/s, pinned {pin}: resting third off by {resting:.2e} m, \
                 falling third by {falling:.2e} m"
            );
            assert!(
                resting <= 2.0e-4 && falling <= 2.0e-4,
                "pinned {pin}, {speed} m/s: resting third off by {resting} m, falling by {falling} m"
            );
        }
    }
}
