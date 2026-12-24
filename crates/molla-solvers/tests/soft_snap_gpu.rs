//! GPU soft travel bound and edge-edge pairs: cloth snapped at about 100 m/s toward cloth it is
//! not paired with at the step start stops at it, as on the CPU.

#![cfg(feature = "gpu")]

use molla_math::Real;

#[path = "common/soft_snap.rs"]
#[allow(dead_code)]
mod soft_snap;

/// At 1 and 8 iterations and dt 1/60 no patch vertex passes the sheet, and the patch ends at
/// rest in contact, within a margin under it.
#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_spring_snapped_patch_stops_under_an_unpaired_sheet() {
    for iterations in [1, 8] {
        let (model, patch, count) = soft_snap::patch_under_sheet(500.0);
        let (mut highest, mut fastest, mut rest) =
            (Real::NEG_INFINITY, 0.0 as Real, Real::NEG_INFINITY);
        soft_snap::run(model, true, iterations, 1.0 / 60.0, 60, |q, qd| {
            rest = Real::NEG_INFINITY;
            for i in patch..patch + count {
                rest = rest.max(q[i as usize].y);
                fastest = fastest.max(qd[i as usize].length());
            }
            highest = highest.max(rest);
        });
        eprintln!(
            "iterations {iterations}: GPU highest {highest:.4} m, rest {rest:.4} m, fastest {fastest:.1} m/s"
        );
        assert!(
            highest < 0.0,
            "GPU patch passed the sheet to y = {highest} at {iterations} iterations"
        );
        assert!(
            rest > -0.01,
            "GPU patch rests at y = {rest}, out of contact, at {iterations} iterations"
        );
    }
}

/// Pressed into the sheet with 1.6e6 N in all, at 1 and 8 iterations, no patch vertex comes
/// within one f32 step at the scene's 2 m extent of it, and the patch ends in contact, within a
/// margin under it.
#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_patch_pressed_with_1_6_meganewton_stays_under_the_sheet() {
    for iterations in [1, 8] {
        let (model, patch, count) = soft_snap::patch_under_sheet(soft_snap::pressing(1.6e6));
        let (mut highest, mut rest) = (Real::NEG_INFINITY, Real::NEG_INFINITY);
        soft_snap::run(model, true, iterations, 1.0 / 60.0, 120, |q, _| {
            rest = (patch..patch + count)
                .map(|i| q[i as usize].y)
                .fold(Real::NEG_INFINITY, Real::max);
            highest = highest.max(rest);
        });
        eprintln!("iterations {iterations}: GPU highest {highest:.3e} m, rest {rest:.3e} m");
        assert!(
            highest < -2.0 * Real::from(f32::EPSILON),
            "GPU pressed patch reached y = {highest} at {iterations} iterations"
        );
        assert!(
            rest > -0.01,
            "GPU pressed patch rests at y = {rest}, out of contact, at {iterations} iterations"
        );
    }
}

/// At 8 and 32 iterations and dt 1/60 and 1/240 each long edge of the free strip stays below
/// each long edge of the pinned strip where they cross.
#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_snapped_strip_stops_at_a_crosswise_strip() {
    for dt in [1.0 / 60.0, 1.0 / 240.0] {
        for iterations in [8, 32] {
            let (model, free) = soft_snap::crosswise_strips();
            let mut highest = Real::NEG_INFINITY;
            soft_snap::run(model, true, iterations, dt, (1.0 / dt) as usize, |q, _| {
                highest = highest.max(soft_snap::crossing_height(q, free));
            });
            eprintln!("dt {dt:.5}, {iterations} iterations: GPU highest crossing {highest:.6} m");
            assert!(
                highest < 0.0,
                "GPU strip passed to y = {highest} at dt {dt}, {iterations} iterations"
            );
        }
    }
}
