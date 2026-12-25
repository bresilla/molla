//! Soft cloth snapped at about 100 m/s toward cloth it is not paired with at the step start, and
//! pressed into it, stops at it without a CCD pass.

use molla_math::Real;

#[path = "common/soft_snap.rs"]
#[allow(dead_code)]
mod soft_snap;

/// Unbounded, the springs snap the patch from rest 1.5 m up in one step of dt 1/60, about
/// 100 m/s, through a sheet it is not paired with at the step start, and still pull 350 N per
/// vertex at the sheet. At 1 and 8 iterations no patch vertex passes the sheet.
#[test]
fn spring_snapped_patch_stops_under_an_unpaired_sheet() {
    for iterations in [1, 8] {
        let (model, patch, count) = soft_snap::patch_under_sheet(500.0);
        let (mut highest, mut fastest) = (Real::NEG_INFINITY, 0.0 as Real);
        soft_snap::run(model, false, iterations, 1.0 / 60.0, 60, |q, qd| {
            for i in patch..patch + count {
                highest = highest.max(q[i as usize].y);
                fastest = fastest.max(qd[i as usize].length());
            }
        });
        eprintln!(
            "iterations {iterations}: highest patch vertex {highest:.4} m, fastest {fastest:.1} m/s"
        );
        assert!(
            highest < 0.0,
            "patch passed the sheet to y = {highest} at {iterations} iterations"
        );
    }
}

/// Springs pressing the patch into the sheet with 1.6e6 N in all, 4e5 N per vertex, four
/// hundred times what the penalty holds at its full margin depth: at 1 and 8 iterations no patch
/// vertex comes within one f32 step at the scene's 2 m extent of the sheet, so the side of the
/// contact survives in the GPU's positions, and the patch ends in contact, within a margin under
/// it.
#[test]
fn patch_pressed_with_1_6_meganewton_stays_under_the_sheet() {
    for iterations in [1, 8] {
        let (model, patch, count) = soft_snap::patch_under_sheet(soft_snap::pressing(1.6e6));
        let (mut highest, mut rest) = (Real::NEG_INFINITY, Real::NEG_INFINITY);
        soft_snap::run(model, false, iterations, 1.0 / 60.0, 120, |q, _| {
            rest = (patch..patch + count)
                .map(|i| q[i as usize].y)
                .fold(Real::NEG_INFINITY, Real::max);
            highest = highest.max(rest);
        });
        eprintln!("iterations {iterations}: highest {highest:.3e} m, rest {rest:.3e} m");
        assert!(
            highest < -2.0 * Real::from(f32::EPSILON),
            "pressed patch reached y = {highest} at {iterations} iterations"
        );
        assert!(
            rest > -0.01,
            "pressed patch rests at y = {rest}, out of contact, at {iterations} iterations"
        );
    }
}
