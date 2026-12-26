//! The ramped stiffness of a soft contact pair on the CPU.

#[path = "common/pair_ramp.rs"]
mod pair_ramp;
#[path = "common/self_fold.rs"]
#[allow(dead_code)]
mod self_fold;

#[test]
fn vertex_rests_at_the_ramped_depth() {
    pair_ramp::rests_at_the_ramped_depth(false, 0.02);
}

#[test]
fn triangle_slides_at_the_coulomb_acceleration() {
    pair_ramp::slides_at_the_coulomb_acceleration(false, 0.05);
}
