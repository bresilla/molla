//! The ramped stiffness of a soft contact pair on the GPU, with the CPU's check.

#![cfg(feature = "gpu")]

#[path = "common/pair_ramp.rs"]
mod pair_ramp;
#[path = "common/self_fold.rs"]
#[allow(dead_code)]
mod self_fold;

#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_vertex_rests_at_the_ramped_depth() {
    pair_ramp::rests_at_the_ramped_depth(true, 0.02);
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_triangle_slides_at_the_coulomb_acceleration() {
    pair_ramp::slides_at_the_coulomb_acceleration(true, 0.05);
}
