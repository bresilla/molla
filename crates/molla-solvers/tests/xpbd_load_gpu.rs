//! Device twins of `xpbd_load`; see `common/pressed_ball.rs`.

#![cfg(feature = "gpu")]

#[path = "common/pressed_ball.rs"]
mod pressed_ball;

use molla_compute::Engine;

#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_pressed_ball_slides_against_the_whole_push_on_device() {
    pressed_ball::slides_against_the_push(Some(&Engine::new_gpu().expect("GPU adapter")));
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_pressed_ball_spins_against_the_whole_push_on_device() {
    pressed_ball::spins_against_the_push(Some(&Engine::new_gpu().expect("GPU adapter")));
}
