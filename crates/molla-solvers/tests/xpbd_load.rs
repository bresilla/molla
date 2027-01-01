//! Friction limits of a pressed ball under XPBD; see
//! `common/pressed_ball.rs`.

#![cfg(feature = "gpu")]

#[path = "common/pressed_ball.rs"]
mod pressed_ball;

#[test]
fn a_pressed_ball_slides_against_the_whole_push() {
    pressed_ball::slides_against_the_push(None);
}

#[test]
fn a_pressed_ball_spins_against_the_whole_push() {
    pressed_ball::spins_against_the_push(None);
}
