use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "cargo_bridge_gpu",
    about: "A crate and two balls land on a hanging plank bridge, computed on the graphics card.",
    look_for: "the same motion as cargo_bridge: the deck dips under the crate and swings, the balls roll down, strike the crate and rock in the sag without sinking through, and the strand impulse on the bodies matches their weight plus their momentum change.",
    view: View::Orbit {
        start: camera([-0.4, 1.7, 0.0], 8.4, 0.32, 0.2),
        rate: 0.025,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

fn build() -> Result<Box<dyn Scene>> {
    super::cargo_bridge::build_on(true)
}
