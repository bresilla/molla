use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "cargo_bridge_gpu",
    about: "A crate, then two balls on a hanging plank bridge, computed on the graphics card.",
    look_for: "the same motion as cargo_bridge: the deck dips under the crate and swings, a ball rolls down from either side, strikes the crate and rocks in the sag without sinking through; the strand impulse on the bodies matches their weight plus their momentum change.",
    view: View::Orbit {
        start: camera([0.0, 1.6, 0.0], 9.8, 0.3, 0.18),
        rate: -0.03,
    },
    seconds: 9.5,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

fn build() -> Result<Box<dyn Scene>> {
    super::cargo_bridge::build_on(true)
}
