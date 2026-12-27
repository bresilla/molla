//! Joints and linkages: hinges, sliders, ball joints and closed loops.

pub mod cardan_shafts;
pub mod cone_variator;
pub mod cartpole;
pub mod chain_stairs;
pub mod chain_whip;
pub mod differential;
pub mod double_pendulum;
pub mod four_bar;
pub mod gear_shift;
pub mod gear_train;
pub mod flyball_governor;
pub mod gears;
pub mod geneva_drive;
pub mod gyro_tops;
pub mod long_chain;
pub mod newtons_cradle;
pub mod pendulum;
pub mod pendulum_clock;
pub mod planetary_modes;
pub mod ragdoll_stairs;
pub mod walking_linkage;
pub mod worm_hoist;
pub mod wrecking_ball;

use crate::catalog::Entry;
use crate::harness::outdoor;
use crate::harness::prelude::*;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&pendulum::SPEC),
    Entry::Scene(&double_pendulum::SPEC),
    Entry::Scene(&cartpole::SPEC),
    Entry::Scene(&four_bar::SPEC),
    Entry::Scene(&chain_stairs::SPEC),
    Entry::Scene(&newtons_cradle::SPEC),
    Entry::Scene(&gyro_tops::SPEC),
    Entry::Scene(&gear_train::SPEC),
    Entry::Scene(&differential::SPEC),
    Entry::Scene(&gear_shift::SPEC),
    Entry::Scene(&planetary_modes::SPEC),
    Entry::Scene(&cardan_shafts::SPEC),
    Entry::Scene(&cone_variator::SPEC),
    Entry::Scene(&geneva_drive::SPEC),
    Entry::Scene(&worm_hoist::SPEC),
    Entry::Scene(&pendulum_clock::SPEC),
    Entry::Scene(&flyball_governor::SPEC),
    Entry::Scene(&wrecking_ball::SPEC),
    Entry::Scene(&ragdoll_stairs::SPEC),
    Entry::Scene(&walking_linkage::SPEC),
    Entry::Scene(&long_chain::SPEC),
    Entry::Scene(&chain_whip::SPEC),
];

/// Tiled steps going down along x, each with a coloured strip on its front edge.
fn draw_steps(canvas: &mut Canvas, steps: &[(Transform, Vec3)]) {
    const STRIP: Vec3 = Vec3::new(0.02, 0.012, 0.0);
    for (i, &(pose, half)) in steps.iter().enumerate() {
        outdoor::tiled(canvas, |canvas| canvas.cuboid(pose, half, outdoor::TILE));
        let edge = Vec3::new(half.x - 0.019, half.y - 0.011, 0.0);
        canvas.cuboid(
            pose.compose(&Transform::from_translation(edge)),
            STRIP.with_z(half.z + 0.001),
            palette::cycle(i),
        );
    }
}

/// Chain link `i` between two hinges, in one of two colours, with a dark ball at its first hinge.
fn draw_link(canvas: &mut Canvas, i: usize, a: Vec3, b: Vec3, colours: [Color32; 2]) {
    const RADIUS: f64 = 0.036;
    let inset = (b - a).normalize() * RADIUS;
    canvas.capsule(a + inset, b - inset, RADIUS, colours[i % 2]);
    canvas.ball(a, 0.026, palette::GRAPHITE);
}

/// A post with an arm that carries the hinge ball at `pivot`.
fn draw_post(canvas: &mut Canvas, pivot: Vec3, frame: Color32, ball: Color32) {
    let top = pivot - Vec3::Z * 2.8;
    canvas.cuboid(
        Transform::from_translation(top.with_y(0.05)),
        Vec3::new(0.3, 0.05, 0.3),
        frame,
    );
    canvas.cylinder(top.with_y(0.0), top, 0.055, frame);
    canvas.cylinder(top, pivot, 0.045, frame);
    canvas.ball(pivot, 0.08, ball);
}
