//! The readings `examples/step_scene.rs` prints agree with analytic values:
//! pendulum period and energy, sensors against joint state, and a resting box
//! that reads gravity on its accelerometer and its weight in contact forces.

#[path = "../examples/step_scene.rs"]
#[allow(dead_code)]
mod step_scene;

use std::sync::OnceLock;

use molla::prelude::*;
use step_scene::{
    BOB_MASS, BOX_HALF, BOX_MASS, BOX_START, DT, GRAVITY, LENGTH, PIVOT, SWING, Sample,
    analytic_period, analytic_rod_force, mean_period, run, upward_crossings,
};

struct Run {
    samples: Vec<Sample>,
    pivot_inertia: Real,
    block_mass: Real,
}

fn scene_run() -> &'static Run {
    static RUN: OnceLock<Run> = OnceLock::new();
    RUN.get_or_init(|| {
        let (scene, samples) = run(6.0).unwrap();
        Run {
            samples,
            pivot_inertia: scene.pivot_inertia().unwrap(),
            block_mass: scene
                .world
                .scene
                .body_mass_properties(scene.block)
                .unwrap()
                .mass,
        }
    })
}

fn energy(run: &Run, sample: &Sample) -> Real {
    BOB_MASS * GRAVITY * LENGTH * (1.0 - sample.angle.cos())
        + 0.5 * run.pivot_inertia * sample.rate * sample.rate
}

#[test]
fn pendulum_period_and_energy_match_analytic() {
    let run = scene_run();
    let crossings = upward_crossings(&run.samples);
    assert_eq!(crossings.len(), 3, "crossings {crossings:?}");
    let period = mean_period(&crossings).unwrap();
    let expected = analytic_period(run.pivot_inertia, BOB_MASS, SWING);
    let error = (period - expected).abs() / expected;
    println!("period {period:.6} s, analytic {expected:.6} s, relative error {error:.2e}");
    assert!(error < 2e-4, "period {period} vs analytic {expected}");

    let start = energy(run, &run.samples[0]);
    let drift = run
        .samples
        .iter()
        .map(|s| (energy(run, s) - start).abs() / start)
        .fold(0.0, Real::max);
    println!("energy {start:.6} J, largest relative drift {drift:.2e}");
    assert!(drift < 2e-3, "pendulum energy drifted by {drift}");
}

#[test]
fn pendulum_sensors_agree_with_joint_state() {
    let run = scene_run();
    let mut worst_rod: Real = 0.0;
    let mut worst_imu: Real = 0.0;
    for s in &run.samples[1..] {
        assert!((s.bob_gyro.y - s.rate).abs() < 1e-9, "gyro at {}", s.time);
        assert!(s.bob_gyro.x.abs() < 1e-9 && s.bob_gyro.z.abs() < 1e-9);
        assert!((s.bob_pitch - s.angle).abs() < 1e-9, "pitch at {}", s.time);

        let rod = s.rod_force.expect("reaction readout after a step");
        let analytic = analytic_rod_force(s.angle, s.rate);
        worst_rod = worst_rod.max((rod.length() - analytic).abs() / analytic);
        let towards_pivot = (PIVOT - s.bob_position).normalize();
        assert!(
            rod.normalize().dot(towards_pivot) > 0.999,
            "rod direction at {}",
            s.time
        );

        let rotation = Quat::from_rotation_y(s.angle);
        let accelerometer = rotation * s.bob_specific_force * BOB_MASS;
        worst_imu = worst_imu.max((accelerometer - rod).length() / rod.length());
    }
    println!("rod force vs analytic {worst_rod:.2e}, accelerometer vs rod {worst_imu:.2e}");
    assert!(worst_rod < 5e-3, "rod force off analytic by {worst_rod}");
    assert!(
        worst_imu < 5e-3,
        "accelerometer off rod force by {worst_imu}"
    );
    let last = run.samples.last().unwrap();
    assert!(((last.bob_position - PIVOT).length() - LENGTH).abs() < 1e-6);
}

#[test]
fn resting_box_reads_gravity_and_weight() {
    let run = scene_run();
    assert_eq!(run.block_mass, BOX_MASS);
    let weight = BOX_MASS * GRAVITY;
    let mut worst_accel: Real = 0.0;
    let mut worst_support: Real = 0.0;
    let mut worst_height: Real = 0.0;
    for s in run.samples.iter().filter(|s| s.time > 1.0) {
        worst_accel = worst_accel.max((s.block_specific_force - Vec3::Z * GRAVITY).length());
        worst_support = worst_support.max((s.block_support.force - weight).abs() / weight);
        worst_height = worst_height.max((s.block_position.z - BOX_HALF).abs());
        assert!(s.block_support.contacts > 0);
        assert!((s.block_support.net - Vec3::Z * weight).length() < 0.01 * weight);
        let drift = s.block_position - BOX_START;
        assert!(
            drift.x.abs() < 1e-3 && drift.y.abs() < 1e-3,
            "box slid to {drift:?}"
        );
    }
    println!(
        "accelerometer off g by {worst_accel:.2e} m/s^2, support off m g by {worst_support:.2e}, \
         height off half size by {worst_height:.2e} m"
    );
    assert!(worst_accel < 1e-2, "accelerometer {worst_accel}");
    assert!(worst_support < 5e-3, "support force {worst_support}");
    assert!(worst_height < 1e-3, "height {worst_height}");
    let falling = &run.samples[(0.1 / DT) as usize];
    assert!(falling.block_specific_force.length() < 1e-6 && falling.block_support.contacts == 0);
}
