//! Joint limits and speed motors in chains past the size of the small joint solvers on the
//! graphics card.
#![cfg(feature = "gpu")]
mod chains;

use molla_compute::Engine;
use molla_solvers::rigid_world::RigidWorld;
use std::sync::Arc;

const DT: f64 = 1.0 / 60.0;
const SUBSTEPS: usize = 8;

/// How far past [`chains::BOUND`] the solver may leave a joint, from its own two stops.
///
/// It compares the angles predicted for the end of a substep with the limit to 1e-5 (1e-7 up to
/// 32 degrees of freedom), times one plus the limit. It accepts a row whose speed is off by 2e-3
/// (2e-5) of one plus the speed it asks for, which moves the joint for one substep; the next
/// substep sees that depth and removes it, so it does not add up. An angle of 32 bits read back
/// from two body rotations is good to 2e-6 rad. The angles of a D6 joint turn faster than the
/// body by one over the cosine of the middle angle.
fn promised_excess(links: usize, speed: f64) -> f64 {
    let (angle, row) = if 6 * links > 32 {
        (1e-5, 2e-3)
    } else {
        (1e-7, 2e-5)
    };
    let turn = row * (1.0 + speed) * DT / SUBSTEPS as f64;
    (angle * (1.0 + chains::BOUND) + turn) / chains::BOUND.cos() + 2e-6
}

/// Six joints that turn about three axes are an arm or half a rag doll and already pass 32
/// degrees of freedom; five stay below and are the control.
#[test]
#[ignore = "requires GPU"]
fn angle_limits_hold_as_far_as_the_solver_promises() {
    let engine = Arc::new(Engine::new_gpu().unwrap());
    let mut broken = Vec::new();
    for links in [5, 6, 12, 20] {
        let (scene, bodies) = chains::limited(links);
        let mut host = RigidWorld::from_scene(scene).unwrap();
        assert_eq!(host.solver.substeps, SUBSTEPS);
        let (mut reference, mut speed) = (0.0_f64, 0.0_f64);
        for _ in 0..120 {
            host.step(DT).unwrap();
            reference = reference.max(chains::past_limit(&host.scene, &bodies));
            speed = speed.max(chains::joint_speed(&host.scene, &bodies));
        }
        let (scene, _) = chains::limited(links);
        let mut card = RigidWorld::from_scene_gpu(scene, engine.clone()).unwrap();
        let (mut worst, mut stopped) = (0.0_f64, None);
        for frame in 0..120 {
            if let Err(error) = card.step(DT) {
                stopped = Some(format!("frame {frame}: {error}"));
                break;
            }
            worst = worst.max(chains::past_limit(&card.scene, &bodies));
        }
        let counts = card.gpu_joint_solves().unwrap().unwrap().limits;
        let promised = promised_excess(links, speed);
        println!(
            "limits links={links} card={worst:.3e} host={reference:.3e} promised={promised:.3e} \
             rad speed={speed:.2} rad/s {counts:?} {stopped:?}"
        );
        if worst > promised || stopped.is_some() || counts.solved == 0 {
            broken.push(links);
        }
    }
    assert!(broken.is_empty(), "chains of {broken:?} links");
}

/// The solver for up to 32 joints is direct and accepts a speed that is off by 1e-6 of one plus
/// the change it asks for, here at most twice the fastest goal of 0.6 rad/s. A frame takes eight
/// such solves. A longer chain has to keep the same goals as well.
const PROMISED_SPEED: f64 = SUBSTEPS as f64 * 1e-6 * (1.0 + 2.0 * 0.6);

/// 32 joints are the control: they take the direct solver.
#[test]
#[ignore = "requires GPU"]
fn speed_motors_in_a_long_chain_work_as_in_a_short_one() {
    let engine = Arc::new(Engine::new_gpu().unwrap());
    let mut broken = Vec::new();
    for (links, driven) in [(32, 16), (40, 8), (40, 16), (100, 16)] {
        for stiffness in [1.0, 1e2, 1e4, 1e6] {
            let (scene, bodies) = chains::driven(links, driven, stiffness);
            let mut card = RigidWorld::from_scene_gpu(scene, engine.clone()).unwrap();
            let (scene, _) = chains::driven(links, driven, stiffness);
            let mut host = RigidWorld::from_scene(scene).unwrap();
            let (mut worst, mut reference, mut apart) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut stopped = None;
            for frame in 0..60 {
                host.step(DT).unwrap();
                if let Err(error) = card.step(DT) {
                    stopped = Some(format!("frame {frame}: {error}"));
                    break;
                }
                let [on_card, on_host] =
                    [&card, &host].map(|w| chains::speed_error(&w.scene, &bodies, driven));
                worst = worst.max(on_card);
                reference = reference.max(on_host);
                apart = apart.max((on_card - on_host).abs());
            }
            let counts = card.gpu_joint_solves().unwrap().unwrap().motors;
            println!(
                "motors links={links} driven={driven} stiffness={stiffness:.0e} card={worst:.3e} \
                 host={reference:.3e} apart={apart:.3e} promised={PROMISED_SPEED:.3e} rad/s \
                 {counts:?} {stopped:?}"
            );
            let uncounted = links > 32 && counts.solved == 0;
            if apart > PROMISED_SPEED || stopped.is_some() || uncounted {
                broken.push((links, driven, stiffness));
            }
        }
    }
    assert!(broken.is_empty(), "links, motors, stiffness: {broken:?}");
}
