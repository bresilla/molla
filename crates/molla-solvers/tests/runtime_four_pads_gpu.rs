#![cfg(feature = "gpu")]
//! A body on four mirror pads: the GPU friction solve keeps the motion in the plane of
//! gravity to f32 rounding and follows the CPU in it.

use molla_compute::Engine;
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, RigidScene};
use molla_sim::{BodyParams, ColliderMass, ContactMaterial, FrictionCoefficients, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use std::sync::Arc;

const MASS: Real = 2.0;
const INERTIA: Real = 1.0 / 3.0;
const STIFFNESS: Real = 1e5;
const MU_STATIC: Real = 0.6;
const STEP: Real = 0.004;
const STEPS: usize = 100;
/// Four pads of four manifold points, a normal and a disk slot each, two lanes per slot.
const POINTS: Real = 16.0;
const LANES: Real = 4.0 * POINTS;
/// Farthest pad surface point from the centre of mass.
const ARM: Real = 0.79;
/// Largest coordinate entering a pad depth: body height, pad offset and radius.
const REACH: Real = 1.0;
const HALF_ULP: Real = 0.5 * f32::EPSILON as Real;

fn scene(gravity: Vec3) -> (RigidScene, BodyHandle) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(gravity).unwrap();
    let body = scene
        .insert_body(BodyDesc {
            params: BodyParams::new()
                .with_pose(Transform::from_translation(Vec3::Y * (0.49995_f32 as Real))),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * INERTIA,
            }),
            ..Default::default()
        })
        .unwrap();
    let material = ContactMaterial {
        stiffness: STIFFNESS,
        damping: 300.0,
        friction: Some(FrictionCoefficients {
            mu_static: MU_STATIC,
            mu_dynamic: 0.2,
        }),
        ..Default::default()
    };
    for x in [-0.4, 0.4] {
        for z in [-0.4, 0.4] {
            let mut pad = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
            pad.parent = Some(body);
            pad.mass = ColliderMass::Mass(0.0);
            pad.pose = Transform::from_translation(Vec3::new(x, -0.4, z));
            pad.contact_material = material;
            scene.insert_collider(pad).unwrap();
        }
    }
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.1, 5.0),
    });
    ground.pose = Transform::from_translation(-Vec3::Y * 0.1);
    ground.contact_material = material;
    scene.insert_collider(ground).unwrap();
    (scene, body)
}

/// Runs CPU and GPU side by side. `mirror` picks the out-of-plane axis; gravity lies in
/// the plane it is normal to.
fn hold(name: &str, gravity: Vec3, substeps: usize, mirror: usize) {
    let engine = Arc::new(Engine::new_gpu().unwrap());
    let (scene, body) = scene(gravity);
    let mut cpu = RigidWorld::from_scene(scene.fork().unwrap()).unwrap();
    let mut gpu = RigidWorld::from_scene_gpu(scene, engine).unwrap();
    cpu.solver.substeps = substeps;
    gpu.solver.substeps = substeps;
    let h = STEP / substeps as Real;
    let g = gravity.length();
    // Half-ulp model per substep: every lane of the island solve rounds the contact and
    // gravity velocity change, at most (1 + mu) of the weight impulse plus the speed.
    let solve = |speed: Real| LANES * HALF_ULP * (1.0 + MU_STATIC) * (g * h + speed);
    // Pad depths round at half an ulp of the coordinates they come from, per spring.
    let depth = POINTS * STIFFNESS * h * 3.0 * HALF_ULP * REACH / MASS;
    let (mut speed, mut drift_v, mut drift_x) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut peak_v, mut peak_w, mut peak_x) = (0.0_f64, 0.0_f64, 0.0_f64);
    for step in 0..STEPS {
        cpu.step(STEP).unwrap();
        gpu.step(STEP).unwrap();
        let (vc, vg) = (
            cpu.scene.body_velocity(body).unwrap(),
            gpu.scene.body_velocity(body).unwrap(),
        );
        let (pc, pg) = (
            cpu.scene.body_pose(body).unwrap().position,
            gpu.scene.body_pose(body).unwrap().position,
        );
        speed = speed
            .max(vc.linear.abs().max_element())
            .max(vc.angular.abs().max_element());
        drift_v += substeps as Real * solve(speed);
        drift_x += STEP * drift_v;
        let other = [(mirror + 1) % 3, (mirror + 2) % 3];
        let (v, w, x) = (
            vg.linear[mirror].abs(),
            other
                .map(|k| vg.angular[k].abs())
                .into_iter()
                .fold(0.0, Real::max),
            pg[mirror].abs(),
        );
        (peak_v, peak_w, peak_x) = (peak_v.max(v), peak_w.max(w), peak_x.max(x));
        let spin = drift_v * MASS * ARM / INERTIA;
        assert!(
            v <= drift_v,
            "{name} step {step}: out-of-plane speed {v:e} > {drift_v:e}"
        );
        assert!(
            w <= spin,
            "{name} step {step}: out-of-plane spin {w:e} > {spin:e}"
        );
        assert!(
            x <= drift_x,
            "{name} step {step}: out-of-plane offset {x:e} > {drift_x:e}"
        );
        if step == 0 {
            let bound = substeps as Real * (solve(speed) + depth);
            let error = other
                .map(|k| (vg.linear[k] - vc.linear[k]).abs())
                .into_iter()
                .chain([(vg.angular[mirror] - vc.angular[mirror]).abs() * ARM])
                .fold(0.0, Real::max);
            eprintln!("{name} first step in-plane error {error:e} (bound {bound:e})");
            assert!(
                error <= bound,
                "{name}: in-plane error {error:e} > {bound:e}"
            );
            assert!((pg - pc).length() <= STEP * bound);
        }
    }
    let polish = gpu.gpu_friction_polish().unwrap().unwrap();
    eprintln!(
        "{name}: out-of-plane peak speed {peak_v:e} spin {peak_w:e} offset {peak_x:e} \
         (bounds {drift_v:e}, {:e}, {drift_x:e}); polish {polish:?}",
        drift_v * MASS * ARM / INERTIA
    );
    assert!(polish.accepted > 0);
    assert_eq!(polish.oversized, 0);
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn four_pads_stay_in_the_plane_of_gravity_with_four_substeps() {
    hold("base", Vec3::new(2.0, -10.0, 0.0), 4, 2);
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn four_pads_stay_in_the_plane_of_gravity_with_one_substep() {
    hold("one_substep", Vec3::new(2.0, -10.0, 0.0), 1, 2);
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn four_pads_mirror_the_hold_across_x() {
    hold("along_z", Vec3::new(0.0, -10.0, 2.0), 4, 0);
}
