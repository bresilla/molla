//! A free cloth triangle resting flat on a large pinned one, each of its vertices held by one
//! vertex-triangle pair, the depth that pair settles at and the friction it carries.

use molla_core::WorldId;
use molla_math::{GRAVITY, Real, Vec3};
use molla_sim::{ClothMaterial, ClothMeshId, Model, ModelBuilder};

use crate::self_fold;

/// Contact margin (m).
const MARGIN: Real = 0.01;
/// Iterations per step.
const ITERATIONS: usize = 20;

/// The free triangle a margin above the pinned one, with friction `mu` on both and gravity
/// tilted by `alpha` g along x.
fn resting(mu: Real, alpha: Real) -> Model {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 2.0e-4, 0.2).unwrap();
    let corner = |a: Real, r: Real, y: Real| {
        let t = a.to_radians();
        Vec3::new(r * t.cos(), y, r * t.sin())
    };
    let base: Vec<Vec3> = [90.0, 210.0, 330.0].map(|a| corner(a, 1.2, 0.0)).into();
    b.add_cloth_mesh(&base, &[[0, 1, 2]], material, 0.0, WorldId(0))
        .unwrap();
    for i in 0..3 {
        b.pin_particle(i);
    }
    let free: Vec<Vec3> = [90.0, 210.0, 330.0].map(|a| corner(a, 0.06, MARGIN)).into();
    b.add_cloth_mesh(&free, &[[0, 2, 1]], material, 0.0, WorldId(0))
        .unwrap();
    for mesh in 0..2 {
        b.set_cloth_friction(ClothMeshId(mesh), mu);
    }
    b.set_world_gravity(WorldId(0), Vec3::new(alpha * GRAVITY, -GRAVITY, 0.0));
    b.build().unwrap()
}

/// Deepest and shallowest penetration of the free vertices into the margin, fastest vertex
/// speed and the weight of one free vertex, after 5 s at 240 steps/s with contact stiffness
/// `stiffness`.
fn settle(gpu: bool, stiffness: Real) -> (Real, Real, Real, Real) {
    let model = resting(0.0, 0.0);
    let weight = GRAVITY / model.particle_inv_mass.host().unwrap()[3];
    let (mut depths, mut speed) = (Vec::new(), 0.0);
    self_fold::run(
        model,
        |_| {},
        gpu,
        |s| {
            s.with_iterations(ITERATIONS)
                .with_contact_stiffness(stiffness)
                .with_vt_contact_margin(MARGIN)
        },
        1.0 / 240.0,
        1200,
        |_, q, qd| {
            depths = q[3..].iter().map(|p| MARGIN - p.y).collect();
            speed = qd.iter().map(|v| v.length()).fold(0.0, Real::max);
        },
    );
    let deepest = depths.iter().copied().fold(Real::NEG_INFINITY, Real::max);
    let shallowest = depths.iter().copied().fold(Real::INFINITY, Real::min);
    (deepest, shallowest, speed, weight)
}

/// Each free vertex rests on one pair whose stiffness grows by 1e4 N/m² times its depth `d`
/// after each of the 20 iterations and keeps 0.99 of it into the next step, up to the contact
/// stiffness `k`. At rest the pair holds the vertex's weight `w`, `k_p d = w`, and the stiffness
/// lost between steps equals the stiffness gained in one, `0.01 k_p = 20 * 1e4 * d`: the pair
/// settles at `d = sqrt(0.01 w / (20 * 1e4))` while that stiffness is under `k`, and at
/// `d = w / k` past it. A vertex weighs `w` = 3.1 mN: 1.24e-5 m at 1e5 N/m, and 3.1e-4 m at 10
/// N/m.
pub fn rests_at_the_ramped_depth(gpu: bool, tolerance: Real) {
    for stiffness in [1.0e5, 10.0] {
        let (deepest, shallowest, speed, weight) = settle(gpu, stiffness);
        let ramped = (0.01 * weight / (Real::from(ITERATIONS as u32) * 1.0e4)).sqrt();
        let expected = ramped.max(weight / stiffness);
        eprintln!(
            "ramp at k {stiffness:.0e}: depth {shallowest:.4e}..{deepest:.4e} m, expected \
             {expected:.4e} m, fastest {speed:.2e} m/s"
        );
        for depth in [deepest, shallowest] {
            assert!(
                (depth - expected).abs() <= tolerance * expected,
                "rests {depth} m deep, {expected} m expected"
            );
        }
        assert!(speed < 1.0e-6, "still moving at {speed} m/s");
    }
}

/// Centre x of the free triangle, every step for 0.8 s, with contact stiffness `stiffness`,
/// friction `mu` and gravity tilted by `alpha` g.
fn slide(gpu: bool, stiffness: Real, mu: Real, alpha: Real) -> Vec<Real> {
    let mut x = Vec::new();
    self_fold::run(
        resting(mu, alpha),
        |_| {},
        gpu,
        |s| {
            s.with_iterations(ITERATIONS)
                .with_contact_stiffness(stiffness)
                .with_vt_contact_margin(MARGIN)
                .with_friction_epsilon(1.0e-3)
        },
        1.0 / 240.0,
        192,
        |_, q, _| x.push(q[3..].iter().map(|p| p.x).sum::<Real>() / 3.0),
    );
    x
}

/// Friction brakes the free triangle by `mu` times the load its pairs carry, the force at the
/// stiffness the solve used: it slides at `(alpha - mu) g`, measured by the second difference
/// of its centre between 0.2, 0.5 and 0.8 s, at either stiffness. At 10 N/m one more ramp
/// would carry a pair 1e4 N/m² times 3.1e-4 m = 3.1 N/m past the cap, and a load taken there
/// would brake it by a third more.
pub fn slides_at_the_coulomb_acceleration(gpu: bool, tolerance: Real) {
    let (mu, alpha) = (0.1, 0.2);
    for stiffness in [1.0e5, 10.0] {
        let x = slide(gpu, stiffness, mu, alpha);
        let measured = (x[191] - 2.0 * x[119] + x[47]) / (0.3 * 0.3);
        let expected = (alpha - mu) * GRAVITY;
        eprintln!("slide at k {stiffness:.0e}: {measured:.4} m/s², closed form {expected:.4} m/s²");
        assert!(
            (measured / expected - 1.0).abs() <= tolerance,
            "slides at {measured} m/s² at k {stiffness}, not {expected}"
        );
    }
}
