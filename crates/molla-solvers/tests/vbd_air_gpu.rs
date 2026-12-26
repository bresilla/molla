//! Air drag on the GPU VBD backend: a flap hinged along its top edge in a steady wind hangs
//! at the angle where the pressure across it carries the weight across it,
//! `sin θ / cos² θ = ρ C U² / (2 ρ_A g)`.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::WorldId;
use molla_math::{GRAVITY, Real, Vec3};
use molla_sim::{ClothMaterial, Contacts, ModelBuilder};
use molla_solvers::vbd_air::Air;
use molla_solvers::{Solver, VbdSolver};

const DT: Real = 1.0 / 960.0;

/// Mean angle from the vertical over the last two seconds of six of a 20 by 30 cm flap of
/// `areal_density` in `wind`.
fn flap(engine: &Engine, areal_density: Real, wind: Real) -> Real {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e3 / 5.0e-4, 0.3, 5.0e-4, areal_density)
        .unwrap()
        .with_bending(1.0e-5);
    let grid = b
        .add_cloth_sheet(
            Vec3::new(0.0, 1.0, -0.1),
            Vec3::Z * 0.2,
            Vec3::NEG_Y * 0.3,
            11,
            16,
            material,
            0.004,
            WorldId(0),
        )
        .unwrap();
    for i in 0..grid.nx {
        b.pin_particle(grid.particle(i, 0));
    }
    let mut model = b.build().unwrap();
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    let (mut a, mut next) = (model.state().unwrap(), model.state().unwrap());
    let mut control = model.control();
    let contacts = Contacts::with_capacity(1);
    a.upload_to_device(&device, &queue).unwrap();
    next.upload_to_device(&device, &queue).unwrap();
    control.upload_to_device(&device, &queue).unwrap();
    let mut solver = VbdSolver::new_gpu(engine, &model)
        .unwrap()
        .with_iterations(10)
        .with_air(Air::new(Vec3::X * wind));
    let (top, bottom) = (
        grid.particle(grid.nx / 2, 0) as usize,
        grid.particle(grid.nx / 2, grid.ny - 1) as usize,
    );
    let (mut sum, mut count) = (0.0, 0.0);
    for step in 0..(6.0 / DT) as usize {
        solver
            .step(&model, &a, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut a, &mut next);
        if step % 4 == 3 && step as Real * DT > 4.0 {
            a.particle_q.download(&device, &queue).unwrap();
            let q = a.particle_q.host().unwrap();
            assert!(q.iter().all(|p| p.is_finite()), "the flap blew up");
            let d = q[bottom] - q[top];
            sum += d.x.atan2(-d.y);
            count += 1.0;
        }
    }
    sum / count
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_flap_in_a_steady_wind_hangs_where_drag_carries_its_weight() {
    let engine = Engine::new_gpu().expect("GPU adapter");
    for (density, wind) in [(0.1, 1.0), (0.3, 3.0)] {
        let angle = flap(&engine, density, wind);
        let air = Air::new(Vec3::ZERO);
        let ratio = air.density * air.normal_drag * wind * wind / (2.0 * density * GRAVITY);
        let theory = ((-1.0 + (1.0 + 4.0 * ratio * ratio).sqrt()) / (2.0 * ratio)).asin();
        eprintln!(
            "gpu flap {density} kg/m2 in {wind} m/s: mean {:.2} deg, theory {:.2} deg",
            angle.to_degrees(),
            theory.to_degrees()
        );
        assert!(
            (angle - theory).abs() < 2.0_f64.to_radians(),
            "flap {density} kg/m2 in {wind} m/s hangs at {} deg, theory {} deg",
            angle.to_degrees(),
            theory.to_degrees()
        );
    }
}
