//! Air drag on VBD cloth: a flap hinged along its top edge in a steady wind hangs, on
//! average, at the angle where the pressure across it carries the weight across it,
//! `sin θ / cos² θ = ρ C U² / (2 ρ_A g)`, and a sheet falling flat in still air reaches
//! `sqrt(2 ρ_A g / (ρ C))`, and one edge-on to the wind gains speed by skin friction alone,
//! `U - v = U / (1 + ρ C_t U t / (2 ρ_A))`.

use molla_core::WorldId;
use molla_math::{GRAVITY, Real, Vec3};
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Model, ModelBuilder, State};
use molla_solvers::vbd_air::Air;
use molla_solvers::{Solver, VbdSolver};

const DT: Real = 1.0 / 240.0;

/// A 20 by 30 cm sheet of `areal_density` from `origin` along `down`, pinned along its
/// top edge when `hinged`.
fn sheet(areal_density: Real, origin: Vec3, down: Vec3, hinged: bool) -> (Model, ClothGrid) {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e3 / 5.0e-4, 0.3, 5.0e-4, areal_density)
        .unwrap()
        .with_bending(1.0e-5);
    let grid = b
        .add_cloth_sheet(
            origin,
            Vec3::Z * 0.2,
            down * 0.3,
            11,
            16,
            material,
            0.004,
            WorldId(0),
        )
        .unwrap();
    if hinged {
        for i in 0..grid.nx {
            b.pin_particle(grid.particle(i, 0));
        }
    }
    (b.build().unwrap(), grid)
}

fn run(model: &Model, air: Air, seconds: Real, mut visit: impl FnMut(Real, &State)) {
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(10)
        .with_substeps(4)
        .with_air(air);
    let (mut a, mut next) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for step in 0..(seconds / DT) as usize {
        Solver::step(&mut solver, model, &a, &control, &contacts, DT, &mut next).unwrap();
        std::mem::swap(&mut a, &mut next);
        visit((step + 1) as Real * DT, &a);
    }
}

/// Mean angle from the vertical over the last two seconds of six of a flap of
/// `areal_density` in `wind`, and the span of angles it swept.
fn flap(areal_density: Real, wind: Real) -> (Real, Real) {
    let (model, grid) = sheet(areal_density, Vec3::new(0.0, 1.0, -0.1), Vec3::NEG_Y, true);
    let (top, bottom) = (
        grid.particle(grid.nx / 2, 0) as usize,
        grid.particle(grid.nx / 2, grid.ny - 1) as usize,
    );
    let (mut lo, mut hi, mut sum, mut count) = (Real::INFINITY, Real::NEG_INFINITY, 0.0, 0.0);
    run(&model, Air::new(Vec3::X * wind), 6.0, |t, s| {
        let q = s.particle_q.host().unwrap();
        assert!(q.iter().all(|p| p.is_finite()), "the flap blew up");
        if t > 4.0 {
            let d = q[bottom] - q[top];
            let angle = d.x.atan2(-d.y);
            (lo, hi, sum, count) = (lo.min(angle), hi.max(angle), sum + angle, count + 1.0);
        }
    });
    (sum / count, hi - lo)
}

/// Angle at which `sin θ / cos² θ` equals the drag-to-weight ratio of the flap.
fn balance(areal_density: Real, wind: Real) -> Real {
    let air = Air::new(Vec3::ZERO);
    let ratio = air.density * air.normal_drag * wind * wind / (2.0 * areal_density * GRAVITY);
    ((-1.0 + (1.0 + 4.0 * ratio * ratio).sqrt()) / (2.0 * ratio)).asin()
}

#[test]
fn flap_in_a_steady_wind_hangs_where_drag_carries_its_weight() {
    for (density, wind) in [(0.1, 0.5), (0.1, 1.0), (0.3, 3.0), (0.1, 3.0)] {
        let (angle, swept) = flap(density, wind);
        let theory = balance(density, wind);
        eprintln!(
            "flap {density} kg/m2 in {wind} m/s: mean {:.2} deg, swept {:.2} deg, theory {:.2} deg",
            angle.to_degrees(),
            swept.to_degrees(),
            theory.to_degrees()
        );
        assert!(
            (angle - theory).abs() < 2.0_f64.to_radians(),
            "flap {density} kg/m2 in {wind} m/s hangs at {} deg, theory {} deg",
            angle.to_degrees(),
            theory.to_degrees()
        );
    }
    let (still, swept) = flap(0.1, 0.0);
    assert!(
        still.abs() < 1.0e-6 && swept < 1.0e-6,
        "the flap moved in still air"
    );
}

#[test]
fn sheet_falling_flat_reaches_its_terminal_speed() {
    let (density, air) = (0.1, Air::new(Vec3::ZERO));
    let (model, _) = sheet(density, Vec3::new(0.0, 1.0, 0.0), Vec3::X, false);
    let mut speed = 0.0;
    run(&model, air.clone(), 1.5, |_, s| {
        let qd = s.particle_qd.host().unwrap();
        speed = -qd.iter().map(|v| v.y).sum::<Real>() / qd.len() as Real;
    });
    let theory = (2.0 * density * GRAVITY / (air.density * air.normal_drag)).sqrt();
    eprintln!("flat sheet falls at {speed:.4} m/s, theory {theory:.4} m/s");
    assert!(
        (speed / theory - 1.0).abs() < 0.01,
        "falls at {speed}, theory {theory}"
    );
}

#[test]
fn sheet_edge_on_to_the_wind_gains_speed_by_skin_friction() {
    let (density, wind) = (0.1, 5.0);
    let air = Air::new(Vec3::Z * wind);
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let material = ClothMaterial::neo_hookean(1.0e3 / 5.0e-4, 0.3, 5.0e-4, density)
        .unwrap()
        .with_bending(1.0e-5);
    b.add_cloth_sheet(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::Z * 0.2,
        Vec3::NEG_Y * 0.3,
        11,
        16,
        material,
        0.004,
        WorldId(0),
    )
    .unwrap();
    let model = b.build().unwrap();
    let (seconds, mut speed) = (2.0, 0.0);
    run(&model, air.clone(), seconds, |_, s| {
        let qd = s.particle_qd.host().unwrap();
        speed = qd.iter().map(|v| v.z).sum::<Real>() / qd.len() as Real;
    });
    let rate = 0.5 * air.density * air.skin_friction / density;
    let theory = wind - wind / (1.0 + rate * wind * seconds);
    eprintln!("edge-on sheet reaches {speed:.4} m/s, theory {theory:.4} m/s");
    assert!(
        (speed / theory - 1.0).abs() < 0.01,
        "reaches {speed}, theory {theory}"
    );
}
