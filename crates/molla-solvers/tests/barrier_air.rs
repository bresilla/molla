//! Implicit air drag of `BarrierSolver` on cloth. A flat sheet of `ρ_A` across the flow obeys
//! `ρ_A dv/dt = ρ_A g − ½ρC v|v|`, whose implicit step solves a quadratic equation and whose
//! terminal speed is `sqrt(2 ρ_A g / (ρ C))`; a flap hinged at its top edge hangs, on
//! average, where `sin θ / cos² θ = ρ C U² / (2 ρ_A g)`.

use molla_core::WorldId;
use molla_math::{GRAVITY, Real, Vec3};
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Model, ModelBuilder, State};
use molla_solvers::barrier_contact::{BarrierParams, BarrierShell};
use molla_solvers::vbd_air::Air;
use molla_solvers::{BarrierSolver, Solver};

/// A 20 by 30 cm sheet of `areal_density` and `nx` by `ny` nodes from `(0, 1, 0)` along `down`.
fn sheet(
    areal_density: Real,
    down: Vec3,
    (nx, ny): (u32, u32),
    gravity: Vec3,
) -> (Model, ClothGrid) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), gravity);
    let material = ClothMaterial::neo_hookean(1.0e3 / 5.0e-4, 0.3, 5.0e-4, areal_density)
        .unwrap()
        .with_bending(1.0e-5);
    let grid = b
        .add_cloth_sheet(
            Vec3::Y,
            Vec3::Z * 0.2,
            down * 0.3,
            nx,
            ny,
            material,
            0.004,
            WorldId(0),
        )
        .unwrap();
    if down == Vec3::NEG_Y && gravity != Vec3::ZERO {
        for i in 0..grid.nx {
            b.pin_particle(grid.particle(i, 0));
        }
    }
    (b.build().unwrap(), grid)
}

fn run(model: &Model, air: Air, h: Real, steps: usize, mut visit: impl FnMut(usize, &State)) {
    let mut solver = BarrierSolver::new()
        .with_params(BarrierParams {
            newton_tol: 1.0e-4,
            cg_tol: 1.0e-5,
            ..BarrierParams::default()
        })
        .with_air(air);
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    for step in 1..=steps {
        solver
            .step(model, &a, &control, &contacts, h, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
        visit(step, &a);
    }
}

fn mean_velocity(state: &State) -> Vec3 {
    let v = state.particle_qd.host().unwrap();
    v.iter().copied().sum::<Vec3>() / v.len() as Real
}

#[test]
fn flat_sheet_falls_by_the_implicit_step_to_its_terminal_speed() {
    let (density, air, h) = (0.1, Air::new(Vec3::ZERO), 1.0 / 60.0);
    let (model, _) = sheet(density, Vec3::X, (4, 5), Vec3::NEG_Y * GRAVITY);
    let rate = 0.5 * air.density * air.normal_drag / density;
    let (mut exact, mut worst, mut last) = (0.0, 0.0, 0.0);
    run(&model, air.clone(), h, 90, |_, s| {
        let start: Real = exact + GRAVITY * h;
        exact = ((1.0 + 4.0 * rate * h * start).sqrt() - 1.0) / (2.0 * rate * h);
        last = -mean_velocity(s).y;
        worst = Real::max(worst, (last / exact - 1.0).abs());
    });
    let terminal = (GRAVITY / rate).sqrt();
    eprintln!("falls at {last:.6} m/s, terminal {terminal:.6} m/s, off the step by {worst:.2e}");
    assert!(worst < 1.0e-4, "off the implicit step by {worst:e}");
    assert!(
        (last / terminal - 1.0).abs() < 1.0e-3,
        "{last} against {terminal}"
    );
}

/// Silk of 60 g/m² in a 10 m/s wind: the drag changes its speed 20 m/s within one explicit
/// step of 1/60 s.
#[test]
fn light_cloth_never_overtakes_a_strong_wind() {
    let wind = 10.0;
    let (model, _) = sheet(0.06, Vec3::X, (4, 5), Vec3::ZERO);
    let mut last = 0.0;
    run(
        &model,
        Air::new(Vec3::Y * wind),
        1.0 / 60.0,
        30,
        |step, s| {
            let v = mean_velocity(s).y;
            assert!(
                v > last && v < wind,
                "step {step}: {v} m/s after {last} m/s"
            );
            last = v;
        },
    );
    assert!(last > 0.8 * wind, "only {last} m/s after half a second");
}

#[test]
fn sheet_edge_on_to_the_wind_gains_speed_by_skin_friction() {
    let (density, wind, h, steps) = (0.1, 5.0, 1.0 / 60.0, 60);
    let air = Air::new(Vec3::Z * wind);
    let (model, _) = sheet(density, Vec3::NEG_Y, (4, 5), Vec3::ZERO);
    let rate = 0.5 * air.density * air.skin_friction / density;
    let mut slip: Real = wind;
    let mut speed = 0.0;
    run(&model, air.clone(), h, steps, |_, s| {
        slip = ((1.0 + 4.0 * rate * h * slip).sqrt() - 1.0) / (2.0 * rate * h);
        speed = mean_velocity(s).z;
    });
    let exact = wind - slip;
    eprintln!("edge-on sheet reaches {speed:.5} m/s, exact {exact:.5} m/s");
    assert!(
        (speed / exact - 1.0).abs() < 1.0e-3,
        "{speed} against {exact}"
    );
}

#[test]
fn flap_in_a_steady_wind_hangs_where_drag_carries_its_weight() {
    for (density, wind) in [(0.1, 1.0), (0.3, 3.0)] {
        let air = Air::new(Vec3::X * wind);
        let (model, grid) = sheet(density, Vec3::NEG_Y, (5, 7), Vec3::NEG_Y * GRAVITY);
        let top = grid.particle(grid.nx / 2, 0) as usize;
        let bottom = grid.particle(grid.nx / 2, grid.ny - 1) as usize;
        let (mut sum, mut count) = (0.0, 0.0);
        run(&model, air.clone(), 1.0 / 60.0, 300, |step, s| {
            if step > 180 {
                let q = s.particle_q.host().unwrap();
                let d = q[bottom] - q[top];
                sum += d.x.atan2(-d.y);
                count += 1.0;
            }
        });
        let ratio = air.density * air.normal_drag * wind * wind / (2.0 * density * GRAVITY);
        let theory = ((-1.0 + (1.0 + 4.0 * ratio * ratio).sqrt()) / (2.0 * ratio)).asin();
        let angle: Real = sum / count;
        eprintln!(
            "flap {density} kg/m2 in {wind} m/s: {:.2} deg, theory {:.2} deg",
            angle.to_degrees(),
            theory.to_degrees()
        );
        assert!((angle - theory).abs() < 2.0_f64.to_radians());
    }
}

#[test]
fn drag_gradient_and_tangent_follow_its_potential() {
    let x0 = vec![
        Vec3::ZERO,
        Vec3::new(0.1, 0.01, 0.0),
        Vec3::new(0.02, -0.01, 0.1),
        Vec3::new(0.12, 0.03, 0.09),
    ];
    let mut shell = BarrierShell::new(
        x0.clone(),
        vec![1.0e-3; 4],
        vec![],
        vec![],
        BarrierParams::default(),
    )
    .unwrap()
    .with_air_triangles(vec![[0, 1, 2], [1, 3, 2]]);
    shell.air = Air {
        skin_friction: 0.7,
        ..Air::new(Vec3::new(1.0, -2.0, 0.5))
    };
    shell.rebuild_air_faces();
    let h = 1.0 / 60.0;
    let moved = |k: usize| Vec3::new(0.01, 0.03 - 0.02 * k as Real, 0.005 * k as Real);
    let x: Vec<Vec3> = x0.iter().enumerate().map(|(k, p)| *p + moved(k)).collect();
    let d: Vec<Vec3> = (0..4)
        .map(|k| Vec3::new(0.3 * k as Real - 0.2, 0.5, 0.1 - 0.4 * k as Real))
        .collect();
    let eps = 1.0e-5;
    let at = |s: Real| -> Vec<Vec3> { x.iter().zip(&d).map(|(p, d)| *p + *d * s).collect() };
    let gradient = |x: &[Vec3]| {
        let mut g = vec![Vec3::ZERO; 4];
        shell.fd_probe_gradient(x, &x0, h, &mut g);
        g
    };
    let dot = |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).map(|(a, b)| a.dot(*b)).sum::<Real>();
    let slope = (shell.fd_probe_energy(&at(eps), &x0, h)
        - shell.fd_probe_energy(&at(-eps), &x0, h))
        / (2.0 * eps);
    let exact = dot(&gradient(&x), &d);
    assert!(
        (slope / exact - 1.0).abs() < 1.0e-6,
        "slope {slope} against {exact}"
    );

    let mut hd = vec![Vec3::ZERO; 4];
    shell.fd_probe_hessian_mul(&x, h, &d, &mut hd);
    let (up, down) = (gradient(&at(eps)), gradient(&at(-eps)));
    let scale = hd.iter().map(|v| v.length()).fold(0.0, Real::max);
    for (k, exact) in hd.iter().enumerate() {
        let change = (up[k] - down[k]) / (2.0 * eps);
        assert!(
            (change - *exact).length() < 1.0e-6 * scale,
            "vertex {k}: {change:?} against {exact:?}"
        );
    }
}

#[test]
fn air_on_a_model_without_membranes_is_refused() {
    let mut b = ModelBuilder::new();
    b.add_particle(Vec3::ZERO, 0.02, 0.001, WorldId(0));
    let m = b.build().unwrap();
    let mut out = m.state().unwrap();
    let message = BarrierSolver::new()
        .with_air(Air::new(Vec3::X))
        .step(
            &m,
            &m.state().unwrap(),
            &m.control(),
            &Contacts::with_capacity(0),
            0.01,
            &mut out,
        )
        .unwrap_err()
        .to_string();
    assert!(message.contains("air without cloth membranes"), "{message}");
}
