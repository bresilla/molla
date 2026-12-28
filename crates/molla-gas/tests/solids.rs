//! Air around solids: closed surfaces, momentum, smoke and drag.

use molla_gas::{GasBox, GasConfig, Grid, Load, Push, Side, Solid, Source};
use molla_granular::{Collider, ColliderShape};
use molla_math::{Real, Vec3};

const DOWN: Vec3 = Vec3::new(0.0, -9.81, 0.0);

fn ball(centre: Vec3, radius: Real, velocity: Vec3) -> Solid {
    let single = |v: Vec3| [v.x as f32, v.y as f32, v.z as f32];
    let shape = ColliderShape::Sphere {
        radius: radius as f32,
    };
    Solid::new(Collider::new(shape, single(centre)).with_velocity(single(velocity), [0.0; 3]))
}

/// Closed box with smooth walls.
fn closed(cells: [usize; 3], tolerance: Real, gravity: Vec3) -> GasBox {
    let grid = Grid::new(cells, 1.0 / cells[1] as Real, Vec3::ZERO).unwrap();
    GasBox::new(GasConfig {
        sides: [[Side::Slip; 2]; 3],
        tolerance,
        gravity,
        ..GasConfig::new(grid)
    })
    .unwrap()
}

#[test]
fn no_air_passes_a_ball_and_the_solve_stays_short() {
    for (n, limit) in [(32, 20), (64, 20)] {
        let grid = Grid::new([n; 3], 1.0 / n as Real, Vec3::ZERO).unwrap();
        let mut gas = GasBox::new(GasConfig {
            tolerance: 1e-5,
            ..GasConfig::new(grid)
        })
        .unwrap();
        gas.set_solids(&[ball(Vec3::new(0.47, 0.52, 0.5), 0.2, Vec3::ZERO)]);
        gas.set_velocity(|_| Vec3::X).unwrap();
        println!("{n}: {:?}", gas.solve());
        assert!(gas.solve().iterations <= limit);
    }
    let mut gas = closed([32; 3], 1e-10, DOWN);
    gas.set_solids(&[ball(Vec3::splat(0.5), 0.2, Vec3::X)]);
    gas.set_velocity(|p| Vec3::new((9.0 * p.y).sin(), (7.0 * p.z).cos(), 0.3))
        .unwrap();
    let d = gas.diagnostics();
    println!("{d:?} {:?}", gas.solve());
    assert!(d.leak <= 1e-9 * d.speed);
}

#[test]
fn still_air_around_a_solid_stays_still() {
    let mut gas = closed([24, 24, 24], 1e-6, DOWN);
    gas.set_solids(&[ball(Vec3::new(0.4, 0.5, 0.6), 0.21, Vec3::ZERO)]);
    gas.set_contents(|_| (293.15, 0.0)).unwrap();
    for _ in 0..20 {
        gas.step(0.01).unwrap();
    }
    assert!(gas.diagnostics().speed <= 1e-12);
}

#[test]
fn the_pressure_step_keeps_the_momentum_of_air_ball_and_walls() {
    let mut gas = closed([32, 32, 32], 1e-12, DOWN);
    let mut solid = ball(Vec3::new(0.4, 0.5, 0.5), 0.17, Vec3::new(2.0, 1.0, 0.0));
    solid.grip = false;
    gas.set_solids(&[solid]);
    // A blow so short that nothing is carried along meanwhile.
    let dt = 1e-12;
    gas.step(dt).unwrap();
    let on_ball = gas.loads()[0].force() * dt;
    let on_walls =
        Vec3::from_array([0, 1, 2].map(|a| gas.side_force(a, true) - gas.side_force(a, false)))
            * dt;
    let left = gas.diagnostics().momentum + on_ball + on_walls;
    println!("on ball {on_ball:?}, on walls {on_walls:?}, left {left:?}");
    assert!(on_ball.x < 0.0);
    assert!(left.length() <= 1e-10 * on_ball.length());
}

/// A ball at 1 m/s through still air in a closed box with smooth walls. Without gravity, for the
/// weight of the smoke would press on the floor.
#[test]
fn momentum_and_smoke_are_kept_as_a_ball_flies_through() {
    let mut gas = closed([64, 32, 32], 1e-10, Vec3::ZERO);
    let place = |t: Real| Vec3::new(0.5 + 1.0 * t, 0.5, 0.5);
    let velocity = Vec3::X;
    gas.set_solids(&[ball(place(0.0), 0.15, velocity)]);
    gas.set_contents(|p| (293.15, if p.x > 0.7 && p.x < 1.3 { 0.01 } else { 0.0 }))
        .unwrap();
    let begin = gas.diagnostics().smoke;
    let (mut on_ball, mut on_walls, mut exchanged) = (Vec3::ZERO, Vec3::ZERO, 0.0);
    let (dt, steps) = (0.01, 100);
    let (mut strain, mut densest): (Real, Real) = (0.0, 0.0);
    for s in 1..=steps {
        gas.set_solids(&[ball(place(s as Real * dt), 0.15, velocity)]);
        gas.step(dt).unwrap();
        let load = gas.loads()[0].force() * dt;
        exchanged += load.length();
        on_ball += load;
        let push = |a| gas.side_force(a, true) - gas.side_force(a, false);
        on_walls += Vec3::from_array([0, 1, 2].map(push)) * dt;
        strain = strain.max(gas.diagnostics().strain);
        for x in 0..64 {
            let p = Vec3::new((x as Real + 0.5) / 32.0, 0.52, 0.52);
            densest = densest.max(gas.smoke_at(p));
            assert!(gas.smoke_at(p) >= 0.0);
        }
    }
    let d = gas.diagnostics();
    let lost = (d.smoke / begin - 1.0).abs();
    let off = (d.momentum + on_ball + on_walls).length() / exchanged;
    println!(
        "air {:.3e}, on ball {:.3e}, on walls {:.3e} N s",
        d.momentum.x, on_ball.x, on_walls.x
    );
    println!(
        "smoke lost {lost:.1e}, buried {:.1e}, densest {densest:.6}, strain {strain:.3} cells; \
         momentum off by {:.2} % of {exchanged:.3e} N s",
        d.buried_smoke / begin,
        off * 100.0
    );
    assert!(lost <= 1e-10);
    assert!(densest <= 0.01 * (1.0 + 1e-9));
    assert!(off <= 0.05);
}

/// Drag coefficient of a ball at a Reynolds number of 100: 1.09 (body-fitted computations of
/// Tabata and Itakura, Fornberg, and Magnaudet et al.: 1.085 to 1.092).
#[test]
#[ignore = "many minutes of processor time"]
fn drag_of_a_ball_at_100() {
    let across = 16.0;
    let h = 1.0 / across;
    let wind = Vec3::X;
    let grid = Grid::new([192, 128, 128], h, Vec3::new(-4.0, -4.0, -4.0)).unwrap();
    let mut sides = [[Side::Slip; 2]; 3];
    sides[0] = [Side::Flow(wind), Side::Open];
    let mut gas = GasBox::new(GasConfig {
        sides,
        density: 1.0,
        viscosity: 0.01,
        tolerance: 1e-5,
        ..GasConfig::new(grid)
    })
    .unwrap();
    gas.set_solids(&[ball(Vec3::new(0.0, 0.01, 0.02), 0.5, Vec3::ZERO)]);
    gas.set_velocity(|_| wind).unwrap();
    let area = 0.25 * std::f64::consts::PI;
    let dt = 0.4 * h;
    let mut last = 0.0;
    for s in 0..(20.0 / dt) as usize {
        gas.step(dt).unwrap();
        if s % 40 == 39 {
            let load = gas.loads()[0];
            last = load.force().x / (0.5 * area);
            println!(
                "t {:.1}: drag {last:.4}, of it friction {:.4}, {:?}",
                gas.time(),
                load.friction.x / (0.5 * area),
                gas.solve()
            );
        }
    }
    assert!((last / 1.09 - 1.0).abs() <= 0.1);
}

#[test]
fn hot_smoke_rises_and_swells() {
    let grid = Grid::new([16, 32, 16], 0.05, Vec3::ZERO).unwrap();
    let mut gas = GasBox::new(GasConfig::new(grid)).unwrap();
    let source = Source {
        centre: Vec3::new(0.4, 0.3, 0.4),
        radius: 0.12,
        flow: 0.002,
        temperature: 500.0,
        smoke: 1e-6,
        heat: 200.0,
    };
    gas.set_sources(&[source]).unwrap();
    for _ in 0..50 {
        gas.step(0.01).unwrap();
    }
    let d = gas.diagnostics();
    assert!((d.smoke / 0.5e-6 - 1.0).abs() < 1e-10);
    assert!(d.strain < 1e-3);
    // The warm ball takes about 1.1 s to get going and its front 0.3 s to reach the place above,
    // by the plume law of Morton, Taylor and Turner; see the book.
    for _ in 0..100 {
        gas.step(0.01).unwrap();
    }
    let above = Vec3::new(0.4, 0.6, 0.4);
    println!(
        "{d:?}, above: {:.2} m/s, {:.0} K",
        gas.velocity_at(above).y,
        gas.temperature_at(above)
    );
    assert!(gas.velocity_at(above).y > 0.2 && gas.temperature_at(above) > 300.0);
    let mut shut = closed([8; 3], 1e-6, DOWN);
    assert!(shut.set_sources(&[source]).is_err());
}

#[test]
fn a_ball_with_a_drag_formula_gets_no_second_force() {
    let run = |push: Push| {
        let mut gas = closed([24; 3], 1e-6, Vec3::ZERO);
        let mut solid = ball(Vec3::splat(0.5), 0.2, Vec3::X);
        solid.push = push;
        gas.set_solids(&[solid]);
        for _ in 0..5 {
            gas.step(0.005).unwrap();
        }
        gas
    };
    let (air, formula) = (run(Push::Air), run(Push::Formula));
    assert!(air.loads()[0].force().x < 0.0);
    assert_eq!(air.loads(), air.pushes());
    assert_eq!(formula.loads(), [Load::default()]);
    // The air feels both balls alike.
    assert_eq!(formula.pushes(), air.pushes());
    let p = Vec3::new(0.75, 0.55, 0.5);
    assert_eq!(formula.velocity_at(p), air.velocity_at(p));
}
