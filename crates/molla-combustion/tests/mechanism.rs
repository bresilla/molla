//! Chamber volumes, firing intervals and unbalanced loads against closed forms.

use molla_combustion::*;
use std::f64::consts::{PI, SQRT_2, TAU};

const SLIDER: Slider = Slider {
    bore: 0.086,
    stroke: 0.086,
    rod: 0.143,
};
const ROTARY: Rotary = Rotary {
    eccentricity: 0.01542,
    radius: 0.10704,
    width: 0.07711,
    rotors: 2,
    mass: 4.5,
    inertia: 0.019,
};

fn crank(cylinders: Vec<CrankCylinder>) -> Crankshaft {
    Crankshaft::new(SLIDER, MovingMasses::light(&SLIDER), cylinders).unwrap()
}

/// Intervals between firings in degrees and the order of the cylinders from the first.
fn firing(crank: Crankshaft) -> (Vec<f64>, Vec<usize>) {
    let m = Mechanism::Crank(crank);
    let mut fires: Vec<(f64, usize)> = (0..m.chambers()).map(|i| (m.fires(i), i + 1)).collect();
    fires.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = fires.len();
    let gaps = (0..n)
        .map(|k| (fires[(k + 1) % n].0 - fires[k].0).rem_euclid(2.0 * TAU))
        .map(|g| if n == 1 { 720.0 } else { g.to_degrees() })
        .collect();
    let first = fires.iter().position(|f| f.1 == 1).unwrap();
    let order = (0..n).map(|k| fires[(first + k) % n].1).collect();
    (gaps, order)
}

#[test]
fn piston_travel_and_its_rate_follow_the_slider_crank() {
    let m = crank(CrankCylinder::inline(&[0], 0.0));
    let (r, l) = (0.5 * SLIDER.stroke, SLIDER.rod);
    for k in 0..48 {
        let a = TAU * k as f64 / 24.0 + 0.01;
        let want = r + l - r * a.cos() - (l * l - (r * a.sin()).powi(2)).sqrt();
        assert!((m.travel(0, a) - want).abs() < 1e-12);
        let h = 1e-5;
        let rate = (m.linkage(0, a + h).height - m.linkage(0, a - h).height) / (2.0 * h);
        assert!((m.linkage(0, a).height_rate - rate).abs() < 1e-9);
    }
    assert!((m.travel(0, PI) - SLIDER.stroke).abs() < 1e-12);
}

#[test]
fn firing_intervals_and_orders_follow_from_the_crank_pins() {
    let even = |name: &str, cylinders: Vec<CrankCylinder>, gap: f64| {
        let (gaps, order) = firing(crank(cylinders));
        println!("{name}: {gaps:.1?} order {order:?}");
        assert!(
            gaps.iter().all(|g| (g - gap).abs() < 1e-6),
            "{name} {gaps:?}"
        );
        order
    };
    assert_eq!(even("four", layouts::inline_four(0.1), 180.0), [1, 3, 4, 2]);
    let six = even("six", layouts::inline_six(0.1), 120.0);
    assert_eq!(six, [1, 5, 3, 6, 2, 4]);
    even("flat four", layouts::flat_four(0.1), 180.0);
    even("cross-plane V8", layouts::cross_plane_v8(0.1), 90.0);
    even("flat-plane V8", layouts::flat_plane_v8(0.1), 90.0);
    even("V10", layouts::v10(0.1), 72.0);
    even("V12", layouts::v12(0.1), 60.0);
    let (gaps, _) = firing(crank(layouts::uneven_v6(0.1)));
    for pair in gaps.windows(2) {
        assert!((pair[0] + pair[1] - 240.0).abs() < 1e-6, "{gaps:?}");
        assert!((pair[0].min(pair[1]) - 90.0).abs() < 1e-6, "{gaps:?}");
    }
    let (_, side) = firing(crank(layouts::flat_plane_v8(0.1)));
    assert!(side.windows(2).all(|p| p[0] % 2 != p[1] % 2), "{side:?}");
    let (_, side) = firing(crank(layouts::cross_plane_v8(0.1)));
    assert!(side.windows(2).any(|p| p[0] % 2 == p[1] % 2), "{side:?}");
}

#[test]
fn radial_fires_every_other_cylinder_and_its_rods_keep_their_length() {
    let knuckle = 0.045;
    let m = crank(layouts::radial_nine(SLIDER.rod, knuckle));
    let (gaps, order) = firing(m.clone());
    println!("radial: {gaps:.2?} order {order:?}");
    assert_eq!(order, [1, 3, 5, 7, 9, 2, 4, 6, 8]);
    assert!((gaps.iter().sum::<f64>() - 720.0).abs() < 1e-9);
    let r = 0.5 * SLIDER.stroke;
    for (i, c) in m.cylinders().iter().enumerate().skip(1) {
        // Height from the tilt of the master rod, searched for its top.
        let height = |a: f64| {
            let tilt = (r * a.sin() / SLIDER.rod).asin();
            let turned = r * (a - c.bank).sin() - knuckle * tilt.sin();
            let rod = SLIDER.rod - knuckle;
            r * (a - c.bank).cos() + knuckle * tilt.cos() + (rod * rod - turned * turned).sqrt()
        };
        let near = (-4000..4000).map(|k| c.bank + k as f64 * 1e-4);
        let top = near
            .max_by(|a, b| height(*a).total_cmp(&height(*b)))
            .unwrap();
        let fires = Mechanism::Crank(m.clone()).fires(i);
        assert!(
            ((fires - top + PI).rem_euclid(TAU) - PI).abs() < 2e-4,
            "{i}: {fires} {top}"
        );
    }
    for k in 0..36 {
        let a = TAU * k as f64 / 36.0;
        let master = m.linkage(0, a);
        for (i, c) in m.cylinders().iter().enumerate().skip(1) {
            let l = m.linkage(i, a);
            let end = [l.height * c.bank.cos(), l.height * c.bank.sin()];
            let rod = (end[0] - l.big_end[0]).hypot(end[1] - l.big_end[1]);
            assert!((rod - (SLIDER.rod - knuckle)).abs() < 1e-12);
            let arm = (l.big_end[0] - master.big_end[0]).hypot(l.big_end[1] - master.big_end[1]);
            assert!((arm - knuckle).abs() < 1e-12);
            let h = 1e-5;
            let rate = (m.linkage(i, a + h).height - m.linkage(i, a - h).height) / (2.0 * h);
            assert!((l.height_rate - rate).abs() < 1e-8);
        }
    }
}

/// Amplitudes of the first and second order of a load over a shaft turn, for
/// the two directions across the shaft.
fn orders(load: impl Fn(f64) -> [f64; 2]) -> [[f64; 2]; 2] {
    const N: usize = 72;
    [1.0, 2.0].map(|order| {
        let mut sums = [[0.0; 2]; 2];
        for k in 0..N {
            let a = TAU * k as f64 / N as f64;
            let v = load(a);
            for axis in 0..2 {
                sums[axis][0] += v[axis] * (order * a).cos() * 2.0 / N as f64;
                sums[axis][1] += v[axis] * (order * a).sin() * 2.0 / N as f64;
            }
        }
        sums.map(|[c, s]| c.hypot(s))
    })
}

#[test]
fn free_forces_and_moments_match_the_known_balance_of_each_layout() {
    let masses = MovingMasses::light(&SLIDER);
    let mass = masses.piston + masses.rod_centre * masses.rod;
    let (r, lambda) = (0.5 * SLIDER.stroke, 0.5 * SLIDER.stroke / SLIDER.rod);
    let one = mass * r;
    let two = one * (lambda + lambda.powi(3) / 4.0 + 15.0 / 128.0 * lambda.powi(5));
    let pitch = 0.1;
    let run = |name: &str, cylinders| {
        let c = crank(cylinders);
        let force = orders(|a| c.shake(a).force).map(|f| f.map(|v| v / one));
        let moment = orders(|a| c.shake(a).moment).map(|f| f.map(|v| v / (one * pitch)));
        println!("{name}: force {force:.4?} moment {moment:.4?}");
        (force, moment)
    };
    let none = |v: [f64; 2]| v.iter().all(|x| x.abs() < 1e-6);
    let near = |a: f64, b: f64| (a - b).abs() < 2e-3 * b;
    let second = two / one;

    let (f, _) = run("single", CrankCylinder::inline(&[0], pitch));
    assert!(near(f[0][0], 1.0) && near(f[1][0], second));
    let (f, m) = run("four", layouts::inline_four(pitch));
    assert!(none(f[0]) && near(f[1][0], 4.0 * second) && none(m[0]) && none(m[1]));
    for (name, layout) in [
        ("six", layouts::inline_six(pitch)),
        ("V12", layouts::v12(pitch)),
    ] {
        let (f, m) = run(name, layout);
        assert!(
            none(f[0]) && none(f[1]) && none(m[0]) && none(m[1]),
            "{name}"
        );
    }
    let (f, m) = run("flat four", layouts::flat_four(pitch));
    assert!(none(f[0]) && none(f[1]) && none(m[0]) && m[1][1] > 0.1);
    let (f, _) = run("flat-plane V8", layouts::flat_plane_v8(pitch));
    assert!(none(f[0]) && f[1][0] < 1e-6 && near(f[1][1], 4.0 * SQRT_2 * second));
    let (f, m) = run("cross-plane V8", layouts::cross_plane_v8(pitch));
    assert!(none(f[0]) && none(f[1]) && none(m[1]));
    assert!(near(m[0][0], 10.0_f64.sqrt()) && near(m[0][1], 10.0_f64.sqrt()));
}

/// Area of a closed polygon.
fn area(points: &[[f64; 2]]) -> f64 {
    let n = points.len();
    let sum: f64 = (0..n)
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            a[0] * b[1] - a[1] * b[0]
        })
        .sum();
    0.5 * sum.abs()
}

#[test]
fn rotary_chamber_volume_is_the_area_between_housing_and_rotor() {
    let m = Mechanism::Rotary(ROTARY);
    let between = |angle: f64| {
        const N: usize = 4000;
        let from = angle / 3.0 - PI / 3.0;
        let mut points: Vec<_> = (0..=N)
            .map(|i| ROTARY.housing(from + TAU / 3.0 * i as f64 / N as f64))
            .collect();
        for (k, end) in [(0, points[0]), (1, points[N])] {
            let corner = ROTARY.corner(k, angle);
            assert!((corner[0] - end[0]).hypot(corner[1] - end[1]) < 1e-12);
            let centre = ROTARY.centre(angle);
            let arm = (corner[0] - centre[0]).hypot(corner[1] - centre[1]);
            assert!((arm - ROTARY.radius).abs() < 1e-12);
        }
        points.dedup();
        area(&points) * ROTARY.width
    };
    let least = between(0.0);
    let swept = between(1.5 * PI) - least;
    println!(
        "rotary: swept {:.2} cc, closed form {:.2} cc, published 662.5 cc",
        swept * 1e6,
        ROTARY.displacement() * 1e6
    );
    assert!((swept / ROTARY.displacement() - 1.0).abs() < 1e-5);
    assert!((swept / 662.5e-6 - 1.0).abs() < 5e-3);
    for k in 0..54 {
        let a = 3.0 * TAU * k as f64 / 54.0;
        let [volume, rate] = m.swept(0, a);
        assert!(
            (volume - (between(a) - least)).abs() < 1e-5 * swept,
            "at {a}"
        );
        let h = 1e-4;
        let slope = (m.swept(0, a + h)[0] - m.swept(0, a - h)[0]) / (2.0 * h);
        assert!((rate - slope).abs() < 1e-6 * swept);
    }
}

#[test]
fn every_rotor_fires_once_in_a_shaft_turn_and_the_rotors_take_turns() {
    let m = Mechanism::Rotary(ROTARY);
    let mut fires: Vec<f64> = (0..6).map(|i| m.fires(i).to_degrees()).collect();
    fires.sort_by(f64::total_cmp);
    println!("rotary fires at {fires:.1?}");
    for (k, f) in fires.iter().enumerate() {
        assert!((f - 180.0 * k as f64).abs() < 1e-9);
    }
    assert!((m.fires(1) - m.fires(0) - TAU).abs() < 1e-12);
}

#[test]
fn inertia_at_the_shaft_is_the_kinetic_energy_of_the_moving_parts() {
    let m = MovingMasses::light(&SLIDER);
    let c = crank(CrankCylinder::inline(&[0], 0.0));
    let (r, l) = (0.5 * SLIDER.stroke, SLIDER.rod);
    let quarter = 0.5 * PI;
    let level = m.piston * r * r + m.rod * r * r;
    assert!((c.inertia(quarter) / level - 1.0).abs() < 1e-12);
    let turn = r / l;
    let share = 1.0 - m.rod_centre;
    let top = m.rod * (share * r).powi(2) + m.rod_inertia * turn * turn;
    assert!((c.inertia(0.0) / top - 1.0).abs() < 1e-12);
    let rotor = Mechanism::Rotary(ROTARY).inertia(1.0);
    let want = 2.0 * (4.5 * 0.01542 * 0.01542 + 0.019 / 9.0);
    assert!((rotor / want - 1.0).abs() < 1e-12);
}

#[test]
fn impossible_mechanisms_are_refused() {
    let short = Slider {
        rod: 0.04,
        ..SLIDER
    };
    let single = CrankCylinder::inline(&[0], 0.0);
    assert!(Crankshaft::new(short, MovingMasses::default(), single.clone()).is_err());
    assert!(Crankshaft::new(SLIDER, MovingMasses::default(), Vec::new()).is_err());
    let late = CrankCylinder {
        turn: 1,
        ..single[0]
    };
    assert!(Crankshaft::with_strokes(SLIDER, MovingMasses::default(), vec![late], 2).is_err());
    let hung = CrankCylinder {
        big_end: BigEnd::Knuckle {
            master: 0,
            radius: 0.03,
            angle: 0.0,
            rod: 0.1,
        },
        ..single[0]
    };
    assert!(Crankshaft::new(SLIDER, MovingMasses::default(), vec![hung]).is_err());
}
