//! Rotor of the wind tunnel test NREL/TP-500-29955 (Hand and others, 2001): two blades, 10.058 m
//! across, 72 turns a minute, tip pitch of 3 degrees.

use molla_math::{Real, Vec3};
use molla_wind::rotor::{Polar, Station, Turbine, TurbineLoads, TurbinePose};

/// Radius (m), chord (m) and twist (degrees), table A-1.
const BLADE: [[Real; 3]; 21] = [
    [1.2575, 0.737, 20.04],
    [1.343, 0.728, 18.074],
    [1.51, 0.711, 14.292],
    [1.648, 0.697, 11.909],
    [1.952, 0.666, 7.979],
    [2.257, 0.636, 5.308],
    [2.343, 0.627, 4.715],
    [2.562, 0.605, 3.425],
    [2.867, 0.574, 2.083],
    [3.172, 0.543, 1.15],
    [3.185, 0.542, 1.115],
    [3.476, 0.512, 0.494],
    [3.781, 0.482, -0.015],
    [4.023, 0.457, -0.381],
    [4.086, 0.451, -0.475],
    [4.391, 0.42, -0.92],
    [4.696, 0.389, -1.352],
    [4.78, 0.381, -1.469],
    [5.0, 0.358, -1.775],
    [5.305, 0.328, -2.191],
    [5.532, 0.305, -2.5],
];

/// Angle (degrees), lift and drag of the blade section at a Reynolds number of a million, table A-7.
const PROFILE: [[Real; 3]; 29] = [
    [-20.1, -0.55, 0.2983],
    [-18.2, -0.65, 0.2955],
    [-16.2, -0.80, 0.1826],
    [-14.1, -0.79, 0.0793],
    [-12.1, -0.70, 0.0547],
    [-10.2, -0.63, 0.0750],
    [-8.2, -0.58, 0.0266],
    [-6.2, -0.61, 0.0193],
    [-4.1, -0.40, 0.0127],
    [-2.1, -0.16, 0.0090],
    [0.0, 0.07, 0.0085],
    [2.1, 0.30, 0.0088],
    [4.1, 0.55, 0.0088],
    [6.1, 0.79, 0.0090],
    [8.2, 0.90, 0.0167],
    [10.1, 0.94, 0.0487],
    [11.2, 0.93, 0.0236],
    [12.2, 0.97, 0.0368],
    [13.3, 1.00, 0.0551],
    [14.2, 1.02, 0.0618],
    [15.2, 1.03, 0.0705],
    [16.2, 1.01, 0.0880],
    [17.2, 0.95, 0.1043],
    [18.1, 0.90, 0.1325],
    [19.2, 0.78, 0.3474],
    [20.0, 0.67, 0.3211],
    [22.1, 0.70, 0.3699],
    [24.0, 0.77, 0.4348],
    [26.1, 0.91, 0.5356],
];

const TURN: Real = 72.0 * std::f64::consts::TAU / 60.0;

fn turbine() -> Turbine {
    let stations = BLADE.map(|[radius, chord, twist]| Station {
        radius,
        chord,
        twist: twist.to_radians(),
    });
    let turbine = Turbine {
        blades: 2,
        hub: 0.508,
        tip: 5.029,
        stations: stations.to_vec(),
        polar: Polar::from_degrees(&PROFILE).unwrap(),
        sections: 40,
    };
    turbine.validate().unwrap();
    turbine
}

/// Loads in an even wind, the pitch measured at the tip.
fn loads(wind: Real, speed: Real, pitch: Real) -> TurbineLoads {
    let turbine = turbine();
    let tip = turbine.section(turbine.tip).twist;
    let pose = TurbinePose {
        centre: Vec3::ZERO,
        axis: Vec3::X,
        blade: Vec3::Y,
        speed,
        pitch: pitch.to_radians() - tip,
    };
    turbine.loads(&pose, 1.225, |_| Vec3::X * wind)
}

#[test]
fn the_torque_at_7_metres_a_second_is_the_measured_one() {
    // The limit was written down before the measured value was read.
    let torque = loads(7.0, TURN, 3.0).torque;
    println!("{torque:.1} N m, measured 800.7");
    assert!((torque / 800.74 - 1.0).abs() < 0.10);
}

#[test]
fn the_torque_at_10_metres_a_second_is_the_measured_one() {
    // Read from figure 8 of NREL/TP-500-29494, to about 10 N m. Limit set before it was found.
    let torque = loads(10.0, TURN, 3.0).torque;
    println!("{torque:.1} N m, measured 1345");
    assert!((torque / 1345.0 - 1.0).abs() < 0.20);
}

#[test]
fn deep_stall_is_beyond_the_sections() {
    let deep = loads(15.0, TURN, 3.0);
    println!(
        "{:.1} N m, measured 1163.8, stalled {:.2}",
        deep.torque, deep.stalled
    );
    assert!(deep.stalled > 0.5 && loads(7.0, TURN, 3.0).stalled < 0.1);
}

#[test]
fn torque_and_thrust_are_those_of_an_independent_program() {
    // The same equations in Python, molla-work/electric/rotor/bem.py.
    for (wind, torque, thrust) in [
        (5.0, 269.2, 598.0),
        (7.0, 765.4, 1131.0),
        (10.0, 1290.3, 1470.0),
    ] {
        let found = loads(wind, TURN, 3.0);
        println!("{wind} m/s: {:.1} N m, {:.0} N", found.torque, found.thrust);
        assert!((found.torque / torque - 1.0).abs() < 0.005);
        assert!((found.thrust / thrust - 1.0).abs() < 0.005);
    }
}

#[test]
fn a_heavily_loaded_rotor_follows_the_corrected_momentum() {
    // The same Python program at 120 turns a minute; without Buhl's correction 73.6 and 860.7.
    let found = loads(5.0, 120.0 * std::f64::consts::TAU / 60.0, 0.0);
    println!("{:.2} N m, {:.1} N", found.torque, found.thrust);
    assert!((found.torque / 88.31 - 1.0).abs() < 0.005);
    assert!((found.thrust / 920.34 - 1.0).abs() < 0.005);
}

#[test]
fn no_rotor_takes_more_than_betz_allows() {
    let mut best: Real = 0.0;
    for wind in [3.0, 6.0, 9.0, 14.0, 25.0] {
        for ratio in 1..=12 {
            for pitch in [-5.0, 0.0, 3.0, 10.0, 40.0, 90.0] {
                let speed = f64::from(ratio) * wind / 5.029;
                let found = loads(wind, speed, pitch);
                assert!(found.torque.is_finite() && found.thrust.is_finite());
                best = best.max(found.torque * speed / found.wind);
                // The air cannot lose less than the shaft gains.
                assert!(found.torque * speed <= found.thrust.abs() * wind * 1.0001);
            }
        }
    }
    println!("largest share {best:.3}");
    assert!(best > 0.3 && best < 16.0 / 27.0);
}

#[test]
fn feathered_blades_hardly_push_and_an_even_wind_knows_no_angle() {
    let (work, feathered) = (loads(9.0, TURN, 3.0), loads(9.0, 1.0, 88.0));
    assert!(
        feathered.thrust.abs() < 0.2 * work.thrust,
        "{}",
        feathered.thrust
    );
    let turbine = turbine();
    let at = |angle: Real| TurbinePose {
        centre: Vec3::new(3.0, 20.0, -4.0),
        axis: Vec3::X,
        blade: Vec3::Y * angle.cos() + Vec3::Z * angle.sin(),
        speed: TURN,
        pitch: 0.08,
    };
    let [a, b] = [0.0, 1.1].map(|t| turbine.loads(&at(t), 1.225, |_| Vec3::X * 8.0));
    assert!((a.torque / b.torque - 1.0).abs() < 1e-9);
    // Every force stands at its place, and together they are the loads.
    let turning: Real = (b.forces.iter())
        .map(|[p, f]| (*p - at(1.1).centre).cross(*f).x)
        .sum();
    let push: Real = b.forces.iter().map(|[_, f]| f.x).sum();
    assert!((turning / b.torque - 1.0).abs() < 1e-9 && (push / b.thrust - 1.0).abs() < 1e-9);
}
