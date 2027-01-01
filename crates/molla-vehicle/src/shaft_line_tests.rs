use crate::driveline::WheelShaft;
use crate::shaft_line::{ShaftLine, ShaftStage, StageKind};
use molla_math::Real;
use std::f64::consts::FRAC_PI_2;

const DT: Real = 1.0 / 960.0;

fn stage(kind: StageKind) -> ShaftStage {
    ShaftStage {
        kind,
        efficiency: 0.97,
        inertia: 0.05,
        stiffness: 2e4,
        damping: 5.0,
    }
}

fn joint(bend: Real, phase: Real) -> ShaftStage {
    ShaftStage {
        efficiency: 1.0,
        ..stage(StageKind::Universal { bend, phase })
    }
}

fn tiller() -> ShaftLine {
    ShaftLine::new(vec![
        joint(0.3, 0.0),
        joint(0.3, FRAC_PI_2),
        stage(StageKind::Gear { ratio: -1.35 }),
        stage(StageKind::Chain { ratio: 1.82 }),
    ])
    .unwrap()
}

/// Moves the tool under `torque` from the line and its own load.
fn turn(tool: &mut WheelShaft, torque: Real) {
    tool.speed += DT * (torque + tool.load) / tool.inertia;
}

#[test]
fn a_minute_of_changing_load_loses_no_energy_unseen() {
    let line = tiller();
    let mut state = line.turning(56.5);
    let mut tool = WheelShaft {
        speed: state[3].speed[1],
        inertia: 6.0,
        load: 0.0,
    };
    let stored = |state: &[_], tool: &WheelShaft| {
        line.energy(state) + 0.5 * tool.inertia * tool.speed * tool.speed
    };
    let start = stored(&state, &tool);
    let (mut given, mut worked, mut lost, mut passed) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..(60.0 / DT) as usize {
        let t = i as Real * DT;
        let torque = 400.0 + 900.0 * (0.7 * t).sin();
        tool.load = -80.0 * tool.speed + 700.0 * (9.0 * t).sin();
        let before = tool.speed;
        let out = line.step(&mut state, torque, &tool, DT);
        turn(&mut tool, out);
        given += DT * torque * state[0].speed[0];
        worked -= DT * tool.load * 0.5 * (before + tool.speed);
        lost += DT * state.iter().flat_map(|s| s.loss).sum::<Real>();
        passed += DT * (torque * state[0].speed[0]).abs();
    }
    let gap = given - worked - lost - (stored(&state, &tool) - start);
    assert!(passed > 1e5 && lost > 0.0);
    assert!(
        gap.abs() < 1e-6 * passed,
        "{gap} J of {passed} J are missing"
    );
}

#[test]
fn a_bent_joint_turns_as_unevenly_as_its_formula() {
    let bend: Real = 0.5;
    let line = ShaftLine::new(vec![joint(bend, 0.0)]).unwrap();
    let mut state = line.turning(20.0);
    let mut tool = WheelShaft {
        speed: state[0].speed[1],
        inertia: 1e-3,
        load: 0.0,
    };
    let mut worst: Real = 0.0;
    for _ in 0..2000 {
        let out = line.step(&mut state, 0.0, &tool, DT);
        turn(&mut tool, out);
        let [a, b] = state[0].angle;
        // tan(a) = cos(bend) tan(b), as the angle between the two directions.
        let (x, y) = (a.cos(), a.sin() / bend.cos());
        worst = worst.max((x * b.sin() - y * b.cos()).abs() / x.hypot(y));
    }
    assert!(state[0].angle[0] > 30.0);
    assert!(worst < 2e-3, "off by {worst} rad");
}

#[test]
fn a_second_equal_joint_makes_the_turning_even_again() {
    let swing = |phase| {
        let line = ShaftLine::new(vec![joint(0.5, 0.0), joint(0.5, phase)]).unwrap();
        let state = line.turning(20.0);
        let mut state = state;
        let mut tool = WheelShaft {
            speed: state[1].speed[1],
            inertia: 1e-3,
            load: 0.0,
        };
        let mut range = [Real::MAX, Real::MIN];
        for i in 0..4000 {
            let out = line.step(&mut state, 0.0, &tool, DT);
            turn(&mut tool, out);
            let ratio = state[1].speed[1] / state[0].speed[0];
            if i > 1000 {
                range = [range[0].min(ratio), range[1].max(ratio)];
            }
        }
        range[1] - range[0]
    };
    assert!(swing(FRAC_PI_2) < 5e-3, "{}", swing(FRAC_PI_2));
    assert!(swing(0.0) > 0.4);
}

#[test]
fn gears_multiply_torque_and_lose_only_while_they_turn() {
    let gear = stage(StageKind::Gear { ratio: 3.0 });
    let line = ShaftLine::new(vec![gear]).unwrap();
    let ends = |speed: Real, torque: Real| {
        let mut state = line.turning(speed);
        let mut tool = WheelShaft {
            speed: speed / 3.0,
            inertia: 1e6,
            load: 0.0,
        };
        for _ in 0..4000 {
            let out = line.step(&mut state, torque, &tool, DT);
            tool.load = -out;
        }
        state[0].torque
    };
    for (speed, torque, share) in [
        (60.0, 100.0, 0.97),
        (60.0, -100.0, 1.0 / 0.97),
        (0.0, 100.0, 1.0),
    ] {
        let [taken, given] = ends(speed, torque);
        assert!((taken - torque).abs() < 1e-3 * torque.abs(), "{taken}");
        assert!(
            (given / taken - 3.0 * share).abs() < 3e-3,
            "{}",
            given / taken
        );
    }
}

#[test]
fn the_driveline_sees_the_shaft_the_line_becomes() {
    let line = tiller();
    let mut state = line.turning(50.0);
    let mut tool = WheelShaft {
        speed: state[3].speed[1],
        inertia: 4.0,
        load: -900.0,
    };
    for i in 0..200 {
        let torque = 500.0 + 10.0 * Real::from(i);
        let seen = line.as_shaft(&state, &tool, DT);
        let out = line.step(&mut state, torque, &tool, DT);
        turn(&mut tool, out);
        let speed = seen.speed + DT * (torque + seen.load) / seen.inertia;
        assert!((speed - state[0].input_speed()).abs() < 1e-9 * speed.abs().max(1.0));
    }
}

#[test]
fn a_shaft_a_thousand_times_stiffer_needs_no_smaller_step() {
    let mut stiff = stage(StageKind::Gear { ratio: 2.0 });
    (stiff.stiffness, stiff.inertia, stiff.damping) = (2e7, 1e-3, 50.0);
    let line = ShaftLine::new(vec![stiff; 4]).unwrap();
    let mut state = line.turning(100.0);
    let mut tool = WheelShaft {
        speed: 100.0 / 16.0,
        inertia: 5.0,
        load: 0.0,
    };
    for _ in 0..5000 {
        tool.load = -100.0 * tool.speed;
        let out = line.step(&mut state, 50.0, &tool, DT);
        turn(&mut tool, out);
        assert!(state.iter().all(|s| s.input_speed().abs() < 200.0));
    }
    assert!((state[0].speed[0] / tool.speed - 16.0).abs() < 1e-2);
}

#[test]
fn a_stage_that_cannot_turn_is_refused() {
    let bad = |change: fn(&mut ShaftStage)| {
        let mut s = stage(StageKind::Gear { ratio: 2.0 });
        change(&mut s);
        ShaftLine::new(vec![s]).is_err()
    };
    assert!(bad(|s| s.kind = StageKind::Gear { ratio: 0.0 }));
    assert!(bad(|s| s.kind = StageKind::Chain { ratio: -1.0 }));
    assert!(bad(|s| s.kind = StageKind::Universal {
        bend: 1.5,
        phase: 0.0
    }));
    assert!(bad(|s| s.efficiency = 0.0));
    assert!(bad(|s| s.stiffness = 0.0));
    assert!(ShaftLine::new(Vec::new()).is_err());
}
