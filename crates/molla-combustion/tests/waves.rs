//! Engines whose exhaust pipes carry waves.

use molla_combustion::*;
use std::f64::consts::TAU;

fn petrol(waves: Option<Waves>) -> CombustionEngine {
    let slider = Slider {
        bore: 0.086,
        stroke: 0.086,
        rod: 0.143,
    };
    let masses = MovingMasses::light(&slider);
    let cylinder = CrankCylinder::inline(&[0], 0.0);
    let engine = CombustionEngine::petrol(Crankshaft::new(slider, masses, cylinder).unwrap());
    match waves {
        Some(waves) => engine.with_waves(waves),
        None => engine,
    }
}

/// Air drawn in a cycle at full throttle, kg, and torque, N·m.
fn filling(engine: &CombustionEngine, rpm: f64) -> [f64; 2] {
    let speed = CombustionEngine::from_rpm(rpm);
    let mut state = EngineState::resting(engine);
    let o = engine.hold_from(&mut state, Controls::throttle(1.0), speed, 20);
    [o.cycle.intake_mass, o.torque]
}

#[test]
fn the_tail_pipe_of_an_engine_sounds_longer_than_it_is() {
    let waves = Waves {
        friction: 0.0,
        ..Default::default()
    };
    let engine = petrol(Some(waves));
    let state = EngineState::resting(&engine);
    let mut duct = state.ducts.last().unwrap().clone();
    let still = state.collectors[0];
    let closed = duct::Edge::Flow(Contents::default());
    let h = 2e-5;
    let mut heard = Vec::new();
    for i in 0..12_000 {
        let puff = if i < 10 { 2e-3 } else { 0.0 };
        let flow = still.contents.outflow(puff, still.pressure(), still.size);
        let start = if i < 10 {
            duct::Edge::Flow(flow)
        } else {
            closed
        };
        duct.advance(&engine.gas, &waves, [start, duct::Edge::Open(&still)], h);
        heard.push(duct.pressures().next().unwrap() - still.pressure());
    }
    // Strongest tone between 50 and 65 Hz.
    let power = |f: f64| {
        let n = heard.len() as f64;
        let parts = heard.iter().enumerate().map(|(i, v)| {
            let (s, c) = (TAU * f * h * i as f64).sin_cos();
            let window = 0.5 - 0.5 * (TAU * i as f64 / n).cos();
            [window * v * c, window * v * s]
        });
        let [a, b] = parts.fold([0.0; 2], |sum, p| [sum[0] + p[0], sum[1] + p[1]]);
        a * a + b * b
    };
    let tones = (0..=1500).map(|i| 50.0 + 0.01 * f64::from(i));
    let got = tones
        .max_by(|a, b| power(*a).total_cmp(&power(*b)))
        .unwrap();
    let t = &still.thermo;
    let sound = (t.gamma * t.r * t.temperature).sqrt();
    let radius = (engine.manifolds.outlet / std::f64::consts::PI).sqrt();
    let want = sound / (4.0 * (waves.tail + 0.6133 * radius));
    println!(
        "{got:.3} Hz for {want:.3} Hz, {:.3} Hz without the air at the mouth",
        sound / (4.0 * waves.tail)
    );
    assert!((got / want - 1.0).abs() < 0.002);
}

#[test]
fn waves_change_the_filling_with_the_speed_and_not_with_the_cells() {
    let fine = Waves {
        cell: 0.02,
        ..Default::default()
    };
    let engines = [None, Some(Waves::default()), Some(fine)].map(petrol);
    let mut gains = Vec::new();
    for rpm in [2500.0, 5000.0] {
        let [plain, waving, finer] = engines.each_ref().map(|e| filling(e, rpm));
        let gain = waving[0] / plain[0] - 1.0;
        println!("{rpm}: air {:.2} % with waves", 100.0 * gain);
        gains.push(gain);
        for k in 0..2 {
            assert!((waving[k] / finer[k] - 1.0).abs() < 0.005);
        }
    }
    assert!(gains[0] > 0.005 && gains[1] < -0.03);
}
