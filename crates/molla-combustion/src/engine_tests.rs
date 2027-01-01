use super::*;
use crate::burn::{SparkTiming, Wiebe};
use crate::flow::Opening;
use crate::gas::Species;
use crate::mechanism::{CrankCylinder, Crankshaft, MovingMasses, Slider};
use crate::wall::HeatTransfer;

/// One closed cylinder without heat loss, leaks or friction, of ideal gas with
/// constant heat capacities.
fn ideal(compression: Real, gamma: Real, resolution: Real) -> CombustionEngine {
    let slider = Slider {
        bore: 0.08,
        stroke: 0.09,
        rod: 0.15,
    };
    let single = CrankCylinder::inline(&[0], 0.0);
    let crank = Crankshaft::new(slider, MovingMasses::default(), single).unwrap();
    let mut engine = CombustionEngine::petrol(crank);
    engine.compression = compression;
    for passage in [&mut engine.intake, &mut engine.exhaust] {
        passage.opening = Opening::Poppet {
            lift: 0.0,
            diameter: 0.03,
            count: 1,
        };
    }
    engine.gas.species = [Species::constant(287.0, gamma); 3];
    engine.gas.dissociation = None;
    engine.gas.latent = 0.0;
    engine.wall.law = HeatTransfer::Adiabatic;
    engine.friction = Friction::NONE;
    engine.leak = 0.0;
    engine.resolution = resolution;
    engine
}

const SPEED: Real = 200.0;

/// Turns the shaft from bottom dead centre by `turn` at `speed`.
fn from_bottom(
    engine: &CombustionEngine,
    controls: Controls,
    turn: Real,
    speed: Real,
) -> EngineState {
    let mut state = EngineState::at(engine, -PI);
    engine.advance(&mut state, controls, speed, turn / speed);
    state
}

#[test]
fn motored_compression_follows_the_isentrope_and_converges_at_second_order() {
    let (r, gamma): (Real, Real) = (17.0, 1.4);
    let error = |degrees: Real| {
        let engine = ideal(r, gamma, degrees.to_radians());
        let state = from_bottom(&engine, Controls::MOTORED, PI, 25.0 * SPEED);
        let gas = &state.chambers[0].gas;
        let pressure = gas.pressure() / engine.ambient.pressure / r.powf(gamma) - 1.0;
        let heat = gas.temperature() / engine.ambient.temperature / r.powf(gamma - 1.0) - 1.0;
        println!("step {degrees} deg: pressure {pressure:.2e}, temperature {heat:.2e}");
        assert!((pressure - heat).abs() < 1e-9);
        pressure.abs()
    };
    let errors = [2.0, 1.0, 0.5].map(error);
    assert!(errors[2] < 1e-4, "{errors:?}");
    for pair in errors.windows(2) {
        let order = (pair[0] / pair[1]).log2();
        assert!((1.7..2.4).contains(&order), "order {order}");
    }
}

#[test]
fn quick_burning_at_top_dead_centre_gives_the_otto_efficiency() {
    let (r, gamma): (Real, Real) = (10.0, 1.4);
    let otto = 1.0 - r.powf(1.0 - gamma);
    let mut losses = Vec::new();
    for degrees in [24.0, 12.0, 6.0, 3.0] {
        let duration = Real::to_radians(degrees);
        let mut engine = ideal(r, gamma, duration / 60.0);
        engine.charge = Charge::Spark(Spark {
            timing: SparkTiming::Start(-0.5 * duration),
            wiebe: Wiebe { a: 5.0, m: 2.0 },
            duration,
            reference: SPEED,
            exponent: 0.0,
            thinning: 0.0,
            excess_air: 1.0,
            completeness: 1.0,
        });
        let state = from_bottom(&engine, Controls::throttle(1.0), TAU, SPEED);
        let heat = state.chambers[0].fuel()[1] * engine.gas.heating;
        let efficiency = state.tally.work / heat;
        println!("burning over {degrees} deg: efficiency {efficiency:.5}, Otto {otto:.5}");
        losses.push(otto - efficiency);
    }
    assert!(
        losses.windows(2).all(|l| l[1] < 0.35 * l[0] && l[1] > 0.0),
        "{losses:?}"
    );
    assert!(losses[3] < 1e-3 * otto, "{losses:?}");
}

#[test]
fn burning_at_constant_pressure_gives_the_diesel_efficiency() {
    let (r, gamma, cutoff): (Real, Real, Real) = (18.0, 1.4, 2.0);
    let ideal_efficiency =
        1.0 - r.powf(1.0 - gamma) * (cutoff.powf(gamma) - 1.0) / (gamma * (cutoff - 1.0));
    let engine = ideal(r, gamma, 0.1_f64.to_radians());
    let mut state = from_bottom(&engine, Controls::MOTORED, PI, SPEED);
    let top = state.chambers[0].gas;
    let h = 0.1_f64.to_radians() / SPEED;
    let mut fuel = 0.0;
    while state.angle < PI - 1e-9 {
        let now = state.chambers[0].gas;
        let next = engine
            .chamber_size(0, state.angle + SPEED * h)
            .min(cutoff * top.size);
        let heat = gamma / (gamma - 1.0) * top.pressure() * (next - now.size).max(0.0);
        let burnt = heat / engine.gas.heating;
        fuel += burnt;
        engine.flow(
            &mut state,
            1.0,
            false,
            SPEED,
            h,
            &[Feed {
                injected: 0.0,
                burnt,
            }],
        );
        let gas = &state.chambers[0].gas;
        if gas.size < cutoff * top.size {
            assert!((gas.pressure() / top.pressure() - 1.0).abs() < 1e-3);
        }
    }
    let efficiency = state.tally.work / (fuel * engine.gas.heating);
    println!("constant pressure: efficiency {efficiency:.5}, Diesel {ideal_efficiency:.5}");
    assert!((efficiency / ideal_efficiency - 1.0).abs() < 1e-3);
}
