//! A restored engine goes on as the one it was saved from, bit for bit.

use molla_combustion::{
    CombustionEngine, Controls, CrankCylinder, Crankshaft, EngineState, MovingMasses, Slider, Waves,
};

fn crank(count: usize) -> Crankshaft {
    let slider = Slider {
        bore: 0.105,
        stroke: 0.125,
        rod: 0.205,
    };
    let order: Vec<usize> = (0..count).collect();
    let cylinders = CrankCylinder::inline(&order, 0.127);
    Crankshaft::new(slider, MovingMasses::heavy(&slider), cylinders).unwrap()
}

#[test]
fn a_restored_engine_goes_on_bit_for_bit() {
    let engines = [
        CombustionEngine::petrol(crank(2)),
        CombustionEngine::diesel(crank(2)).with_waves(Waves::default()),
    ];
    for engine in engines {
        let mut state = EngineState::resting(&engine);
        state.record = Some(Vec::new());
        let (h, controls) = (1e-3, Controls::throttle(0.7));
        let run = |state: &mut EngineState, steps: usize| {
            (0..steps)
                .map(|_| engine.advance(state, controls, 150.0, h).torque.to_bits())
                .collect::<Vec<_>>()
        };
        run(&mut state, 400);
        // Steps of a few milliseconds reach every phase of the cycle, fires and flames included.
        for _ in 0..24 {
            let mut other = engine.restore(&state.save()).unwrap();
            assert_eq!(other, state);
            assert_eq!(run(&mut other, 100), run(&mut state.clone(), 100));
            run(&mut state, 7);
        }
    }
}

#[test]
fn a_state_of_another_engine_or_a_damaged_one_is_refused() {
    let [two, three] = [2, 3].map(|n| CombustionEngine::diesel(crank(n)));
    let saved = EngineState::resting(&two).save();
    assert!(three.restore(&saved).is_err());
    assert!(two.restore(&saved[..saved.len() - 1]).is_err());
    let longer = [&saved[..], &[0]].concat();
    assert!(two.restore(&longer).is_err());
    assert!(two.restore(&saved).is_ok());
}
