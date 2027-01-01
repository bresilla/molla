//! Cost and error of engines stepped live, on one thread.
//!
//! The first table times calls that each advance an engine by one millisecond.
//! Its rows "waves" take steps of 1.5 degrees with waves in the exhaust pipes.
//! Every run is repeated from the same state: "slowest" is the largest over the
//! steps of the fastest repetition of each step, "worst seen" the largest time
//! of any call. The second table coarsens the internal steps, the third calls the
//! engine less often.
//!
//! ```bash
//! cargo bench -p molla-combustion --bench bench_live
//! ```

use molla_combustion::{
    CombustionEngine, Controls, CrankCylinder, Crankshaft, EngineState, MovingMasses, Rotary,
    Slider, Waves, layouts,
};
use std::hint::black_box;

const STEP: f64 = 1e-3;
const STEPS: usize = 2000;
const REPEATS: usize = 7;

fn petrol(cylinders: Vec<CrankCylinder>) -> CombustionEngine {
    let slider = Slider {
        bore: 0.086,
        stroke: 0.086,
        rod: 0.143,
    };
    let crank = Crankshaft::new(slider, MovingMasses::light(&slider), cylinders);
    CombustionEngine::petrol(crank.expect("crankshaft"))
}

fn engines() -> Vec<(&'static str, CombustionEngine)> {
    let rotary = Rotary {
        eccentricity: 0.01542,
        radius: 0.10704,
        width: 0.07711,
        rotors: 1,
        mass: 4.5,
        inertia: 0.019,
    };
    vec![
        ("1 cylinder", petrol(CrankCylinder::inline(&[0], 0.096))),
        ("4 cylinders", petrol(layouts::inline_four(0.096))),
        ("8 cylinders", petrol(layouts::cross_plane_v8(0.096))),
        ("12 cylinders", petrol(layouts::v12(0.096))),
        ("rotary, 1 rotor", CombustionEngine::rotary(rotary)),
    ]
}

/// Processor time this thread has used, µs. It stands still while another program runs.
fn used() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid place for the result.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    1e6 * t.tv_sec as f64 + 1e-3 * t.tv_nsec as f64
}

/// Median, slowest and worst seen processor time of a one-millisecond step, µs.
fn time_steps(engine: &CombustionEngine, throttle: f64, speed: f64) -> [f64; 3] {
    let mut start = EngineState::resting(engine);
    let controls = Controls::throttle(throttle);
    for _ in 0..STEPS {
        engine.advance(&mut start, controls, speed, STEP);
    }
    let mut best = vec![f64::INFINITY; STEPS];
    let mut worst = 0.0_f64;
    for _ in 0..REPEATS {
        let mut state = start.clone();
        for best in &mut best {
            let clock = used();
            black_box(engine.advance(&mut state, controls, speed, STEP));
            let spent = used() - clock;
            *best = best.min(spent);
            worst = worst.max(spent);
        }
    }
    best.sort_by(f64::total_cmp);
    [best[STEPS / 2], best[STEPS - 1], worst]
}

/// Speed and mean torque in tenths of a second of a loaded engine whose
/// throttle opens and closes again, called `rate` times a second. The shaft is
/// turned by the engine, or by the caller with the torque of every call.
fn blip(engine: &CombustionEngine, rate: usize, own: bool) -> Vec<[f64; 2]> {
    let h = 1.0 / rate as f64;
    let mut state = EngineState::resting(engine);
    let mut speed = 1.5 * engine.idle;
    let brake = 0.5 * engine.hold(Controls::throttle(1.0), 300.0, 12).torque / (300.0 * 300.0);
    let load = |w: f64| brake * w * w;
    let mut out = Vec::new();
    for part in 0..30 {
        let throttle = if (5..18).contains(&part) { 1.0 } else { 0.1 };
        let controls = Controls::throttle(throttle);
        let mut torque = 0.0;
        for _ in 0..rate / 10 {
            let mean = if own {
                engine.drive(&mut state, controls, &mut speed, load, 0.0, h)
            } else {
                let step = engine.advance(&mut state, controls, speed, h);
                speed += h * (step.torque - load(speed)) / step.inertia;
                step.torque
            };
            torque += 10.0 * h * mean;
        }
        out.push([speed, torque]);
    }
    out
}

/// Largest difference of speed, and of torque over the largest torque, and the
/// difference of the mean torque over the whole run, in percent. A window of a
/// tenth of a second holds few firings of a small engine, so that a firing at
/// its edge changes the second number, not the third.
fn apart(run: &[[f64; 2]], fine: &[[f64; 2]]) -> [f64; 3] {
    let most = fine.iter().fold(0.0_f64, |m, p| m.max(p[1].abs()));
    let mean = |run: &[[f64; 2]]| run.iter().map(|p| p[1]).sum::<f64>();
    let mut off = [0.0, 0.0, 100.0 * (mean(run) / mean(fine) - 1.0).abs()];
    for (a, b) in run.iter().zip(fine) {
        off[0] = f64::max(off[0], 100.0 * (a[0] / b[0] - 1.0).abs());
        off[1] = f64::max(off[1], 100.0 * (a[1] - b[1]).abs() / most);
    }
    off
}

/// Peak pressure, work of a cycle and mean torque at full load and a fixed speed.
fn cycle(engine: &CombustionEngine, speed: f64) -> [f64; 3] {
    let o = engine.hold(Controls::throttle(1.0), speed, 30);
    [o.peak, o.cycle.work, o.torque]
}

fn rpm(speed: f64) -> f64 {
    speed * 30.0 / std::f64::consts::PI
}

fn main() {
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let threads = std::thread::available_parallelism().map_or(0, usize::from);
    println!("load of the machine: {} on {threads} threads", load.trim());
    println!("\nus of processor time per simulated ms, one thread; 1000 us is real time");
    println!(
        "{:<18}{:<8}{:>7}{:>9}{:>9}{:>9}{:>12}",
        "", "", "rpm", "degrees", "median", "slowest", "worst seen"
    );
    let middle = CombustionEngine::from_rpm(3000.0);
    for (name, engine) in engines() {
        // Just below the speed where the fuel is cut.
        let full = 0.98 * engine.redline;
        for (mode, throttle, speed) in [
            ("idle", 0.1, engine.idle),
            ("middle", 0.5, middle),
            ("full", 1.0, full),
        ] {
            let live = engine.clone().live();
            let waving = live.clone().with_waves(Waves::default());
            for (steps, engine) in [("0.5", engine.clone()), ("1.5", live), ("waves", waving)] {
                let [median, slowest, worst] = time_steps(&engine, throttle, speed);
                println!(
                    "{name:<18}{mode:<8}{:>7.0}{steps:>9}{median:>9.1}{slowest:>9.1}{worst:>12.1}",
                    rpm(speed)
                );
            }
        }
    }

    println!(
        "\ninternal steps at full load: cost, and difference in percent from 0.1 | 0.5 degrees"
    );
    println!(
        "{:<17}{:>5}{:>8}{:>8}{:>8}{:>18}{:>18}{:>18}",
        "",
        "rpm",
        "degrees",
        "median",
        "slowest",
        "peak pressure",
        "work of a cycle",
        "mean torque"
    );
    for (name, mut engine) in engines() {
        for speed in [middle, 0.98 * engine.redline] {
            let [fine, usual] = [0.1_f64, 0.5].map(|degrees| {
                engine.resolution = degrees.to_radians();
                cycle(&engine, speed)
            });
            for degrees in [0.5_f64, 1.0, 1.5] {
                engine.resolution = degrees.to_radians();
                let here = cycle(&engine, speed);
                let off = |k: usize| {
                    let part = |other: [f64; 3]| 100.0 * (here[k] / other[k] - 1.0);
                    format!("{:+.3} | {:+.3}", part(fine), part(usual))
                };
                let cells = [off(0), off(1), off(2)];
                let [median, slowest, _] = time_steps(&engine, 1.0, speed);
                println!(
                    "{name:<17}{:>5.0}{degrees:>8.2}{median:>8.1}{slowest:>8.1}{:>18}{:>18}{:>18}",
                    rpm(speed),
                    cells[0],
                    cells[1],
                    cells[2]
                );
            }
        }
    }

    println!("\na throttle blip of 3 s, percent off 20000 calls a second");
    println!("the shaft is turned by the engine | by the caller");
    println!("{:<18}{:>8}{:>18}{:>18}", "", "calls/s", "speed", "torque");
    for (name, engine) in engines() {
        let fine = blip(&engine, 20_000, true);
        for rate in [1000, 240, 60] {
            let [a, b] = [true, false].map(|own| apart(&blip(&engine, rate, own), &fine));
            println!(
                "{name:<18}{rate:>8}{:>18}{:>18}{:>18}",
                format!("{:.3} | {:.3}", a[0], b[0]),
                format!("{:.2} | {:.2}", a[1], b[1]),
                format!("{:.3} | {:.3}", a[2], b[2])
            );
        }
    }
}
