# molla-combustion

Engines simulated from the burning gas to the torque on the shaft.

## What is resolved

- The engine is followed over the shaft angle, in steps of about half a degree. Power strokes,
  the pressure-volume loop and exhaust pulses come out of the model.
- Each working chamber, the intake manifold, one exhaust pipe per chamber and the exhaust
  collectors are volumes of well mixed gas. A volume holds the masses of air, fuel vapour and
  burnt gas and their internal energy. The energy includes the chemical energy of the fuel, so
  burning only changes the composition.
- Heat capacities follow the NASA polynomials. At high temperature the burnt gas dissociates:
  a table of chemical equilibrium over temperature, pressure and burnt fraction corrects energy
  and gas constant.
- Gas flows through valves, ports and pipes as through an isentropic orifice that can choke.
- Petrol burns along a Wiebe curve from the spark. Diesel fuel is injected, waits for its
  ignition delay and then burns in a premixed and a diffusion part.
- Heat goes to the walls by the law of Woschni or Hohenberg. Friction follows the peak pressure
  and the piston speed.

There is one gas temperature per chamber: emissions and knock are not predicted.

## Mechanisms

`Crankshaft` takes any list of cylinders. Each has a bank angle, a crank pin, a firing turn and
a place along the shaft, or hangs on the rod of another cylinder. Firing order, torque and free
forces follow from these. `Rotary` is the three-cornered rotor in its two-lobed housing.
`layouts` holds common arrangements as data.

## Use

```rust
use molla_combustion::*;

let slider = Slider { bore: 0.086, stroke: 0.086, rod: 0.143 };
let crank = Crankshaft::new(slider, MovingMasses::light(&slider), layouts::inline_four(0.096))?;
let engine = CombustionEngine::petrol(crank);
let point = engine.hold(Controls::throttle(1.0), CombustionEngine::from_rpm(3000.0), 12);
println!("{:.0} N m, {:.0} g/kWh", point.torque, point.consumption());
```

`advance` moves the gas on by a time step at a given shaft speed and returns torque and inertia.
The caller integrates the shaft. `Tally` counts fuel, work, wall heat, exhaust and leaks.

## Driving machines

With its feature `combustion`, `molla-vehicle` accepts a `CombustionEngine` as the engine of a
`Driveline`. Clutch, gearbox, PTO and wheels then load the crankshaft. For pistons and cranks
that are rigid bodies, pass the gas force through `RigidWorld::step_with_forces`.

## Running it live

For a game or a robot loop, take the engine `live()` and call `drive` once per frame. It turns the
shaft along with the gas, so the caller may call as rarely as 60 times a second:

```rust
let engine = CombustionEngine::petrol(crank).live();
let mut gas = EngineState::resting(&engine);
let mut speed = engine.idle;

// Every frame, with the throttle and the load of this moment:
let controls = Controls::throttle(pedal);
let load = |speed: f64| pump * speed * speed;
let torque = engine.drive(&mut gas, controls, &mut speed, load, driven_inertia, dt);
```

`load` is the torque taken from the shaft at a given speed, `driven_inertia` is what turns with it.
In a vehicle the `Driveline` does this; call the car 240 times a second.

Do not turn the shaft yourself with the torque of `advance` at such rates: the speed is then held
during the call and comes out several percent wrong. Draw pistons and rods from the shaft angle
with `Crankshaft::linkage`; bodies with joints are only needed to study their forces.

`live()` takes internal steps of up to 1.5 degrees instead of 0.5. Against steps of 0.1 degrees
this changes peak pressure, work and mean torque at full load by less than 0.1 %.
Measure the cost on your machine with `cargo bench -p molla-combustion --bench bench_live`.
