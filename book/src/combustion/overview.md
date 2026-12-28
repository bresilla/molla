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
  With waves, the exhaust pipes are resolved along their length.
- Petrol and hydrogen burn along a Wiebe curve from the spark. Diesel fuel is injected, waits for its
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

## Hydrogen

`CombustionEngine::hydrogen` is the petrol engine with hydrogen gas blown into its intake port. It
makes no carbon dioxide. Hot hydrogen flames also make nitrogen oxides, which are not simulated,
and neither are knock and flames that run back into the port. The engine gets 1.6 times the air
it needs, as a richer mixture would light too early.

The gas takes room that air would have filled. At 3000 rpm and open throttle a 0.5 litre cylinder
draws in this much air, against the same engine on petrol:

| Air for the hydrogen | Air drawn in | Torque |
|---|---|---|
| as much as it needs | 67 % | 33 of 45 N m |
| 1.6 times | 77 % | 24 of 45 N m |
| 2.5 times | 84 % | 15 of 45 N m |

Part of the gap is petrol that cools the air as it evaporates. Without that, the shares are within
3 % of what the volume of the gas leaves room for.

How fast the hydrogen burns is put in, from measurements. Against a published cylinder pressure at
2000 rpm the highest pressure is 6 % too high and comes 3 degrees too early, but at the top of the
stroke the pressure is about 30 % too high. That misses the limit of 20 %, so the test
`boosted_hydrogen_pressure_follows_the_published_trace` is marked as ignored.

## Driving machines

With its feature `combustion`, `molla-vehicle` accepts a `CombustionEngine` as the engine of a
`Driveline`. Clutch, gearbox, PTO and wheels then load the crankshaft. For pistons and cranks
that are rigid bodies, pass the gas force through `RigidWorld::step_with_forces`.

## Idling

With the throttle closed, a petrol engine holds its idle speed by opening the throttle a little
further the slower it turns. The filling of the intake follows late, so the speed swings before it
settles. Let go at 150 rad/s without a load, a four-cylinder engine of 2.0 l is within 5 rad/s of a
steady 96 rad/s after 8 s, while a six-cylinder engine of 3.0 l still swings between about 77 and
112 rad/s. In an engine of 0.5 l with a light flywheel of 0.026 kg m² the swings go on at 95 to
110 rad/s. With `throttle.gain` lowered from 0.2 to 0.05 they shrink to 125 to 130 rad/s: calmer,
but faster, unless `throttle.idle` is lowered as well. The diesel has a governor of its own and
stays between 87 and 94 rad/s.

## Waves in the exhaust

By default an exhaust pipe is one volume with one pressure. `with_waves` resolves it along its
length instead:

```rust
let engine = CombustionEngine::petrol(crank).with_waves(Waves { tail: 1.5, ..Default::default() });
```

A pressure pulse then runs down the pipe, comes back from the collector or the open end, and
helps or hinders the next filling, depending on the speed. One cylinder with a tail pipe of 1.5 m
draws 1.4 % more air at 2500 rpm and 7.7 % less at 5000 rpm than without waves. The pipe is a row
of cells that conserve mass, momentum and energy, with friction and heat loss at the wall. The
air that swings with the gas at the open end makes the tail pipe longer by 0.61 radii.

Cells of 5 cm are enough: finer ones change the torque by less than 0.3 %. A pipe of 1 m closed at
one end then sounds within 0.3 % of its first three tones.

The heat that the gas gives off in the pipe is `pipe_wall` in the tally, apart from the `wall` of the
chambers.

Waves cost about three times as much as simple pipes. With `live()` steps, engines of up to four
cylinders and the rotary run in real time on one core with waves on. Eight cylinders just do,
without reserve; twelve need the simple pipes.

## Sound

The pressure in the air at a distance follows the change of the flow out of the tail pipes. Set
`record` in the `EngineState` to an empty list, and every internal step adds its length and that
flow. The engine scenes turn it into the sound of their films. Turbulence and the metal of the
engine make no sound here, so it is purer than that of a real engine.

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
