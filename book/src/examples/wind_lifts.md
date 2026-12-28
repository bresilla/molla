# Wind lifts a weight

A windmill charges a battery and lifts 1.2 tonnes, in the scene `wind_lifts`. When the wind drops, the
battery lifts the load alone. The whole film runs at real speed.

```sh
molla-examples still wind_lifts --image mill.png --at 11
molla-examples verify wind_lifts
```

## What to look for

The cells of the battery are green while they are charged and orange while they give current. The wind
blows with 9 m/s at the hub and falls to about 3 m/s from 5 to 15 seconds. The heavy rotor keeps the
generator going for a while. Below 100 turns a minute the generator lets the rotor go, and takes it up
again above 110. In between the battery drives the winch, and the load rises at the same speed.

At the end the load hangs 6.3 m higher and the battery holds 32 kJ more than at the start.

## How the parts are joined

| Part | From |
|---|---|
| Wind with gusts, stronger at the top of the rotor | `molla_wind::Wind` |
| Air on 60 pieces of blade | [`molla_wind::rotor::Turbine`](../solvers/wind_turbine.md) |
| Generator and winch motor | `molla_electric::Machine` |
| Battery between them | [`molla_electric::Line`](../electric/overview.md) |
| Rotor, drum and load | rigid bodies |

The generator is braked with the square of its speed, a common published rule that keeps the blades at
their best angle. The blades turn out of the wind when the rotor gets too fast or the battery is full.

## What the checks compare

- The energy between air and load adds up to 0.003 % over the film.
- In every picture the power of all cells, current times voltage, is compared with the shaft work,
  losses and fields of generator and winch. Both sides are worked out separately; the limit is 10 W.
- At most 2 % of the blade length is beyond stall, where the rotor model does not hold.

Three planted faults were each caught by the check meant for them: a battery that hears only 99 % of
the winch, a winch 2 % stronger than booked, and a generator that never lets go.

The film never fills the battery, so a test does: full battery, even wind of 9 m/s. The generator can
then pass on only what the winch takes. The blades turn by 5.5 degrees and hold the rotor at 1.26 times
its usual speed; without that it reaches 1.73 times.

## A prediction, and what it was worth

Before the first run a rough calculation for an even wind gave the battery +36.1 kJ. The film gives
+32.1 kJ, 11 % less. That looked like the effect of gusts and of the weaker wind near the ground, so
the scene was run without them:

| Wind | Battery gains |
|---|---|
| Even | 40.5 kJ |
| Stronger with height, no gusts | 37.7 kJ |
| With gusts, the same at every height | 34.8 kJ |
| Both, as in the film | 32.1 kJ |

In the even wind the calculation should have been right, but it was 4.4 kJ too low. Gusts and height
cost another 8.3 kJ. Two errors of opposite sign made the prediction look better than it was. It used
88 % for the winch motor, which fits the simulation, and 88 % for the generator, which was not checked.

## What is simulated

Wind, blades, rotor, generator, battery, motor, winch and load are simulated. The lift and drag of the
blades are published measurements. The efficiency of the gears, 96 %, is assumed. The ribbons show the
wind of the simulation at their place, but their waving is only drawn, as are the stripes in the cables.
The cells are drawn four times as large as they are.
