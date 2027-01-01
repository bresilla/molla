# Wind turbine rotor

`molla_wind::rotor::Turbine` turns wind into torque. Every blade is cut into sections. Each section
asks for the air at its own place, finds its angle of attack, and takes lift and drag from a measured
table. The air slows down and swirls as it passes, and that is balanced against the force on the
blade (blade element momentum theory, solved after Ning, 2014).

```rust,ignore
use molla_math::Vec3;
use molla_wind::Wind;
use molla_wind::rotor::{Polar, Station, Turbine, TurbinePose};

let turbine = Turbine {
    blades: 3,
    hub: 0.35,
    tip: 4.0,
    stations,                               // radius, chord and twist along the blade
    polar: Polar::from_degrees(&table)?,    // angle, lift, drag
    sections: 20,
};
turbine.validate()?;

// Every step, with the pose of the rotor and the wind of this moment:
let loads = turbine.loads(&pose, 1.225, |place| wind.at(place, time));
```

`loads.torque` acts on the shaft, `loads.thrust` along it, and `loads.forces` holds the force on each
section and its place. `loads.wind` is the power of the wind through the circle of the rotor, and
`loads.stalled` the share of the blades beyond their largest lift. A `pitch` near a quarter turn
feathers the blades: they turn out of the wind.

## How good it is

The model was compared with a wind tunnel test of a rotor with two blades, 10 m across, at 72 turns a
minute (NREL/TP-500-29955). Nothing was fitted. The prediction and its limits were written down before
the measured torques were read.

| Wind | Torque predicted | Measured | Gap | Limit |
|---|---|---|---|---|
| 7 m/s | 765 N m | 801 N m (655 to 946) | 4.4 % low | 10 %, met |
| 10 m/s | 1290 N m | 1345 N m (read from a drawing, to 10 N m) | 4.1 % low | 20 %, met |
| 15 m/s | 636 N m | 1164 N m (999 to 1329) | 45 % low | none set |

The measured value at 10 m/s comes from figure 8 of the report that compared 19 other programs with the
same test (NREL/TP-500-29494). There they lie between about 520 and 1640 N m.

At 7 m/s the thrust is 1131 N, measured 1149 N. The author roughly remembered the torques at 7 and
10 m/s from the literature, near 800 and 1340 N m, so these two were not fully blind.

The wind tunnel shows that the model as a whole is good, not that every part of it is right. With tip
loss, drag or swirl left out it still stays within the limits at 7 and 10 m/s. Those mistakes are caught
by a second program with the same equations.

**Do not use it in deep stall.** At 15 m/s most of the blade of this rotor is stalled. A turning
blade then keeps far more lift than the table of a still profile says. Keep `loads.stalled` small, for
example by turning the blades as the wind grows.

## What it leaves out

- The wake needs time to follow a gust; here it follows at once.
- The shadow of the tower, wind from the side of the rotor and bending blades are missing.
- Beyond the table the profile goes over into a flat plate (Viterna and Corrigan, 1982).

No setting takes more than 16/27 of the power in the wind, the limit of Betz; a test tries five wind
speeds, twelve rotor speeds and six blade angles.
