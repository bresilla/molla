# Wind

`molla-wind` (re-exported as `molla::wind`) holds one wind field for a whole scene. Whoever
needs the air asks for it at a place and a time, so a gust reaches what stands upwind first and
all parts of a scene feel the same air.

```rust,ignore
use molla::prelude::*;
use molla::wind::{Gust, GustShape, Wind, WindSpec};

let wind = Wind::new(WindSpec {
    turbulence: 0.15,
    gusts: vec![Gust {
        shape: GustShape::Pulse,
        wind: Vec3::X * 6.0,
        velocity: Vec3::X * 10.0,
        arrival: 4.0,
        length: 20.0,
        height: 25.0,
    }],
    ..WindSpec::new(Vec3::X * 10.0, Vec3::Y)
})?;
let air = wind.at(Vec3::new(3.0, 1.0, 0.0), 2.5);
```

`Wind::from(velocity)` is the same air everywhere.

In a `RigidWorld`, `devices.aero.set_wind(wind)` gives it to every body with drag and every
propeller. Drag takes it at its centre of pressure and each rotor at its own place, at the start
of the step. A wind that is the same everywhere gives the same bits as before.

Cloth takes it with `set_wind` of its solver, on the processor and on the card: each triangle at its
middle at the start of the step, on the card as the mean of its three corners.

## What the field is made of

- **Mean wind.** `ln(1 + z / z0)` over the ground, equal to `mean` at `reference_height`.
- **Turbulence.** A sum of plane waves drawn from Mann's spectral tensor (1994) with the eddy
  length and shear of IEC 61400-1. It is carried along unchanged by the mean wind at the
  reference height. Every wave is free of divergence.
- **Ground.** A flow without rotation that fades with the height takes away the part of every
  wave that would pass the ground (Hunt and Graham 1978). The gusts at the ground are 6 % larger
  along the wind than far above and 13 % larger across it; up and down they vanish.
- **Single gusts.** A front or a pulse of one minus a cosine with the height profile of the mean
  wind. It travels at a velocity of its own; with a wind against the mean it is a lull. Air rises
  ahead of a gust, which keeps it free of divergence too. The gust fades around its `height`: with
  25 m over grassland it adds 90 % of its wind at 10 m, 35 % at 30 m and 6 % at 50 m.

## Drones in wind

A rotor in moving air has less or more thrust than in still air, is pushed along with the air and
tips over a little. `RotorAir::sun_2020(radius)` gives these loads after wind tunnel and flight
tests of a 0.51 kg quadrotor (Sun, TU Delft 2020, chapter 3), relative to the loads in still air.
`Quadrotor` uses them for its four rotors; `PropellerSpec::air` takes them for any other one.

The test `drone_wind` lets that drone hold its place. The measured values are read from the
picture of figure 3.9 of the thesis, with their scatter.

| wind, m/s | lean calculated, degrees | lean measured, degrees | rotors calculated, rad/s | measured |
| --- | --- | --- | --- | --- |
| 4 | 6.4 | 8.3 ± 1.1 | 846 | 800 |
| 6 | 9.6 | 11.0 ± 1.2 | 839 | 790 |
| 8 | 12.9 | 14.2 ± 1.7 | 834 | 777 |
| 10 | 16.5 | 17.1 ± 1.6 | 848 | 775 |
| 12 | 20.8 | 20.8 ± 1.5 | 898 | 845 |
| 14 | 26.3 | 25.0 ± 1.4 | 1006 | 943 |

The lean stays within twice the scatter. At 4 m/s and 6 m/s it is up to 1.9 degrees too small,
outside the single scatter. The rotors turn 6 to 9 % too fast.

For the 8 kg `Quadrotor` of `QuadrotorConfig::default()` these loads matter more than the drag of
the frame: in 6.9 m/s it has to lean by 4.5 degrees, with the drag of the frame alone by 1.5.

## Vehicles in wind

`VehicleAirSpec` puts the air loads of a road vehicle on a body: drag, side force, lift at both
axles, yaw and roll moment from a table over the angle between the vehicle and the air it moves
through. The front and the rear half take the wind at their own axle, so a gust reaches the front
first and turns the vehicle before it pushes all of it. `DOCTON_1996` is the table of a tall
off-road car at full scale (Docton, Durham 1996), from 0 to 35 degrees; beyond the last angle its
values hold and the reading says so.

The tests put the car into an even wind from both sides and get the measured coefficients back.
That checks how the table is used, not the table.

## Fluid around bodies

`FluidSpec` puts one of MuJoCo's two fluid models on a body of a `RigidWorld`: the box with the
inertia of the body, or an ellipsoid with drag, lift and added mass. Both take the wind at the
centre of the shape. The formulas are those the articulated bodies of Molla already use.

## Scenes

### `wind_meadow`: grass in the wind

18 000 blades are computed, each drawn as ten: the drawn ones stand up to 12 cm from the computed
one, have their own length, width, direction, twist and green, and bend by the same angle. Close to
either of the two camera places they stand twice as dense; beyond 8 m there are fewer, and wider in proportion.

A computed blade is a flat strip, clamped at the foot, with 0.2 kg/m² and a width that tapers to a
point. Wind, spring and weight act on one bending shape, that of a cantilever under an even load.
The pressure on each of seven pieces follows the air across its flat side, so a blade that stands
edge-on to a gust stays up and one that lies over catches less. Longer blades are softer: their own
swing falls with the square of the length.

Left out:

- Bending over the edge. A strip 6 mm wide and 0.3 mm thick is 400 times stiffer that way.
- The wind twisting a blade about its length.
- Blades touching and holding each other.
- Different air along one blade: each takes the wind at one point, at 60 % of its length.

Each flag takes the wind at its middle. The gusts travel at 7 m/s and the eddies with the mean wind at
10 m, 5 m/s, so a gust meets other eddies at every flag and no two flags feel the same. The scene
checks the time between the moments at which the first gust has brought half of its wind to the first
and to the last flag: 6.4 m at 7 m/s, 0.91 s, within 0.3 s.

An earlier version had gusts only 3 m long. Air must rise where the wind ahead is slower, and over so
short a way it had to rise at up to 10 m/s at the height of a flag. The wind speed then had two peaks,
one on each side of the gust, the same at every flag. With gusts 8 m long the fastest rise, 3.8 m/s, is a third
of the strongest wind along the ground.

The drawing follows two ideas from Eric Wohllaib's talk on the grass in Ghost of Tsushima
(GDC 2021), known from a description by Cain Rademan, not from the talk itself: one curved strip for
each blade, and normals that lean outwards so that the flat strip looks slightly round.

### `wind_drones`: a prediction that missed

The lean of the red drone was calculated before the first run from the balance of forces at rest:
4.5 degrees in the mean wind and 10.8 at the peak of a gust of 2.3 s, with a limit of 2.5 degrees
on the difference. The scene reached 14.0 degrees, 3.2 more. An eddy had raised the wind from the
12.9 m/s of the calculation to 14.4, which accounts for 1.7 degrees. That left 1.5 degrees.

The rest was put down to the drone holding its place: pushed back, it leans further to return. The
test `drone_wind` took this apart in a short gust without eddies. Without holding the place 12.5
degrees were predicted and 12.5 calculated; with it the drone leaned by 15.3.

The scene then got a longer gust and a new prediction, fixed before the run: the balance at rest,
taken from the mean of the last second of the wind that arrives, with the same limit. The drone
leans by 11.9 degrees against 10.1 predicted, 1.8 more; before the gust the mean lean is 0.2 degrees
off. The scene does not show how much of the 1.8 degrees comes from holding the place.

The blue drone holds its height but not its place. The wind carries it 20.8 m away in the 9 s of the
scene, and it never comes lower than 2.18 m. In an earlier version it only kept level. Nothing then
replaced the lift the wind took, and it sank to the ground.

### `wind_race`: faster than the wind that pushes

A row of balloons drifts with a wind of 10 m/s. Every car crosses the line at that speed, with the same
sail of 6 m². The red ones sail straight with the wind, the green one 30 degrees off it.

A sail straight before the wind feels less the faster the car goes, and nothing at all at the speed of
the wind. Rolling resistance then holds the red cars at 8.9 m/s. The green car also moves across the
wind, so the air it feels never fades: it comes from ahead and from the side, and still pushes the sail
forwards. Its speed along the wind passes that of the wind after about 5 s and is 12.1 m/s after 20 s.

The sail is a stiff plate. It is pushed only square to its surface, by 1.2 times its area and the
pressure of the air speed square to it. A real curved sail pulls harder at small angles, so the car here is the slower
one. The tyres hold it on its course; the lightest wheel still carries 57 N.

| after 20 s | full scene | calculated, car as one point |
| --- | --- | --- |
| green passes the balloons, s | 10.9 | 10.7 |
| green ahead of the balloons, m | 15.1 | 15.2 |
| balloon let go at rest behind the air, m | within 0.03 of the calculated | 16.0 |

The balloons of the row start at the speed of the air, so in a steady wind they would stay with it at any
drag. The balloon let go at rest is not drawn and shows that mass and drag do the carrying.

The red cars are one simulated car drawn in several lanes, in a world apart from the green one, so
nothing would stop two of them from driving through each other. The scene therefore measures the
distance between the outlines of cars, sails, balloons, strings and posts in every frame. An early
version failed this: the green car drove through four red ones, and sails cut through balloons.

## Limits

- A single seed is not the average. With 128 waves the variance of one seed over a long time
  differs from the average by 8 % along the wind and 17 % across it (one standard deviation);
  with 256 waves by 3 % and 7 %.
- The correlation in space is that of Mann's tensor. The exponential coherence formula of
  IEC 61400-1 for the Kaimal spectrum is another model and gives other values. The tests
  compare with the tensor, not with that formula.
- The shear stress of the turbulence goes to zero at the ground, because nothing moves up or
  down there. In the real layer of air near the ground it stays almost the same down to the
  ground, so the field has too little of it low down: by calculation 20 % of its full value at
  0.5 m, 48 % at 2 m, 71 % at 5 m, 85 % at 10 m and 98 % at 50 m with the eddies of the
  standard.
- The field does not know about obstacles: there is no lee behind a wall or a car.
- Nothing in the scene acts back on the field.
- A rocket takes the field as its wind near the ground. Its jet stream and its own turbulence are
  added to it, so turbulence belongs in one of the two only.

## On the GPU

`Wind::gpu(time, origin)` packs the field into a uniform block, and `molla::wind::WGSL` holds
the function `wind_at(point)` that reads it. Both sides use the same formulas, the shader in
`f32`. `origin` is the world position of the shader's zero, for scenes far from the world origin.
