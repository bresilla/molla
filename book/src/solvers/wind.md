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
- Cloth does not take the field yet; it feels one wind that is the same everywhere.
- A rocket takes the field as its wind near the ground. Its jet stream and its own turbulence are
  added to it, so turbulence belongs in one of the two only.

## On the GPU

`Wind::gpu(time, origin)` packs the field into a uniform block, and `molla::wind::WGSL` holds
the function `wind_at(point)` that reads it. Both sides use the same formulas, the shader in
`f32`. `origin` is the world position of the shader's zero, for scenes far from the world origin.
