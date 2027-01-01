# Wings in air and water

A bird, an ornithopter or a fin is a few rigid plates on hinges. `RigidWorld` computes what air and
water do to them with strips: no fluid is simulated, so a whole robot bird costs about 0.09 s of
processor time for one second.

```rust,ignore
world.devices.aero.set_water(Some(Water::fresh(0.0)))?;
let strip = StripSpec {
    body: wing,
    frame: Transform::from_translation(Vec3::new(-0.08, 0.0, 0.2)),
    chord: 0.16,
    span: 0.06,
    thickness: 3e-4,
    law: WingLaw::flapping(5.0),
};
let id = world.devices.immersed.insert_strip(&world.scene, strip)?;
```

`devices.immersed` holds strips and hulls, `devices.flap_drives` the motor that beats the wings, and
`devices.aero` the wind and the level of the water. `WingLaw::plate` is a stiff tail or fin.

## What a strip feels

- **Lift and drag** over the whole range of angles. Attached flow has the lifting-line slope. Past
  15 degrees it gives way to the lift and drag that Dickinson, Lehmann and Sane (1999) measured on
  a revolving wing.
- **Late separation.** Each face of the wing separates and attaches again over 4.24 chords of
  travel (Ayancik and Mulleners 2022, after Goman and Khrabrov 1994).
- **A wake with memory.** Part of the lift comes late, as in Wagner's function in the form of R. T.
  Jones (1940), for the aspect ratio of the wing.
- **Turning.** Lift from turning after Sane and Dickinson (2002), at right angles to the motion of
  mid chord, as in Garrick's exact solution (1936).
- **Moved water.** The added mass of a plate goes into the mass matrix. A wing far lighter than the
  water around it stays stable.
- **The surface.** A strip feels a mix of air and water by the share of it that is under the water.
  The water it takes along when it goes in slows it; coming out, it gets nothing back.

A hull is an ellipsoid with buoyancy, added mass and its own drag coefficient along each axis.

A flap drive is a direct-current motor, a gear, a crank and a spring to each wing. In water the
springs give way, so the wings beat less far than in air.

## Compared with measurements

One law with published constants for everything; nothing is fitted to these numbers. The limits were
set before the comparison.

| Measurement | Result | Limit |
|---|---|---|
| Mean lift of a wing in a water tank, 45 and 60 degrees (Gehrke et al., arXiv 2203.14055) | +5 %, -12 % | 20 %, met |
| The same at 30 degrees | +26 % | 20 %, **missed** |
| The same at 15 and 75 degrees | +61 %, -25 % | none |
| Early and late turning against even turning (Wang, Birch, Dickinson 2004) | 1.07 and 0.44, measured 1.08 and 0.44 | met |
| Thrust of a foil moving up and down, 11 cases (Floryan et al., arXiv 1704.07478) | 27 % off | 30 %, met |
| Thrust of a foil pitching about its leading edge (same paper) | right direction, **about twice as large** | 30 %, **missed** |

So a wing that drives by twisting swims too fast here.

In still water, the energy of a wing and its wake never rises. The tests check this for wings in
the water, for plates falling through the surface and for the whole robot bird.

## Limits

- Water turns a light plate broadside quickly. A substep should be no longer than a fortieth of the
  time in which the strip travels one chord, or energy appears from nowhere. The robot bird takes
  16 substeps of a step of 1/240 s.
- Wings do not feel each other, the ground or the surface from nearby. There are no waves and no
  air is carried under.
- Only the Euler integrator and only the processor. On the graphics card such a world is refused
  with an error.

The scene [`robot_bird`](../examples/robot_bird.md) uses all of it.
