# Soil that stays changed

`SoilForces` carries wheels, belts and plates on soft soil. `molla-terrain` keeps what they leave
behind: a `Field` of soil columns, which takes memory only where something has touched it.

```rust,ignore
let ground = Ground {
    surface: Surface::Flat(0.0),
    layers: vec![Layer { thickness: 0.6, density: 1250.0, loose_density: 1000.0, kind: 0 }],
};
let field = Field::new([0.0, 0.0], 0.05, [4000, 2000], ground)?;
let mut soil = SoilForces::on(BekkerSoil::loam(), field)?;
soil.set_reshape(Reshape {
    pushed: 0.6,
    slope: Some(Slope { angle: 30f64.to_radians(), wall: 0.5 }),
    passes: Some(5.6),
})?;
```

`SoilForces::flat` and `SoilForces::new` make a plain field themselves. Without `set_reshape` a
rut is pressed soil only, and the forces are those of the pressure law alone.

## The field

- Tiles of 32 by 32 columns. An untouched tile is one entry of 4 bytes, a touched column takes
  29 bytes. Two hectares at 5 cm need 0.03 MB untouched and 0.23 GB if every column is touched.
- A column keeps the **mass** and the **height** of its soil apart. So it can tell pressed soil
  (same mass, less height) from soil that was pushed away (less mass, less height).
- Mass is counted in whole units of 2⁻²⁰ kg, about a milligram. `Field::total` and
  `Field::ledger` add up exactly.
- `Field::changed` names the tiles that changed since a reader last looked. Every reader keeps its
  own number.
- `save` and `restore` go on bit for bit.

The surface is a height over every point. Overhangs, clods and turned slices cannot be shown;
ploughs and buckets belong to the grains of [molla-granular](../solvers/granular.md).

## What the soil does

**Pushing aside.** The share `pushed` of every new rut goes to the columns beside the contact, the
nearer the more, and not to where the wheel comes from. The rest stays and gets denser. Loose soil
carries nothing until it is pressed back to its given density.

**Slipping.** Loose soil slips where it is steeper than `slope.angle`. Firm soil stands upright up
to `slope.wall`. All flows of a round follow from the heights before it, so no direction is
preferred. Soil flows along eight directions, and a heap becomes an octagon: between those
directions a slope of 30° can reach 32°. How long slipping takes has no meaning, only where it
ends.

**Repeated passes.** The pressure law alone gives no deeper rut on a second equal pass. With
`passes` the rut grows to `z_N = z_1 N^(1/a)` on pass `N`. A pass ends when a column has been
without load for 0.2 s.

Not modelled: force of the soil on the side of a wheel, sinking through slip, shoulders that
resist when a wheel crosses them, water.

## Where the numbers come from

- **Share pushed aside: an estimate.** Rut depth and density after one tractor pass on freshly
  tilled silt loam (Tolón Becerra et al. 2010) leave 0.59 to 0.85 of the soil unaccounted for by
  density, read off a figure. 0.6 is used for loam. For dry sand 0.9 is assumed.
- **Shape of the shoulders: not compared with any measurement.** It follows from the share and the
  slope alone.
- **Exponent of the passes: 5.6,** fitted to the ruts of two tractors (2010). Against three
  tractors of a second paper by the same group on similar soil (2012), after 3, 5 and 7 passes:

| Tractor | Mean error | Mean error without the rule |
|---|---|---|
| light, 22.5 kN | 11 % | 15 % |
| medium, 33.3 kN | 10 % | 19 % |
| heavy, 42.6 kN | 20 % | 20 % |

For the heavy tractor the rule does not improve the mean. Its rut hardly grows up to the fifth
pass and then jumps, which the rule does not show. The depth of the first pass is set to the
measured one, and the limits of the test were set after the numbers were known. So this is a
comparison and no prediction.

## Examples

`field_two_passes` drives a tracked tractor of 9 t over tilled soil and then into its own ruts
again. The panel shows the calculated cut through both ruts. The roughness of the loose soil and
of the edges of the shoulders is only drawn: it is noise that belongs to the place, and neither
the columns nor the panel contain it.

`tractor_old_rut` drives a tractor of about 5 t with a sprung front axle over settled soil. One
front wheel drops into an old rut, then ridges lift the two in turn. Both axles run in one track, so
the rear wheel rolls in the rut of the front one. The soil's stiffness is assumed: 37.5 kPa press
it 40 mm deep.

Its test compares the front rut with a rigid wheel worked out by hand from the pressure law and its
damping. With nothing pushed aside the rut is 90 mm deep, by hand 84 mm. With 0.6 pushed aside it
is 68 mm: the wheel rolls over soil that it has shoved ahead, which carries part of its load. No
measurement stands behind that difference.
