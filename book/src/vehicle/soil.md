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
  30 bytes. Two hectares at 5 cm need 0.03 MB untouched and 0.24 GB if every column is touched.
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

## Grains where a tool works

`Worked` in `molla_granular::ground` keeps a `Field` and turns only the blocks of columns near a
tool into grains. A block that comes to rest is counted back into its columns. The field
stays with its owner, for example `SoilForces`, and is passed to every call of `Worked`. So wheels
run on the same field. A wheel on soil that was dug out as grains is an error.

- **Mass.** A grain weighs a whole number of units, and what does not fill a grain stays in the
  column. Columns and grains together keep every unit.
- **Height.** A column takes the height its grains have come to. Lower than at the given density
  is pressed soil, higher is loose soil.
- **Waking.** Blocks wake near the tool, where moving grains reach them, and where grains push
  them sideways by more than the soil's own upright pressure. Without the last rule a block holds
  the pressure up as a solid and wakes without it: the push on a blade then drops by up to a tenth
  for some hundredths of a second.
- **Crumbled soil.** A column remembers how much of its uppermost soil was dug, pushed aside or
  crumbled. That part wakes without cohesion, also after it was pressed again. Ten times at rest
  and awake left its push on a blade within 1 % and its height within 0.1 mm.
- **Dug columns** take no soil from their neighbours until the grains are back.
- **Solver.** It is known only by the trait `GrainHost`.

A blade was drawn through a strip 3 m long and 20 cm wide between walls, with cells of 2.5 cm, on
the processor solver, against the same strip as grains everywhere:

| Blade | Mean push | 20 ms mean at a change, worst | Ground, root mean square | Grains |
|---|---|---|---|---|
| 8 cm deep, 0.6 m/s | -0.30 % | 5.2 % | 1.6 mm | 60 % |
| 5 cm deep, 1.0 m/s | +0.19 % | 2.0 % | 1.6 mm | 57 % |

The limits, 3 %, 10 % and 3.1 mm, were set before. The pressure at which a block wakes was chosen
from three values on the first case; the second case was not used for that. Other random places of
the grains alone move the ground by 2.9 mm. None of this is a comparison with measured soil.

The blade is five cells thick, because grains go through thinner ones: 650 to 780 a second through one
of 2.4 cells. At its lower edge the grid rounds off one cell, and some soil still passes there. The
push itself depends on the cells: with 1.25 instead of 2.5 cm a blade 6 cm thick took 508 instead of
600 N, and one that parts the soil exactly 608 instead of 854 N. So the table says how well columns
stand in for grains, and not how hard a blade is to pull.

Lost at rest: the places of single grains and the sideways stress left by earlier pressing. Ground
pressed by a plate and left as grains pushes back 10 % harder the second time; after resting as
columns it pushes back as it did the first time. Pressed soil is no harder as grains than fresh
soil.

## Only as many grains as real time allows

Four settings of `Worked` and `SoilForces` bound the work, so that a field costs the same however
far a machine has driven:

- **`WorkedConfig::reach`**: farther than this from the nearest tool grains wake no ground. The
  ground there holds as if it were rigid.
- **`WorkedConfig::freeze`**: farther than `distance` from every tool a block becomes columns even
  while it still moves, once no more than 5 % of its grains are faster than `speed`. Its mass is
  kept and the rest of its motion is lost. Grains that come to lie out of reach become part of the
  column below them.
- **`SoilForces::set_slip_interval`**: slopes slip every so often and not in every substep.
- **`GranularLink::with_tight`**: for thin tools on coarse cells, see
  [granular media](../solvers/granular.md).

The solver is given only the ground within 1.5 m of the grains, and all of it while a grain flies
farther.

Two scenes use this with a whole tractor: a cell of 4 cm, columns of 8 cm, 60 exchanges a second,
soil awake up to 0.4 m (plough) and 0.2 m (tiller) from the tool and frozen from 0.5 m on. Measured
on an RTX 4080 without drawing, over the last 5 s of 20 s; the finer film has cells of 1.5 cm
and moves every grain of its field:

| Scene | Wall time of 1 s | Moving grains | Result | Finer film |
|---|---|---|---|---|
| `live_plough`, 19 cm deep | 0.76 s | 66,000 | pull 12.5 kN | 13.0 kN |
| `live_tiller`, 10.2 cm deep | 0.94 s | 36,000 | 38.6 kW over the shaft | about 42 kW |

- **Two numbers are fitted to the finer plough film:** the cohesion of the grains, 28 kPa, and how
  firm the soil is under the wheels. The tiller uses the same values.
- **Second depth.** The pull at 14 cm is 0.63 of the one at 19 cm; one share with cells of 1.5 cm
  gives 0.62. Other speeds were not compared.
- **The blades of the tiller are about one cell thick and do not hold the soil.** It piles up before
  them, reaches about 3 cm into their 7 cm, and 40 % of the usual density is found behind them. Without
  tight edges the power falls to 29.7 kW. So the power is a rough value.
- **Floor of the grains.** The tiller's lies 6 cm below its blades, chosen for speed. With 10 cm the
  power is 41.2 kW and a second takes 1.04 to 1.11 s.
- None of this is a comparison with measured soil.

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

`field_blade` drives a blade through a field of columns. The moving grains are red; halfway the film
holds still and the same moment is drawn as soil. The panel compares the push with a second field
that is grains everywhere. In the drawing as soil, columns at rest show the grains they would wake
with.

`wheel_then_blade` rolls a loaded wheel over a field; one metre behind it a blade cuts half of the
rut. The panel shows one cut across the lane before, after the wheel and after the blade.

`live_plough` and `live_tiller` pull a plough and drive a tiller through a field of columns. The panel
shows the wall time of each simulated second. A film takes it from a run without pictures: first
`LIVE_WRITE=times.txt`, then `LIVE_TIMES=times.txt` with `record`. `live_blade` does the same with a
blade alone.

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
