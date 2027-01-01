| `make test-granular-worked` | columns that become grains near a tool and columns again: mass, height, seams, reach, freezing, a grain that flies far, and the pressure summed on the card |
| `make test-granular-tight` | tight bodies: nothing through beside the edges, a thin layer, momentum, sand at rest, and the card against the processor |
# Granular media

`molla-granular` (re-exported as `molla::granular`) simulates sand, soil,
gravel and grain on the GPU. The medium is a set of material points advanced
with MLS-MPM and affine (APIC) transfers on a block-sparse background grid.

| Piece | What it does |
|---|---|
| `GranularWorld` | particle and grid buffers, CFL-limited substeps, readback |
| `GranularMaterial` | density, Young's modulus, Poisson ratio, friction angle, optional hardening, cohesion and tensile strength; `dry_sand()` and `damp_sand()` presets |
| `Emitter` | nozzle that seeds jittered layers at a given speed |
| `Collider` | analytic half-space, sphere, box, capsule, cylinder or sampled SDF grid, with Coulomb friction |
| `Body` | collider integrated on the GPU against the grains (`body_update`) |
| `DrivenWheel` | rigid wheel driven at a set forward speed and slip, free to sink under a vertical load |
| `measure` | height fields, heap slope, radial profile and deposit front of a particle set |
| `cpu` | single-threaded host implementation of the GPU substep |

## Constitutive model

Each point carries an elastic deformation gradient. Stress follows Hencky
elasticity; plastic flow is a Drucker-Prager return mapping on the principal
log-strains. A stored volume correction lets separated grains carry no stress
until they touch again. Cohesion shifts the cone into tension, matched to
Mohr-Coulomb in triaxial compression, and a cap on the mean stress bounds how
hard damp sand can be pulled apart.

`tear_strain` lets firm soil crumble where it is cut. Cohesion and tensile
strength fall in a straight line with the plastic strain of a point and are gone
at that strain; friction stays. Shear counts, and so does every new opening of
the soil, once. The strain in a shear band depends on the cell
size, so for the same soil on another grid set `tear_strain` to the slip that
breaks the bond divided by the cell size. With `None`, the default, cohesion is
constant.

`tear_pressure` keeps firm soil firm where it is pressed. Plastic strain then counts towards `tear_strain`
with the weight `1 - s / tear_pressure`, no less than 0 and no more than 1, where `s` is the normal stress on
the plane of shear. This is a simplified rule for firm soil:

- That soil opens when sheared under low pressure and packs under high pressure is known here from summaries
  of two papers, not from the papers themselves: Kirby 1991 (Journal of Soil Science 42, 487-499), who puts the
  change at about half the preconsolidation stress in heavy clay soils, and Hatibu and Hettiaratchi 1993
  (Journal of Agricultural Engineering Research 54, 319-328).
- The value in the field scenes is half of 96.8 kPa, the preconsolidation stress of a soil with 13 % clay and
  60 % sand in table 1 of Keller et al. 2014 (Soil and Tillage Research 140, 106-117), measured 0.3 to 0.7 m
  deep.
- The straight line, and using a value from the subsoil for a whole bed, are assumptions made here.
- Packed soil gains no strength.

`YieldSurface::MohrCoulomb` returns onto the Mohr-Coulomb pyramid instead,
with the face and edge returns of de Souza Neto, Peric and Owen
(Computational Methods for Plasticity, 2008, ch. 8) at zero dilatancy. A
material that keeps its volume while it flows fails in plane strain at
`atan(sin(phi))`, not `phi` (Davis 1968, Theories of plasticity and the
failure of soil masses), and the pyramid's heaps stand near that lower
angle. Pick it where shear should follow a non-dilatant Mohr-Coulomb material,
as in comparisons with zero-dilatancy plasticity solutions; keep the cone
where heaps, runouts and cuts should stand at `phi` and `c`. Poured heaps at
5 mm cells, in degrees:

| friction angle | cone heap | pyramid heap | `atan(sin(phi))` |
|---|---|---|---|
| 22 | 24.7 | 21.1 | 20.5 |
| 33 | 31.3 | 28.8 | 28.6 |
| 40 | 36.1 | 32.3 | 32.7 |

The cone is fitted to `phi` in triaxial compression. Where the sand cannot move
sideways, as ahead of a wide blade, it is stronger than that: at 33 deg it holds
like Mohr-Coulomb sand of 37.5 deg.

`tensile_strength` caps the mean of the three principal stresses, not the largest one, so firm soil pulled in one
direction holds about 3.5 times the value that is set (12.5 kPa at a setting of 3.6 kPa); this is going to change.
The factor was measured on soil with 12 kPa of cohesion and 33 degrees and holds for that soil only.

The length of slip after which firm soil has lost its cohesion, 2 cm in the scenes, was picked, not
measured. It matters: a slice about 5 cm thick cut off by a blade at 45 degrees in cells of 2 cm stays in one piece
up to 45 cm long with 2 cm of slip, and breaks into pieces of up to 12 cm with 1 cm. A slice of thickness `t` that
sticks out past the blade breaks off by its own weight at the latest at a length of
`sqrt(tensile strength * t / (density * g))`, 10 cm here, so with the 16 cm of the blade's face pieces longer than
26 cm should not last, nor longer than 36 cm with the 12.5 kPa the soil really holds. With 2 cm of slip it hangs
together too well. Finer cells do not change that: in cells of 1 cm the longest piece is 48 cm. The test
`a_slice_breaks_where_it_can_no_longer_carry_itself` shows it and is left out of the usual runs until the length
has been measured.

With 1 cm of slip a plate pressed in a second time carries 83 % of what soil that never crumbles does, against 92 %
with 2 cm. Soil that only swings crumbles too: a layer of 15 cm sheared by 1 mm to and fro for 10 s, 6.5 times a
second, keeps 7 % of its cohesion with 2 cm and nothing with 1 cm; one of 50 cm keeps all of it with both.

The cut itself blurs over the cells. Cohesion left after the same cut, in the middle of the bed, by depth under
the edge of the blade:

| cell | 1 to 2 cm | 2 to 3 cm | 3 to 4 cm | 4 to 5 cm |
|---|---|---|---|---|
| 2 cm | 1 to 5 % | 42 to 53 % | 70 to 81 % | 81 to 91 % |
| 1.5 cm | 50 to 54 % | 84 to 87 % | 94 to 95 % | 95 to 98 % |
| 1 cm | 84 to 86 % | 98 % | 100 % | 100 % |

So the ground left behind by a tool is softer than it should be down to about two cells under its edge.

The spacing of the clods is a property of the rule, not of soil. A slice 23.5 cm thick, cut by a blade at 45 degrees
with 0.6 cm of slip, broke into 8 bands over 1.2 m in cells of 1.5 cm and into 6 in cells of 2 cm: about ten cells
apart both times. With 0.6, 1.0 and 2.0 cm of slip the bands were about as far apart. A slice of 12 cm kept almost no
clods. This was one run each on the reference solver; do not read clod sizes from it.

A slice breaks into slabs, and the crumbled bands between them are about as wide as three cells, wider than cracks
in a real field. Cut 19 cm deep by a blade at 45 degrees in cells of 1.5 cm with 1 cm of slip, the longest piece
stays at about 35 cm over the first metre and is 26 cm after 1.2 m, and half of the lifted soil has lost all its
cohesion. Whether the bands get narrower with the cells has not been tested. `loose_density` changes none of this.

### Loose soil

Loose layers under about 6 cells high creep instead of falling, and more slowly with smaller steps, because the
transfer between grains and grid takes out speed at every step. A layer 4 cells high that had to fall sank by
26 mm in half a second with steps of 765 microseconds, and by 13 and 4.3 mm with steps of 191 and 48.

A slope of soil without cohesion, 20 cm high and at 39 degrees, which has to come down to 28.6
(`atan(sin(33))`), in steps of 58 microseconds:

| cell | grains per cell | way in the first second | slope after 2 s |
|---|---|---|---|
| 3 cm | 8 | 3.0 mm | 38.6 degrees |
| 2 cm | 8 | 18.5 mm | 37.5 degrees |
| 1.5 cm | 8 | 44 mm | 29.9 degrees |
| 1 cm | 8 | 115 mm | 26.9 degrees |

How the grains lie at the start matters too. In a piece 24 cm wide, with 1.5 cm cells and 8 grains per cell,
three beds that differ only by a shift of the lattice by less than one grain spacing went 49.6, 47.2 and 40.4 mm
in the first second. A single run at one setting is therefore no better than about 10 percent either way, and a
difference of that size between two settings means nothing until several placements have been compared.

Such a slope of 3 cm cells stands too steep for seconds. With 1.5 cm it ends about 3 degrees steeper than with
1 cm and needs 1.9 s instead of 0.6 to come down to 30 degrees. The way in the first second more than doubles
with each finer cell down to 1 cm, so its true value is not known.

The transfer takes out speed at every step, which slows such slopes, but how much of the whole effect that is has
not been settled. By its formulas a layer 5 cm deep, still at its foot and free at its top, loses per step 1.6 %
with cells of 3 cm, 0.35 % with 2 cm, 0.11 % with 1.5 cm and 0.023 % with 1 cm, about the fourth power of the
cells across it. At 3 cm twice the step gave 2.1 to 2.5 times the speed, as such a loss would.

The numbers do not fit, though. The speed over the depth, measured in the second quarter second, and the highest
speed the loss alone would allow a layer of that depth on this slope:

| cell | step | depth of the moving layer | measured at the surface | allowed by the loss |
|---|---|---|---|---|
| 3 cm | 117 microseconds | 7.6 cm | 6.7 mm/s | 70 mm/s |
| 3 cm | 58 microseconds | 7.3 cm | 2.7 mm/s | 30 mm/s |
| 2 cm | 58 microseconds | 6.7 cm | 20 mm/s | 104 mm/s |
| 1.5 cm | 58 microseconds | 5.9 cm | 54 mm/s | 205 mm/s |

The depth is that of a quarter wave with the same flow and the same speed at its top. So something else holds
these slopes back as well, or the picture of a long even layer is wrong for a slope 20 cm high.

Sand that is thrown apart and lands stays too loose. A grain remembers how far the soil around it has opened
(`volume_gain`) from the motion that the grid shows it, and after a throw that is not the true opening. A bed
15 cm deep in cells of 3 cm, mean height of its grains after 3 s, packed at 75 mm:

| bed | dry sand |
|---|---|
| only lifted | 74.7 mm |
| thrown up at up to 4 m/s | 98.5 mm |
| thrown up at up to 8 m/s | 104.5 mm |

Two beds of the same grains laid at 0.4 of the full density show the cause: the one that remembers its
opening falls to 93 mm in 0.2 s, the one that does not stands at 188 mm and carries its whole weight.

Two ways to correct the opening from the grains really there were tried and are not built in. Raising it where
the grains lie too far apart brought thrown sand to 78.0 mm, but only for 2 of 9 pairs of its two thresholds, and
made a wheel under 60 N sink 15 % deeper and pull 15 % more on sand that had never opened. Moving the openings
around every grain by their mean error, without thresholds, brought it to 89.6 mm and changed the pull by 46 %.
With two grains to a cell side an opening cannot be told from the unevenness of the grains, a surface or a body.

Grains followed behind a rotary tiller, by the layer they end in, against the
old surface; the opening is the logarithm of the volume, the true one counted in fixed cubes of 6 cm:

| layer | grains | true opening, 0.65 s and 2.2 s after the blades | remembered |
|---|---|---|---|
| 5 cm under it to the surface | 6992 | 0.95, 0.72 | 0.63, 0.39 |
| up to 5 cm over it | 2745 | 1.86, 1.29 | 1.21, 0.49 |
| 5 to 10 cm over it | 672 | 2.62, 1.90 | 1.72, 0.47 |

Only grains count that were in the same piece of ground, 0.8 m long and 1.4 m wide, and less than 0.6 m over
the old surface in all four pictures between the two times.

Counted in the space each grain really sees, 1.5 cells around it, the memory is right at first. Half a second
after the blades 37 % of the crumbled grains remember nothing and lie in soil of 0.87 of the full density; the
others remember 1.08 at a true opening of 1.09. It gets lost later, in soil that lies and slowly sinks. After
4.3 s 57 % remember nothing, but the soil around them has 0.64 of the full density. Neither a layer that falls onto
others at up to 3 m/s nor one whose grains fly apart at up to 3 m/s loses it. So the memory of soil that was thrown
and came to lie is not reliable.

`loose_density` therefore says how densely crumbled soil lies. Soil that has a `tear_strain` and none of its
cohesion left carries nothing until its density reaches that share of the full one. The density is counted from the
grains around, against the mean one of the material where that varies. The density of loose soil in such a scene is given, not computed; its height, its shape and how fast it comes down are
computed. Sand and soil with any cohesion left keep their rules.

What a grain remembers counts only up to a limit. A grain that flies alone sees 2 to 5 % of the full density and
opens by up to 3.5; if it kept that, it would carry nothing after it has landed among others. Behind the tiller
below, 31 % of the grains in soil denser than 0.85 were like that, with the limit 0.5 %. Forgetting everything does
not work either: soil at rest opens by about a millionth all the time, and 78 of 1000 grains then took up load or
dropped it in every step, with the limit 0.04. The limit is the relative scatter of the density that grains see,
`0.15 n^(-5/6)` with `n` grains per cell: 0.027 at 8, 0.054 at 3.4.

A grain reads the density only if at least 1 % of its surroundings, by weight, lies outside bodies. Deep in the edge
of a tool it may reach nothing but one far node, whose mass is rounded to nothing on the card. It then keeps what it
remembers.

Soil or dust thrown sideways against a wall or a body packs too densely at its foot, to 1.4 times the density of
undisturbed ground in cubes of 3 cm and more in single cells, so do not use `loose_density` for that. Grains arrive
one by one in a cell that is already full, and none of them is pressed: in such a corner the grains came twice as
close together and recorded 0.2 % of compression. Where a tiller throws crumbled soil onto one place in the open the
same can happen under the surface. Single grains falling straight down also lie closer than they should, at 0.67 to
0.75 in the lowest cell for a value of 0.65.

For firm field soil behind a rotary tiller 0.78 is measured. Ponjican et al. (2009), "Tillage using a rotary tiller and its effect on soil volume
weight", Letopis naucnih radova 33(1), 175-183, table 1, measured a chernozem before and after a rotary tiller
10 cm deep. In wheel tracks at about 1400 kg/m^3 dry, four settings on two fields left 0.73 to 0.84 of the density,
0.78 on average. The paper does not say whether the samples taken afterwards lay in former tracks, nor how long
after. That the 1700 kg/m^3 of the scenes are soil with about 20 % of water, 1420 dry, is an assumption made here.
Soil that is less firm to begin with loses less: 0.83 and 0.95 beside the tracks.

A piece of ground 24 cm wide from behind a rotary tiller, cells of 1.5 cm, left alone; height over the old surface
and density from 10 cm under it to the top:

| `loose_density` | start | after 0.25 s | after 1 s | after 2 s |
|---|---|---|---|---|
| none | 14.8 cm, 0.35 | 14.1 cm, 0.36 | 12.7 cm, 0.38 | 11.8 cm, 0.39 |
| 0.6 | the same | 4.7 cm, 0.58 | 3.7 cm, 0.62 | |
| 0.667 | the same | 3.5 cm, 0.63 | 2.5 cm, 0.67 | |
| 0.78 | the same | 1.8 cm, 0.72 | 0.8 cm, 0.78 | 0.5 cm, 0.79 |
| 0.8 | the same | 1.5 cm, 0.74 | 0.5 cm, 0.80 | |

The value is a lower limit. The density differs from grain to grain and the soil rests only when most of them
have reached the value, so it comes to lie up to 6 % denser: with 0.78 the 6 cm under the old surface have 0.81
after 2.75 s and 0.83 after 10 s. Reckon with that when you enter a measured density. The soil creeps on for
seconds, ever more slowly, as soil without the value does too: with 0.78 the same layer sinks at 2.0 mm/s after 1 s,
0.55 after 2 s, 0.06 after 5 s and 0.01 after 10 s.

Where the walls of the domain or a body cut off part of what a grain sees, that part is taken out, or crumbled soil
would pack too densely in a layer about one cell thick on a tyre or a wall. A body counts as flat within a cell and
a half, so at an edge thinner than a cell, as on a plough share, too much is taken out and crumbled soil carries a
little too early. Thin colliders are not taken out.

Each face of the domain box is a frictional wall or, with
`GranularConfig::with_mirror`, a mirror plane: zero normal velocity both ways
and a free tangent, so half a symmetric scene runs as the whole. Grid nodes
start on `domain_min`, so a mirror there always holds nodes; a mirror on a
`domain_max` face must be a whole number of cells away, and the world refuses
any other span with an error naming the nearest valid ones. Particles are
clamped to the domain box, so a mirror plane off the nodes would put the
grid's symmetry plane and the particles' plane apart.

A mirror plane is exact only for a symmetric bed. Grains placed with a small
random offset press a little differently on two mirrors that face each other, and
the mirrors take up the difference: in a small test block this put 0.36 % of the
grains' momentum into the bed. Every scene with a mirror plane and grains placed
at random has it.

## Natural variation

Real soil is never the same in two places. With `GranularMaterial::variation`
every grain carries two standard deviates: one scales cohesion and tensile
strength (lognormal, with the mean kept), the other the friction angle and
the density together. `Variation` holds their coefficients of variation, the
scale of fluctuation `d` over which neighbours resemble each other, with a
correlation of `exp(-pi r^2 / d^2)` at a distance `r`, the share of the
variance each grain has for itself, and a seed. The deviates follow from the
seed and from the place where a grain is created, and travel with it.

The smooth field is the part that matters. A share of the grain's own averages
out over the grains that act together: over a 10 cm cube of 125 grains it
leaves 9 % of its scatter, the field of `Variation::natural` most of it.

`Variation::natural` lies within the ranges Phoon and Kulhawy collect. Its
length of 20 cm is not theirs: it is a choice for pits of a few metres, so that
soil differs within them. Published are 0.1 to 2 m downwards in cone soundings,
and tens of metres along the ground.

The code of a grain takes no memory of its own. It fills the upper 16 of the
24 whole bits of the `f32` that names the material. Code 0 is a grain without
variation and gives the results of the plain material bit for bit. That is
the default, in the examples as well: a scene switches it on in the material it
gives its ground, and of them only `mud_stuck` does. Sand on the card does not
repeat bit for bit from run to run in any case, since the forces of the grains
are added up in no fixed order.

Variation makes poured heaps stand steeper. Heaps about 10 cm high, of sand
with a friction angle of 33 degrees, their slope averaged over twelve sectors:

| Heap | Slope, degrees | Seeds |
|---|---|---|
| even sand | 31.2 | one heap |
| all three, from grain to grain only | 31.1 | one heap, not by sectors |
| friction, patches of 2 cm | 32.7 | 32.2, 32.7, 33.2 |
| friction, patches of 4 cm | 34.3 | 32.9, 34.6, 35.5 |
| friction, patches of 8 cm | 33.4 | 30.7, 32.9, 36.4 |
| all three, patches of 4 cm | 34.7 | 33.1, 34.9, 36.0 |
| cohesion only | 31.3 | one heap |
| density only | 30.4 | 30.3, 30.5, 30.5 |

Patches of ground with a friction of their own give 1.5 to 3.5 degrees more than
even sand; friction that differs from grain to grain changes nothing. Probably
the strong spots hold the slope up while the weak ones run off; that was not
measured. Three seeds a case say little about the size of the effect: with
patches of 8 cm they lie 6 degrees apart. Six further seeds with all three in
patches of 4 cm gave 33.7 to 35.8 degrees, 34.7 on average, and 35.6 with twice
the scatter. No sector was steeper than 42 degrees, the friction angle of the
strongest grains.

## Stepping

```rust,ignore
use molla_granular::{Emitter, GranularConfig, GranularMaterial, GranularWorld};

let engine = molla_granular::engine()?;
let cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.6, 0.5]);
let mut sand = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
sand.add_emitter(Emitter::new([0.0, 0.5, 0.0], [0.0, -1.0, 0.0], 0.03, 1.0));
for _ in 0..600 {
    sand.step(1.0 / 60.0)?;
}
let grains = sand.read_particles()?;
```

`step(dt)` splits `dt` into substeps bounded by the CFL number and
`max_substep`, encodes them in chunks of 16 per submit, and returns the
substep count. Colliders and bodies act on grid nodes; `body_load(id)` is the
mean wrench the medium exerted on a body over the last step, with torque
about the collider centre.

Grains pass through a solid thinner than about four cells: the grid holds
them only at the nodes inside it, and a grain past its middle is let out on
the far side. `thin_colliders()` lists the colliders and bodies under
`HOLDING_CELLS` cells with their thickness in cells, and `set_colliders` and
`add_body` warn about each of them once.

The hold of these nodes is also softer than it should be. A 12 cm pile of dry sand
on a plate four cells thick, friction 0.5, swings with a period of 0.036 s; a column
held at its foot takes four times its height over the speed of sound, 0.028 s.

### Slow grains far from the origin

The place of a grain is a single precision number, and what a step moves it is rounded to the
spacing of these numbers. With steps of 48 microseconds a grain 0.5 to 1 m from the origin stands
still below 0.6 mm/s along that axis, one 16 to 32 m away below 20 mm/s, and just above these
speeds it moves in jumps of twice as much. Slow creep along a long strip is lost.

`exact_places` carries along what was rounded away and adds it at the next step. It takes no more
memory, and the sort and saved states keep it. A grain that wakes from resting ground starts
without it: a resting tile stores places in 65535 parts of its size, which is coarser than what
is lost. The setting is off by default, because worlds with it move differently in the last digits.
On, a step on the card takes about 2 % longer: 1.12 against 1.10 ms with 1.2 million grains, mean of
12 rounds, the ratio of a single round between 0.94 and 1.09.

Even with the setting off, results on the card differ in the last bits from those of versions
without it, because the compiler builds the changed shader differently. On the processor every bit
stays. More than a few thousand grains do not repeat bit for bit on the card in any version.

### Thin blades

`Collider::with_thin(true)` lets a box of any thickness part the sand: a plate, a
share, the wall of a trailer. Each grain near it remembers which face it is on.
Grid nodes on the other side get nothing from the grain. When it gathers its
velocity they are replaced by its own motion and stress, stopped once at the face
with Coulomb friction, and what that takes from the grain goes to the blade as
force and torque. A grain that still ends up past its face is moved back onto it
without a change of speed. The method follows the compatible particle in cell
transfer of Hu et al. (2018), [47] in the acknowledgements, and changes nothing
where no blade is near.

On the reference solver, at 20 mm cells and a blade 8 mm thick:

| check | result |
|---|---|
| weight of a resting pile on the plate | within 1 % |
| friction force over normal force, plate dragged at a coefficient of 0.3 | within 5 % |
| grains that pass a blade pushed at 6 m/s | none |
| force from the sand on one face when the other is loaded too | within 1 % |
| lowest grains above the face, against a plate four cells thick, at four positions in the grid | within 0.025 cells |
| period of a resting pile's swing | 0.0266 s against 0.0280 s for a held column |

A smooth plate at rest is the test that shows a faulty contact. With a friction of
0.5 the grains stood still wherever they were and every force was right, while on a
smooth plate they gathered against the face.

Thin blades are not for long pushes yet. A blade pushed through dry sand at 1.4 m/s on
the reference solver gathers sand in the first cell ahead of it. The density there, with
1 at the start, averages 1.53 over cells 31 to 40 of travel and reaches 1.62 at cell 40,
where a board four cells thick keeps 1.05. An earlier count gave 1.7 after 31 cells, with
a lower lid on the box and over another range of heights. The blade also needs 14 % more
force than the board. Counting the way a grain is put back as compression takes away only
a third of it (1.37 over cells 31 to 40), so the cause is open.

### Tools that hold sand at their edges

Within one and a half cells of an edge an ordinary collider lets sand slip through, however thick it
is. `Collider::with_tight(true)` stops that for a box, a disc or a distance grid. A grain that comes
in remembers the face it came in by. Its speed deeper into the body is taken down the more, the
nearer it is to half a cell, or to the middle of a thin body, and the body gets the momentum it
loses. Nothing is moved back, and a grain that wants to leave may.

Slowing alone lets a layer grow in the body without end: the grains are squeezed between the face and
the depth they may reach, and their record of strain misses it, so no pressure keeps more soil
out. The squeeze is therefore added to the record, and while the grains by their record would take
more room than there is, they are pressed together at the pace at which the body moves by a cell.

On the reference solver, a blade four cells thick and twelve wide, its edge 5.55 cells deep in dry
sand, cells of 2 cm, 1.4 m/s; the layer in cells over the whole face, one run each:

| cells of travel | 10 | 40 | 80 | 120 | 160 |
|---|---|---|---|---|---|
| ordinary | 1.53 | 2.60 | 3.28 | 3.78 | 3.90 |
| tight | 0.66 | 0.84 | 0.88 | 0.99 | 1.05 |

The layer still grows by about 7 % over the second half, while the heap ahead grows by a quarter.
The density in the cell ahead reaches 1.10. About a fifth of
the grains in the layer stay for more than 40 cells of travel, against 31 % in the ordinary blade.

In firm soil the layer stays at 0.8 to 0.9 cells, but the cell ahead is looser than at an ordinary
blade, 0.77 to 0.88 against 0.92 to 0.95. Why is open.

| check | ordinary | tight |
|---|---|---|
| sand through a blade 2.8 cells thick, beside its edges | 6.4 % | none |
| push of sand at rest on a wall and a floor | 7.274 and 36.450 N | the same within 0.001 % |
| momentum and turn of sand and body together | | kept to rounding |

It is off by default, and nothing changes where no body is tight.

### Boards and shares in firm soil

An ordinary collider holds the grid nodes inside it, so soil lies up to half a cell deep
in its faces and some slips past its lower edge. The numbers are from the reference solver
in soil with 12 kPa of cohesion, 33 degrees of friction and 1700 kg/m3 that crumbles over
20 mm of slip, at 1.8 m/s and 19 cm depth; one run each, and stretches of 0.3 m scatter by
about 5 %.

A straight board 12 cm thick, over 0.9 to 1.2 m of travel:

| cells, grains per cell | skin in the face | new soil slipping under the edge | pull per metre |
|---|---|---|---|
| 3 cm, 8 | 2.1 cm | 6.3 % | 20.6 kN |
| 2 cm, 8 | 1.4 cm | 4.1 % | 22.9 kN |
| 1.5 cm, 8 | 1.1 cm | 3.0 % | 23.0 kN |

A plough share of the same thickness at 3 cm cells misses its limit: 10.1 % of the soil it
newly displaces passes it, where 5 % were allowed, and 8 % if the size of the cells
explains them. Two thirds of that slip past the lower edge, 2.1 % leave at the back and
1.3 % along the inner side. Another 4.9 % of the soil in
its way got behind it without having lain in its faces. A first count had 11.3 %, most of
it at the face: it took grains that rub on the face for grains behind the share, and the
guess that they went over the top edge was wrong.

At 1.5 cm cells about 7 % is to be expected: an estimate that carries the halving at the
straight board's edge over to the share, which was not run that fine.

Nearly all the soil that slips past the lower edge started within one cell above it or
below it, so the size of the cells explains it. At the straight board that is 99.8 % of it
at 3 cm cells and 96 % at 1.5 cm; 28 and 38 % of it started below the edge, so it
was never in the board's way. At the share it is 91 %, both after 0.6 m and
after 0.9 m of travel; 4 % started more than two cells above the edge.

What changes the pull of the straight board at 3 cm cells, each change on its own; they do
not add up:

| change | pull per metre | against 20.6 kN |
|---|---|---|
| 35 cm wide with soil beside it instead of endless | 26.0 kN | +26 % |
| down to the floor of the bed | 14.7 kN | -29 % |
| cohesion of 6 kPa | 14.9 kN | -28 % |
| friction on the board 0.2 instead of 0.4 | 17.0 kN | -17 % |
| sharp underside rising at 30 degrees | 19.0 kN | -8 % |
| crumbling at any pressure | 19.6 kN | -5 % |
| crumbling over 10 mm of slip | 19.8 kN | -4 % |
| 36 cm of soil below the edge instead of 12 | 20.4 kN | -1 % |

Two shares pull about 15 kN, 1.9 times what ASABE D497 gives for medium soil and 2.9 times
that for coarse soil; the standard itself is good to 40 %. None of the changes explains it.
The cohesion is that of a light soil measured in the field (Schjønning 1991).

### Grains per cell

With few grains in a cell their arrangement matters. Density in the first two cells ahead
of the straight board, 1.5 cm cells, by two counts:

| grains per cell | 0 to 0.3 m | 0.3 to 0.6 m |
|---|---|---|
| 8, regular | 0.99, 1.01 | 1.01, 1.03 |
| 3.1, regular | 1.05, 1.10 | 1.34, 1.37 |
| 3.4, each at a random place in its own cube | 1.01, 1.03 | 1.03, 1.06 |

The regular 3.1 pack together without recording it. Whether the random places or the
slightly higher number prevents that is open. The random places keep the density over a
longer way too: 1.04 and 1.07 over both 0.6 to 0.9 m and 0.9 to 1.2 m, one run. In single
cells of travel the top third of the depth reached 1.18.

### Volume drift and gaps

The volume that the grains record drifts from the space they take where a tool stirs
the sand for long. An upright board four cells thick, pushed through dry sand at
1.4 m/s on the reference solver, leaves the sand 1 to 4 cells ahead of it denser than
the grains record. Far ahead of the board the two agree within 0.3 %.

| travel, cells | recorded volume over space taken, mean | highest |
|---|---|---|
| 1 to 20 | 1.001 | 1.022 |
| 21 to 40 | 1.026 | 1.055 |

The cause is open, and so is whether the drift levels off on a longer way.
Taking the recorded volume from the space instead changed the force on the board by no more
than the scatter of about 5 % between stretches of the way.

Two bodies of sand that move towards each other stop about one cell apart,
because both already share the grid nodes between them. The gap stays open as a
crack, for instance where the two sides of a silo's funnel meet. Two blocks
pressed together by gravity kept 1.0 to 1.2 cells at both 1 cm and 5 mm cells,
so smaller cells make the gap smaller but do not close it.

## Sparse grid

The grid stores only the 4x4x4 node blocks that particle stencils touch, so
memory follows the grains rather than the domain box: a heap in a 60 m box
takes the same storage as in a 0.8 m one. Each substep hashes the blocks
under the particles into slots, then runs the grid update over the active
slots only. The slot count starts at `block_capacity` and doubles whenever a
step fills more than half of it. Each step first copies the particles to a
checkpoint; a step that outgrows the grid is rolled back to it, the grid
grows, and the step runs again, so only running out of device memory is an
error. `grid_usage()` reports the peak block count, the steps run again and
the bytes held by the grid, the particles and the checkpoint.

## Living ground

`LivingGround` keeps ground as grains only near bodies and moving colliders.
The rest is packed away in square tiles and acts as a solid, so memory and
time follow the disturbed area, not the size of the field. A tile turns to
grains before a load reaches it. It rests again once, for `rest_time` seconds, no more than a
share `strays` of its grains go farther than `still` cells from their places without coming
back within `swing`, and neither the whole tile nor any block of two by two cells at its top
moves faster than `creep` cells per second. Places are renewed every `rest_time`.

Only tiles wholly inside the solver's box can be grains. Soil thrown beyond them wakes nothing there: the wall of
the box holds it, and `counts().outside` says how many tiles that were. A body that comes so near to the side of
the box that ground beyond it had to wake is refused with an error.

`rest_beyond` puts tiles farther than a given distance from every body to rest
even while grains in them creep. It is off by default and an approximation:
the motion left there is cut off. `counts().cut` says how many tiles it took.

Known limits:

- Behind a lugged wheel on dry sand 0.4 m deep up to 98 tiles were awake over 8 m, and none
  longer than 3 s after the wheel had passed. On cohesive soil (12 kPa, 15 MPa, 0.5 m deep) it
  was up to 86, and at most 1.3 m behind the wheel.
- A wheel does not run on it quite as on ground that is grains throughout. For a tractor wheel of
  0.85 m radius under 18 kN in cells of 3 cm, means of three beds over the second half of 2.5 m:

  | ground | pull | depth |
  |---|---|---|
  | dry sand, 142 mm deep | +1.0 % | -1.0 mm |
  | cohesive soil, 47 mm deep | -0.2 % | -0.01 mm |

  On one bed of sand over 6 m the difference did not grow with the way: the depth was 0.75 mm less
  between 2 and 4 m and 0.66 mm less between 4 and 6 m, and the pull differed by no more than it
  scatters. 6 m were measured, longer ways were not.
- Steep heaps in coarse cells take long to come to rest. A heap of dry sand, 24 cm high and 50 degrees
  steep in cells of 2.5 cm, had 19 of 72 tiles awake after 40 s; all that crept faster than `creep` were
  steeper than its friction angle of 33 degrees, at 37 to 45. Its shape was within 0.05 cells of
  that without resting. Real sand would come down far sooner: coarse cells hold slopes too steep, see
  [loose soil](#loose-soil), and tiles of about 48 degrees already rest there.
- A heavy object dropped on ground at rest sinks too little when too little ground wakes around it. A steel ball
  20 cm across, dropped 0.4 m on dry sand in cells of 2.5 cm, against ground that is grains throughout, where it
  goes 137 mm deep, on three beds:

  | `wake_margin` | in ball diameters | depth against grains throughout |
  |---|---|---|
  | 10 cells | 1.25 | 4.5 to 4.8 mm less |
  | 20 cells, the default | 2.5 | 1.1 to 1.7 mm less |
  | 30 cells | 3.75 | 0.7 to 0.9 mm more |

  With 10 cells that is 3.5 % too little, with the default about 1 %. The error changes its sign between 20 and 30
  cells, and the ground of the test ends at 40, so no margin is shown to be enough.

`GranularConfig::with_grain_spacing` lays the grains at a distance of its own, for a number of them in a cell that is
no cube: 1.04 cm in cells of 1.5 cm gives 2.97. Each grain stands for the cube of the distance, so the density stays
that of the material. A tile must be a whole number of cells and of grains; anything else is refused.

## Handing the state to a renderer

A renderer that runs on `wgpu` can draw the grains without fetching them. Molla then works on the
renderer's device, and the renderer binds the solver's own buffer:

```rust
let engine = Engine::from_device(device.clone(), queue.clone(), None);
let mut sand = GranularWorld::new(&engine, config, GranularMaterial::dry_sand())?;

// For every picture:
sand.step(1.0 / 30.0)?;
let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
    label: Some("grains"),
    layout: &pipeline.get_bind_group_layout(0),
    entries: &[wgpu::BindGroupEntry {
        binding: 0,
        resource: sand.position_buffer().as_entire_binding(),
    }],
});
// ... and in the pass: pass.draw(0..sand.particle_count(), 0..1);
```

- The buffer holds one `vec4<f32>` per grain: the place, and its tag in `w`. The shader reads it as
  `var<storage, read>`.
- **Ask for the buffer anew after every step.** It changes when the grains are sorted.
- `velocity_buffer` and `id_buffer` have the same order.
- With `Worked`, the count also holds the frozen grains at the edge of ground at rest.
- The device needs the limits molla asks for, and for full speed the feature `SHADER_FLOAT32_ATOMIC`.

`cargo run --release -p molla-granular --example shared_device` is the whole program.

Of a field of columns take only what changed. `Field::changed` gives the tiles of 32 by 32 columns
that changed since the last call, and every reader keeps its own number:

```rust
let (next, tiles) = field.changed(seen);
for tile in tiles {
    let [x, z] = field.tile_columns(tile);
    for (i, k) in z.flat_map(|k| x.clone().map(move |i| (i, k))) {
        let column = field.column(i, k).unwrap();
        mesh.set_height(i, k, field.surface(column));
    }
}
seen = next;
```

Where the renderer has another device, `read_positions` fetches the grains. Measured with a whole
tractor at 30 pictures a second on an RTX 4080, in seconds for each simulated second:

| Scene | Grains fetched | Changed tiles read |
|---|---|---|
| `live_plough`, 65,000 grains, 8,900 columns a picture | 0.020 | 0.002 |
| `live_tiller`, 38,000 grains, 6,100 columns a picture | 0.012 | 0.001 |

## Coupling with `RigidWorld`

`molla::solvers::granular_coupling` (feature `gpu`) links rigid bodies to the
medium. Each `GranularLink` names a body, a collider shape and its pose in the
body frame:

```rust,ignore
use molla::granular::ColliderShape;
use molla::solvers::granular_coupling::{GranularCoupling, GranularLink};

let links = vec![GranularLink::new(wheel, ColliderShape::Cylinder {
    radius: 0.05,
    half_height: 0.0125,
})
.with_friction(0.5)];
let mut coupling = GranularCoupling::new(&rigid, &mut sand, links, 8)?;
coupling.step(&mut rigid, &mut sand, 1.0 / 60.0)?;
let load = coupling.load(0);
```

An engine, a drive or a controller that has to answer the medium within the step
goes into `step_with`. The closure moves the rigid world over one exchange, with
the load of the medium already on the bodies, and may take smaller steps:

```rust,ignore
coupling.step_with(&mut rigid, &mut sand, dt, |world, h| {
    let torque = drive.torque(world, h);
    world.step_with_forces(h, |_, _| false, |_, _, _, wrenches| wheel.push(torque, wrenches))
})?;
```

It fails when the closure moves the world by another time than the exchange.

Per exchange the proxy body takes the rigid body's pose and twist, the medium
advances, and the proxy's mean load is added to the rigid body as a world
wrench about its centre of mass for the same interval, then removed. The
wrench goes through the persistent body force, not a host force callback.

During an exchange the proxy also carries what the rest of the rigid world put
on its body over the exchange before: the weight on its suspension, the engine
torque, contacts with other bodies. Without it a light wheel under a heavy car
is thrown up by the grains and put back at every exchange, which keeps the
grains under it moving. In `make test-granular-coupling` a 0.2 kg wheel under
a 7.8 kg sprung load rests like one body of 8 kg, with the grains below it
moving at 0.03 mm/s, and the momentum a wheel and its load lose is the momentum
the grains gain. Proxies are not held inside the domain box, so a vehicle can
drive in over ground that only the rigid world knows. The `sand_drift` and
`mud_stuck` examples drive whole cars this way.

`mud_stuck` compares the torque the clay puts on the spinning rear wheels with
two estimates. Slow wheels are taken as the drum a shear vane cuts out: the
strength of the clay over the buried tread and sides. At full gas the torque
that brings the mud between the lugs to the speed of the rim is added, density
times tread width times lug height times speed squared times radius. That only
a layer as high as the lugs is carried along is an assumption.
Both estimates hold for a wheel pressed into clay all round. The slow one is a
check, within 35 %. At full gas the wheels turn in the hollow they have cut, so
that value is reported without a limit, as is the mass of mud thrown back, for
which there is no measurement to compare with. The strength of the clay, 5 kPa,
is chosen, not measured.

## Wheel on medium sand against Agarwal et al. 2019

`make test-granular-agarwal` drives wheel C of Agarwal, Senatore, Zhang,
Kingsbury, Iagnemma, Goldman and Kamrin, "Modeling of the interaction of
rigid wheels with dry granular media" (arXiv:1901.10667, 2019), across their
medium sand (MS) at 130 N and compares it with their forced-slip measurements
(Fig. 11) and with their own MPM. Their continuum model is the one molla
uses (sec. 4): "a Drucker-Prager yield criterion, incompressible plastic
shear flow, and cohesionless response in extension whereby the material
becomes stress free when below a critical density", run "with very stiff
elastic response".

| | paper | lane |
|---|---|---|
| wheel | wheel C, a "Smooth Wheel" of radius 130 mm and aspect ratio 1.23 (Table 2), "an aluminum cylinder coated with MMS", surface friction 0.55 (sec. 6.3) | rigid cylinder, radius 0.13 m, width 0.16 m, rim friction 0.55 |
| sand | MS, grain density 2600 kg/m^3, packing fraction 0.6 (Table 1), "repeatable consistent loosely packed conditions" (sec. 9.3) | 1560 kg/m^3, Drucker-Prager cone, Young's modulus 16 times `dry_sand()` |
| bin | "The container width is 0.6 m, while the soil depth is 0.16 m." (sec. 6.1) | 0.16 m deep; half of a 0.4 m bin mirrored at the wheel's mid-plane, frictionless far wall |
| their MPM | plane strain, 200 x 200 grid on 1 m x 1 m, 2 x 2 points per cell, internal friction fitted to zero-slip sinkage (sec. 6.2, 8) | 3D, 5 mm cells, 2 x 2 x 2 points per cell, friction angle fitted the same way |

Bins 0.3 and 0.4 m wide give the same zero-slip run within 0.3 N and 0.2 mm,
so the bench's 0.6 m adds nothing. Plane strain does change the fit: at the
angle that fits the slab (21.75 deg) the 3D wheel sinks 24.2 mm against the
slab's 14.1 mm. Like the paper, which found the friction "which when used in
the MPM simulation results in the same sinkage found experimentally ... once
(for the zero-slip case)" (sec. 6.2), the lane fits the angle once, in the
bin, at zero slip:

| friction angle | pull N | torque N m | sinkage mm |
|---|---|---|---|
| 21.75 | -25.7 | 2.91 | 24.2 |
| 24 | -16.9 | 2.98 | 14.3 |
| 24.4 | -17.2 | 2.95 | 13.5 |
| 25 | -14.7 | 2.79 | 10.7 |
| 28 | -6.4 | 2.80 | 4.5 |
| measured | -4.48 | 3.29 | 12.86 |

The other eight slips are predictions. Their MPM values are read from the
dashed curves of Fig. 11 and reproduce their Table 5. Each cell gives pull (N),
torque (N m) and sinkage (mm):

| slip | lane | measured | their MPM |
|---|---|---|---|
| -0.7 | -58.02, 0.42, 24.21 | -60.22, -0.17, 6.69 | -44.99, 1.40, 13.47 |
| -0.5 | -46.44, 0.89, 19.42 | -51.61, 0.02, 13.45 | -38.99, 1.50, 10.80 |
| -0.3 | -31.85, 1.70, 14.54 | -38.66, 0.35, 12.86 | -32.47, 2.40, 9.52 |
| -0.1 | -22.48, 2.58, 14.05 | -21.81, 1.05, 9.64 | -20.98, 2.78, 7.60 |
| 0 | -17.19, 2.95, 13.51 | -4.48, 3.29, 12.86 | -14.46, 3.13, 7.60 |
| 0.1 | -9.83, 3.77, 14.13 | 6.53, 5.05, 13.47 | -9.05, 3.90, 9.25 |
| 0.3 | 1.29, 5.75, 19.57 | 18.06, 7.16, 17.90 | 2.14, 5.90, 14.27 |
| 0.5 | 10.89, 7.32, 25.88 | 21.13, 8.17, 21.07 | 12.91, 7.40, 20.02 |
| 0.7 | 17.76, 8.25, 31.58 | 24.98, 8.72, 28.81 | 21.86, 8.40, 26.71 |

| mean absolute error over the nine slips | lane | their MPM (Table 5) |
|---|---|---|
| drawbar pull | 8.68 N | 9.74 N |
| driving torque | 0.97 N m | 1.17 N m |
| sinkage | 4.46 mm | 3.45 mm |

The comparison is like for like at the paper's 5 mm cell, and it is not grid
converged. On a plane-strain slab at slip 0.3, the one slip measured on both
grids, halving the cell moves each quantity by:

| slab, slip 0.3 | 5 mm | 2.5 mm | change | nine-slip lead over their MPM, bin | measured spread |
|---|---|---|---|---|---|
| drawbar pull | -13.54 N | -18.27 N | -4.73 N | 1.06 N | 1.39 N |
| driving torque | 5.24 N m | 5.15 N m | -0.09 N m | 0.20 N m | 0.11 N m |
| sinkage | 22.36 mm | 22.34 mm | -0.02 mm | - | 5.58 mm |

Torque is better than their simulation, and it moves less than its lead when
the cell is halved, so that result stands, on the slab. Pull moves 4.73 N, more
than its 1.06 N lead and in the direction that widens the driven-pull gap, so
the lead on pull is within the grid error. Sinkage is worse than their
simulation, so the lane fails on sinkage, and the grid check fails on pull.
Both continuum models underpredict drawbar pull on MS
at every driven slip: at slip 0.3 the lane gives +1.3 N and their MPM +2.1 N
against a measured 18.1 N. The paper reports the same of its models (sec.
9.3): "For the MS sand, both the RFT and MPM underestimate (in absolute value)
drawbar pull, while they both underestimate torque for positive slip only."

Looked at after the fact, as context and not as the result: most of the
sinkage error is one point. At slip -0.7 the lane sinks 24.2 mm against a
measured 6.69 +/- 4.98 mm, where the other loads at that slip measured 8.11
(80 N), 19.13 (150 N) and 23.40 mm (190 N). Over the other eight slips the
mean sinkage error is 2.83 mm against their 3.03 mm. In their setup, a
plane-strain slab at their friction (mu 0.53, 23.46 deg in our cone, 0.5 m
of travel), the same slip gives -62.0 N, 1.77 N m and 13.2 mm, against their
MPM's -45.0 N, 1.40 N m and 13.47 mm and a measured -60.2 N. The sinkage there
is unsteady along the travel, 11 to 19 mm over 0.1 m legs, so matching 13.47
mm is an average over the last 1.2 s and not strong evidence.

The `sand_wheel_braked` example runs their slip -0.3 in the same bin, the one
slip where torque and sinkage both lie within their MPM's error, and checks
those two and the load like for like. Its pull, 6.81 N off against their
6.19 N, is shown and not checked. It was chosen as the best of the nine
slips, so it shows what holds, not how well the model holds overall; the
table below gives the rest. The driven slip-0.3 point fails on pull (16.8
against 15.9 N) and torque (1.41 against 1.26 N m) and passes on sinkage
(1.7 against 3.6 mm) and load.

### Known limits

Slip by slip, each cell gives the lane's error to the measured mean against
their MPM's error, from the table above:

| slip | pull N | torque N m | sinkage mm | within their error |
|---|---|---|---|---|
| -0.7 | 2.20 / 15.23 | 0.59 / 1.57 | 17.52 / 6.78 | pull, torque |
| -0.5 | 5.17 / 12.62 | 0.87 / 1.48 | 5.97 / 2.65 | pull, torque |
| -0.3 | 6.81 / 6.19 | 1.35 / 2.05 | 1.68 / 3.34 | torque, sinkage |
| -0.1 | 0.67 / 0.83 | 1.53 / 1.73 | 4.41 / 2.04 | pull, torque |
| 0 | 12.71 / 9.98 | 0.34 / 0.16 | 0.65 / 5.26 | sinkage, which is fitted |
| 0.1 | 16.36 / 15.58 | 1.28 / 1.15 | 0.66 / 4.22 | sinkage |
| 0.3 | 16.77 / 15.92 | 1.41 / 1.26 | 1.67 / 3.63 | sinkage |
| 0.5 | 10.24 / 8.22 | 0.85 / 0.77 | 4.81 / 1.05 | none |
| 0.7 | 7.22 / 3.12 | 0.47 / 0.32 | 2.77 / 2.10 | none |

No slip passes on all three quantities. Pull fails at every driven slip:
the driven wheel pulls 7 to 17 N less than measured.

Drawbar pull does not converge with the cell size. On a plane-strain slab
at 130 N, friction angle 24 deg and the Young's modulus of `dry_sand()`:

| cell | pull, slip 0 | pull, slip 0.3 | torque, slip 0.3 | sinkage, slip 0.3 |
|---|---|---|---|---|
| 5 mm | -8.1 N | +3.3 N | 5.50 N m | 16.3 mm |
| 2.5 mm | -13.1 N | -7.8 N | 5.80 N m | 20.5 mm |
| 1.25 mm | -18.8 N | -16.3 N | 5.87 N m | 23.1 mm |

Pull falls by 5 to 11 N with each halving and does not level off, against a
measured spread of about 1.5 N. Torque moves by 0.07 N m and sinkage by
2.6 mm on the last halving, inside the measured spread of 5.6 mm. Pull falls
as the grid is refined while the measured pull lies above it, so a finer grid
widens the gap: at 1.25 mm the pull is 14 N (slip 0) and 34 N (slip 0.3)
below the measured means.

The drift is in the pressure on the front of the rim. The friction part of
the rim force is converged (22.3 against 24.2 N at slip 0, 40.2 against
39.8 N at slip 0.3 for 5 and 2.5 mm); the pressure part moves by the whole
change in pull. The finer grid builds a bow wave 1.5 to 2.2 times higher ahead
of the wheel. The time step, the end wall, the slab width, the elastic
stiffness, a whole-cell contact offset and the number of grains per cell
each move pull by 1.5 N or less.

How deep a body sinks depends on the cell size as long as the cells are coarse
against it. A locked wheel 0.6 m across and 0.24 m wide that carries 150 kg on
a 0.32 m bed of `dry_sand()` comes to rest at

| cell | sinkage | cells across the tread |
|---|---|---|
| 5 cm | 110 mm | 4.8 |
| 3.5 cm | 78 mm | 6.9 |
| 2.5 cm | 78 mm | 9.6 |

so the wheel needs about seven cells across its tread. In these runs a wheel
held by its brake sinks like a locked one, and both stand still after about
three seconds. A measured sinkage has not been compared with these.

Lugs need less. A wheel of that width and load, 0.6 m across, spins on the
spot at 1.5 m/s rim speed on a 0.4 m bed, smooth or with ten lugs 45 mm high.
Thrust and depth over the last quarter of 1.5 s:

| bed | cell | smooth | with lugs |
|---|---|---|---|
| `dry_sand()` | 5 cm | 1032 N, 161 mm | 1886 N, 375 mm |
| `dry_sand()` | 3.5 cm | 1303 N, 170 mm | 2173 N, 362 mm |
| `dry_sand()` | 2.5 cm | 1306 N, 156 mm | 2494 N, 335 mm |
| clay of 5 kPa | 5 cm | 1409 N, 160 mm | 2955 N, 412 mm |
| clay of 5 kPa | 3.5 cm | 1566 N, 189 mm | 2897 N, 417 mm |
| clay of 5 kPa | 2.5 cm | 1508 N, 172 mm | 2800 N, 391 mm |

Lugs one cell high are enough in clay. In sand they dig in as deep as on finer
cells, but their thrust comes out too low and has not settled at 2.5 cm.

Errors grow with load. An earlier plane-strain lane, with the friction angle
fitted on the slab to 21.75 deg, ran all nine slips at four loads. Mean
absolute errors over the nine slips, against their MPM's (Table 5):

| load | pull N | torque N m | sinkage mm | their MPM |
|---|---|---|---|---|
| 80 N | 8.7 | 1.35 | 3.7 | 6.42, 0.93, 2.70 |
| 130 N | 17.3 | 1.63 | 4.2 | 9.74, 1.17, 3.45 |
| 150 N | 24.7 | 1.85 | 5.6 | 11.78, 1.39, 2.41 |
| 190 N | 43.8 | 2.01 | 9.4 | 14.21, 1.38, 1.69 |

Driven pull came out low at every load, by 10 to 57 N. Zero-slip sinkage
held at 80 N (5.1 against 4.61 mm) and ran away above 130 N (15.8 against
13.33 mm at 150 N, 22.5 against 12.95 mm at 190 N): the measured sinkage
stops growing above 130 N and the model's does not. The 3D bin of the lane
above runs 130 N only.

## Blade in dry sand against McKyes and Ali

`sand_plough` drives an upright blade 30 cm wide through sand at 33 deg, 10 cm
deep, with a blade friction coefficient of 0.4. The draught is compared with
Reece's wedge equation and with the two side crescents that McKyes and Ali
(1977) add to it. Both carry the weight of the sand piled up ahead of the blade.
Means over four stretches of 0.3 m each, between 0.3 and 1.5 m of travel, at
18 mm cells:

| formula | friction angle | draught / formula |
|---|---|---|
| wide wedge, no crescents | 33 deg | 1.47 to 1.49 |
| with crescents | 33 deg | 0.86 to 0.85 |
| with crescents | 37.5 deg, plane strain | 0.63 |

The draught lies 15 % below the lowest estimate with crescents and 37 % below
the one at the plane-strain angle of our cone. The ratios stay the same while the
pile grows, so the pile is not the reason. The mirror plane through the middle of
the blade is exact for this symmetric problem, and the failure wedge ends about
0.3 m ahead of the blade, short of the tray walls, 0.44 m beside it.

The cause is not known. Two candidates remain:

- Blade friction. The formula at 37.5 deg gives 46 % less when the sand uses only
  half of the blade's friction.
- Sand that loosens ahead of the blade. The formula is proportional to the
  density, so this needs 15 to 37 % less density to explain the gap alone.

## Slot silo against Beverloo

A flat-bottomed bin, 4 cells deep and 0.32 m wide, drains through slots
of 30 to 120 mm at a 3 mm cell. For a slot the Beverloo law reads
`W = C rho sqrt(g) (D - k d)^(3/2)` per unit length. The bin meets the
conditions quoted by Mankoc et al. 2007 ("The flow rate of granular materials
through an orifice", Granular Matter 9, sec. I): "L is greater than 2.5 times
the diameter of the outlet orifice D0 and also greater than D0 + 30 dp", and
a fill height over "1.2 times the diameter of the silo". The cell stands in
for `dp`, and the fill stays above 1.2 bin widths up to the end of each
measurement.

The test fixes the exponent at 3/2. It allows the offset `k d` to be zero
within one cell, since a continuum has no grains; Staron, Lagree and Popinet
2014 (EPJE 37:5) fit `k = 0.56` grain diameters to their mu(I) continuum. Each
width must lie on the fitted line within the standard deviation of its own
flow rate over four parts of the 0.5 s window.

| D | cells across | W, kg/s per m | spread | W / (rho sqrt(g) D^1.5) |
|---|---|---|---|---|
| 30 mm | 10 | 19.90 | 0.24 | 0.764 |
| 40 mm | 13 | 38.15 | 0.72 | 0.952 |
| 50 mm | 17 | 53.46 | 1.49 | 0.954 |
| 60 mm | 20 | 70.55 | 2.01 | 0.958 |
| 75 mm | 25 | 97.60 | 3.08 | 0.948 |
| 90 mm | 30 | 128.59 | 1.48 | 0.950 |
| 120 mm | 40 | 199.72 | 1.44 | 0.959 |

The test fails. In this run, from 13 to 40 cells across, the ratio stays
within 0.948 to 0.959. The 30 mm slot, 10 cells across, flows 20% less, and it
pulls the fitted line off the 40 and 50 mm points by more than their spread.
The fitted offset is +0.80 cells, so the slot is slightly narrower than drawn
and shows no widening.

A second run used new widths: 45, 55, 67.5, 82.5 and 105 mm at the 3 mm cell,
and 30 mm at a 2.25 mm cell (13.3 cells across). Its ratios at 3 mm ran from
0.900 to 0.968, about 5% below the first run between neighbouring widths, and
that run fails its own test too (offset +1.14 cells). The cause of the
difference between the two runs is open. The flat ratio of the first run is
one run, not a finding.

All of this holds for 3 mm cells only. The same slots gave other ratios with
other cells:

| D | 3 mm | 2.5 mm | 2.25 mm | 2 mm |
|---|---|---|---|---|
| 30 mm | 0.77 | 1.10 | 0.82 | 1.10 |
| 45 mm | 0.90 | - | 0.95 | 1.13 |
| 60 mm | 0.96 | - | - | 1.08 |

With 2 mm cells the 30 mm slot flows about 40% faster than with 3 mm. The ratio
does not rise steadily as the cells get finer, and the cause is not known. The
flow also depends on where the edges of the slot fall between the grid points.
With 3 mm cells, moving the grid by half a cell changed the flow of the same
slot by 24% at 31.5 mm, 11% at 46.5 mm and 5% at 61.5 mm. In each of these pairs
the number of grid points in the opening changed by one; where it stayed the
same, the flow changed by about 1%. Keep an opening at least 20 cells wide,
compare flows only on the same grid, and do not rely on the absolute flow rate.

An earlier version of this test, in a 0.5 m bin filled to 0.45 m, passed
only because its offset search stopped at zero. Its free fit of exponent,
offset and prefactor goes to whichever bound it is given: -3 cells with
exponent 1.80 in that bin, and +3 cells with exponent 1.35 in this one.
Over this range, those three parameters cannot be told apart. The ratio in
that bin rose with `D`, from 1.00 to 1.07. In this bin, which meets the
conditions above, the first run's ratio is flat but the second run's rises
from 0.900 to 0.968. Whether the rise came from the old bin is open until the
two runs are reconciled.

Why sand flows too fast through a neck such as the hourglass's is open.

## A rocket jet on dusty ground

`jet` and `erosion` need no grains on the GPU. `Jet` gives the gas along flat ground under a nozzle
in a vacuum, `ErodibleSoil` the mass that this gas lifts, and `GasLayer` carries the lifted dust.

```rust,ignore
use molla_granular::{ErodibleSoil, Exhaust, GasLayer, Jet};

let jet = Jet { exhaust: Exhaust::STORABLE, exit_radius: 0.8, exit_mach: 5.0, thrust: 12_150.0, height: 10.0 };
let soil = ErodibleSoil::LUNAR;
let rate = soil.rate(jet.energy_flux(4.0, soil.lift), 0.0, 1.62); // kg/(m² s) at 4 m from the axis
let mut layer = GasLayer::new(48, 40, 14.0);
layer.blow(&jet, gravity, &mut dust, dt);
```

- **Gas.** Roberts' model of a jet on a flat surface, as printed in Hutton (1968), NASA CR-66704,
  appendix B. Its pressure on the ground adds up to the thrust. The shear on the ground is that of
  a laminar boundary layer from the axis outward, with Mangler's factor √3.
- **Erosion.** Metzger (2024): of the energy that reaches the tops of the grains, a small share
  lifts them against weight and cohesion. Denser soil further down resists more.
- **Dust.** Every grain has its own drag: Schiller and Naumann in a dense gas, Epstein with Kwok's
  bridge to fast grains in a thin one, whichever is smaller. Fine grains outrun coarse ones.
- **Shared momentum.** The area is cut into sectors and rings. In each sector the gas runs outward
  from ring to ring, and what the dust gains the gas has lost, to rounding. The clean gas carries
  outward its flow through a circle times its speed there. This exceeds the thrust, because the gas
  still expands from the pressure under the nozzle, but stays below the whole flow times the speed
  in a vacuum.

A landing of 7.5 t with the soil values of Metzger's part 2, table 1, soil model 3. The onset of the
erosion is taken in two ways: as the paper prints it (0.123 W/m²), and as the paper derives it, from
the strongest flow on the ground at 31.5 m, where the first dust was seen, here with the nozzle below:

| `firming` | mass, paper | printed onset | derived onset | depth, paper | depth here |
|---|---|---|---|---|---|
| 27.0 kg/m³ | 10.7 t | 10.3 t (-4 %) | 10.6 t (-1 %) | 4 cm | 4.2 cm |
| 37.4 kg/m³ | 15.3 t | 14.3 t (-7 %) | 14.8 t (-3 %) | 6 cm | 6.2 cm |
| 62.6 kg/m³ | 25.7 t | 22.2 t (-14 %) | 22.9 t (-11 %) | 12 cm | 12.5 cm |

The test asks for 12 % with the derived onset. The paper does not print all inputs. Chosen here:
descent at a twelfth of the height per second between 0.5 and 1 m/s, from 40 m to 1 m; nozzle exit of 0.8 m radius at Mach 5; exhaust of 21 g/mol
at 3000 K with a heat ratio of 1.3 and a viscosity of 75 µPa s; grains lifted by 0.3 mm.

### Known limits of the jet

- **An open contradiction.** Dust that slows the gas should also weaken what reaches the ground
  farther out. The published erosion rate was fitted without this, and it is used here unchanged. At that
  rate the dust of a whole landing can only leave slowly on average: 15 t in 46 s of 12 kN is at most
  about 40 m/s.
- The angle at which the dust leaves is an input. Films of the Apollo landings show 1.4 to 2.6
  degrees on level ground (Immer et al. 2008).
- The gas follows flat ground. Pits and stones do not turn it.
- Dust that comes down stays where it lands and does not knock other grains loose.

## Tests

| Lane | Checks |
|---|---|
| `make test-granular` | unit tests: plasticity, materials, emitter, colliders, SDF, measures, and the Wong-Reece oracle of the wheel lane |
| `make test-granular-gpu` | GPU against the CPU substep through impact, free fall, resting column, emitter rate and stream path |
| `make test-granular A="--test jet_erosion"` | pressure and peak of the jet against closed forms, momentum shared between gas and dust to rounding, two grain sizes in one gas, and the landing of 7.5 t against the table above |
| `make test-granular-repose` | angle of repose of a poured heap, on the cone and on the pyramid |
| `make test-granular-collapse` | column collapse runout against Lube et al. |
| `make test-granular-silo` | fails at present: slot silo against Beverloo at exponent 3/2: offset within one cell, every width on the law within the spread of its flow rate, bin and fill within Mankoc et al.'s conditions |
| `make test-granular-bodies` | resting box load, penetration against impact energy |
| `make test-granular-wheel` | plate sinkage and wheel loads against a Wong-Reece oracle kept in `tests/wong_reece` |
| `make test-granular-footprint` | a pressed sole leaves its outline and heaves a rim |
| `make test-granular-cohesion` | damp cut stands where dry sand slumps, critical height against Rankine, stamp walls |
| `make test-granular-sparse` | sparse storage follows the grains, grows from one block and redoes outgrown steps |
| `make test-granular-field` | a four-wheel cart ruts a 10 m x 4 m bed of 2M grains; step time and grid memory |
| `make test-granular-agarwal` | wheel C on medium sand at 130 N against Agarwal et al. 2019 in a 3D bin: over the nine slips of Fig. 11, mean error of pull, torque and sinkage no more than their MPM's (Table 5); zero-slip sinkage fit; on a slab at slip 0.3, halving the cell moves pull, torque and sinkage by no more than the measured spread. Each GPU run takes `GPU_LOCK` on its own, and the checks read the stored runs |
| `make test-granular-coupling` | rigid box, motor cart, tipping foot and paddle drag on sand |
| `make test-granular-mirror` | half a damp column against a mirror plane matches the whole column, collapsing and stretched |
