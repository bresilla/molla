# Big trees

Three scenes break large trees: `big_tree_storm`, `trunk_snap` and `tree_felling`. A tree is a
bundle of strands of green beech. Every strand runs from the root to the tip of one twig and is cut
into rigid cells, joined end to end and to the strands beside them. Wood breaks where these joints
tear, one after another. The solver is described by `ExplicitStrands` and its GPU twin.

## A bundle must bend like solid wood

Cells of neighbouring strands are staggered, so that a break leaves long splinters. Rigid staggered
cells bridge each other's joints, and an uncorrected bundle is then too stiff in pulling. The bonds are
weakened by the share that is bridged. The test
`log_gives_way_as_a_beam_however_many_strands_it_has` compares logs with beam theory (1.00):

| strands | cell | pull | bend | twist |
|---|---|---|---|---|
| 7 | 5 cm | 1.00 | 1.05 | 0.95 |
| 7 | 8.5 cm | 1.00 | 1.12 | 0.92 |
| 7 | 11 cm | 1.01 | 1.18 | 0.88 |
| 19 | 5 cm | 0.99 | 1.03 | 1.01 |
| 19 | 8.5 cm | 1.00 | 1.06 | 0.99 |
| 19 | 11 cm | 1.00 | 1.08 | 0.97 |
| 37 | 5 cm | 0.99 | 1.02 | 0.98 |
| 37 | 8.5 cm | 0.99 | 1.04 | 0.97 |
| 37 | 11 cm | 1.00 | 1.05 | 0.95 |

The strands are 1.5 cm in radius. A log of only 7 strands bends up to 18 % too easily. Limbs of the
storm tree have 140 to 280 strands at the first fork; bundles of 7 come only near the twigs.

## Strength

Rigid cells also slide past each other when a log is only stretched. That sliding shears no wood, and
it does not count as load on the bonds between strands. The tests break logs in five ways:

* Bending, all joints equally strong: 61.8 and 69.4 MPa with cells of 5 and 8.5 cm. A section
  calculation from the tension and compression strength gives 64.8 MPa. That number was worked out
  after the first run had been seen, so it is a comparison and not a prediction.
* Bending, strength scattered by 16 %: 51.4 and 67.3 MPa; the handbook value is 59 MPa.
* Shear along the grain, with grips at both ends: 8.2 and 7.9 MPa; the handbook value is 8.9 MPa.
* Pull, all joints equally strong: 79.5 and 76.6 MPa; the wood has 86.2 MPa.
* Pull, strength scattered: 49.6 and 55.2 MPa. The weakest joint of every strand decides here. If the
  joints broke independently, 61.4 and 65.0 MPa would be expected; a torn strand also throws its load
  onto its neighbours.

The last point is a limit of the model. The handbook measures 86 MPa on real, uneven wood, so our
scattered wood is a third too weak in plain pulling, while it comes out right in bending. The three
scenes break by bending.

## Sway

The storm scene pulls its tree 3 cm aside at 8 to 9 m of height, lets it go in calm air and measures the
swing. The first version of the bundles was too stiff: a tree of 18 m swayed at 0.656 Hz. With the
corrected bundles that tree, with its later crown, swayed at 0.544 Hz against 0.561 Hz from beam theory,
with nothing fitted to that value, and bent 1.006 times as far as beam theory says. If all bundles of up
to 7 strands were 18 % softer, it would sway only 1.3 % more slowly.

Beam theory gives the taller tree of the film 0.309 Hz. Broadleaf trees of this shape sway at about 0.13 to
0.33 Hz, read from figure 3 of Jackson and others (2019), so ours is at the upper end.

The swing dies out with 3.3 % of critical damping. Forest trees in leaf were measured at 8.6 ± 2.2 %
and without leaves at 3.9 ± 1.3 % by the same authors. In calm air the drag of the crown is tiny; by
estimate a breeze of 3 m/s would add 3 to 4 %.

## Leaves

Every shoot bends and every solved leaf turns on its own spring. Three leaves are drawn for each solved
one. They follow the wood but do not push back on it. The wind acts on the wood through the drag of the
whole crown as measured on real trees (Vollsinger and others, 2005). That drag contains the branches, so
only the stem below the lowest leaf gets a wind force of its own. The wind that takes a leaf off,
40 to 110 m/s, is chosen and not measured.

Leaves ride on `step_cpu_hinged`: the stem keeps its length and only bends and twists, so a leaf stays
on its twig however hard the wind pulls.

## The storm

The storm tree is 24.6 m tall on a stem of 56 cm, with a crown 19 to 20 m across. Dominant beeches in four
Croatian forests are 36 to 44 m tall on stems of 45 to 55 cm (Gavranović and others, 2018), so ours is
stouter than a forest tree. A crown this wide belongs to a tree that stands alone. The tree weighs 5.4 t;
the table of Jenkins and others (2003) gives about 4.3 t for a middling beech with such a stem.

`BeamTree::ratings` works out the steady wind at 10 m height that brings every branch to 59 MPa:

| what breaks | steady wind |
|---|---|
| a branch of 7 kg | 39 m/s |
| first limb over 30 kg | 45 m/s |
| first limb over 100 kg | 51 m/s |
| the stem | 86 m/s |

Gusts carry a swell of up to 27 % on top, and swinging adds stress. Before the first run the first limb
was expected at 33 to 40 m/s.

A film of the storm computes for a long time. With `TREE_SAVE=folder` the scene writes its state every
half second of its own time, and `TREE_RESUME=folder/12.0.tree` with `record --at 12` goes on from there.
