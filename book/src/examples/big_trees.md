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
it does not count as load on the bonds between strands. The tests break logs in five ways, with joints that
are not crushed:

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

## Joints that are crushed

Green wood that is bent does not snap at once. Its pressed side is crushed first, and the zero line moves
toward the pulled side. The joints of the big trees do the same (`ExplicitConfig::yielding`): the end of a
strand is divided into 18 equal points, each point gives way at the crushing strength and keeps its lasting
strain, and the joint tears where its rim is stretched most. This turns part of the work into crushing and
leaves less for the splinters to swing with.

| value | number | where from |
|---|---|---|
| bending strength of a rod of 20 mm | 62.9 MPa | measured, green European beech (Forests 2024) |
| stiffness along the grain | 9.3 GPa | measured, same source |
| crushing strength | 24.5 MPa | handbook, green American beech |
| thinner strands are stronger, exponent 0.11 | | second-hand (Bohannan, 1966) |
| the same exponent for crushing | | assumed |
| stiffness of branches thinner than 20 mm | 8 GPa | chosen |
| scatter from joint to joint | 16 % | one factor for all strengths of a joint |

The size in that law is the thickness of the strand and not of the branch.

By hand, bending a rod until it breaks then takes 28 to 35 kJ/m³ for rods of 20 and 7 mm. Tests on green
beech give 82 to 85 kJ/m³. The model takes up less than half of that, and this gap is open: real wood goes
on carrying load while it tears. Strands that split off therefore probably swing more than they should.
A twig near the tip is one strand. It holds or it breaks; it cannot break halfway and hang on.

## How exact a break is

The tests bend and break a bundle of 19 strands and add up where the work has gone: motion, springs,
tearing, crushing, damping and contact.

* Bent by hand until a third of the strands have torn, 0.7 % of the work is left unexplained. With noise in
  every step, as large as that of single precision, it is 2.2 %. On the graphics card it is 1.4 %: there
  damping takes 0.218 J and not 0.121 J, and nearly all of the extra 0.7 % is this difference. The likely
  cause is the noise of single precision, because noise raises the same item on the processor.
* A second bundle thrown across the first at 15 m/s breaks it. Here 17 % of the energy passes through
  contacts between pieces that never were joined. 0.5 % is left unexplained, and those contacts take energy
  out and add none.
* The graphics card takes every single step as the processor does. In 247 torn bonds without such contacts,
  and in 46 with them, none tore on one side only.

At the tearing speed of the trees (`damage_rate` 2000/s) the same 71 bonds of this bundle tear in every
run, with and without noise. If joints tear almost at once (10⁶/s), up to 72 bonds are different ones from
run to run. That is a good reason to choose the tearing speed with care. The whole tree was not tested so.

How far the wood splinters does not depend on chance here, but it can depend on the time step:

| bundle of 19 strands | full step | half step | quarter step |
|---|---|---|---|
| bent by hand, torn bonds | 44 | 44 | |
| pulled with 9000 N, torn bonds | 71 | 70 | |
| struck by another bundle, torn bonds | 54 | 64 | 77 |

A pull gives nearly the same break. In a hard blow the number goes on growing, so the model has no reliable
number there. The likely reason is that the stiffness of a contact follows from the step and not from the
wood. The landing of a tree is a blow too, so nothing is claimed about its splinters.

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
only the stem below the lowest leaf gets a wind force of its own.

The force that takes a leaf off is an estimate. It was first set from the wind, 40 to 110 m/s, and comes to
about 0.95 N for each solved leaf. The living joint between stalk and twig is 5 to 36 mm² in four other
species (Louf and others, 2018), and even soft apple flesh holds 0.1 MPa. That gives about 0.7 N and so the
same order. No measured value for beech was found.

Leaves also come off when their twig shakes. They get the motion of the wood every 8 ms and follow a smooth
path between two states in steps of 1/960 s. On average the pull on them is then within 15 % of the one
with very fine steps, for shaking of 5 to 80 Hz.

Leaves ride on `step_cpu_hinged`: the stem keeps its length and only bends and twists, so a leaf stays
on its twig however hard the wind pulls.

## Forks

The first version of the taller tree lost 211 kg of branches in still air. A tree at rest can be solved
directly, without steps in time, and that showed why: the forks were too weak. Their bonds carried three to
five times what beam theory gives there, because the strands of a branch lost hold of each other while they
moved from a half moon into a round bundle.

Real branches do not have that problem. Every year the wood of the branch forms a collar around its foot,
and a collar of trunk wood wraps over it (Shigo, 1985). The wood of our trees now swells by half at each
fork, and a branch takes a longer way to turn. In six limbs of 24 strands at rest under their weight the
hardest used bond at a fork is at 0.49 of its strength, against 0.95 before. The aim, set beforehand, was at
most 0.5. In twelve limbs of the tree of the film it was not met everywhere: the greatest values lie between
0.30 and 0.74. The strength of the wood is the same as before. In real forks interlocked grain makes the wood
itself stronger too; that is left out.

## The storm

The numbers of this section are those of an earlier tree with wood that is not crushed. By beam theory the
tree of the scene now weighs 6.1 t, sways at 0.33 Hz and loses its first limb of more than 30 kg at 49 m/s.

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

For limbs thicker than 5 cm the Canadian version of the Enhanced Fujita scale gives a gust of 90 km/h, 25
m/s, with a range of 65 to 110 km/h, 18 to 31 m/s. These are gusts of 3 s at 10 m height.

A film of the storm computes for a long time. With `TREE_SAVE=folder` the scene writes its state every
half second of its own time, and `TREE_RESUME=folder/12.0.tree` with `record --at 12` goes on from there.

## The trunk that splinters

This too was worked out for the earlier wood without crushing.

A rope at 4.30 m bends a trunk of 620 strands. The first strands tear 1.19 m above the ground at a pull of
172 kN. By hand: the pull is almost level and its lever arm is 4.30 − 1.19 = 3.11 m, which gives a bending
moment of 535 kN m. The trunk has a radius of 24.5 cm there and so a section modulus of π r³ / 4 = 0.0116 m³.
The stress in the outermost fibres is 46 MPa.

That is less than the 59 MPa at which green beech breaks in bending, because the weakest strands go first.
Under a slow pull, solved without any motion, the first joint tears at 81 MPa when all strands are equally
strong. With the strength scattered by 16 % the first ones tear at 43, 44 and 46 MPa. The 59 MPa of the
handbook is where a small test piece breaks as a whole.

The panel shows how many strands are still whole at the weakest height. Most strands tear at more than
one height, and a torn strand still carries load further up and down through its neighbours.
