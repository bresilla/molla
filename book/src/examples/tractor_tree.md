# Tractor pulls a tree over

`tractor_tree` lets a tractor of 29.9 t pull at a tree with a rope until the trunk splinters. Engine,
gears, tyres, rope and wood are computed together: the rope takes its pull from the way of the tractor
and the bending of the tree, and gives it to both.

| part | model |
|---|---|
| engine | six cylinders, 12.9 litres, gas in every cylinder, no turbocharger |
| gears | clutch, crawler gear of 1 : 700, both axles driven and locked |
| tyres | brush model on concrete, two tyres at each end of an axle taken as one wheel |
| rope | [`CordNet`](../solvers/ropes.md), 30 m of polyester, 64 mm thick, 100 pieces |
| tree | 620 strands of green beech, the trunk of [`trunk_snap`](./big_trees.md#the-trunk-that-splinters) |

## What is assumed

- The grip of the tyres is 0.85 of the load. Tests of tractors of this size on concrete lie between 0.79 and 0.99, with an
  uncertain test weight.
- 55 % of the weight stands on the front axle. The joint in the middle is locked, as the tractor drives
  straight.
- Rolling takes 2 % of the load on concrete (Zoz and Grisso, Traction and Tractor Performance, ASAE
  2003).
- For the rope the cab is closed. Only the joints between its pieces touch, and these are 30 cm apart, so
  it could slip between the posts otherwise.

## By hand

In `trunk_snap` a winch pulls at 0.52 m/s, and the first strand of the trunk tears between 173.5 and
175.7 kN. That was measured with an earlier state of the wood.
The tyres hold 0.85 × 293 kN less rolling and what the slanting rope lifts, about 227 kN. While the
break runs through the trunk the pull goes on rising. At 0.2 m/s that adds less than 5 %, which is
why the tractor uses its crawler gear. Before the run the first tear was expected at 172 to 180 kN and
the largest pull at 180 to 198 kN.

## What came out

The first strand tears between 178.0 and 178.8 kN, the third at 185.4 kN. The largest pull is 202.8 kN.
The forecasts for both were made for the earlier wood: the first strand lies inside its range.
Counted from the third strand, as the check did then, the first tear lies 5.4 kN above it. The largest
pull lies 4.8 kN above its range.

The check of the first tear was red at first, with 10.4 kN over a limit of 10. It compared the third
strand here with the first one of the winch. It now compares first with first; the limit and the
175 kN are the same as before.

The limit of 60 m/s for the time after the crown has touched the ground was added after 56 m/s had been
seen there. The number itself had been agreed for the landing before that run.

How firmly the leaves hold on is an estimate. The wood is computed with leaves that hold on as estimated
for single leaves. The drawn ones hold on more firmly by the factor `LEAVES` of the scene; they follow the wood
and do not act back on it. No number is claimed for leaves, splinters or twigs, and
none for the landing. The trunk breaks under the pull, the crown loses a few thin twigs
as it falls and breaks when it hits the ground.

A saved state of the tree is enough to go on with the film (`TREE_SAVE` and `TREE_RESUME`). Tractor and
rope are computed again up to it, with what they felt of the tree in every step.
