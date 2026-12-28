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

The trunk of `trunk_snap` tears first at 172 kN when pulled slowly and at 176 kN with a winch at 0.52 m/s.
The tyres hold 0.85 × 293 kN less rolling and what the slanting rope lifts, about 227 kN. While the
break runs through the trunk the pull goes on rising. At 0.2 m/s that adds less than 5 %, which is
why the tractor uses its crawler gear. Before the run the first tear was expected at 172 to 180 kN and
the largest pull at 180 to 198 kN.

## What came out

RESULTS

A saved state of the tree is enough to go on with the film (`TREE_SAVE` and `TREE_RESUME`). Tractor and
rope are computed again up to it, with what they felt of the tree in every step.
