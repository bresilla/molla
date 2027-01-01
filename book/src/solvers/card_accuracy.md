# Accuracy on the graphics card

`RigidWorld::from_scene_gpu` steps the same scene as `RigidWorld::from_scene`, but it works in 32-bit
numbers and stops its solvers earlier. This page says what the card lets through by default and what
that means for a scene. A solve that misses these stops fails the step with an error, except where
the last column says otherwise.

| What | Stop on the card | What you may notice | If it does not get there |
|---|---|---|---|
| Speed after an impact | 1e-3 m/s, up to 512 sweeps | a body leaves a hit up to about 1 mm/s too fast or too slow | the step fails |
| Friction | 2e-3 m/s, up to 128 sweeps | a body that should stick may creep by up to 2 mm/s | an error up to 0.1 m/s is accepted, without a message |
| Depth removed after an impact | 1e-3 m, up to 512 sweeps | up to 1 mm of overlap stays for the contact spring | the step fails |
| Joint limits and distance joints, up to 32 degrees of freedom | 2e-5 of the row's speed (`1 + abs(speed)`) | nothing visible | the step fails |
| The same, more than 32 degrees of freedom | 2e-3 of the row's speed, up to 512 sweeps | limits in long chains are held about 100 times less exactly | the step fails; for limits of joints that turn about three axes the angle itself is not checked |
| Speed motors in an articulation of more than 32 joints | 64 sweeps | stiff motors miss their speed: in our chains of 40 and 100 joints by up to 0.10 rad/s, with goals up to 0.6 rad/s; soft motors keep it | the result is used without a message; `RigidWorld::gpu_joint_solves` counts it |
| Soft loop joints | 2e-7 of the row's speed, or the rounding of its terms | an axis that can hardly move (below 1e-9 of its bound) gets no force | the step fails |

A degree of freedom counts even when it is locked: a D6 joint always counts six, so six D6 joints in
one group are already more than 32.

## Matrices that are not checked

Before the friction solve the card tests that the contact matrix belongs to a possible set of masses.
At the default stop this test is **left out for groups of more than 16 contacts**. A wrong matrix there can only come from a fault in molla or from numbers
beyond 32-bit range. Results that are not finite are still caught, but a finite wrong result is not.
How often this happens has not been measured.

In impacts, directions in which a group of contacts can hardly move, below 1e-4 of its own scale,
get no impulse. A group whose matrix is wrong by up to 5e-3 passes.

## Tyres

For cars in a world made with `RigidWorld::from_scene_gpu`, the card works out the tyre forces
itself, in every substep. The processor takes over when any of this holds:

- a wheel has a tyre with an air pressure model, or a tyre model of your own,
- the wheels roll on a ground that is not a cuboid,
- the scene has a triangle, a mesh, a convex hull, a height field or a distance field as collider,
  or has tracks,
- a device adds forces, such as air drag, springs, propellers or thrusters,
- a body is asleep. Automatic sleep is off by default.

If two substeps together then last no longer than 1/240 s, which is so for eight substeps at 1/60 s,
the card takes two substeps with the same tyre force. Scenes with tracks, and scenes where the
processor finds a contact, keep a new tyre force in every substep.

A new tyre force in every substep is more accurate. **Set `MOLLA_GPU_WHEEL_CHUNK=1`** to get it. One
car braking from 20 m/s, with the tyre forces from the processor:

| Brakes | Distance, every second substep (default) | Distance, every substep | Difference |
|---|---|---|---|
| Wheels locked | 20.77 m | 20.53 m | 1.2 % |
| Two fifths of the full brake torque | 23.73 m | 23.71 m | 0.1 % |

With `MOLLA_GPU_WHEEL_CHUNK=1` the distances match those of a world on the processor to a
millimetre. A standing start and a bend showed no noticeable difference between the two settings.

It costs time: a frame took about 30 % longer in our measurement, for one car (29.6 instead of 22.3 ms)
and for 64 (47.6 instead of 37.1 ms), middle of three rounds on a busy machine.

`MOLLA_GPU_WHEEL_CHUNK` sets this number of substeps by hand and is read once per program. It does
nothing while the card works out the tyre forces itself. A larger number is not checked and can make
a loaded wheel unstable.
**The variable changes the result**, so name it when you compare runs.

## Does a run repeat?

Two of our card scenes do, bit for bit: 64 driving cars and a hanging chain of 32 links. Each ran five
times from the same start for 60 frames at 1/60 s, in one program on one card, and every drawn point was
the same. We have not tested this between programs, cards or driver versions, nor for large piles of
bodies in contact.

## Getting finer results

- **Use the processor.** `RigidWorld::from_scene` works in 64-bit numbers with far tighter stops.
- **Set `MOLLA_GPU_WHEEL_CHUNK=1`** for scenes with wheels whose tyre forces come from the processor.
- **Keep groups small.** Up to 16 contacts and up to 32 degrees of freedom in one group of connected
  bodies, the card keeps its stricter checks.
- The stops themselves cannot be set in a scene. Smaller substeps do not tighten them: a body that
  creeps at 1 mm/s does so at any step size.

When the processor rejects a model and the card runs it, trust the processor.
