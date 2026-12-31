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
| Speed motors in an articulation of more than 32 joints | 64 sweeps | the motors share their load less exactly | the result is used without a message |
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

Tyre forces are worked out on the processor and sent to the card. If the tyres are the only contact
and two substeps together last no longer than 1/240 s, the card takes two substeps with the same tyre
force. That is so for the default of eight substeps at 1/60 s. Driving can then differ slightly from
the processor, which works out the tyre forces in every substep.

`MOLLA_GPU_WHEEL_CHUNK` sets this number of substeps by hand and is read once per program.
`MOLLA_GPU_WHEEL_CHUNK=1` does the same on the card. A larger
number is not checked and can make a loaded wheel unstable. **The variable changes the result**, so
name it when you compare runs.

## Getting finer results

- **Use the processor.** `RigidWorld::from_scene` works in 64-bit numbers with far tighter stops.
- **Set `MOLLA_GPU_WHEEL_CHUNK=1`** for scenes with wheels.
- **Keep groups small.** Up to 16 contacts and up to 32 degrees of freedom in one group of connected
  bodies, the card keeps its stricter checks.
- The stops themselves cannot be set in a scene. Smaller substeps do not tighten them: a body that
  creeps at 1 mm/s does so at any step size.

When the processor rejects a model and the card runs it, trust the processor.
