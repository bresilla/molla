# Saved states and sleeping parts

A long scene can stop, be written to a file and go on later. A part of it that nothing touches can
sleep until something does. Neither may change what happens.

## Saving

Every solver saves what its own steps change; `SavedState` holds the parts of a scene by name.

```rust,ignore
let mut saved = SavedState::new();
saved.put("bodies", world.save()?);
std::fs::write(path, saved.to_bytes())?;

let saved = SavedState::from_bytes(&std::fs::read(path)?)?;
let mut world = build();              // the same scene, built the same way
world.restore(saved.part("bodies")?)?;
```

The description of the scene is not in the file: bodies, shapes, materials, motors and settings come
from the code that builds it. A file of another scene, a cut one or a damaged one is refused, and so is one
of another layout: the message names both layouts. The layout number rises whenever a solver packs
something else, and older files are then not read any more. The plain bytes of `RigidWorld::save` carry no
such number: they only fit the version of molla that wrote them.

`RigidWorld::save` keeps poses, velocities, joint coordinates, the pairs that touch and the points
where they do, the contact forces of the last step, which groups sleep and how long the others have
been quiet. It also keeps the axis the broad phase sweeps along. That axis is chosen from the first
poses of a world and decides the order in which contacts are solved; without it a restored world
left the saved one after 38 steps.

Joints that were cut with `break_joints` and body kinds changed on the way are kept too: `restore`
cuts the same joints and sets the same kinds in the new world before it takes the state over. Motor
targets, accelerations of driven bodies and loads from outside belong to the scene and have to be set
again. The joint reactions of the last step are there again after the first new step.

Not supported yet, and refused with an error: worlds on the GPU, wheels, tracks, devices other than
springs, and joints with a break limit. Of a spring the last forces and the energy it has lost are kept.

## How exact it is

`tests/rigid_saved.rs` lets a heap of boxes fall while a swinging bar hits it, saves at twelve
moments and compares poses and velocities of the next 60 steps with those of a run that never
stopped. They are equal bit for bit, with sleep and without.

Sand (`GranularWorld`) and water (`SphSimulation`) run on the GPU and add up in no fixed order, so
two runs from the same start already differ by rounding. A restored run of sand or water is therefore close
to the one that never stopped, but not bit for bit the same. `tests/saved_media.rs` therefore checks that
the saved state itself comes back bit for bit, and compares the saved run with the restored one after one step and
after another 0.2 s. Measured on the software renderer:

| | limit | sand, 15,060 grains | water, 2,160 particles |
|---|---|---|---|
| largest difference of speed after one step | sand 0.2 mm/s, water 10 mm/s | 0.00012 mm/s | 0 |
| difference of the mean place after 0.2 s | sand 0.1 mm, water 0.5 mm | 0.0000 mm | 0.0052 mm |

## Sleeping parts

With `SleepSettings` set, a group of bodies that has been quiet for long enough is left out of the
steps until a contact, a load or an edit reaches it. The same test file has a row of eight dominoes
that sleep until a box hits them after about 1.5 s, and compares it with a run in which the row stays
awake:

| | limit | measured |
|---|---|---|
| time at which each domino starts to fall | 5 ms apart | 0.0 ms |
| place where each domino ends | 1 mm apart | 0.0000 mm |

A sleeping domino that nothing touches does not move at all.
