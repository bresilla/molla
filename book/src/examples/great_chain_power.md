# Fan, sail and lamp of the great chain

Three stages of the great chain reaction run on electricity, wind and light. No clock starts any of
them: each waits for the one before it.

| Stage | What sets it off | What it does |
|---|---|---|
| 18 | a steel ball falls on a switch | battery and motor turn a fan |
| 19 | the jet of the fan | a car with a sail rolls through a light beam |
| 26 | the turning shaft of the engine | a generator lights a lamp, a light sensor sees it, a coil pulls a bolt |

## Fan and sail

The fan has two blades because its [thrust and torque](../actuators/devices.md) were measured on a
propeller with two. The jet is air on a grid. Fan and sail push on that air with exactly the opposite
of what they feel, so the sail takes speed out of the jet.

Three things are only drawn or simplified:

- The belly of the sail is always the same. Its push is that of a flat plate.
- The ribbons are moved by the computed air, but they do not push it back.
- The guard around the blades does not slow the air.

### A prediction that was wrong

By hand the push on the sail was put at 2 N, a third of the thrust. In the film it is 0.96 N at most.
The third holds for a sail that stands still in a finished jet. Here the car starts while the fan is
still slow, and then it runs with the wind, which leaves less wind on the sail. The car covers the
light beam for 0.193 s where the next stage needs 0.05 s, and it still does so with 0.12 of the push.

## Lamp and bolt

The generator has magnets and a bridge of diodes. Its current is worked out as is usual for the
alternators of cars, so it limits itself at high speed. The filament of the lamp heats up and glows,
and the sensor gets its light only when a ray between the two meets nothing. From 20 microamperes on
the sensor switches the coil.

The coil takes part of the current, so the lamp gets dimmer as soon as the bolt is pulled: 8.8 V in
place of 12 V. A second program had given 8.7 V before the first run.

The pale rays from bulb to sensor end where something stands in their way. The strength of the light
on the floor is chosen for the eye; how it falls off with the distance is that of a small lamp.

## What the tests ask

| | needed | found |
|---|---|---|
| force that closes the switch | at most 3 N | 1.02 N |
| time that the car covers the beam | 0.075 s | 0.193 s |
| light on the sensor over what switches it | 1.5 | 1.85 |
| pull on the bolt over what holds it | 1.5 | 2.04 |
| torque that the generator takes | at most 0.6 N m | 0.38 N m |

Each stage also runs without its cause: no ball, an empty battery, a covered lamp, a shaft at rest.
Then the car or the bolt stays where it is.

A picture found a fault that the tests had missed. The coil had current, but the bolt stayed: the
slot in the tilted ramp was cut too narrow, and its lower edge stood 2.2 mm inside the bolt. The slot
now follows from the size of the bolt and the slope, with 3 mm of room, and a test lets the real car
lean on the real bolt.
