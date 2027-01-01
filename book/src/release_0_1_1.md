# Release 0.1.1

Soil in real time, flapping wings in air and water, and repairs on the graphics card.

## New

- **`molla-terrain`**: fields made of soil columns. Steep soil slips, wheels leave ruts that later passes deepen, and a field can be saved and restored.
- **Ploughing and tilling in real time**: soil turns into grains only around the tool and becomes columns again behind it. On an RTX 4080, one second with the tractor takes about 0.8 s (plough) and 0.94 s (tiller), without drawing. Cohesion and the firmness under the wheels are fitted to a fine simulation.
- **Tools that hold sand at their edges**: far fewer grains slip through thin blades.
- **Flapping wings** in air and water, with late stall and the memory of their wake, a motor drive, and hulls that pass the water surface. Processor only.
- **Reading back from the card** goes through one shared function that gives up after 120 s with a clear error.
- New scenes: `live_plough`, `live_tiller`, `robot_bird`, `field_two_passes`, `tractor_old_rut`, `shared_device`.

## Repaired

- XPBD on the card: moving platforms and pushers carry bodies along, and a box rests on a slope without creeping.
- Particles exactly on the middle plane of a box or cylinder no longer give invalid numbers.
- Copies of one contact on large bodies are merged by body size. `twist_climb` passes.
- The ground under a grain that flew far away is no longer taken away again and again.

## Changed

- The soil code moved from `molla-vehicle` to `molla-terrain`. Code that uses `Terrain`, `BekkerSoil` or the terrain shapes has to import them from there, or from `molla::terrain`.

## Known faults

The [list of 0.1.0](./release_0_1_0.md) still holds, except for the repairs above. New or still open:

- The tiller's blades are about as thin as one grid cell, so some soil gets into them. Its power is a rough value.
- **ground_card**: a steep heap of coarse grains does not slide off in two seconds; a dropped ball ends 4.8 mm less deep than on grains everywhere; one test on a heap coming to rest is unstable.
- XPBD: two boxes piled on a slope still slide, and a turntable does not carry a box along.
- A wing at 30 degrees gives 26 % too much lift against tank measurements, and a foil that only pitches about twice the measured thrust.
- The longest card tests were not run again for this release.
