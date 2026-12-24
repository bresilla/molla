# Gallery

`molla_gallery` (in `bin/molla_cables`) is a headless set of demo scenes. Each scene builds a
world, steps it for 10 s at 30 frames per second, checks its own physical invariants and can
record a 1920x1080 H.264 video of the run.

```text
molla_gallery --list
molla_gallery --verify [--scene NAME] [--seconds S] [--budget WALL_S]
molla_gallery --scene NAME --video PATH [--seconds S] [--budget WALL_S]
```

```sh
make verify-gallery                    # every scene, exit 1 if any check fails
make verify-gallery SCENE=pendulum
make capture-gallery SCENE=pendulum    # writes $(GALLERY_OUT)/pendulum.mp4 and .txt
make capture-gallery-all GALLERY_OUT=target/gallery
```

Captures need a Vulkan adapter. When the `nixVulkan` wrapper cannot load the driver, run
without it: `make capture-gallery SCENE=pendulum RUN_WITH=`.

Every video gets a `.txt` next to it. Its first line says what the scene shows. Its second
line says what to look for and lists every check with its value and PASS or FAIL.

## Checks

Every scene runs the generic checks:

- simulated time completed: the run reached the full 10 s. A step error or a spent wall
  budget (default 300 s, `--budget`) halts the run, and the rest of the video repeats the
  last frame with a `HALTED:` line;
- non-finite frames: no NaN or infinity in the state;
- energy gain: passive scenes never gain more than 1 % of their energy scale;
- lowest point above ground: no moving body sinks more than 1 cm into the floor.

Each scene adds its own invariants:

| scene | solver | scene invariants |
|---|---|---|
| `pendulum` | RigidWorld | period within 1 % of 4 sqrt(L_eq/g) K(sin(theta0/2)); energy drift <= 0.5 % of peak kinetic energy |
| `double_pendulum` | RigidWorld | energy drift <= 0.5 % of the available energy |
| `cartpole` | RigidWorld | horizontal momentum <= 0.1 % of (m_c + m_p) sqrt(g L); cart travel >= 0.2 m; energy drift <= 0.5 % of m g L |
| `four_bar` | RigidWorld | ball loop-closure gap <= 1 mm; crank turns within 5 % of the command; rocker swing within 1 deg of the law-of-cosines value; a revolute loop closure steps without error |
| `box_pyramid` | RigidWorld | 55 boxes in rows 10..1: top box and largest box drift <= 10 mm |
| `brick_wall` | RigidWorld | wall drift before impact <= 1 mm; >= 10 bricks move > 10 cm; the ball keeps <= 70 % of its speed 0.25 s after impact |
| `chain_stairs` | RigidWorld | ball-joint separation <= 1 mm; no link > 10 mm into a step; chain at rest at the end |
| `vehicle_terrain` | RigidWorld + WheelForces | tyre sink <= 10 % of the radius; >= 12 m driven; chassis stays upright; tyres keep contact |
| `ik_arm` | Featherstone + ArmController | wrist within 1 mm of each of four targets once settled |
| `vbd_cable` | VbdSolver | segment stretch within the cable's 1 % hard cap; pinned end fixed; cable drapes and settles |
| `jelly_cube` | VbdSolver (Neo-Hookean tets) | settled volume change <= twice the hydrostatic estimate rho g h / (2 K); rebound >= 20 mm; rests on the floor within 5 mm |
| `rope_bridge` | strands | sag within 2 % of the catenary and 0.5 % of the hinged-chain equilibrium; no broken bonds; decks fixed; deck settles |
| `quadrotor` | airflow Quadrotor | hover error <= 50 mm (altitude <= 30 mm); tracking error <= 0.25 m; waypoint hold error <= 50 mm |
| `radar_traffic` | RigidWorld + Radar | lead car detected in >= 90 % of frames, range error <= 0.3 m, speed error <= 0.25 m/s; oncoming car detected in >= 30 frames, speed error <= 0.25 m/s |
| `ultrasonic_barn` | RigidWorld + SingleBeam | halt gap within 50 mm of the 1 m stop distance; front range within 20 mm of the gate gap once the gate is nearer than 1.8 m |
| `sonar_survey` | RigidWorld + ImagingSonar + SideScan | seabed >= 20 dB over the water column (upper quartile of each band, worst frame) |

## Adding a scene

1. Copy `bin/molla_cables/src/gallery/scenes/pendulum.rs` to `scenes/<name>.rs`. Keep
   `use crate::gallery::prelude::*;`, set `pub const SPEC: Spec` (name, `about`, `look_for`,
   `view`, `seconds`, `build`) and implement `Scene`:
   - `step(&mut self, dt)` advances one frame (dt = 1/30 s) and updates the scene's maxima;
   - `draw(&self, &mut Canvas)` adds cuboids, balls, capsules, cylinders, surfaces and HUD
     lines;
   - `sample()` returns finiteness, the energy of passive scenes and the lowest clearance;
   - `checks()` returns `Check::at_most` / `Check::at_least` invariants.
2. Add `<name>,` to the `scenes! { ... }` list in `src/gallery/mod.rs`.
3. Run `make verify-gallery SCENE=<name>` and `make capture-gallery SCENE=<name>`. The
   registry test (`cargo test -p molla_cables --bin molla_gallery`) builds and draws every
   registered scene.
