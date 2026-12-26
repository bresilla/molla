# Scenes and checks

Every scene under `examples/src/<topic>/` builds a world, steps it for its length (10 s for
most) at 30 frames per second, checks its own physical invariants and can record a
1920x1080 H.264 video of the run. The same frames play live in a window.

```text
molla-examples list [--topic T] [--names]
molla-examples verify [NAME...] [--topic T] [--seconds S] [--budget S]
molla-examples record NAME --video PATH [--seconds S] [--budget S] [--zoom-out K]
molla-examples still NAME --image PATH [--at S] [--budget S] [--zoom-out K]
molla-examples run NAME
```

```sh
make verify-examples                    # every example, exit 1 if any check fails
make verify-examples TOPIC=vehicles     # one topic
make verify-example NAME=pendulum
make record-example NAME=pendulum       # writes $(EXAMPLES_OUT)/pendulum.mp4 and .txt
make record-examples EXAMPLES_OUT=target/examples
make example NAME=pendulum              # live playback: Space pauses, R restarts
```

Recording and GPU scenes need a Vulkan adapter. When the `nixVulkan` wrapper cannot load
the driver, run without it: `make record-example NAME=pendulum RUN_WITH=`.

`--zoom-out K` records from K times the scene's camera distance, for checking far-field
rendering such as ground markings over the floor. The renderer draws the studio floor with
a depth bias, so it loses depth ties to anything drawn on it or just above it at every
distance, and scenes draw ground markings at y = 0.

`still` steps a scene to `--at` seconds and renders that one frame to a PNG. Both commands
print how much of the picture the subject fills, and `record` says how far to move the
camera when the subject is small. Aim for at least half the picture height.

Scenes are drawn in a pale studio with a metre grid floor. The key light stands to the left
of the camera, set up for the middle of its path, with soft light from above and a bounce
from the floor. The title comes from the scene name, `about` wraps under it and the HUD lines
sit at the bottom left. Colours reach the screen close to the values the scene gives them, so
mid-tone and saturated colours work best.

Every video gets a `.txt` next to it. Its first line says what the scene shows. Its second
line says what to look for and lists every check with its value and PASS or FAIL.

## Checks

Every scene runs the generic checks:

- simulated time completed: the run reached the full 10 s. A step error or a spent budget
  (the spec's `limits.budget`, 300 s by default, `--budget` overrides it) halts the run, and
  the rest of the video repeats the last frame with a `HALTED:` line. The budget counts the
  process's CPU time, so a loaded machine gives the same result as a quiet one; GPU scenes
  count wall time, which covers their GPU waits. A CPU-budgeted run blocked without
  computing still halts after ten budgets of wall time. The summary line prints both CPU
  and wall seconds. `list` marks scenes with a longer budget as long scenes;
- build finished in budget: the budget clock starts when the scene's build returns, so a
  cold GPU pipeline compile is not charged to the simulation. The build has its own
  wall-time budget (the spec's `limits.build_budget`, 600 s by default); a build past it
  fails the run before the first frame. Every run prints its build time on its own line,
  and `list` marks scenes with a longer build budget as slow builds;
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
| `domino_run` | RigidWorld | all 56 dominoes fall; wave speed within 10 % of van Leeuwen's 1.273 sqrt(g h) for d/h = 0.179, s/h = 0.5, mu = 0.2; speed even within 5 % over the run |
| `newtons_cradle` | RigidWorld | momentum within 2 % and energy within 1 % across every impact; as many balls leave as arrive, at sqrt(2 g h) within 5 % |
| `gyro_tops` | RigidWorld (RK4) | steady precession within 0.1 % of the closed form; dip of the released top within 0.05 deg of the energy cubic; flip time within 1 % of 2 K(k) / rate; angular momentum within 0.1 % |
| `gear_train` | RigidWorld | speed ratio within 0.2 % of the 20 to 1 tooth count; shafts lag <= 0.2 teeth; motor work = load work + kinetic energy within 2 % |
| `marble_run` | RigidWorld | every marble reaches the tray; loop top speed within 3 % of rolling energy and >= sqrt(g R); marbles released below 2.81 R leave the loop within 3 deg of rolling theory with limited friction; sink into the track <= 1.5 mm |
| `wrecking_ball` | RigidWorld | the ground carries the wall's weight within 0.5 % before impact; no joint breaks before impact; every break is at or over its limit; >= 6 blocks thrown; chain joints within 1 mm |
| `convex_pile` | RigidWorld + convex decomposition | pieces' volume within 5 % of the solid's; no solid more than 1 mm inside another at rest; all solids stay in the bin and stop |
| `ragdoll_stairs` | RigidWorld | cones and hinges reach their limits and pass them by <= 1 deg; joint separation <= 1 mm; every figure comes to rest |
| `walking_linkage` | RigidWorld | travel per crank turn within 5 % of the linkage geometry; axle height within 10 mm of it; loop gaps <= 1 mm |
| `soft_press` | RigidWorld + hydroelastic patches | patch force within 5 % of the closed-form pressure integral for a ball, a bar and a ring; within 0.5 % of the held load |
| `long_chain` | RigidWorld on the GPU Featherstone kernel, 8 substeps, armature 1e-3 on every joint | revolute separation <= 1 mm; no joint more than 0.02 rad past its 0.45 rad limit; widest joint reaches >= 0.36 rad |
| `vehicle_terrain` | RigidWorld + WheelForces | tyre sink <= 10 % of the radius; >= 12 m driven; chassis stays upright; tyres keep contact |
| `ik_arm` | Featherstone + ArmController | wrist within 1 mm of each of four targets once settled |
| `vbd_cable` | VbdSolver | segment stretch within the cable's 1 % hard cap; pinned end fixed; cable drapes and settles |
| `jelly_cube` | VbdSolver (Neo-Hookean tets) | settled volume change <= twice the hydrostatic estimate rho g h / (2 K); rebound >= 20 mm; rests on the floor within 5 mm |
| `rope_bridge` | strands | sag within 2 % of the catenary and 0.5 % of the hinged-chain equilibrium; no broken bonds; decks fixed; deck settles |
| `quadrotor` | airflow Quadrotor | hover error <= 50 mm (altitude <= 30 mm); tracking error <= 0.25 m; waypoint hold error <= 50 mm |
| `camera_lights` | RigidWorld + TiledCamera | no pixel brighter with shadow rays than without; >= 400 shadowed pixels a frame; <= 1 % of sampled pixels off the CPU shading; >= 3 shadow traces a frame |
| `camera_textures` | RigidWorld + TiledCamera | <= 1 % of sampled pixels off the CPU texture sampler; >= 3000 textured pixels a frame |
| `camera_annotations` | RigidWorld + TiledCamera | motion vectors on the reprojected hit point over >= 1e5 pixels; still surfaces read zero motion; body ids, tight boxes and loose boxes match the host; the hidden crate reads half occluded |
| `lidar_presets` | LidarBatch presets | returns on the closed-form wall distance over >= 1e6 returns; intensity = reflectivity x cos x exp(-a t); no pulse lost in the closed hall; datasheet rows, columns and field of view; Mid-40 pulses inside its 38.4 degree cone, coverage growing over 10 frames |
| `camera_exposure` | TiledCamera shutter and noise | rolling-shutter ids and depth on a host box tracer over >= 1e5 pixels; blurred HDR = mean of host-shaded exposure samples; noisy HDR, depth and colour on the host noise model |
| `radar_traffic` | RigidWorld + Radar | lead car detected in >= 90 % of frames, range error <= 0.3 m, speed error <= 0.25 m/s; oncoming car detected in >= 30 frames, speed error <= 0.25 m/s |
| `ultrasonic_barn` | RigidWorld + SingleBeam | halt gap within 50 mm of the 1 m stop distance; front range within 20 mm of the gate gap once the gate is nearer than 1.8 m |
| `sonar_survey` | RigidWorld + ImagingSonar + SideScan | seabed >= 20 dB over the water column (upper quartile of each band, worst frame) |
| `quadruped_walk` | RigidWorld | mean speed within 4 % of the command on flat ground and over the steps; ground impulse = weight and momentum change within 1 %; demanded torque <= motor limit; foot slip <= 10 mm a stance; trunk tilt <= 8 deg |
| `gripper_pick` | RigidWorld | a grasp at 70 % of m g / (2 mu) lifts nothing; pad impulse = weight and momentum change within 2 %; friction <= 75 % of the cone; parts placed within 3 mm and 1 deg |
| `robot_sorting_cell` | RigidWorld | all six boxes end in the bin of their colour; boxes ride at belt speed within 2 %; tool closes within 3 mm of the moving box; creep between the pads <= 1 mm |
| `hexapod_terrain` | RigidWorld | never fewer than 3 feet down; centre of mass >= 5 mm inside the support polygon; speed within 4 %; ground impulse = weight and momentum change within 1 %; >= 50 mm of ground relief |
| `tendon_hand` | RigidWorld + spatial tendons | cable lengths on the pulley law r theta within 0.05 mm; grip force within 5 % of the commanded tip force; drum turns within 3 % of the law for round tips rolling without slip, sweep (1 + r / R); tensions stay between slack and limit |
| `wheeled_balancer` | RigidWorld | a push at 85 % of the closed-form capture limit is recovered and one at 115 % is not; lean rate after a push within 6 % of the impulse law; back on the mark within 30 mm |
| `parallel_robot` | RigidWorld | platform tracking error <= 1.5 mm; ball-joint loop gap <= 0.5 mm; platform tilt <= 0.2 deg; motor angles on the closed-form inverse kinematics within 0.1 deg |
| `throw_to_target` | Featherstone adjoint + RigidWorld | adjoint gradient within 1e-5 of central differences; first throw misses by >= 0.5 m, the last by <= 10 mm; the last ball passes the ring centre within 25 mm in the contact world and stays in the basket |
| `learned_policy` | Featherstone VectorizedArmEnv | on held-out goals the untrained network misses by >= 25 cm on average, the trained one by <= 4 cm, with >= 90 % reached within 5 cm; the shown arm ends each goal within 4 cm on average (random seeds 11, shown, and 23 pass; seed 47 fails this last check at 27 cm). The posture cost was picked by hand |
| `robot_team` | RigidWorld | mean force along the beam within 5 % of the commanded 15 N press and pull; impulse of both arms = beam weight and momentum change within 2 %; beam tracking <= 5 mm |

`brick_wall` runs on a 1100 s CPU budget, 1.5 times its slowest measured run of 676 s: a
wall drift of 1e-15 mm before impact decides whether the debris settles into 8 or 16
islands of 150 rows or more, and that count sets the cost after 3.5 s.

## Where a slow marble leaves the loop

`marble_run` compares the drop-off angle with the motion below. It uses only the marble's mass
`m` and radius `r`, the friction `mu = 0.7`, the groove and the loop; `m` and `r` cancel.

- The marble's centre moves on a circle of radius `R = 0.36 m`; `a` is the angle from the
  bottom and `v` the speed. The track pushes with `N = m (v^2 / R + g cos a)`, and the marble
  leaves where `N = 0`.
- The groove walls have normals `(+-0.6, 0.8)`, so together they press with `N / 0.8` and
  friction along the track is at most `mu N / 0.8`.
- The marble turns about the line through its two contacts, `0.8 r` from its centre. With
  `u = 0.8 r w` for spin `w`, inertia `2/5 m r^2` and forward friction `f`:
  `m v' = f - m g sin a` and `m q u' = -f`, where `q = 0.4 / 0.64 = 0.625`.
- Rolling means `u = v`, which needs `f = q / (1 + q) m g sin a`. A marble released from rest
  at height `h` then has `v^2 = 2 g (h - R + R cos a) / (1 + q)`.
- `N` falls to zero before the marble leaves, so the friction needed exceeds its limit first.
  From there the marble slips with `f = mu N / 0.8`. With `c = 2 mu / 0.8` and
  `y = v^2 / (g R)` this is `dy/da = c (y + cos a) - 2 sin a`, solved by
  `y = ((2 - c^2) cos a + 3 c sin a) / (1 + c^2) + K e^(c a)`, with `K` set where slip starts.

| release height | leaves at | with unlimited friction | simulated, step 0.35 ms | simulated, step 0.69 ms |
|---|---|---|---|---|
| 2.45 R | 141.3 deg | 143.1 deg | 140.1 deg | 136.8 deg |
| 2.15 R | 127.6 deg | 129.4 deg | 127.2 deg | 125.1 deg |
| 1.85 R | 116.3 deg | 118.0 deg | 114.6 deg | 116.4 deg |

The scene uses the 0.35 ms step, where the largest miss is 1.7 deg. At twice that step it is
4.5 deg, over the 3 deg limit. The two higher marbles get closer to the theory at the finer step;
the lowest one, close to it at the coarse step, moves 1.7 deg away. Against the angles with
unlimited friction the scene would miss by 3.4 deg and fail the limit.

## Adding a scene

1. Copy `examples/src/joints/pendulum.rs` to `examples/src/<topic>/<name>.rs`. Keep
   `use crate::harness::prelude::*;`, set `pub const SPEC: Spec` (name, `about`, `look_for`,
   `view`, `seconds`, `limits`, `gpu`, `build`; `gpu: true` when the build creates a GPU
   engine; `limits: Limits::DEFAULT`, or `Limits { budget: 900.0, ..Limits::DEFAULT }` to
   change one limit, so limits added later need no edit to the scene) and implement `Scene`:
   - `step(&mut self, dt)` advances one frame (dt = 1/30 s) and updates the scene's maxima;
   - `draw(&self, &mut Canvas)` adds cuboids, balls, capsules, cylinders, surfaces and HUD
     lines;
   - `sample()` returns finiteness, the energy of passive scenes and the lowest clearance;
   - `checks()` returns `Check::at_most` / `Check::at_least` invariants.
2. Declare `pub mod <name>;` in `examples/src/<topic>/mod.rs` and add
   `Entry::Scene(&<name>::SPEC)` to that topic's `EXAMPLES`.
3. Run `make verify-example NAME=<name>` and `make record-example NAME=<name>`. The smoke
   tests (`make test-examples`) build and draw every registered scene: CPU scenes in a child
   process with no Vulkan driver, so an undeclared GPU scene fails there, and `gpu: true`
   scenes in an ignored test that the recipe runs under `flock $(GPU_LOCK)`.
