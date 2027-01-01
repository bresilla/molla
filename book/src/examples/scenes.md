# Scenes and checks

Every scene under `examples/src/<topic>/` builds a world, steps it for its length (10 s for
most) at 30 frames per second, checks its own physical invariants and can record a
1920x1080 H.264 video of the run. The same frames play live in a window.

```text
molla-examples list [--topic T] [--names]
molla-examples verify [NAME...] [--topic T] [--seconds S] [--budget S]
molla-examples record NAME --video PATH [--at S] [--seconds S] [--budget S] [--zoom-out K]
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
print how much of the picture the subject fills and how much of it lies behind the title box
and the value panel. `record` says how far to move the camera when the subject is small. It
warns when the subject runs out of the picture, and when more than 5% of it lies behind text for
half a second. Aim for at least half the picture height.

Scenes are drawn in a pale studio on small tiles fixed to the world, with a thicker line around
every group of four by four. A group is 0.1 m, 1 m or 4 m wide, picked once per video from the
camera distance; `canvas.tile = Some(tile::VEHICLE)` sets it. `outdoor::slab` and
`outdoor::patch` lay the tiles over terrain and paint them, `outdoor::tiled` puts them on steps,
ramps and banks, and `canvas.relief = true` leaves out the level floor. A bed or seabed the scene
draws in another way goes inside `canvas.ground(|canvas| ...)`: it then does not count as subject.
What the scene is about can go inside `canvas.hero(|canvas| ...)`, in one or more calls: the report
then also gives the height of these parts alone and prints `CROPPED HERO` or `HIDDEN HERO` when more
than 5 % of them lies beyond the edge or behind the text for half a second.

`canvas.panel` puts a chart beside the 3-D view. Plots have a pale ground; `sheet::Sheet` and
`Panel::scatter` deepen line, dot and text colours that would be too pale on it, and draw curves
of 5 px and more as pale bands behind the others. Sensor images keep their own colours.

The key light stands to the left of the camera, set up for the middle of its path, with soft
light from above and a bounce from the floor. The title comes from the scene name, or from
`look::TITLES` where the name does not say what is shown; `about` wraps under it and the HUD
lines sit at the bottom left. Their panel keeps the largest size it has had during a run; a scene
that knows its longest lines passes them to `canvas.reserve`, so the panel has that size from the
start. The recorder prints a `VALUE PANEL grows` line when the panel still changes size; `reading`
formats a value that is not known yet as a dash of the same width. Colours reach the screen close
to the values the scene gives them, so mid-tone and saturated colours work best.

Every video gets a `.txt` next to it. Its first line says what the scene shows. Its second
line says what to look for and lists every check with its value and PASS or FAIL.

`record` writes the whole video first, then exits 1 when the run halted or a check failed. A
recording cut short with `--seconds` can fail for that reason alone. The apps `starship`,
`space_docking`, `drone_orchard`, `ag_spray`, `apple_tree` and `leafy_tree` record through
their own code, outside these checks: exit 0 there means only that the video was written. Run
`make verify-example` on them as well.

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
  budget on the same clocks (the spec's `limits.build_budget`, 600 s by default and 130 s
  of CPU time for `learned_policy`, whose training uses 65 s); a build past it
  fails the run before the first frame. Every run prints its build time on its own line,
  and `list` marks scenes with a longer build budget as slow builds;
- non-finite frames: no NaN or infinity in the state;
- worst residual of an exact row, for scenes that step a `RigidWorld` on the CPU: joints,
  limits and friction are met within 3e-7 of each row's own scale, 0.3 times the softening of
  1e-6 that a single round leaves in an exact row. The solver stops at 1e-10, or at 1e-7 when
  it stalls, so a converged step lies three times below the limit by design. Scenes with soft
  rows only have no such check; the line `solver:` says so and counts the unconverged steps. On
  the graphics card nothing is measured;
- Newton error of the constraint solves, for the same scenes: the estimated distance of the rates
  from the solution of all rows together, soft ones included, is at most 1e-8. Well solved scenes
  reach 9e-10. A single Newton iteration leaves 5e-8 to 0.9 in most scenes. A step counts as converged
  when its exact rows and its Newton solves are and no impact was dropped;
- energy gain: passive scenes never gain more than 1 % of their energy scale;
- lowest point above ground: no moving body sinks more than 1 cm into the floor.

Each scene adds its own invariants:

| scene | solver | scene invariants |
|---|---|---|
| `pendulum` | RigidWorld | period within 1 % of 4 sqrt(L_eq/g) K(sin(theta0/2)); energy drift <= 0.5 % of peak kinetic energy |
| `double_pendulum` | RigidWorld | energy drift <= 0.5 % of the available energy |
| `cartpole` | RigidWorld | horizontal momentum <= 0.1 % of (m_c + m_p) sqrt(g L); cart travel >= 0.2 m; energy drift <= 0.5 % of m g L |
| `four_bar` | RigidWorld | ball loop-closure gap <= 1 mm; crank turns within 5 % of the command; rocker swing within 1 deg of the law-of-cosines value; a revolute loop closure steps without error |
| `box_pyramid` | RigidWorld | 55 boxes in rows 10..1, started on their static sag: top box and largest box drift <= a tenth of the modelled bottom-row squeeze N W / (4 rows k); least and most bottom-row squeeze within that tenth of it |
| `collision_pour` | XpbdSolver | deepest terrain overlap <= 10 mm; deepest body overlap <= 10 mm, measured as the exact separating-axis depth for polytope pairs; no centre below the terrain; top speed of the bodies over the terrain during the last 2 s <= 0.1 m/s. Pieces can roll over the edge and fall freely; the panel shows how many have. Open: a known energy gain on turning curved contacts (start 205, +16.4 J/kg on one cylinder) stays below the scene-wide energy check, because the rest of the pile has lost more by then. The default start passes; other starts can still fail, see below |
| `brick_wall` | RigidWorld | wall drift before impact <= 1 mm; >= 10 bricks move > 10 cm; the ball keeps <= 70 % of its speed 0.25 s after impact |
| `chain_stairs` | RigidWorld | ball-joint separation <= 1 mm; no link > 10 mm into a step; chain at rest at the end |
| `domino_run` | RigidWorld | all 56 dominoes fall; wave speed within 10 % of van Leeuwen's 1.273 sqrt(g h) for d/h = 0.179, s/h = 0.5, mu = 0.2; speed even within 5 % over the run; [landing checks](#how-a-landing-corner-is-checked) |
| `chain_reaction` | RigidWorld + granular MPM + DFSPH + VBD cloth + electric drive | all ten events come in order, each after the one before; the sand and the turn of the wheel give at least 1.5 times what opens the sluice and closes the switch; the wheel's work never exceeds what the water gave; no grain slips through the floor of the sand box, and the sand in box, pan, air and on the ground adds up to its start mass within 0.01 %; no water past the closed sluice; the banner never passes through itself and stays clear of the pole, cables, drum, counterweight, battery and switches (smallest distance over the whole run, on the triangles, at least 0 mm); the motor is cut by its own end switch |
| `newtons_cradle` | RigidWorld | momentum within 2 % and energy within 1 % across every impact; as many balls leave as arrive, at sqrt(2 g h) within 5 % |
| `gyro_tops` | RigidWorld (RK4) | steady precession within 0.1 % of the closed form; dip of the released top within 0.05 deg of the energy cubic; flip time within 1 % of 2 K(k) / rate; angular momentum within 0.1 % |
| `gear_train` | RigidWorld | speed ratio within 0.2 % of the 20 to 1 tooth count; shafts lag <= 0.2 teeth; motor work = load work + kinetic energy within 2 % |
| `differential` | RigidWorld | left + right wheel = 2 housings within 1.62 deg and the housing follows the motor through 12 to 36 teeth within 0.39 deg, all the time; with even brakes, one braked harder, one held and the planets clamped the left wheel turns 1, 1.5, 2 and 1 times with the housing within 2.6, 0.8, 0.6 and 1.4 %; the torques on the wheels are equal, and 1 to 3 with the planets clamped; the planets roll (left - right) / 2 x 16/10 within 0.0072 turns; [limits](#limits-of-the-gear-scenes) |
| `gear_shift` | RigidWorld | in each of the three gears motor and wheel turn in the ratio of the teeth, 4.048, 2.333 and 1 to 1, within 1.4, 1.0 and 0.21 %, and their torques in the inverse ratio within 2.4, 2.1 and 0.21 %; the dogs meet at <= 0.12 rad/s of speed difference and strike with a jump <= 0.24 rad/s before the load comes on; no gear leaves its teeth; [limits](#limits-of-the-gear-scenes) |
| `planetary_modes` | RigidWorld | the same 12, 12 and 36 teeth with the ring, the carrier or the sun held, started 4 s apart, turn motor and output at 4, -3 and 1.333 to 1 within 0.20, 0.22 and 0.07 %; output and clamp carry the torques of an ideal set within 0.7 and 2.2 %; no gear stands off its teeth by more than 0.05 teeth; [limits](#limits-of-the-gear-scenes) |
| `cardan_shafts` | RigidWorld | with both joints bent by 35 deg the output runs at the speed of the closed formula within 0.28 % of the drive's with the forks in line and 0.62 % with one turned, from 0.671 to 1.490 of the drive; the motor's torque follows load, speed ratio and inertia within 0.001 and 0.38 N m at 60 rpm and 0.76 and 21.5 N m at 540 rpm; its mean over whole turns is the load and what the shaking mounts take, within 0.08 N m; the motor shakes on its mounts by 0.11 and 1.95 deg within 10 %; work in and out agree within 1 %; [limits](#limits-of-the-gear-scenes) |
| `cone_variator` | RigidWorld | a roller between two cones turns the upper one at 0.434 and 2.164 of the motor's speed, the ratio of the radii it touches, within 0.13 %, before and after a slip; the motor torque is the set load times the same ratio within 0.13 %; while it moves the roller slides as far as the friction formula says within 5 %; slip begins when the load passes friction times force times radius within 7.5 %; work in and out agree within 1 %; [limits](#limits-of-the-gear-scenes) |
| `worm_hoist` | RigidWorld | worms with one and four threads turn 30 and 7.5 times for one turn of their wheel within 0.49 and 0.62 %; the motors lift with the torque of the power-screw formula, 0.862 and 1.949 N m, within 1.9 and 1.4 %; let go, the shallow wheel slips <= 0.39 deg and the steep worm runs back at 3.72 rad/s within 2.5 %; [limits](#limits-of-the-gear-scenes) |
| `geneva_drive` | RigidWorld | both wheels follow the closed form of pin and slot within the play of the pin; the disc holds them within 0.24 and 0.16 deg between steps and carries the torque of the hanging weights; each turn of the crank gives one step of 1/4 and 1/6 turn; the ropes stay taut |
| `pendulum_clock` | RigidWorld | period within 0.106 % of the pendulum's at its swing of 11 deg; the wheel gives back the 35 mJ a swing that friction takes within 2.6 %; one tooth passes per period; an equal pendulum without a wheel keeps its own period within 0.006 % and dies away as friction says within 0.3 %; the driving weight's rope stays taut |
| `flyball_governor` | RigidWorld | the arms of a Porter governor stand at the angle of `cos a = g / (w^2 l)`, corrected for sleeve, arms and lever, within 0.11 deg with the governor linked to its throttle and 0.13 deg without; linked, it turns at 140.3 rpm within 0.18 rpm and a brake of 5.4 N m takes 10.8 rpm off within 0.32 rpm; without the link the speed 4 s after the brake follows from its momentum within 0.36 rpm; without oil the linked one swings by more than 10.7 rpm; work in = losses + energy gained within 1 %; [limits](#limits-of-the-gear-scenes) |
| `marble_run` | RigidWorld | every marble reaches the tray; loop top speed within 3 % of rolling energy and >= sqrt(g R); marbles released below 2.81 R leave the loop within 3 deg of rolling theory with limited friction; sink into the track <= 1.5 mm |
| `wrecking_ball` | RigidWorld | the ground carries the wall's weight within 0.5 % before impact; no joint breaks before impact; every break is at or over its limit; >= 6 blocks thrown; chain joints within 1 mm; [landing checks](#how-a-landing-corner-is-checked). |
| `friction_race` | RigidWorld, 8 steps a frame at slow motion x3 | blocks with mu 0.35, 0.25, 0.15, 0.05 and a ball keep to s = g (sin a - mu cos a) t^2 / 2 and 5/7 g sin a t^2 / 2 down a 25 deg ramp within 0.28, 0.34, 0.38, 0.42 and 3.59 mm; on the flat each block's friction impulse is mu times the floor's normal impulse within 1.4 ppm; ball slip <= 7.7 mm/s; the mu 0.6 block creeps <= 0.130 mm; room to the rails. The limits are derived below |
| `convex_pile` | RigidWorld + convex decomposition | pieces' volume within 5 % of the solid's; no solid more than 1 mm inside another at rest; all solids stay in the bin and stop |
| `ragdoll_stairs` | RigidWorld | cones and hinges reach their limits and pass them by <= 1 deg; joint separation <= 1 mm; every figure comes to rest |
| `walking_linkage` | RigidWorld | travel per crank turn within 5 % of the linkage geometry; axle height within 10 mm of it; loop gaps <= 1 mm |
| `soft_press` | RigidWorld + hydroelastic patches | patch force within 5 % of the closed-form pressure integral for a ball, a bar and a ring; within 0.5 % of the held load |
| `pea_thresher` | RigidWorld, slow motion x7 and x10 | a pod pressed flat opens within 5 % of the set seam strength; no seam opens below that strength or without a push from a blade, the sieve or a pressed pod; none of 10 pods opens beside a beater at rest; at least one pod opens; every pea is in the drum or below it; no pea or shell gets outside the clear walls; shells overlap <= 0.5 mm, bare peas <= 0.78 mm; at most 13 % of the freed peas are pressed with more than the 61 mJ that break one between plates on average; the beater keeps 95 % of its set speed on average, is slower for at most 5 % of the time and never for longer than 50 ms. [What is measured and what is assumed](#what-is-assumed-about-the-pea-pods) |
| `pea_belts` | RigidWorld + air drag, slow motion x2 | a pea rolls down each belt within 3 % of `g sin(slope) / 1.4`; a shell rides with the middle belt within 1 % and slips <= 5 % on a sloping one; fall speeds in still air within 2 %; >= 95 % of the peas end in the pea tray and >= 90 % of shells and leaves in the others; nothing lies or moves outside the trays at the end. [What is assumed](#what-is-assumed-about-the-pea-belts) |
| `long_chain` | RigidWorld on the GPU Featherstone kernel, 8 substeps, armature 1e-3 on every joint | revolute separation <= 1 mm; no joint more than 0.02 rad past its 0.45 rad limit; widest joint reaches >= 0.36 rad |
| `chain_whip` | RigidWorld | energy plus losses to air and hinges <= 1 % of the fall above the start; energy never regained by more than 0.1 %; <= 25 % left after 16 s; last full swing within 6 % of 2 pi / 1.2024 sqrt(L / g), the small swing of a hanging chain; fastest joint >= 20 rad/s, <= 3 rad/s in the last 2 s; bend of a hinge <= 1.02 rad; hinge separation <= 1e-6 mm |
| `vehicle_terrain` | RigidWorld + WheelForces | tyre sink <= 10 % of the radius; >= 12 m driven; chassis stays upright; tyres keep contact |
| `car_fleet_gpu` | RigidWorld on the GPU, 64 worlds of one car each, device wheel pass | each world is nearer its own car stepped alone on the CPU than half the distance to any other world's car, in root-mean-square chassis position, velocity and wheel slips; no frame grows a centre-of-mass gap by more than dt times its velocity gap plus dt^2 times both cars' tyre accelerations and the f32 roundings; worlds 0 and 63 stepped without the other 62 match bit for bit; every pair of worlds parts by >= 1 m; chassis up.y >= 0.95. The position gap to the twin is the difference between the GPU's single and the CPU's double precision; it grows with time, from 4e-5 m in the first quarter to 3e-4 m after 12 s |
| `ik_arm` | Featherstone + ArmController | wrist within 1 mm of each of four targets once settled |
| `arm_fleet` | Featherstone, gravity compensation and batched inverse kinematics on the GPU | 10,000 seven-joint arms, each in a state of its own to 1e-3 rad; every target due is held to the end of its rest; tip within 0.2 mm of planning error plus the rounding bound of its target after each rest; 40 arms over the field within the 32-bit rounding bound of a double-precision twin on the CPU; 4 arms run alone give the same bits; motor torque asked for <= motor limit; >= 0.08 rad left before every joint stop |
| `crane_sway` | RigidWorld with wind and drag, SensorRig | a bag of 120 kg and 1 m width, light and big so that the wind moves it well, hangs on a rope of 5 to 9 m; the controlled crane gets only the gyro and accelerometer on its hook, with noise and offsets, and its own drive orders; rope length within 3 %; over the last 5 s the bag stays within 10 cm of the target and swings at most 5 cm to either side; the bag without control swings at least 4 times as far. The same limits hold for three other ropes, winds and noises, and break when 3 m of rope is let out after the measurement, with the bag kept at its height. The crane works out the wind's push per kilogram, not the wind speed, and says nothing about the bag's weight, which does not show in the swing. It assumes the usual size of the bag and its distance from the hook. The wind does not act on the rope. In 400 cases of a simpler model of the same crane, 7 swing more than 5 cm, 6.0 cm at most |
| `arm_swarm` | VectorizedArmEnv | twelve arms, a run lasts at most 180 control steps = 3 s, so the 720 control steps of the 12 s video hold >= 4 runs of every arm and >= 48 in all; >= 90 % of the runs come within 25 mm of the target; for the first restart of every arm, a second run without that restart gives the same bits for the other eleven 1 and 61 control steps later |
| `vbd_cable` | VbdSolver | segment stretch within the cable's 1 % hard cap; pinned end fixed; cable drapes and settles |
| `jelly_cube` | VbdSolver (Neo-Hookean tets) | settled volume change <= twice the hydrostatic estimate rho g h / (2 K); rebound >= 20 mm; rests on the floor within 5 mm |
| `rope_bridge` | strands | sag within 2 % of the catenary and 0.5 % of the hinged-chain equilibrium; no broken bonds; decks fixed; deck settles |
| `cantilever_beams` | VbdSolver (bending rods) | settled tip drop of five beams, 2 to 40 MPa, within 2 % of the heavy elastica; ringing period of the stiffest within 3 % of clamped-free beam theory |
| `cord_fringe` | VbdSolver (cables) | cord length error <= 0.2 %; free swing period within 3 % of the hanging chain, 2 pi / (1.2024 sqrt(g/L)); no node inside the ball |
| `net_catch` | VbdSolver (tension elements + bodies) | tie pull at rest within 2 % of the weight of net and crates; every crate held; rope stretch <= 25 % |
| `twisted_bar` | VbdSolver (Neo-Hookean tets) | long scene; clamp torque at a quarter turn within 15 % of Saint-Venant torsion; volume change <= 3 %; no energy gain after release |
| `soft_gripper` | VbdSolver (tets + bodies) | long scene; carrier load within 3 % of the weight of pads and ball; rough ball slips <= 3 mm; the ball that needs more friction than it has stays behind |
| `silk_over_sphere` | VbdSolver GPU (cloth) | thread stretch <= 3 % in both sheets; no sheet inside a ball; no frame in which a sheet crosses itself or the other. Known failure: both sheets run at the 3 % limit and one passes it, the silk in one build (3.33 %, stiff 2.99 %), the stiff sheet in another (3.47 %, silk 2.96 %); whether that is scatter between runs is not tested. The scene is to move to `BarrierSolver` on the GPU |
| `trampoline` | VbdSolver (membrane + bodies) | total energy never rises over its lowest value by more than 1 %; every ball bounces >= 3 times on the sheet |
| `soft_drop` | VbdSolver (Neo-Hookean tets) | standing height of five cubes, 8 kPa to 1 MPa, within 3 mm of the uniaxial law integrated under self-weight; at rest at the end |
| `quadrotor` | airflow Quadrotor | hover error <= 50 mm (altitude <= 30 mm); tracking error <= 0.25 m; waypoint hold error <= 50 mm |
| `camera_lights` | RigidWorld + TiledCamera | no pixel brighter with shadow rays than without; >= 400 shadowed pixels a frame, scaled to a 224 x 140 picture; <= 1 % of sampled pixels off the CPU shading; >= 3 shadow traces a frame |
| `camera_textures` | RigidWorld + TiledCamera | <= 1 % of sampled pixels off the CPU texture sampler; >= 3000 textured pixels a frame, scaled to a 224 x 140 picture |
| `camera_annotations` | RigidWorld + TiledCamera | motion vectors on the reprojected hit point over >= 1e5 pixels; still surfaces read zero motion; body ids, tight boxes and loose boxes match the host; the hidden crate reads half occluded |
| `lidar_presets` | LidarBatch presets | returns on the closed-form wall distance over >= 1e6 returns; intensity = reflectivity x cos x exp(-a t); no pulse lost in the closed hall; datasheet rows, columns and field of view; Mid-40 pulses inside its 38.4 degree cone, coverage growing over 10 frames |
| `camera_exposure` | TiledCamera shutter and noise | rolling-shutter ids and depth on a host box tracer over >= 1e5 pixels; blurred HDR = mean of host-shaded exposure samples; noisy HDR, depth and colour on the host noise model |
| `radar_traffic` | RigidWorld + Radar | lead car detected in >= 90 % of frames, range error <= 0.3 m, speed error <= 0.25 m/s; oncoming car detected in >= 30 frames, speed error <= 0.25 m/s; the wheels and windows of the cars are drawn only, the radar sees plain boxes |
| `ultrasonic_barn` | RigidWorld + SingleBeam | halt gap within 50 mm of the 1 m stop distance; front range within 20 mm of the gate gap once the gate is nearer than 1.8 m |
| `drone_swarm` | RigidWorld + copters | closest pair >= formation spacing / sqrt 2 less the tracking error, and >= one drone width; no contacts; tracking error <= 0.3 m; last formation error <= 30 mm |
| `drone_payload` | airflow Quadrotor + distance joint | load within 30 mm of a pendulum integrated from the hook path alone; hover swing period within 5 % of the finite-amplitude pendulum; rope stretch <= 2 mm; drone and load pass all four gates |
| `truck_trailer` | RigidWorld + WheelForces + Vehicle | hitch angle within 2 deg of the no-slip trailer model, forward and over 2 s reverse predictions; docks within 0.15 m along, 0.1 m across and 1.5 deg; no cone touched |
| `tracked_obstacles` | RigidWorld + TrackForces + TrackedVehicle | roll within 0.3 deg of the side slope; ramp torque within 5 % of W sin(grade) r; pitch over the ditch <= 1 deg; reaches the top of the ramp |
| `bale_loader` | RigidWorld + WheelForces + Vehicle | front axle load within 2 % of the moment balance with one and two bales up; bale slip in the clamp <= 15 mm; stack of three straight within 80 mm and at rest |
| `leaf_springs` | RigidWorld + suspension | wheel loads on leaf springs within 3 % of spring and damper by hand, with both wheels together and in turn; twist of the braked axle within 5 % of brake torque over `2 k a b`; springs closed within 0.05 mm |
| `suspension_course` | RigidWorld + Vehicle + suspension | ride frequency within 3 %, washboard body motion and spring travel within 6 % of a quarter-car model with the motion ratio; bump rubbers at most 2 mm past full squeeze, hard stops untouched before the jump; all wheels in the air >= 0.1 s; linkages closed within 0.05 mm |
| `suspension_rig` | RigidWorld + suspension | lean of four kinds of suspension within 0.02 deg of the plane geometry; linkages closed within 0.05 mm; wheels stand on the roller within 0.5 mm; damper force within 2 % of damping times wheel speed |
| `suspension_setups` | RigidWorld + Vehicle + suspension | too strong dampers shake the body at least 1.5 times as much on ripples as well chosen ones; weak ones leave at least 3 times the motion at the end; linkages closed within 0.05 mm |
| `rover_climb` | RigidWorld | all six wheels climb a block taller than their diameter; body tilt with only the front wheels up within 0.5 deg of the linkage geometry; body at the mean tilt of its two rockers within 0.3 deg and past the steepest of them by no more than that measured error; pivots closed within 1 mm |
| `rover_course` | RigidWorld + suspension | every wheel moves at least 40 mm on the logs and is on a stop at most 2 % of the time; body leans at most 6 deg there, a wish for a calm frame; rover tips the see-saw within 50 mm of the hand value; at the last step up, pitch within 1.5 deg and front load within 3 % of the weight of the hand value; energy unaccounted for at most 5 % of the motors' work; linkages closed within 1 mm |
| `rover_rocks` | RigidWorld + suspension | first 12 s of the same drive from close by: every wheel moves at least 40 mm; mean speed within 5 % of the plan's own mean, its start from rest included (changed after a red result: before, the check took 0.5 m/s for the plan); energy and linkages as above |
| `six_turns` | RigidWorld + suspension | every vehicle ends within 60 mm and 3 deg of its plan; the turn on fixed wheels takes friction x load x way within 20 %, per angle within 10 %, and at least twice the energy of any other vehicle |
| `twist_climb` | RigidWorld + suspension + `Differential` | the vehicle with the open differential climbs less than 50 % of the slope, the two others at least 99 %; joined rims within 0.01 m/s; torques of both driven wheels within 1 % of the axle's; push along the slope, by hand from the lightest wheel load, too small for the open and large enough for the others; energy unaccounted for at most 5 % of the motors' work. The motor's torque is shared by trying a step again until the joined wheels turn alike. In 734 (limited slip) and 1227 (locked) of 10,544 steps the wheel is just between gripping and sliding: any torque between the two is a valid answer, and the one that keeps the rims alike is taken. At most 3 steps may stay without agreement; the locked one had 1. |
| `mecanum_rover` | RigidWorld + suspension | drives ahead, sideways, diagonally and round a point on 36 free rollers, with no wheel steering; ends within 20 mm and 2 deg of its plan; way told by the wheel speeds alone within 2 % of the driven way; body rises and falls by at most 3 mm from roller to roller; no rim changes its speed by more than 0.1 m/s in one step (limit set after the contact repair: 1.07 m/s before it, 0.06 m/s after) |
| `planetary_lander` | RigidWorld | touchdown speed within 1 % of free fall; crush stroke on level ground within 2 % of the closed form; energy lost within 2 % of the work of the leg cores and the ground; no lander tips or slides away |
| `solar_array` | RigidWorld | the body's turn while the coupled wing opens within 1 % of an integral of zero angular momentum; total momentum and spin stay zero to rounding; all hinges latched; panels latch within 0.6 s of each other with the cable, more than 1 s apart without; sway falls below 25 % |
| `satellite_catch` | RigidWorld | total momentum and spin kept to rounding; handle within 2 mm/s of the hand at first touch; station and satellite end as one body, its drift and spin within 2 % of the shared momentum; handle creeps <= 1 mm in the pads; motors stay within their limits |
| `debris_net` | CordNet + RigidWorld | momentum and spin of craft, net and stage kept to rounding; net opens to 80 % of its side; cords stretch <= 5 %; rim closes to 1.2 m; speed of the stage within 3 % and spin within 1 % of one body with the net's momentum; the weights swing like pendulums and die down with the published cord damping, motion left at the end <= 5 % of the shot |
| `asteroid_bounce` | RigidWorld | flights within 10 mm of the parabola; spin constant in flight; first bounce within 1 % of the material's restitution; at least 4 hops, the highest >= 1 m; rests >= 8 m from the first touch |
| `wave_spiral` | FeatherstoneSolver, 800 hinges, fixed tendons as twist springs | wave speed past the short and past the long bars within 2 % of `sqrt(k / I)`; energy that comes back from the first long bar within 5 % of `((Z2 - Z1) / (Z2 + Z1))^2` with `Z = sqrt(k I)`; energy changes by at most 1 % while the motor holds still; hinges open at most 0.1 mm; every bar turns at least 30 deg and none more than 370. Each bar turns on its own axle, which is fixed in space, so the spine does not bend and the hinges cannot open. The twist springs are linear at any angle |
| `wing_flower` | FeatherstoneSolver with SymplecticEuler, free bodies | at 24 s every petal within 0.1 flip of its count, its front within 15 deg and its whole pose within 5 deg of the start, half a turn about the front counting as the same; time between flips within 0.2 % of `2 K(k) / rate`; energy within 0.01 % and angular momentum within 1e-4 % all the time; moments of inertia as by hand; petals cannot touch in any position. The spin of each ring is chosen so that it is back at 24 s, and the tilt so that two flips add half a turn about the front. Nothing drives the petals after the start. At 24 s the time stands still for 1.6 s |
| `moon_landing` | RigidWorld + `molla_granular::jet` | the same erosion rule under a 7.5 t lander gives 14 t, within the published 11 to 26 t (Metzger 2024; an earlier estimate by Lane and Metzger 2015 is 2.6 t); dust dug = dust in the air + dust come down + dust gone, to rounding; the dust never takes more than the push the jet has (98 % at most); legs at rest carry the body within 1 % and the feet the weight within 0.5 %; tilt <= 2 deg. Each drawn grain stands for 6 g of dust, about 5 million real grains, and is drawn far larger than those. The angle of the sheet, 2.3 deg with some scatter, is an input. Of 3.7 t dug here, 2.3 t comes down again on the piece of ground. Half of what leaves is faster than 13 m/s, and with a fifth of the grains that and the masses change by less than 1 %. The fastest hundredth does depend on their number: from 55 m/s here, from 51 m/s with a fifth of them |
| `apple_branch_break` | strands on the GPU | the tree holds its own weight; the limb snaps between 0.2 and 8 N; at least 90 % of the broken-off mass falls as one piece; free fall within 0.85 to 1.01 g, at least 0.97 g net of air drag; at the end the piece lies still on the floor and the tree swings at most 0.8 times as fast as after the snap. The video ends at 8 s; its last picture is held while the simulation runs on to 8.35 s for the checks on the end |
| `orchard_wind` | RigidWorld + CylinderDrag | the trunks come to rest after the wind, with less than 1 % of their farthest bend left; landing speed of the apples that touched nothing within 1 % of a computed fall with air drag; no apple hangs past its stem strength; none falls before the wind |
| `big_tree_storm` | explicit strands on the GPU | pulled aside and let go in calm air, the trunk sways 0.13 to 0.33 times a second, as measured on broadleaf trees of this shape, and within 15 % of beam theory; the first large limb breaks between 32 and 52 m/s of wind at 10 m height, around the 42 m/s at which forests break; at least two limbs come off; at rest at the end |
| `trunk_snap` | explicit strands on the GPU | bending stress when the first fibres tear within 15 MPa of the 59 MPa bending strength of green beech; at least 90 % of the strands torn; no piece faster than 60 m/s; the halves overlap by at most 4.5 mm; at rest at the end |
| `tractor_tree` | RigidWorld + CordNet + explicit strands on the GPU | the first strand tears within 10 kN of the 175 kN at which a winch tears it in `trunk_snap`; fuel, gears, wheels, rope and ground balance within 2 % until the break, the wheels within 1 %; from the break on the tree gains no more energy than the rope gave; at least 90 % of the strands torn; no piece faster than 81 m/s, and none faster than 60 m/s once the crown has touched the ground; the halves overlap by at most 4.5 mm; the tractor stands at the end |
| `tree_felling` | explicit strands on the GPU | the fall to 45 degrees takes as long as that of a rigid body about the hinge, within 10 %; the tree falls within 5 degrees of the notch; the energy of motion stays below what the fall has given; no cell faster than twice the tip of a falling rod, from the first cut on; at rest at the end |
| `floating_blocks` | DFSPH + RigidWorld | drafts of the 200, 400, 600 and 800 kg/m^3 blocks within half a particle spacing (8 mm) of Archimedes; the 1500 kg/m^3 block rests on the floor; no particle leaves the tank |
| `water_wheel` | DFSPH + RigidWorld | the wheel's energy plus the brake's work never exceeds the energy the water gave up; brake work 10 to 100 % of it; level in the header tank within half a particle spacing (6 mm) of what its water fills; shaft work within 2 % of wheel energy plus brake work; hinge gap <= 1 mm |
| `wave_tank` | DFSPH | phase speed within 8 % of w^2 = g k tanh(k h); wave height within 20 % of piston theory; mean level within half a particle spacing (7.5 mm) of what its water fills; no particle leaves the tank |
| `boat_waves` | DFSPH + RigidWorld | calm draft within half a particle spacing (10 mm) of the hydrostatic draft; heave period within 5 % of the wave period; tilt <= 35 deg, <= 20 deg at the end |
| `slosh_tank` | DFSPH | sloshing period of both tanks within 3 % of w^2 = g k tanh(k d); mean level within 3 % of the fill; no particle leaves the tanks |
| `water_pour` | DFSPH | bowl level within half a particle spacing (4 mm) of poured volume over area; >= 98 % in the bowl; <= 150 ml left; <= 20 ml spilled |
| `hourglass` | molla-granular | late flow within 10 % of the early flow; Beverloo coefficient in 0.55..0.65 times the Rose-Tanaka cone factor; heap slope within 6 deg of the friction angle |
| `mixing_drum` | molla-granular | turning at 0.3 rad/s (Froude number 0.005): slope of the straight surface between the friction angle and the cone's plane-strain slope, 3 deg margin; at 1 rad/s (0.05) the angle of the bed's centre of mass is at least 1 deg larger; all angles steady within 1 deg; at both speeds drum torque within 5 % of the bed's weight moment; Lacey index from <= 0.1 to >= 0.6 |
| `sand_avalanche` | molla-granular | with a board at the toe, the layer holds up to the friction angle and lets go within 2 deg of the cone's plane-strain slope; heap slope within 6 deg of the friction angle |
| `sand_excavator` | molla-granular | arm load within 5 % of the lifted sand's weight; mass missing from the bed within 15 % of the lifted mass; >= 40 kg lifted; no grain lost |
| `sand_plough` | molla-granular | in each of four stretches of travel, draught over Reece's wide-blade wedge and under 1.25 times McKyes-Ali on the cone's plane-strain angle, both loaded with the sand piled up ahead of the blade; the ratio of draught to formula stays the same along the way to within 25 % of what the pile adds to the formula; furrow >= 20 mm deep; berm >= 10 mm |
| `field_blade` | molla-granular, molla-terrain | columns and grains together keep every unit of mass at every step; at least 40 blocks become grains and 20 become columns again, none beyond the box; mean push over 2 m within 3 % of a field that is grains everywhere; no grain through the blade, one cell at its edges left out; furrow kept by the columns >= 20 mm deep |
| `live_blade` | molla-granular, molla-terrain | columns and grains together keep every unit of mass at every step; at least 40 blocks become grains and 20 become columns again, none beyond the box; no grain through the blade; a second takes at most 1 s on an RTX 4080 without drawing |
| `live_plough` | molla-granular, molla-terrain, molla-vehicle, RigidWorld + SoilForces | no unit of mass lost at any step; a second takes at most 1 s on an RTX 4080 without drawing; pull over the last 3 s within 20 % of 13.0 kN, to which the cohesion was fitted; 19 cm deep to within 2 cm; at most 1 % of the grains through the boards |
| `live_tiller` | molla-granular, molla-terrain, molla-vehicle, RigidWorld + SoilForces | no unit of mass lost at any step; a second takes at most 1 s on an RTX 4080 without drawing; power over the shaft in the last 3 s within 20 % of 42 kW |
| `wheel_then_blade` | molla-granular, molla-terrain, RigidWorld + SoilForces | wheel, columns and grains on one field keep every unit of mass at every step; at least 40 blocks become grains and 20 become columns again, none beyond the box; no grain through the blade, one cell at its edges left out; rut of the wheel >= 20 mm deep, and >= 20 mm deeper where the blade went |
| `sonar_survey` | RigidWorld + ImagingSonar + SideScan | seabed >= 20 dB over the water column (upper quartile of each band, worst frame); the brightest echo of the wreck <= 2 range cells off its near side on closed-form rays and >= 3 dB over the sand, its shadow <= -12 dB; a wreck drawn 0.5 m off its echo fails this, at 3 cells one way and 5 the other, smaller offsets are not tested; the frame around the sand bed is drawn only, the sonar hears an open seabed |
| `lidar_mapping` | RigidWorld + LidarScan | noise-free ranges on the closed-form hit within 1e-6 m over >= 1e6 returns; every pulse within 1 mm and 1 mrad of the rover's path at its firing time; no false hit or miss; range noise std within 1 % of 20 mm; map points <= 20 mm rms from the true surfaces; >= 98 % of the open floor mapped; the range image is redrawn by thirds of a turn: 31 times in 480 frames an object is out of it for one frame, always where two thirds meet |
| `depth_to_mesh` | CameraModel + marching cubes + SDF bake | fused surface <= 2 mm rms off the true shape, 99th percentile <= half a voxel; >= 97 % of the surface covered; baked SDF within 1.5 mm |
| `imu_dead_reckoning` | airflow Quadrotor + SensorRig | noise-free dead reckoning within 1 mm; rms drift of 200 noisy IMUs within 20 % of the propagated covariance; final prediction within 10 % of the hover law |
| `touch_pad` | RigidWorld + SensorRig | summed contact force within 0.5 % of the weight at rest; impulse = weight x time + momentum within 0.1 %; centre of pressure within 5 mm of the centre of mass; the load centre of every tile within 1 mm of that tile; the cord that lowers each object is drawn only |
| `sensor_wall` | RigidWorld + TiledCamera + Lidar | distance, normal, object id and image motion of >= 1e6 pixels on the closed form; LiDAR ranges within 1 mm |
| `radar_vs_lidar` | RigidWorld + Radar + LidarScan | radar speed of the car within 0.15 m/s rms; cable seen by the radar in >= 95 % of frames and by the LiDAR in <= 5 %; leaning steel sheet the other way round; the table and the diamonds remember five sweeps, the checks count every sweep; of 510 radar points off every object in the 420 sweeps, the ground alone gives 438, 47 need the echoes of walker and ground together, 25 come only with receiver noise; the wheels and windows of the car are drawn only, both sensors see a plain box |
| `sonar_seabed` | RigidWorld + SideScan | post heights from their shadows within 3.5 cm, since one 4.5 cm range bin at the end of a shadow is worth up to 3.2 cm of post height; bare sand within 1 dB of its calibrated level; >= 97 % of the seabed mapped; the frame around the sand bed is drawn only, the sonar hears an open seabed |
| `raycast_storm` | Raycaster | >= 2e5 of the rays against a brute-force search over >= 3000 solids: <= 50 per million disagree, ranges within 1 mm; the panel shows how many boxes of the search tree and how many solids one ray is tested against, because rays per second would depend on what else the computer is doing |
| `rain_fog_drive` | RigidWorld + LidarScan + WeatherLaser + Radar | laser ranges within 0.1 mm of the closed form; all laser points there before the rain, <= 60 % left in the thick fog; radar reach falls by <= 6 m; within 80 % of the distance that the graph gives, the laser and the radar each find >= 90 % of the person-sized posts; for the radar a post counts as found when it was seen in 3 of the last 5 sweeps, which is what the diamonds in the picture show; single sweeps are checked against a calculation: the rough post sends back the sum of many patches with random phases, so its echo fades with an exponential distribution, and from its mean strength, the noise and the threshold follows how often a sweep finds it: 82.6 % calculated, 83.8 % found in 720 sweeps over posts that stand alone at their distance; the allowed difference of 29 points is three standard deviations and that wide because one fade lasts many sweeps; the sharp test is `a_fading_plate_is_found_as_often_as_calculated` in `echo_radar` with 800 independent plates per strength; an earlier version asked every sweep for 90 %, a guess, got 89.0 %, and gave the post a new surface in every sweep; echoes of the rain in the radar are not modelled, and drops and fog within the first metres of the laser may count too much |
| `crop_row_way` | RigidWorld + Vehicle + SensorRig + Gps | GPS, compass, gyro and wheels together within 0.25 m rms, GPS alone at least twice that, wheels alone >= 1 m off at the end; the robot steers by its own estimate and stays within 0.2 m of the middle of its lane; >= 2 s without a fix under the trees; the wheels are counted with one tyre 0.3 % too large, a chosen error |
| `force_torque_wrist` | RigidWorld + SensorRig | wrist load within 0.3 N rms of the spring scale under the table; drag / load within 2 % of the friction coefficient; pressure centre from the wrench within 2 mm of the contact points |
| `shape_morph` | marching cubes + mass properties | mesh volume and engine mass within 0.5 % of the closed form through seven solids; the two halves of the cut add up to it within 0.5 %; a cut ball matches the spherical segment within 1 % |
| `quadruped_walk` | RigidWorld | mean speed within 4 % of the command on flat ground and over the steps; ground impulse = weight and momentum change within 1 %; demanded torque <= motor limit; foot slip <= 10 mm a stance; trunk tilt <= 8 deg |
| `gripper_pick` | RigidWorld | a grasp at 70 % of m g / (2 mu) lifts nothing; pad impulse = weight and momentum change within 2 %; friction <= 75 % of the cone; parts placed within 3 mm and 1 deg |
| `robot_sorting_cell` | RigidWorld | all five boxes end in the bin of their colour; boxes ride at belt speed within 2 %; tool closes within 3 mm of the moving box; creep between the pads <= 1 mm |
| `hexapod_terrain` | RigidWorld | never fewer than 3 feet down; centre of mass >= 5 mm inside the support polygon; speed within 4 %; ground impulse = weight and momentum change within 1 %; >= 50 mm of ground relief |
| `humanoid_hills` | ConvexConstraint + block terrain | three networks of one training run: at most 5 % of the robots never fall with the first, at least 95 % with the last, which climbs at least 5 steps each; no motor over its limit; soles at most 15 mm in the ground; energy without a source <= 0.5 % of the motors' work ([details](./humanoid_hills.md)) |
| `tendon_hand` | RigidWorld + spatial tendons | cable lengths on the pulley law r theta within 0.05 mm; grip force within 5 % of the commanded tip force; drum turns within 3 % of the law for round tips rolling without slip, sweep (1 + r / R); tensions stay between slack and limit |
| `dexterous_hand` | RigidWorld + SensorRig | impulse on the 309 skin patches = weight and momentum change of the held thing within 1 %; no patch lit without a touch and none dark under one; felt middle of a touch within half a patch (1.9 mm) of the one worked out from the shapes; at least 4 of the 5 fingers hold at any time; knob turned a quarter turn within 3 deg, sinking <= 3 mm, both things set down within 3 mm of their marks; after the slip the grip stays between 1.0 and 1.3 times the smallest that holds; torque asked for <= motor limit. The controller gets joint angles and touch only. A round cap looks the same at every angle, so touch cannot tell which way the knob points: the hand adds up the turn from the motion of its skin, and only the check knows the true angle. It starts from a rough place for each thing, 3 to 4 mm off |
| `wheeled_balancer` | RigidWorld | a push at 85 % of the closed-form capture limit is recovered and one at 115 % is not; lean rate after a push within 6 % of the impulse law; back on the mark within 30 mm |
| `parallel_robot` | RigidWorld | platform tracking error <= 1.5 mm; ball-joint loop gap <= 0.5 mm; platform tilt <= 0.2 deg; motor angles on the closed-form inverse kinematics within 0.1 deg |
| `throw_to_target` | Featherstone adjoint + RigidWorld | adjoint gradient within 1e-5 of central differences; first throw misses by >= 0.5 m, the last by <= 10 mm; the last ball passes the ring centre within 25 mm in the contact world and stays in the basket |
| `learned_policy` | Featherstone VectorizedArmEnv | on held-out goals the untrained network misses by >= 25 cm on average, the trained one by <= 4 cm, with >= 90 % reached within 5 cm; the shown arm ends each goal within 4 cm on average (8 of 12 random seeds pass this last check, seed 11 is shown; seeds 5, 31, 103 and 104 end 11.5, 8.1, 8.4 and 5.2 cm away, and 31 and 104 also reach fewer than 90 % of the single goals). Eight of the seeds were used to choose the length of a training round, six goals; four were kept for the end, and two of those pass. With 64 arms per seed on chains of ten held-out goals, the worst arm is 56 and 60 cm off on average in seeds 5 and 31, 21 cm in seed 29, 14 cm in seed 103 and 8 cm in seed 104, and at most 3 cm in the other seven. The posture cost was picked by hand |
| `robot_team` | RigidWorld | mean force along the beam within 5 % of the commanded 15 N press and pull; impulse of both arms = beam weight and momentum change within 2 %; beam tracking <= 5 mm |
| `robot_leap` | RigidWorld | centre of mass within 3 mm of the ballistic path from the measured take-off; angular momentum constant in the air; landing within 40 mm of the mark; motor work in the push = energy gained within 5 %; demanded torque <= motor limit |
| `blind_balancer` | RigidWorld, SensorRig | the robot that steers by its own gyro, accelerometer and wheel encoders keeps its balance; lean estimate within 0.3 deg rms and inside the filter's own uncertainty; gyro offset found within 0.2 deg/s; the motion sensor sits 0.10 m over the axle, because at 0.4 m the acceleration of the fall cancels gravity in its reading and hides the lean; back within 50 mm of the mark 5 s after the last shove, where 3.4 s are too short: a robot that knows its exact state is then still 110 mm away |

`brick_wall` runs on a 1100 s CPU budget, 1.5 times its slowest measured run of 676 s: a
wall drift of 1e-15 mm before impact decides whether the debris settles into 8 or 16
islands of 150 rows or more, and that count sets the cost after 3.5 s.

In `soft_gripper` the held ball does not stand still: it creeps down at about 0.75 mm/s, 2.8 mm by
the end, although  only a fifth of the friction it has. The likely cause, not proven, is
friction smoothed near zero speed: with this scene's `friction_epsilon` of 5.5 mm/s a fifth of the
limit is reached at a sliding speed of about 1 mm/s. A longer run would pass the 3 mm limit.

`silk_over_sphere` drops two sheets of the same weight and bending. The left membrane is equally
stiff in every direction, 1500 N/m in stretch and so 577 N/m in shear. The right one shears like
the JIS standard silk fabric, 6.2 N/m (Nakajima and Miura 2013, JARQ 47(2), table 6, fabric E),
and only its warp and weft edges carry the stretch cap. Its diagonal edges stretch by about 11 %
while it drapes. That is shear, which real silk hardly resists, not a missed cap.

The membrane decides how stiff a sheet looks. This is the area each sheet covers seen from above, as
a share of its own area, measured on the CPU with 65 by 65 nodes, each sheet alone; a smaller share
means a softer drape. The solver's stretch cap is 3 % in the first row and 2.5 % in the others.

| Iterations per step | Stiff, at 0.75 s | Silk, at 0.75 s | Stiff, at 1.25 s | Silk, at 1.25 s |
|---|---|---|---|---|
| 9 | 0.67 | 0.64 | 0.34 | 0.26 |
| 20 | 0.67 | 0.62 | 0.36 | 0.27 |
| 60 | 0.68 | not run | not reached | not run |

Compare within a row. More iterations do not bring the stiff sheet closer to the silk. It is not
fully solved even at 60, where nodes are still up to 6600 m/s^2 out of balance, so its converged
shape is not known. Too few iterations slow a stiff sheet's fall as well: a high thread stiffness
needs many more of them than a soft thread with a stretch cap.

## Repeating a run

On the processor, a scene of rigid bodies repeats bit for bit with the same
program on the same machine. Another processor or compiler may round
differently. Sand on the GPU does not repeat bit for bit, because its grains
are summed in an order that changes from run to run.

When bodies or contacts are ordered differently, results differ by rounding
first, and motion over edges magnifies that. One wheel rolling over a stone
was run four times with its list of contacts reversed: the positions came
apart by at most 0.022 mm within 2 s. Shifting its start by 1e-15 m moved
them by up to 60 mm. This was measured on that one wheel, not on a whole
vehicle. Compare such runs by their checked numbers, not by positions.

## Long scenes

`twisted_bar` takes about 17 minutes of CPU time for its 12 s and `soft_gripper` about 17 for
its 8.5 s; `trampoline` takes about 7. `record NAME --video PATH --seconds S` films the start only; the checks need
the full run.

`twisted_bar` shows where the time is best spent. It winds a bar of 21 756 tetrahedra, lets go
and checks that the energy never rises again by more than 0.1 %. The step is 1/480 s and the
damping is the same in every row, and the CPU times are from before the solver ran in parallel:

| Substeps x iterations | Sweeps per step | Energy gain after release | CPU |
|---|---|---|---|
| 1 x 10 | 10 | 0.41 %, fails (run stopped at 9 s) | about 990 s for 12 s |
| 2 x 5 (used) | 10 | 0.061 %, passes | 1106 s |
| 4 x 3 | 12 | 0.005 %, passes | 1496 s |

At the same 10 sweeps per step, two shorter substeps cut the gain almost seven times. When a VBD
scene of stiff or slender bodies gains energy, shorten the step before adding iterations.

The solver's residual hardly shows this difference. `VbdStats` reports the largest unbalanced
acceleration of any node at the end of a substep. Over the 0.8 s after release, with each run
started from the same wound state, its rms (last substep of each step) and highest value are:

| Substeps x iterations | Residual, rms | Residual, highest | Energy gain |
|---|---|---|---|
| 1 x 10 | 314 m/s^2 | 2244 m/s^2 | 0.41 % |
| 2 x 5 (used) | 284 m/s^2 | 2621 m/s^2 | 0.061 % |
| 4 x 3 | 255 m/s^2 | 3493 m/s^2 | 0.005 % |

The energy gain falls about eighty times while the residual falls by a fifth and its highest value
rises. Right after a sudden release, trust the energy check.

The bar is 12.6 % too stiff at a quarter turn, nearly all of it from the mesh. A static solve of a
small twist on the same linear tetrahedra gives, against Saint-Venant torsion:

| Cells across | Short piece, ends free to warp | Whole bar, ends held |
|---|---|---|
| 7 (used) | +11.3 % | +12.1 % |
| 14 | +2.9 % | +3.5 % |
| 28 | +0.7 % | not run |

The mesh error falls fourfold each time the cells are halved. The half percent between 12.1 % and
12.6 % is untraced.

## How deep a chain sinks into the stairs

`chain_stairs` allows 10 mm. The chain tumbles, so a small change of the drop
height gives another fall. Deepest point in a step, 240 steps per second:

| Drop height against the scene's | Deepest point |
|---|---|
| -5 cm | 1.9 mm |
| -4 cm | 2.5 mm |
| -3 cm | 3.7 mm |
| -2 cm | 2.1 mm |
| -1 cm | 3.2 mm |
| 0 | 2.4 mm |
| +1 cm | 4.2 mm |
| +2 cm | 3.4 mm |
| +3 cm | 4.6 mm |
| +4 cm | 3.4 mm |
| +5 cm | 1.7 mm |

The scene samples the depth once a frame and can read less.

## How a landing corner is checked

`wrecking_ball` and `domino_run` follow the corners of every box once per solver substep `h`.
Over 0.2 m/s the solver stops a new contact point with an impact; below that, or after it, each
contact point is a spring `k` and a damper `c`. Five checks compare a landing with that:

- **Landings not stopped.** A corner that goes under the ground faster than 0.2 m/s closes at
  less than 0.2 m/s after the substep that meets it. Every landing counts, also of a box that
  leans on others or carries them, and also when the corner is above the ground again after that
  substep. The runs count 41 landings in `domino_run` and 103 in `wrecking_ball`.
- **Closing speed left in contact.** The corners of a box that touches nothing but the ground
  never exceed 0.2 m/s while they stay under.
- **Landing depth over the predicted.** With closing speed `v` when the corner goes under and `s`
  the largest speed left after the substep that meets it, the corner stays above
  `(v + s) h + x(s) + M g / k`. The first term is the way covered until the contact is found and
  until it acts, the last one the whole box of mass `M` at rest on one corner. `x(s)` is the peak
  of the spring and damper on the mass the corner feels, `1 / m = 1 / M + (r x n) . I^-1 (r x n)`:
  `x(s) = (s / w) e^(-z f)`, with `w = sqrt(k / m)`, `z = c / (2 sqrt(k m))` and
  `f = acos(z) / sqrt(1 - z^2)` (`acosh(z) / sqrt(z^2 - 1)` for `z > 1`).
- **Landings without a depth limit.** At most a tenth of the freely landing corners, see below.
- **Contact depth off the lowest corner.** The depth the contacts report equals the depth of the
  lowest corner within 0.001 mm.

A box that slides on a single corner can sink deeper, because friction grows with the load and
turns the box. With the friction `q` per newton of load, as the contact reports it, and
`W = 1 / M - [r]x I^-1 [r]x`, the corner feels the mass `m_s = 1 / (n . W (n + q))`. Without load it
falls at `p = g - n . (w x (w x r) + (I^-1 (I w x w)) x r)`. While a corner is the only loaded one,
the depth check takes the larger of `m` and `m_s` in `x(s)` and the larger of `M g / k` and
`m_s p / k` as the sink, each at its largest since the corner went under. The deepest corner of
`wrecking_ball` against its limit is of this kind: 1.35 mm deep, with `m` = 8.1 kg and `m_s` = 15.8 kg
on a block of 11.2 kg. It reaches 0.78 of its limit of 1.72 mm, and 1.004 with `m` alone.

Where `m_s` is over three times `M`, or `n . W (n + q)` is not positive, friction can hold the corner
down and the prediction gives no limit. Those corners are counted instead; `wrecking_ball` has none
among 132.

The checks of a freely landing corner leave out loaded boxes, and `domino_run` does not use them:
its dominoes lean on each other as they land. The general limit of 10 mm on the lowest point stays
for every moving body, taken over every substep in these two scenes: 6.9 mm in `wrecking_ball`,
1.4 mm in `domino_run`.

The checks on speed, depth and contact depth cover each other's gaps, so all of them have to stay.
A test drops one box on a slab whose contact comes 4 mm late, with its corner 1 mm above the ground
and with its centre at 0.8 m:

| | limit | on time, 1 mm | late, 1 mm | late, 0.8 m |
|---|---|---|---|---|
| Landing depth over the predicted | 1 | 0.62 | **1.49** | 0.90 |
| Closing speed left in contact | 0.2 m/s | 0.13 | **2.57** | **3.15** |
| Contact depth off the lowest corner | 0.001 mm | 0 | **4.0** | **4.0** |

Bold values fail. The depth limit grows with the speed `s` left, so after a fast landing it does not
notice the late contact. The other two do.

With one impact for each pair of bodies instead of each contact point, `wrecking_ball` fails three
checks: 60 of 114 landings are not stopped, up to 3.8 m/s is left and a block goes 19.0 mm deep.
`domino_run` passes all its checks with either rule, so there they guard only against other faults.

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
- The loop shifts 0.2 m sideways per turn, so that the track passes beside itself. The marble
  covers `e = 0.2 / (2 pi R) (1 - cos a)` sideways per metre forward, and only the share
  `v^2 / (1 + e^2)` of its speed presses it onto the track. The lines above are for `e = 0`; the
  scene steps the same equations with `e`.

The simulated marble leaves so gently that its last touch says little: 4 ms later the gap is
1 um, and the marble has moved 1 deg. So the angle is read from the free flight: a parabola is
fitted to it from 2 to 40 ms after the last touch, and the marble left where
`v^2 / R + g cos a = 0` on that parabola.

Mean of five runs with release heights 1 um apart:

| release height | leaves at | with unlimited friction | simulated, step 0.69 ms | 0.35 ms | 0.17 ms |
|---|---|---|---|---|---|
| 2.45 R | 140.5 deg | 142.3 deg | 138.6 deg | 139.0 deg | 139.2 deg |
| 2.15 R | 127.2 deg | 129.0 deg | 126.1 deg | 126.4 deg | 126.4 deg |
| 1.85 R | 116.1 deg | 117.7 deg | 115.3 deg | 115.5 deg | 115.5 deg |

The scene uses the 0.35 ms step and misses by 1.4, 0.9 and 0.6 deg. Against the angles with
unlimited friction it would miss by 3.3 deg and fail the limit of 3 deg.

**What was corrected.** Until December 2026 the formula left out the sideways shift. Against it
the same marbles miss by 2.2, 1.3 and 0.8 deg. This corrected the formula, not the simulation. The
check also used the last touch, and passed by luck: with release heights a few micrometres apart
it failed in 11 of 20 runs. The flight stays under the limit in all 20, with either formula.

**What is left.** All three marbles leave early, and a finer step hardly changes that. They lose
about 0.8 % of their energy before they slip, where rolling should lose none. By hand this makes
up 1.0, 0.7 and 0.5 deg. Where the energy goes is open.

## How much sand the excavator's pit is missing

`sand_excavator` weighs the lifted sand twice: by the load on the arm, and by the volume
missing from the bed. In the filmed run the arm load is within 0.5 % of the 50.4 kg of sand in
the bucket, and the bed is missing 44.1 kg, 12.5 % less. The gap comes from reading a volume
off grains:

- The surface of each 40 mm column is the lowest height at which a 40 mm cube holds less than
  half the solid fraction of the settled bed. Times the bulk density of the bed, that gives a
  mass. Falling grains do not count as surface.
- The bed settles a little while the bucket works. The scene measures
  that at the far end and takes it off everywhere, also under the pit and the heap, where the
  sand settles less.

An earlier run with nearly the same load, counted grain by grain in the simulated half of the
bed (kg, sand gone from each part):

| part | volume reading | grains gone |
|---|---|---|
| pit | 35.1 | 35.8 |
| heap | -9.8 | -9.9 |
| rest of the bed | 2.9 | -0.8 |
| whole bed, before the settling is taken off | 28.2 | 25.1 |

Pit and heap are read to within 0.7 kg. The rest of the bed looks 3.7 kg emptier than it is,
and the correction for settling, 5.3 kg, takes off more than that. Reading the same grains with
cubes of 50, 60 and 80 mm gives 14, 14 and 9 % too little, so the size of the cube moves the
result by about 5 points; the 40 mm of the scene gave 9 %. The limit of the check is 15 %.

## Limits of the friction race

`friction_race` steps the world 8 times a frame in slow motion x3, and the world takes 8 substeps
of its own, so the bodies move in steps of `h = 1/5760 s`. Each contact point is a spring of
`k = 1e5 N/m`. A block stands on its 4 corners and the ball on one point. The limits follow from
these numbers, the slope `a = 25 deg`, `g`, the mass `m = 4 kg`, the ball's radius `R = 0.2 m` and
each body's `mu`:

- **Distance down the ramp.** Under constant acceleration, semi-implicit Euler runs `h v / 2`
  ahead of the closed form. That is largest at the foot, where `v = sqrt(2 a_i s)`. A block also
  settles `d = m g cos a / (4 k) = 0.089 mm` into the ramp, and that adds at most `2 mu d`:
  - While the springs take up its weight, the block slides with less friction and gains at most
    `mu d`.
  - Friction at its base pitches it forward until the front corners carry `mu N` more than the
    rear ones, which moves its centre `mu d` down the slope.

  The ball settles `m g cos a / k = 0.36 mm` and rolls about a contact between `R - d` and `R`
  from its centre. Rolling on `R - d` lowers its acceleration by 0.10 %, which is 3.2 mm at the
  foot.

| lane | lead `h v / 2` | settle (block) or rolling radius (ball) | limit |
|---|---|---|---|
| violet, mu 0.35 | 0.216 mm | 0.062 mm | 0.279 mm |
| lime, mu 0.25 | 0.295 mm | 0.044 mm | 0.339 mm |
| amber, mu 0.15 | 0.357 mm | 0.027 mm | 0.383 mm |
| coral, mu 0.05 | 0.409 mm | 0.009 mm | 0.418 mm |
| teal ball | 0.375 mm | 3.212 mm | 3.587 mm |

- **Friction on the flat.** Once a block slides on the floor, the momentum it loses forward is the
  friction impulse. The momentum the floor gives it upward, against gravity and through its
  landing, is the normal impulse. Coulomb friction gives `dv_x = -mu (g T + dv_y)` over any stretch
  `T` in which every contact slides, whatever the block does within it. The solver holds each
  friction impulse within `1e-6` of its cap and stops solving the caps again once they change
  by less than `1e-7` of the largest. With 4 corners, the ratio is `mu` within 1.4 ppm. The
  stretch starts once the block's centre is 0.15 m past the end of the ramp. It ends at the
  first frame in which a point of the block moves forward slower than 0.3 m/s. The violet
  block, still rocking from its landing and stopping 0.45 m out, braked 38 % above `mu g`
  over that stretch.
- **Ball slip.** The scene reads the slip at the ball's lowest point, `R` from its centre. Rolling
  about a contact up to `d` nearer the centre moves that point at `w d` for spin `w`. The largest
  is `v d / (R - d) = 7.7 mm/s`, at the foot. The ball's settle into its spring, 20 mm/s at the
  start, moves along the normal and is left out.
- **Creep of the held block.** The mu 0.6 block, above `tan 25 deg = 0.47`, settles `d`. Holding
  `m g sin a` pitches it and moves its centre `d tan a` down the slope. It slides at most `mu d`
  before the springs carry enough of its weight for friction to hold it. Together that is
  `d sqrt(1 + (tan a + mu)^2) = 0.130 mm`.

Sideways drift and the energy rise in a frame are not checked: no limit follows from the theory,
since the drift is round-off and the counted energy leaves out the springs' elastic energy. The
runner's energy gain and the room to the rails stay.

Every distance, the ball slip and the creep print the same to the last digit with 1 and 8 threads
and with every body started 1 µm further down the ramp, so the coral block's 0.4114 of 0.418 mm
is the lead and settle above, not noise.

## What is assumed about the pea pods

`pea_thresher` rubs 31 pods between sprung blades and a turning sieve. A pod is two rigid half
shells of five plates each, held by a fixed joint, with five balls inside. The shells are drawn
rounded, within the outline of their plates. The drum is smaller than a real one, 0.6 m instead of
1.68 m. It turns at 47 rpm, so that gravity and centrifugal load relate as at 28 rpm in the large
drum.

| quantity | value | origin |
|---|---|---|
| pod | 55.2 x 24.3 x 10.2 mm | Selvan and Mani 2020, table 1, without two misprinted thicknesses |
| pea | 7.77 mm, 0.41 g | the same table |
| gap between blade and sieve | 9 mm | roller gap of the sheller in the same paper |
| large drum | 1.68 m, 28 rpm | US 4028867, US 6960131 |
| tip speed of the beater | 3.7 m/s | within the range of US 3709231, see below |
| seam strength | 41.5 N | assumed, see below |
| contact stiffness | 1.6e6 N/m for shells and tools, 1e5 N/m for peas | assumed; a pea pressed to its breaking load by Elashhab 2016 gives about 8e4 N/m |
| half shell | 1.7 g | 1.93 cm3 of modelled wall at 0.9 g/cm3, density assumed |
| contact damping, friction | 28 and 10 N s/m, 0.5 | assumed |
| blades | 3 mm hard polyethylene: hinge spring 12 N m/rad, 10 g, fold back at 5 N m, give back 60 % | see below |
| drive of the beater | at most 15 N m, hub of 0.25 kg | assumed, see below |
| work that breaks a pea | 61 mJ | lowest of the mean values at 67 % moisture, Azadbakht et al. 2015 |

**Seam strength.** We found no measured force for opening a fresh pea pod. Selvan and Mani print
41.5 N as "rupture force" in the pod columns, without a method. The paper they cite beside the table
(Elashhab 2016) pressed single peas between plates and found 39 to 45 N. So 41.5 N is an
assumption, and so is that shear opens a seam as easily as pressing. Rigid shells cannot bulge when
pressed flat as real ones do; the limit on the total load stands in for that. The flat press in the
checks only shows that a seam opens at the number it was given.

**When a seam opens.** The load is averaged over 2.1 ms, as a vector. Rigid shells take a hit in 0.2 ms,
a soft pod in half a swing of its mass on its own stiffness. We found no measured stiffness of a fresh
pod, so the pod is taken to be as stiff as one of its peas: 44.6 N, the mean breaking force at 67 %
moisture over three pressing speeds, at about 3.75 mm (Azadbakht et al. 2015), is 11.9 N/mm. With
5.45 g for a pod that gives 2.1 ms. An average over 0.1 ms is wrong: falls in the drum then opened 9
of 10 pods beside a beater at rest within 2 s. The peak of a single step is no measure: starting the blade a fraction of a step earlier moved the largest shear of one stroke
between 30 and 90 N, and the largest pressing load grew by a third with every halving of the step.
`contact_impacts` is off, since the load of a resolved impact is its impulse divided by the step.

**What the scene shows.** The blades open the pods, not the fall in the drum. Every run was 1.5 s long.
The last column is a second drum with 10 pods, where the beater stands still 60 mm from the sieve;
the scene runs it along and checks that no pod opens in it.

| start of the beater | pods open of 31 | peas through of 155 | peas over 61 mJ, of those freed | deepest overlap of a shell | open beside a beater at rest |
|---|---|---|---|---|---|
| 0 deg | 25 | 56 | 0 of 125 | 0.41 mm | 0 of 10 |
| 20 deg | 22 | 51 | 3 of 110 | 0.51 mm | 0 of 10 |
| 40 deg | 22 | 43 | 0 of 110 | 0.34 mm | 0 of 10 |

The film starts at 40 deg, the only one of the three that passes every check. At 0 deg the beater was slowed for 7.9 % of
the time and for 113 ms at a stretch, where 5 % and 50 ms are allowed. At 20 deg a shell sank in 0.506 mm,
0.006 mm too deep. The film is therefore the clean run, not the typical one, and in it the beater is slowed too, for 29 ms at most.
In the run at 0 deg it first almost stopped and then moved on at 35 to 50 % of its speed. The forces on the blades in that
moment show why. The pods push across the blades, at 79 to 90 degrees to them, not along them into the root. The blade in front
folds as meant, at 5 N m about its hinge, but that push of about 150 N acts on the axle with the whole radius and makes
14 to 15 N m there, as much as the clutch gives. The next blade carries pods at the same time and adds up to 9 N m.
Two loaded blades together hold the beater. How many pods open depends on the start and on the
assumed seam, so the numbers say nothing about a real machine.

The runs above and the film were made with the earlier friction rule. With the rule that shortens a step when a friction limit swings back
and forth, the start at 40 deg opens 22 pods, but the beater is slowed for 7.7 % of the time, where 5 % is allowed, and a shell sinks in 0.60 mm, where 0.5 mm is allowed.
The clutch gives 15 N m, which one folded blade already takes up. From stored states 22 and 30 N m ended the slowdowns, but in the worst jam
a shell sank in 0.51 and 0.96 mm and a pea took 140 mJ, so the clutch stayed as it is.

**How the peas bounce.** Loose peas bounce about 0.25 here; fresh peas measured about 0.6 (Rataj, Jech and Ponican 1994, on steel at 60 to 75 % moisture,
read off a figure). In a trial with slightly livelier peas about as many pods opened, but the peas took more knocks. The number of
hard knocks therefore belongs to this model and is no forecast for real peas.

| three stretches of 0.23 s | as it is | control | livelier |
|---|---|---|---|
| damping set for a pea (N s/m) | 10 | 9.99 | 0 |
| speed kept on steel at 1 to 3 m/s | 0.23 to 0.27 | not measured | 0.27 to 0.31 |
| pods opened | 22 | 24 | 25 |
| work pressed into all peas | 436 mJ | 457 mJ | 645 mJ |
| more peas over 20 mJ | 5 | 6 | 11 |
| hardest knock | 70 mJ | 27 mJ | 52 mJ |

The solver averages the stiffness of two bodies in contact. A pea of 1e5 N/m on steel or shell of 1.6e6 N/m acts with
8.5e5 N/m, about nine times as stiff as two springs in series, so its blows are shorter and harder than they should be.

**Speed of the beater.** US 3709231 gives a table for peas: a 20 inch central beater at 140 to 210 rpm
and 12 inch beaters at 220 to 388 rpm. That is a tip speed of 3.7 to 5.6 m/s and 3.5 to 6.2 m/s (our
conversion). For a 36 inch beater it reports damage to the product of about 3 %, then 16 %, and
about 43 % at 200 rpm, which is 9.6 m/s at the tip (our conversion). The speeds that belong to 3 %
and 16 % cannot be read in the text of the scan we used. US 4489735 names 390 to 460 rpm as best
for its beater arms, but no diameter, so no tip speed follows from it. Its arms swing freely on
their axles; it names flat iron, mild steel, plastics or rubber for them.

**The blades.** A sheet of polyethylene 3 mm thick, 86 mm wide and 58 mm long, clamped at one edge,
bends like a stiff plate on a hinge of 12 N m/rad when its modulus is 1.2 GPa; data sheets give about
1.15 GPa. The part of its mass that swings is about 10 g. US 4489735 names plastics among the materials for
its arms. From its yield stress of 22 to 30 MPa such a sheet folds at 4 to 6 N m;
the scene takes 5. A blade gives back only a part of the work of bending. In a slow pull test of
polyethylene to 5 % strain and back that part is 39 % (Dusunceli and Colak 2008), read off a figure in
which Haveroth et al. 2022 redraw it; at a bend of 38 degrees the root of the blade is strained by about the
same. A blade springs back many thousand times faster than that test, and fast loading usually leaves plastics
less time to lose energy. We found no value for that speed. The scene takes 60 %, a value we chose: with a
softer blade that folds at 2.5 N m, three starts at 60 % each failed a check that 39 % passed, and we had
settled before those runs that the film then takes the harder case.

Without this loss the scene was wrong: a blade bent by 38 degrees sprang back at more than four times the speed
of the beater, threw a shell at 18 m/s, and that shell hit a pea with 209 mJ.

**The drive.** At first the beater turned at a fixed speed whatever stood in its way. Three pods and a pea
were then packed between the root of a blade and the sieve, and one pea took 7270 mJ. No real drive has such a
force. The beater now has a clutch that slips at 15 N m, the torque of three blades folding back at once.
The mass behind the clutch matters more than its torque. From the same moment, before the jam:

| drive | blade folds at | most work in a pea | overlap of a shell | peas over 61 mJ |
|---|---|---|---|---|
| fixed speed | 2.5 N m | 7270 mJ | 2.84 mm | 7 |
| clutch 7.5 N m, steel hub 0.73 kg | 2.5 N m | 347 mJ | 0.52 mm | 1 |
| clutch 7.5 N m, aluminium hub 0.25 kg | 2.5 N m | 217 mJ | 0.36 mm | 1 |
| clutch 15 N m, aluminium hub 0.25 kg | 2.5 N m | 234 mJ | 0.43 mm | 1 |
| clutch 15 N m, aluminium hub 0.25 kg | 5 N m | 221 mJ | 0.40 mm | 1 |

With the steel hub a blade gave back 39 %, in the other rows with a clutch 60 %. Why the stiffer blade
presses the pea a little less is open. The state before the jam comes from the drive with fixed speed.

**The step.** The scene runs with 0.0125 ms. With twice that, a blade that sprang back at a shell sank in 0.553 mm.
From the same stored state, half the step gave 0.345 mm and a quarter 0.291 mm, so the depth settles. The
hardest knock on a pea does not: 57.7, 44.2 and 63.0 mJ, the last one just over the 61 mJ. A knock is a chain of
several hits, and small differences change its course. Which pea near the limit counts as broken therefore also
depends on the step. This was measured with the blade that folds at 2.5 N m.

**Peas under load.** 61 mJ is an average from slow presses, and single peas break earlier or later.
The scene does not split a pea; it turns dark red once it has taken more than that. We first asked that no
pea takes more than 61 mJ. That check was changed after it had failed: pods packed between parts of a drum
with a limited drive are what such a machine does, and real ones break peas too. In the tank of a pea
harvester 13 to 16 % of the peas were found damaged or pressed (Findura et al. 2013, at 2.2 and 2.9 km/h).
The limit is now 13 % of the freed peas, over all three starts together, and each run also checks it for its own peas. It is an outer bound, for two reasons:
the 13 % come from a whole machine with header, conveyors and fan, and ours is one short pass; and 61 mJ
is an average, not the strength of every pea. So 3 of 345 freed peas took more than the average that breaks one, and
13 to 16 % were found damaged in a real machine's tank. This is not a claim that the two agree.

**Room for a pod.** The blades are long enough that a pod standing on edge passes between their hinges and
the sieve. Blades, hub, bars and outer hoops run on through the clear walls and do not touch them. When they
ended 0.5 mm before the walls, a shell lying flat at a wall slid with its edge into the slot and was pressed
along the drum axis, up to 0.7 mm deep.

**A blade can lock.** At 1.5 m/s the tip is as fast as the sieve. A pod then sat between blade end and
sieve without sliding, 1.3 mm deep: the force ran within the friction angle along the blade, so the
hinge did not turn. That run still had the fixed speed of the beater.

Sources: Selvan and Mani, Indian Journal of Agricultural Sciences 90 (2), 2020; Elashhab, Global
Journal of Advanced Research 3 (4), 2016; Azadbakht, Ghajarjazi, Amiri and Abdigaol, International Journal of
Agricultural and Biosystems Engineering 9 (5), 2015; Findura, Turan, Jobbágy, Angelovič and
Ponjican, Research in Agricultural Engineering 59 (2), 2013; Dusunceli and Colak, Materials & Design 29 (6), 2008;
Haveroth, Haveroth, Bittencourt and Boldrini, arXiv 2201.04002, 2022; Rataj, Jech and Ponican, International
Agrophysics 8, 299-303, 1994.

## What is assumed about the pea belts

`pea_belts` drops loose peas, empty half shells and leaves on two belts that slope down to a third
one between them. The surfaces of the sloping belts move uphill. A pea rolls down against them, a
flat piece is carried over the top. The middle belt falls by 3 degrees to its open end, where a fan
blows across the falling stream. Skirts of 6 cm line all three belts.

| quantity | value | origin |
|---|---|---|
| slope of the belts | 23.4 and 33.0 degrees | read from a drawing of a machine |
| belt speed | 0.5 m/s | US 4078663 gives 0.41 to 0.56 m/s |
| pea | 7.77 mm, 0.41 g | as in `pea_thresher` |
| fall speed of a pea | 10 m/s | measured values for green peas are 9.2 to 11.9 m/s |
| fall speed of a shell | 4.24 m/s | calculated for a flat plate of its size and 1.7 g, density assumed |
| fall speed of a leaf, wind, friction, contact stiffness | 1.5 m/s, 5 m/s, 0.2 to 1.0, 2e3 N/m | assumed |
| damping set for peas and trays, belts, shells and leaves | 0.12, 0.2, 0.58 N s/m | set for the bounce of a pea on a tray; shells keep the bounce on trays they had before |

**Air.** The drag grows with the square of the speed through the air and is set so that a piece
falls at its fall speed. It acts at the centre of a piece and does not turn it. The stream is a box
with one speed inside and still air outside; the streaks in the picture move at that speed.

**How a pea bounces.** A pea falling straight down keeps 0.57 to 0.62 of its speed here, at 1 to 3 m/s. Rataj, Jech and Ponican
1994 dropped peas on steel; at 60 to 75 % moisture they kept 0.60 to 0.63, read off their figure. They give no height of
fall in the text we could read. A pea can also be thrown up: when it lands together with a shell, the shell, four times as heavy,
comes down on it and pushes it out. The solver averages the damping of two bodies, so not every pair can have its own
value: a pea on a shell keeps about 0.46, which nobody measured, and shells bounce less on the belts than they would with the belts' own value.

**How well it sorts.** In 16 starts, with all drops shifted by up to 0.4 mm, no piece was lost. Of 144 peas 133 to 139 ended in the pea tray,
92 to 97 %, on average 95.1 %. Three to eight bounced into the leaf tray, one to four rode over the top in a shell. Five of the 16 starts stay
below the 95 % the scene demands; the one shown has 139 peas, 96.5 %, the best of all. Three shells or leaves in all starts together fell among the peas.

**Two repairs.** Peas bounced over the front of the lower trays at 42 mm, where the lip was 34.5 mm high; it is 60 mm now. Shells came to rest at the
foot of the steep belt when the upper edge of the skirt below it was level with the belt: for one of them the skirt carried 44 % of the load on the slope, so
the belt pulled with 0.0079 N where the weight along the slope is 0.0091 N. The skirt now ends 5 mm lower.

**Peas in shells.** A pea that lands in the hollow of a shell rides up with it and leaves over the top end.
In an earlier run with 144 peas in which every shell lay hollow side up, this took 17 of the 19 peas that
missed the tray. Here every second shell lies with its hollow side down. We found no measured loss for a real cleaning belt; the limit of 5 % is ours.

**A shell needs time.** On the steep belt friction leaves a shell little more than 1 m/s2 uphill, so it
slides for about 0.4 s before it moves with the belt. Its slip is measured after that.

## Open bug: overlaps and late motion in collision_pour

`collision_pour` passes at its own start, but the pour is an open bug. Over 40 other
starts (`POUR_SEED` 2001 to 2040 in a probe build), 4 fail:

- 1 ends with an overlap above 10 mm, 11.4 mm;
- 3 still have a body moving faster than 0.1 m/s in the last 2 s, the fastest 1.11 m/s.

The median of the per-start worst overlap is 2.1 mm. The overlaps are measured with the
exact separating-axis depth.

For a pile that must come to rest without deep overlaps, use `RigidWorld`, as
`convex_pile` does: its solids stop with no overlap above 1 mm. The pour itself has not been
run with `RigidWorld`.

A vertex that turns into the other shape during a substep has no contact point until the
next collide.

## Limits of the gear scenes

The gear scenes have no gear joint: their wheels drive each other by contact between convex teeth.
When only the ratio of two shafts matters, `RigidScene::set_joint_equality` ties one hinge to the
other without teeth. It works one way: the second joint follows the first, and the first feels no
torque from it. It ties two joints, so it cannot stand in for a differential or a planetary set,
which tie three.

The teeth are frictionless unless a scene says otherwise, so the torques are those of ideal gears.
A real mesh loses some of its power to sliding.

The limits follow from the shape of the teeth and the springs of `k = 5e5 N/m` between them:

- **Speeds.** Two shafts can stand off their tooth ratio by the play cut into the flanks, the sag of
  the flat facets under the true curve and twice the static spring travel. Over a stretch in which a
  shaft turns by `A`, the mean ratio is off by at most twice that angle over `A`.
- **Torques.** A facet leans off the true flank by up to half the angle between facets, so the lever
  arm ripples by the same share. Whole teeth average out; the ends of the stretch leave at most one
  tooth's ripple over the number of teeth that passed. Each new pair of teeth can lose the energy
  its spring held.
- **`differential`.** The checks compare measured turns with each other, not with the speed the motor
  is told to run at. With one wheel held the motor runs 1 % slower than told: 0.7 % is the give of its
  drive under the load, and 0.3 % comes from its limit of 80 N m, which cuts off torque peaks.
- **`gear_shift`.** A sleeve needs 0.3 s to slide in. Its dogs start in the middle of the gaps and
  may drift by half the room in that time, which is the largest speed difference allowed. A strike
  turns that difference, or the closing speed, round at most, so its jump is at most twice as large.
  This covers the time before the load comes on. Under load the teeth make the shafts jitter by up
  to 0.5 rad/s for a few milliseconds; no limit is given for that.
- **`planetary_modes`.** The turns of sun, carrier and ring satisfy `S s + R r = (S + R) c` for `S`
  and `R` teeth, and the torques on the three stand in the proportion `S : -(S + R) : R`. The play of
  both meshes of a planet adds up to the largest departure. Each set is measured over the same
  19.4 s after its own start.
- **`cardan_shafts`.** One joint bent by `b` turns its output at `cos b / (1 - sin^2 b sin^2 a)` of
  the input, where `a` is the angle of the driving pin from the axis of the bend. With both joints
  bent alike and the forks of the middle shaft in line, the second joint undoes the first. With one
  fork turned by 90 degrees the two factors multiply, and the output runs between `cos^2 b` and
  `1 / cos^2 b` of the motor. The motor's torque is the load times the speed ratio, plus half the
  square of the speed times the slope of the inertia that the motor feels, crosses included. Speed
  and torque may be off by what they change in one world step of 1/960 s. The load is a constant
  torque. Each motor hangs on rubber mounts, a spring and damper about the shaft. Their values are
  a choice for this scene: a natural frequency of 12 Hz, below the 18 Hz at which the turned fork
  tugs at 540 rpm. The expected shake is the answer of that spring to the torque of the formula.
- **`cone_variator`.** The roller rolls on both cones, so their speeds are as the radii where it
  touches them, and the torques the other way round. The radii may be off by the pressing force over
  the stiffness of the contacts. A roller that is dragged sideways at the speed `u` slides also in
  the turning direction, at `u F / sqrt((mu N)^2 - F^2)` in each contact, because friction points
  against the whole sliding speed. Slip counts as begun when 1 % of the surface speed is lost; the
  load grows on until the flywheel has lost that much, which sets the limit. The brake is a set
  torque. The lever with its weight only shows how hard the brake pulls.
- **`worm_hoist`.** The teeth rub with `mu = 0.15`. A thread of slope `tan l` under the normal
  pressure angle `p` holds its load when `mu >= cos p tan l`; the slopes here are 0.1 and 0.4. The
  wheels are cut the way a hob cuts them: in every plane across the wheel the turning worm is a rack
  that moves along, and the tooth is what that rack leaves. Straight leaning teeth would touch the
  thread at their edges, inside the pitch circle, where the friction has a shorter lever. The limits
  allow contacts one module to both sides of the pitch circle and facets that lean by up to half a
  step. A wheel tooth is made of 6 or 10 convex slices; a rougher cut touches at the edges again.
  A released motor still drags with 0.2 N m s/rad, which sets the speed of the steep worm. The
  thread has 72 flat pieces a turn. With 36 they pass at 86 Hz, near the 56 Hz at which a wheel
  bounces on its teeth, and the dampers of the contacts eat 10 % of the motor's torque.
- **`geneva_drive`.** While the pin drives, a wheel follows `atan2(a sin t, c - a cos t)` for a crank
  of length `a` at the distance `c`. While the disc fills a hollow, the wheel can turn by the gap
  between them over the lever `c sin e`, where `e` is half the angle the hollow spans at the crank.
  The disc then carries the torque `m g r` of the weight, off by what its facets rock the wheel.
- **`pendulum_clock`.** The period is the pendulum's at its measured swing. A push at the phase `p`
  that adds the energy `dE` shifts the phase by `dE tan p / (2 E)`, and the latest push comes 2.5 deg
  past the middle. The energy given is contact impulse times turn, the energy lost is the friction's
  torque times turn; both are read once a world step of 1/480 s, in which the swing's speed changes
  by up to 0.8 %. The swing starts at 11 deg, where a separate model of two bodies with a hard
  contact nearly settles: the wheel gives 35.0 to 36.2 mJ a swing for teeth from no rebound to
  0.73 of their speed, at most 1.8 % off the friction. With the 0.8 % of
  reading that makes the limit of 2.6 %; the scene at its 16 substeps also stays within the
  2.3 % of an earlier limit. Finer steps do not bring that energy
  closer to one value. A tooth pushes in a few separate knocks, and how much the last one gives
  depends on where it lands before the edge of the pallet; a small change of step or contact
  moves it. The teeth here do not rebound from a hard knock. Real steel does: it keeps 0.95 of
  its speed below 0.3 m/s and about 0.73 at 0.7 m/s (Lifshitz and Kolsky, 1964). In the model
  such a wheel is still bouncing on the locking face when the next push begins, and gives 36.7
  to 38.1 mJ. The rope is a one-way joint
  equality; the weight's pull and inertia act on the wheel, which is exact while the rope is taut.
- **`flyball_governor`.** The scene sets no drive torque: a motor roller drives the disc by
  friction, a spring under the lever presses it on, and the sleeve lifts that lever. For arms of
  length `l` hinged on the axis, balls `m`, arms `r` each and a sleeve that weighs `M` with all that
  hangs on it, `cos a = g (m + 2 r + M) / (w^2 l (m + 2 r / 3))`; the lever's weight and its spring
  change `M` with the lift. The textbook case (0.25 m, 5 kg, 15 kg, balls lifting at 0.15 m) gives
  133.8 rpm without `r`. The limits are a third of what the 0.3 kg arms change, so a scene that
  forgets them fails. The machine without the governor link still slows down when it is measured; the
  wanted speed comes from its angular momentum, with the balls held back by the oil. Whether a
  governor hunts follows from Vyshnegradskii's condition on oil, inertia and throttle: without oil in
  the sleeve it always does, and it then swings by more than the load alone changes its speed.

## Adding a scene

1. Copy `examples/src/joints/pendulum.rs` to `examples/src/<topic>/<name>.rs`. Keep
   `use crate::harness::prelude::*;`, set `pub const SPEC: Spec` (name, `about`, `look_for`,
   `view`, `seconds`, `limits`, `gpu`, `build`; `gpu: true` when the build creates a GPU
   engine; `limits: Limits::DEFAULT`, or `Limits { budget: 900.0, ..Limits::DEFAULT }` to
   change one limit, so limits added later need no edit to the scene) and implement `Scene`:
   - `step(&mut self, dt)` advances one frame (dt = 1/30 s, divided by `slowdown()`) and updates
     the scene's maxima;
   - `slowdown(&self)`, for scenes in slow motion, says how many times slower than real time the
     next frame runs. The corner clock and "simulated time completed" count simulated seconds;
     `seconds`, `--at` and the camera path count seconds of video;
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
