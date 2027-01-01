# Release 0.1.0

The first tagged release of molla. Everything since the last main version of 24 December 2026.

The large test rounds ran on a version just before the last one: 3,926 tests on the processor passed; on the graphics card 1,391 passed and 47 failed. Of 198 example scenes, 184 pass their own checks. The failures are listed under known faults.

## In short

- Sand and soil on the graphics card, with bodies, wheels and tools that push back.
- Engines from the burning gas to the wheel, electric drives, and fuel cells.
- Wood, ropes and nets that carry load, break and splinter.
- One wind for cars, drones, rockets, trees, leaves and cloth.
- A complete set of sensors: cameras, laser scanners, radar, sonar, touch and motion.
- An examples collection with well over a hundred scenes.

## Sand and soil (`molla-granular`)

- Material point solver on the graphics card, in sparse blocks that only take memory where there is sand.
- Dry sand, gravel, grain, damp sand that holds together, and firm soil that carries wheels.
- Bodies and sand act on each other. Colliders can be simple shapes, distance grids or thin blades.
- Living ground: soil rests as a surface, wakes where something presses on it, and comes to rest again.
- Soil that crumbles where it is cut, and pressed soil that stays firm.
- Dust blown away by a rocket jet.
- Loosened soil that settles again (`loose_density`), off by default.
- If a grain of sand ever becomes invalid, the sand world on the card stops with a clear error instead of silently dropping it.
- Very slow grains far from the origin keep moving (`exact_places`), off by default; about 2 % more time per step on the card.

## Engines and drives

- `molla-combustion`: engines computed from gas to shaft, with pressure waves in the exhaust and sound made from them. Petrol, diesel, hydrogen, rotary.
- `molla-electric`: batteries made of real cells, motors, inverters, and one battery shared between machines.
- `molla-fuelcell`: cell, stack and tank, set to published measurements.
- Vehicles can be driven by any of them, through torque converter, powershift, hydrostatic transmission, or a power take-off shaft that drives a tool.

## Vehicles

- New tyre models (MF 6.1 and brush), evaluated on the graphics card too.
- Driveline with differentials, ABS and Ackermann steering, skid steering, and tracked vehicles.
- Suspensions built from their real points: double wishbone, strut, trailing arm, solid axle, anti-roll bar. Leaf springs.
- Soft ground: soil contact model for wheels and tracks.

## Contacts and joints

- Convex constraint solver, on the processor and on the graphics card.
- Contacts are solved implicitly, and friction holds on slopes.
- Contacts can close a gap within one step, so fast bodies don't pass through.
- Bodies fall asleep under steady loads and wake again.
- Tendons, actuators with delay and limits, sites, keyframes, joint equalities.
- Shapes: cone, ellipsoid, plane, distance field, block terrain. Pressure-field contact.
- Wheels, rolls and capsules on edges on the graphics card.
- Blocks stay put on slopes on the graphics card.
- Processor: a new friction rule settles where the solution went back and forth before. The card still uses the old one.

## Wood, ropes, cloth and soft bodies

- Wood made of strands that bends, crushes, tears by its fracture energy and splinters, together with rigid bodies.
- Ropes and nets that only pull, tied to bodies or the floor.
- Cloth with exact contacts (barrier method) and a stretch limit; bodies can land on it.
- Position-based solver (XPBD): far fewer bodies pressed into each other in random piles.
- Block descent solver: more accurate friction, cables, stretch limits, and a report of how well each step was solved.

## Water

- Pressure solver (DFSPH) on the graphics card, with rigid bodies solved together with the water.
- The grid for the water on the card takes about half the memory (about 49,000 particles: from 440-500 to 250 MiB) at the same speed, as far as measured.

## Wind and air

- `molla-wind`: one wind field with gusts and eddies for vehicles, drones, rockets, leaves, cloth and turbines.
- Measured air loads for vehicles and rotors.
- `molla-gas`, an early version on the processor only: a box of moving air with solids, heat, smoke and sparks. Not checked enough yet to rely on its forces.

## Sensors

- Cameras with lenses, lights, shadows, textures, noise, rolling shutter and motion blur; depth, motion and identity pictures.
- Laser scanners with presets, reflectivity and dropouts; rain and fog for laser and radar.
- Radar and sonar with a shared echo core.
- Touch pads, contact sensors, force and torque at the wrist, motion sensors with drift.
- All of them work over many worlds at once.

## Learning and control

- A differentiable step contract, with adjoints for the articulated and the semi-implicit solver.
- Trajectory optimisation (iLQR) on these gradients.

## Saving and loading

- Running scenes, wood, air and electric drives can be saved and continued.

## Changes that can affect existing programs

- The old tyre model is gone; `molla-vehicle` uses MF 6.1 and brush tyres.
- The old distance sonar is gone; use the new sonar.
- Processor: a joint drive now takes into account a force you apply to the same joint yourself, for example gravity compensation. You see a difference only with a stiff drive and a large time step.
- Card: a contact counts as an impact from 0.2 m/s, as on the processor (before: 0.0001 m/s). Below that, the restitution value no longer counts: only the spring and damping of the contact do, so even a ball with restitution 0 can bounce a little at low speed.
- A saved state only loads in a version of molla with the same layout. Otherwise the program says which layout the file has and which one it reads. Older files are refused.

## Repaired

- Card: a soft joint that closes a loop no longer lets go without a message when its motor reaches the force limit, and changes to its softness, motor or brake take effect while the simulation runs.
- Cameras: the memory limit for several camera groups counted too little per pixel.
- XPBD on the card: a force on a particle was ignored, contacts stopped a body before it touched, and free bodies turned inexactly.
- Loosened soil (`loose_density`): grains no longer keep a wrong memory of how far they spread; soil that lies densely and still carries nothing is down from 31 % to 0.5 %.
- Loosened soil (`loose_density`): a grain almost completely covered by a tool no longer breaks the calculation. Before, such a grain could spoil its neighbours without any message.
- Sand and soil with natural variation: every grain a little stronger, weaker or denser, in soft patches; off unless a material turns it on.
- Impacts on the card: machines on several legs no longer stop the world with "solver fault 134217728" when they land or are pushed.
- Wood lying on wood is solved together with its joints, and the energy of a hit is accounted for.

## Known faults

Measured on one machine (RTX 4080, driver 595.112). "Card" means the graphics card, "processor" the CPU. "The version before" means the state of 31 December 2026.

- **spring_free_membranes_and_solids_follow_cpu_material_trajectories** (barrier_materials_gpu): with the QuarticStretch material a swinging triangle with 1 m edges is up to 3.46 mm from the processor's result on the card (1 mm allowed): the line search cuts good steps short once the energy change disappears in 32-bit rounding. Noticed only in close comparison or as slightly different swinging of soft cloth.
- **public_gpu_principal_caps_match_cpu_with_shrink_and_external_edits** (barrier_strain): a free triangle, one corner kicked at about 20 m/s, ends up to 1.12 m from the processor's result within 80 steps (1 mm allowed); the processor's own result with 12 iterations is 0.33 to 0.93 m from its result with 60. Very fast, stretch-limited cloth can't be trusted in path and spin at the default iterations; stretch limit and momentum hold. The shrinking case is not checked on the card.
- **Loaded contacts hit elsewhere**: Processor: 15.4 mm deep at 300 steps/s, blow of 0.0015 J adds 2.4 J. Card: depth right (0.09 mm), but the same blow still adds 0.0028 J at 300 steps/s; other cases not run.
- **Scene `pea_thresher`**: the beater is slowed 7.7 % of the time (5 % allowed), at the longest for 50.6 ms (50 allowed), and a shell overlaps a blade by up to 0.60 mm (0.5 allowed). The other 16 checks pass; no pea is lost. In a series of five other starts (test `series_of_runs`) 0 to 2 of about 110 peas break, and a shell overlaps by up to 0.60 mm.
- **Silo, Beverloo**: slot_discharge_follows_beverloo; slots_of_thirteen_cells_or_more_follow_beverloo (offset 1.16 to 1.37 cells, limit 1, in every run; which widths fail varies).
- **a_dropped_ball_wakes_enough_ground_and_no_blow_is_lost**, **a_steep_heap_slides_off_in_two_seconds** (expected), **a_steep_heap_ends_as_without_resting** (unstable), CPU: **a_slice_breaks_where_it_can_no_longer_carry_itself** (expected).
- **narrow_resident_gpu** crashes (139) with the llvmpipe software driver, Mesa 26.1.8.
- **runtime_contact_breakage_gpu**: contact_load_breaks_support_and_continues_with_cpu_event_and_state_agreement, sequential_contact_breaks_preserve_global_sample_times_and_frame_means.
- **runtime_mixed_contacts_gpu**: mixed_distance_contact_break_continues_remaining_substeps, runtime_distance_contact_uses_common_impulse_and_publishes_reactions, runtime_locked_cone_and_contact_publish_complete_torque. At least one also misses the processor's own value.
- **vbd_cloth_parity_gpu, edge_drape_follows_the_cpu**: cloth over box edges, middle 12.7 mm from the processor's (limit 5 mm); chaotic drape. 
- **vbd_extended_gpu, hard_mode_no_penetration**: 1.75 mm deep, 1 mm allowed.
- **Cloth touching cloth on the card is not repeatable**: two runs of the same program identical for 11 steps, up to 4 mm apart after 24 steps (0.1 s); pair order is not the only cause; old.
- **Free folded cloth on the card:** its momentum drifts by 3 to 6 % of one half's, and more iterations don't reduce it (3.3 / 5.1 / 5.6 % at 10 / 20 / 40). Nothing crosses, no energy is gained. Old, the same on develop. Test: soft_self_collision_gpu gpu_free_fold_halves_meet.
- **32 driven legs on the card:** the run stops with an error at step 57, because the impacts of four legs don't settle within 512 iterations (residual 0.301). The same legs run through on the processor. It is not silent: the step returns an error. Old: the same. Cause open.
- **Few bodies on the card are slow:** a small rigid scene (4 pairs of boxes) takes about 0.3 s per frame, nearly all of it in the friction solve, and about 2.2 GB of card memory. The card pays off only with many separate groups; use the processor for small scenes.
- **Force on a rod pushed towards a buried body:** towards a buried pipe it depends on the cell size (16 % of the undisturbed force between 5 and 2.5 mm cells); cause open, part of it is the test's own seeding. Over a floor with friction 0 the force rises too late against Stone et al. 2004, whose floor was aluminium. Rough flat surfaces fit.
- **Ball joint with three limited axes, on the card:** hitting its limits fast, it ends 0.006 rad (0.35 degrees) from the processor after 40 steps. The repair exists but makes arms with 4 ball joints 2.7 times slower, so it waits. Test: `one_ball_among_revolutes_matches_cpu`.
- **Soft loop and contact on the same body, on the card:** they are solved one after the other. When a motor in the loop starts to push, the body picks up speed too slowly at first: 4.5 % less than on the processor with 4 substeps, 23 % with one. More substeps help. Test: runtime_loop_articulated_contacts, both card tests red (their expected value is out of date as well; the right one is the processor's).
- **Stiff cloth with the barrier solver on the card:** its distance from the exact solution is about 2 to 4 mm for the test's swinging triangle, and a tighter tolerance does not help reliably (it scatters from 0.3 to 5.5 mm). For errors under a millimetre use the processor and check unconverged_steps. The repair is written, its time is being measured.
- **Wheel, roll or capsule exactly parallel to a box edge, on the processor:** it often gets one contact point instead of two (about half of the tested poses) and is then held at one end only until the other touches, in the case we followed one substep later. It can twitch slightly. The card finds both ends.
- **Sand through a narrow opening:** the flow depends on where the edges lie on the grid. The same slot flowed 5 to 24 % differently after the grid was shifted by half a cell (slots of about 10 to 20 cells). Most openings flow too slowly. Finer cells help. Cause and a rule of thumb are being checked.
- **A round body strikes the edge of a box while resting on the floor** (test `round_bodies_over_a_step_move_as_on_the_processor`)**:** card and processor share the blow slightly differently. For a moment its speed can then differ by up to 0.14 m/s and its height by up to 5 mm (the most for a roll exactly parallel to the edge); at the end the way differs by less than 0.2 %. Cause: at the strike the card lets the floor carry nothing for that substep.
- **Orchard drone:** its rotors take the air at the drone's centre as wind. That air already holds their own downwash, which the rotor model covers too, so it counts twice. Share not measured.
- **Rocket gusts:** 17 % weaker sideways and up and down than the strength that is set (calculated from the filter's formula); along the x axis they are right.
- **Red cloth tests on the card:** the barrier solver's material test (3.46 mm, limit 1 mm; a finer line search repairs it but costs up to 22 % more time) and its strain test (1.118 m, limit 1 mm; the reference itself isn't converged). `gpu_soft_brake_matches_cpu` is red in old and new alike. `silk_over_sphere` misses its 3 % limit.
- **Sand through openings, absolute flow:** a 30 mm slot flowed about 40 % faster with 2 mm cells than with 3 mm; cause not known. Compare flows only on the same grid, don't rely on the absolute rate.
- **Block at rest on a slope, one friction value, card:** creeps at up to about 0.7 mm/s (3.33 mm in 5 s at 17 degrees, friction 0.35); the processor holds it. A finer stop for all held contacts cures it on this slope; its cost isn't measured yet.
- **Water and bodies on the card, `coupling_rounds: 1`:** with a mass stated twice too light, a step can end slightly off its judged twists (seen once in 16 runs of 48 steps). No scene uses a single round; the default is 4. The same slow route also serves as the fallback with four rounds; no fallback seen there in 32 runs since the repair.
- **molla-gas (early version, processor only, not in the book yet):** a single smoke ring flew 11.5 % slower than the formula with 4 cells per core radius, 18.5 % with 2; cause open. Drag of a sphere and a cylinder never checked, so don't rely on forces from it yet. No scene uses it.
- **XPBD, joint equalities:** card and processor differ by 0.085 m/s (limit 0.06, test `xpbd_equality_gpu` red); cause open.
- **Impact beside a resting contact, card:** when one point of a foot strikes while another already rests on the ground, the card and the processor share the load differently: the ankle carried 0.824 N s on the processor and 0.066 on the card in the same step. Suspected, not proven: the card treats the whole pair of bodies as an impact and drops the resting point's spring for that substep.
- **Cloth and soft-body layers colliding on the card (VBD), braking:** fast layers that come close can be braked too early, and momentum is not kept; no message. Measured with the same scheme on the processor before its repair: half a pile falling at 10 m/s held back 459 mm in 12 steps (109 mm at 3 m/s), a patch hitting another at 30 m/s left their common speed off by 14.5 of 15 m/s. On the card itself only a free fold was measured: 3.3 to 5.4 % momentum gained. Use the processor for fast piles. In the book (vbd.md, "Processor and GPU differ here").
- **Same solver, left-out pairs:** a step with more close pairs than the buffers hold (32 per particle, 8 per particle in total, at least 1024) leaves the extra ones out of that step without a message, so layers can pass through each other. Found by reading, extent not measured.
- **"solver fault 131072" on the card:** a step can stop with "GPU rigid runtime ... solver fault 131072" when the friction solve meets a value that is not finite, or one so small that it becomes zero in `f32`. The scene goes back to its state before the step (read in the code, not tested for this fault). It can be run on the CPU with `RigidWorld::from_scene`, which solves in `f64`. Seen once.
- **`XpbdSolver`, random piles:** 4 of 40 random `collision_pour` starts still fail (12 without the repairs in this release): 1 ends with an overlap of 11.4 mm (limit 10 mm), and 3 still have a body moving at 0.12 to 1.11 m/s in the last 2 s (limit 0.1). For a pile that must come to rest use `RigidWorld`, as `convex_pile` does; the pour itself has not been run with `RigidWorld`.
- **Impact that doesn't settle, card:** when an impact between many bodies doesn't settle within 512 rounds, the card stops the run with a fault; the processor leaves it to the resting contacts and goes on. Seen with 32 driven legs after 57 steps (residual 0.30). Run such scenes on the processor.
- **Program hangs on the card, driver says "Xid 109, CTX SWITCH TIMEOUT"** (NVIDIA, driver 595.112, RTX 4080 with a desktop running): seen with a standing brick wall, a stack, a 5-link chain with three-axis limits, since 25 December at least. The driver gives up on the program and molla waits forever, without an error. Suspected, not proven: a single dispatch that computes too long. The callback for a lost device is set (molla-compute engine.rs), but the wait for results (`map_read`, `wait_indefinitely`) never ends if the driver does not report the loss. Watch the kernel log, and end the program.
- **Water with a light free crate whose response is not stated, single round:** a crate of 200 kg/m3 ends 0.021 m/s off, more than the 0.0174 a stricter test allows. The test in the release has limits of 0.034 to 0.040 and a pool that does not settle, so it would not show this. Scatter or a weakness of a single round: open. State the response of light bodies, or use more rounds.
- **Large groups of touching bodies, card (for example `brick_wall_gpu`):** one connected group works up to about 100 contacts (walls of 28 and 116 contacts ran), but slowly: the wall with 116 needs about 20 s per step of 1/240 s. From about 200 contacts on, the driver can give up on the program, which then waits forever; end it yourself. Measured once per wall on one card (RTX 4080); the exact border between 116 and 224 is not known. Use the processor for large stacks. `brick_wall_gpu` (about 400 contacts) has never run through on the card; the test `the_standing_brick_wall_gains_no_energy_beyond_gravity_work_on_gpu` hangs for the same reason.
- **Joint chains with angle limits on three axes, card:** they can stop with "solver fault 512" or hang the card. Seen in hanging chains of 5 and 12 links (after 25 and 40 frames), a hang in the one with 5 (already so in the versions from before 30 December). The same chains run on the processor, which keeps the limits to rounding but is slow for long chains (12 links: up to 5 s per frame). Use the processor for such joints, for example in rag dolls (only hanging chains were tested). Test `long_chain_solves_gpu` is red for this reason.
- **Machines on several legs, card:** when pushed they slide 2 to 9 % further or less far than on the processor, and pushed hard, some tip over that stay upright there (cause open). Standing still is correct to 0.04 mm. Run machines with legs on the processor.
- **Cars in a world on the graphics card whose tyre forces the processor works out,** for example with pressure tyres or on a height field: with locked wheels they stop 1.2 % later (20.78 instead of 20.53 m) than with `MOLLA_GPU_WHEEL_CHUNK=1`. Cars in a world on the processor are not affected, whatever runs beside them. None of the examples is.
- **`loose_density`, soil flung against a wall:** grains arriving one by one in a full cell pack too densely, up to 1.4 times the density of firm soil at the foot of a wall, without pressure pushing back. Soil that is laid down or falls as a layer is not affected. The setting is off unless a scene turns it on.
- **`loose_density`, single grains raining down:** the lowest layer lies somewhat too densely, up to 0.754 of the firm soil's density on Earth (aim 0.72; before the repair 0.87).
- **Stiff speed motors in long chains, card:** in one chain of more than 32 joints they miss their speed, in our tests by up to 0.10 rad/s with goals up to 0.6 rad/s, without an error (motor damping from about 100 N m s/rad). `RigidWorld::gpu_joint_solves` counts the unfinished solves. Up to 32 joints, and on the processor, they keep their speed. None of the examples is affected.
- **`dispatch_counts_follow_substeps_and_batched_reaction_stages_not_body_count` (test, feature `metrics`):** counts 16 dispatches where 2 are expected. The results are not affected, only the count or the expectation is wrong. Old.
- **Drives in closed loops that also touch the ground, card:** they can be slightly off, because the impact solve stops at 1 mm/s: in our test 8.558 N instead of 8.599 N, 0.5 %. The processor is not affected. Test `runtime_rigid_loop_drives` is red for this reason.
- **Scene `pea_belts`:** its own check wants 95 % of the 144 peas in the tray. In 16 runs with tiny differences at the start 133 to 139 landed there (92 to 97 %), 5 runs were below the limit; on the release version it is 134 (93.1 %), so `verify` reports red. All other checks of the scene pass.
- **Error measure of friction rows, processor:** when a contact carries almost no force in one of its two friction directions, rounding there is counted as an error of up to 5.8e-7, and solves can be reported as not converged although the motion is right. A repair is being worked on.
- **Contacts on the edges of terrain and meshes count one to three times, processor:** neighbouring triangles report the same point up to 3.2e-7 m apart, but copies are merged only within 1e-9 m. The grip of a wheel there can jump from step to step. Seen in the scene `twist_climb` ("One wheel in the air"): in one single step (10.02 s) the two locked wheels differ by 0.0105 m/s, its own check allows 0.01. Older versions have the same fault. A repair is being built. The scene takes about an hour on a busy machine.
- **Scenes `water_pour` and `slosh_tank` (card):** the water level is 5.8 mm off (limit 4.25), and the wave periods are 9.3 and 6.1 % too short (limit 3 %). Both so since 26 December or longer.
- **Scene `sand_avalanche` (card):** the layer starts to slide at 41.0 degrees, its check wants 39.5 at most; hardly any sand comes down, so no slope of a heap can be measured (shown as NaN; the grains themselves stay finite). So since 27 December or longer.
- **Scene `hourglass` (card):** the flow is 4 % above its limit and the slope of the heap 7.0 degrees off the friction angle (6 allowed).
- **`molla_kernels` on the card: 12 tests red.** Nine need inputs or tools that are not in the repository (recorded data, an environment variable, SPIRV-Tools). Three are real: `paired_native_geometry_sum_tractor_drift_cost` and `native_sum_matches_storage_for_compensated_tractors` (two ways of summing do not agree bit for bit), and `compiler_cache_bytes_rebuild_featherstone_in_a_tenth_of_cold_time` (a rebuild from the cache takes 0.108 s against 0.141 s cold, wanted a tenth).
- **`cones_along_an_edge_find_the_direction_of_the_processor_on_device`:** 337 of 4,000 directions of a cone on the edge of a step differ from the processor's; up to 0.15 mm deeper.
- **`gpu_scenes_build_step_sample_and_draw` (`make test-examples`):** `brick_wall_gpu` stops in its first step (see above), and the four largest trees do not finish within the 300 s the test has for all card scenes together. The program then ends with a crash (signal 11) after its last test, probably because the unfinished scene still uses the driver. The scenes themselves are run whole, one by one, for the release.
- **`tyre_forces_in_every_second_substep_drive_the_same_car`:** 1.2 % (see cars above).
- **Drives inside closed loops, card:** `gpu_limited_motor_speeds_both_shafts_up_and_does_not_overshoot` (0.0459 rad/s off after 4 steps) and `gpu_slipping_drive_leaves_a_stronger_motor_its_speed` (0.4164 rad/s after one step): the loop solve holds drives as fixed torques. Known gap.
- **An impact on a moving arm keeps the momentum only nearly:** off by 5.2e-5 (sliding joint) and 1.4e-4 (hinge) of the ball's momentum, processor. Tests `an_impact_on_a_sliding_arm_...`, `an_impact_on_a_swinging_arm_keeps_the_momentum`.
- **Comparisons with published measurements that miss their target:** hydrogen engine, pressure near the top (59 instead of 45 bar); electric motor, peak torque at a third of the voltage and low speed (+61 %); battery, charging from a model fitted to discharges; fuel cell, the curve of a laboratory cell (27 mV, limit 25) and the efficiency of a car's stack (limits 4 and 5 points).
- **`dust_flung_at_a_wall_does_not_pack_at_its_foot`:** see thrown soil (up to 2.34 of full density in single cells of this test).
- **Card tests that need recorded data and fail without it (not faults):** `captured_ceol_contact_operator_matches_independent_geometry_and_derivatives`, `captured_ceol_material_operator_preserves_state`, `parallel_patch_matches_serial_and_preserves_material_state`, and nine in `molla_kernels`.
- **Scene `big_tree_storm` (card):** 6 side bonds, no joints, tear while the tree is being set up, before the wind; the scene's check does not see them. It also needs more time than its limit allows (about 3,800 s of film time, 3,000 s are set). A repair is being worked on.
- **Scene `cable_lab` (card):** in its third test the cable goes 3.2 mm into another shape, 2 mm are allowed; the tests after that are not reached. The version before gives the same digits.
- **Wheel in sand against measurements (`agarwal_check`, card):** the mean sinkage error over nine slips is 4.46 mm, the paper's own model has 3.45; and the pull still changes by 4.7 N when the cells are halved (measured spread 1.4). Both documented in the book, same digits since the scene was built.
- **Scene `trunk_snap` (card):** at the end one small piece still moves at 3.2 m/s (0.1 allowed), probably stuck and pushed about; the trunk itself lies still. At the moment of breaking, one cell has 91 neighbours (48 allowed). The version before gives the same digits.
- **Scene `tree_felling` (card):** the tree falls 9.6 degrees off the direction of its notch (5 allowed), the fastest piece moves 2.67 times as fast as the tip of a falling rod (2 allowed), and one small piece still moves at 1.4 m/s at the end. The version before gives the same digits.
- **Scene `great_gears` (processor):** one check at 1.47e-8 (limit 1e-8), red before too; one exact row leaves 5.8e-7 (limit 3e-7), which is new in this release.
- **Scene `twist_climb` (processor):** the rims of a locked axle drift apart at 0.0105 m/s (0.01 allowed). Cause found (doubled contact points), repair ready.
- **Scene `silk_over_sphere`:** 3.04 % against a limit of 3 %; not compared with the version before.
- **Long track tests (card):** `sampled_surface_track_circulates` is red (0.439, at least 0.5 wanted) and not yet compared with the version before; `two_tracks_sampled_surface_drive_forward` has not run to its end.
- **Sleeping bodies on the card report no contacts:** two touching balls fall asleep together and stay in place, but `contact_pairs()` is empty while they sleep; on the processor it still lists them. So since 27 December or longer. Test `gpu_automatic_contact_groups_sleep_and_wake_together`. If you need the contacts of resting bodies on the card, switch sleeping off.
- **Sleeping bodies on the processor report contact force 0:** they keep their contacts in the list with the right depth, but every force reads 0 while they sleep. A scene that reads forces (switches, scales, contact sensors) takes a resting load for none. Until this is repaired: switch sleeping off, or ask for the depth.
- **Closed loops whose arms also touch something, card:** two tests that compare motion and forces with the exact solution are red (`gpu_rotated_loops_and_articulated_contacts_match_motion_and_anchor_wrench_oracle`, `gpu_articulated_contact_break_channels_preserve_boundary_state_and_explicit_repair`): after two frames an arm end moves at 1.7 mm/s where the exact solution has 2.1. So since 27 December or longer; the loop and the contact are solved one after the other (see soft loop and contact above).
- **`zero_coordinate_break_transfers_child_position_residue_to_free_coordinates` (card test):** expects the very same bits for a position; it is off in the twelfth decimal place (1025.000270000066 against 1025.0002700000678). So since 27 December or longer.
- **`runtime_gpu_setup_capacity_rejection_preserves_world_and_can_resume` (card test):** a world with too many joints is refused, but with another message than the test expects ("invalid GPU contact island capacity"). So since 27 December or longer. The test stops there, so it has not been checked that such a world can go on afterwards.
- **`gpu_wheel_forces_match_cpu_with_heightfield_exclusion_and_traction` (card test):** the test is outdated. It expects a tyre reading for each of 4 small steps, but on the card the tyre force is worked out once for two steps by default (see the manual, card accuracy). Green with `MOLLA_GPU_WHEEL_CHUNK=1`.
- **`gpu_rigid_loop_acceleration_feedback_is_applied_once_during_mass_scaled_impacts` (card test):** the motor force in a closed loop during an impact is 0.5 % lower than expected (8.558 against 8.599). So since 27 December or longer.
- **`gpu_vertex_rests_at_the_ramped_depth` (card test):** a soft corner on another soft body still moves at 0.09 mm/s when the test wants it at rest. So since 27 December or longer.
- **`gpu_free_fold_halves_meet_without_crossing_or_gaining_energy` (card test):** when a free cloth folds onto itself, more solver rounds don't reduce its error in momentum (3 to 5 %). So since 27 December or longer.
- **`gpu_friction_velocity_survives_equality_recovery` (card test):** with the XPBD solver, a body that bounces while a joint holds it differs by 0.08 m/s between card and processor. So since 27 December or longer.
- **`two_tracks_pivot_negative` and `two_tracks_pivot_positive` (long card tests):** when a vehicle on soft rubber tracks turns on the spot, a track comes up to 31 mm away from its pulleys, 20 mm are allowed. The first one fails the same way on the version before; the second was not compared. Driving forward and back is fine.
- **Soft rubber track on a toothed sprocket (long card tests, `fem_track_loop_gpu`):** five of the six tests fail. In `installed_lightly_tensioned`, `installed_refined`, `installed_reversed_refined` and `installed_width_refined` ("..._track_engages_a_toothed_sprocket") the rubber is squeezed down to 19, 43, 35 and 21 % of its volume for a moment; `installed_reinforced` does not come to rest. The version before fails all five with the same digits. Only `installed_reversed_fine` passes. Smooth wheels and driving over ground pass.
- **Thin tools in sand let grains through:** a body has to be at least 4 cells thick to hold grains (`HOLDING_CELLS`). For a distance grid the library only looks at its thickest place, and for grids that count depth several times it even reads that about 1.6 times too thick, so thin parts of a thick body (blades on a hub) give no warning. Measured: a blade of 2.4 cells lets about 650 grains a second through in a small strip. The force is not reliable either way: leaking lowers it and coarse cells raise it (the same blade: 600 N with 2.5 cm cells, 508 N with 1.25 cm). The edges of a tool hold worst: in the scene `sand_plough` 18 % of the moved sand goes through the blade, and still 14 % with a blade of 5 cells; in `sand_excavator` 3 % of the load slips through while digging. Use thicker tools or finer cells, and do not rely on the force.
- **Sand far from the origin:** positions are 32-bit numbers, so very slow movement is lost (below about 20 mm/s from 16 m on with small steps). Switch on `exact_places` for such scenes; it is off by default.
