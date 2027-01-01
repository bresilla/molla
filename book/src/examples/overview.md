# Examples

molla is a library. Everything you can watch lives in the top-level `examples/` package
(`molla-examples`): one runner binary over every example, grouped by topic under
`examples/src/<topic>/`. The crate examples under `crates/*/examples` are short API
snippets.

## The runner

```sh
make examples-list                       # topic, kind, name and one line per example
make examples-list TOPIC=trees
make example NAME=apple_tree             # an app's own window and tools
make example NAME=apple_tree ARGS='--verify-tools'
make example NAME=pendulum               # a scene played live: Space pauses, R restarts
make verify-example NAME=pendulum        # headless checks, exit 1 on any failure
make verify-examples [TOPIC=vehicles]    # every example, one process each
make record-example NAME=pendulum [SECONDS=10]   # 1920x1080 H.264 into EXAMPLES_OUT
make record-examples
make test-examples                       # unit tests, CPU scene smoke, then GPU scene smoke under GPU_LOCK
```

The binary takes the same commands: `molla-examples list | verify | record | run`.
`RUN_WITH` prefixes every run (the `nixVulkan` wrapper by default; empty on NixOS hosts with
a system Vulkan driver).

There are two kinds of example:

- **scenes** implement the harness `Scene` contract (`step`, `draw`, `sample`,
  `checks`): `verify` steps them headless and checks their invariants, `record` writes the
  same frames to video, `run` plays them in a window. The scene list and every check are on
  [Scenes and checks](./scenes.md).
- **apps** have their own window and tools (cut, break, grab, orbit, sliders) and their own
  command-line modes after `ARGS=`, plus a headless `verify` and `record` through the same
  runner.

| Topic | Examples |
|---|---|
| `joints` | pendulum, double_pendulum, cartpole, four_bar, gear_train, differential, gear_shift, planetary_modes, cardan_shafts, cone_variator, worm_hoist, geneva_drive, pendulum_clock, flyball_governor, chain_stairs, chain_whip, long_chain |
| `contact` | box_pyramid, brick_wall, collision_pour, friction_race |
| `vehicles` | vehicle_terrain, car_slalom, car_abs, car_fleet_gpu, tractor_pull, diff_split_mu, tracked_skid_steer, soft_field_ruts, field_two_passes, tractor_old_rut, truck_trailer, tracked_obstacles, bale_loader, suspension_course, rover_climb, rover_course, rover_rocks, six_turns, twist_climb, mecanum_rover, suspension_rig, suspension_setups, leaf_springs |
| `engines` | engine_cycle, engine_rotary, engine_layouts, diesel_pto, fuel_to_wheels, tractor_plough, live_plough, live_tiller, [tractor_tree](./tractor_tree.md), [motor_field](./motor_field.md), [battery_to_wheels](./battery_to_wheels.md), [wind_lifts](./wind_lifts.md), [hydrogen_cell](./hydrogen_cell.md), [tractor_hydrogen](./tractor_hydrogen.md) |
| `rods` | vbd_cable, rope_bridge, cargo_bridge, cargo_bridge_gpu, cord_fringe, net_catch, cantilever_beams, app [cable_lab](./cable_lab.md) |
| `cloth` | hammock, cloth_table, cloth_snap, flags, silk_over_sphere, trampoline, cloth_swing |
| `soft` | jelly_cube, jelly_stairs, twisted_bar, soft_drop, soft_gripper |
| `fluids` | dam_break_boxes |
| `sand` | sand_pour, sand_pour_large, sand_collapse, sand_collapse_gate, sand_silo, sand_silo_deep, sand_impact, sand_impact_large, sand_wheel_braked, sand_wheel_heavy, sand_footprint, sand_footprint_fine, sand_castle, sand_mound, sand_stamp, sand_field, sand_drift, mud_stuck, field_blade, live_blade, wheel_then_blade |
| `sensors` | sensor_arm, sensor_rover, sensor_field, radar_traffic, rain_fog_drive, crop_row_way, ultrasonic_barn, sonar_survey |
| `control` | ik_arm, osc_arm, arm_fleet, crane_sway, apps arm_ik and arm_swarm |
| `gradients` | ilqr_cartpole, ilqr_arm |
| `actuators` | tendon_rig, muscle_arm |
| `drones` | quadrotor, drone_payload, drone_swarm, [drone_flight](./drone_flight.md), [robot_bird](./robot_bird.md), apps [drone_orchard](./drone_orchard.md) and [ag_spray](./ag_spray.md) |
| `wind` | wind_drones, wind_meadow, wind_race, see [Wind](../solvers/wind.md) |
| `trees` | apple_branch_break, big_tree_storm, trunk_snap, tree_felling, apps [apple_tree](./apple_tree.md) and [leafy_tree](./leafy_tree.md) |
| `space` | planetary_lander, solar_array, satellite_catch, debris_net, asteroid_bounce, wave_spiral, wing_flower, moon_landing, apps space_docking and starship |

Every new feature lands with an example here: a scene with verify checks and a video.

## Crate examples

### `step_scene`: build, step, read

```bash
cargo run -p molla --example step_scene
```

`crates/molla/examples/step_scene.rs` uses only `molla::prelude`. It builds a
Z-up scene with `RigidSceneBuilder`: a fixed ground cuboid, a 1 m pendulum
(1 kg ball bob on a revolute joint released at 0.3 rad) and a 2 kg box
dropped from 0.6 m. It steps a `RigidWorld` at 240 Hz on the CPU (no GPU
needed) and prints, every 0.25 s:

- hinge angle and rate, read from `scene.state().joint_q` / `joint_qd` at
  `model.joint_coord_offset` / `joint_dof_offset`;
- the bob's gyro (a noise-free `ImuSpec` inserted with
  `world.devices.space_sensors.insert_imu`) and its pitch from
  `molla::sensors::inertial_unit`;
- the hinge reaction on the bob (`world.joint_reaction`, after
  `set_reaction_readout(true)`) next to the analytic rod force
  `m (g cos q + L qd^2)`;
- the box height, its accelerometer and the support force from a
  `SensorRig` (touch, net contact force and contact count) fed by
  `WorldReadout`.

The summary compares the measured period with the exact physical-pendulum
period and the resting box with `g` and `m g`:

```text
pendulum period: measured 2.01842 s over 2 swings, analytic 2.01842 s (-0.000 %)
resting box: accelerometer z 9.8100 m/s^2 (g = 9.81), support force 19.620 N from 32 substep contact samples (m g = 19.620 N), height 0.2000 m (half size 0.2)
```

`crates/molla/tests/step_scene.rs` runs the same scene and asserts those
numbers (`cargo test -p molla --test step_scene`).
