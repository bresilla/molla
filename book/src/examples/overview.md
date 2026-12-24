# Examples and gallery

molla is a library; everything you can run lives in crate examples, in the
`bin/molla_cables` showcase package, and in the headless gallery.

## `step_scene`: build, step, read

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

Other `molla` examples:

| Example | What it runs |
|---|---|
| `arm_ik_gravcomp` | 7-DOF arm with armature, batched IK and RNEA gravity compensation under `FeatherstoneSolver` |
| `arm_100_rl` | 100 arms in `VectorizedArmEnv` (GPU, CPU fallback) with a proportional policy |
| `diff_arm_reach` | trajectory optimisation on a 2-link arm with `molla::autograd::DiffArm` |

Run them with `cargo run --release -p molla --example NAME`.

## `bin/molla_cables` showcases

`bin/molla_cables` is an eframe/egui application with its own `wgpu`
renderer (`src/studio.rs`) and offscreen ffmpeg capture
(`src/video_capture.rs`). Its binaries:

| Binary | Make target | Shows |
|---|---|---|
| `molla_cables` | `make run-cables` | branch and cable interaction |
| `molla_apple_tree` | `make run-apple-tree` | an apple tree built from a characterised tree |
| `molla_leafy_tree` | `make run-leafy-tree` | a leafy tree with foliage and fracture preview |
| `molla_drone_orchard` | `make run-drone-orchard` | a drone flying an orchard, spray mission (`make run-ag-orchard`) |
| `molla_space_docking` | `make run-space-docking`, `make capture-space-docking` | spacecraft docking on `RigidWorld` with the space devices |
| `molla_starship` | | two-stage launch vehicle on the rocket devices |
| `molla_arm_ik` | | interactive 7-DOF arm with IK and gravity compensation |
| `molla_arm_swarm` | | 100 arms stepped by `VectorizedArmEnv` |
| `molla_foliage_bake` | | bakes leaf atlases into packed foliage textures |

GPU runs go through `nixVulkan` (the Makefile's `RUN_WITH`).

## Gallery

`molla_gallery` (also in `bin/molla_cables`) renders one scene per file under
`src/gallery/`, headless, and checks a physical invariant for each:

```bash
cargo run -p molla_cables --bin molla_gallery -- --list
make capture-gallery SCENE=pendulum
make verify-gallery
```

The scene list, invariants and videos are on the [gallery page](../gallery.md).
