# Solvers overview

molla steps physics in two ways:

1. **`RigidWorld`**, the rigid and articulated engine. Scenes are authored
   with `RigidSceneBuilder` and stepped with one call. Applications should
   start here.
2. **The `Solver` family**: lower-level integrators that advance a `Model`
   from one `State` to the next. Each one reads a different part of the
   model; the table below says which.

MPM, SPH, FEM and the soil solvers are separate drivers with their own
APIs; see their chapters.

## RigidWorld

```rust,ignore
use molla::prelude::*;

let mut builder = RigidSceneBuilder::new();
// insert_body / insert_collider / insert_joint, set_gravity ...
let scene: RigidScene = builder.build()?;
let mut world = RigidWorld::from_scene(scene)?;
world.step(1.0 / 240.0)?;
```

- **Authoring.** `RigidSceneBuilder` (`molla::sim::runtime`) inserts bodies
  (`BodyDesc`), colliders (`ColliderDesc`, `parent: None` for world-fixed
  geometry) and joints (`JointDesc`) and returns stable handles.
  `build()` compiles them into a `RigidScene`: a `Model`, its `State` and
  `Control`, and the handle-to-index maps (`body_index`, `joint_index`).
  Default gravity is −Y; call `set_gravity` for another axis. A scene holds
  one world: bodies in any `WorldId` other than 0 are rejected.
- **Stepping.** `RigidWorld::from_scene` wraps the scene with a CPU
  `FeatherstoneSolver` (8 substeps, rigorous joint-space solve, stable motor
  feedback) and a `CollisionPipeline`. Each `step(dt)` runs, per substep:
  collision, then wheel, track and device forces, then the articulated
  solve with penalty normal contacts and regularized Coulomb friction, joint
  limits, drives and motors. `step_with_forces` adds a per-substep wrench
  callback.
- **Sleeping.** Off until `set_sleep_settings` gives a speed limit and a quiet
  time. A resting group is then left out of the solve until something touches
  or changes it. This also holds in `step_with_forces`: the callback still runs
  for every body, sees sleeping ones at zero speed, and gets a clean wrench
  buffer. Each body rests on the wrench it had when its quiet time began. The
  group wakes, or its quiet time starts again, when a wrench differs from that
  by enough to bring the body to the speed limit within the quiet time. So a
  steady wind lets bodies sleep, and a gust, a wind that dies down and one that
  grows slowly all wake them. Up to now a callback step woke everything; it
  still does while no sleep settings are given.
  Known limit: a body that only static friction holds can be set sliding by a
  smaller change than that, and then stays asleep. Not covered, every body
  stays awake: callback steps with breakable joints, and worlds with tracks or
  with devices that need forces.
- **Attachments.** `world.wheels` (`WheelDesc` with a `TireModel`),
  `world.tracks`, and `world.devices` (motors, propellers, thrusters,
  rockets, orbital and space-environment models, and a CPU IMU in
  `devices.space_sensors`).
- **Readouts.** Body and joint state from `world.scene.state()`;
  `world.contact_pairs()` returns per-substep contact samples
  (`force_on_b`, `sample_dt`, the two bodies), which sum as impulses over the
  step; `world.joint_reaction(handle)` after `set_reaction_readout(true)`.
  Read the contacts before anything sets a pose or a velocity or applies an
  impulse: from then on `contact_pairs()` returns an empty list without an
  error, as if nothing touched. `world.contacts_are_current()` tells the two
  apart; after `StrandRigid::step` and `CordNet::step`, which move bodies
  themselves, it is usually false.
- **GPU.** `RigidWorld::from_scene_gpu(scene, engine)` (and its `_with_*`
  variants in `rigid_world_gpu.rs`) keeps the articulated step on the device
  and reads back once per frame; `gpu_body_render_view` exposes the body
  transforms as device buffers.

`crates/molla/examples/step_scene.rs` is a complete, checked example: a
pendulum and a resting box, with the period, rod force, IMU and support
force compared against closed-form values.

## The `Solver` trait

```rust,ignore
pub trait Solver: Send + Sync {
    fn step(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()>;
}
```

The caller allocates two `State`s and swaps them between calls; they must be
distinct. `contacts` comes from `collide` / `CollisionPipeline` and is
reused for every internal substep of one call.

| Solver | Reads | `contacts` argument | `control` | Joints | CPU | GPU | Substeps |
|---|---|---|---|---|:---:|:---:|:---:|
| [`FeatherstoneSolver`](../sim/featherstone.md) | articulated bodies, joints, drives, limits | used on CPU (penalty + friction); GPU returns an error if any contact is passed | joint targets, gains, motors, `joint_force` | all joint types | ✓ | ✓ | `with_substeps` |
| [`SemiImplicitSolver`](./semi_implicit.md) | free bodies (`body_q`, `body_qd`) | ignored | `body_external_f` | ignored | ✓ | ✓ | — |
| [`XpbdSolver`](./xpbd.md) | bodies, particles, distance and equality constraints | used | `body_external_f` | `joint_q` copied forward; joint-mimic equality projected | ✓ | ✓ | `with_substeps` |
| [`VbdSolver`](./vbd.md) | particles, springs, cloth, tets | ignored | ignored | none | ✓ | ✓ | `with_substeps` |
| [`BarrierSolver`](./barrier_newton.md) | particles, springs, soft-surface triangles, tets, affine boxes | ignored (finds its own contacts against analytic planes and spheres) | ignored | none | ✓ | ✓ | — |

Practical consequences:

- For anything with joints and contact, use `RigidWorld` (or
  `FeatherstoneSolver` on the CPU with your own `collide` call).
- `SemiImplicitSolver` is an unconstrained integrator: bodies fall through
  each other and joints are not enforced.
- `VbdSolver` steps particles only; rigid bodies in the model are not
  advanced or collided.
- Only `FeatherstoneSolver` keeps articulated joints; XPBD treats
  `joint_q` as data except for mimic constraints.

## XPBD and VBD for soft bodies

Both step particle and spring graphs. XPBD projects constraints one at a
time (Gauss–Seidel), so stiffness depends on the iteration count. VBD
solves a 3×3 Newton block per vertex over a graph colouring, so its
stiffness is the physical implicit-Euler value; prefer it for stiff cloth
and tetrahedral solids.

## Parallel arm worlds

`VectorizedArmEnv` steps many separate 7-joint arms at once, each with its own
target for the tip. World `i`'s `n`-th target depends only on
`ArmEnvConfig::seed`, `i` and `n`, not on the number of worlds or on what
happens in the others. A world moves on to its next target when it restarts,
and the CPU and the GPU use the same targets.

The three numbers go through the pcg4d hash of
[Jarzynski and Olano (2020)](https://www.jcgt.org/published/0009/03/02/),
which gives each joint an even share of its range. Training runs recorded
before `ArmEnvConfig` had a seed had other targets and cannot be repeated with
any seed.

## Other drivers

| Driver | Chapter | Notes |
|---|---|---|
| `GranularWorld` | [Granular media](./granular.md) | MLS-MPM sand, soil and grain with rigid coupling; GPU world, CPU reference substep |
| `SphSimulation` | — | SPH fluid with rigid bodies; GPU only |
| FEM steppers | [FEM](../fem/overview.md) | `molla::fem` |
