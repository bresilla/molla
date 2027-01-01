# Introduction

`molla` is a physics library written in Rust. GPU kernels are WGSL run
through [`wgpu`](https://wgpu.rs) (Vulkan, Metal, DirectX 12), and most of
them have a CPU counterpart that doubles as the test oracle. There is no
CUDA in the build. The data model and many algorithms follow
[NVIDIA Newton](https://github.com/newton-physics/newton) and
[NVIDIA Warp](https://github.com/NVIDIA/warp) and the papers they cite;
they are reimplemented in Rust, not bound to those runtimes.

molla is only a library: it does not load model files and has no renderer.
Applications (gearbox, for example) build scenes through its API.

## What molla is, in one paragraph

A Cargo workspace with one umbrella crate, `crates/molla`, and the member
crates under `crates/` that hold the code: core ids and errors, host math,
buffer storage, the GPU runtime, kernels, the simulation data model, geometry
and collision, solvers, FEM, sensors, actuators, autograd, optimizers and the
vehicle/tyre crate. `molla` re-exports each member under a short name
(`molla::sim`, `molla::solvers`, `molla::sensors`, ...) and offers
`molla::prelude`. `examples/` is a separate package, one runner for every example,
with offscreen video capture; nothing in the library depends on it.

## Two ways to build and step a scene

1. **Rigid scenes.** Author bodies, colliders and joints with
   `RigidSceneBuilder`, `build()` a `RigidScene`, wrap it in a `RigidWorld`
   and call `world.step(dt)`. This is the main rigid engine: collision, the
   CPU Featherstone articulated solver with penalty contacts and Coulomb
   friction, joint limits and motors, wheels and tyres, tracks, and the
   devices in `molla::solvers::devices` (motors, propellers, a CPU IMU, ...).
   Read poses from `world.scene`, contact forces from
   `world.contact_pairs()` and joint loads from `world.joint_reaction()`.
2. **Model and `Solver`.** Build a `Model` with `ModelBuilder`, allocate
   `State`s and a `Control`, fill `Contacts` with `collide`, and advance with
   a `Solver` (`FeatherstoneSolver`, `SemiImplicitSolver`, `XpbdSolver`,
   `VbdSolver`, `BarrierSolver`). Each solver reads a different part of the
   model; see the [solvers overview](./solvers/overview.md).

```bash
cargo run -p molla --example step_scene
```

builds a pendulum and a box on the ground through `molla::prelude`, steps
them on the CPU and prints joint angle and rate, IMU readings, the hinge
reaction and the support force under the box next to their analytic values.
[Examples and gallery](./examples/overview.md) lists what else runs.

## Design rules that shape the code

1. **GPU kernels with CPU oracles.** GPU paths are checked against CPU
   implementations in `#[ignore]`d parity tests run through the Makefile
   GPU lanes.
2. **Mixed precision.** Host state is `f64` (`molla::math::Real`). GPU
   kernels are `f32` because WGSL has no `f64`; `Buffer<T>` in
   `molla::storage` converts at upload and readback.
3. **Newton's data layout.** `Model` (static description), `State`
   (positions, velocities, forces), `Control` (joint targets and applied
   wrenches) and `Contacts` (collision output) mirror Newton, so Newton's
   test fixtures can be ported as oracles (`crates/molla/tests/oracle_newton.rs`).
4. **Explicit backends.** `molla::compute::Engine` is created for
   `Backend::Cpu`, `Backend::AutoGpu` or a chosen `wgpu` backend; solvers
   with a GPU path take the engine in a `new_gpu` constructor next to
   `new_cpu`.

## How this book is organized

- **Foundations**: workspace layout, crate boundaries, Cargo features, build
  and test commands, design rules.
- **Math & Numerics**: host math, sparse algebra, iterative solvers,
  optimizers, graph coloring, scan and radix sort.
- **Compute & GPU**: the `wgpu` runtime, `Buffer<T>` storage, kernel
  infrastructure, tile primitives, persistent buffers.
- **Geometry & Collision**: shapes, hulls, BVH, broad and narrow phase,
  contact reduction, sparse grids, SDFs, hydroelastic contact.
- **Simulation Core**: `Model` / `State` / `Control` / `Contacts`,
  `ModelBuilder`, joints, Featherstone articulation, CRBA / RNEA /
  Jacobian, IK.
- **Solvers**: `RigidWorld`, the `Solver` family, MPM, barrier-Newton.
- **Finite-Element Method**: the `molla-fem` stack.
- **Sensors**, **Actuators & Control**, **Vehicle**, **Differentiable
  Physics**.
- **Examples**: `step_scene` and the `examples/` runner with every scene and app.
- **Testing & Performance** and **Roadmap**.
