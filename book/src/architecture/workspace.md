# Workspace layout

molla is a Cargo workspace: library crates under `crates/`, one showcase
package under `bin/`, and this book under `book/`.

```
molla/
├── Cargo.toml              workspace root
├── Cargo.lock
├── flake.nix               nix dev shell (Rust, Vulkan loader, nixVulkan wrapper)
├── flake.lock
├── Makefile                build, test, GPU lanes and capture targets
├── LICENSE                 MIT
├── ACKNOWLEDGEMENT.md
├── plans/                  working plans
├── book/                   this mdBook
├── crates/
│   ├── molla-core/         ids, Error/Result, Axis
│   ├── molla-math/         Real, Vec3, Quat, Transform, spatial algebra, dense and sparse numerics
│   ├── molla-storage/      Buffer<T>, host/device conversion
│   ├── molla-compute/      Engine/Backend, wgpu device and queue
│   ├── molla-compute-primitives/  tiled matmul, Cholesky, convolution, compaction, radix sort
│   ├── molla-sim/          Model, State, Control, Contacts, ModelBuilder, runtime (RigidSceneBuilder, RigidScene)
│   ├── molla-optim/        Adam, SGD, L-BFGS, Levenberg-Marquardt, iLQR
│   ├── molla-actuators/    PD/PID, neural, delay, clamping, muscle
│   ├── molla-kernels/      shared WGSL kernels and dispatchers
│   ├── molla-sensors/      GPU and CPU sensors
│   ├── molla-geometry/     shapes, collision pipeline, BVH, GJK/EPA/MPR, SDF, hydroelastic
│   ├── molla-solvers/      RigidWorld, Solver family, devices, IK, MPM, SPH, soil coupling
│   ├── molla-autograd/     CPU tape and adjoints
│   ├── molla-fem/          FEM stack and FEM GPU kernels
│   ├── molla-terrain/      surfaces to drive on, laws of soft soil
│   ├── molla-vehicle/      tyres, suspension, powertrain, real-tyre FEM
│   └── molla/              umbrella crate
│       ├── src/lib.rs      `pub use molla_x as x;` per member, plus `prelude`
│       ├── examples/       step_scene
│       ├── tests/          prelude-level scenes, Newton oracles, step_scene checks
│       └── benches/        step_cpu, step_gpu, sensor latency
└── examples/             molla-examples: one runner for every example, by topic
```

## The umbrella crate

`crates/molla/src/lib.rs` is the whole crate. Each member crate is reachable
under a short name (`molla::sim` is `molla_sim`, `molla::solvers` is
`molla_solvers`, and so on), and `molla::prelude` collects the types needed
to author and step a scene:

```rust,ignore
use molla::prelude::*;

let mut builder = RigidSceneBuilder::new();
// insert_body / insert_collider / insert_joint ...
let mut world = RigidWorld::from_scene(builder.build()?)?;
world.step(1.0 / 240.0)?;
```

Anything outside the prelude is reached through the crate modules, for
example `molla::solvers::devices::ImuSpec` or `molla::geometry::Aabb`.
[Crate boundaries](./crates.md) lists what each crate holds.

## `examples/`

The `molla-examples` package: one runner binary over every example, with its own
eframe/egui window, `wgpu` renderer and offscreen video capture. It depends on the
member crates, not on `molla`. The examples are listed in
[Examples](../examples/overview.md).

## Modularization rule

Crates are split by functionality, not by CPU/GPU backend. Each crate owns
both its CPU path (the oracle) and its GPU path where one exists.
