# Architecture overview

`molla` is structured as a stack of layers, each of which depends only
on the ones below it. Solvers that have a GPU path choose CPU or GPU at
construction (`new_cpu` / `new_gpu(&engine)`).

## The layered design

```
                ┌─────────────────────────────────────────┐
                │  rigid runtime  RigidSceneBuilder ·     │
                │              RigidScene · RigidWorld    │
                ├─────────────────────────────────────────┤
                │  solvers     SemiImplicit · XPBD ·      │
                │              Featherstone · VBD · MPM · │
                │              Barrier · FEM steppers     │
                ├─────────────────────────────────────────┤
                │  sim         Model · State · Control ·  │
                │              Contacts · ModelBuilder    │
                ├─────────────────────────────────────────┤
                │  geometry · sensors · actuators · fem · │
                │  autograd · optim                       │
                ├─────────────────────────────────────────┤
                │  compute     Engine · Backend selector  │
                │  kernels     58 WGSL kernels + Rust     │
                │              dispatchers + CPU oracles  │
                ├─────────────────────────────────────────┤
                │  storage     Buffer<T> · BufferUsage    │
                ├─────────────────────────────────────────┤
                │  math        f64 host (DVec3 / DMat3 /  │
                │              DQuat / Transform / BSR)   │
                ├─────────────────────────────────────────┤
                │  core        BodyId / JointId / Errors  │
                └─────────────────────────────────────────┘
```

Read it bottom-up — each layer is built from the ones below it.

### `core` — IDs and errors

[`core`](https://docs.rs/molla/latest/molla/core/index.html) defines
the typed handles (`BodyId`, `JointId`, `ParticleId`, `ShapeId`,
`WorldId`) and the engine-wide `Error` enum (`thiserror`-derived; no
`anyhow` inside the engine crate). Everything else uses these.

### `math` — host arithmetic

[`math`](https://docs.rs/molla/latest/molla/math/index.html) is the
host-side `f64` math layer. It wraps `glam::DVec3` / `DMat3` /
`DQuat` (renamed `Vec3` / `Mat3` / `Quat` for terseness), exposes
`Transform`, `SpatialVector` / `SpatialInertia` for Featherstone
spatial algebra, the BSR sparse matrix + iterative solvers (CG,
BiCGStab, GMRES, PCG), the small-matrix decompositions (SVD3, polar,
QR3, symmetric eig3), and the graph-coloring utilities.

### `storage` — the buffer abstraction

[`storage::Buffer<T>`](https://docs.rs/molla/latest/molla/storage/struct.Buffer.html)
is the single chokepoint where host `f64` becomes device `f32`. Every
piece of long-lived data in `Model`, `State`, `Control` is a `Buffer`.
A buffer holds either a host `Vec` (CPU mode) or a `wgpu::Buffer`
(GPU mode), tracked by `BufferUsage`. Conversions happen once on
upload / download — math code never sees mixed precision.

### `compute` — the wgpu runtime

[`compute::Engine`](https://docs.rs/molla/latest/molla/compute/struct.Engine.html)
owns the `wgpu::Device` + `Queue` and exposes the `Backend` enum:
`Backend::Cpu` skips device dispatch entirely; `Backend::Gpu` uses
the real adapter. The engine is constructed once (via `pollster` for
the sync API) and threaded into every solver / sensor that needs a
device.

### `kernels` and functionality-owned GPU dispatchers

GPU dispatchers are split by ownership instead of by CPU/GPU:

1. Shared dispatch wrappers and WGSL sources live in
   `crates/molla-kernels/`.
2. Functionality-specific dispatchers live next to their owner crate; for
   example GJK/EPA/MPR, LBVH, and mesh-BVH raycast live in
   `crates/molla-geometry/`, FEM GPU kernels live in `crates/molla-fem/`, and
   tiled/radix primitives live in `crates/molla-compute-primitives/`.
3. `molla::kernels` is `molla-kernels` re-exported; the umbrella crate holds
   no code of its own.

Each dispatcher still follows the same pattern: a WGSL source file, a Rust type
that owns the `wgpu::ComputePipeline` and bind-group layouts, and CPU/oracle
coverage in the owning crate's tests where applicable.

### `geometry`, `sensors`, `actuators`, `fem`, `autograd`, `optim`

These sit at the same horizontal level. They consume `kernels` +
`math` + `storage` and expose pluggable building blocks. The FEM
stack alone is ~30 kernels deep and is documented as its own
chapter family.

### `sim` — the data model

[`sim::Model`](https://docs.rs/molla/latest/molla/sim/struct.Model.html)
is the immutable simulation description. [`sim::State`] is the
time-varying positions / velocities / forces. [`sim::Control`] is
the user input (joint targets, applied wrenches).
[`sim::Contacts`] is the collision-pipeline output that solvers
consume each step. [`sim::ModelBuilder`] is the fluent authoring
API used by procedural scene/test builders.

### `solvers` — the step functions

Each solver in the `Solver` family implements one trait: given `&Model`,
`&State`, `&Control`, `&Contacts`, `dt`, write the next `State`
(`SemiImplicitSolver`, `XpbdSolver`, `FeatherstoneSolver`, `VbdSolver`,
`BarrierSolver`). They differ in which parts of the model they read; the
[solvers overview](../solvers/overview.md) lists what each one honours.
FEM steppers live in `fem`, MPM in `solvers::mpm`.

### Rigid runtime

`molla::sim::runtime::RigidSceneBuilder` authors bodies, colliders and
joints behind stable handles and compiles them into a `RigidScene` (a
`Model` plus its `State` and `Control`). `molla::solvers::rigid_world::RigidWorld`
owns a scene and steps it: collision, the CPU Featherstone solver with
contacts, wheels, tracks and devices, plus contact, joint-reaction and
sensor readouts. This is the engine applications use for rigid and
articulated scenes.

### No adapters

molla is physics only: no renderer, no importer or exporter, no model file
readers and no language bindings. Applications build scenes through the API;
`bin/molla_cables` is a separate showcase package.

## CPU and GPU paths

- The `gpu` Cargo feature gates the *availability* of the GPU path
  (it pulls in `wgpu`). With `gpu` off, the CPU paths still compile and
  run.
- With `gpu` on, solvers that have both paths offer `new_cpu()` and
  `new_gpu(&engine)`; the choice is made at construction. Some paths
  exist on one side only (`GranularWorld` and `SphSimulation` are GPU-only;
  GPU Featherstone as a `Solver` rejects any contact).
- Parity tests live with the crate that owns the functionality
  (`crates/molla-solvers/tests/*_gpu.rs`,
  `crates/molla-kernels/tests/*_gpu.rs`, etc.). They take the same input,
  run both backends, and assert agreement within each test's tolerance.
  Most are `#[ignore]`d and run only through the Makefile GPU lanes.

See [`design_rules.md`](./design_rules.md) for the full convention
list, including why we picked BSR `B=1` everywhere, why we use the
atomic-CAS pattern over `atomic<f32>`, and why we don't depend on
`cooperative_matrix`.

## Cross-references

- [Workspace layout](./workspace.md) — exact directory tree.
- [Crate boundaries](./crates.md) — dependency rules.
- [Feature flags](./features.md) — the Cargo feature matrix.
- [Build & test commands](./build.md) — every `make` target and
  `cargo` invocation.
- [Design rules](./design_rules.md) — the conventions.
