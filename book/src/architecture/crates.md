# Crate boundaries

molla is split into crates by functionality, not by CPU versus GPU. The
umbrella crate `molla` holds no code: it re-exports each member crate under a
short module name and adds `molla::prelude`. `examples/` is a
separate example package that depends on the member crates directly.

```
            ┌────────────────────┐        ┌────────────────────┐
            │       molla        │        │   molla-examples   │
            │ re-exports+prelude │        │ examples/          │
            └─────────┬──────────┘        └─────────┬──────────┘
                      │                             │
                      ▼                             ▼
            ┌──────────────────────────────────────────┐
            │ molla-core · molla-math · molla-storage │
            │ molla-compute · molla-compute-primitives │
            │ molla-sim · molla-optim                 │
            │ molla-actuators                         │
            │ molla-kernels                           │
            │ molla-sensors                           │
            │ molla-geometry                          │
            │ molla-solvers                           │
            │ molla-autograd                          │
            │ molla-fem                               │
            │ molla-terrain                           │
            │ molla-vehicle                           │
            │ molla-wind                              │
            │ molla-terrain                           │
            └──────────────────────────────────────────┘
```

## The rules

1. **Library crates know nothing about renderers, ROS, JSON, YAML, or asset
   formats.** They own simulation data, solvers, kernels and physics modules.
2. **No importer/exporter, model-file reader, language binding or external
   solver-wrapper crates.** Applications build scenes through the API.
3. **Optional native dependencies are behind Cargo features.** See
   [features.md](./features.md).
4. **There is no Python in the build graph.** The `xtra/` trees are read-only
   references and are *not* workspace members.

## What each crate holds

| Crate | `molla::` path | Contents |
|---|---|---|
| `molla-core` | `core` | typed ids (`BodyId`, `JointId`, `ShapeId`, ...), `Error`, `Result` |
| `molla-math` | `math` | `f64` host math (`Vec3`, `Quat`, `Mat3`, `Transform`, spatial algebra), dense and sparse solvers, coloring |
| `molla-storage` | `storage` | `Buffer<T>`: host data with an optional `f32` device mirror |
| `molla-compute` | `compute` | `Engine` / `Backend` wgpu runtime |
| `molla-compute-primitives` | `compute_primitives` | tiled matmul, block Cholesky, convolution, stream compaction, radix sort |
| `molla-sim` | `sim` | `Model`, `State`, `Control`, `Contacts`, `ModelBuilder`, and `sim::runtime` (`RigidSceneBuilder`, `RigidScene`, handles) |
| `molla-optim` | `optim` | Adam, SGD, L-BFGS, Levenberg-Marquardt, iLQR |
| `molla-actuators` | `actuators` | PD/PID, neural MLP/LSTM controllers, delay, clamping, Hill muscle |
| `molla-kernels` | `kernels` | shared WGSL kernels and their Rust dispatchers |
| `molla-sensors` | `sensors` | GPU raycast, LiDAR, tiled camera, IMU, contact and frame sensors; CPU touch, GPS, compass, inertial unit, radio |
| `molla-geometry` | `geometry` | shapes, broad and narrow phase, GJK/EPA/MPR, BVHs, hulls, SDFs, hydroelastic contact, CPU raycasts |
| `molla-solvers` | `solvers` | `RigidWorld`, the `Solver` family, devices, wheels and tracks, IK, arm control, MPM, SPH, strands, airflow |
| `molla-autograd` | `autograd` | CPU tape and hand-written adjoints |
| `molla-fem` | `fem` | the FEM stack and its GPU kernels |
| `molla-terrain` | `terrain` | surfaces to drive on and the laws of soft soil; see [the molla-terrain chapter](../terrain/overview.md) |
| `molla-vehicle` | `vehicle` | tyre models, suspension, powertrain, the 3-DOF vehicle, real-tyre FEM; see [the molla-vehicle chapter](../vehicle/overview.md) |
| `molla-wind` | `wind` | one wind field for a whole scene: mean profile, turbulence, travelling gusts, and its WGSL twin; see [Wind](../solvers/wind.md) |
| `molla-terrain` | `terrain` | fields of soil columns: tiles that take memory once touched, mass in whole units, ruts and loose soil; see [Soil that stays changed](../vehicle/soil.md) |

## Workspace members

```toml
[workspace]
resolver = "2"
members = [
    "examples",
    "crates/molla-core",
    "crates/molla-math",
    "crates/molla-storage",
    "crates/molla-compute",
    "crates/molla-sim",
    "crates/molla-optim",
    "crates/molla-actuators",
    "crates/molla-kernels",
    "crates/molla-sensors",
    "crates/molla-geometry",
    "crates/molla-solvers",
    "crates/molla-autograd",
    "crates/molla-fem",
    "crates/molla-compute-primitives",
    "crates/molla-terrain",
    "crates/molla-vehicle",
    "crates/molla",
]
exclude = ["xtra"]
```

`exclude = ["xtra"]` keeps cargo out of the read-only reference trees.

## Depending on molla

- **Default features include `gpu`**: the build pulls `wgpu`. Use
  `default-features = false` for the CPU paths only.
- **`russell` is off by default** and enables the pure-Rust dense direct
  solver in `molla::fem`.
- The crate is at `0.0.1`; there are no SemVer guarantees yet.
