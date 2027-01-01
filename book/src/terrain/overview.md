# molla-terrain overview

`crates/molla-terrain` (re-exported as `molla::terrain`) holds the ground under
wheels, tracks and tools. It depends only on `molla-math` and knows no machines;
`molla-vehicle` and `molla-solvers` ask it.

| Module | Contents |
|---|---|
| `query` | the `Terrain` interface (height, normal, friction, surface velocity, sinkage) with `FlatTerrain`, `HeightfieldTerrain`, `TriangleMeshTerrain` and `SdfTerrain` |
| `soil` | `BekkerSoil` (Bekker-Wong pressure-sinkage, Janosi-Hanamoto shear, elastic unloading stiffness and damping; `dry_sand()` and `loam()`) and `SoilColumn`, the loading state of one soil column |
| `soil_state` | World-tile coordinates and bounded soil residency metadata |

The forces of soft soil on wheels and tracks are worked out in
`molla_solvers::soil`; see [the molla-vehicle chapter](../vehicle/overview.md).
Soil made of grains is `molla-granular`; see
[Granular media](../solvers/granular.md).

Run `make test-terrain`.
