# molla-vehicle overview

`crates/molla-vehicle` is the wheeled-vehicle simulation crate: terrain,
tires, suspension, driveline, a lightweight chassis, and the
differentiable system-identification demo. It is deliberately
**dependency-free** (no other workspace crates), and is re-exported
through the facade as `molla::vehicle`. It is also the home of the
`real_tire/` tree — the deformable tetra-FEM tire that the 40-wheel GPU
scaling work builds on. `RigidWorld` drives its tyre models through
`molla::solvers::wheel_forces::{WheelDesc, WheelForces}` (also in
`molla::prelude`).

## Subsystems

| Module | What it provides |
|--------|------------------|
| `terrain` | `FlatTerrain`, `HeightfieldTerrain`, SDF and triangle-mesh terrain, plus the Bekker-pressure-sinkage `DeformableTerrain` and the DEM `GranularBed` (`deformable.rs` / `granular.rs`) |
| `tire` | Force-element tire models: `RigidTire`, `TmSimpleTire`, `Pac89Tire` (diagnostic shape only — molla ships no fitted Magic-Formula source), and the reusable `RealBrushTireModel` |
| `real_tire/` | The deformable tire stack: tetra tire FEM (`TetraTireFem`), brush/bristle traction, cavity pressure, thermal/wear state, parity ledger against the GPU kernels in `molla-kernels`, and the embedded validation rig/report harness |
| `suspension` | Per-corner spring/damper (`force()` from stiffness, damping, max compression). The `SuspensionKind` variants are descriptive labels: kind-driven camber/toe kinematics needs a chassis roll DOF the 3-DOF `Vehicle` does not have |
| `powertrain` | `Engine` (torque curve + redline), `Transmission` (gear ratios + RPM-triggered auto-shift with hysteresis), `Driveline` (FWD/RWD/AWD split), Ackermann steering, and `Vehicle::apply_driver` |
| `vehicle` | The 3-DOF chassis (`pos`/`vel`/`yaw`/`yaw_rate`, semi-implicit Euler) with four `Corner`s carrying wheel spin, steer, and tire state |
| `sysid` | Differentiable-simulation demo: recover tyre-ground friction from an observed trajectory by Gauss-Newton over finite-difference rollouts (`identify_friction`) |

## GPU relationship

The crate itself is host-side; its GPU twins live in `molla-kernels`
(`tire_brush.wgsl`, `tire_fem*.wgsl`, bekker/DEM/thermal/transient tire
kernels) and are validated by the `tire_*` hardware lanes:

```bash
make test-gpu P=molla-kernels T=tire_fem_gpu
make test-gpu P=molla-kernels T=tire_brush_gpu
```

The CPU↔GPU status of each tire lane is recorded in
`real_tire/parity_ledger.rs` and the `TireFemTorqueGpuStatus` /
`TireFemMatrixFreeNewtonGpuStatus` contracts in `molla-kernels`.

### Same-device machine transforms

`RigidWorld::gpu_body_render_view()` borrows the two internal transform buffers,
the active output side, body count and committed world-frame ordinal. WGSL uses
32-byte records: position `vec4<f32>`, then xyzw quaternion `vec4<f32>`. Bodies are
indexed with `world.scene.body_index(handle)`. The public `scene.state()` is a
host mirror, not the source of GPU render bindings.

Retain a bind group for each buffer, verify both buffer identities before each
draw, and select `view.active_side()`. Rebuild bindings and body-indexed geometry
after model replacement. Queue rendering before the next world mutation; these
buffers are live, not frozen snapshots. Scene edits (including controls), device
faults and failed steps invalidate access until a successful step republishes
state. This accessor performs no upload, submission or readback.

## Retained DEM refitting

`TireDemResidentFemTerrainOwner` defaults to rebuilding its Morton ordering every
step. `set_lbvh_rebuild_interval(32)` explicitly reuses that ordering between
rebuilds while refitting every tree bound before contact queries. Refit steps
accumulate forces in current Morton/particle-ID order using complete 32-contact
batches; overflow triggers another batch, not dropped contacts. The ordered
pipeline is prepared lazily and retained with the owner.

Explicit refits update bounds using workgroup-local subtrees of up to 64 leaves
and atomic ancestor expansion. At 50k particles with eight grains per leaf, this
uses two tree dispatches instead of fourteen, without additional tree buffers.
An incremental production comparison reports about 8% lower paired median time
than per-level refitting, but one retained tail spike regresses. Neither this
change nor the earlier force-order repair achieves the real-time target.

`make test-soil-dem-refit RUN_WITH=nixVulkan` runs exact grouped tree/trajectory
and ordered overflow checks alongside the bounded public topology,
lifecycle, resource and original 50k benchmark checks. Two earlier, per-level RTX 4080 packets show
about 41–44% lower paired solver/export time than retained full rebuilding, with
unchanged particle/terrain gates. The resulting median still normalizes to about
31 ms per simulated 60 Hz frame, not the 4 ms target. These are soil-component
results, not tractor/render or physically calibrated acceptance.

## Testing

The crate is CPU-testable with plain `cargo test -p molla-vehicle`.
The suite also hosts the tire validation harness (`real_tire/rig`,
`real_tire/reports`) — structural truth gates (loaded radius, footprint,
pressure distribution, bead drift) and force-shape checks that guard the
tire physics without external measured-data calibration.


## Fully autonomous GPU substep loop (F2)

The tire FEM substep loop runs with zero per-substep host values:
`step_persistent → dispatch_resident(resident-spin) →
step_hub_persistent_with_tread_forces_spinning`. The wheel spin DOF lives
in `hub_state[1].zw` (integrated on-device with the exact
`integrate_spin_dof` formula, soft-sign brake saturator included), and the
feedback shader reads ω from the hub rows. Proven bit-identical to a
host-bridged reference over 96 rolling substeps.

The fused-atlas path scales this to fleets: one dispatch runs the bristle
physics for every tire (`step_resident_atlas_feedback`), the hub-param
bridge folds per-node force rows into each tire's `extf`, and
`hub_reduce_atlas` integrates all hubs (spin DOF included). Measured:
**1.53× realtime for 40 wheels** running the complete loop. A shared fleet
heightfield (`TireFemAtlasTerrain`) adds bilinear terrain sampling — an
all-zero heightfield is bitwise identical to the flat path, and an incline
makes the wheel drift downhill (the tilted contact normal redirects the
bristle reaction, which a flat-ground model cannot produce).

