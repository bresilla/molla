# molla-vehicle overview

`crates/molla-vehicle` holds the models of wheeled and tracked machines: tyres,
drivelines, track contact laws, soft soil and terrain queries. It depends only
on `molla-math` and is re-exported through the facade as `molla::vehicle`.
`molla-solvers` puts these models on `RigidWorld`.

## Subsystems

| Module | What it provides |
|--------|------------------|
| `tire` | The `TireModel` interface with Magic Formula 6.1 (`MagicFormula`, `MfCoefficients`) and the analytic brush model (`BrushTire`: adhesion along the stiffness-weighted slip, sliding friction along the slip velocity), relaxation-length transient slip (`TireTransient`), rolling resistance, and the wheel-ground force element `wheel_ground_wrench` |
| `real_tire` | The patch brush: inflation pressure and carcass stiffness set the contact patch, and each tread cell is a bristle with static and sliding friction |
| `driveline` | Engine torque curve with a governor droop, a `Coupling` that is either an automatic clutch or a torque converter with lock-up, gearbox, open, locked and limited-slip differentials (`DiffNode`), ABS and Ackermann geometry |
| `track` | `TrackMaterial` (anisotropic Coulomb friction and the load-based normal support law `support`) and `TrackMotor` (torque and power caps) |
| `soil` | `BekkerSoil` (Bekker-Wong pressure-sinkage, Janosi-Hanamoto shear, elastic unloading stiffness and damping; `dry_sand()` and `loam()`) and `SoilColumn`, the loading state of one soil column |
| `terrain` | `FlatTerrain`, `HeightfieldTerrain`, SDF and triangle-mesh terrain queries; granular soil is `molla-granular` |
| `soil_state` | World-tile coordinates and bounded soil residency metadata |

## On RigidWorld (`molla-solvers`)

| Module | What it does |
|--------|--------------|
| `wheel_forces` | `WheelDesc` / `WheelForces`: tyre force elements on stable body handles, with relaxed transient slip |
| `vehicle` | A wheeled machine: the driveline is solved on every world substep against that substep's tyre torque |
| `track_forces` | `TrackDesc` / `TrackForces`: belt contacts and sprocket servos solved together by backward Euler, normal support from the machine load |
| `tracked` | `TrackedVehicle`: skid steer through a steering drive and a differential |
| `soil` | `SoilForces`: a soil contact model on a heightfield. Ball, cuboid and cylinder footprints press grid columns by Bekker pressure, shear them by Janosi-Hanamoto and leave plastic ruts; belt footprints react on their sprocket |
| `tire_gpu` | Batched steady-state brush and Magic Formula 6.1 evaluation on the GPU, in `f32` |

Call `SoilForces::apply` and `TrackedVehicle::drive` (or `WheelForces`) from
the force callback of `RigidWorld::step_with_forces`. A soil footprint is a
collider with `memberships = 0` that only the soil sees.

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

## Testing

```bash
make test-vehicles       # molla-vehicle unit tests, vehicle, wheel_forces, track_forces, tracked, soil
make test-vehicles-gpu   # tire_gpu against the CPU models
```

The soil tests check static plate and rigid-wheel sinkage against Bekker's
closed forms, the towed wheel's drag against compaction resistance, and belt
drawbar pull over slip against Janosi-Hanamoto.

## Known gaps

- **Parked creep at standstill.** A car held on a 10 degree slope by
  stiff position motors (1e7 N m/rad) creeps downhill at about 1.5 um/s on the
  GPU rigid runtime, and settles 1.26 mm further downhill than on the CPU. On the
  CPU it moves 0.06 um between 1.2 and 2.5 s after launch.
  - Cause: a sign relay in the wheel law at standstill. The longitudinal
    velocity changes sign every substep, the slip handed to the tyre model
    flips with it, and the brush force differs by about 20.8 N between braking
    and driving slip of the same size. The chassis is pushed back across v = 0
    each substep, a limit cycle at the substep rate.
  - The standstill slip transport rectifies that cycle into a slow creep; the
    GPU runtime's larger jitter makes it larger there.
  - `make test-vehicles-gpu` checks the device pass against the host law on the
    same runtime, not against a creep bound.
