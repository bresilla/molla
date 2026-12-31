# molla-vehicle overview

`crates/molla-vehicle` holds the models of wheeled and tracked machines: tyres,
drivelines, track contact laws, soft soil and terrain queries. It depends only
on `molla-math` and is re-exported through the facade as `molla::vehicle`.
`molla-solvers` puts these models on `RigidWorld`.

## Subsystems

| Module | What it provides |
|--------|------------------|
| `tire` | The `TireModel` interface with Magic Formula 6.1 (`MagicFormula`, `MfCoefficients`) and the analytic brush model (`BrushTire`: adhesion along the stiffness-weighted slip, sliding friction along the slip velocity), relaxation-length transient slip (`TireTransient`), rolling resistance, and the wheel-ground force element `wheel_ground_wrench`, whose forces below the low-speed threshold blend toward the mean of both slip directions so that they are continuous at rest |
| `real_tire` | The patch brush: inflation pressure and carcass stiffness set the contact patch, and each tread cell is a bristle with static and sliding friction |
| `driveline` | Engine torque curve with a governor droop, a `Coupling` that is an automatic clutch, a powershift with two overlapping clutches or a torque converter with lock-up, gearbox, open, locked and limited-slip differentials (`DiffNode`) whose outputs may carry a gear of their own, ABS and Ackermann geometry |
| `track` | `TrackMaterial` (anisotropic Coulomb friction and the load-based normal support law `support`) and `TrackMotor` (torque and power caps) |
| `soil` | `BekkerSoil` (Bekker-Wong pressure-sinkage, Janosi-Hanamoto shear, elastic unloading stiffness and damping; `dry_sand()` and `loam()`) and `SoilColumn`, the loading state of one soil column |
| `terrain` | `FlatTerrain`, `HeightfieldTerrain`, SDF and triangle-mesh terrain queries; granular soil is `molla-granular` |
| `soil_state` | World-tile coordinates and bounded soil residency metadata |

Turning gears lose a share of the power that passes, in either direction. Below 2 rad/s at their
input the loss fades, and gears that stand still pass on the full torque. A real gearbox can hold
back a little torque at standstill through friction between its teeth; molla leaves that out.

## On RigidWorld (`molla-solvers`)

| Module | What it does |
|--------|--------------|
| `wheel_forces` | `WheelDesc` / `WheelForces`: tyre force elements on stable body handles, with relaxed transient slip |
| `vehicle` | A wheeled machine: the driveline is solved on every world substep against that substep's tyre torque |
| `suspension` | Wheel suspensions from bodies and joints: see [Suspension](./suspension.md) |
| `track_forces` | `TrackDesc` / `TrackForces`: belt contacts (normal support from the machine load, damped while closing, and the friction ellipse) and sprocket servos solved together by backward Euler; the generic contact solve skips the contacts the law owns |
| `tracked` | `TrackedVehicle`: skid steer through a steering drive and a differential |
| `soil` | `SoilForces`: a soil contact model on a heightfield. Ball, cuboid and cylinder footprints press grid columns by Bekker pressure, shear them by Janosi-Hanamoto and leave plastic ruts; belt footprints react on their sprocket. Shoulders, slipping slopes and deeper later passes: see [Soil that stays changed](./soil.md) |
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
make test-vehicles       # molla-vehicle unit tests, vehicle, wheel_forces, track_forces, tracked, soil, molla-terrain
make test-vehicles-gpu   # tire_gpu against the CPU models
```

The soil tests check static plate and rigid-wheel sinkage against Bekker's
closed forms, the towed wheel's drag against compaction resistance, and belt
drawbar pull over slip against Janosi-Hanamoto.

## Known gaps

- **Held car rings on the GPU runtime.** A car held on a 10 degree slope by
  stiff position motors (1e7 N m/rad) at 4 substeps of 1/60 s settles on the
  CPU to 1.9e-10 m/s within 3 s, 2.25 mm downhill of launch. On the GPU rigid
  runtime the same car oscillates downhill and back and decays slowly: chassis
  speed 2.1e-2 m/s at 0.5 s, 2.1e-4 m/s at 2.5 s and 1.0e-4 m/s at 3 s, about
  5.27 mm downhill of launch.
  - Mechanism: the held wheels' response to the hold motor on the GPU
    Featherstone runtime. In the first frame they turn at 4.9e-2 rad/s against
    2.2e-4 rad/s on the CPU under a smaller tyre force (98 N against 145 N).
  - Not the wheel law: the device pass and the host law on the GPU runtime give
    the same trajectory within 1e-7 m.
  - Not f32 position quantization: the car at the origin and at y = 6.5,
    z = -27 m gives the same speeds and displacement.
  - Not rigid-contact friction: the car touches the ground through the wheel
    law only, with no rigid contact pairs.
  - `make test-vehicles-gpu` checks the device pass against the host law on the
    same runtime, not against a settling bound.

## Locked wheels in a rigid world

`Differential` shares a torque between two wheels whose speeds are known. In a `RigidWorld` it cannot hold
two wheels at one speed by itself: `set_joint_equality` lets one joint follow another, but the leading
joint feels no force from it. A real lock would have to push back on the leader. Until the library has
such a coupling, `twist_climb` holds both wheels on one speed with their motors, reads the torques that
this takes, and tries the step again until they add up to the torque of the axle.
