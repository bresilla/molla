# Generic sensors (Webots set)

Molla covers every sensor type in the [Webots sensor guide](https://cyberbotics.com/doc/guide/sensors).
The models are engine-agnostic. They read Molla's model, state, sensor scene
and contacts. Anything a physics engine does not know (which way is north,
where the world sits on the planet, where the lights are, which packets were
sent) is a plain input from the host application.

| Webots device | Molla | Inputs from the host |
|---|---|---|
| Accelerometer, Gyro | `ImuSensor` (`accelerometer`, `gyroscope` channels) | mounts |
| InertialUnit | `inertial_unit(&WorldFrame, rotation)` | world up/north |
| Compass | `compass(&WorldFrame, rotation)` | world up/north |
| GPS | `Gps::sample(position, time)` | `WorldFrame`, `GeoReference` (world origin on WGS84) |
| DistanceSensor | `DistanceSensors` (laser, infra-red); sonar is `sonar::SingleBeam` | sensor world poses |
| LightSensor | `LightSensors` | `LightEnvironment` (lights, sky irradiance, up) |
| PositionSensor | `joint_reading(model, state, joint)` | joint index |
| Radar | `radar::Radar` (FMCW MIMO on the echo core, see [Radar and sonar](./radar_sonar.md)) | per-shape echo materials |
| RangeFinder | `range_finder(...)` → `TiledCameraConfig` with the depth channel only | — |
| Receiver (and Emitter) | `RadioMedium` | queued packets, endpoint poses, line of sight |
| TouchSensor | `SensorRig` touch and contact sensors | `WorldReadout` contacts with forces |
| Camera | `TiledCamera`, `CameraBatch` | — |
| Recognition | `recognize(...)` over a camera's shape-index and depth channels | shape → object mapping |
| Lidar | `LidarBatch` | — |

## Frames and conventions

- **`WorldFrame`** names the world's up and north axes. East completes the
  right-handed east-north-up basis. Constants cover Z-up/+Y-north
  (REP-103) and Y-up/−Z-north.
- **`GeoReference`** places the world origin on the WGS84 ellipsoid. World
  positions are treated as east-north-up offsets in the local tangent plane
  there. `enu_to_geodetic` and `geodetic_to_enu` convert exactly through ECEF,
  round-tripping to below a micrometre over kilometres.
- **GPS** reports the geodetic fix, the east-north-up position, and velocity by
  finite difference between fixes (a real receiver's speed); `reset` forgets
  the previous fix.
- **Compass** returns north in sensor axes and the clockwise heading of the
  sensor's +X.
- **InertialUnit** returns the sensor's rotation in east-north-up and its
  roll/pitch/yaw (yaw zero facing east, counter-clockwise positive).
- **Distance sensors** look along +X:
  - Rays are the axis plus a ring at half the aperture (`cone_rays`).
  - A laser reports the axis ray and infra-red the
    Gaussian-weighted mean, where misses count as the maximum range.
  - A lookup table maps distance to the output value.
- **Light sensors** face +X:
  - Each source adds its irradiance times the cosine to the sensor normal,
    when a shadow ray finds it unblocked. Directional sources are given as
    W/m² facing the light; point sources as W/sr.
  - The sky adds `sky · (1 + n·up) / 2`.
- **Radar** looks along +X and is described in [Radar and sonar](./radar_sonar.md).
- **Position sensor** reads the first coordinate and degree of freedom of a
  joint from host-resident state.
- **Touch sensor** sums contact forces on its body:
  - bumper: touching;
  - force: magnitude;
  - force-3d: the force in sensor axes.
- **Radio:**
  - Radio reaches receivers on a matching channel (`ALL_CHANNELS` matches
    any) within both ranges.
  - Infra-red also needs each end inside the other's aperture and a clear line
    of sight, which the host answers.
  - Serial ignores distance.
  - Deliveries carry inverse-square signal strength and the direction to the
    emitter in receiver axes.
- **Recognition** groups pixels by host-given object id and reports each
  object's pixel count, image box, mean visible point and visible extent, in
  camera axes (−Z forward, +Y up).

## Ray queries

Distance and light sensors cast through a `RayQuery`: a batch of
rays in, the nearest hit distance and body of each out.

- `new(engine, …)` and `update(engine, scene, state, …)` cast on the GPU
  sensor scene through `SceneRays`. Each update waits for the device, so on a
  device shared with a renderer it also waits for queued frames.
- `host(…)` and `update_with(query, …)` take any `RayQuery`:
  - `RigidRays` casts on a live `RigidScene` on the CPU. Keep its
    `CpuRaycaster` between updates so prepared collider geometry is reused.
  - A host with its own physics engine can answer the rays itself.

These sensors cast a few rays each, so the CPU query is the cheaper choice
beside a renderer. Both paths share one reduction.

Each sensor has a world, which follows the [world rule](scene.md#worlds):

- By default the world is the world of `mount`, the body the sensor rides on,
  taken from the query (`RayQuery::body_world`).
- `world: Some(w)` overrides it, and -1 sees every world.
- An unmounted sensor sees every world.
- `DistanceSpec` and `LightSpec` carry `mount` and `world`.

All the rays of one update go out through `RayQuery::cast_each`, which takes one
filter per ray: one device cast on `SceneRays`, and a filter per ray on
`RigidRays`. A query that overrides only `cast_filtered` gets one cast per
distinct filter. The CPU runtime `RigidScene` holds world 0 only.

Noise models remain outside this layer (see `SENSORS.md` S10).

## Tests

- `environment`, `touch`, `radio` and `recognition` unit tests run without a
  GPU:

  ```sh
  make test APP_TARGET='-p molla-sensors --no-default-features --lib'
  ```

- `ray_sensors::tests::host_ray_queries_drive_the_sensor_models` runs the
  distance and light models on a CPU `RigidRays` query (no adapter
  needed):

  ```sh
  make test APP_TARGET='-p molla-sensors --features gpu --lib ray_sensors'
  ```

- `sensor_generic_gpu` checks distance, light and joint readings on a
  Z-up scene whose answers follow from its geometry. It includes an infra-red
  cone that sees the ground before the wall and a sensor
  under an overhang:

  ```sh
  make test-gpu P=molla-sensors T=sensor_generic_gpu A='--test-threads=1'
  ```

- `sensor_generic_world_gpu` mounts distance and light sensors on bodies of
  four overlapping worlds. Each world has its own wall, roof and screen, and
  the ground and a far wall are shared. Each sensor reads only its world, equal
  to a CPU scene that holds nothing else. World -1 and the overrides read what
  their worlds hold:

  ```sh
  make test-gpu P=molla-sensors T=sensor_generic_world_gpu A='--test-threads=1'
  ```
