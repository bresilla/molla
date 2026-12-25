# LiDAR

One LiDAR implementation serves every use. `LidarScan` describes a scan, `LidarBatch`
generates, casts and reduces any number of scans on the GPU in one submission, and
`Lidar` is a batch of one that reads the result back as a `Scan`. `cast_host` runs the
same layout on the CPU through any `RayQuery`, for hosts without a GPU.

## Describing a scan

```rust
use molla::sensors::{LidarScan, RangeNoise, ScanMetadata, ScanMotion};
use molla::math::Vec3;

let spinning = ScanMetadata::vlp16(Vec3::new(0.0, 1.8, 0.0), Vec3::X, Vec3::Y);
let scan = LidarScan::grid(7, spinning)
    .with_motion(ScanMotion { linear: Vec3::new(5.0, 0.0, 0.0), angular: Vec3::ZERO })
    .with_noise(RangeNoise::new(0.02, 1));
```

`LidarPattern::Grid(ScanMetadata)` covers rotating multi-beam and solid-state sensors;
`LidarPattern::Aerial(AerialScanMetadata)` fires Halton-distributed nadir pulses over a
footprint. Grid metadata holds:

| Field | Meaning |
|---|---|
| `origin`, `forward`, `up` | world pose of the sensor at the scan start |
| `n_theta`, `theta_range` | rows; zenith from `up`, row 0 first |
| `n_phi`, `phi_range` | columns; azimuth from `forward` towards `up x forward` |
| `beams` | optional per-row table of zenith and azimuth offset, replacing `theta_range` |
| `beam_radius`, `beam_height` | beam origin offset along the encoder azimuth and along `up` |
| `subray_count`, `beam_divergence` | divergent sub-rays per pulse inside a cone |
| `min_distance`, `max_distance` | valid return range |
| `firing`, `scan_time` | firing order (`Columns`, `Sequential`, `Simultaneous`) over one scan |

Presets: `ScanMetadata::spinning(origin, forward, up, channels, columns, (low, high),
rate_hz)`, `ScanMetadata::vlp16` (16 channels from -15 to +15 degrees, 1800 columns at
10 Hz) and `ScanMetadata::solid_state(origin, forward, up, rows, columns, hfov, vfov,
scan_time)`.

## Motion during a scan

Every pulse has a firing time: `Columns` fires column `c` of `n` at `scan_time * c / n`,
`Sequential` fires pulse `p` of `N` at `scan_time * p / N`, `Simultaneous` fires all at
zero. With `ScanMotion { linear, angular }` the sensor moves during the scan: pulse
origins advance by `linear * t` and the frame turns by `angular * t` (an axis-angle
vector), so a scan taken from a moving vehicle shows the rolling-shutter skew of a real
spinning sensor. Firing times are an output channel. Without motion every pulse fires
from the scan pose.

## Returns, intensity and noise

Each pulse reduces its sub-rays into three echoes: nearest (`first`), farthest (`last`)
and brightest (`strongest`), plus the count of valid sub-rays. Ties pick the first
sub-ray for nearest and strongest and the last for farthest. A sub-ray is valid when it
hits inside `(min_distance, max_distance)`; others read as misses.

Return intensity per sub-ray is `luminance(shape colour) * |cos incidence| *
exp(-attenuation * range)`, with `LidarScan::attenuation` defaulting to 0.004 per metre.
`RangeNoise` adds seeded Gaussian range noise along each ray, the same sequence on the
GPU and in `cast_host`; points move with the noisy range.

## One scan: `Lidar`

```rust
let mut lidar = Lidar::new(&engine, scan.ray_count()?)?;
let out = lidar.cast_scene(&engine, &scene, &state, &scan)?;
for pulse in 0..out.pulse_count() {
    if let Some(hit) = out.first_hit(pulse) {
        let fired = out.times[pulse as usize];
    }
}
```

`Scan` holds per-ray `origins`, `directions`, `hits` and `intensity`, and per-pulse
`times`, `first`, `last`, `strongest` (ray indices) and `echoes`. Accessors:
`pulse(row, col)`, `hit_at(row, col)`, `sub_hits(pulse)`, `first_hit`, `last_hit`,
`strongest_hit`, `pulse_origin`, `pulse_direction`, `hit_count`, `subray_hit_count`.
`cast` runs on a raw model, `cast_scene` on an [owned sensor scene](./scene.md).

## Many scans: `LidarBatch`

```rust
let mut pipeline = LidarBatch::new(&engine, 16, 100_000)?;
let batch = pipeline.dispatch_scene(&engine, &scene, &state, &[front, rear])?;
```

A scan of `with_world(w)` sees world `w` and shared shapes, so scans of overlapping
worlds share one batch; see [worlds](scene.md#worlds). A scan of `with_exclude(body)`
skips that body's shapes, such as the link carrying the sensor, and
`LidarBatch::set_view_mask` hides shapes by sensor mask for every scan of the batch; see
[excluded bodies and sensor masks](scene.md#excluded-bodies-and-sensor-masks).

Scans occupy contiguous ray and pulse slices in input order (`batch.scans`). Grid pulses
are `row * n_phi + col`, aerial pulses are Halton indices; sub-rays are contiguous
inside a pulse with the central ray first. Misses read distance -1, shape -1, point
zero, normal +Y. Invalid owned-scene poses keep distance and shape -2 and selections -2
with zero count.

`encode_scene(batch, engine, scene, state, scans, pool, stamp)` writes into leased
output slots of a `SensorCommandBatch`, so several producers and the cloud processor
share one submission. Channels:

| Channel | Type | Active range |
|---|---|---|
| 0, 1 | `Vec3` origin, unit direction | rays |
| 2, 3 | `Real` distance, `i32` shape | rays |
| 4, 5 | `Vec3` point, normal | rays |
| 6, 7, 8 | `i32` first, `i32` last, `u32` echo count | pulses |
| 9 | `Real` firing time | pulses |
| 10 | `Real` intensity | rays |
| 11 | `i32` strongest | pulses |

A slot reserves `96 * max_rays` bytes. Each scan uploads a 176-byte descriptor plus
8 bytes per beam-table row.

## Budgets

`LidarBatchLimits { ray_limits, max_storage_bytes, max_beams }` bounds the retained
arrays before allocation; `LidarBatchStorage::for_capacity(max_scans, max_rays,
max_beams)` reports the estimate. Capacity is 1 to 1024 scans, at most 1024 sub-rays
per pulse and `max_beams` beam-table rows per batch (4096 by default).

## Verification

```sh
make test-gpu P=molla-sensors T=lidar_truth_gpu A='--test-threads=1'
make test-gpu P=molla-sensors T=lidar_pipeline_gpu A='--test-threads=1'
make test-gpu P=molla-sensors T=sensor_lidar_direct_gpu A='--test-threads=1'
```

`lidar_truth_gpu` checks rangefinder rays against analytic plane and sphere distances
and normals, a VLP-16 room scan against the wall planes (noise-free residual and the
seeded noise standard deviation), rolling-shutter displacement equal to velocity times
firing time, intensity against the albedo, incidence and attenuation formula, echo
selection on a beam split across two surfaces, and the CPU host layout with CPU rays
against the GPU scan of the same rigid scene.
