# Radar and sonar

Radar and sonar share one echo core (`molla_sensors::echo`). A sensor
samples its beam with ray tubes, casts them through any `SurfaceQuery`
(`RigidRays` on the CPU, `echo::SceneSurfaces` on the GPU sensor scene)
and turns each hit into a complex echo amplitude. The radar and sonar
models then build their own signal from those echoes.

## Echo core

- **Beams** (`echo::beam`): Gaussian, uniform or baffled-piston
  `(2 J1(u) / u)^2` patterns. `ray_grid` lays an even azimuth-elevation
  grid of tubes over the field of view. Each tube carries its axes, its
  angular extent, its one-way gain and the gain's change across the tube,
  so the weight is continuous from tube to tube.
- **Scattering** (`echo::scatter`): per tube, the coherent part is the
  physical-optics integral over the tube's footprint on the surface. Its
  phase has the linear term of a tilted surface, the quadratic term of a
  curved one (the second fundamental form, from the normals of the
  neighbouring tubes on the same shape) and the quadratic term of the
  spherical wavefront. It is weighted by `sqrt(reflectance) exp(-g/2)`
  with the Ament roughness `g = (4 pi h cos / lambda)^2`.
  - The diffuse part follows Lambert's law `sigma0 = mu cos^2`, summed over
    a lattice of surface patches (`echo::patch`), each with a random phase
    hashed from the sensor's seed, the shape and the patch.
    - The lattice lies in body coordinates, about one patch per range cell of
      a tube, its width a power of two in metres. Static shapes and
      deformable layers use world coordinates.
    - Each patch adds the phase of its own path length, so a still scene
      repeats bit for bit, the echo of a rigid target turns by `-4 pi dR /
      lambda` as its range changes, and the speckle of a target `D` wide fades
      as the view turns by `lambda / (2 D)`.
    - The mean power is Lambert's and the power is exponentially distributed
      over places and seeds: fully developed speckle.
    - The pattern is drawn anew where the width steps to the next power of two.
  - An echo's amplitude satisfies `|a|^2 = gain^2 sigma / (4 pi R^4)` times
    absorption, with carrier phase `exp(-j 4 pi R / lambda)`.
  - Each echo also carries its diffuse part, its first moment in range and
    its spread in range.
  - With `cell_spread` set, a footprint is split into range cells no wider
    than that, each with its own exact sub-integral. A footprint that would need
    more than 64 cells along an edge keeps wider ones, which the sonars split by
    a hash of the ray, so the speckle there still depends on the ray grid.
  - An optional mirror bounce adds multipath ghosts by the image method.
- **Materials** (`echo::material`): `EchoMaterial { reflectance, roughness,
  diffuse }`, set per shape in `EchoSurfaces`, with one entry for every
  shape id past the model's shapes (particles, cloth, soft bodies).
  `MaterialClass` derives defaults from ITU-R P.2040 permittivity (Fresnel
  reflectance at the radar frequency) or acoustic impedance
  (`((Z - Z0) / (Z + Z0))^2`).
- **Media** (`echo::medium`): radio, air (speed from temperature, ISO
  9613-1 absorption) and water (Mackenzie sound speed, Francois-Garrison
  absorption).

## Radar

`radar::Radar` is an FMCW MIMO radar looking along +X (left +Y, up +Z).
`RadarSpec` sets carrier, bandwidth, chirp time, samples, chirps, the
virtual array, antenna gain, noise figure, beam and ray grid. Each frame:

1. Echoes are spread with multilinear weights onto a lattice of point
   scatterers (quarter range and velocity bins, eighth angle cells).
2. The scatterers become a range-Doppler cube per virtual channel, either
   rendered with the window's exact tone response or, with `raw`,
   synthesized as IF samples and transformed with an FFT. All phases refer
   to the centre of each aperture.
3. Thermal noise `k T F f_s` is added.
4. A 2-D cell-averaging CFAR finds peaks in the channel-averaged power map.
5. In every detected cell, CLEAN picks angle peaks off the beamformed
   spectrum and RELAX sweeps refine all of them together.

A `RadarDetection` carries range, azimuth, elevation, radial velocity
(positive receding), RCS from the range equation, SNR and power. A
`RadarFrame` also holds the echoes, the range-Doppler map and, with `raw`,
the ADC cube. Resolutions follow the waveform: `c / 2B` in range,
`lambda / (2 M T_c)` in velocity and `2 / N` in direction cosine.

## Sonar

Echo levels follow the active sonar equation `EL = SL - 2 TL + TS`, read
as `SL + 10 log |sum a|^2` from the echo amplitudes. The matched filter
of a burst of `n` cycles is a triangle of half-width `c n / 2f` in
apparent range. Each coherent echo enters it as:

- the triangle `p` at its range;
- `-p'` times its first moment in range;
- the first-order wideband term `p' / (2 j k)` of a physical-optics echo.

The diffuse part is shared over the footprint's range spread with
independent phases. A sensor that converts time to range with an assumed
sound speed reads ranges scaled by `c_assumed / c`.

- **Single beam** (`sonar::SingleBeam`): an ultrasonic rangefinder
  (`SingleBeamSpec::ultrasonic`: 40 kHz, 16 mm piston, 8 cycles, air, range
  from 343 m/s) or an echo sounder (`SingleBeamSpec::echosounder`: 200 kHz,
  10 degree beam, sea water).
  - The rays cover the piston's main lobe; gains past its first null are
    zero, so side lobes are not modelled.
  - A ping returns the envelope, every threshold crossing with its peak
    range, time and level, and the first return past the blanking range.
  - A smooth wall therefore drops out once its image-source level times
    the two-way pattern falls below the threshold.
  - The ray-tube sum leaves a numerical tail behind a specular echo. For a
    smooth wall at 0.5 to 3 m it stays 42 to 48 dB below the wall's peak.
- **Imaging** (`sonar::ImagingSonar`): a forward-looking fan of receive
  beams (`ImagingSonarSpec::forward_looking`: 900 kHz, 256 beams over 130
  degrees).
  - Each beam is a bundle of tube columns weighted by the vertical pattern.
  - A ping gives a beams by range-bins `SonarImage` of coherent sums, with
    speckle from the surface patches and shadows behind objects.
- **Side scan** (`sonar::SideScan`): two fans looking port and starboard,
  tilted down by the depression angle, giving one line of levels per side
  per ping and a waterfall.

## Many sensors and worlds

`echo::trace_many` traces several sensors with one cast of all their rays,
then one cast of all their mirror bounces. Each ray carries its sensor's
`RayFilter`. The filter excludes the mount body and keeps the shapes of the
mount's world plus the shared ones: static shapes and bodies of world -1. A
sensor with no mount (`BodyId::NONE`) sees every world. Each sensor keeps its
own range limit, so sensor `i` gets exactly the echoes `echo::trace` gives it
alone. Three methods wrap it: `Radar::scan_many`, `SingleBeam::ping_many` and
`ImagingSonar::ping_many`. Each takes one `(pose, mount)` per sensor, and the
mount's world comes from the model's `body_world`.

On the GPU sensor scene this is one ray dispatch for every sensor in every
world, filtered by world on the device, plus the re-casts past excluded
mounts. Size the `Raycaster` for the sum of the sensors' `grid().len()`.
Batched worlds can overlap in space. The CPU `RigidScene` holds world 0 only.

## Tests

```sh
make test-radar-sonar
make test-radar-sonar-gpu
```

The CPU lane runs the `echo::`, `radar::` and `sonar::` unit tests with
`echo_radar` and `echo_sonar`. The GPU lane runs `echo_gpu` and
`sensor_generic_gpu`.

- `echo_radar` checks:
  - a smooth sphere and a flat plate against their physical-optics
    cross-sections, and Lambert scattering;
  - received power against the radar equation;
  - Doppler against `2 v f / c`;
  - range and angle resolution: targets closer than one cell merge and
    farther ones split;
  - that a still scene repeats bit for bit without thermal noise;
  - rough-plate echoes over 900 places: Lambert's mean power, exponentially
    distributed;
  - that speckle turns with range and fades with the angle of view, as the
    aperture's `sinc` gives, and does not depend on the ray grid.
- `echo_sonar` checks:
  - an ultrasonic wall at its range and image-source level;
  - the level of a turned smooth wall against the two-way beam pattern,
    and its dropout past the beam;
  - that only the first echo is reported as `first`;
  - a sphere's echo level against the sonar equation in sea water;
  - travel time against the Mackenzie sound speed;
  - an imaging fan and a side scan of a box on a seabed, with the box
    face, its shadow and speckle statistics;
  - that a smooth wall leaves no envelope tail past its pulse;
  - that pings of a still scene repeat their echoes bit for bit;
  - that sonars pinged together in one batch match each pinged alone, and
    match their world pinged on its own.
- `echo_gpu` checks:
  - one scene scanned through the GPU sensor scene and through the CPU rigid
    scene, comparing the detections;
  - three worlds overlapping at one origin, with a radar behind a bumper on
    each world's mount and one unmounted radar, cast in one batch. Each
    mounted radar sees its own world's target and the shared shapes, never
    another world's. Every frame equals the radar scanned alone, and matches
    a CPU scene that holds only what the radar's world sees.
