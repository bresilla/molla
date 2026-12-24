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
  - The diffuse part follows Lambert's law `sigma0 = mu cos^2` with a
    hashed random phase, which gives fully developed speckle.
  - An echo's amplitude satisfies `|a|^2 = gain^2 sigma / (4 pi R^4)` times
    absorption, with carrier phase `exp(-j 4 pi R / lambda)`.
  - Each echo also carries its diffuse part, its first moment in range and
    its spread in range.
  - With `cell_spread` set, a footprint is split into range cells no wider
    than that, each with its own exact sub-integral.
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
- **Imaging** (`sonar::ImagingSonar`): a forward-looking fan of receive
  beams (`ImagingSonarSpec::forward_looking`: 900 kHz, 256 beams over 130
  degrees).
  - Each beam is a bundle of tube columns weighted by the vertical pattern.
  - A ping gives a beams by range-bins `SonarImage` of coherent sums, with
    speckle from the diffuse phases and shadows behind objects.
- **Side scan** (`sonar::SideScan`): two fans looking port and starboard,
  tilted down by the depression angle, giving one line of levels per side
  per ping and a waterfall.

## Tests

```sh
cargo test -p molla-sensors --release --lib -- echo:: radar:: sonar::
cargo test -p molla-sensors --release --test echo_radar --test echo_sonar
make test-gpu P=molla-sensors T=echo_gpu A='--test-threads=1' RUN_WITH=
```

- `echo_radar` checks:
  - a smooth sphere and a flat plate against their physical-optics
    cross-sections, and Lambert scattering;
  - received power against the radar equation;
  - Doppler against `2 v f / c`;
  - range and angle resolution: targets closer than one cell merge and
    farther ones split.
- `echo_sonar` checks:
  - an ultrasonic wall at its range and image-source level;
  - the level of a turned smooth wall against the two-way beam pattern,
    and its dropout past the beam;
  - that only the first echo is reported as `first`;
  - a sphere's echo level against the sonar equation in sea water;
  - travel time against the Mackenzie sound speed;
  - an imaging fan and a side scan of a box on a seabed, with the box
    face, its shadow and speckle statistics.
- `echo_gpu` scans one scene through the GPU sensor scene and through the
  CPU rigid scene and compares the detections.
