# Radar and sonar

Radar and sonar share one echo core (`molla_sensors::echo`). A sensor
samples its beam with ray tubes, casts them through any `SurfaceQuery`
(`RigidRays` on the CPU, `echo::SceneSurfaces` on the GPU sensor scene) and turns each
hit into a complex echo amplitude. The radar and sonar models then build
their own signal from those echoes.

## Echo core

- **Beams** (`echo::beam`): Gaussian, uniform or baffled-piston
  `(2 J1(u) / u)^2` patterns. `ray_grid` lays an even azimuth-elevation grid
  of tubes over the field of view; each tube carries its axes, angular
  extent and one-way gain.
- **Scattering** (`echo::scatter`): per tube, the coherent part is the
  physical-optics integral over the tube's footprint on the surface, with
  the linear phase of a tilted surface and the quadratic phase of a curved
  one (the second fundamental form, from the normals of the neighbouring
  tubes on the same shape), times `sqrt(reflectance) exp(-g/2)` with the
  Ament roughness `g = (4 pi h cos / lambda)^2`. The diffuse part follows
  Lambert's law `sigma0 = mu cos^2` with a hashed random phase, which gives
  fully developed speckle. An echo's amplitude satisfies
  `|a|^2 = gain^2 sigma / (4 pi R^4)` times absorption, with carrier phase
  `exp(-j 4 pi R / lambda)`. An optional mirror bounce adds multipath
  ghosts by the image method.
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

## Tests

```sh
cargo test -p molla-sensors --release --lib echo:: radar::
cargo test -p molla-sensors --release --test echo_radar
make test-gpu P=molla-sensors T=echo_gpu A='--test-threads=1' RUN_WITH=
```

- `echo_radar` checks a smooth sphere and a flat plate against their
  physical-optics cross-sections, Lambert scattering, received power
  against the radar equation, Doppler against `2 v f / c`, and range and
  angle resolution (targets closer than one cell merge, farther ones split).
- `echo_gpu` scans one scene through the GPU sensor scene and through the
  CPU rigid scene and compares the detections.
