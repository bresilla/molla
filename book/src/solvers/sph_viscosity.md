# SPH viscosity

The fluid's viscosity is `SphConfig::viscosity`, a kinematic viscosity `nu` in m²/s (water 1e-6). Walls and coupled bodies have their own, `boundary_viscosity`, where 0 means free slip. Both solvers use them; only WCSPH adds artificial viscosity on top.

## The term

Each fluid pair adds

```text
a_i += 2 nu (m / rho_ij) (x_ij . grad W_ij) / (|x_ij|² + 0.01 h²) v_ij
```

with `rho_ij` the mean of the two densities, `x_ij = x_i - x_j` and `v_ij = v_i - v_j`. A boundary sample `b` with volume `psi_b / rho_0` adds the same with `boundary_viscosity`, its own volume and `rho_i`, and the body takes the reaction.

- The pair factor is the same for `i` and `j` and `v_ij` changes sign, so the pair forces cancel and the fluid's linear momentum is exact.
- The term uses the kernel's second moment only. On a cubic lattice that moment is the same along every axis, so shear, stretch and a Taylor–Green vortex all get the Laplacian within 1.3 % at `h` equal to the spacing.
- The other common form puts `v_ij . x_ij` along `grad W`. It uses the fourth moment, which a cubic lattice does not keep isotropic: it reads 0.71 of the Laplacian for shear, 1.22 for stretch and 1.47 for Taylor–Green.

## Walls

A wall has one layer of samples, 0.6 spacings inside its surface. A fluid particle near it sees the samples where it would otherwise see fluid particles beyond the wall. No-slip means those missing particles move at the mirrored velocity `2 v_b - v_i`, so each sample's pair term is taken with twice the relative velocity:

```text
a_i += 4 nu_b (psi_b / rho_i) (x_ib . grad W_ib) / (|x_ib|² + 0.01 h²) (v_i - v_b)
```

For a body sample, `v_b` is the body's velocity at the surface, not at the sample: the rigid motion carried from the sample along the pair to the surface, `v_s + omega × (0.6 h x_ib / |x_ib|)`. A wall sample uses its own velocity. The pair crosses the surface at `0.6 h / cos theta` from the sample when it meets the surface at an angle `theta`, so an oblique pair sees a surface speed short by `omega 0.6 h (1 - cos theta)`. For the first fluid layer, the kernel-weighted mean of `1 - cos theta` is 0.144, so a turning body of radius `R` drags its fluid about `0.087 h / R` too slowly: 0.9 % at ten spacings, 2.9 % at three.

The body gets the opposite of `m_i a_i` from every sample, so fluid and body together keep their linear momentum. The viscous pair force points along `v_i - v_b` and not along `x_ib`, so it is not central. The fluid particle feels it at `x_i` and the body at the sample, `x_ib` away, so each sample also hands its body the couple `sum (x_i - x_b) × f_b` of its pairs, and fluid and body together keep their angular momentum. Without the couple, a cylinder ten spacings in radius would read about 11 % less torque than it gives the fluid.

- For a steady linear shear over a flat wall, the first fluid layer needs 1.94 times the plain sample term to stay steady (lattice sum, cubic spline). The mirror gives 2. The second layer is beyond the samples' reach, and its fluid neighbourhood is complete up to the kernel's edge, so it needs nothing from the wall.
- The mirror with a factor of two is the equal-distance case of Morris, Fox and Zhu (1997), who scale the extrapolated velocity by the ratio of the sample's and the particle's distances to the wall.

## Free surfaces

A rigid rotation `v = omega × x` has no Laplacian, and in a full neighbourhood the pair terms cancel for it. At a free surface the neighbourhood is one-sided, so they do not. A surface particle with outward normal `n` gets

```text
a ≈ -1.4 (nu / h) omega × n
```

for the cubic spline, against its own motion. A free, rigidly spinning ball of radius `R` therefore spins down at a rate of about `7 nu / R²`, where it should keep its spin. That is a time constant of about 1400 s for water at `R` = 0.1 m, and 0.14 s at `nu` = 1e-2.

## Step size

The term is explicit. A step is stable for `dt <= 0.125 h² / nu`, with `nu` the larger of the two viscosities. `SphConfig::viscous_dt` returns that bound. `step`, `step_n`, `step_fsi` and `step_coupled` refuse a longer step by name and do not substep it.

## WCSPH artificial viscosity

`wcsph_artificial_viscosity` (`alpha`) is WCSPH's stabiliser. Approaching pairs get Monaghan's term at the Tait sound speed `c`. It thickens the fluid to about `alpha c h / 20`:

| spacing | measured | `alpha c h / 20` |
|---|---|---|
| 10 mm | 2.16e-3 m²/s | 2.34e-3 m²/s |
| 5 mm | 1.26e-3 m²/s | 1.17e-3 m²/s |

These are Taylor–Green decays in the water preset (`alpha` 0.25, `c` 18.7 m/s). DFSPH has no sound speed and ignores `alpha`.

## Measured

GPU, DFSPH, cubic spline with `h` equal to the spacing. The Taylor–Green vortex fills a free-slip box 0.1 m wide, 40 particles across; the Couette annulus runs from 0.05 to 0.1 m, ten particles across the gap, and the torque is read on the middle third of the inner cylinder.

| test | result |
|---|---|
| Taylor–Green, `nu` 1e-3 | decays as `nu` 9.16e-4 (−8.4 %), 1.9 % off-mode |
| Taylor–Green, `nu` 1e-3, half the step | [TBD, predicted within 1 % of the above] |
| Taylor–Green, `nu` 1e-2, same `nu t` | [TBD: near 0 % if the loss is a fixed-size noise, near −8 % if it is the operator] |
| Taylor–Green, `nu` 1e-3, `h` 1.5 spacings, same step and tolerance | [TBD, predicted −1.7 to −3.7 % if it is the operator, from (spacing / h)^2 to ^4 on −8.4 %; −6.5 % or worse rules that out; between −3.7 and −6.5 % neither, and the cause stays open] |
| Couette, `nu` 1e-2 | torque [TBD, predicted −1 %, was −16.0 %], profile [TBD, predicted 5.5–6 %, was 7.8 %] |
| Couette, `nu` 1e-3 | torque [TBD, predicted −12 %, was −25.4 %], profile [TBD, predicted 5.5–6 %, was 7.7 %] |
| Couette, `nu` 1e-2, body velocity at the sample | torque [TBD, predicted about 5 % below the fixed form] |
| Momentum, turning box in sparse water | [TBD, predicted below 1e-5 of the fluid's gain, driven and free, about the centre and a far corner; without the couple 10–20 % off] |

The vortex test allows 10 %; the deficit it measures is [TBD: its cause from the runs above]. With `h` equal to the spacing, the size is expected to stay about the same at a finer spacing: Quinlan, Basa and Lastiwka (2006) show that an SPH operator's error at a fixed ratio of spacing to `h` falls only to a limit that does not depend on `h`, and falls further only as `h` grows against the spacing. That has not been measured here.

## Tests

| command | what it checks |
|---|---|
| `cargo test -p molla-solvers --lib sph_oracle` | the pair term is the Laplacian for shear, stretch and Taylor–Green; a wall holds a linear shear; fluid moving with a spinning wall's surface feels no viscous force; fluid and wall keep their linear momentum, and with the couples their angular momentum |
| `make test-sph-viscosity-gpu` | vortex decay at `nu`, Couette torque and profile at two viscosities, the momentum a turning box passes to the fluid in `step_fsi` and `step_coupled`, the refusal past the step limit |

## Position shift

With `DfsphSettings::position_shift`, a DFSPH step follows Cornelis, Bender, Gissler, Ihmsen and Teschner (2018), Algorithm 1:

1. The non-pressure forces give `v*`.
2. The divergence solve makes `v*` divergence-free, giving `v0`; its pressure acts on the boundary as before.
3. The density solve corrects the density the particles would reach on `v0`.
4. Its pressure moves the particles by `dt² a` and does not change their velocities.
5. Each velocity is resampled at the moved position: `v = v0 + (grad v0) dt² a`, with the gradient taken over the fluid neighbours before the move.

The density pressure has no reaction on walls or bodies, because it gives the fluid no momentum.

`step`, `step_n` and `step_fsi` take the setting. `step_coupled` refuses it by name for now, so coupled scenes run without it.
