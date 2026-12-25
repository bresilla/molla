# Granular media

`molla-granular` (re-exported as `molla::granular`) simulates sand, soil,
gravel and grain on the GPU. The medium is a set of material points advanced
with MLS-MPM and affine (APIC) transfers on a block-sparse background grid.

| Piece | What it does |
|---|---|
| `GranularWorld` | particle and grid buffers, CFL-limited substeps, readback |
| `GranularMaterial` | density, Young's modulus, Poisson ratio, friction angle, optional hardening, cohesion and tensile strength; `dry_sand()` and `damp_sand()` presets |
| `Emitter` | nozzle that seeds jittered layers at a given speed |
| `Collider` | analytic half-space, sphere, box, capsule, cylinder or sampled SDF grid, with Coulomb friction |
| `Body` | collider integrated on the GPU against the grains (`body_update`) |
| `DrivenWheel` | rigid wheel driven at a set forward speed and slip, free to sink under a vertical load |
| `measure` | height fields, heap slope, radial profile and deposit front of a particle set |
| `cpu` | single-threaded host implementation of the GPU substep |

## Constitutive model

Each point carries an elastic deformation gradient. Stress follows Hencky
elasticity; plastic flow is a Drucker-Prager return mapping on the principal
log-strains. A stored volume correction lets separated grains carry no stress
until they touch again. Cohesion shifts the cone into tension, matched to
Mohr-Coulomb in triaxial compression, and a cap on the mean stress bounds how
hard damp sand can be pulled apart.

`YieldSurface::MohrCoulomb` returns onto the Mohr-Coulomb pyramid instead,
with the face and edge returns of de Souza Neto, Peric and Owen
(Computational Methods for Plasticity, 2008, ch. 8) at zero dilatancy. A
material that keeps its volume while it flows fails in plane strain at
`atan(sin(phi))`, not `phi` (Davis 1968, Theories of plasticity and the
failure of soil masses), and the pyramid's heaps stand near that lower
angle. Pick it where shear should follow a non-dilatant Mohr-Coulomb material,
as in comparisons with zero-dilatancy plasticity solutions; keep the cone
where heaps, runouts and cuts should stand at `phi` and `c`. Poured heaps at
5 mm cells, in degrees:

| friction angle | cone heap | pyramid heap | `atan(sin(phi))` |
|---|---|---|---|
| 22 | 24.7 | 21.1 | 20.5 |
| 33 | 31.3 | 28.8 | 28.6 |
| 40 | 36.1 | 32.3 | 32.7 |

Each face of the domain box is a frictional wall or, with
`GranularConfig::with_mirror`, a mirror plane: zero normal velocity both ways
and a free tangent, so half a symmetric scene runs as the whole.

## Stepping

```rust,ignore
use molla_granular::{Emitter, GranularConfig, GranularMaterial, GranularWorld};

let engine = molla_granular::engine()?;
let cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.6, 0.5]);
let mut sand = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
sand.add_emitter(Emitter::new([0.0, 0.5, 0.0], [0.0, -1.0, 0.0], 0.03, 1.0));
for _ in 0..600 {
    sand.step(1.0 / 60.0)?;
}
let grains = sand.read_particles()?;
```

`step(dt)` splits `dt` into substeps bounded by the CFL number and
`max_substep`, encodes them in chunks of 16 per submit, and returns the
substep count. Colliders and bodies act on grid nodes; `body_load(id)` is the
mean wrench the medium exerted on a body over the last step, with torque
about the collider centre.

## Sparse grid

The grid stores only the 4x4x4 node blocks that particle stencils touch, so
memory follows the grains rather than the domain box: a heap in a 60 m box
takes the same storage as in a 0.8 m one. Each substep hashes the blocks
under the particles into slots, then runs the grid update over the active
slots only. The slot count starts at `block_capacity` and doubles whenever a
step fills more than half of it. Each step first copies the particles to a
checkpoint; a step that outgrows the grid is rolled back to it, the grid
grows, and the step runs again, so only running out of device memory is an
error. `grid_usage()` reports the peak block count, the steps run again and
the bytes held by the grid, the particles and the checkpoint.

## Coupling with `RigidWorld`

`molla::solvers::granular_coupling` (feature `gpu`) links rigid bodies to the
medium. Each `GranularLink` names a body, a collider shape and its pose in the
body frame:

```rust,ignore
use molla::granular::ColliderShape;
use molla::solvers::granular_coupling::{GranularCoupling, GranularLink};

let links = vec![GranularLink::new(wheel, ColliderShape::Cylinder {
    radius: 0.05,
    half_height: 0.0125,
})
.with_friction(0.5)];
let mut coupling = GranularCoupling::new(&rigid, &mut sand, links, 8)?;
coupling.step(&mut rigid, &mut sand, 1.0 / 60.0)?;
let load = coupling.load(0);
```

Per exchange the proxy body takes the rigid body's pose and twist, the medium
advances, and the proxy's mean load is added to the rigid body as a world
wrench about its centre of mass for the same interval, then removed. The
wrench goes through the persistent body force, not a host force callback.

## Tests

| Lane | Checks |
|---|---|
| `make test-granular` | unit tests: plasticity, materials, emitter, colliders, SDF, measures, and the Wong-Reece oracle of the wheel lane |
| `make test-granular-gpu` | GPU against the CPU substep through impact, free fall, resting column, emitter rate and stream path |
| `make test-granular-repose` | angle of repose of a poured heap, on the cone and on the pyramid |
| `make test-granular-collapse` | column collapse runout against Lube et al. |
| `make test-granular-silo` | silo discharge against Beverloo |
| `make test-granular-bodies` | resting box load, penetration against impact energy |
| `make test-granular-wheel` | plate sinkage and wheel loads against a Wong-Reece oracle kept in `tests/wong_reece` |
| `make test-granular-footprint` | a pressed sole leaves its outline and heaves a rim |
| `make test-granular-cohesion` | damp cut stands where dry sand slumps, critical height against Rankine, stamp walls |
| `make test-granular-sparse` | sparse storage follows the grains, grows from one block and redoes outgrown steps |
| `make test-granular-field` | a four-wheel cart ruts a 10 m x 4 m bed of 2M grains; step time and grid memory |
| `make test-granular-agarwal` | wheel C on medium sand at a 5 mm grid against Agarwal et al. 2019: sinkage and torque within 1.5x the error of their MPM at 80 and 130 N; braking drawbar pull, with driven pull printed as a known gap; the change at 2.5 mm |
| `make test-granular-coupling` | rigid box, motor cart, tipping foot and paddle drag on sand |
| `make test-granular-mirror` | half a damp column against a mirror plane matches the whole column, collapsing and stretched |
