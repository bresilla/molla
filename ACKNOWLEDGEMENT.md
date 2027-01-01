# Acknowledgement and References

Molla builds on the algorithms, designs, reference implementations, and tests
of the projects cited below. **ZOZO's Contact Solver (`ppf-contact-solver`) is
the primary source acknowledged by this project**, particularly for its
barrier-based contact and deformable-simulation work.

Molla adapts and extends these ideas in Rust, with GPU implementations written
in WGSL for the `wgpu` runtime and CPU reference implementations. Its data
layouts, numerical methods, precision choices, resource management, and
integration interfaces differ from the upstream projects. These citations
credit that lineage; they do not imply a complete port, equivalent results,
or that Molla links or embeds each upstream engine.

## Attribution policy

Keep this bibliography updated whenever an external paper, implementation,
asset, or technical reference informs new work. Identify what was used and
distinguish conceptual inspiration, dependencies, and copied or adapted
material. Record relevant revisions and preserve all required copyright,
license, and attribution notices. An acknowledgement alone is not permission
to reuse protected material.

## Primary source

### [1] ZOZO's Contact Solver / PPF

**Ando, Ryoichi. (2024). _ZOZO's Contact Solver_ [Software]. ZOZO, Inc.**
[Source repository](https://github.com/st-tech/ppf-contact-solver) ·
[Upstream citation metadata](https://github.com/st-tech/ppf-contact-solver/blob/main/CITATION.cff)

Primary reference for Molla's barrier-Newton contact backend, CCD-constrained
stepping, strain-limiting approach, and contact-rich deformable examples.
Molla's adaptations are in
[`barrier_contact.rs`](crates/molla-solvers/src/barrier_contact.rs),
[`barrier_solver.rs`](crates/molla-solvers/src/barrier_solver.rs), and
[`barrier_newton.rs`](crates/molla-kernels/src/barrier_newton.rs).
The implementation is PPF-inspired, not an exact reproduction of upstream's
material models or stiffness and strain formulations.

**Related paper:** Ando, Ryoichi. (2024). _A Cubic Barrier with
Elasticity-Inclusive Dynamic Stiffness_. ACM Transactions on Graphics, 43(6).
[DOI: 10.1145/3687908](https://doi.org/10.1145/3687908).

## Physics and simulation sources

### [2] NVIDIA PhysX

**NVIDIA Corporation and contributors. _NVIDIA PhysX SDK_ [Software].**
[Source repository](https://github.com/NVIDIA-Omniverse/PhysX)

Reference for rigid-body simulation and constraint/contact solver behavior.
For example, Molla's [`XPBD solver`](crates/molla-solvers/src/xpbd.rs)
explicitly references Newton/PhysX impulse-capping behavior. This citation
credits PhysX as a physics reference, not as an embedded Molla dependency
or a claim that the entire SDK has been ported to WGSL.

### [3] Newton

**The Newton Contributors. (2025). _Newton: GPU-accelerated physics
simulation for robotics and simulation research_ [Software].**
[Source repository](https://github.com/newton-physics/newton) ·
[Upstream citation metadata](https://github.com/newton-physics/newton/blob/main/CITATION.cff)

Newton, developed with contributions from NVIDIA and its collaborators, is
a major source for Molla's simulation architecture, solver organization,
joint conventions, and test fixtures. In particular, Molla's
`Model` / `State` / `Control` / `Contacts` organization follows Newton's
design. See the [architecture introduction](book/src/introduction.md) and
[`oracle_newton.rs`](crates/molla/tests/oracle_newton.rs).

### [4] NVIDIA Warp

**Macklin, Miles. (2022). _Warp: A High-performance Python Framework for GPU
Simulation and Graphics_. NVIDIA GPU Technology Conference (GTC).**
[Source repository](https://github.com/NVIDIA/warp) ·
[Upstream citation metadata](https://github.com/NVIDIA/warp/blob/main/CITATION.cff)

Source for compute-kernel patterns, spatial algebra, simulation examples,
and correctness fixtures adapted to Rust and WGSL. Molla does not require
Warp's Python/CUDA runtime for these implementations. See
[`coloring.rs`](crates/molla-math/src/coloring.rs), reused for disjoint
fiber-constraint dispatch batches,
[`featherstone.rs`](crates/molla-solvers/src/featherstone.rs),
[`oracle_newton.rs`](crates/molla/tests/oracle_newton.rs), and the
[existing lineage notes](book/src/about.md).

### [5] Helios / Helios3D

**Bailey, Brian N., and the Plant Simulation Lab contributors.
_Helios: 3D Plant and Environmental Modeling Framework_ [Software].**
[Source repository](https://github.com/PlantSimulationLab/Helios) ·
[Documentation](https://plantsimulationlab.github.io/Helios/)

Source for terrestrial and aerial LiDAR metadata conventions, point-cloud
records and PTX layout, synthetic annotation interfaces, and solar-position
API organization. Molla adapts these interfaces and conventions to its own
sensor and compute infrastructure. See
[`lidar.rs`](crates/molla-sensors/src/lidar.rs),
[`pointcloud.rs`](crates/molla-sensors/src/pointcloud.rs),
[`dataset.rs`](crates/molla-sensors/src/dataset.rs), and
[`solar.rs`](crates/molla-math/src/solar.rs).
This acknowledgement does not claim that Molla implements Helios's full
plant or environmental modeling suite.

**Related paper:** Bailey, Brian N. (2019). _Helios: A Scalable 3D Plant and
Environmental Biophysical Modeling Framework_. Frontiers in Plant Science,
10, 1185. [DOI: 10.3389/fpls.2019.01185](https://doi.org/10.3389/fpls.2019.01185).

### [6] Project Chrono

**The Project Chrono contributors. _Project Chrono_ [Software].**
[Source repository](https://github.com/projectchrono/chrono) ·
[Project website](https://projectchrono.org/)

Additional reference codebase for multibody, vehicle, deformable-body, and
terrain simulation, available in this development checkout under
`xtra/chrono`. It is credited here as a reference, not as evidence of a
specific port or a linked runtime dependency.

## Additional implementation and interface references

### [7] Webots

**Cyberbotics and contributors. _Webots_ [Software and documentation].**
[Sensor guide](https://cyberbotics.com/doc/guide/sensors) ·
[Actuator guide](https://cyberbotics.com/doc/guide/actuators)

Reference for sensor and actuator coverage and device interfaces. The
relationship is documented in Molla's
[generic sensors](book/src/sensors/generic_sensors.md) and
[device actuators](book/src/actuators/devices.md) chapters.

### [8] Paul Bourke's marching-cubes reference

**Bourke, Paul. _Polygonising a scalar field_ [Technical reference].**
[Reference and tables](https://paulbourke.net/geometry/polygonise/)

The source explicitly credited for the marching-cubes edge and triangle
lookup tables in
[`marching_cubes.rs`](crates/molla-geometry/src/marching_cubes.rs).

### [9] Point Cloud Library (PCL)

**The Point Cloud Library contributors. _Point Cloud Library_ [Software].**
[Source repository](https://github.com/PointCloudLibrary/pcl) ·
[PLY implementation](https://github.com/PointCloudLibrary/pcl/blob/master/io/include/pcl/io/ply/ply.h)

Format-compatibility reference for PLY scalar types and binary byte ordering,
as cited in Molla's [point-cloud export documentation](book/src/sensors/cloud_export.md).
This is an interoperability reference, not a claim that Molla embeds PCL.

## Portable compute foundation

### [10] wgpu

**The gfx-rs and wgpu contributors. _wgpu_ [Software].**
[Source repository](https://github.com/gfx-rs/wgpu)

Molla's GPU runtime dependency. `wgpu` and WGSL provide the execution layer
for Molla's portable adaptations; they are distinct from the upstream
physics algorithms credited above. The strand solver uses retained storage
buffers, color-batched compute dispatches, error-scoped resource setup,
and guarded state publication on this runtime.

## Elastic rods, fibers, cutting, and fracture

### [11] Stressful Tree Modeling / EvoEngine

**Li, Bosheng; Schwarz, Nikolas A.; Pałubicki, Wojtek; Pirk, Sören;
Michels, Dominik L.; and Benes, Bedrich. (2025).
_Stressful Tree Modeling: Breaking Branches with Strands_. SIGGRAPH
Conference Papers, article 157, 1–11.**
[DOI: 10.1145/3721238.3730745](https://doi.org/10.1145/3721238.3730745) ·
[Authors' project page](https://storage.googleapis.com/pirk.io/projects/stressful/index.html)

Research reference for representing woody material as coupled elastic
strands, progressive connection failure, partial attachment, and surfaces
that change with fracture. The requested Molla work distinguishes clean
blade-driven cuts from stress-driven breakage; this citation is not a claim
of reproducing the paper's complete model or performance.

The reduced apple-tree example distinguishes prescribed rough breaks from
load-driven breaking while dragging a material point. Its local convex
decomposition and staggered surfaces are an independent, bounded-detail
approximation, not the paper's fracture morphology predictor. GPU bond damage
selects loaded-joint failure; geometry refinement follows that event.

**Li, Bosheng, and contributors. _EvoEngine_ [Software].**
[Repository](https://github.com/edisonlee0212/EvoEngine) ·
[Reviewed license](https://github.com/edisonlee0212/EvoEngine/blob/4e06139a4245336fe635d337863e77cb72cb59b1/LICENSE)

User-supplied visual and conceptual reference for interactive tree fracture.
Reviewed revision: `4e06139a4245336fe635d337863e77cb72cb59b1`.
That revision is source-available under restrictive terms, not a permissively
licensed dependency. No EvoEngine code, shaders, assets, or documentation
are incorporated in Molla's strand implementation. Molla implements the
published concepts independently in Rust/WGSL; using protected upstream
material would require a separately verified permission/license basis.

### [12] Position and Orientation Based Cosserat Rods

**Kugelstadt, Tassilo, and Schoemer, Elmar. (2016).
_Position and Orientation Based Cosserat Rods_. Symposium on Computer
Animation.**
[Authors' publication page](https://animation.rwth-aachen.de/publication/0550/)

Reference for local material orientations, authored rest bend/twist, and
position-orientation coupling in elastic rods. Material-relative rest
quantities distinguish shape recovery from attraction to fixed world points.

### [13] XPBD

**Macklin, Miles; Müller, Matthias; and Chentanez, Nuttapong. (2016).
_XPBD: Position-Based Simulation of Compliant Constrained Dynamics_.
Motion in Games.**
[DOI: 10.1145/2994258.2994272](https://doi.org/10.1145/2994258.2994272) ·
[Authors' paper](https://matthias-research.github.io/pages/publications/XPBD.pdf)

Reference for compliance-scaled constraint solves and accumulated multipliers,
including force estimates used to qualify progressive failure. Finite
iteration counts still require convergence checks; the citation does not
establish timestep- or resolution-independent results for Molla.

The apple-tree Grab / bend tool also uses an independently implemented
compliant point constraint with accumulated multipliers, solved in WGSL with
a matching CPU oracle. It applies forces through the existing strand model,
not by teleporting the grabbed geometry.
The grab's three rows participate in the coupled body solve. Relative-target
viscous damping uses the implicit compliant formulation discussed in section
5, with an analytic backward-Euler spring/damper regression. The demo's
velocity/acceleration-limited mouse handle and per-substep target interpolation
are Molla-specific interaction choices, not claimed upstream implementations.
Its bounded-force extension increases effective point compliance when the
combined elastic/damping load reaches the configured grip limit. CPU and GPU
force-limit tests accompany this independently authored interaction policy.

### [14] Direct Position-Based Solver for Stiff Rods

**Deul, Crispin; Kugelstadt, Tassilo; Weiler, Marcel; and Bender, Jan.
(2018). _Direct Position-Based Solver for Stiff Rods_. Computer Graphics Forum.**
[Authors' publication page](https://animation.rwth-aachen.de/publication/0557/)

Reference for oriented rigid rod segments, compliant connections, and the
need to solve long stiff chains beyond local iteration alone. Its direct
solver is a reference, not an already integrated Molla implementation.

### [15] Parry

**Dimforge and contributors. _Parry_ [Software].**
[Source repository](https://github.com/dimforge/parry)

Existing geometry dependency used by Molla's collision and general collider
mass-property infrastructure. Convex fiber cells use independently implemented
tetrahedral moment integration to retain full inertia tensors during cuts;
neither this integration nor plane clipping is copied from Parry.

### [16] SO(3) rotation differentials

**Solà, Joan; Deray, Jeremie; and Atchuthan, Dinesh. (2018, revised 2021).
_A micro Lie theory for state estimation in robotics_.**
[arXiv:1812.01537](https://arxiv.org/abs/1812.01537)

Mathematical reference for rotation logarithms and inverse left Jacobians
used in the oriented fiber connections. Molla's implementation uses principal
relative rotation vectors and verifies their derivatives numerically; no
upstream C++ library implementation is incorporated.

### [17] Polygon clipping

**Sutherland, Ivan E., and Hodgman, Gary W. (1974).
_Reentrant Polygon Clipping_. Communications of the ACM, 17(1), 32–42.**
[DOI: 10.1145/360767.360802](https://doi.org/10.1145/360767.360802)

Algorithmic reference for successive half-space clipping of ordered polygon
vertices. Molla independently implements clipping for convex cell faces and
paired material-interface polygons, with its own cap construction, validation,
state transfer, and topology transactions. The apple-tree renderer also uses
half-space clipping to remove buried faces in intact branch junctions while
retaining exposed cut and fracture caps.

### [18] Polyhedral mass properties

**Mirtich, Brian. (1996). _Fast and Accurate Computation of Polyhedral
Mass Properties_. Journal of Graphics Tools, 1(2).**
[Author's publication and implementation page](https://people.eecs.berkeley.edu/~jfc/mirtich/massProps.html)

Related reference consulted for polyhedral volume, center-of-mass, and full
inertia integration. Molla's cut cells use independently derived tetrahedral
moments, not a port of Mirtich's boundary-integral reduction or C implementation.

### [19] Preconditioned conjugate gradients

**Shewchuk, Jonathan Richard. (1994). _An Introduction to the Conjugate
Gradient Method Without the Agonizing Pain_. Carnegie Mellon University.**
[Author's report](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)

Algorithmic reference for the block-preconditioned conjugate-gradient solve,
stopping criteria, and explicit residual checks in the coupled strand solver.
Molla independently implements the matrix-free body-space system in WGSL;
the report and its illustrative code are not incorporated or redistributed.

### [20] glam

**The glam contributors. _glam: a simple and fast 3D math library for Rust_
[Software].**
[Source repository](https://github.com/bitshifter/glam-rs)

Existing vector, matrix, and quaternion dependency beneath `molla-math`,
including the oriented-fiber geometry and CPU reference solver. Molla's
small-angle rotation-log evaluation and constraint Jacobians are independent
implementations of the mathematics referenced in [16], not copied glam code.

### [21] egui and eframe

**Ernerfeldt, Emil, and contributors. _egui / eframe_ [Software].**
[Source repository](https://github.com/emilk/egui)

Cable Lab's immediate-mode controls, native window/event integration and
wgpu-backed display framework. The example uses the published Rust APIs;
its finite-cell rendering and blade interaction are Molla-specific code.
The showcase exporter also uses egui-wgpu's public offscreen renderer APIs
with the same studio geometry, lighting and frame labels. No upstream demo
code or artwork is copied into the capture implementation.

### [22] image

**The image-rs contributors. _image_ [Software].**
[Source repository](https://github.com/image-rs/image)

PNG encoding dependency for captures of the examples' actual rendered
framebuffers. Cable Lab is procedural; the separate apple-tree example uses
the skeleton data credited in [25] and [26].

### [23] Separating-axis tests

**Eberly, David. (2001; revised 2022). _Intersection of Convex Objects:
The Method of Separating Axes_. Geometric Tools.**
[Author's report](https://www.geometrictools.com/Documentation/MethodOfSeparatingAxes.pdf)

Mathematical reference for discrete convex-cell contact using face normals
and edge cross products. The report is CC BY 4.0. Molla independently
implements the tests in Rust and WGSL; no report text or source code is
incorporated. This reference does not imply continuous collision detection
has been implemented for strands.

### [24] Contact manifolds

**Catto, Erin. (2007). _Contact Manifolds_. Game Developers Conference.**
[Author's slides](https://box2d.org/files/ErinCatto_ContactManifolds_GDC2007.pdf)

Algorithmic reference for reference/incident-face clipping and a small set
of surface witnesses. Molla reuses its existing Newton-inspired CPU contact
reducer and independently implements the corresponding WGSL operations.
No Box2D code, slide text, or artwork is incorporated or redistributed.

### [25] AppleQSM orchard data and method

**Qiu, Tian. (2024). _AppleQSM-Row13_, version 1 [Dataset]. Figshare.**
[Dataset DOI](https://doi.org/10.6084/m9.figshare.26215094.v1)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

**Qiu, Tian, Wang, Tao, Han, Tao, Kuehn, Kaspar, Cheng, Lailiang, Meng, Cheng,
Xu, Xiangtao, Xu, Kenong, and Yu, Jiang. (2024). _AppleQSM: Geometry-Based 3D
Characterization of Apple Tree Architecture in Orchards_. Plant Phenomics,
6, Article 0179.** [Paper](https://doi.org/10.34133/plantphenomics.0179)

The `apple_tree` example includes a derived `tree1` skeleton
reconstructed by Appleskel from this dataset. The original dataset remains
CC BY 4.0; Molla's code license does not replace that attribution obligation.
The example converts Z-up to Y-up, translates the root, smooths and resamples
centerlines, selects a bounded branch hierarchy, and constructs tapered
convex physics cells. Radius taper, elastic constants, and joint behavior are
illustrative rather than scientifically validated AppleQSM measurements.
No endorsement by the authors is implied.

### [26] Appleskel reconstruction

**Bresilla, Trim. _Appleskel_ [Software and derived reconstruction].**
[Source repository](https://github.com/bresilla/appleskel)

The `tree1_characterization.json` geometry in the local Appleskel pipeline
output is the apple-tree example's source. The local checkout was at
`9731e7ebd7ccf8d20c6fe761490fbcdd8e2fe83a`; the output itself is identified by
SHA-256 in `examples/data/ATTRIBUTION.md`. Its nearest-parent
centerline attachment, smoothing, and radius-taper approach is adapted in
the Rust example builder. No Blender/USD runtime, renderer assets, or Python
source files are redistributed or required by this example.

The separate leafy-tree example adapts the procedural ovate blade,
serrated margin, cupping/droop and alternate 144-degree leaf layout from
`examples/qsm_to_blender.py` (`_leaf_blade` and `generate_leaves`) in that
checkout. Its tapering leafy shoots on every retained branch and along
the trunk through the upper leader, leaf point masses, individual
petiole strengths, GPU spring/damper attachment failure and two-way force
feedback are Molla additions. The foliage is procedural, not measured
AppleQSM data. No generated raster leaf images or external texture assets
are included. The reduced leaf model has gravity, drag and ground contact;
it is not a calibrated botanical abscission or shell-physics model.

The attachment formulation uses standard mass/spring/damper mechanics;
NVIDIA Warp's [spring API documentation](https://nvidia.github.io/warp/v1.7/modules/sim.html)
and [cloth benchmark](https://github.com/NVIDIA/warp/blob/main/warp/examples/benchmarks/benchmark_cloth_warp.py)
were consulted as references. Molla's implicit attachment update, CPU
oracle and WGSL kernel are independently implemented rather than copied
from those examples.

### [27] WGSL screen-space derivatives

**W3C GPU for the Web Working Group. _WebGPU Shading Language_, `fwidth`.**
[Specification](https://www.w3.org/TR/WGSL/#fwidth-builtin)

API reference for pixel-footprint filtering of the studio renderer's procedural
wood grain. The WGSL implementation is independent; no texture assets are used.

### [28] Midpoint rigid-body rotation and Cayley reconstruction

**Abdulle, Assyr; Cohen, David; Vilmart, Gilles; and Zygalakis, Konstantinos C.
(2011). _High weak order methods for stochastic differential equations based
on modified equations_. MATHICSE Technical Report 25.2011, pp. 18–19.**
[Authors' report](https://www.epfl.ch/labs/mathicse/wp-content/uploads/2018/10/25.2011_AA-DC-GV-KZ.pdf)

Reference for the body-momentum midpoint equation and matching quaternion
Cayley update. Molla uses the deterministic, zero-noise equations, solved by
Newton iterations in Rust and WGSL for free cell rotation; it does not
implement the paper's stochastic or higher-order modified-equation methods.
No source code or report text is incorporated.

### [29] Compensated sums and dot products

**Ogita, Takeshi; Rump, Siegfried M.; and Oishi, Shin'ichi. (2005).
_Accurate Sum and Dot Product_. SIAM Journal on Scientific Computing,
26(6), 1955–1988.** [DOI](https://doi.org/10.1137/030601818) ·
[Authors' paper](https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf)

Numerical reference for two-component sums and fused-multiply-add product
remainders. The strand PCG implementation independently uses these building
blocks in WGSL for solution accumulation, matrix products and true residuals.
This is compensated f32 arithmetic, not a claim of native f64 availability
or of the paper's IEEE error bounds on every WebGPU implementation.

### [30] FFmpeg and x264

**The FFmpeg developers. _FFmpeg_ [Software].**
[Project](https://ffmpeg.org/) ·
[Raw-video and MP4 format documentation](https://ffmpeg.org/ffmpeg-formats.html)

**VideoLAN and x264 developers. _x264_ [Software].**
[Project and source](https://www.videolan.org/developers/x264.html)

The apple-tree showcase pipes rendered RGBA frames to the installed FFmpeg
executable and selects its libx264 encoder for H.264/yuv420p MP4 output with
fast-start metadata. Neither tool is incorporated into Molla's physics or
copied into this repository. Encoding tools retain their own licenses.

### [31] Three-dimensional airflow and rotor-wake references

**Bridson, Robert, and Müller-Fischer, Matthias. (2007). _Fluid Simulation_.
SIGGRAPH course notes.**
[Course notes](https://www.cs.ubc.ca/~rbridson/fluidsimulation/fluids_notes.pdf)

Numerical reference for the independent Rust/WGSL staggered-grid airflow
solver: semi-Lagrangian advection, pressure projection and fluid boundaries.
No course source code is incorporated.

**Bangura, Moses, Melega, Marco, Naldi, Roberto, and Mahony, Robert. (2016).
_Aerodynamics of Rotor Blades for Quadrotors_.**
[Paper](https://doi.org/10.48550/arXiv.1601.00733)

Reference for rotor momentum, thrust and torque modeling. The orchard work
uses regularized actuator disks and existing propeller devices, not a full
implementation of this paper's blade-element models.

**Bauersfeld, Leonard, Muller, Koen, Ziegler, Dominic, Coletti, Filippo, and
Scaramuzza, Davide. (2024). _Robotics meets Fluid Dynamics: A Characterization
of the Induced Airflow below a Quadrotor as a Turbulent Jet_. IEEE Robotics
and Automation Letters.** [Paper](https://arxiv.org/abs/2403.13321)

Experimental reference for rotor downwash and the limits of time-averaged
far-field jet approximations. Molla does not claim their experimental
validation or use that far-field approximation as a near-canopy solver.

**Fu, Shenghui, et al. (2025). _An Improved Hierarchical Leaf Density Model
for Spatio-Temporal Distribution Characteristic Analysis of UAV Downwash
Air-Flow in a Fruit Tree Canopy_. Agronomy, 15(8), 1867.**
[DOI: 10.3390/agronomy15081867](https://doi.org/10.3390/agronomy15081867)

Research context for canopy-dependent airflow, not a reproduction of the
paper's CFD or field measurements. The implementation and acceptance scope
are recorded in [`plans/DRONE_ORCHARD.md`](plans/DRONE_ORCHARD.md).
These additional references were reviewed on 2026-11-18.

The orchard's exterior particle queries add an original Molla approximation:
the sampled boundary velocity minus its background field is continued outside
the grid with a Gaussian distance decay, then added to the local background
gusts. This removes the former one-cell wake cutoff without extending the
pressure solve. It is not a published wake model or a divergence-free exterior
CFD solution. The in-grid solver and its source attribution remain unchanged.

### [33] Freely falling plates and leaf aerodynamics

**A. Andersen, U. Pesavento and Z. Jane Wang (2005). _Unsteady aerodynamics
of fluttering and tumbling plates._ Journal of Fluid Mechanics 541, 65–90.**

- DOI: <https://doi.org/10.1017/S002211200500594X>
- Authors' paper: <https://dragonfly.tam.cornell.edu/publications/2005_JFM_Andersen_Pesavento_Wang_a.pdf>

**A. Andersen, U. Pesavento and Z. Jane Wang (2005). _Analysis of transitions
between fluttering, tumbling and steady descent of falling cards._ Journal of
Fluid Mechanics 541, 91–104.**

- DOI: <https://doi.org/10.1017/S0022112005005847>
- Authors' paper: <https://dragonfly.tam.cornell.edu/publications/2005_JFM_Andersen_Pesavento_Wang_b.pdf>

The detached-leaf CPU/WGSL solver implements the latter paper's thin-plate
Kirchhoff added mass/inertia, translational and rotational circulation,
angle-dependent drag and dissipative torque (equations 3.1–3.9). The planar
limit is checked against independently coded dimensionless equations 4.7–4.9
and 5.1–5.3. Coefficients are the paper's illustrative values, not measured
apple-leaf parameters. The three-dimensional extension uses a blade-normal
added-mass tensor and two in-plane rotational circulation components; it is
Molla's reduced approximation, not a published or validated 3D leaf model.
RK4 integration, elliptical blade inertia and frictional ground contacts
replace the earlier purely resistive surface-panel approximation. No source
code or figures were copied; no DNS, wake-resolved flutter or experimental
calibration is claimed.

The orchard quadcopter mesh is original procedural Molla geometry in
`examples/src/drones/drone_orchard/drone_asset.rs`. PX4's
[Gazebo model catalogue](https://docs.px4.io/main/en/sim_gazebo_gz/vehicles)
and [X500 model](https://github.com/PX4/PX4-gazebo-models/tree/main/models/x500_base)
were consulted while evaluating alternatives; no PX4 mesh was imported.
The new mesh is not manufacturer CAD and does not calibrate flight coefficients.

### [34] Shader hash and soft-vapor visualization

**David Hoskins (2014), *Hash without Sine*.**
[Original shader](https://www.shadertoy.com/view/4djSRW).
The [LYGIA random-function source](https://github.com/patriciogonzalezvivo/lygia/blob/main/generative/random.glsl)
credits David Hoskins, Patricio Gonzalez Vivo and Inigo Quilez and identifies
the Hoskins hash as MIT licensed, copyright 2014 David Hoskins.

The hash in `examples/src/render/studio_vapor.wgsl` adapts the sinless
fractional/dot-product hash construction to WGSL with different constants.
The retained [license notice](examples/data/HASH_NOISE_LICENSE.md)
covers that attribution. The surrounding vapor renderer is Molla display code:
animated value noise and Gaussian alpha falloff on depth-tested ribbons of
sampled air trajectories. It is not a reproduced vapor, condensation, or
volumetric-fluid model; the airflow and leaf-motion references above remain
the physics sources.

### [35] Boundary-aware curl fields for mixed winds

**Robert Bridson, Jim Hourihan and Marcus Nordenstam (2007).
_Curl-Noise for Procedural Fluid Flow_. ACM Transactions on Graphics 26(3), 46.**
[Authors' paper](https://www.cs.ubc.ca/~rbridson/docs/bridson-siggraph2007-curlnoise.pdf).

Molla adapts the curl-of-a-vector-potential construction and boundary modulation
to six analytically differentiated, evolving trigonometric modes in CPU Rust
and WGSL. The orchard adds this synthetic subgrid velocity to its resolved
near-field queries; it is not the paper's Perlin implementation, resolved
turbulence or calibrated atmospheric data. No source code or figures were copied.
The curved rigid-leaf contact geometry and offset aerodynamic center are
original reduced Molla extensions to [33], not results validated by those papers.

### [36] Multirotor trajectory tracking and attitude control

**PX4 contributors. *Controller Diagrams* and *Jerk-limited Type Trajectory for
Multicopters*.** [Control architecture](https://docs.px4.io/main/en/flight_stack/controller_diagrams),
[trajectory documentation](https://docs.px4.io/main/en/config_mc/mc_jerk_limited_type_trajectory).
Reviewed 2026-11-18. These describe cascaded position/velocity/attitude control,
acceleration feed-forward and bounded-jerk motion references.
The [PX4 parameter reference](https://docs.px4.io/v1.13/en/advanced_config/parameter_reference#multicopter-attitude-control)
also documents reduced yaw priority. Molla's original bounded mixer preserves
collective thrust, then roll/pitch torque, then uses remaining capacity for yaw;
it is not PX4's sequential-desaturation implementation.

**Taeyoung Lee, Melvin Leok and N. Harris McClamroch (2010; revised 2011).
*Control of Complex Maneuvers for a Quadrotor UAV using Geometric Methods on
SE(3).*** [Author manuscript, arXiv:1003.2005](https://arxiv.org/abs/1003.2005).
Reference for rigid-body force/attitude geometry and SO(3) attitude error.

Molla's `airflow/trajectory.rs` implements an original seven-phase, rest-to-rest
S-curve and feeds position, velocity and acceleration into `devices/copter.rs`.
Individual rate-limited propellers apply rigid-body forces and reaction torques;
the airflow receives the opposite measured rotor wrench in its actual orientation.
This is not PX4 code/SITL or a full reproduction of Lee et al.'s controller or
stability guarantees. Motor/thrust/drag/inertia values remain illustrative rather
than identified from flight data. The revised survey-drone mesh is original
procedural Molla geometry, not manufacturer CAD. No upstream code/assets copied.

### [38] Agricultural sprayer layout and droplet drag

**DJI Agriculture. *AGRAS T25: product overview and specifications*.**
[Product](https://ag.dji.com/t25), [specifications](https://ag.dji.com/t25/specs),
reviewed 2026-11-18. Used as a visual reference for a central spray tank, folding
arms, landing frame and downward application hardware. The AG-mode geometry is
original procedural Molla artwork, not downloaded DJI CAD or a T25 replica. It
uses the existing compact four-rotor dynamics, not the manufacturer's payload,
dimensions or application-rate specifications. No DJI endorsement is implied.

**OpenFOAM Foundation. *SchillerNaumannDragForce*, OpenFOAM 7 (2019).**
[Primary implementation reference](https://cpp.openfoam.org/v7/SchillerNaumannDragForce_8C_source.html).
Consulted for the standard Schiller–Naumann spherical-particle drag correlation
and its high-Reynolds-number continuation. Molla's water droplet integrator is an
independent Rust implementation of the correlation, not copied OpenFOAM code.
It integrates gravity and prescribed local air drag with exponential substeps.
No evaporation, breakup, coalescence, pesticide chemistry, tank slosh, nozzle
recoil or deposition-induced leaf loading is modeled. Particle parcels represent
many droplets; their visible billboard footprint is enlarged for readability.
Spray deposition uses swept intersections with moving elliptical leaf patches
and the ground. These are illustrative water-spray visuals, not calibrated crop
coverage, dosing advice or an application recommendation. Flight control and
shared GPU air references remain [33]–[36].

### [39] Nozzle pressure and flow scaling

**TeeJet Technologies. *Technical Information*, “Information About Spray Pressure”.**
[Manufacturer reference](https://www.teejet.com/en-us/-/media/dam/agricultural/usa/sales-material/catalog/technical_information.pdf),
reviewed 2026-11-19. The AG example uses square-root pressure scaling for nozzle
flow and exit speed, with a relative pressure multiplier of 27 and relative nozzle
flow coefficient of 1/3. The initial
30–60 micrometre diameter distribution and increased parcel sampling rate are
explicit demo settings, not a calibrated droplet-size law or manufacturer's
nozzle recommendation. No hardware pressure in bar/psi is specified. Existing
one-way water coupling and fixed aircraft-mass limitations remain unchanged.
The additional 2x nozzle-axis velocity gain is an authored directional injection
condition, independent of this base pressure scaling; it does not specify a
calibrated pressure increase. Lateral injection velocity and total flow stay fixed.
The manufacturer's [droplet size and drift information](https://www.teejet.com/en/-/media/dam/agricultural/usa/sales-material/catalog/cat52-m_14-technical_information.pdf)
also informs the distinction between fine, air-carried mist and coarse droplets.
Motion remains computed from gravity and sampled local-air drag, not animation;
Gaussian parcel density footprints are an illustrative rendering choice, not an
optical-scattering or experimentally validated atomization model.
The subsequent settling preset uses 160–240 micrometre droplets with the same
gravity, water density, shared wind, flow and fine density-kernel rendering.
This increases gravitational settling relative to drag without suppressing
updrafts. It is an authored size distribution, not a manufacturer recommendation
or a claim that visible fog consists of physically 30–60 micrometre drops.
The primary drag reference in [38] was rechecked on 2026-11-19; no new upstream
code was copied for this adjustment.

### [40] Stochastic turbulent dispersion of spray

**Ansys. *Fluent Beta Features Manual*, 2025 R1, section 14.11,
“Continuous Random Walk Dispersion Model”.**
[Primary theory reference](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/fluent_beta_doc/flu_beta_dpm_crw.html).
**OpenFOAM Foundation. *StochasticDispersionRAS*, OpenFOAM 12 (2024).**
[Primary implementation reference](https://cpp.openfoam.org/v12/StochasticDispersionRAS_8C_source.html).
Reviewed 2026-11-19 for the use of fluctuating local air velocity in the particle
drag force balance. Molla independently implements an isotropic Ornstein–Uhlenbeck
velocity process with exponential correlation, not either product's full model.
No source code was copied. The demo prescribes per-component RMS fluctuation at
12.5% of sampled air speed and a 0.12 s correlation time; it does not solve for
turbulent kinetic energy/dissipation or claim calibrated subgrid turbulence.
The 84-degree base cone and subsequent axial focusing are authored injection conditions. Droplet
trajectories still integrate air drag and gravity; renderer size is unchanged.

### [41] Agricultural aircraft proportions and construction references

**DJI Agriculture. *AGRAS T25*, product photographs and specifications.**
[Product](https://ag.dji.com/t25), [specifications](https://ag.dji.com/t25/specs).
**XAG. *P100 Pro Agricultural Drone*, product photographs and specifications.**
[Product](https://www.xa.com/en/p100pro),
[specifications](https://www.xa.com/en/p100pro/p100prospecs).
Reviewed 2026-11-19. Both are four-rotor agricultural platforms. Their low-profile
chassis, modular battery/tank arrangement, exposed arm joints, motor housings,
landing frames and plumbing informed the original procedural model in
`examples/src/drones/drone_orchard/ag_drone.rs`. The new mesh uses restrained industrial colors,
separate matte and metallic shading, tapered propellers and smaller mechanical
details instead of the earlier domed canopy and decorative green stripe.
No manufacturer CAD, texture or photograph is redistributed as a Molla asset.
This is a compact reference-inspired design, not a dimensional replica, branded
product model or calibrated simulation of either aircraft. Existing physical
rotor centers, radii, motor phases, nozzle locations, mass, flight controller and
spray/leaf parameters are preserved. Rotor number is not merely a visual choice:
the four visible rotors correspond to the four simulated propulsion devices.
The subsequent square-boom option is an original user-requested layout, not a
DJI/XAG feature reproduction: four nozzles at the corners of a centered 0.56 m
square. Its mesh and physical emission share the same body-space coordinates.
Total flow, nozzle velocity and droplet parameters are unchanged; the spatial
spray footprint changes with the relocated outlets.

### [42] Scanned leaf and bark textures

**ambientCG (Lennart Demes). *Leaf001*, *LeafSet001*, *LeafSet003*, *LeafSet014*,
*LeafSet022*, *LeafSet024*, *Bark003*, *Bark004* and *Bark005*.**
[ambientCG](https://ambientcg.com),
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), downloaded
2026-11-19. The 33 photoscanned leaves are cut out of their atlases and
resampled onto the simulated blade outline; color, opacity and OpenGL normal
maps are kept. The three bark scans (scaly trunk, fissured limb, smooth young
shoot) are blended by wood-cell radius with cylindrical coordinates that follow
the bond graph. Each leaf draws one scanned layer, optionally mirrored, and
takes part of its palette from a second layer. Textures affect rendering only;
blade area, contact, droplet capture and wood mechanics are unchanged. Hashes,
the exact files and processing steps are recorded in
[ATTRIBUTION.md](examples/data/foliage/ATTRIBUTION.md).

### [43] Attached leaves on elastic petioles

**Vogel, S. (1992). *Twist-to-bend ratios and cross-sectional shapes of petioles
and stems*. Journal of Experimental Botany 43(11), 1527–1532.**
[doi:10.1093/jxb/43.11.1527](https://doi.org/10.1093/jxb/43.11.1527).
Consulted for petioles being much softer in torsion than in bending (single-digit
EI/GJ ratios); Molla uses EI/GJ = 4.

**Tadrist, L., Saudreau, M., Hémon, P., Amandolese, X., Marquier, A., Leclercq, T.
and de Langre, E. (2018). *Foliage motion under wind, from leaf flutter to branch
buffeting*. Journal of the Royal Society Interface 15, 20180010.**
[doi:10.1098/rsif.2018.0010](https://doi.org/10.1098/rsif.2018.0010).
Consulted for individual leaf flutter and reconfiguration as the dominant foliage
motions in moderate wind.

**Shaw, R. H. and Schumann, U. (1992). *Large-eddy simulation of turbulent flow
above and within a forest*. Boundary-Layer Meteorology 61, 47–64.**
[doi:10.1007/BF02033994](https://doi.org/10.1007/BF02033994).
Consulted for representing vegetation as a drag layer per unit leaf area; later
canopy simulations commonly use drag coefficients near 0.2, far below isolated
plates. Molla's sheltering fraction applies that reduction to attached blades.

Attached orchard leaves are six-degree-of-freedom rigid blades. The existing
translational spring-damper ties the petiole joint to its twig and carries the
abscission load; elastic bending (2.5–4 Hz about the joint), torsion, structural
damping and a gravity preload act relative to the twig-carried rest frame. Four
blade elements use the APW plate coefficients of [33] with a centre of pressure
moving from quarter chord to mid-chord with incidence, scaled by a 0.3 sheltering
fraction. Free leaves keep the unsheltered free-flight model. This is an original
Molla implementation (CPU oracle and WGSL kernel); no upstream code is copied.
Frequencies, sheltering and the abscission strength scale are calibrated choices,
not apple-leaf measurements; the strength scale reproduces the previous mission's
shed count.

### [44] Combustion engine simulation

**Ange Yaghi (AngeTheGreat). _Engine Simulator_ [Software, 2022], MIT licence.**
[Source repository](https://github.com/ange-yaghi/engine-sim)
(revision `85f7c3b959a908ed5232ede4f1a4ac7eafe6b630`, 2023-01-22) ·
[Community edition](https://github.com/Engine-Simulator/engine-sim-community-edition) ·
[Video channel](https://www.youtube.com/@AngeTheGreat/videos).
Inspiration for Molla's combustion work: engines resolved over crank angle, many
cylinder layouts from one description, exhaust pulses and engine sound. Videos that
set the scope of the examples:
[engine layouts](https://www.youtube.com/watch?v=NBBwva3NZ6o),
[rotary engine](https://www.youtube.com/watch?v=KdAn2YKry30) and
[engine editor](https://www.youtube.com/watch?v=82PUQ3Of9JM).

**Claude (Anthropic). _Claude turns calculus into combustion_ [Video].**
[Video](https://www.youtube.com/watch?v=h3410gcCp50).
Inspiration for showing the pressure-volume loop live, with its area as the work of
each cycle.

Reviewed 2026-12-27. Conceptual inspiration only: Molla's gas, combustion and
mechanism models are written independently from the engineering literature. No source
code, sound, artwork, interface or engine data is copied.

### [45] Free-floating spacecraft scenes

**Birhanu Fufa, Chen Zhao-Bo, and Ma Wensheng. _Modeling and Simulation of
Satellite Solar Panel Deployment and Locking_. Information Technology Journal 9(3),
600–604, 2010.**
[Full text](https://scialert.net/fulltext/index.php?doi=itj.2010.600.604).
Panel and yoke sizes and masses and the stiffness of the hinge springs in `solar_array`.

**Changxi Liu, Hao Li, Fengfa Zhang, and Xiaohong Wang. _Improvement on the passive
method based on dampers for the vibration control of spacecraft solar panels_. Advances
in Mechanical Engineering 14(3), 2022.** [doi:10.1177/16878132221080596](https://doi.org/10.1177/16878132221080596).
Reports a first-mode damping ratio of 0.035 for a solar wing with dampers in orbit,
used for the locked wings in `solar_array`.

**Amit Kamboj et al. _Lessons Learned from In-Orbit Deployment Dynamics of a Large
Solar Array_. Aerospace Mechanisms Symposium, 2026.**
[Paper](https://www.esmats.eu/amspapers/pastpapers/pdfs/2026/kamboj.pdf).
Torque of the synchronising cable loops from the differential turn of neighbouring hinges.

**Yoji Umetani and Kazuya Yoshida. _Resolved Motion Rate Control of Space
Manipulators with Generalized Jacobian Matrix_. IEEE Transactions on Robotics and
Automation 5(3), 303–314, 1989.** The idea behind the arm control in `satellite_catch`,
which counts the motion of the floating station in with that of the hand.

**Achira Boonrath and Eleonora M. Botta. _Validation of Models for Net Deployment and
Capture Simulation with Experimental Data_. Journal of Spacecraft and Rockets 61(1),
181–199, 2024.**
[doi:10.2514/1.A35798](https://doi.org/10.2514/1.A35798).
Lumped-parameter model of `molla_solvers::cord_net` and the shot speed and angle in
`debris_net`.

**_Designing Active Tether-Net Systems for Space Debris Capture with Graph-Learning-Aided
Mixed-Combinatorial Optimization_. arXiv:2605.29021, 2026.**
[Preprint](https://arxiv.org/abs/2605.29021).
Axial damping ratio of 0.106 of the net threads in `debris_net`.

**Frank Scholten et al. _The descent and bouncing path of the Hayabusa2 lander MASCOT at
asteroid (162173) Ryugu_. Astronomy & Astrophysics 632, L3, 2019.**
[Abstract](https://ui.adsabs.harvard.edu/abs/2019A&A...632L...3S/abstract).
Minutes of bouncing after the first contact, and the gravitational parameter of the asteroid, behind
the numbers in `asteroid_bounce`.

**Jens Biele et al. _Experimental Determination of the Structural Coefficient of
Restitution of a Bouncing Asteroid Lander_. arXiv:1705.00701, 2017.**
[Preprint](https://arxiv.org/abs/1705.00701).

Reviewed 2026-12-27. Values and equations only; the craft are original designs.

### [46] Engine thermodynamics, burning and losses

**Heywood, J. B. (1988). _Internal Combustion Engine Fundamentals_. McGraw-Hill.**
Consulted for the zero-dimensional energy balance of the cylinder, isentropic valve
flow, valve curtain area and the general method of engine cycle analysis.

**Moran, M. J. and Shapiro, H. N. _Fundamentals of Engineering Thermodynamics_. Wiley.**
Consulted for the air-standard Otto and Diesel cycles that serve as test limits.

**Turns, S. R. _An Introduction to Combustion_. McGraw-Hill.**
Consulted for chemical equilibrium of combustion products.

**Wiebe, I. I.** Burnt-fraction function of spark-ignition combustion.

**Livengood, J. C. and Wu, P. C. (1955). _Correlation of autoignition phenomena in
internal combustion engines and rapid compression machines_.** Fifth Symposium
(International) on Combustion, 347–356. Integral of the ignition delay.

**Hardenberg, H. O. and Hase, F. W. (1979). _An empirical formula for computing the
pressure rise delay of a fuel from its cetane number and from the relevant parameters
of direct-injection diesel engines_. SAE 790493.** Diesel ignition delay.

**Watson, N., Pilley, A. D. and Marzouk, M. (1980). _A combustion correlation for
diesel engine simulation_. SAE 800029.** Premixed and diffusion parts of diesel burning.

**Woschni, G. (1967). SAE 670931** and **Hohenberg, G. F. (1979). SAE 790825.**
Heat transfer from the gas to the cylinder wall.

**Chen, S. K. and Flynn, P. F. (1965). SAE 650733.** Form of the friction pressure.

The SAE papers were not available in full text: the formulas come from secondary
literature and general knowledge, not from the papers themselves.

**Smith, G. P. et al. _GRI-Mech 3.0_**, as distributed with
[Cantera](https://github.com/Cantera/cantera) in `gri30.yaml`. The NASA seven-coefficient
polynomials of eleven gas molecules are taken from it as numerical data.

**NASA Contractor Report 189129** ([NTRS 19920011408](https://ntrs.nasa.gov/citations/19920011408)).
Published geometry, port timing, seal leakage and fuel use of a research rotary engine,
used for comparison.

**Kühlwein, J. (2016). _Driving resistances of light-duty vehicles in Europe: Present
situation, trends, and scenarios for 2025_. International Council on Clean
Transportation.** Average drag area of compact cars.

**Bonatesta, F. (2013). _Premixed Combustion in Spark Ignition Engines and the Influence of
Operating Variables_. In Advances in Internal Combustion Engines and Fuel Technologies,
InTech.** [doi:10.5772/55495](https://doi.org/10.5772/55495). Engine data, one cylinder
pressure trace and residual gas fractions, read from its figures and used for comparison.

Molla's implementation is original; no program code is copied from these sources.

### [47] Wheels and cars on deformable ground

**Hu, Y., Fang, Y., Ge, Z., Qu, Z., Zhu, Y., Pradhana, A. and Jiang, C. (2018).
_A Moving Least Squares Material Point Method with Displacement Discontinuity
and Two-Way Rigid Body Coupling_. ACM Transactions on Graphics 37(4).**
[Paper](https://www.math.ucla.edu/~cffjiang/research/mlsmpm/hu2018mlsmpm.pdf).
The momentum the grid loses at a body is given to the body. Molla passes it on
once per exchange to a body of a jointed machine, and hands the load of the
joints back to the body the grains see.
Thin blades follow its transfer that keeps the two faces of a body apart; the mean
arm of the cut nodes and the hold half a cell above the face are Molla's own.

**Yoshida, K. and Ishigami, G. (2004). _Steering Characteristics of a Rigid
Wheel for Exploration on Loose Soil_. Proc. IEEE/RSJ IROS, 3995–4000.**
[doi:10.1109/IROS.2004.1390039](https://doi.org/10.1109/IROS.2004.1390039).
The side force of a wheel is the shear under it plus the resistance of the
soil its side pushes away; the `sand_drift` example is checked in that form.

**ASTM D2573. _Standard Test Method for Field Vane Shear Test in Saturated
Fine-Grained Soils_.** Read in the notes
[_Vane Shear Test_](https://insitusoil.com/wp-content/uploads/2021/12/Vane-Shear-Test.pdf).
The torque on a drum of clay is the undrained strength over its side and its
two ends. The `mud_stuck` example compares the torque on a churning wheel with
that, over the buried part of the wheel.

**Vardanega, P. J. and Gan, J. S. (2023). _Comparison of data from fall-cone and
laboratory vane tests to investigate undrained shear strength for some
fine-grained materials_. Proc. 17th Danube-European Conference on Geotechnical
Engineering 1, 35-42.**
[Record](https://research-information.bris.ac.uk/en/publications/ebeb1e37-caae-4034-8b9f-548fee611d7e).
Clay at its liquid limit holds about 1 to 3 kPa. The clay of `mud_stuck` has
5 kPa, stiffer than that and well inside what is called very soft; the value is
chosen, not measured.

**Phoon, K.-K. and Kulhawy, F. H. (1999). _Characterization of geotechnical
variability_. Canadian Geotechnical Journal 36(4), 612-624.** Its tables were
read as reproduced in Jones, A. L., Kramer, S. L. and Arduino, P. (2002),
[_Estimation of Uncertainty in Geotechnical Properties for Performance-Based
Earthquake Engineering_](https://peer.berkeley.edu/sites/default/files/0216_a._jones_s._kramer_p._arduino.pdf),
PEER 2002/16. The coefficients of variation of `Variation::natural` lie within
the ranges given there; its scale of fluctuation is chosen.
**Schjønning, P. (1991). _Soil mechanical properties of seven Danish soils_
(Jordmekaniske egenskaber for syv danske jorde). Tidsskrift for Planteavls
Specialserie, Beretning S 2176, Statens Planteavlsforsøg.**
[Report](https://dcapub.au.dk/pub/S_beretning_2176_1991.pdf).
Its field measurements give 9.7 to 16.8 kPa of cohesion in the plough layer; the
firm soil of the board and share checks has 12 kPa.

**ASABE D497. _Agricultural Machinery Management Data_.**
Its draft formula for ploughs, good to 40 %, is what the pull of the shares is
compared with.

### [48] Drawing water from particles

**Yongning Zhu and Robert Bridson (2005). _Animating Sand as a Fluid_. ACM
Transactions on Graphics 24(3), 965–972.**
**Jihun Yu and Greg Turk (2010). _Reconstructing Surfaces of Particle-Based
Fluids Using Anisotropic Kernels_. ACM SIGGRAPH/Eurographics Symposium on
Computer Animation, 217–225.**

`examples/src/harness/water.rs` draws dense water as the averaged spheres of the
first paper. For thin sheets and streams it follows the second: kernels stretched
along the spread of the neighbours and centres moved towards their mean. The
stretch along the motion, the blend of the two fields, the limits on the axes and
the fit to the simulated volume are Molla's own. It is an independent Rust
implementation; no source code or figures were copied.

### [49] Electric motors, inverters and batteries

**Burress, T. A., Campbell, S. L., Coomer, C. L., Ayers, C. W., Wereszczak, A. A.,
Cunningham, J. P., Marlino, L. D., Seiber, L. E. and Lin, H. T. (2011). _Evaluation of the
2010 Toyota Prius Hybrid Synergy Drive System_. ORNL/TM-2010/253, Oak Ridge National
Laboratory.** [Report](https://info.ornl.gov/sites/publications/files/Pub26762.pdf).
Sizes, winding, resistance, back-emf, torque at standstill, peak torque and efficiency maps of a
60 kW motor and its inverter, and the times in which it gets hot. The curves were read from the
drawings of the report. Source of the constants of `Motor::traction_60kw` and
`Inverter::traction_60kw` and of the values their tests compare with.

**Zhu, S., Dong, J., Li, Y. and Hua, W. (2020). _Fast calculation of carrier harmonic iron
losses caused by pulse width modulation in interior permanent magnet synchronous motors_. IET
Electric Power Applications 14(7), 1163–1176.**
[doi:10.1049/iet-epa.2019.0837](https://doi.org/10.1049/iet-epa.2019.0837).
Torque from finite elements at given currents for the same motor (table 2), used as a check,
and loss coefficients of electrical steel (table 3).

**Lelli, F., Hinkkanen, M. and Giulii Capponi, F. (2024). _A saturation model based on a
simplified equivalent magnetic circuit for permanent magnet machines_. ICEM 2024.**
[doi:10.1109/ICEM60801.2024.10700403](https://doi.org/10.1109/ICEM60801.2024.10700403).
Currents as powers of the flux linkages with a shared term for both axes that keeps the field
free of gains and losses. Molla uses a shorter form with fewer terms.

**Awan, H. A. A., Saarakkala, S. E. and Hinkkanen, M. (2018). _Current control of saturated
synchronous motors_. ECCE 2018.**
[doi:10.1109/ECCE.2018.8558120](https://doi.org/10.1109/ECCE.2018.8558120).
Consulted for control with the flux linkage as the state.

**Chen, C.-H., Brosa Planella, F., O'Regan, K., Gastol, D., Widanage, W. D. and Kendrick, E.
(2020). Experimental data for _Development of Experimental Techniques for Parameterization of
Multi-scale Lithium-ion Battery Models_. Zenodo 4032561, CC BY 4.0.**
[Data](https://zenodo.org/records/4032561).
Discharges of three LG M50 cells at four currents, with their temperature. Molla's cell is fitted
to three of these runs; tests hold thinned copies of eight. The paper itself
([doi:10.1149/1945-7111/ab9050](https://doi.org/10.1149/1945-7111/ab9050)) was not read.

Reviewed 2026-12-27. The report and the papers were read in part, in the sections named here.
The equations of the synchronous motor in the frame of its rotor, space-vector modulation, the
equivalent circuit of a cell, the ring that breathes and the point source of sound are common
textbook knowledge, written without a particular source. No source code is copied.

### [50] Fuel cells, hydrogen tanks and hydrogen engines

**Vetter, R. and Schumacher, J. O. (2019). _Free open reference implementation of a two-phase
PEM fuel cell model_. Computer Physics Communications 234, 223–234.**
[Preprint](https://arxiv.org/abs/1811.09811). Source of the coefficients of the cell model:
exchange currents, conductivity and diffusion of water in the membrane, gas diffusion,
saturation pressure. No code is taken from their program.

**Springer, T. E., Zawodzinski, T. A. and Gottesfeld, S. (1991). _Polymer electrolyte fuel cell
model_. Journal of The Electrochemical Society 138, 2334.** Water uptake and drag of the membrane.
**Neyerlin, K. C. et al. (2006).** Exchange current of the oxygen reaction. Neither paper was
available: their formulas are quoted from Vetter and Schumacher.

**Zawodzinski, T. A. et al. _Water transport properties of fuel cell ionomers_. Los Alamos
National Laboratory** ([OSTI 5413080](https://www.osti.gov/servlets/purl/5413080)). Measured
conductivity of the membrane, used for comparison.

**Vetter, R. and Schumacher, J. O. (2018). _Experimental parameter uncertainty in PEM fuel cell
modeling. Part I: Scatter in material parameterization_.** [Preprint](https://arxiv.org/abs/1811.10091). Exchange
currents with their reference pressure.

**García-Salaberri, P. A. et al. (2024). _Local oxygen transport resistance in polymer electrolyte
fuel cells: origin, dependencies and mitigation_. Frontiers in Energy Research 12, 1357325.**
[doi:10.3389/fenrg.2024.1357325](https://doi.org/10.3389/fenrg.2024.1357325). Resistance of the
ionomer film on the platinum.

**Takahashi, T. et al. (2022). _Accelerated durability testing of fuel cell stacks for commercial
automotive applications: a case study_. Journal of The Electrochemical Society 169, 044523.**
[doi:10.1149/1945-7111/ac662d](https://doi.org/10.1149/1945-7111/ac662d). Voltage, platinum,
resistance and conditions of a vehicle stack, read from its figure 8 and table III.

**Lohse-Busch, H. et al. _Automotive fuel cell stack and system efficiency and fuel consumption
based on vehicle testing on a chassis dynamometer at minus 18 °C to positive 35 °C
temperatures_** (accepted manuscript, [OSTI 1606353](https://www.osti.gov/servlets/purl/1606353)).
Efficiency of the stack and of the system and power of the compressor, read from its figure 5.

**Sery, J. and Leduc, P. (2022). _Fuel cell behavior and energy balance on board a Hyundai Nexo_.
International Journal of Engine Research 23, 709–720** ([open copy](https://ifp.hal.science/hal-03694551)).
Voltage, efficiency and power of the compressor of a second car, read from its figures 7 to 9.

**Schwämmlein, J. N. et al. (2018). _Activity and stability of carbon supported PtxY alloys for the
ORR determined by RDE and single-cell PEMFC measurements_. Journal of The Electrochemical Society 165,
J3173.** [doi:10.1149/2.0221815jes](https://doi.org/10.1149/2.0221815jes). Activity of platinum
alloys as quoted there.

**Borup, R. et al. (2018). _FC-PAD: Fuel Cell Performance and Durability Consortium_. United
States Department of Energy, Annual Merit Review, FC135.**
[Slides](https://www.hydrogen.energy.gov/pdfs/review18/fc135_borup_2018_o.pdf). One measured
curve of a single cell, to which two numbers are fitted, and the thickness of the membrane,
platinum content and grain size of the cell of a production car.

**Thompson, S. T. et al. (2018). _Direct hydrogen fuel cell electric vehicle cost analysis_.
Journal of Power Sources** ([OSTI 1489250](https://www.osti.gov/servlets/purl/1489250)).
Total area of the cells of that car.

**Lemmon, E. W., Huber, M. L. and Leachman, J. W. (2008). _Revised standardized equation for
hydrogen gas densities for fuel consumption applications_. Journal of Research of the National
Institute of Standards and Technology 113, 341–350.**
[doi:10.6028/jres.113.028](https://doi.org/10.6028/jres.113.028). Density of hydrogen.
**NIST Chemistry WebBook, SRD 69.** Tabulated density, energy and entropy, used for comparison.

**Mohamed, M. et al. (2024). _A comprehensive experimental investigation of NOx emission
characteristics in hydrogen engine using an ultra-fast crank domain measurement_. Energies 17, 4141.**
[doi:10.3390/en17164141](https://doi.org/10.3390/en17164141). Cylinder pressure of an engine
running on hydrogen, read from its figure 7. **Mohamed, M. et al. (2024). _Hydrogen engine
insights_. SAE 2024-01-2611**
(accepted manuscript). Burning times of the same engine over the excess air.

The seepage of hydrogen through the membrane follows a formula from general knowledge that was
not checked against its source.

### [51] Ground that is grains only where something disturbs it

**Huzaifa Unjhawala, Luning Bakke, Harry Zhang, Michael Taylor, Ganesh
Arivoli, Radu Serban and Dan Negrut (2025). _A Physics-Based Continuum Model for
Versatile, Scalable, and Fast Terramechanics Simulation_. arXiv:2507.05643.**
**Daniel Holz, Thomas Beer and Torsten Kuhlen (2009). _Soil Deformation Models
for Real-Time Simulation: A Hybrid Approach_. VRIPHYS, 21–30.**
**Martin Servin, Tomas Berglund and Samuel Nystedt (2021). _A multiscale model
of terrain dynamics for real-time earthmoving simulation_. Advanced Modeling and
Simulation in Engineering Sciences 8, 11.**

`crates/molla-granular/src/ground` computes grains only in tiles near a tool, as
the active boxes of the first paper do, and treats soil at rest as a boundary, as
the other two do. The reach of a load uses the classical point and line loads on
an elastic half-space (Boussinesq 1885, Flamant 1892). The packed grains, their
stress on waking, the held border and the rules for rest are Molla's own. It is
an independent Rust implementation; no source code or figures were copied.

### [52] Pea pods, threshing beaters and pressed peas

**Muthamil Selvan, M. and Mani, I. (2020). Indian Journal of Agricultural Sciences 90(2).**
Sizes and masses of pea pods and peas, the roller gap of a sheller, and the 41.5 N
used as seam strength.

**Azadbakht, M., Ghajarjazi, E., Amiri, E. and Abdigaol, F. (2015). _Determination of
Some Physical and Mechanical Properties of Pofaki Variety of Pea_. International
Journal of Agricultural and Biosystems Engineering 9(5).**
[Record](https://zenodo.org/records/1100769). Force, deformation and work at which
fresh peas break between plates.

**Findura, P., Turan, J., Jobbágy, J., Angelovič, M. and Ponjican, O. (2013).
Research in Agricultural Engineering 59(2), 56–60.**
Share of damaged and pressed peas in the tank of a pea harvester at two speeds.

**Dusunceli, N. and Colak, O. U. (2008). Materials & Design 29(6), 1117–1124**, as
redrawn in **da Costa Haveroth, T. C., Haveroth, G. A., Bittencourt, M. L. and Boldrini, J. L.
(2022), [arXiv 2201.04002](https://arxiv.org/abs/2201.04002)**. Pull test of hard polyethylene to
5 % strain and back; the share of work given back is our own reading of that figure.

**Patents US 3709231, _Multi-beater thresher_ (O. L. Looker and others), and
US 4489735, _Threshing machine_ (Y. R. Akesson).**
[US 3709231](https://patents.google.com/patent/US3709231A/en) ·
[US 4489735](https://patents.google.com/patent/US4489735A/en).
Speeds of the beaters and the damage to the crop at three speeds; beater arms that
swing on their axles. Read as text of the scans; some numbers there cannot be read.

**Rataj, V., Jech, J. and Ponican, J. (1994). _The technological properties of the pea seeds_.
International Agrophysics 8, 299–303.** Share of its speed that a pea of 13 to 75 % moisture keeps on steel, concrete and
wood; our values are read off their figure.

Used by `pea_thresher` and `pea_belts` for sizes, loads, speeds and the bounce only. No drawing or design of a
machine is copied.

### [55] Wind

**Jakob Mann (1994). _The spatial structure of neutral atmospheric surface-layer
turbulence_. Journal of Fluid Mechanics 273, 141–168.**
[doi:10.1017/S0022112094001886](https://doi.org/10.1017/S0022112094001886).
Read in **Abhijit Chougule, Jakob Mann, Antonio Segalini and Ebba Dellwik (2015).
_Spectral tensor parameters for wind turbine load modeling from forested and
agricultural landscapes_. Wind Energy.**
[doi:10.1002/we.1709](https://doi.org/10.1002/we.1709).

**J. C. R. Hunt and J. M. R. Graham (1978). _Free-stream turbulence near plane
boundaries_. Journal of Fluid Mechanics 84, 209–235.**
[doi:10.1017/S0022112078000130](https://doi.org/10.1017/S0022112078000130).
The flow without rotation that keeps the ground closed to every wave.

**S. Sun (2020). _Quadrotor Fault Tolerant Flight Control and Aerodynamic Model
Identification_. Dissertation, Delft University of Technology.**
[doi:10.4233/uuid:f0bdac3d-376d-4b24-9241-3a1e35731373](https://doi.org/10.4233/uuid:f0bdac3d-376d-4b24-9241-3a1e35731373).
Chapter 3: the loads of a small rotor in moving air (`RotorAir::sun_2020`) and the
lean of a drone in a wind tunnel, read from figure 3.9 for a test.

**Mark K. R. Docton (1996). _The simulation of transient cross winds on passenger
vehicles_. Doctoral thesis, Durham University.** Table 9.2: coefficients of a car at
full scale over the yaw angle of the wind (`DOCTON_1996`); its roll moments are read
from figure 9.6.

**Eric Wohllaib (2021). _Procedural Grass in 'Ghost of Tsushima'_. Game Developers
Conference.** [Talk](https://gdcvault.com/play/1027214). Known from a description by
[Cain Rademan](https://cainrademan.github.io/Unity-Grass/), not from the talk itself. The
drawing of the grass in `wind_meadow` follows two of its ideas: one curved strip for each
blade, and normals that lean outwards so that the flat strip looks slightly round.

`molla-wind` draws the waves of its turbulence from Mann's tensor, with the eddy
length and shear of IEC 61400-1. The random choice of waves and the single gusts
are Molla's own. It is an independent Rust and WGSL implementation; no source
code or figures were copied.

### [56] Wind turbine rotors

**Hand, M. M., Simms, D. A., Fingersh, L. J., Jager, D. W., Cotrell, J. R., Schreck, S. and
Larwood, S. M. (2001). _Unsteady Aerodynamics Experiment Phase VI: Wind Tunnel Test
Configurations and Available Data Campaigns_. NREL/TP-500-29955.**
Shape of the test rotor, and lift and drag of the blade profile S809 (table A-7).

**Simms, D., Schreck, S., Hand, M. and Fingersh, L. J. (2001). _NREL Unsteady Aerodynamics
Experiment in the NASA-Ames Wind Tunnel: A Comparison of Predictions to Measurements_.
NREL/TP-500-29494.** Measured torque at 10 m/s, read from figure 8.

**Ning, S. A. (2014). _A simple solution method for the blade element momentum equations with
guaranteed convergence_. Wind Energy 17, 1327–1345.**
[doi:10.1002/we.1636](https://doi.org/10.1002/we.1636).
The one equation whose root is the angle of the flow.

**Viterna, L. A. and Corrigan, R. D. (1982). _Fixed pitch rotor performance of large horizontal
axis wind turbines_. NASA Lewis Research Center.**
Lift and drag beyond the measured angles.

`molla_wind::rotor` is an independent Rust implementation; no source code or figures were
copied.

### [57] Propellers

**Brandt, J. B., Deters, R. W., Ananda, G. K., Dantsker, O. D. and Selig, M. S. _UIUC Propeller
Data Site_, volume 1. University of Illinois at Urbana-Champaign.**
[Data](https://m-selig.ae.illinois.edu/props/propDB.html).
Thrust and power of a propeller of 19 by 12 inches, standing and in a wind tunnel. Source of
`Coefficients::PITCH_12_OF_19` in `molla_wind::propeller` and of the values its tests compare with.

### [58] Rocket jets on dusty ground

**Philip Metzger. _Erosion rate of lunar soil under a landing rocket_, part 1: _identifying the
rate-limiting physics_, and part 2: _benchmarking and predictions_. 2024.**
[arXiv:2403.18583](https://arxiv.org/abs/2403.18583), [arXiv:2403.18584](https://arxiv.org/abs/2403.18584).
Erosion rule, soil values and the eroded masses that `molla_granular::erosion` is tested against.

**Robert E. Hutton. _Comparison of Soil Erosion Theory with Scaled LM Jet Erosion Tests_. NASA CR-66704,
1968.** [NTRS 19690001354](https://ntrs.nasa.gov/citations/19690001354).
Leonard Roberts' equations for the gas under a descent engine, used in `molla_granular::jet`.

**John E. Lane and Philip T. Metzger. _Estimation of Apollo lunar dust transport using optical
extinction measurements_. 2015.** [arXiv:1503.00154](https://arxiv.org/abs/1503.00154).
The earlier estimate of 2.6 t for one landing, given in the book beside the newer one.

**Christopher Immer et al. _Apollo video photogrammetry estimation of plume impingement effects_.
2008.** [NTRS 20130012063](https://ntrs.nasa.gov/citations/20130012063).
Angle of the dust sheet over the ground in `moon_landing`.

Reviewed 2026-12-27. Equations and values only. The sharing of momentum between gas and dust, the
drawing of the dust and the lander are Molla's own.

### [48] Explicit bonded cells, green wood and wind on trees

- D. O. Potyondy and P. A. Cundall, *A bonded-particle model for rock*,
  International Journal of Rock Mechanics and Mining Sciences 41, 2004:
  cells joined by bonds with their own strength, stepped explicitly.
- P. A. Cundall and O. D. L. Strack, *A discrete numerical model for granular
  assemblies*, Géotechnique 29, 1979: contact springs with sliding friction.
- Forest Products Laboratory, *Wood Handbook*, FPL-GTR-282, 2021: stiffness
  and strength of green American beech.
- S. Vollsinger, S. J. Mitchell, K. E. Byrne, M. D. Novak and M. Rudnicki,
  *Wind tunnel measurements of crown streamlining and drag relationships for
  several hardwood species*, Canadian Journal of Forest Research 35, 2005:
  drag coefficient of 0.15 to 0.22 at 20 m/s.
  DOI: <https://doi.org/10.1139/x05-051>
- J. C. Jenkins, D. C. Chojnacky, L. S. Heath and R. A. Birdsey,
  *National-scale biomass estimators for United States tree species*, Forest
  Science 49, 2003: mass above ground and of the leaves of a beech.
- T. Jackson and others, *An architectural understanding of natural sway
  frequencies in trees*, Journal of the Royal Society Interface 16, 2019:
  measured sway of free-standing broadleaf trees and their leaf mass.
  DOI: <https://doi.org/10.1098/rsif.2019.0116>
- A. Gavranović, S. Bogdan, M. Lanšćak, I. Čehulić and M. Ivanković, *Seed Yield
  and Morphological Variations of Beechnuts in Four European Beech Populations in
  Croatia*, South-east European Forestry 9(1), 2018: height, stem diameter and
  crown size of dominant beech trees. DOI: <https://doi.org/10.15177/seefor.18-06>
- R. Grote, *Foliage and branch biomass estimation of coniferous and deciduous tree
  species*, Silva Fennica 36(4), 2002: mass of the leaves and leafy twigs of
  beeches.
- A. L. Shigo, *How tree branches are attached to trunks*, Canadian Journal of
  Botany 63, 1985: the collars of branch and trunk wood around the foot of a
  branch.
- Northern Tornadoes Project, *Enhanced Fujita Scale, Damage Indicators and
  Degrees of Damage (Canadian Implementation)*, revision 3d, 2026: gusts at which
  limbs of trees break.
- Nop and others, *Forests* 15(1), 150, 2024: bending strength, stiffness and work of green
  European beech. DOI: <https://doi.org/10.3390/f15010150>
- B. Bohannan, 1966, cited second-hand: strength of wood in bending falls with size.
- Louf, Nelson, Kang, Song, Zehnbauer and Jung, *How wind drives the correlation between leaf
  shape and mechanical properties*, Scientific Reports 8, 16314, 2018: section of the joint
  between stalk and twig. DOI: <https://doi.org/10.1038/s41598-018-34588-0>
- S. G. Gwanpua and others, *Slow softening of Kanzi apples is associated with preservation of
  pectin integrity in middle lamella*, manuscript, KU Leuven: strength of apple flesh in tension.
- E. Virot, A. Ponomarenko, É. Dehandschoewercker, D. Quéré and C. Clanet,
  *Critical wind speed at which trees break*, Physical Review E 93, 023001,
  2016: breakage near 42 m/s, whatever the size of the tree.
  DOI: <https://doi.org/10.1103/PhysRevE.93.023001>

### [62] Separated grains and the density of loose soil

**Andre Pradhana Tampubolon, Theodore Gast, Gergely Klár, Chuyuan Fu, Joseph
Teran, Chenfanfu Jiang and Ken Museth (2017). _Multi-species simulation of
porous sand and water mixtures_. ACM Transactions on Graphics 36(4), 105.**
[doi:10.1145/3072959.3073651](https://doi.org/10.1145/3072959.3073651).
Section 4.3.4: the volume that a point gained while it was pulled apart is kept
and used up when it is pressed together again. `volume_gain` in `molla-granular`
is this number.

**Sachith Dunatunga and Ken Kamrin (2015). _Continuum modelling and simulation
of granular flows through their many phases_. Journal of Fluid Mechanics 779,
483-513.** [arXiv:1411.5447](https://arxiv.org/abs/1411.5447).
Below a critical density the grains have lost contact and carry nothing. The
rule of `loose_density` uses this criterion for crumbled soil. In the paper a
point takes its density from its own motion; here it is counted from the grains
around it, and the limit on what a grain remembers is Molla's own.

**Ponjičan et al. (2009). _Tillage using a rotary tiller and its effect on soil
volume weight_. Letopis naučnih radova 33(1), 175-183.**
Table 1, the density before and after a rotary tiller, gives the value 0.78.

### [63] Soil that keeps ruts

**A. Tolón Becerra et al. (2010). _Soil compaction distribution under tractor
traffic in almond (Prunus amigdalus L.) orchard in Almería España_. Soil &
Tillage Research 107, 49-56.**
Table 3, rut depths after 1 to 8 passes, gives the exponent 5.6 of repeated
passes. Figure 2, density over depth, gives the estimate of the share of a rut
that is pushed aside.

**A. Tolón-Becerra et al. (2012). _Subsoil compaction from tractor traffic in an
olive (Olea europea L.) grove in Almería, Spain_. Soil Use and Management.**
[doi:10.1111/sum.12002](https://doi.org/10.1111/sum.12002).
Figure 2, rut depths of three tractors, which the tests compare with.

**Project Chrono, SCM terrain.** Its documentation describes soil that is laid
at the edge of a contact and erodes outwards. The rules of `molla-terrain` are
written from that description; no code was reused.

## Citation and attribution notes

Suggested short attribution:

> Molla is based on and extends ideas, algorithms, reference implementations,
> and tests from ZOZO's Contact Solver (PPF), NVIDIA PhysX, Newton, NVIDIA
> Warp, and Helios, with additional references acknowledged in this document.
> PPF is the primary acknowledged source for the barrier-contact work.
> The implementations are adapted for Rust, WGSL, and wgpu rather than being
> unchanged versions of the upstream engines.

For research using a particular method, cite its original paper as well as
the relevant software. Software titles and authors above follow upstream
citation metadata where available. Record the version or commit actually
used in an experiment; the bibliography does not pin Molla to those
projects' current default branches. Source links were reviewed on
2026-11-15.

These acknowledgements do not replace upstream copyright notices, license
texts, or attribution requirements for redistributed code or assets.
References, dependencies, and any copied or modified material retain their
respective licensing requirements; this document does not relicense them.
