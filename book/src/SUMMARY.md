# Summary

[Introduction](./introduction.md)

[Release 0.1.1](./release_0_1_1.md)
[Release 0.1.0](./release_0_1_0.md)

---

# Foundations

- [Architecture overview](./architecture/overview.md)
  - [Workspace layout](./architecture/workspace.md)
  - [Crate boundaries](./architecture/crates.md)
  - [Feature flags](./architecture/features.md)
  - [Build & test commands](./architecture/build.md)
  - [Design rules](./architecture/design_rules.md)

---

# Math & Numerics

- [Vectors, matrices, transforms](./math/types.md)
- [Spatial algebra](./math/spatial.md)
- [Small-matrix decompositions](./math/dense3.md)
- [Sparse linear algebra](./math/sparse.md)
  - [BsrMatrix (CPU)](./math/bsr_cpu.md)
  - [BsrGpu (GPU)](./math/bsr_gpu.md)
  - [SpGEMM design](./math/spgemm.md)
- [Iterative solvers](./math/iterative.md)
- [Optimizers](./math/optim.md)
- [Graph coloring](./math/coloring.md)
- [Scan & 64-bit radix sort](./math/scan_sort.md)

---

# Compute & GPU

- [GPU runtime](./compute/runtime.md)
- [Storage abstractions](./compute/storage.md)
- [Kernel infrastructure](./compute/kernels.md)
- [Tile compute primitives](./compute/tile.md)
- [Persistent-buffer pattern](./compute/persistent.md)

---

# Geometry & Collision

- [Shape primitives](./geometry/shapes.md)
- [Convex hull builder](./geometry/hull.md)
- [BVH](./geometry/bvh.md)
- [Spatial hash](./geometry/spatial_hash.md)
- [Broad phase](./geometry/broad_phase.md)
- [Narrow phase](./geometry/narrow_phase.md)
  - [GJK](./geometry/gjk.md)
  - [EPA](./geometry/epa.md)
  - [MPR](./geometry/mpr.md)
- [Contact reduction](./geometry/contact_reduction.md)
- [Block terrain](./geometry/block_field.md)
- [Sparse grids (NanoVDB-equivalent)](./geometry/sparse_grid.md)
- [Marching cubes & SDF baking](./geometry/sdf.md)
- [Mesh decimation](./geometry/decimate.md)
- [Gaussian splats](./geometry/gaussian_splat.md)
- [Soft contact pipeline](./geometry/soft_contact.md)
- [Hydroelastic contact](./geometry/hydroelastic.md)

---

# Simulation Core

- [Data model](./sim/model.md)
- [ModelBuilder](./sim/builder.md)
- [Joints](./sim/joints.md)
  - [Revolute / Prismatic / Fixed / Free](./sim/joints_basic.md)
  - [Ball / D6 / Distance](./sim/joints_multi_dof.md)
  - [CABLE joint](./sim/joints_cable.md)
  - [Joint mimic](./sim/joints_mimic.md)
- [Articulation (Featherstone ABA)](./sim/featherstone.md)
- [CRBA / RNEA / Jacobian](./sim/spatial_kernels.md)
- [Analysis queries](./sim/analysis.md)
- [Inverse kinematics](./sim/ik.md)
- [Saved states and sleeping parts](./sim/saved_states.md)

---

# Solvers

- [Solvers overview](./solvers/overview.md)
- [Semi-implicit integrator](./solvers/semi_implicit.md)
- [XPBD](./solvers/xpbd.md)
- [VBD](./solvers/vbd.md)
- [Granular media](./solvers/granular.md)
- [Barrier-Newton contact (IPC)](./solvers/barrier_newton.md)
- [Rigid impacts](./solvers/impacts.md)
- [Accuracy on the graphics card](./solvers/card_accuracy.md)
- [Convex constraint solver](./solvers/convex_constraints.md)
- [Fluids coupled to rigid bodies](./solvers/sph_coupling.md)
- [Ropes and nets](./solvers/ropes.md)
- [Wind](./solvers/wind.md)
- [Wings in air and water](./solvers/flapping_wings.md)
- [Wind turbine rotor](./solvers/wind_turbine.md)

---

# Finite-Element Method

- [FEM overview](./fem/overview.md)
- [Mesh & function spaces](./fem/mesh.md)
- [Quadrature rules](./fem/quadrature.md)
- [Element matrices](./fem/elements.md)
- [Assembly](./fem/assembly.md)
- [Boundary conditions](./fem/bc.md)
- [Solvers](./fem/solvers.md)
- [Higher-order elements (P2)](./fem/p2.md)
- [Discontinuous Galerkin](./fem/dg.md)
- [Stokes & Navier-Stokes](./fem/stokes_ns.md)
- [Mixed (u, p) elasticity](./fem/mixed_elasticity.md)
- [APIC FEM-MPM coupling](./fem/apic.md)
- [Adjoint / differentiable FEM](./fem/adjoint.md)
- [Adaptive mesh refinement (AMR)](./fem/amr.md)
- [GPU FEM elasticity](./fem/elasticity_gpu.md)
- [Magnetostatics — H(curl) Nedelec](./fem/magneto.md)
- [Eddy currents (time-harmonic Maxwell)](./fem/eddy.md)
- [Multigrid (geometric, AMG, AMS)](./fem/multigrid.md)
- [Nonconforming meshes](./fem/nonconforming.md)
- [Signorini hard contact](./fem/signorini.md)
- [Coulomb friction](./fem/friction.md)
- [Phase-field fracture](./fem/phase_field.md)

---

# Sensors

- [Geometry, frames and numerical contracts](./sensors/contracts.md)
- [Raycaster](./sensors/raycaster.md)
- [Sensor geometry snapshots](./sensors/scene.md)
- [LiDAR](./sensors/lidar.md)
- [TiledCamera](./sensors/tiled_camera.md)
- [GPU image processing](./sensors/image_processing.md)
- [GPU point-cloud processing](./sensors/cloud_processing.md)
- [Selected point-cloud export](./sensors/cloud_export.md)
- [GPU spatial bins and reductions](./sensors/cloud_grid.md)
- [GPU class and instance annotation](./sensors/annotation.md)
- [IMU](./sensors/imu.md)
- [Generic sensors (Webots set)](./sensors/generic_sensors.md)
- [Radar and sonar](./sensors/radar_sonar.md)
- [Asynchronous sensor readback](./sensors/readback.md)
- [Sensor device loss and recovery boundaries](./sensors/device_lifecycle.md)
- [Leased GPU snapshots](./sensors/snapshot.md)
- [Direct leased sensor outputs](./sensors/device_results.md)
- [Simulation-time scheduling](./sensors/scheduler.md)
- [Per-frame sensor latency measurements](./sensors/latency_benchmarks.md)
- [Camera and processing-chain latency](./sensors/camera_latency_benchmarks.md)
- [LiDAR cloud/grid-chain latency](./sensors/cloud_latency_benchmarks.md)
- [Physics and sensor combined-load measurements](./sensors/physics_latency_benchmarks.md)
- [Contact sensor](./sensors/contact_sensor.md)
- [Frame transform](./sensors/frame_transform.md)

---

# Actuators & Control

- [General actuators](./actuators/general.md)
- [Neural controllers](./actuators/neural.md)
- [Muscle (Hill-type + SEE)](./actuators/muscle.md)
- [Rigid-world devices (Webots set)](./actuators/devices.md)

---

# Terrain

- [molla-terrain overview](./terrain/overview.md)

---

# Vehicle

- [molla-vehicle overview](./vehicle/overview.md)
- [Suspension](./vehicle/suspension.md)
- [Soil that stays changed](./vehicle/soil.md)
- [molla-combustion overview](./combustion/overview.md)
- [molla-electric overview](./electric/overview.md)
- [molla-fuelcell overview](./fuelcell/overview.md)

---

# Differentiable Physics

- [Differentiable stepping](./autograd/differentiable.md)
- [Tape-based autograd](./autograd/tape.md)
- [Featherstone adjoint](./autograd/featherstone.md)
- [MPM adjoint](./autograd/mpm.md)
- [FEM adjoint](./autograd/fem.md)
- [Raycast adjoint](./autograd/raycast.md)
- [Differentiable Gaussian splat renderer](./autograd/splat.md)

---

# Examples

- [Examples](./examples/overview.md)
  - [Scenes and checks](./examples/scenes.md)
  - [Apple tree](./examples/apple_tree.md)
    - [Apple tree video](./examples/apple_tree_showcase.md)
  - [Leafy tree](./examples/leafy_tree.md)
    - [Leafy bending detail](./examples/leafy_detail.md)
  - [Big trees](./examples/big_trees.md)
    - [Tractor pulls a tree over](./examples/tractor_tree.md)
  - [Drone orchard](./examples/drone_orchard.md)
    - [Drone flight](./examples/drone_flight.md)
    - [Agricultural spray](./examples/ag_spray.md)
  - [Robot bird](./examples/robot_bird.md)
  - [Cable lab](./examples/cable_lab.md)
  - [Humanoids on stepped hills](./examples/humanoid_hills.md)
  - [Inside an electric motor](./examples/motor_field.md)
  - [From battery to wheels](./examples/battery_to_wheels.md)
  - [Wind lifts a weight](./examples/wind_lifts.md)
  - [Inside a fuel cell](./examples/hydrogen_cell.md)
  - [Fuel cell tractor in the hills](./examples/tractor_hydrogen.md)

---

# Testing & Performance

- [Test strategy & Newton oracle](./testing/strategy.md)
- [CPU/GPU parity testing](./testing/parity.md)
- [Finite-difference gradient checks](./testing/fd_gradients.md)
- [Benchmarks](./testing/benchmarks.md)
- [GPU port status matrix](./testing/gpu_status.md)

---

# Roadmap

- [Stage history](./roadmap/stages.md)
- [Open items](./roadmap/open.md)
- [Out-of-scope](./roadmap/oos.md)

---

[About this book](./about.md)
