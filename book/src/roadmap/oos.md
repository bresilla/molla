# Out of scope

This page is the current physics-only non-goal list. Items here are design
decisions, not gaps.

## External formats and asset pipelines

molla does not own robot/scene/mesh importers or exporters. Build rigid
scenes with `RigidSceneBuilder` or `ModelBuilder` and FEM meshes with the
native grid builders. Applications that load assets (gearbox, through USD)
translate them into these builders.

## External solver wrappers and native shims

molla ships native Rust + WGSL physics. It does not wrap third-party physics
engines or add native ABI shims just to reach another solver.

## External language bindings and tensor-framework bridges

molla is Rust-first. No language binding layer, tensor bridge, or foreign
autograd framework is part of the engine surface. Learned controllers consume
plain row-major weight slabs and run through native actuator kernels.

## Renderers and recording/replay

molla has no renderer and no record/replay system. The `examples/` package draws
its examples with its own small `wgpu` renderer, but it is a separate
package that nothing in the library depends on.

## Non-portable GPU features

The GPU contract is portable `wgpu`/WGSL. Vendor-only matrix units,
multi-device peer access, and backend-specific command capture stay out until
they become portable across the backends molla targets.
