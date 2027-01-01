# Feature flags

molla keeps feature flags small and physics-focused. There are no importer,
model-file, binding or external-solver features.

## `molla` features

### `gpu` *(default)*

Turns on the `gpu` feature of every member crate: `wgpu` 30, GPU kernels,
`Engine`, and the `new_gpu` solver and sensor constructors. Without it only
the CPU paths build:

```bash
cargo check -p molla --no-default-features
```

### `russell`

Forwards to `molla-fem/russell` and enables the pure-Rust dense LU direct
solver `molla::fem::DirectSolver` (capped at `MAX_DIRECT_DIM`). No
SuiteSparse or LAPACKE is needed.

## Matrix

| Feature | Default | Pulls | Gates |
|---------|---------|-------|-------|
| `gpu` | yes | `wgpu` in every member | GPU kernels, solvers, sensors |
| `russell` | no | nothing | `fem::DirectSolver` |
