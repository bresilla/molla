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

### Soil solver variants

`batched-soil-projection`, `ordered-sticking-nodes` and
`row-parallel-newton-preparation` forward to the features of the same name in
`molla-solvers`; each implies `gpu`. They select alternative GPU paths in the
coupled rigid–soil solver. `molla-solvers` has more such switches (the
`*-newton` chain, `resource-counters`, `autograd`, ...); enable them on
`molla-solvers` directly.

## Matrix

| Feature | Default | Pulls | Gates |
|---------|---------|-------|-------|
| `gpu` | yes | `wgpu` in every member | GPU kernels, solvers, sensors |
| `russell` | no | nothing | `fem::DirectSolver` |
| `batched-soil-projection` | no | `gpu` | batched soil contact projection |
| `ordered-sticking-nodes` | no | `gpu` | ordered MPM sticking-node coupling |
| `row-parallel-newton-preparation` | no | `gpu` | row-parallel soil Newton preparation |
