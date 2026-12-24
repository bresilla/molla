# Neural controllers

molla ships two on-device neural controllers that run a pre-trained
policy and write its outputs into the controls of a
[`GpuActuatorBank`](./general.md#gpu-bank), with no host round trip:

- **`ControllerNeuralMlp`** (Stage 18.1) — fixed-architecture
  3-layer feed-forward MLP with `tanh` non-linearities.
- **`ControllerNeuralLstm`** (Stage 31) — single-cell LSTM forward
  pass + linear output projection, hidden + cell state carried on
  the device across substeps.

Output `i` becomes control `targets[i]` of the bank, so the policy can
command motors, position servos, PID loops or any other actuator, and the
bank's ranges, delay and limits apply to it.

Source: `crates/molla-actuators/src/controller_neural_mlp.rs`,
`controller_neural_lstm.rs`. Shaders:
`shaders/actuator_neural_mlp.wgsl` + `actuator_neural_mlp_scatter.wgsl`,
`shaders/actuator_neural_lstm.wgsl`.

## MLP — `ControllerNeuralMlp`

Architecture (hard-coded in WGSL):

```text
y = W3 · tanh(W2 · tanh(W1 · x + b1) + b2) + b3
```

Configurable sizes via `ControllerNeuralMlpConfig` (`input_dim`,
`hidden_dim ≤ 256`, `output_dim`). All three dims are bumped to a
shared `MAX_HIDDEN` constant in the WGSL kernel; recompilation isn't
needed to switch dimensions, only `hidden_dim ≤ 256` is enforced.

```rust
pub struct ControllerNeuralMlpConfig {
    pub input_dim: u32,
    pub hidden_dim: u32,   // <= 256
    pub output_dim: u32,
}

pub struct MlpWeights<'a> {
    pub w1: &'a [Real], pub b1: &'a [Real],
    pub w2: &'a [Real], pub b2: &'a [Real],
    pub w3: &'a [Real], pub b3: &'a [Real],
}
```

Row-major layout:

| Slab | Shape                       | Length             |
|------|-----------------------------|--------------------|
| w1   | `[hidden_dim × input_dim]`  | `H · I` elements   |
| b1   | `[hidden_dim]`              | `H` elements       |
| w2   | `[hidden_dim × hidden_dim]` | `H · H` elements   |
| b2   | `[hidden_dim]`              | `H` elements       |
| w3   | `[output_dim × hidden_dim]` | `O · H` elements   |
| b3   | `[output_dim]`              | `O` elements       |

`controller.expected_weight_dims()` returns the exact tuple so callers can size
their tensors without re-deriving the math.

### Per-step contract

`step(&engine, &mut bank)` runs the forward pass, then a scatter dispatch
(`actuator_neural_mlp_scatter.wgsl`) copies `outputs[i]` into control
`targets[i]` of the bank. The controller owns:

- The `inputs` buffer (`input_dim` floats), pushed each step with
  `set_inputs(queue, values)`; typical sources are proprioceptive sensors
  (joint angles, IMU readings) and task observations.
- The `outputs` buffer (`output_dim` floats), readable with
  `download_outputs(...)`.
- The six weight slabs (immutable after `set_weights`).
- The `targets` map (`output[i] → bank control targets[i]`). Duplicate
  targets are rejected at construction, and `step` rejects a bank with
  fewer actuators than the largest target.

```rust
let cfg = ControllerNeuralMlpConfig {
    input_dim: 24, hidden_dim: 128, output_dim: 12,
};
let servos: Vec<GeneralActuator> = joints
    .iter()
    .map(|&j| GeneralActuator::position("servo", Transmission::Joint(j), 80.0, 4.0))
    .collect();
let mut bank = GpuActuatorBank::new(&engine, &model, &servos)?.overwriting(true);
let targets: Vec<u32> = (0..12).collect();
let mut mlp = ControllerNeuralMlp::new(&engine, cfg, &targets)?;
mlp.set_weights(&device, &queue, &MlpWeights { w1, b1, w2, b2, w3, b3 })?;

for _ in 0..n_steps {
    let obs = build_observation(&state, &sensors);
    mlp.set_inputs(&queue, &obs)?;
    mlp.step(&engine, &mut bank)?;                  // policy outputs → servo targets
    bank.step(&engine, &state, &mut control, dt)?;  // servo forces → joint_force
    solver.step(&model, &state, &control, &contacts, dt, &mut next)?;
}
```

## LSTM — `ControllerNeuralLstm`

Single-cell recurrence with a linear output projection. The hidden
state `h_t` and cell state `c_t` live on the device across substeps,
so the controller can express stateful policies without any host
round-trip per step.

```text
i_t = σ(W_i · x_t + U_i · h_{t-1} + b_i)
f_t = σ(W_f · x_t + U_f · h_{t-1} + b_f)
g_t = tanh(W_g · x_t + U_g · h_{t-1} + b_g)
o_t = σ(W_o · x_t + U_o · h_{t-1} + b_o)
c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
h_t = o_t ⊙ tanh(c_t)
y_t = W_y · h_t + b_y
```

`LstmWeights` lays out all 14 slabs (per gate: `w_g` input-projection
`H × I`, `u_g` recurrent-projection `H × H`, `b_g` bias `H` × four
gates, plus the output linear `w_y` `O × H` and `b_y` `O`).
`controller.expected_weight_dims()` returns the same shape as a
`LstmWeightDims` struct so callers can iterate / zip with named
fields.

### Hidden-state reset

`reset_hidden_state(...)` zeros both `h` and `c` on the device.
Call at episode boundaries — without it the policy effectively
"remembers" context from the previous trajectory, which is exactly
the wrong inductive bias for an off-policy RL replay buffer.

```rust
let cfg = ControllerNeuralLstmConfig {
    input_dim: 24, hidden_dim: 64, output_dim: 12,
};
let mut lstm = ControllerNeuralLstm::new(&engine, cfg, &targets)?;
lstm.set_weights(&device, &queue, &LstmWeights { ..weights })?;

for episode in 0..n_episodes {
    lstm.reset_hidden_state(&engine)?;
    for _ in 0..n_steps {
        let obs = build_observation(&state, &sensors);
        lstm.set_inputs(&queue, &obs)?;
        lstm.step(&engine, &mut bank)?;
        bank.step(&engine, &state, &mut control, dt)?;
    }
}
```

## Weight loading

Both controllers expect row-major weight slabs and validate the
total length at `set_weights` time. The mismatch error includes both
the expected and actual lengths so a bad weight slab shows up at load rather
than at the first frame of inference.

Weight slabs are row-major:

- Dense layer weights use `[out, in]` order and flatten row-major.
- Recurrent matrices use the gate order documented on `LstmWeights`.
- Recurrent state should always be initialised by the controller
  itself (`new` zeros `h_state` and `c_state`); don't try to load it
  from a checkpoint.

## Target uniqueness

Each `targets[i]` must be unique inside one controller, or the scatter
writes race; a duplicate is a `Solver` error at construction. `step`
returns a `Solver` error when a target is outside the bank.

## Cross-references

- [`General actuators`](./general.md): the actuators the policy commands.
- [`Differentiable physics / Tape-based autograd`](../autograd/tape.md)
  — train or tune policies inside molla using the autograd tape.
