# General actuators

molla has one actuator model, `GeneralActuator` (in `molla_sim::actuator`,
re-exported from `molla::actuators`). It follows MuJoCo's general actuator:
each actuator has a transmission, activation dynamics, an affine gain and an
affine bias, and a few optional extras taken from Newton's actuator
library (PID integral, control delay, state-dependent force limits).

```text
ctrl → clamp → delay line → activation dynamics → gain · input + bias (+ ki · ∫e)
     → force range → limit → gear · force onto the transmission
```

## Force law

For actuator length `l` and velocity `v` (the transmission coordinate times
the gear):

```text
gain = g0 + g1 · l + g2 · v           (ActuatorGain::Affine, or Fixed(g0))
bias = b0 + b1 · l + b2 · v           (ActuatorBias::Affine, or None)
f    = gain · input + bias
```

`input` is the control for actuators without dynamics, otherwise the
activation. `act_early` uses the activation of the current step instead of
the previous one.

| Dynamics                     | Activation rate                     |
|------------------------------|-------------------------------------|
| `None`                       | none; the control is the input      |
| `Integrator`                 | `ctrl`                              |
| `Filter { tau }`             | `(ctrl - act) / tau`, Euler         |
| `FilterExact { tau }`        | same rate, exact exponential update |
| `Muscle { .. }`              | MuJoCo muscle activation            |
| `IntegralError { ki, imax }` | `ctrl - length`, PID integral       |

Ranges are optional: `with_ctrl_range`, `with_force_range` and
`with_act_range`. An `IntegralError` activation without an `act_range` is
clamped to `±imax`.

## Shortcuts

| Constructor                  | Meaning                                         |
|------------------------------|-------------------------------------------------|
| `motor`                      | `f = ctrl`                                      |
| `position(kp, kv)`           | `f = kp (ctrl - l) - kv v`                      |
| `velocity(kv)`               | `f = kv (ctrl - v)`                             |
| `pid(kp, ki, kd, imax)`      | position servo plus `ki ∫(ctrl - l)` with anti-windup |
| `filtered_position_servo`    | position servo behind a first-order filter      |
| `intvelocity(kp, kv, range)` | integrated velocity command into a position servo |
| `damper(kv, max)`            | `f = -kv · ctrl · v`, ctrl in `[0, max]`        |
| `cylinder(area, tau, bias)`  | pneumatic or hydraulic cylinder                 |
| `muscle(curve, ranges)`      | MuJoCo muscle                                   |
| `adhesion(body, gain, max)`  | adhesion on the contacts of a body              |

Transmissions: `Joint`, `JointInParent`, `Tendon`, `Site` (with an optional
reference site), `SliderCrank` and `Body` (adhesion).

## Delay and limits

`with_delay(n)` lags the control by exactly `n` steps. Until `n` controls
have been pushed the oldest one is used, and `n = 0` uses the current
control.

`with_limit` bounds the force after the force range:

- `ActuatorLimit::DcMotor { stall, no_load_speed, corner_velocity }`: the
  four-quadrant envelope `[stall(-1 - v/v0), stall(1 - v/v0)]`, with `v`
  clamped to `±corner_velocity`.
- `ActuatorLimit::Table { lengths, efforts }`: a symmetric bound interpolated
  linearly in the actuator length and held at the ends.

## Actuator constants

Muscles read two constants that depend on the model: the actuator length
range, and `acc0`, the norm of the acceleration that a unit actuator force
produces in the initial configuration (`|M⁻¹ · moment|`). A `MuscleCurve`
with a negative `force` (the default, with `scale = 200`) has a peak force
of `scale / acc0`. `molla_solvers` computes both, as MuJoCo's compiler does:

```rust
let opt = LengthRangeOptions::default();          // muscles only, keep set ranges
compile_actuator_constants(&mut model, &opt)?;    // the model's own actuators
set_actuator_constants(&mut model, &mut actuators, &opt)?;   // a host list
```

With `use_limit`, a limited hinge, slide or tendon transmission copies its
limits (times the gear). Otherwise each direction is simulated without
contacts: from the initial configuration, the actuator is pushed with the
force that gives an acceleration of `accel` (default 20), with the velocity
decayed by `exp(-dt / time_constant)` each step, for `total_time` seconds.
Gravity, joint damping, springs, effort limits and cable muscles are off,
and joint limits stay on. The extremes over the last `interval` seconds form
the range, and each side must vary by less than `tolerance` of it, otherwise
the call fails. Call this before uploading the model to a device: it edits
the model during the simulation and then restores it.

## CPU bank

`GeneralActuatorBank` owns a list of actuators and their activations, and
adds the generalized forces into a `Control`:

```rust
let mut bank = GeneralActuatorBank::from_model(&model);
let states = bank.apply(&model, &state, &ctrl, dt, &mut control)?;
```

Actuators added with `ModelBuilder::add_actuator` are compiled into the
model; `from_model` builds a bank from them.

## GPU bank

`GpuActuatorBank` (feature `gpu`) runs the same law on the device for
actuators on hinge and slide joints, with fixed or affine gains, no or
affine biases, and any dynamics except muscle. Muscles and tendon, site,
slider-crank and body transmissions run on the CPU bank.

```rust
let mut bank = GpuActuatorBank::from_host(&engine, &model, &cpu_bank)?;
bank.set_ctrl(&engine, &ctrl)?;
bank.step(&engine, &state, &mut control, dt)?;   // adds into control.joint_force
let (activations, forces) = bank.read(&engine)?;
```

`from_host` starts from the host bank's activations and delay lines, and
`overwriting(true)` zeroes `control.joint_force` before adding. Neural
controllers write the control buffer on the device; see
[Neural controllers](./neural.md).

Parity with the CPU bank is checked in
`crates/molla-actuators/tests/actuator_bank_gpu.rs`
(`make test-model-layer-gpu`).
