# molla-electric

Electric drives simulated from the charge in the cells to the torque on the shaft, and back.

## Battery

`Cell` is an equivalent circuit: an open-circuit voltage over the charge, a series resistance and
two lags, each a resistance beside a capacitor. The resistances fall with temperature. `Battery`
puts cells in series and parallel. Every cell keeps its own charge, temperature, capacity and
resistance; the cells of a group share one voltage, so a weak cell gives less and its neighbours
more.

```rust
use molla_electric::*;

let battery = Battery::new(Cell::energy_21700(), 96, 20).scattered(0.005, 0.02, 1);
let mut state = battery.resting(0.8, 298.15);

// Every step: ask for a power, positive out of the battery, negative into it.
let limits = battery.limits(&state, dt);
let step = battery.step(&mut state, Demand::Power(30e3), dt);
println!("{:.0} V, {:.0} A, {:.1} %", step.voltage, step.current, 100.0 * battery.fraction(&state));
```

A demand beyond the limits is cut, and `step.limited` says so. The limits hold the voltage and the
current of every single cell inside its range and fall to zero for cells that are too hot.

`state.tally` keeps the books: `chemical = given - taken + heat`. A step uses the exact integral of
the voltage over the charge, so charge and energy agree to rounding for any length of step.

Heat from the change of entropy is left out, and ageing too.

## Motor and inverter

`Motor` is a synchronous motor with magnets inside its rotor. Its state is the flux linkage in the
frame of the rotor. `FluxMap` gives the currents as the gradient of a field energy, with iron that
saturates; the torque of the magnets and the reluctance torque both follow from it. `Aim` finds the
smallest currents for a torque. When the speed needs more voltage than there is, it weakens the
field.

Losses: copper by the temperature of the windings, laminations by frequency and flux, and a constant
drag. The split between laminations and drag is uncertain, their sum is fitted to measurements.

`Inverter` gives the mean losses of the switches. `Bridge` resolves every pulse instead, for a close
look at the ripple. `Gap` rebuilds the field between rotor and stator from the current in every slot.

## Driving machines

`ElectricDrive` joins battery, inverter and motor. With its feature `electric`, `molla-vehicle`
accepts it as the engine of a `Driveline`:

```rust
let drive = ElectricDrive::new(battery, Inverter::traction_60kw(), Motor::traction_60kw())?;
let line = Driveline { engine: drive.into(), ..line };
```

The throttle goes from -1 to 1. Below zero the motor brakes, whichever way it turns, and charges the
battery. `ElectricDrive::range` gives the torque available now, and `split_braking` shares a wanted
braking torque between the motor and the friction brakes. The motor needs
no clutch: let the coupling grip at every speed with `engage` far below zero, and give the gearbox one
gear.

## Several machines on one battery

A `Machine` is an inverter and a motor without a battery. Turned by its shaft with a negative pedal it
is a generator. A `Line` is one battery that any number of machines and sources share:

```rust
let mut drawn = -stack_power;                       // a source counts as negative
let supply = line.supply(&line_state, drawn, dt);   // voltage, and the power left for this machine
let step = machine.advance(&mut state, supply, pedal, speed, dt);
let step = line.step(&mut line_state, &[stack_power], &[step.power], dt);
```

In every step sources + battery + missing - refused = loads. An empty battery leaves power `missing`,
a full one leaves power `refused`; whoever steers the machines has to act on both.

A `Machine` can also be the engine of a `Driveline` in `molla-vehicle` (`EngineModel::Machine`). The
caller then sets its supply before each step and books what it drew on the line.

## How well it fits

The constants come from published measurements. The tests `measured_cell`, `measured_motor` and
`predicted` print every number.

### Fitted, with limits set after the results were known

| What | Gap to the measurement |
|---|---|
| Three real cells discharged at 0.5 to 7.5 A | 2.4 to 18.8 mV rms, highest temperature within 3.5 K |
| Torque at standstill, 25 to 250 A | 13 % low to 6 % high |
| Torque against finite elements, nine points | 11 % low to 3 % high |
| Largest torque at 650 V, 3000 to 6000 rpm | within 5 % |
| Motor efficiency at 650 V, 27 points | 1.5 points rms, at most 5.3 |
| Inverter efficiency at 650 V, nine points | within 0.6 points |

The cell is fitted to one of the three cells at 0.5, 2.5 and 5 A.

### Predicted, with limits written down before the data were read

| What | Result | Limit | |
|---|---|---|---|
| Efficiency of motor and inverter at 225 V, 11 points | 2.3 points rms | 2.5 | met |
| Largest torque at 225 V, 1989 rpm | 5 % low | 8 % | met |
| Largest torque at 225 V, 986 rpm | 61 % high | 8 % | missed |
| Voltage of three cells while charging at 1.5 A | 34 to 38 mV rms | 40 mV | met |
| Charge at which they reach 4.2 V | 7.0 to 7.7 % late | 5 % | missed |

## Known gaps

- **Above 6000 rpm the motor is too strong**, by 12 % at 8000 and by a third at 13000 rpm. A voltage
  reserve that grows with speed would fit; that is not shown.
- **Loss from the pulses of the voltage is missing.** The model lies below every efficiency measured
  at 225 V. At the same speed and torque the real motor loses less at 225 V than at 650 V, so a part
  of its loss comes from the pulses. In the model it is contained in the drag fitted at 650 V.
- **The measured torque at 225 V is flat up to 1000 rpm.** The model knows no reason for that; it
  looks like a limit of the test.
- **Charging voltage about 30 mV too low.** A difference between the voltage while charging and
  while discharging is not in the model. Near a full cell the curve is so flat that this is worth 6 %
  of the charge. Curves measured in both directions would close this gap.
- Slots do not disturb the field in the gap, so there is no cogging torque.
