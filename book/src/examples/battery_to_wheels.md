# From battery to wheels

An electric car speeds up to 72 km/h and brakes with its motor, in the scene `battery_to_wheels`.
The whole film runs at real speed.

```sh
molla-examples still battery_to_wheels --image car.png --at 14
molla-examples verify battery_to_wheels
```

## What to look for

The 2240 cells in the floor are orange while they give current and green while they take it. They
change at 11 seconds, when the car starts to brake.

At first the brakes of the wheels help, because the battery cannot take all the power at once. When
the car stands still, 71 % of its motion is back in the cells. The energy of the whole trip:

| | kJ |
|---|---|
| Given by the cells | 452 |
| Back into the cells | 217 |
| Motor | 56 |
| Tyres | 52 |
| Heat in the cells | 31 |
| Inverter | 27 |
| Brakes of the wheels | 27 |
| Gears | 21 |
| Air drag | 21 |

## How the braking is shared

`ElectricDrive::split_braking` takes the wanted torque and returns a pedal for the motor and the
torque that is left for the wheel brakes. The motor takes as much as motor, inverter and battery
allow at that moment.

## What is simulated

Each cell has its own charge and temperature. Currents, losses, tyres and car are simulated. The air
drag is a published formula, and the efficiency of the gears, 97 %, is assumed. The stripes in the
cables and the frame are only drawn.

The check adds up every share and compares the sum with the energy the cells gave: the gap is 0.04 %
for the trip and 0.11 % while braking.
