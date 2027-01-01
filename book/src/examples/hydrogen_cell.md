# Inside a fuel cell

A cell of 25 cm² is cut open: hydrogen comes in on the left, air on the right. Protons cross the
membrane, electrons take the wire and turn a small motor, and water comes out.

The motor's brake is tightened, so the current rises. The voltage falls, oxygen gets scarce
towards the outlet, and at the end the motor stops. The voltage is up to 43 mV off a measured cell.

| Part | Where it comes from |
|---|---|
| gases, water, current, voltage, heat, motor speed | simulated |
| reaction rate, conductivity and water uptake of the membrane | published formulas |
| number of balls | simulated amounts, one ball for 10¹⁹ molecules |
| speed and size of balls, drops, thickness of the layers | only drawn |

Most of the water really leaves as vapour. The checks compare hydrogen, oxygen, water and energy
that went in with what came out and stayed inside, the bar of voltages with the open voltage, and
the number of balls with the simulated amounts.

```sh
make example NAME=hydrogen_cell
make verify-example NAME=hydrogen_cell
```
