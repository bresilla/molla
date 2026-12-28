# Fuel cell tractor in the hills

A tractor of 5.6 tonnes pulls a trailer of 7 tonnes over two hills, each 50 m long and 1.9 m high. A
fuel cell and a battery feed one motor over a shared line.

The wheels need up to 44 kW uphill and give back 25 kW downhill. The power of the fuel cell changes
slowly, between about 11 and 22 kW; the battery gives the rest and takes what comes back. After 40
seconds the tractor has used 9.5 g of hydrogen and the battery is about as full as before.

| Part | Where it comes from |
|---|---|
| tractor, trailer, tyres, slip | simulated |
| motor, inverter, 2240 battery cells | simulated, set to measurements of real ones |
| fuel cell, air supply, cooling, gas in the tank | simulated, the cell fitted to a measured vehicle stack |
| share between fuel cell and battery | a rule: the mean of the load over 25 s, and back to the charge of the start |
| weights, 3 % rolling resistance, efficiency of the gears | assumed |
| drops at the exhaust | simulated amount, one drop for a quarter of a gram; most of it really leaves as vapour |
| frame and shapes of the parts | only drawn |

The exhaust carries water and no carbon dioxide. Steering, lights and other helpers of the tractor are
left out.

The bars compare the power at the wheels with climbing, rolling, slip and speeding up. What is left is
"not accounted for"; the limit, set before the first run, is 0.5 % over the trip and 0.5 kW in any
frame. The checks also compare the hydrogen from the tank with that in the cells, and ask that fuel cell
and battery together give what the motor takes.

```sh
make example NAME=tractor_hydrogen
make verify-example NAME=tractor_hydrogen
```
