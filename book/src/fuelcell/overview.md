# molla-fuelcell

Fuel cells, stacks and hydrogen tanks, from the reaction to the power at the terminals.

## What is resolved

- A cell is divided along its channels. Every segment has its own gases, current density and
  water; all share one voltage.
- The open voltage follows from the same NASA polynomials that `molla-combustion` uses.
- At the oxygen electrode the current follows Butler and Volmer with a measured exchange current.
  Protons pass a membrane whose conductivity depends on its water. Oxygen has to diffuse through
  the porous layer and a film on the catalyst.
- Water is made at the oxygen side, dragged along by the protons and diffuses back through the
  membrane, which is resolved over its thickness. What the gas cannot hold leaves as liquid.
- Hydrogen that seeps through the membrane burns without giving current.
- Each cell has one temperature. All that the reaction gives and the terminals do not take is heat.

A `Stack` adds the compressor, the hydrogen loop, the coolant and a converter, and takes their
power off. All its cells are alike: differences between cells are not simulated. Ageing, frost
and liquid water that blocks the channels are not simulated either.

## Balances

`CellTally` and `StackTally` count hydrogen, oxygen, water, charge and energy. What went in is what
came out plus what is still inside, to rounding. The tests ask for a part in 10⁹.

## Use

```rust
use molla_fuelcell::*;

let cell = Cell::laboratory(25e-4);
let mut feed = Feed::default().air(1e-4);
feed.hydrogen = 1e-4;
let mut state = cell.start(&feed, 343.15);
let step = cell.advance(&mut state, &feed, Load::Current(20.0), 0.01);
println!("{:.2} V", step.voltage);
```

`Load` is a current, a voltage, or a machine with a back voltage and a resistance.
`CellState::losses` splits the open voltage into the parts that are lost; with the voltage they add
up to it.

`Stack::road(cells)` is a stack with the proportions of a car. `advance` runs it over time,
`demand` finds the current for a wanted power, and `hold` runs it until it is steady.

## The tank

`Tank::wound(volume)` is a wound tank for 700 bar. At that pressure hydrogen takes 1.46 times the
room of an ideal gas, so density and energy follow a published equation for the real gas. The gas
cools as it empties, and the wall and the air outside warm it again.

## Compared with a measured cell

The measurement is a cell with fresh platinum at 80 °C, in saturated gas at 275 kPa, read off a slide of
the FC-PAD programme. The limit was set before the first fit: 25 mV off on average. The cell misses it.

1. First, three numbers were fitted: platinum area, contact resistance and oxygen resistance. The
   library was still 28.6 mV off when that search was stopped. A simpler calculation outside the
   library found no better than 26.3 mV, and only with 834 cm² of platinum per cm² of cell, which is
   not a physical value.
2. Then everything that sources give was taken from them, before fitting again: the reaction rate, the
   ionomer film on the platinum and the resistance to protons. The platinum area is set to 240, which
   is assumed: the slide does not give it. Two numbers are left to fit, the contact resistance and the
   oxygen resistance of wet pores. The cell is then 27.2 mV off.

How far the second one is off:

| Current, A/cm² | 0.25 | 0.33 | 0.64 | 0.95 | 1.18 | 1.37 | 1.52 | 1.66 | 1.76 | 1.86 | 1.95 | 2.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Model less measurement, mV | +1 | −1 | −25 | −43 | −43 | −37 | −22 | −8 | +13 | +29 | +36 | +17 |

At low current the cell is right. In the middle and at the top the supply of oxygen is described too
simply, and the voltage is up to 43 mV off. `Cell::laboratory` holds the second set of numbers. The
limit of 25 mV is kept and its test marked as missed. Another test only watches that the cell does not
get worse than 28 mV.

The 200 s/m of the wet pores belong to this one saturated cell. In a vehicle stack they would cap the
current far too low.
