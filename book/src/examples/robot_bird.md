# Robot bird

```bash
make verify-example NAME=robot_bird
make record-example NAME=robot_bird
```

A robot bird of 250 g with wings of cloth flies along, dives into a basin, swims with its wings, flaps
its way out of the water and flies on. One motor beats both wings; two small servos turn the halves
of the tail. Nothing is played back. The mission only tells the pilot
what to try, and the bird moves by its motors, the air and the water alone.

The example follows a robot shown by Zufferey et al. (Science 393, 207, 2026): 250 g, wings of 0.8 m, no
folding, and wings soft enough to beat less far in water.

| | Here | That robot, as reported |
|---|---|---|
| Flight | 6.5 to 7.5 m/s, 3.5 to 4 beats per second, 10 W | about 6 m/s, 5 beats per second |
| Swimming | 1.2 m/s | almost 1 m/s |
| Leaving the water | first try, up to 8 beats in a second, 222 W | about 10 beats per second, "substantial power" |

Power is what the battery gives. Motor, gear and battery of the real robot are not public; those here
are estimates: 11.1 V, at most 20 A, gear 34.

- **The leap costs a lot of power.** The motor nearly stalls in the water and takes its full 20 A, most
  of which becomes heat.
- **It works from many starts, not from all.** In 14 runs with other starts and finer steps all birds
  flew on. In an earlier test from rest under water, 26 of 30 came out; the failures were at a depth of
  a metre or more.
- **Swimming by twisting wings is too fast here.** The law gives pitching wings about twice the
  measured thrust, see [wings in air and water](../solvers/flapping_wings.md). Swimming and leap are
  therefore likely easier than in reality.

The film ends with the leap once more, four times slower: the same flight computed a second time. The
panel shows how long the computer takes for one second, measured in the same run.

The drops are painted on and do not act on the bird. The cloth is drawn between the strips that carry
the load.
