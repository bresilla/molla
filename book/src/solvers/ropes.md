# Ropes and nets

`CordNet` is a rope or a net of point masses joined by cords. A cord pulls when it is longer than its
rest length, and never pushes. The net can hang under gravity, lie on a level floor with friction,
touch capsules on rigid bodies, and be tied to a point of a body or to a point that the caller moves.
Every pull on a body goes back as an impulse, so the momentum of rope and bodies is kept to rounding.

## Steps

The explicit step must follow the fastest swing of one mass between its neighbours. For cords of
stiffness `k` at a node of mass `m` it is stable below `2 / sqrt(2 (k1 + k2) / m)`, and
`substeps_for(dt)` gives the number of steps with damping counted in. A shorter piece is both
stiffer and lighter, so twice as many pieces need twice as many steps.

## What the tests compare

| case | computed | by hand |
|---|---|---|
| sag of a hanging rope | 2.0026 m | 2.0030 m, catenary |
| its level pull | 36.06 N | 35.98 N |
| rope dragged over the floor | 32.93 N | 32.96 N, weight times friction |
| energy of a falling rope | 0.012 % lost | 0 |
| jerk of 8 t at 0.9 m/s, taut | 18.6 kN | 18.9 kN |
| the same, rope ten times as heavy | 20.0 kN | 20.3 kN |

The jerk by hand is `v sqrt(k M) (1 + sqrt(m / M))` for a body of mass `M` and a rope of mass `m`. The
second part is the wave that the start sends through the rope (Timoshenko, Vibration Problems in
Engineering, 2nd ed. 1937, eq. 194).

## A slack rope that comes taut

A rope that first lies slack on the floor whips when it comes taut, and its waves lift the peak above
the formula, which knows only one wave. With 0.5 m of slack in 16 m the peak was 1.4, 3.2 and 1.0 % above it
for 40, 80 and 160 pieces. More steps do not change that, a lighter rope and more damping make it
smaller, and without weight it is gone. So the peak force of a jerked slack rope is only good to about
2 %. Averaged over two round trips of the wave, the pull is lower than that of a light spring, as
lifting and swinging the rope takes work:

| rope | mass, of the body | slack | mean pull below a light spring |
|---|---|---|---|
| 0.56 kg/m | 0.11 % | 0.5 m | 2.0 to 2.2 % |
| 0.84 kg/m | 0.17 % | 0.3 m | 2.3 %, expected 2.2 % before the run |
| 1.68 kg/m | 0.34 % | 0.3 m | 3.6 %, expected 4.4 % before the run |

The test allows 3 %, so it speaks only for ropes up to about 0.17 % of the mass of the body.
