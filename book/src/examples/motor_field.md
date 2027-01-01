# Inside an electric motor

A motor cut open, in the scene `motor_field`. The coils make a magnetic field that runs around. The
magnets in the rotor follow it and lag behind by an angle. The harder the shaft is to turn, the
larger the angle.

```sh
molla-examples still motor_field --image motor.png --at 7.5
molla-examples verify motor_field
```

## What to look for

For the first 8 seconds the film runs 250 times slower than real, at 1200 turns a minute. The brake
on the shaft goes from 15 to 120 N m:

| | light load | full load |
|---|---|---|
| Torque | 16 N m | 122 N m |
| Angle between field and magnets | 8.5 degrees | 22.8 degrees |
| Power from the supply | 2.3 kW | 18.4 kW |

Then the film speeds up to real time and the motor to 5000 turns a minute.

The violet arrow is the field, the orange one the magnets, and the green wedge the angle between
them. Each coil has the colour of its phase and gets brighter with its current.

## What is simulated

- every voltage pulse of the inverter, and the currents that follow from it
- the field in the gap, the torque, the losses and the turning of the shaft

The field lines cross the gap where the simulated field has them; their way through the iron is
drawn. The supply is a steady 600 V. The sound follows from the pull of the field on the stator, by
published formulas; the damping of the ring is assumed. At real speed the track is turned down by
18 dB, because the whistle of the pulses is loud.

Speed, torque and power on the panel are the same running means, over about 0.4 seconds of film, so that torque
times speed gives the power of the shaft plus iron and friction.
