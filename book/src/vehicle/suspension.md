# Suspension

`molla_solvers::suspension` builds wheel suspensions from bodies and joints. The
input is a set of hard points in the frame of the body that carries the wheel
(+X forward, +Y up, +Z to the right). Camber, toe, roll centre and motion ratio
follow from them; none of them is a parameter.

## Double wishbone

| Part | Built from |
|------|------------|
| Lower and upper arm | One body each, hinged on the chassis |
| Upright | A body on a ball joint at the lower arm; a ball joint to the upper arm closes the loop |
| Toe link | A distance joint of fixed length to the chassis or to a sliding rack |
| Kingpin motor | The upright splits into a carrier between the arms and a part that turns on it, at any angle |
| Coil | `devices::Springs`: spring, damper with its own rate each way, and a stop at each end |

`with_wheel_rates` finds the coil that gives a wanted load, rate and damping at
the wheel. `Corner::reading` gives travel, camber, toe, forces, energies and the
largest opening of the loop; `Corner::points` gives the points to draw.

## Other kinds

| Kind | Built from |
|------|------------|
| `Strut` | A lower arm and a sliding tube to the body that also guides the wheel |
| `TrailingArm` | One arm on an axis across the car; the wheel does not lean against the body |
| `SolidAxle` | One body for both wheels on four rods, with a coil at each side |
| `AntiRollBar` | Two halves joined by a torsion spring, with a drop link to each side |

## Vehicles

`Vehicle::build` makes a vehicle from a `VehicleSpec`: a chassis and its axles,
each with its suspension, ride frequency and damping, tyre, steering and drive.
The wheels come front axle first, right before left.

- `AxleSteer::Rack` moves the rack by a table from the bicycle-model angle to
  rack travel, taken from the hard points. They also set how the inner and the
  outer wheel differ.
- `DriveSide` names the body the drive torque pushes against. Half shafts push
  against the chassis, hub motors against the upright. With the pivot of a
  trailing arm `e` above the wheel centre and `x` ahead of it, the arm carries
  `F e / x` of the load moved by a launch with half shafts, and `F (e + R) / x`
  with hub motors.

`Vehicle::new` takes wheels that were built by hand.

## Geometry

`Linkage::at(travel)` places the linkage by geometry alone, without a world.

- Motion ratio `r`: shortening of the spring per wheel travel.
- Wheel rate: `k r^2 + F dr/dz`, with the spring rate `k` and the spring force `F`.
- Roll centre: the line from the contact patch to the instant centre of the wheel,
  cut with the middle plane.

These are the usual front-view constructions of suspension textbooks, such as
Milliken and Milliken, *Race Car Vehicle Dynamics*, and Gillespie, *Fundamentals
of Vehicle Dynamics*.

## Steps and stability

A substep limits damping to `1 / (h w)`, where `w` is the speed a unit impulse
gives the spring ends in the joint tree. Any damper is therefore stable, and
below that limit the damper keeps its full value. `CornerReading::limited` tells how
much of the last step was limited, `full_damping_substep` the longest substep
without it. The spring and the stops need
`h sqrt(k w) < 2`.

Worlds with springs do not sleep.

## Checks

`tests/suspension.rs` compares with a plane four-bar linkage and with a sprung
mass:

| Quantity | Limit |
|----------|-------|
| Camber and toe of the geometry over ±80 mm | 1e-6 rad and 0.2 % |
| Camber of a loaded wheel in the world | 2e-6 rad |
| Motion ratio, roll centre height | 1e-5, 0.1 mm |
| Wheel rate in the world | 0.5 % |
| Ride frequency and damping ratio | 1 %, 1 % |
| Energy of spring, damper and stops after a hard drop | 1 % of what they took |
| Opening of the loop in that drop | 0.05 mm |

`tests/suspension_kinds.rs` does the same for the other kinds, and
`tests/vehicle_suspension.rs` for whole cars:

| Quantity | Limit |
|----------|-------|
| Lean of a solid axle under a side load, with the loads on the leaned axle | 0.5 % |
| Curvature of a slow turn on the rack | 3 % of the bicycle model |
| Rear squat of a launch, half shafts and hub motors | 1 mm |
