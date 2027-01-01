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
| `LeafAxle` | One body for both wheels on two leaf springs; each is two half leaves with a bending spring at the axle and a shackle behind |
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

### Leaf springs

The front eye of a leaf spring sits on the body and the rear one hangs on a
shackle. A leaning shackle also presses the leaves along their length, which
softens the spring by `H (1/a + 1/b)`, with the push `H` along the leaves and the
lengths `a` and `b` of the two halves. `LeafAxle` makes up for this at the fitted
load. At other loads the shackle leans differently, so the rate changes. For the
axle of the test, fitted for 25 N/mm at 3000 N per wheel:

| Load per wheel | Rate |
|----------------|------|
| 1500 N | 26.7 N/mm |
| 3000 N | 25.0 N/mm |
| 4500 N | 22.9 N/mm |

A separate model that seeks the least energy of the leaves, without a world, gives
the same rates within 1 % and the same travel within 0.5 mm.

Braking twists the axle on its springs and bends the leaves into an S. With the brake
torque `T` of both wheels the twist is `T / (2 k a b)`; the scene `leaf_springs`
follows it as calculated by hand. Both use the same straight-line springs, so this
shows that the forces reach the axle and the frame, not how a real stack of leaves
behaves.

The scene also compares both wheel loads. The mean travel of the wheels bends both
springs alike, at the rate `k`. Half the difference of the travels tilts the axle, at the
rate `(k s^2 - N r) / w^2`: `s` and `w` are the distances of spring and wheel from the
middle, `N` the load at rest, and `r` the radius from the hub to the middle of the round
tread edge. By this radius the load on a tilted wheel moves sideways. The hand value
leaves out the inertia of the tilting axle, the twist of the leaves, the change of the
rate with the load and the sideways force of the rollers.

The leaves of a real stack rub on each other. That friction damps the ride and makes
the load differ between pressing and letting go. `LeafAxle` leaves it out for now. It is
the next step here, to be checked by the area of the measured load loop over one stroke.

### Bump rubbers

`Corner::set_rubber` puts a `BumpRubber` on the damper rod. It takes up the last
part of the upward travel, with the hard stop behind it:

`F = k s / (1 - s / m)`,

where `s` is the squeeze over the free height. `BumpRubber::through` finds `k` and
`m` from two measured points. For bumper E1 in patent US 10,737,543 B2
(29.4 mm high; 603 N at 50 %, 10 kN at 76.9 %) the curve gives 1092 N at 60 %;
1117 N were measured. That bumper is a thermoplastic one, not the foam many cars
use. The rubber has no damping of its own here. Real ones lose some energy and
are stiffer when squeezed fast.

### Wheels made of colliders

The tyres of `Vehicle` (`WheelForces`) carry their own stiffness. A wheel made of
a collider stands on contact springs instead: 1e5 N/m and 1e3 N s/m per contact
point by default, and a pair takes the mean of both materials. A load `F` on `n`
points sinks in by `F / (n k)`, so 4 kN on two points sink 20 mm. That adds a
second, soft spring in series with the suspension.

For a new vehicle, choose the sink `d` first and set
`contact_material.stiffness` so that the mean of the pair reaches `F / (n d)`.
Then run once with half the step: spring travel and damper force should stay the
same.

## Geometry

`Linkage::at(travel)` places the linkage by geometry alone, without a world.

- Motion ratio `r`: shortening of the spring per wheel travel.
- Wheel rate: `k r^2 + F dr/dz`, with the spring rate `k` and the spring force `F`.
- Roll centre: the line from the contact patch to the instant centre of the wheel,
  cut with the middle plane.

These are the usual front-view constructions of suspension textbooks, such as
Milliken and Milliken, *Race Car Vehicle Dynamics*, and Gillespie, *Fundamentals
of Vehicle Dynamics*.

## Sideways creep

A wheel with its own tread (`friction: Some(..)`) is rigid. Rolling without sliding it holds any side
force up to its friction for ever, and with it a wishbone wheel that has to move sideways to spring
back: a spring that a bump has extended stays extended. `Creep` lets such a tread drift while it rolls,
by `side force / stiffness` per way rolled, through the surface velocity of its collider.

- It is off unless a scene calls `Creep::apply` before every step.
- A wheel at rest does not drift.
- It is the slope at small slip. Near the friction limit a tyre drifts faster.
- `slope` is the only state; keep it with a saved world.

A flat, wide, rigid tread also twists against its suspension. With camber its two edges would roll in a
curve, the axle makes them go straight, and the ground drags one ahead and the other back. The yaw
moment, up to `friction x load x half the width`, acts through the toe on the spring and holds it away
from rest on whichever side it came from. The side force shows nothing of it, and `Creep` does not take
it away. A real tyre gives way there.

As a rule of thumb the wheel feels up to

```text
force at the wheel = friction x load x width / 2 x toe per travel
```

For friction 3.0, a load of 3300 N and 0.22 rad of toe per metre of travel this gives 218 N on a tread
0.20 m wide and 54 N on one 0.05 m wide; the solver gave 208 N and 54 N. Divided by the wheel rate it
is the travel by which the spring misses its rest. Where that matters, take a narrow or a rounded tread.

`rover_course` uses 12 N/rad per newton of wheel load and a relaxation length of 0.10 m. The first is
from a bicycle tyre test, not measured for this wheel; the second is assumed.

## A step by hand

`rover_course` compares the pitch of the rover, as its rear wheels climb the last step, with a slow
climb by hand: wheels at their limit of grip, springs at rest under the load they then carry. The hand
value takes the height of the step that is left when the pitch is read, because the rear wheels have
risen a few millimetres by then. This correction was found after a miss: with the whole step the drive
of 28 December was 1.53 deg below the hand value, with a limit of 1.5 deg.

About 1 deg stays. The dampers, which hold back springs that are still moving, account for 0.5 deg of
it; they are not in the hand value, since their speed would have to come from the drive itself. The
other 0.5 deg is not explained.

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
| Bump rubber: its third measured point; squeeze and rebound speed of a mass | 3 %; 1 % |
| Opening of the loop in that drop | 0.05 mm |
| Way over which a creeping tread lets an extended spring come back, at half and double stiffness and relaxation too | 15 % of the way by hand |
| Rest of a spring on a thin creeping tread | 3 mm |
| Rest of a spring on a wide flat tread, held by the yaw moment | 15 % of the hand value |

`tests/suspension_kinds.rs` does the same for the other kinds, and
`tests/vehicle_suspension.rs` for whole cars:

| Quantity | Limit |
|----------|-------|
| Lean of a solid axle under a side load, with the loads on the leaned axle | 0.5 % |
| Ride rate of leaf springs; their roll and wind-up stiffness (`2 k s^2`, `2 k a b`) | 2 %; 3 % |
| Curvature of a slow turn on the rack | 3 % of the bicycle model |
| Rear squat of a launch, half shafts and hub motors | 1 mm |
