# Falling leaves

A loose leaf in `attachments/leaf.rs` is a thin rigid plate. Lift, drag, the air it drags along and the
damping of its turning follow Andersen, Pesavento and Wang (*J. Fluid Mech.* 541, 2005, 65–90), who
measured and computed long strips. Leaves of 77 to 125 g/m² sink at about 0.5 m/s in still air. That is
probably too slow, and plates that tumble in reality do not tumble here.

## What was tried

The formula is for a strip without ends. A separate calculation, not part of the library, used the forces
of a short plate instead:

- The air dragged along by an oval disc with half axes a ≥ b is, in potential flow, 4/3 π ρ a b² / E, with
  E the complete elliptic integral of the second kind. For a leaf 0.6 times as wide as long this is 40 % of
  what the strip formula gives. This change alone raises 0.47 to 0.75 m/s.
- Lift falls by the factor 1 / (1 + C/2λ) for the aspect ratio λ and the lift coefficient C, and lift costs the
  drag C_L²/πλ (Wang, Hu, Xu and Wu, *J. Fluid Mech.* 733, 2013, 650–679, appendix B).
- Along the blade only friction acts, 2.66 / √Re. Across it the drag coefficient is 1.17.

Two checks were named before the results were seen. Both were missed.

| check | measured | strip formula | short plate |
|---|---|---|---|
| cardboard 30 and 40 mm wide, 2 to 4 times as long, in air, Re about 5000 and 6500 (Wang and others, tables 2 to 4), limit 15 % | tumbles; path 0.81 to 0.87, downwards 0.55 to 0.75 | does not turn; path −20 to −26 %, downwards −13 to +17 % | does not turn; path +27 to +33 %, downwards +48 to +95 % |
| disc of 2 mm in air, Re 165 (*J. Fluid Mech.* 962, 2023, table 3) | 1.23 ± 0.31 m/s | 0.71 m/s | 1.12 m/s |
| disc of 3 mm in air, Re 360 | 1.79 ± 0.44 m/s | 0.71 m/s | 1.10 m/s |

Speeds of the cardboard are shares of the speed at which it would fall with a drag coefficient of 1. The
second source is "Thin disks falling in air".

## Where to go on

The plates stop turning in both versions, so one corrected number is not enough. Two suspects have not been
looked at: where the air force acts on the plate (the source puts it at a quarter of the chord times the
cosine of the angle of attack, the library has no such lever), and the damping of the turning. No measured
speed of whole tree leaves in air was found.
