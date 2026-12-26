# Fluids coupled to rigid bodies

`SphSimulation::step_coupled` couples a DFSPH fluid to rigid bodies that another solver moves. The density solve runs on the GPU. The `rigid` callback answers on the host with each body's twist for the fluid's impulse on it.

## Rounds

With `coupling_rounds` set to 0, the solve asks `rigid` in every density iteration.

With rounds, each body instead moves on a predicted twist: the answer at an anchor impulse, plus a 6×6 response times the change from that impulse. One round goes like this:

1. The GPU runs density iterations with every body on its predicted twist.
2. The host reads the impulses back and asks `rigid` once.
3. If every body's answer is within `max_density_error · h / dt` of its prediction, the step ends.
4. Otherwise the round teaches the response, using a damped BFGS update kept in the body frame. The answer becomes the anchor, and another round runs.

Past the last round, the step falls back to asking every iteration.

## Refused and stopped rounds

A round is never asked about if it loads a body enough to move it more than a kernel radius per step (`h / dt`) on its free response.

The GPU stops such a round at the first iteration that loads a body that hard. The host refuses the round, puts that body on half its free response, and starts the round again from the first pressure.

`CouplingStats` counts:
- rounds, restarts, refused rounds and stopped rounds;
- the iterations the stopped rounds took;
- fallbacks, asks and reads.

## Known limits

In the `dam_break_boxes` example, rounds miss and fall back while crates collide. In one run out of five, this lasted 21 substeps and three rounds were refused.

The likely cause, not proven: a contact that forms inside the step makes the crate much stiffer than its predicted response. The prediction then overshoots its motion, and the density iteration diverges.

A fluid particle caught between two moving bodies can reach a pressure of about 1 MPa and push the bodies apart faster than they met; in `dam_break_boxes` two crates went from 0.28 to 1.40 J. Momentum is kept, energy is not. Two crates of 0.39 kg closing at 0.8 m/s with one particle between them leave with 1.34 times the kinetic energy they brought, and with 3.3 times when a sheet of water is between them. The density solve's diagonal does not contain the bodies' own response. This is to be fixed in the next version.
