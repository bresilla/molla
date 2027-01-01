# Fluids coupled to rigid bodies

`SphSimulation::step_coupled` couples a DFSPH fluid to rigid bodies that another solver moves. The density solve runs on the GPU. The `rigid` callback answers on the host with each body's twist for the fluid's impulse on it.

## Rounds

With `coupling_rounds` set to 0, the solve asks `rigid` in every density iteration.

With rounds, each body instead moves on a predicted twist: the answer at an anchor impulse, plus a 6×6 response times the change from that impulse. One round goes like this:

1. The GPU runs density iterations with every body on its predicted twist.
2. The host reads the impulses back and asks `rigid` once.
3. If every body's answer is within `max_density_error · h / dt` of its prediction, and of the twist the density was last judged on, the step ends. If only the second fails, the round goes on iterating.
4. Otherwise the round teaches the response, using a damped BFGS update kept in the body frame. The answer becomes the anchor, and another round runs.

Past the last round, the step falls back to asking every iteration.

## The end of a solve

The pressure changes once more after the density was last judged. If that last change moves a body by more than the tolerance, the density is not the one that was judged, and the solve resumes. This holds for the rounds and for the solve that asks in every iteration. Without it, a solve whose pressure flips between two values could stop on the large one: it throws the bodies apart, nothing is compressed any more, and that looks converged.

The diagonal of the density solve contains the response of the coupled bodies in a particle's reach, and grows with the number of particles that push on the same body. A particle caught between two light bodies then takes a step that fits how easily they give way.

In `dam_break_boxes` the solve resumes about 200 times in 5120 substeps, at most 17 times in one. Four runs took 52 to 62 s each instead of 45 to 46 s, partly because they also recorded more.

A light crate released under water ends its first 24 steps at 0.77 m/s with `max_density_error` 5e-4, at 0.86 with the default 1e-4 and at 0.88 with 2.5e-5. The default costs three times as long as 5e-4 there, and half as long again in `dam_break_boxes`, which uses it.

The first two steps after a body is released depend on the estimate the solver starts from. With an estimate twice too large the body is 0.08 m/s off there; from the third step on no difference is left that the test could tell from its own noise. The number that shows a solve ending off its judged twists is `CouplingStats::unsettled`, not the path.

## Restarted rounds

A round can run out of iterations off its prediction for two reasons:
- Its density error rises. The response is too large for the solve, which then runs away: at twice the response of a light crate the error fell to 6e-4 and stood at 1.9 after 100 iterations. The round starts again from the first pressure, with half the response for each body it missed.
- Its density error still falls. The solve only needed more iterations: a crate slowing down under water came to 5.06e-4 after 100 iterations, against a tolerance of 5e-4. The round learns from the answer like any other, and the next one goes on from its pressure.

An error more than twice the least of its solve counts as rising. The first case stood at 3300 times its least, the second at its least. In 32 runs of that crate 96 solves hit the cap, all of them at their least error. A round whose load on a body is not finite is not asked about either, and that body goes to half its free response.

An earlier version also stopped rounds that moved a body more than a kernel radius per step. It was removed: on a crate struck to 5.8 to 12 m/s under water it fired four times, the crate ended no better, and the step took 126 to 296 ms instead of 96 to 131 ms.

`CouplingStats` counts:
- rounds, restarts and rounds not asked about;
- fallbacks, asks and reads;
- resumes, the density solves that hit the iteration cap, the steps that ended there unsettled, and the largest leftover over the tolerance.

## Known limits

In the `dam_break_boxes` example, rounds miss and fall back to asking every iteration in 0.09 to 0.17 % of the substeps (four runs).

The likely cause, not proven: a contact that forms inside the step makes the crate much stiffer than its predicted response.

`dam_break_boxes` bounds the speed the water gives a crate in one substep by the larger of two estimates: the pressure of the water column's head, and a slap in which crate and displaced water meet at the speed of a fall down the column. The slap allows 2.6 m/s, so this check finds only strong kicks. Weaker ones are guarded by `make test-sph-pinch-gpu`, where two crates close on a caught particle.

An earlier version of this page gave 3.3 times the kinetic energy for a sheet of water between two crates. That number came from water that was already compressed at the start. A sheet that starts under rest density passes on the earlier solver too and proves nothing; the proof is the single caught particle, whose crates left with 1.34 times the energy they brought and now leave with 0.06 times.

A crate of 200 kg/m³ struck to 5.8 to 12 m/s under water left that step going the other way about as fast, where the water should only have slowed it down. The likely cause, not proven: the divergence solve at the start of a step holds every body on its velocity, as if it could not give way.
