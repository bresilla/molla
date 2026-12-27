# Convex constraint solver

`ConvexConstraintSolver` steps rigid bodies in joint coordinates and solves contacts, joint
limits and couplings in one convex problem per step, in the soft formulation of MuJoCo. A step
is solved again when a motor or a landing asks for it.

## Motors at their limit

A servo motor is integrated implicitly: its torque depends on the joint speed at the end of the
step. In an impact that speed changes within the step, so a torque that looked allowed before
the solve can end above the motor's limit. Such a motor is held at its limit and the step is
solved again. A held motor whose law comes back under the limit is released. After 12 rounds
motors are only held, never released, so the limit always wins.

- `drive_force(k)`: force of the motor on degree of freedom `k` at the end of the last step.
- `drives_settled()`: whether every motor follows its law or is rightly held.
- `solves()`: solves of the last step.

The softness of contacts depends on the mass of the bodies. It is worked out once per step and
stays the same in all rounds.

A leg landing at 4 m/s with a 100 N motor got 206 N before this, and stays at 100 N now
(`tests/drive_limit_in_impact.rs`). Four motors on one mass are compared with their own laws
over 400 random steps.

## Contacts that are about to touch

A contact that is found only once shapes overlap is found late: a foot at 3 m/s covers 12 mm in
a step of 1/240 s. Contacts can be listed earlier, with a negative depth. By default they are
soft contacts like the others and brake a body before it touches.

With `closing_gaps` in `ConvexSolverConfig`, such a contact only keeps the gap from closing
further than to touch within the step. It is solved without friction first. If it carries load,
it gets friction of at most `mu` times that load, and the step is solved again until the load
changes by less than 1 %, up to 4 more times. A body that passes by without touching feels
nothing.

The option is off by default.

## Known limits

- Friction is soft. A box on a slope of 20 degrees with friction 0.6 creeps 1.6 mm in a second
  at the default settings, with and without `closing_gaps`. MuJoCo removes such creep with a
  last pass that has no softness in the friction rows. The solver has such a pass
  (`noslip_iterations`), but 20 iterations of it only brought the creep in this test down
  to between 1.3 and 1.5 mm. Open point.
- Position motors need revolute or prismatic joints.
