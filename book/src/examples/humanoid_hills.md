# Humanoids on stepped hills

`humanoid_hills` shows 200 humanoids that learn to walk and climb. One network drives all of
them. The film has three stages with three networks of one training run: before any practice,
in the middle, and at the end.

```sh
molla-examples run humanoid_hills                      # the scene
molla-examples run humanoid_hills train FOLDER 50      # repeat the training, 50 million decisions
```

## World and robot

- One world of stepped hills and pits on a grid of 0.1 m columns, see
  [block terrain](../geometry/block_field.md). Steps are 5 to 18 cm high, and no top is more
  than 15 steps from the ground.
- The robots do not touch each other. Each has the terrain to itself. The two legs of a robot do
  touch.
- The robot is 1.5 m tall, weighs 50 kg and has 17 driven joints: six per leg, one at the waist
  and two per arm. Hands and head have no joints, as walking does not need them. Its motors give
  40 to 200 N m, and less at high speed. It is a design of its own, with limits between those of
  published robots of that size.

## What is learned and what is given

The network sets the angle that each motor pulls towards, 60 times a second. No motion is
recorded or played back, no force holds the robot up, and nothing drives its body from outside.

Two things are given:

- **A rhythm.** The network senses a clock of 1.3 steps per foot and second, and is rewarded when
  each foot stands and swings in time with it. How it moves its joints to do so is learned.
- **The ground around it.** It senses 50 heights of the terrain around itself, without error.

The reward also asks it to walk at an ordered speed and heading, to stay upright, to lift its
feet clear, and to avoid sliding, hard landings and jerky motion.

## Training

Proximal policy optimisation on the processor, with 2048 robots at once. Robots start on flat
ground and move to higher steps by themselves: up a row after leaving their tile, down a row
after covering less than half of the way asked. The rules follow Rudin et al., *Learning to Walk
in Minutes Using Massively Parallel Deep Reinforcement Learning* (2021).

The run in the film used seed 1 and took two hours for 49 million decisions, on six threads of a
busy machine. Every 2.5 million decisions the network was saved and later
given the same test: 200 robots for 15 s on each of three terrains.

- **Falls**: robots that fall at least once. A fall is a body, arm or thigh on the ground, or a
  lean of more than 60 degrees.
- **Height**: climbed up to the first fall, as a share of the height on the way the robots were
  told to walk for all of the 15 s.
- **Turning away**: of the seconds with a step up ahead, those in which a robot goes more
  sideways than forward or faces more than 45 degrees away from its order.

| million decisions | falls | height | turning away |
|---|---|---|---|
| 0.0 | 100.0 % | 0.1 % | - |
| 4.9 | 93.2 % | 7.6 % | 20.6 % |
| 9.8 | 73.0 % | 30.6 % | 31.4 % |
| 12.3 | 46.8 % | 43.5 % | 30.8 % |
| 14.8 | 27.5 % | 54.4 % | 25.9 % |
| 19.7 | 3.5 % | 68.2 % | 17.7 % |
| 24.6 | 0.7 % | 71.9 % | 4.8 % |
| 29.5 | 0.2 % | 85.0 % | 1.5 % |
| 34.4 | 0.5 % | 88.7 % | 0.1 % |
| 39.3 | 0.8 % | 91.3 % | 0.1 % |
| 46.7 | 0.2 % | 95.4 % | 0.0 % |

Falls go first: at 19.7 million decisions 3.5 % are left. Some robots still turn away from steps
then, and the height stays near 70 %. From about 30 million on they walk as told, over the steps.
The network in the middle of the film, at 12.3 million decisions, falls and turns away.

The last network in the film is the one with the most height among those with at most 1 % of falls
and no sign of avoiding steps. With half the physics time step, none of 600 robots fell. The
energy that neither motors nor contacts account for is 0.09 % of the motors' work, and 0.05 % with
half the time step.

The robots step and do not hop. No foot is loaded for 0.7 % of the time, and in none of the moments
over 0.1 s without load do the hips rise more than 5 cm beyond the step landed on.

## Limits

- The robot knows the ground around it without error, and nothing pushes it.
- It was trained and tested on terrain of the same kind.
- One training run is shown. Another seed was not tried with the final physics.
