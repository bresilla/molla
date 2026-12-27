//! A line of shafts behind a power take-off: gears, chains and universal joints in a row, each
//! with its loss, its twist and its inertia.

use crate::driveline::{WheelShaft, passing};
use molla_math::Real;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StageKind {
    /// Input speed over output speed, negative when the output turns the other way.
    Gear { ratio: Real },
    /// Input speed over output speed; both shafts turn the same way.
    Chain { ratio: Real },
    /// A cross joint bent by `bend`. `phase` is the angle of its driving pin from the axis of the
    /// bend while the driving shaft is at angle zero; a second joint at the same bend turns
    /// evenly again a quarter turn on. Angles in rad.
    Universal { bend: Real, phase: Real },
}

/// One step of a [`ShaftLine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShaftStage {
    pub kind: StageKind,
    /// Share of the power that passes, in either direction.
    pub efficiency: Real,
    /// Inertia that turns with the input side, kg·m².
    pub inertia: Real,
    /// Torque per angle of twist, measured on the output side, N·m/rad.
    pub stiffness: Real,
    /// Torque per speed of twist, measured on the output side, N·m·s/rad.
    pub damping: Real,
}

impl ShaftStage {
    /// Output speed over input speed with the driving shaft at `angle`.
    pub fn pace(&self, angle: Real) -> Real {
        match self.kind {
            StageKind::Gear { ratio } | StageKind::Chain { ratio } => ratio.recip(),
            StageKind::Universal { bend, phase } => {
                let across = bend.sin() * (angle + phase).cos();
                bend.cos() / (1.0 - across * across)
            }
        }
    }

    fn validate(&self) -> Result<(), &'static str> {
        let fits = match self.kind {
            StageKind::Gear { ratio } => ratio.is_finite() && ratio != 0.0,
            StageKind::Chain { ratio } => ratio.is_finite() && ratio > 0.0,
            StageKind::Universal { bend, phase } => bend.abs() < 1.2 && phase.is_finite(),
        };
        if !fits {
            return Err("a shaft stage needs a finite ratio, or a bend below 1.2 rad");
        }
        if !(self.efficiency > 0.0 && self.efficiency <= 1.0) {
            return Err("shaft stage efficiency must be in (0, 1]");
        }
        let positive = |x: Real| x.is_finite() && x > 0.0;
        if !(positive(self.inertia) && positive(self.stiffness)) {
            return Err("shaft stage inertia and stiffness must be positive");
        }
        if !(self.damping.is_finite() && self.damping >= 0.0) {
            return Err("shaft stage damping must not be negative");
        }
        Ok(())
    }
}

/// What one stage did in the last step: values of its input and its output side.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StageState {
    /// Angle at the end of the step, rad.
    pub angle: [Real; 2],
    /// Mean speed over the step, rad/s.
    pub speed: [Real; 2],
    /// Torque taken from the input and given to the output, N·m.
    pub torque: [Real; 2],
    /// Twist at the end of the step, rad.
    pub twist: Real,
    /// Power lost in the teeth or the joint and in the damping, W.
    pub loss: [Real; 2],
    end: Real,
}

impl StageState {
    /// Speed of the input side at the end of the step, rad/s.
    pub fn input_speed(&self) -> Real {
        self.end
    }
}

/// Stages from the power take-off to the driven tool.
#[derive(Clone, Debug, PartialEq)]
pub struct ShaftLine {
    stages: Vec<ShaftStage>,
}

/// The line seen from one side of a stage, everything behind it eliminated:
/// `drag · speed = push + torque`.
#[derive(Clone, Copy)]
struct Node {
    drag: Real,
    push: Real,
    pace: Real,
    grip: Real,
    held: Real,
    pass: Real,
}

impl ShaftLine {
    pub fn new(stages: Vec<ShaftStage>) -> Result<Self, &'static str> {
        if stages.is_empty() {
            return Err("a shaft line needs a stage");
        }
        stages.iter().try_for_each(ShaftStage::validate)?;
        Ok(Self { stages })
    }

    pub fn stages(&self) -> &[ShaftStage] {
        &self.stages
    }

    /// The line without twist, its input turning at `speed`.
    pub fn turning(&self, mut speed: Real) -> Vec<StageState> {
        self.stages
            .iter()
            .map(|s| {
                let next = speed * s.pace(0.0);
                let state = StageState {
                    speed: [speed, next],
                    end: speed,
                    ..Default::default()
                };
                speed = next;
                state
            })
            .collect()
    }

    /// Energy in the turning parts and in the twist, without the tool, J.
    pub fn energy(&self, state: &[StageState]) -> Real {
        self.stages
            .iter()
            .zip(state)
            .map(|(s, x)| 0.5 * (s.inertia * x.end * x.end + s.stiffness * x.twist * x.twist))
            .sum()
    }

    fn nodes(&self, state: &[StageState], tool: &WheelShaft, dt: Real) -> Vec<Node> {
        assert_eq!(state.len(), self.stages.len(), "one state per shaft stage");
        let mut drag = 2.0 * tool.inertia / dt;
        let mut push = drag * tool.speed + tool.load;
        let mut nodes = Vec::with_capacity(state.len() + 1);
        for (s, x) in self.stages.iter().zip(state).rev() {
            let pace = s.pace(x.angle[0] + 0.5 * dt * x.end);
            let grip = 0.5 * dt * s.stiffness + s.damping;
            let held = s.stiffness * x.twist;
            let pass = passing(s.efficiency, x.torque[0], x.speed[0]);
            let far = drag + grip;
            let soft = grip * drag / far;
            let rest = (held * drag - grip * push) / far;
            nodes.push(Node {
                drag: far,
                push: push + held,
                pace,
                grip,
                held,
                pass,
            });
            let own = 2.0 * s.inertia / dt;
            drag = own + pace * pace * soft / pass;
            push = own * x.end - pace * rest / pass;
        }
        nodes.push(Node {
            drag,
            push,
            pace: 1.0,
            grip: 0.0,
            held: 0.0,
            pass: 1.0,
        });
        nodes.reverse();
        nodes
    }

    /// The whole line and its tool as one shaft at the input, for the driveline's step.
    pub fn as_shaft(&self, state: &[StageState], tool: &WheelShaft, dt: Real) -> WheelShaft {
        let first = self.nodes(state, tool, dt)[0];
        WheelShaft {
            speed: state[0].end,
            inertia: 0.5 * dt * first.drag,
            load: first.push - first.drag * state[0].end,
        }
    }

    /// Advances the line over `dt` with `torque` on its input and returns the torque on the tool.
    ///
    /// All shafts are solved together at the middle of the step, so stiff shafts need no
    /// smaller steps and the solve itself neither adds nor takes energy.
    pub fn step(
        &self,
        state: &mut [StageState],
        torque: Real,
        tool: &WheelShaft,
        dt: Real,
    ) -> Real {
        let nodes = self.nodes(state, tool, dt);
        let mut speed = (nodes[0].push + torque) / nodes[0].drag;
        let mut given = 0.0;
        for ((s, x), n) in self.stages.iter().zip(state).zip(&nodes[1..]) {
            let led = n.pace * speed;
            let next = (n.push + n.grip * led) / n.drag;
            given = n.held + n.grip * (led - next);
            let taken = n.pace * given / n.pass;
            x.loss = [
                taken * speed - given * led,
                s.damping * (led - next).powi(2),
            ];
            x.twist += dt * (led - next);
            x.torque = [taken, given];
            x.angle[0] += dt * speed;
            x.angle[1] += dt * next;
            x.speed = [speed, next];
            x.end = 2.0 * speed - x.end;
            speed = next;
        }
        given
    }
}

#[cfg(test)]
#[path = "shaft_line_tests.rs"]
mod tests;
