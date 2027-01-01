//! The bird's pilot: reads attitude, height and speed, sets the flap motor and the tail.

use super::bird::{Bird, Command};
use molla_core::Result;
use molla_math::Vec3;
use molla_solvers::rigid_world::RigidWorld;

/// What the pilot is doing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Task {
    /// Flap at a height (m) and speed (m/s).
    Cruise { height: f64, speed: f64 },
    /// Stop the wings and hold a pitch (rad).
    Glide { pitch: f64 },
    /// Flap at full power at a pitch (rad), to gain speed.
    Climb { pitch: f64 },
    /// Flap with fixed gains at a pitch.
    Beat(Gains),
}

/// Pitch control: how hard to beat, the pitch held, its gains and the tail angle at rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gains {
    pub throttle: f64,
    pub pitch: f64,
    pub push: f64,
    pub damp: f64,
    pub trim: f64,
    /// How hard the split tail levels the wings, and how hard it turns back to the course.
    pub level: f64,
    pub course: f64,
}

const TAIL: f64 = 0.6;
/// Time over which the pilot averages out the nodding of each beat (s).
const SMOOTH: [f64; 2] = [0.1, 0.05];

pub struct Pilot {
    /// Smoothed pitch and pitch rate.
    pitch: f64,
    rate: f64,
    /// Height error summed over time (m s).
    owed: f64,
}

impl Pilot {
    pub fn new(pitch: f64) -> Self {
        Self {
            pitch,
            rate: 0.0,
            owed: 0.0,
        }
    }

    pub fn fly(&mut self, world: &mut RigidWorld, bird: &Bird, task: Task, dt: f64) -> Result<()> {
        let pose = bird.pose(world)?;
        let velocity = bird.velocity(world)?;
        let own = pose.rotation.conjugate() * velocity.angular;
        let nose = pose.rotation * Vec3::X;
        let level = nose.x.hypot(nose.z);
        // Upside down, the pitch goes on past the vertical.
        let forward = if (pose.rotation * Vec3::Y).y < 0.0 {
            -level
        } else {
            level
        };
        let pitch = nose.y.atan2(forward);
        self.pitch += (pitch - self.pitch) * dt / SMOOTH[0];
        self.rate += (own.z - self.rate) * dt / SMOOTH[1];

        let gains = match task {
            Task::Cruise { height, speed } => {
                let off = height - pose.position.y;
                self.owed = (self.owed + off * dt).clamp(-2.0, 2.0);
                let ahead = velocity.linear.x.hypot(velocity.linear.z);
                let climb = 0.25 * off + 0.12 * self.owed - 0.2 * velocity.linear.y;
                Gains {
                    throttle: (CRUISE.throttle + 0.08 * (speed - ahead) + 0.15 * off)
                        .clamp(0.0, 1.0),
                    pitch: (CRUISE.pitch + climb).clamp(-0.5, 0.9),
                    ..CRUISE
                }
            }
            Task::Glide { pitch } => Gains {
                throttle: -1.0,
                pitch,
                ..CRUISE
            },
            Task::Climb { pitch } => Gains {
                throttle: 1.0,
                pitch,
                ..CRUISE
            },
            Task::Beat(gains) => gains,
        };
        let tail = gains.trim + gains.push * (gains.pitch - self.pitch) - gains.damp * self.rate;

        // Level wings. The split tail yaws the bird more than it rolls it, so to come back to the
        // course it is set against the bank that a turn would ask for.
        let heading = (-nose.z).atan2(nose.x);
        let bank = (pose.rotation * Vec3::Z).y;
        let turn = gains.course * heading + 0.5 * velocity.angular.y;
        let roll = gains.level * (turn.clamp(-0.25, 0.25) - bank) - 0.2 * own.x;
        let command = Command {
            throttle: (gains.throttle >= 0.0).then_some(gains.throttle),
            tail: tail.clamp(-TAIL, TAIL),
            roll: roll.clamp(-0.5, 0.5),
        };
        bird.command(world, command)
    }
}

pub const CRUISE: Gains = Gains {
    throttle: 0.42,
    pitch: 0.25,
    push: 1.0,
    damp: 0.15,
    trim: 0.2,
    level: 2.0,
    course: 0.3,
};
