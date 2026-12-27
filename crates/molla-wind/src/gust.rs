//! Single gusts that travel over the ground.

use molla_core::{Error, Result};
use molla_math::{Real, Vec3};
use std::f64::consts::PI;

/// How the wind changes as a gust passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GustShape {
    /// The wind rises over the length and stays.
    Front,
    /// The wind rises and falls once over the length, as one minus a cosine.
    Pulse,
}

/// A gust, or with a wind against the mean a lull, that has no divergence: air rises where the
/// wind along the way drops ahead of it. It has the height profile of the mean wind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gust {
    pub shape: GustShape,
    /// Wind added at the reference height at full strength (m/s), along the ground.
    pub wind: Vec3,
    /// Velocity at which the gust travels over the ground (m/s).
    pub velocity: Vec3,
    /// Time at which the gust begins at the world origin (s).
    pub arrival: Real,
    /// Way over which the wind changes (m).
    pub length: Real,
    /// Height up to which the gust reaches (m); it fades around it.
    pub height: Real,
}

impl Gust {
    pub(crate) fn check(&self, up: Vec3) -> Result<()> {
        let sizes = [self.length, self.height];
        if !self.wind.is_finite() || self.wind == Vec3::ZERO || !self.arrival.is_finite() {
            return Err(Error::Build("a gust needs a finite wind and time".into()));
        }
        if !self.velocity.is_finite() || self.velocity == Vec3::ZERO {
            return Err(Error::Build("a gust must travel".into()));
        }
        if [self.wind, self.velocity]
            .iter()
            .any(|v| v.dot(up).abs() > 1e-9 * v.length())
        {
            return Err(Error::Build(
                "a gust must blow and travel along the ground".into(),
            ));
        }
        if sizes.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(Error::Build(
                "length and height of a gust must be positive".into(),
            ));
        }
        Ok(())
    }

    /// Lengths of the gust that have passed `point`.
    pub(crate) fn passed(&self, point: Vec3, time: Real) -> Real {
        let speed = self.velocity.length();
        ((time - self.arrival) * speed - point.dot(self.velocity) / speed) / self.length
    }

    /// Wind added along the way over the length (1/s).
    pub(crate) fn rise(&self) -> Real {
        self.wind.dot(self.velocity.normalize()) / self.length
    }

    /// Wind added at `point`, where the mean wind has `profile` times its strength at the
    /// reference height and `flow` is the integral of that from the ground (m).
    pub(crate) fn at(&self, point: Vec3, time: Real, up: Vec3, [profile, flow]: [Real; 2]) -> Vec3 {
        let passed = self.passed(point, time);
        let part = match self.shape {
            GustShape::Front => passed.clamp(0.0, 1.0),
            GustShape::Pulse => 2.0 * passed.clamp(0.0, 1.0),
        };
        let level = 0.5 - 0.5 * (PI * part).cos();
        let slope = 0.5
            * PI
            * (PI * part).sin()
            * if self.shape == GustShape::Pulse {
                2.0
            } else {
                1.0
            };
        let fade = (flow / self.height).tanh();
        self.wind * (level * profile * (1.0 - fade * fade))
            + up * (self.rise() * slope * self.height * fade)
    }
}
